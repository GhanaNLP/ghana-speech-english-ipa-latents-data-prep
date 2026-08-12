"""Precompute VoxCPM2 AudioVAE latents for ghana-speech-IPA -> parquet shards.

Join: ghana-speech audio (audio.bytes) x ghana-speech-IPA (ipa_phonemes_spaced_punct).
text = IPA phoneme sequence, NO language tags (VoxCPM2 learns accent from the
audio itself; the 0.5B run needed <|lang:CODE|> tags, V2 does not).

Feats match the V2 training packer bit-for-bit:
  - each wav padded to patch_len = hop * patch_size = 640 * 4 = 2560 before encode
  - encode -> [1, 64, T_f], transpose -> [T_f, 64], stored fp16
  - T_f = padded_len / hop, always a multiple of patch_size (4)

Columns: feat (binary fp16 [T_f, 64]), feat_t (int32), text, text_ids
(list<int32>, no BOS — matches mask_multichar_chinese_tokens output), dataset_id
(int32 per config), split (dev = first 40 clips per config).

Env:
  LIMIT_CONFIGS, LIMIT_ROWS for smoke tests.
"""
import os, io, glob, time, json, math
import numpy as np, soundfile as sf, torch
import pyarrow as pa, pyarrow.parquet as pq
from transformers import LlamaTokenizerFast
from voxcpm.modules.audiovae import AudioVAEV2, AudioVAEConfigV2

BASE = "/mnt/volume_d2wey28/models/VoxCPM2"
GHANA = "/mnt/volume_d2wey28/data/ghana-speech"
IPA = "/mnt/volume_d2wey28/data/ghana-speech-IPA"
OUT = os.environ.get("V2_OUT", "/mnt/volume_d2wey28/data/voxcpm2-ipa-latents")
DEV_PER_LANG, BATCH = 40, 96
# Cap TOTAL padded samples per encode batch. Measured peak on H200 (worst-case
# long-clip tail): 8M->28GB, 12M->38GB, 16M->111GB (nonlinear cliff, avoid).
# 10M keeps worst-case peak ~33GB vs 140GB available.
MAX_BATCH_SAMPLES = int(os.environ.get("MAX_BATCH_SAMPLES", "10000000"))

LIMIT_CONFIGS = int(os.environ.get("LIMIT_CONFIGS", "0")) or None
LIMIT_ROWS = int(os.environ.get("LIMIT_ROWS", "0")) or None

# Cap total audio per language config (train+dev). Big configs have tens of
# hours; 20h/lang keeps the training set balanced across the 42 languages and
# cuts the precompute substantially. Seconds are accumulated per config across
# files (existing outputs counted too, so resume honours the cap).
MAX_HOURS_PER_LANG = float(os.environ.get("MAX_HOURS_PER_LANG", "20"))
MAX_SECS = MAX_HOURS_PER_LANG * 3600
# Per-config cap overrides, e.g. CAP_HOURS_OVERRIDES="English_eng:200" so one
# config can exceed the per-language cap without re-expanding the others.
CAP_HOURS_OVERRIDES = {}
for _kv in os.environ.get("CAP_HOURS_OVERRIDES", "").split(","):
    if _kv.strip():
        _c, _h = _kv.split(":")
        CAP_HOURS_OVERRIDES[_c.strip()] = float(_h) * 3600
# dataset_id overrides, e.g. DID_OVERRIDES="English_eng:42" to append a config
# AFTER the 42 already-uploaded Ghanaian ids (avoids colliding with Ewe, which
# was already baked as 14 when only 42 configs existed).
DID_OVERRIDES = {}
for _kv in os.environ.get("DID_OVERRIDES", "").split(","):
    if _kv.strip():
        _c, _i = _kv.split(":")
        DID_OVERRIDES[_c.strip()] = int(_i)


def main():
    os.makedirs(OUT, exist_ok=True)
    cfg = json.load(open(os.path.join(BASE, "config.json")))
    vae = AudioVAEV2(config=AudioVAEConfigV2(**cfg["audio_vae_config"]))
    sd = torch.load(os.path.join(BASE, "audiovae.pth"), map_location="cpu", weights_only=True)
    vae.load_state_dict(sd["state_dict"])
    vae = vae.cuda().eval()
    SR, hop = vae.sample_rate, vae.hop_length
    patch_size = int(cfg["patch_size"])
    patch_len = hop * patch_size

    tok = LlamaTokenizerFast.from_pretrained(BASE)
    def tokenize(text: str):
        return tok.convert_tokens_to_ids(tok.tokenize(text))

    cfgs = sorted(glob.glob(GHANA + "/*/"))
    if LIMIT_CONFIGS:
        cfgs = cfgs[:LIMIT_CONFIGS]
    codes = [os.path.basename(d.rstrip("/")) for d in cfgs]
    did = {c: i for i, c in enumerate(codes)}
    did.update(DID_OVERRIDES)
    print(f"[v2-ipa] {len(codes)} configs, hop={hop} patch_size={patch_size} "
          f"patch_len={patch_len} feat_dim={vae.latent_dim} out={OUT}", flush=True)

    def encode_batch(wavs):
        # pads each wav to patch_len, batch-pads to the longest, encode, slice back
        pads = [int(math.ceil(w.shape[0] / patch_len)) * patch_len for w in wavs]
        maxlen = max(pads)
        b = torch.zeros(len(wavs), 1, maxlen, dtype=torch.float32, device="cuda")
        for i, w in enumerate(wavs):
            b[i, 0, :w.shape[0]] = torch.from_numpy(w)
        with torch.no_grad():
            z = vae.encode(b, SR).transpose(1, 2)  # [B, T, D]
        return [z[i, :(pads[i] // hop)].half().cpu().numpy() for i in range(len(wavs))]

    def ipa_lookup(code):
        ipa = {}
        for f in glob.glob(os.path.join(IPA, code, "*.parquet")):
            for rb in pq.ParquetFile(f).iter_batches(
                batch_size=8192, columns=["id", "ipa_phonemes_spaced_punct", "ipa_phonemes_spaced"]
            ):
                for r in rb.to_pylist():
                    t = (r.get("ipa_phonemes_spaced_punct") or "").strip()
                    if not t:
                        t = (r.get("ipa_phonemes_spaced") or "").strip()
                    if t:
                        ipa[r["id"]] = t
        return ipa

    t0 = time.time()
    total = 0
    for code in codes:
        ipa = ipa_lookup(code)
        eff_cap = CAP_HOURS_OVERRIDES.get(code, MAX_SECS)
        dev_taken = 0
        cfg_secs = 0.0
        for f in sorted(glob.glob(os.path.join(GHANA, code, "*.parquet"))):
            out_f = os.path.join(OUT, f"{code}__{os.path.basename(f)}")
            if os.path.exists(out_f):
                # count existing output toward the per-lang cap so resume stops
                # at the right place (cheap: just the feat_t column)
                _t = pq.read_table(out_f, columns=["feat_t"]).column("feat_t").to_pylist()
                cfg_secs += sum(_t) * hop / SR
                print(f"[{code}] skip existing {os.path.basename(f)} "
                      f"({sum(_t)*hop/SR/3600:.1f}h)", flush=True)
                continue
            if cfg_secs >= eff_cap:
                print(f"[{code}] reached {eff_cap/3600}h cap, skipping rest", flush=True)
                break
            wavs, texts, ids_list = [], [], []
            n_rows = 0
            cap_hit = False
            for rb in pq.ParquetFile(f).iter_batches(
                batch_size=2048, columns=["id", "audio"]
            ):
                ids = rb.column("id").to_pylist()
                audio_bytes = rb.column("audio").field("bytes").to_pylist()
                for r_id, ab in zip(ids, audio_bytes):
                    if LIMIT_ROWS and n_rows >= LIMIT_ROWS:
                        break
                    n_rows += 1
                    txt = ipa.get(r_id)
                    if not txt or not ab:
                        continue
                    try:
                        a, sr = sf.read(io.BytesIO(ab), dtype="float32")
                    except Exception:
                        continue
                    if a.ndim > 1:
                        a = a.mean(axis=1)
                    if a.shape[0] < hop:
                        continue
                    wavs.append(a)
                    texts.append(txt)
                    ids_list.append(tokenize(txt))
                    cfg_secs += a.shape[0] / SR
                    if cfg_secs >= eff_cap:
                        cap_hit = True
                        break
                if (LIMIT_ROWS and n_rows >= LIMIT_ROWS) or cap_hit:
                    break
            if not wavs:
                print(f"[{code}] {os.path.basename(f)} -> 0 clips, skipping", flush=True)
                continue

            # Encode in length-sorted batches (keeps padding waste ~0). Feats
            # are placed back in original order so dev-split stays on the first
            # 40 clips of the config. Batches are greedily capped by TOTAL padded
            # samples so a file with a long tail of long clips can't blow up GPU
            # memory (a fixed clip-count batch of e.g. 96 x ~30s clips spikes
            # >100GB in the fp32 VAE encoder).
            feats = [None] * len(wavs)
            order = sorted(range(len(wavs)), key=lambda i: wavs[i].shape[0])
            t_b = time.time()
            batch, samples = [], 0
            for i in order:
                n = int(math.ceil(wavs[i].shape[0] / patch_len)) * patch_len
                if batch and samples + n > MAX_BATCH_SAMPLES:
                    for j, z in zip(batch, encode_batch([wavs[j] for j in batch])):
                        feats[j] = z
                    batch, samples = [], 0
                batch.append(i)
                samples += n
            if batch:
                for j, z in zip(batch, encode_batch([wavs[j] for j in batch])):
                    feats[j] = z
            print(f"    ...encoded {len(wavs)} clips in {(time.time()-t_b)/60:.1f}min", flush=True)
            torch.cuda.empty_cache()

            feats_out, ts_out, texts_out, ids_out, dids, splits = [], [], [], [], [], []
            for feat, txt, ids in zip(feats, texts, ids_list):
                feats_out.append(feat.tobytes())
                ts_out.append(feat.shape[0])
                texts_out.append(txt)
                ids_out.append(ids)
                dids.append(did[code])
                if dev_taken < DEV_PER_LANG:
                    splits.append("dev")
                    dev_taken += 1
                else:
                    splits.append("train")
            pq.write_table(pa.table({
                "feat": pa.array(feats_out, type=pa.binary()),
                "feat_t": pa.array(ts_out, type=pa.int32()),
                "text": pa.array(texts_out, type=pa.string()),
                "text_ids": pa.array(ids_out, type=pa.list_(pa.int32())),
                "dataset_id": pa.array(dids, type=pa.int32()),
                "split": pa.array(splits, type=pa.string()),
            }), out_f)
            total += len(feats_out)
            print(f"[{code}] {os.path.basename(f)} -> {len(feats_out)} (dev={dev_taken}) "
                  f"| total {total} | {(time.time()-t0)/60:.1f}min", flush=True)
    print(f"DONE {total} clips, {(time.time()-t0)/60:.1f}min", flush=True)


if __name__ == "__main__":
    main()
