"""Build a MAX_HOURS-hour Ghanaian-English IPA dataset from ghanaopendata/ghana-english-tts-clean2.

Streams the source (no full download), keeps the first MAX_HOURS hours, phonemizes
corrected_text with ghana-english-g2p (lexicon + espeak fallback) into the same
spaced-IPA-with-punctuation format as ghana-speech-IPA, and:

  1. writes audio parquet at  GHANA/English_eng/train-00000-of-00001.parquet
     (columns id, language, text, duration, source_file, audio{bytes,path})
  2. writes IPA parquet at  IPA/English_eng/train-00000-of-00001.parquet
     (columns id, ipa_phonemes_spaced_punct, ipa_phonemes_spaced)
     -> the VoxCPM2 precompute then treats English_eng as a 43rd config.
  3. pushes  ghanaopendata/ghana-english-ipa-clean2  (id, text, ipa, audio)

Phonemisation detail: ghana-english-g2p drops punctuation and apostrophes, so we
tokenise with the same regex and re-insert kept punctuation as space-separated
units, matching ghana-g2p's sep=" ", punctuation=True convention.
"""
import glob, io, os, re, time, math, json
import numpy as np
import pyarrow as pa, pyarrow.parquet as pq
import soundfile as sf
from datasets import load_dataset
from huggingface_hub import HfApi
from ghana_english_g2p import GhanaEnglishG2P

SRC = "ghanaopendata/ghana-english-tts-clean2"
DST_HF = os.environ.get("DST_HF", "ghanaopendata/ghana-english-ipa-clean2")
GHANA = "/mnt/volume_d2wey28/data/ghana-speech"
IPA = "/mnt/volume_d2wey28/data/ghana-speech-IPA"
CODE = "English_eng"
MAX_HOURS = float(os.environ.get("MAX_HOURS", "200"))
MAX_SECS = MAX_HOURS * 3600
MIN_SAMPLES = 640  # V2 encoder hop
KEEP_PUNCT = set(".,;:!?()/—–")
WORD_RE = re.compile(r"[^\W_]+")

_EN_IPA_CACHE = {}


def phonemize(g2p, text):
    """Spaced IPA with punctuation kept, aligned to the original text."""
    if not text or not text.strip():
        return None, None
    r = g2p.convert(text)
    if not r.phones:
        return None, None
    # cache each word's phones for reuse across sentences
    for w, ph in zip(r.words, r.phones):
        _EN_IPA_CACHE[w] = ph
    out = []
    idx = 0
    prev_end = 0
    for m in WORD_RE.finditer(text):
        gap = text[prev_end:m.start()]
        for ch in gap:
            if ch in KEEP_PUNCT:
                out.append(ch)
        out.extend(r.phones[idx])
        prev_end = m.end()
        idx += 1
    for ch in text[prev_end:]:
        if ch in KEEP_PUNCT:
            out.append(ch)
    spaced_punct = " ".join(out)
    spaced = " ".join(u for u in out if u not in KEEP_PUNCT)
    return spaced_punct, spaced


def build_parquets():
    g2p = GhanaEnglishG2P()
    audio_dir = os.path.join(GHANA, CODE)
    ipa_dir = os.path.join(IPA, CODE)
    os.makedirs(audio_dir, exist_ok=True)
    os.makedirs(ipa_dir, exist_ok=True)

    ds = load_dataset(SRC, split="train", streaming=True)

    ids, texts, ipas_p, ipas, audios = [], [], [], [], []
    secs = 0.0
    t0 = time.time()
    n_read = 0
    n_kept = 0
    n_skip = 0
    for row in ds:
        n_read += 1
        if secs >= MAX_SECS:
            break
        arr = row["bytes"]["array"]
        sr = row["bytes"]["sampling_rate"]
        if arr.shape[0] < MIN_SAMPLES:
            n_skip += 1
            continue
        txt = (row.get("corrected_text") or "").strip()
        spaced_punct, spaced = phonemize(g2p, txt)
        if not spaced_punct:
            n_skip += 1
            continue
        rid = f"{CODE}_{n_read:08d}"
        ids.append(rid)
        texts.append(txt)
        ipas_p.append(spaced_punct)
        ipas.append(spaced)
        audios.append((arr, sr))
        secs += arr.shape[0] / sr
        n_kept += 1
        if n_kept % 500 == 0:
            print(f"  kept {n_kept} clips {secs/3600:.2f}h "
                  f"({(time.time()-t0)/60:.1f}min)", flush=True)

    print(f"read {n_read} rows, kept {n_kept} ({secs/3600:.2f}h), skipped {n_skip}", flush=True)

    # --- write audio + ipa parquet SHARDS (ghana-speech schema) ---
    # Each shard keeps its nested audio binary arrays well under pyarrow's ~2GB
    # buffer limit so reads never hit ArrowNotImplementedError on chunked nested
    # data (a single 23GB parquet is unreadable). Matches the per-language
    # sharding of the original ghana-speech configs.
    SHARD_ROWS = int(os.environ.get("SHARD_ROWS", "1000"))
    n_shards = max(1, math.ceil(len(ids) / SHARD_ROWS))
    n_written = 0
    for s in range(0, len(ids), SHARD_ROWS):
        sl = slice(s, s + SHARD_ROWS)
        sub_ids, sub_texts, sub_ipas_p, sub_ipas = ids[sl], texts[sl], ipas_p[sl], ipas[sl]
        sub_dur, a_bytes = [], []
        for arr, sr in audios[sl]:
            buf = io.BytesIO()
            sf.write(buf, arr, sr, format="WAV", subtype="PCM_16")
            a_bytes.append(buf.getvalue())
            sub_dur.append(arr.shape[0] / sr)
        audio_tbl = pa.table({
            "id": pa.array(sub_ids, type=pa.string()),
            "language": pa.array([CODE] * len(sub_ids), type=pa.string()),
            "text": pa.array(sub_texts, type=pa.string()),
            "duration": pa.array(sub_dur, type=pa.float64()),
            "source_file": pa.array([SRC] * len(sub_ids), type=pa.string()),
            "audio": pa.array(
                [{"bytes": b, "path": None} for b in a_bytes],
                type=pa.struct([("bytes", pa.binary()), ("path", pa.string())]),
            ),
        })
        idx = s // SHARD_ROWS
        audio_f = os.path.join(audio_dir, f"train-{idx:05d}-of-{n_shards:05d}.parquet")
        pq.write_table(audio_tbl, audio_f, row_group_size=500)
        ipa_tbl = pa.table({
            "id": pa.array(sub_ids, type=pa.string()),
            "ipa_phonemes_spaced_punct": pa.array(sub_ipas_p, type=pa.string()),
            "ipa_phonemes_spaced": pa.array(sub_ipas, type=pa.string()),
        })
        ipa_f = os.path.join(ipa_dir, f"train-{idx:05d}-of-{n_shards:05d}.parquet")
        pq.write_table(ipa_tbl, ipa_f)
        n_written += len(sub_ids)
        print(f"wrote {audio_f} (+{os.path.basename(ipa_f)}) ({len(sub_ids)} rows)", flush=True)
    return n_written, secs


NSHARDS = int(os.environ.get("NSHARDS", "4"))
HF_TMP = os.environ.get("HF_TMP", "/mnt/volume_d2wey28/tmp_eng_hf")


def push_hf():
    """Push the local audio+ipa parquets to HF as a standalone dataset.

    Avoids `datasets` entirely: pyarrow's dataset read_table and datasets' writer
    both choke (ArrowNotImplementedError) on the huge nested audio struct column,
    so we read with ParquetFile.iter_batches, write flat shards with pyarrow, and
    upload with HfApi. Schema: id, text, ipa_phonemes_spaced_punct, audio_bytes
    (wav binary), audio_path.
    """
    t0 = time.time()
    audio_fs = sorted(glob.glob(os.path.join(GHANA, CODE, "*.parquet")))
    ipa_fs = sorted(glob.glob(os.path.join(IPA, CODE, "*.parquet")))
    assert audio_fs and ipa_fs, f"missing shards under {GHANA}/{CODE} or {IPA}/{CODE}"
    print("pushing to HF ...", flush=True)

    ipa = {}
    for f in ipa_fs:
        for rb in pq.ParquetFile(f).iter_batches(columns=["id", "ipa_phonemes_spaced_punct"]):
            for r in rb.to_pylist():
                ipa[r["id"]] = r["ipa_phonemes_spaced_punct"]
    print(f"  loaded {len(ipa)} ipa rows", flush=True)

    api = HfApi()
    api.create_repo(DST_HF, repo_type="dataset", private=False, exist_ok=True)
    os.makedirs(HF_TMP, exist_ok=True)

    n_total = sum(pq.ParquetFile(f).metadata.num_rows for f in audio_fs)
    rows_per_shard = max(1, math.ceil(n_total / NSHARDS))
    n = 0
    secs = 0.0
    shard = 0
    ids, texts, ipas, audio_bytes, audio_paths = [], [], [], [], []

    def flush():
        nonlocal shard
        if not ids:
            return
        tbl = pa.table({
            "id": pa.array(ids, type=pa.string()),
            "text": pa.array(texts, type=pa.string()),
            "ipa_phonemes_spaced_punct": pa.array(ipas, type=pa.string()),
            "audio_bytes": pa.array(audio_bytes, type=pa.binary()),
            "audio_path": pa.array(audio_paths, type=pa.string()),
        })
        fn = os.path.join(HF_TMP, f"train-{shard:05d}-of-{NSHARDS:05d}.parquet")
        pq.write_table(tbl, fn, row_group_size=max(1, len(ids) // 8))
        print(f"  wrote {fn} ({len(ids)} rows)", flush=True)
        ids.clear(); texts.clear(); ipas.clear(); audio_bytes.clear(); audio_paths.clear()
        shard += 1

    for f in audio_fs:
        for rb in pq.ParquetFile(f).iter_batches(columns=["id", "text", "audio", "duration"]):
            for r in rb.to_pylist():
                ids.append(r["id"])
                texts.append(r["text"])
                ipas.append(ipa.get(r["id"], ""))
                audio_bytes.append(r["audio"]["bytes"])
                audio_paths.append(None)
                secs += r["duration"]
                n += 1
                if len(ids) >= rows_per_shard:
                    flush()
    flush()

    api.upload_folder(
        folder_path=HF_TMP,
        repo_id=DST_HF,
        repo_type="dataset",
        commit_message="Add Ghanaian English audio + IPA",
    )
    print(f"DONE: {DST_HF} ({n} clips, {secs/3600:.2f}h), "
          f"{(time.time()-t0)/60:.1f}min", flush=True)


def main():
    import glob as _glob
    if (_glob.glob(os.path.join(GHANA, CODE, "*.parquet"))
            and _glob.glob(os.path.join(IPA, CODE, "*.parquet"))):
        print("parquets exist, skipping build (push only)", flush=True)
        push_hf()
        return
    n, secs = build_parquets()
    push_hf()


if __name__ == "__main__":
    main()
