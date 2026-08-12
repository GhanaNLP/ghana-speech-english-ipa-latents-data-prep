"""Relabel existing VoxCPM2 latents with ASR-IPA text (no re-encode).

The latents in `voxcpm2-ipa-latents` were built from ghana-g2p *predicted* IPA.
The ASR pass (transcribe_ghana_gpu_asr.py + merge_asr_ipa.py) replaced
`ghana-speech-IPA` with IPA read off the ACTUAL audio, so only `text`/`text_ids`
need to change — `feat`/`feat_t` are unchanged and cost hours to recompute.

The latent parquets carry no `id` column, so each latent row's clip id has to be
recovered from its audio shard. Positional matching alone is unsafe: ~0.04% of
clips have no ASR text, and the g2p parquets that drove the original row filter
are gone, so the surviving-row set cannot be re-simulated exactly.

Instead each row is matched by duration. The precompute stored
    feat_t = ceil(n_samples / patch_len) * patch_size      # 2560, 4
which is derivable from the audio header alone (no decode, no VAE). The old
`feat_t` sequence is a subsequence of the shard's decodable-clip durations, in
order, so a greedy subsequence walk recovers the id per row. A duration
collision can mislabel a single row but resynchronises immediately (the real
row's duration won't match the next slot), so errors stay local rather than
cascading. Rows that end up unmatched, or whose id has no ASR text, keep their
existing g2p text.

Rows the ASR could not label are DROPPED rather than kept with their old g2p text.
Those clips turned out to be source-level segmentation failures, not ASR
weaknesses: their written transcript averages 1.14 words/sec against 2.95 for
clips that decoded (e.g. 8s of audio labelled "1 KORINTOFƆ 1."), so the g2p label
was just as wrong, and a windowed ASR retry recovered only ~half the phonemes.
`--min-rate` extends the same reasoning to rows whose phoneme rate is
implausibly low for real speech (corpus median ~10/sec, p10 ~6.9). The result is
100% ASR-labelled.

Because dropping rows would otherwise shrink some configs' dev split, `split` is
re-derived over the surviving rows (first DEV_PER_LANG per config = dev), which
reproduces the precompute's rule on the filtered set.

Writes to a NEW directory (source left intact). Per-file stats are printed, plus
a summary of matched / dropped / unmatched rows.

Usage:
    python relabel_latents_asr_ipa.py --dry-run            # verify alignment only
    python relabel_latents_asr_ipa.py --workers 8
    python relabel_latents_asr_ipa.py --code Akuapem_Twi_twi
"""
import argparse, glob, io, math, os, sys, time
import multiprocessing as mp

import pyarrow as pa, pyarrow.parquet as pq
import soundfile as sf

BASE = "/mnt/volume_d2wey28/models/VoxCPM2"
GHANA = "/mnt/volume_d2wey28/data/ghana-speech"
IPA = "/mnt/volume_d2wey28/data/ghana-speech-IPA"
SRC = os.environ.get("V2_LAT", "/mnt/volume_d2wey28/data/voxcpm2-ipa-latents")
OUT = os.environ.get("V2_LAT_OUT", "/mnt/volume_d2wey28/data/voxcpm2-ipa-latents-asr")

HOP, PATCH_SIZE = 640, 4
PATCH_LEN = HOP * PATCH_SIZE
SR = 16000
DEV_PER_LANG = 40
# punctuation the phonemizers keep as standalone units — not speech content
PUNCT = set(".,;:!?()/—–")

_TOK = None


def phoneme_units(text):
    return [u for u in text.split() if u not in PUNCT]


def tokenize(text):
    global _TOK
    if _TOK is None:
        from transformers import LlamaTokenizerFast
        _TOK = LlamaTokenizerFast.from_pretrained(BASE)
    return _TOK.convert_tokens_to_ids(_TOK.tokenize(text))


def ipa_lookup(code):
    """id -> ASR IPA text, same column preference as the precompute."""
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


def shard_candidates(audio_f):
    """(id, feat_t, raw_text) for every clip the precompute could have kept, in
    row order.

    Mirrors the precompute's filter minus the text/cap conditions: audio bytes
    present, readable, and at least `HOP` samples long. feat_t is read from the
    header, so nothing is decoded. `raw_text` is the shard's original written
    transcript, carried through so the published latents keep it alongside IPA.
    """
    out = []
    for rb in pq.ParquetFile(audio_f).iter_batches(
        batch_size=2048, columns=["id", "text", "audio"]
    ):
        ids = rb.column("id").to_pylist()
        raw = rb.column("text").to_pylist()
        blobs = rb.column("audio").field("bytes").to_pylist()
        for r_id, r_txt, ab in zip(ids, raw, blobs):
            if not ab:
                continue
            try:
                frames = sf.info(io.BytesIO(ab)).frames
            except Exception:
                continue
            if frames < HOP:
                continue
            out.append((r_id, int(math.ceil(frames / PATCH_LEN)) * PATCH_SIZE,
                        r_txt or ""))
    return out


def align(feat_t, candidates):
    """Greedy subsequence match of feat_t against candidate durations.

    Returns one (id, raw_text) per latent row (None where unmatched).
    """
    assigned = [None] * len(feat_t)
    p = 0
    for r_id, dur, raw in candidates:
        if p >= len(feat_t):
            break
        if dur == feat_t[p]:
            assigned[p] = (r_id, raw)
            p += 1
    return assigned, p


def relabel_file(lat_f, code, ipa, dry_run, min_rate, dev_state):
    audio_f = os.path.join(GHANA, code, os.path.basename(lat_f).split("__", 1)[1])
    if not os.path.exists(audio_f):
        # stale latent from a superseded sharding of the same audio (e.g. English
        # was re-sharded 1 -> 53 files). Skipping keeps it out of OUT, which is
        # what we want: including it would duplicate the config's clips.
        return dict(file=os.path.basename(lat_f), stale=True)
    old = pq.read_table(lat_f)
    feat_t = old.column("feat_t").to_pylist()
    old_feat = old.column("feat").to_pylist()
    old_did = old.column("dataset_id").to_pylist()

    assigned, matched = align(feat_t, shard_candidates(audio_f))

    keep, texts, ids_col, raw_col = [], [], [], []
    n_unlabelled = n_sparse = 0
    for k, hit in enumerate(assigned):
        r_id, raw = hit if hit is not None else (None, "")
        t = ipa.get(r_id) if r_id is not None else None
        units = phoneme_units(t) if t else []
        if not units:
            # no ASR phonemes: unmatched row, clip the ASR dropped, or a
            # punctuation-only transcript (misaligned source clip)
            n_unlabelled += 1
            continue
        secs = feat_t[k] * HOP / SR
        if secs > 0 and len(units) / secs < min_rate:
            n_sparse += 1
            continue
        keep.append(k)
        texts.append(t)
        ids_col.append(r_id)
        raw_col.append(raw)

    stats = dict(file=os.path.basename(lat_f), rows=len(feat_t), matched=matched,
                 kept=len(keep), unlabelled=n_unlabelled, sparse=n_sparse)
    if dry_run:
        return stats

    splits = []
    for _ in keep:
        if dev_state[0] < DEV_PER_LANG:
            splits.append("dev")
            dev_state[0] += 1
        else:
            splits.append("train")

    out_f = os.path.join(OUT, os.path.basename(lat_f))
    tmp_f = out_f + ".tmp"
    # `text` stays the IPA string: train_voxcpm_finetune.py re-tokenizes
    # batch["text"], so putting graphemes there would silently train on the wrong
    # units. The written transcript is published beside it as `raw_text`, and
    # `ipa` names the training text explicitly.
    pq.write_table(pa.table({
        "id": pa.array(ids_col, type=pa.string()),
        "feat": pa.array([old_feat[k] for k in keep], type=pa.binary()),
        "feat_t": pa.array([feat_t[k] for k in keep], type=pa.int32()),
        "text": pa.array(texts, type=pa.string()),
        "ipa": pa.array(texts, type=pa.string()),
        "raw_text": pa.array(raw_col, type=pa.string()),
        "text_ids": pa.array([tokenize(t) for t in texts], type=pa.list_(pa.int32())),
        "dataset_id": pa.array([old_did[k] for k in keep], type=pa.int32()),
        "split": pa.array(splits, type=pa.string()),
    }), tmp_f)
    os.replace(tmp_f, out_f)
    return stats


def relabel_config(job):
    code, dry_run, force, min_rate = job
    lats = sorted(glob.glob(os.path.join(SRC, f"{code}__*.parquet")))
    if not lats:
        return code, []
    # resume is per-config, not per-shard: the dev split is counted across a
    # config's shards in order, so a config is redone whole or not at all
    if not dry_run and not force and all(
            os.path.exists(os.path.join(OUT, os.path.basename(f))) for f in lats):
        return code, []
    ipa = ipa_lookup(code)
    dev_state = [0]
    stats = []
    for f in lats:
        try:
            stats.append(relabel_file(f, code, ipa, dry_run, min_rate, dev_state))
        except Exception as e:
            stats.append(dict(file=os.path.basename(f), error=f"{type(e).__name__}: {e}"))
    return code, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", default=None, help="one config only")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--dry-run", action="store_true", help="report alignment, write nothing")
    ap.add_argument("--force", action="store_true", help="redo files already in OUT")
    ap.add_argument("--min-rate", type=float, default=2.0,
                    help="drop rows below this phoneme/sec rate (0 disables)")
    args = ap.parse_args()

    if not args.dry_run:
        os.makedirs(OUT, exist_ok=True)
    codes = [args.code] if args.code else sorted(
        {os.path.basename(f).split("__")[0] for f in glob.glob(os.path.join(SRC, "*.parquet"))}
    )
    print(f"[relabel] {len(codes)} configs, src={SRC} out={OUT} "
          f"min_rate={args.min_rate}/sec {'(dry run)' if args.dry_run else ''}", flush=True)

    jobs = [(c, args.dry_run, args.force, args.min_rate) for c in codes]
    t0 = time.time()
    tot = dict(rows=0, matched=0, kept=0, unlabelled=0, sparse=0)
    errs, short, stale = [], [], []
    with mp.Pool(args.workers) as pool:
        for code, stats in pool.imap_unordered(relabel_config, jobs):
            for s in stats:
                if "error" in s:
                    errs.append(f"{code}/{s['file']}: {s['error']}")
                    continue
                if s.get("stale"):
                    stale.append(f"{code}/{s['file']}")
                    continue
                for k in tot:
                    tot[k] += s[k]
                if s["matched"] < s["rows"]:
                    short.append(f"{code}/{s['file']}: matched {s['matched']}/{s['rows']}")
            if stats:
                print(f"[relabel] {code}: {len(stats)} shards, "
                      f"{sum(1 for s in stats if s.get('stale'))} stale, "
                      f"{sum(s.get('kept', 0) for s in stats)} kept, "
                      f"{sum(s.get('unlabelled', 0) + s.get('sparse', 0) for s in stats)} dropped, "
                      f"{(time.time()-t0)/60:.1f}min", flush=True)

    print(f"\n[relabel] rows={tot['rows']} matched={tot['matched']} kept={tot['kept']} "
          f"({100*tot['kept']/max(tot['rows'],1):.2f}%) "
          f"dropped: unlabelled={tot['unlabelled']} sparse={tot['sparse']} "
          f"in {(time.time()-t0)/60:.1f}min", flush=True)
    for s in stale:
        print(f"  [stale, skipped] {s}", flush=True)
    for s in short[:20]:
        print(f"  [short] {s}", flush=True)
    if len(short) > 20:
        print(f"  ... {len(short)-20} more short files", flush=True)
    for e in errs[:20]:
        print(f"  [error] {e}", flush=True)
    if errs:
        sys.exit(1)


if __name__ == "__main__":
    main()
