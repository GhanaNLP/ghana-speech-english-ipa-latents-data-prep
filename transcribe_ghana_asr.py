"""Transcribe ghana-speech audio to IPA phonemes with ghana-ipa-asr (sherpa-onnx CTC).

Replaces the g2p phonemization source of truth: instead of converting the written
text to phonemes, transcribe the ACTUAL audio, so the phonemes are grounded in the
utterance (the CTC model cannot emit phonemes absent from the audio).

Runs one worker process per CPU core (num_threads=1 each); measured ~28x realtime
per worker, so ~20 workers cover the 840h corpus in ~1.5h.

Output: JSONL per audio shard at ASR_IPA/<code>/<shard_stem>.jsonl, one row per clip:
    {"id": ..., "ipa": "...", "ipa_punct": "..."}   (spaced; ipa_punct keeps punct)
Resumable: shards with an existing, complete JSONL are skipped.

Usage:
    python transcribe_ghana_asr.py [--workers 20] [--batch 64] [--codes ...]
"""
import argparse
import glob
import io
import json
import multiprocessing as mp
import os
import threading
import time
from functools import partial
from pathlib import Path

import pyarrow.parquet as pq
import soundfile as sf

BASE = "/mnt/volume_d2wey28/data/ghana-speech"
OUT = os.environ.get("ASR_IPA_OUT", "/mnt/volume_d2wey28/data/ghana-speech-ASR-IPA")

_ASR = None


def _decode(ab: bytes):
    try:
        a, sr = sf.read(io.BytesIO(ab), dtype="float32")
    except Exception:
        return None
    if a.ndim > 1:
        a = a.mean(axis=1)
    # drop clips too short for the CTC feature extractor (< 40 ms) — matches the
    # precompute's hop-length floor, so ASR coverage == latent coverage.
    return a if a.shape[0] >= 640 else None


def worker_init(num_threads: int):
    global _ASR
    from ghana_ipa_asr import GhanaIPAASR
    _ASR = GhanaIPAASR.load(num_threads=num_threads)


def transcribe_chunk(chunk):
    """Transcribe (id, wav) pairs; bisect on failure so one bad clip can't kill
    a batch (short clips occasionally break the feature-extractor conv)."""
    try:
        ts = _ASR.transcribe_batch([a for _, a in chunk], sample_rate=16000)
        return dict(zip([c for c, _ in chunk], ts))
    except RuntimeError:
        if len(chunk) == 1:
            return {}
        mid = len(chunk) // 2
        return {**transcribe_chunk(chunk[:mid]), **transcribe_chunk(chunk[mid:])}


def transcribe_shard(task: tuple[str, str], batch_size: int) -> tuple[str, str, int]:
    """Transcribe one audio shard -> JSONL. Returns (code, shard, n_rows)."""
    code, shard = task
    rows = pq.read_table(shard, columns=["id", "audio"]).to_pylist()
    items = []
    for r in rows:
        a = _decode(r["audio"]["bytes"])
        if a is not None:
            items.append((r["id"], a))
    items.sort(key=lambda it: it[1].shape[0])  # duration-sorted batches
    out = {}
    for i in range(0, len(items), batch_size):
        out.update(transcribe_chunk(items[i:i + batch_size]))
    dst = Path(OUT) / code
    dst.mkdir(parents=True, exist_ok=True)
    out_f = dst / (Path(shard).stem + ".jsonl")
    with open(out_f, "w", encoding="utf-8") as fh:
        for r in rows:
            rec = out.get(r["id"])
            if rec:
                fh.write(json.dumps({"id": r["id"],
                                     "ipa": rec.spaced(punctuation=False),
                                     "ipa_punct": rec.spaced()},
                                    ensure_ascii=False) + "\n")
    return code, shard, len(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=min(20, os.cpu_count() or 20))
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--codes", nargs="*", default=None, help="restrict to these configs")
    args = ap.parse_args()

    tasks = []
    for code in sorted(os.listdir(BASE)):
        d = os.path.join(BASE, code)
        if not os.path.isdir(d):
            continue
        if args.codes and code not in args.codes:
            continue
        for f in sorted(glob.glob(os.path.join(d, "*.parquet"))):
            out_f = os.path.join(OUT, code, Path(f).stem + ".jsonl")
            if os.path.exists(out_f):
                continue
            tasks.append((code, f))
    print(f"[asr-gh] {len(tasks)} shards to transcribe, {args.workers} workers", flush=True)
    if not tasks:
        print("[asr-gh] nothing to do", flush=True)
        return

    t0 = time.time()
    done = 0
    lock = threading.Lock()

    def report():
        while True:
            time.sleep(60)
            with lock:
                el = time.time() - t0
                rate = done / el if el else 0
                eta = (len(tasks) - done) / rate / 60 if rate else float("inf")
                print(f"[asr-gh] {done}/{len(tasks)} shards, {el/60:.1f}min, "
                      f"ETA {eta:.0f}min", flush=True)

    threading.Thread(target=report, daemon=True).start()

    fn = partial(transcribe_shard, batch_size=args.batch)
    with mp.Pool(args.workers, initializer=worker_init, initargs=(args.threads,)) as pool:
        for code, shard, n in pool.imap_unordered(fn, tasks):
            with lock:
                done += 1
                if done % 25 == 0:
                    el = time.time() - t0
                    print(f"[asr-gh] {code}: {n} rows, {done}/{len(tasks)} shards "
                          f"in {el/60:.1f}min", flush=True)
    print(f"[asr-gh] DONE {done}/{len(tasks)} shards in {(time.time()-t0)/60:.1f}min", flush=True)


if __name__ == "__main__":
    main()
