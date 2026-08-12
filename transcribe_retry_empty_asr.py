"""Re-transcribe the clips the GPU ASR pass returned no phonemes for, with windowing.

The 300M conformer CTC collapses on long audio: ~4% of clips (18k) came back with
an empty `ipa` (the model emitted only a punctuation token) and those clips skew
long — median 9.5s, p90 27s, vs 3.7s for clips that decoded fine. All audio is
16 kHz, so it is a sequence-length failure, not a resampling one.

This pass retries only the failed ids, splitting anything over ~WINDOW_SECS into
windows cut at the quietest point near each boundary (so a cut lands in a pause
rather than mid-phoneme), transcribes the windows, and concatenates their units.

Output goes to  ghana-speech-ASR-IPA/<code>/zz-retry-<shard>.jsonl  — the `zz-`
prefix sorts AFTER `train-*`, so merge_asr_ipa.py's id-keyed dict lets a recovered
transcript win over the empty one. Rows that fail again are not written, leaving
the original behaviour untouched.

Usage:
    python transcribe_retry_empty_asr.py [--workers 3] [--batch 32] [--codes ...]
"""
import argparse
import glob
import json
import multiprocessing as mp
import os
import threading
import time
from functools import partial
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

# importing this module runs _setup_nvidia_libs() before onnxruntime loads
import transcribe_ghana_gpu_asr as G

SR = 16000
WINDOW_SECS = float(os.environ.get("WINDOW_SECS", "12"))
WINDOW = int(WINDOW_SECS * SR)
# only split when the clip is meaningfully longer than one window, so a 13s clip
# stays whole instead of becoming 12s + 1s
SPLIT_AT = int(WINDOW * 1.25)
SEARCH = int(1.0 * SR)   # +/- 1s hunt for a quiet cut point
FRAME = 320              # 20 ms energy frame


def failed_ids(code, shard):
    """ids in this shard with no phonemes: punct-only rows, plus rows the first
    pass dropped entirely (fully blank CTC output is never written)."""
    jl = Path(G.OUT) / code / (Path(shard).stem + ".jsonl")
    have, empty = set(), set()
    if jl.exists():
        for line in open(jl, encoding="utf-8"):
            r = json.loads(line)
            have.add(r["id"])
            if not (r.get("ipa") or "").strip():
                empty.add(r["id"])
    all_ids = pq.read_table(shard, columns=["id"]).column("id").to_pylist()
    return {i for i in all_ids if i in empty or i not in have}


def split_windows(a):
    """Split into <=~WINDOW chunks, cutting at the lowest-energy frame near each
    boundary so a cut falls in a pause."""
    if a.shape[0] <= SPLIT_AT:
        return [a]
    segs, pos = [], 0
    while a.shape[0] - pos > SPLIT_AT:
        target = pos + WINDOW
        lo = max(pos + WINDOW // 2, target - SEARCH)
        hi = min(a.shape[0] - FRAME, target + SEARCH)
        cut, best = target, float("inf")
        for s in range(lo, hi, FRAME):
            e = float(np.abs(a[s:s + FRAME]).mean())
            if e < best:
                best, cut = e, s + FRAME // 2
        segs.append(a[pos:cut])
        pos = cut
    segs.append(a[pos:])
    return segs


def retry_shard(task, batch_size):
    code, shard = task
    want = failed_ids(code, shard)
    if not want:
        return code, shard, 0, 0

    # one item per window; window ids keep their order for reassembly
    items = []
    for rb in pq.ParquetFile(shard).iter_batches(batch_size=512, columns=["id", "audio"]):
        for cid, ab in zip(rb.column("id").to_pylist(),
                           rb.column("audio").field("bytes").to_pylist()):
            if cid not in want or not ab:
                continue
            a = G._decode(ab)
            if a is None:
                continue
            for k, w in enumerate(split_windows(a)):
                if w.shape[0] >= 640:
                    items.append((f"{cid}#{k}", w))
    if not items:
        return code, shard, len(want), 0

    items.sort(key=lambda it: it[1].shape[0])
    out, batch = {}, []
    for wid, a in items:
        if batch and (len(batch) >= batch_size
                      or (len(batch) + 1) * a.shape[0] > G.MAX_BATCH_SAMPLES):
            out.update(G.transcribe_chunk(batch))
            batch = []
        batch.append((wid, a))
    if batch:
        out.update(G.transcribe_chunk(batch))

    # stitch windows back together in order
    merged = {}
    for wid in sorted(out, key=lambda w: (w.split("#")[0], int(w.split("#")[1]))):
        cid = wid.split("#")[0]
        merged.setdefault(cid, []).extend(out[wid])

    dst = Path(G.OUT) / code
    dst.mkdir(parents=True, exist_ok=True)
    out_f = dst / f"zz-retry-{Path(shard).stem}.jsonl"
    recovered = 0
    with open(out_f, "w", encoding="utf-8") as fh:
        for cid, units in merged.items():
            ipa = " ".join(u for u in units if not G._is_punct(u))
            if not ipa.strip():
                continue  # still no phonemes: leave the original row alone
            recovered += 1
            fh.write(json.dumps({"id": cid, "ipa": ipa,
                                 "ipa_punct": " ".join(units)},
                                ensure_ascii=False) + "\n")
    if recovered == 0:
        os.remove(out_f)
    return code, shard, len(want), recovered


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--codes", nargs="*", default=None)
    args = ap.parse_args()

    tasks = []
    for code in sorted(os.listdir(G.BASE)):
        d = os.path.join(G.BASE, code)
        if not os.path.isdir(d):
            continue
        if args.codes and code not in args.codes:
            continue
        for f in sorted(glob.glob(os.path.join(d, "*.parquet"))):
            tasks.append((code, f))
    print(f"[retry] {len(tasks)} shards to scan, window={WINDOW_SECS}s, "
          f"{args.workers} workers", flush=True)

    t0, done, n_want, n_rec = time.time(), 0, 0, 0
    lock = threading.Lock()

    def report():
        while True:
            time.sleep(60)
            with lock:
                el = time.time() - t0
                rate = done / el if el else 0
                eta = (len(tasks) - done) / rate / 60 if rate else float("inf")
                print(f"[retry] {done}/{len(tasks)} shards, {n_rec}/{n_want} recovered, "
                      f"{el/60:.1f}min, ETA {eta:.0f}min", flush=True)

    threading.Thread(target=report, daemon=True).start()

    fn = partial(retry_shard, batch_size=args.batch)
    with mp.Pool(args.workers, initializer=G.worker_init, maxtasksperchild=1) as pool:
        for code, shard, want, rec in pool.imap_unordered(fn, tasks):
            with lock:
                done += 1
                n_want += want
                n_rec += rec
    print(f"[retry] DONE {n_rec}/{n_want} clips recovered "
          f"({100*n_rec/max(n_want,1):.1f}%) in {(time.time()-t0)/60:.1f}min", flush=True)


if __name__ == "__main__":
    main()
