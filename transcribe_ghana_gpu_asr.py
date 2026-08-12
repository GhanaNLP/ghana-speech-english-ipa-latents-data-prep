"""Transcribe ghana-speech audio to IPA phonemes on GPU with the fp32 CTC model.

Drives the same model ghana-ipa-asr wraps (omnilingual 300M CTC, export/model.onnx)
directly through onnxruntime-gpu instead of sherpa-onnx, whose pip wheel has no CUDA
build (silently falls back to CPU). The H200 GPU runs the fp32 model ~100x faster than
the int8 CPU build, so the 533-shard Ghanaian corpus stops being a ~51h bottleneck.

The model graph takes raw float32 PCM: input `x` [N, num_samples], output
`logits` [N, num_frames, 176]. CTC greedy decoding (blank = token 0) mirrors exactly
what ghana_ipa_asr.Transcript does, so the JSONL rows are format-identical:
    {"id": ..., "ipa": "...", "ipa_punct": "..."}   (spaced; ipa_punct keeps punct)

Resumable: shards with an existing, complete JSONL are skipped (pass --force to
overwrite). Usage mirrors transcribe_ghana_asr.py:
    python transcribe_ghana_gpu_asr.py [--workers 8] [--batch 64] [--codes ...]
"""
import argparse
import ctypes
import glob
import io
import json
import multiprocessing as mp
import os
import site
import threading
import time
import unicodedata
from functools import partial
from pathlib import Path

_NVIDIA_LIB_ORDER = [
    "cuda_runtime", "nvjitlink", "cublas", "cufft", "curand", "cusparse",
    "cuda_nvrtc", "cudnn", "cusolver", "cusparselt", "cufile", "nccl",
    "cuda_cupti", "nvshmem", "nvtx",
]


def _setup_nvidia_libs():
    """Make the venv's nvidia pip packages (cublas/cudnn/...) visible to the loader.

    glibc caches LD_LIBRARY_PATH at process start, so setting os.environ from inside
    python has no effect on later dlopens. Instead we dlopen every nvidia .so by full
    path with RTLD_GLOBAL (in dependency order), so onnxruntime's CUDA provider can
    resolve its cudnn/cublas dependencies. Must run before onnxruntime is imported.
    """
    if os.environ.get("_ORT_NVIDIA_LIBS_SET"):
        return
    dirs: dict[str, str] = {}
    for sp in site.getsitepackages():
        for d in glob.glob(os.path.join(sp, "nvidia", "*", "lib")):
            dirs[Path(d).parent.name] = d
    for name in _NVIDIA_LIB_ORDER:
        if name not in dirs:
            continue
        for so in sorted(glob.glob(os.path.join(dirs[name], "*.so*"))):
            try:
                ctypes.CDLL(so, mode=ctypes.RTLD_GLOBAL)
            except OSError:
                pass
    os.environ["_ORT_NVIDIA_LIBS_SET"] = "1"


_setup_nvidia_libs()

import numpy as np
import onnxruntime as ort
import pyarrow.parquet as pq
import soundfile as sf

BASE = "/mnt/volume_d2wey28/data/ghana-speech"
OUT = os.environ.get("ASR_IPA_OUT", "/mnt/volume_d2wey28/data/ghana-speech-ASR-IPA")
MODEL = "/mnt/volume_d2wey28/projects/ghana-phoneme-asr/export/model.onnx"
TOKENS = "/mnt/volume_d2wey28/projects/ghana-phoneme-asr/export/tokens.txt"
BLANK = 0

_S = None
_TOKS = None

# cuDNN's conv descriptor rejects batches whose padded total (b x maxlen) exceeds
# ~21M samples, and the conformer's quadratic self-attention inflates memory for
# long clips — keep batches small so a worker's arena stays bounded.
MAX_BATCH_SAMPLES = 4_000_000


def _load_tokens():
    with open(TOKENS, encoding="utf-8") as fh:
        return {int(sym): tok for tok, sym in
                (line.split() for line in fh)}


def _is_punct(u: str) -> bool:
    return len(u) == 1 and unicodedata.category(u).startswith("P")


def _ctc_greedy(ids: np.ndarray) -> list[str]:
    """Collapse the argmax path: drop repeats and blanks, map ids to tokens."""
    toks = _TOKS
    out = []
    prev = -1
    for t in ids.tolist():
        if t == BLANK:
            prev = -1
            continue
        if t == prev:
            continue
        prev = t
        out.append(toks[t])
    return out


def _decode(ab: bytes):
    try:
        a, sr = sf.read(io.BytesIO(ab), dtype="float32")
    except Exception:
        return None
    if a.ndim > 1:
        a = a.mean(axis=1)
    # drop clips too short for the CTC feature extractor (< 40 ms), matching the
    # precompute's hop-length floor so ASR coverage == latent coverage.
    return a if a.shape[0] >= 640 else None


def worker_init():
    global _S, _TOKS
    _TOKS = _load_tokens()
    so = ort.SessionOptions()
    # extend the CUDA arena only as requested, so long-clip batches don't leave the
    # arena cached huge (one worker ballooned to ~130 GB with the default policy)
    so.add_session_config_entry("session.use_arena_extend_strategy", "1")
    _S = ort.InferenceSession(
        MODEL, so, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])


def transcribe_chunk(chunk):
    """Run one padded batch; bisect on failure so one bad clip can't kill a batch
    (cuDNN occasionally rejects a Conv shape, and short clips can break the
    feature-extractor conv)."""
    try:
        items = sorted(chunk, key=lambda it: it[1].shape[0])
        maxlen = items[-1][1].shape[0]
        x = np.zeros((len(items), maxlen), dtype=np.float32)
        for i, (_, a) in enumerate(items):
            x[i, :a.shape[0]] = a
        logits = _S.run(None, {"x": x})[0]
        out = {}
        for (cid, _), path in zip(items, logits):
            units = _ctc_greedy(path.argmax(-1))
            out[cid] = units
        return out
    except Exception:
        if len(chunk) == 1:
            return {}
        mid = len(chunk) // 2
        return {**transcribe_chunk(chunk[:mid]), **transcribe_chunk(chunk[mid:])}


def transcribe_shard(task: tuple[str, str], batch_size: int) -> tuple[str, str, int]:
    code, shard = task
    rows = pq.read_table(shard, columns=["id", "audio"]).to_pylist()
    items = []
    for r in rows:
        a = _decode(r["audio"]["bytes"])
        if a is not None:
            items.append((r["id"], a))
    items.sort(key=lambda it: it[1].shape[0])  # duration-sorted batches
    out = {}
    batch = []
    batch_len = 0
    for cid, a in items:
        # cap by count and by padded total samples (cuDNN conv descriptor limit)
        if batch and (len(batch) >= batch_size
                      or (len(batch) + 1) * a.shape[0] > MAX_BATCH_SAMPLES):
            out.update(transcribe_chunk(batch))
            batch, batch_len = [], 0
        batch.append((cid, a))
        batch_len = max(batch_len, a.shape[0])
    if batch:
        out.update(transcribe_chunk(batch))
    dst = Path(OUT) / code
    dst.mkdir(parents=True, exist_ok=True)
    out_f = dst / (Path(shard).stem + ".jsonl")
    with open(out_f, "w", encoding="utf-8") as fh:
        for r in rows:
            units = out.get(r["id"])
            if units:
                ipa = " ".join(u for u in units if not _is_punct(u))
                fh.write(json.dumps({"id": r["id"],
                                     "ipa": ipa,
                                     "ipa_punct": " ".join(units)},
                                    ensure_ascii=False) + "\n")
    return code, shard, len(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--codes", nargs="*", default=None)
    ap.add_argument("--force", action="store_true", help="overwrite existing JSONLs")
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
            if os.path.exists(out_f) and not args.force:
                continue
            tasks.append((code, f))
    print(f"[asr-gpu] {len(tasks)} shards to transcribe, {args.workers} workers", flush=True)
    if not tasks:
        print("[asr-gpu] nothing to do", flush=True)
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
                print(f"[asr-gpu] {done}/{len(tasks)} shards, {el/60:.1f}min, "
                      f"ETA {eta:.0f}min", flush=True)

    threading.Thread(target=report, daemon=True).start()

    fn = partial(transcribe_shard, batch_size=args.batch)
    # one task per child: onnxruntime's CUDA allocator holds freed blocks (and leaks
    # with dynamic shapes), so recycle the process every shard to return GPU memory.
    with mp.Pool(args.workers, initializer=worker_init, maxtasksperchild=1) as pool:
        for code, shard, n in pool.imap_unordered(fn, tasks):
            with lock:
                done += 1
                if done % 25 == 0:
                    el = time.time() - t0
                    print(f"[asr-gpu] {code}: {n} rows, {done}/{len(tasks)} shards "
                          f"in {el/60:.1f}min", flush=True)
    print(f"[asr-gpu] DONE {done}/{len(tasks)} shards in {(time.time()-t0)/60:.1f}min", flush=True)


if __name__ == "__main__":
    main()
