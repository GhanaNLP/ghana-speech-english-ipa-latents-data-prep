"""Attach `ghana-ipa-asr batch` IPA back onto the audio dataset it was transcribed from.

The transcriber writes a *sidecar* — one parquet per shard with `shard`, `row`, `ipa`,
no audio — so it never republishes waveforms. This joins a sidecar back onto its source
shards to produce a publishable dataset carrying audio + the original transcript + IPA.

Join is on **(shard, row)**, the transcriber's own provenance keys, so it holds even when
a dataset has no id column or repeats ids.

Audio is re-encoded to FLAC by default: lossless, roughly half the bytes of 16-bit WAV,
and what the Hub's audio viewer expects. `--keep-audio` passes the original bytes through
untouched instead.

Usage:
    python build_ipa_from_sidecar.py \
        --data  /path/to/source/shards \
        --sidecar /path/to/asr/out \
        --out   /path/to/output \
        --text-col transcription
"""
import argparse, glob, io, os, time
import multiprocessing as mp
from functools import partial

import pyarrow as pa, pyarrow.parquet as pq
import soundfile as sf

PUNCT = set(".,;:!?()/—–")


def to_flac(wav_bytes):
    a, sr = sf.read(io.BytesIO(wav_bytes), dtype="int16")
    buf = io.BytesIO()
    sf.write(buf, a, sr, format="FLAC")
    return buf.getvalue(), a.shape[0] / sr, sr


def probe(wav_bytes):
    i = sf.info(io.BytesIO(wav_bytes))
    return i.frames / i.samplerate, i.samplerate


def build_shard(src, sidecar_dir, out_dir, text_col, audio_col, keep_audio, min_rate):
    name = os.path.basename(src)
    side = os.path.join(sidecar_dir, os.path.splitext(name)[0] + ".parquet")
    out_f = os.path.join(out_dir, name)
    if not os.path.exists(side):
        return dict(shard=name, missing_sidecar=True)
    if os.path.exists(out_f):
        return dict(shard=name, skipped=True)

    s = pq.read_table(side, columns=["row", "ipa"])
    ipa_by_row = dict(zip(s.column("row").to_pylist(), s.column("ipa").to_pylist()))

    t = pq.read_table(src)
    have_text = text_col in t.schema.names
    audio = t.column(audio_col).to_pylist()
    texts = t.column(text_col).to_pylist() if have_text else [None] * len(audio)

    ids, blobs, paths, out_text, out_ipa, durs = [], [], [], [], [], []
    n_empty = n_sparse = 0
    for row, (a, txt) in enumerate(zip(audio, texts)):
        ipa = (ipa_by_row.get(row) or "").strip()
        units = [u for u in ipa.split() if u not in PUNCT]
        if not units:
            n_empty += 1
            continue
        raw = a["bytes"] if isinstance(a, dict) else a
        if not raw:
            n_empty += 1
            continue
        try:
            if keep_audio:
                dur, _ = probe(raw)
                blob = raw
            else:
                blob, dur, _ = to_flac(raw)
        except Exception:
            n_empty += 1
            continue
        if dur > 0 and len(units) / dur < min_rate:
            n_sparse += 1
            continue
        p = (a.get("path") if isinstance(a, dict) else None) or f"{os.path.splitext(name)[0]}_{row:06d}.wav"
        ids.append(os.path.splitext(os.path.basename(p))[0])
        paths.append(os.path.splitext(os.path.basename(p))[0] + ("" if keep_audio else ".flac"))
        blobs.append(blob)
        out_text.append(txt)
        out_ipa.append(ipa)
        durs.append(dur)

    if not ids:
        return dict(shard=name, rows=len(audio), written=0, empty=n_empty, sparse=n_sparse)

    cols = {
        "id": pa.array(ids, type=pa.string()),
        "audio": pa.array([{"bytes": b, "path": p} for b, p in zip(blobs, paths)],
                          type=pa.struct([("bytes", pa.binary()), ("path", pa.string())])),
        "ipa": pa.array(out_ipa, type=pa.string()),
        "duration": pa.array(durs, type=pa.float64()),
    }
    if have_text:
        cols[text_col] = pa.array(out_text, type=pa.string())
    order = ["id", "audio"] + ([text_col] if have_text else []) + ["ipa", "duration"]

    tmp_f = out_f + ".tmp"
    # 100-row groups keep the Hub viewer's first fetch small even with 30 s clips
    pq.write_table(pa.table({k: cols[k] for k in order}), tmp_f, row_group_size=100)
    os.replace(tmp_f, out_f)
    return dict(shard=name, rows=len(audio), written=len(ids), empty=n_empty, sparse=n_sparse)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="source parquet shards")
    ap.add_argument("--sidecar", required=True, help="ghana-ipa-asr batch output dir")
    ap.add_argument("--out", required=True)
    ap.add_argument("--text-col", default="text")
    ap.add_argument("--audio-col", default="audio")
    ap.add_argument("--keep-audio", action="store_true", help="skip the FLAC re-encode")
    ap.add_argument("--min-rate", type=float, default=2.0,
                    help="drop rows under this phoneme/sec rate (0 disables)")
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    shards = sorted(glob.glob(os.path.join(args.data, "*.parquet")))
    print(f"[sidecar-build] {len(shards)} shards -> {args.out}", flush=True)

    fn = partial(build_shard, sidecar_dir=args.sidecar, out_dir=args.out,
                 text_col=args.text_col, audio_col=args.audio_col,
                 keep_audio=args.keep_audio, min_rate=args.min_rate)
    t0 = time.time()
    tot = dict(rows=0, written=0, empty=0, sparse=0)
    no_side = 0
    with mp.Pool(args.workers) as pool:
        for i, st in enumerate(pool.imap_unordered(fn, shards), 1):
            if st.get("missing_sidecar"):
                no_side += 1
                continue
            for k in tot:
                if k in st:
                    tot[k] += st[k]
            if i % 20 == 0:
                print(f"[sidecar-build] {i}/{len(shards)} shards, {tot['written']} clips, "
                      f"{(time.time()-t0)/60:.1f}min", flush=True)
    print(f"\n[sidecar-build] rows={tot['rows']} written={tot['written']} "
          f"dropped: empty={tot['empty']} sparse={tot['sparse']} "
          f"| shards without sidecar: {no_side} | {(time.time()-t0)/60:.1f}min", flush=True)


if __name__ == "__main__":
    main()
