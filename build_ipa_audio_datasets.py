"""Build the audio+text+IPA companion to the VoxCPM2 latent datasets.

The latent datasets carry `feat` (AudioVAE latents) and no audio, which makes them
useless for listening, for spot-checking transcripts, or for training anything that
is not VoxCPM2. This produces the human-inspectable twin: the same clips, with
**audio**, the **original orthography**, and the **IPA sequence** side by side.

Same clips as the latents — the exact 418,265 that survived the quality filter, with
their `split` — so a row here matches a row there one-for-one. Selection is driven by
the latent parquets' `id` column and matched against each audio shard **in row order**,
which handles the ~2.7% of source rows that repeat an id (matching by id alone would
duplicate or drop those).

Audio is re-encoded WAV -> **FLAC** (lossless, ~45% smaller, and what the Hub's audio
viewer expects). Nothing about the samples changes.

Columns: id, audio{bytes,path}, text (orthography), ipa, duration, language,
dataset_id, split.

Usage:
    python build_ipa_audio_datasets.py [--workers 10] [--code Akuapem_Twi_twi]
"""
import argparse, glob, io, os, time
import multiprocessing as mp

import numpy as np
import pyarrow as pa, pyarrow.parquet as pq
import soundfile as sf

LAT = os.environ.get("V2_LAT_OUT", "/mnt/volume_d2wey28/data/voxcpm2-ipa-latents-asr")
GHANA = "/mnt/volume_d2wey28/data/ghana-speech"
OUT = os.environ.get("IPA_AUDIO_OUT", "/mnt/volume_d2wey28/data/ghana-speech-ipa-audio")
SR = 16000


def to_flac(wav_bytes):
    """WAV bytes -> FLAC bytes, samples untouched."""
    a, sr = sf.read(io.BytesIO(wav_bytes), dtype="int16")
    buf = io.BytesIO()
    sf.write(buf, a, sr, format="FLAC")
    return buf.getvalue(), a.shape[0] / sr


def build_shard(lat_f, code):
    audio_f = os.path.join(GHANA, code, os.path.basename(lat_f).split("__", 1)[1])
    if not os.path.exists(audio_f):
        return dict(file=os.path.basename(lat_f), stale=True)
    out_f = os.path.join(OUT, os.path.basename(lat_f))
    if os.path.exists(out_f):
        return dict(file=os.path.basename(lat_f), skipped=True)

    lat = pq.read_table(lat_f, columns=["id", "text", "raw_text", "dataset_id", "split"])
    want = lat.column("id").to_pylist()
    ipa = lat.column("text").to_pylist()
    raw = lat.column("raw_text").to_pylist()
    dids = lat.column("dataset_id").to_pylist()
    splits = lat.column("split").to_pylist()

    # walk the audio shard in row order, consuming the expected id sequence; a
    # repeated id therefore lands on the right occurrence
    got = {}
    p = 0
    for rb in pq.ParquetFile(audio_f).iter_batches(batch_size=256, columns=["id", "audio"]):
        ids = rb.column("id").to_pylist()
        blobs = rb.column("audio").field("bytes").to_pylist()
        for r_id, ab in zip(ids, blobs):
            if p >= len(want):
                break
            if r_id != want[p] or not ab:
                continue
            try:
                got[p] = to_flac(ab)
            except Exception:
                got[p] = None
            p += 1
        if p >= len(want):
            break

    keep = [k for k in range(len(want)) if got.get(k)]
    if not keep:
        return dict(file=os.path.basename(lat_f), rows=len(want), written=0,
                    matched=p, missing=len(want))

    tmp_f = out_f + ".tmp"
    pq.write_table(pa.table({
        "id": pa.array([want[k] for k in keep], type=pa.string()),
        "audio": pa.array(
            [{"bytes": got[k][0], "path": f"{want[k]}.flac"} for k in keep],
            type=pa.struct([("bytes", pa.binary()), ("path", pa.string())])),
        "text": pa.array([raw[k] for k in keep], type=pa.string()),
        "ipa": pa.array([ipa[k] for k in keep], type=pa.string()),
        "duration": pa.array([got[k][1] for k in keep], type=pa.float64()),
        "language": pa.array([code] * len(keep), type=pa.string()),
        "dataset_id": pa.array([dids[k] for k in keep], type=pa.int32()),
        "split": pa.array([splits[k] for k in keep], type=pa.string()),
    }), tmp_f)
    os.replace(tmp_f, out_f)
    return dict(file=os.path.basename(lat_f), rows=len(want), written=len(keep),
                matched=p, missing=len(want) - len(keep))


def build_config(code):
    stats = []
    for f in sorted(glob.glob(os.path.join(LAT, f"{code}__*.parquet"))):
        try:
            stats.append(build_shard(f, code))
        except Exception as e:
            stats.append(dict(file=os.path.basename(f), error=f"{type(e).__name__}: {e}"))
    return code, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", default=None)
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()

    os.makedirs(OUT, exist_ok=True)
    codes = [args.code] if args.code else sorted(
        {os.path.basename(f).split("__")[0] for f in glob.glob(os.path.join(LAT, "*.parquet"))}
    )
    print(f"[audio] {len(codes)} configs, lat={LAT} out={OUT}", flush=True)

    t0 = time.time()
    tot = dict(rows=0, written=0, missing=0)
    errs = []
    with mp.Pool(args.workers) as pool:
        for code, stats in pool.imap_unordered(build_config, codes):
            for s in stats:
                if "error" in s:
                    errs.append(f"{code}/{s['file']}: {s['error']}")
                    continue
                for k in tot:
                    if k in s:
                        tot[k] += s[k]
            print(f"[audio] {code}: {sum(s.get('written',0) for s in stats)} clips, "
                  f"{(time.time()-t0)/60:.1f}min", flush=True)

    print(f"\n[audio] rows={tot['rows']} written={tot['written']} missing={tot['missing']} "
          f"in {(time.time()-t0)/60:.1f}min", flush=True)
    for e in errs[:20]:
        print(f"  [error] {e}", flush=True)


if __name__ == "__main__":
    main()
