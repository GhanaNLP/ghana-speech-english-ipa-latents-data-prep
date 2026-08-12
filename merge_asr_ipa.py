"""Merge ASR-IPA JSONLs into ghana-speech-IPA parquets (replace g2p labels).

The ASR models transcribe the ACTUAL audio into the same spaced-IPA convention as
ghana-g2p, so we now prefer real pronunciations over predicted ones for every
config (42 Ghanaian languages + English_eng).

For each config with ASR output (ghana-speech-ASR-IPA/<code>/*.jsonl):
  {id, ipa, ipa_punct}  ->  ghana-speech-IPA/<code>/train-00000-of-00001.parquet
  columns: id, ipa_phonemes_spaced_punct, ipa_phonemes_spaced

Old g2p parquets in the config dir are removed after the ASR parquet is written.
Configs with no ASR output yet are left untouched (resumable; re-run later picks
them up). Missing ids (untranscribed/failed clips) simply drop out of the latent
join. Prints per-config coverage vs the audio parquet clip count.

Usage:
    python merge_asr_ipa.py [--code English_eng]
"""
import glob, json, os
from pathlib import Path

import pyarrow as pa, pyarrow.parquet as pq

GHANA = "/mnt/volume_d2wey28/data/ghana-speech"
IPA = "/mnt/volume_d2wey28/data/ghana-speech-IPA"
ASR = "/mnt/volume_d2wey28/data/ghana-speech-ASR-IPA"


def audio_count(code):
    n = 0
    for f in glob.glob(os.path.join(GHANA, code, "*.parquet")):
        n += pq.ParquetFile(f).metadata.num_rows
    return n


def merge(code):
    asr_dir = os.path.join(ASR, code)
    jl = sorted(glob.glob(os.path.join(asr_dir, "*.jsonl")))
    if not jl:
        print(f"[merge] {code}: no ASR jsonl, skipping", flush=True)
        return 0
    recs = {}
    for f in jl:
        for line in open(f, encoding="utf-8"):
            r = json.loads(line)
            recs[r["id"]] = (r.get("ipa_punct") or r.get("ipa"), r.get("ipa") or r.get("ipa_punct"))
    if not recs:
        print(f"[merge] {code}: empty ASR output, skipping", flush=True)
        return 0

    ids = sorted(recs)
    ipa_p = [recs[i][0] for i in ids]
    ipa_s = [recs[i][1] for i in ids]
    dst = Path(IPA) / code
    dst.mkdir(parents=True, exist_ok=True)
    out_f = dst / "train-00000-of-00001.parquet"
    tbl = pa.table({
        "id": pa.array(ids, type=pa.string()),
        "ipa_phonemes_spaced_punct": pa.array(ipa_p, type=pa.string()),
        "ipa_phonemes_spaced": pa.array(ipa_s, type=pa.string()),
    })
    pq.write_table(tbl, out_f)
    for old in glob.glob(os.path.join(dst, "*.parquet")):
        if os.path.basename(old) != "train-00000-of-00001.parquet":
            os.remove(old)
    total = audio_count(code)
    print(f"[merge] {code}: {len(ids)}/{total} clips ({(100*len(ids)/total) if total else 0:.0f}%) "
          f"-> {out_f}", flush=True)
    return len(ids)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", default=None, help="merge one config only")
    args = ap.parse_args()
    codes = [args.code] if args.code else sorted(
        d for d in os.listdir(IPA)
        if os.path.isdir(os.path.join(IPA, d)) and d != "README.md"
    )
    for code in codes:
        merge(code)


if __name__ == "__main__":
    main()
