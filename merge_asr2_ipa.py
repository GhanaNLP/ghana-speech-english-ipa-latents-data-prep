"""Merge `ghana-ipa-asr batch` output into ghana-speech-IPA parquets.

Replaces merge_asr_ipa.py, which read the JSONL written by the superseded
transcribe_ghana_gpu_asr.py. The batch tool writes one parquet per shard instead, with
`shard`, `row`, `ipa` and `ipa_units` columns.

The join is on **(shard, row)**, not on the tool's `id`: that id is derived from the audio
struct's `path` field, whereas everything downstream keys off the source parquet's own `id`
column. Row order is preserved by the transcriber, so (shard, row) maps back exactly, and it
stays correct even where a config repeats ids.

`ipa_units` keeps the units unsplit, so punctuation can be separated without re-tokenising
a string — `kʰ` and `k͡p` are multi-character units and must never be split by character.

Writes ghana-speech-IPA/<code>/train-00000-of-00001.parquet with columns
id, ipa_phonemes_spaced_punct, ipa_phonemes_spaced — the layout the latent relabel expects.

Usage:
    python merge_asr2_ipa.py [--code Akuapem_Twi_twi]
"""
import argparse, glob, os, unicodedata
from pathlib import Path

import pyarrow as pa, pyarrow.parquet as pq

GHANA = "/mnt/volume_d2wey28/data/ghana-speech"
ASR2 = os.environ.get("ASR2_DIR", "/mnt/volume_d2wey28/data/ghana-speech-ASR-IPA2")
IPA = "/mnt/volume_d2wey28/data/ghana-speech-IPA"


def is_punct(u: str) -> bool:
    return len(u) == 1 and unicodedata.category(u).startswith("P")


def source_ids(code: str) -> dict[str, list[str]]:
    """shard filename -> its `id` column, in row order."""
    out = {}
    for f in sorted(glob.glob(os.path.join(GHANA, code, "*.parquet"))):
        out[os.path.basename(f)] = pq.read_table(f, columns=["id"]).column("id").to_pylist()
    return out


def merge(code: str) -> int:
    files = sorted(glob.glob(os.path.join(ASR2, code, "*.parquet")))
    if not files:
        print(f"[merge2] {code}: no ASR output, skipping", flush=True)
        return 0
    ids_by_shard = source_ids(code)

    recs: dict[str, tuple[str, str]] = {}
    missing_shard = bad_row = 0
    for f in files:
        t = pq.read_table(f, columns=["shard", "row", "ipa_units"])
        shards = t.column("shard").to_pylist()
        rows = t.column("row").to_pylist()
        units_col = t.column("ipa_units").to_pylist()
        for shard, row, units in zip(shards, rows, units_col):
            ids = ids_by_shard.get(shard)
            if ids is None:
                missing_shard += 1
                continue
            if row >= len(ids):
                bad_row += 1
                continue
            units = list(units or [])
            if not units:
                continue
            recs[ids[row]] = (" ".join(units),
                              " ".join(u for u in units if not is_punct(u)))

    if not recs:
        print(f"[merge2] {code}: no usable rows", flush=True)
        return 0

    ids = sorted(recs)
    dst = Path(IPA) / code
    dst.mkdir(parents=True, exist_ok=True)
    out_f = dst / "train-00000-of-00001.parquet"
    tmp_f = str(out_f) + ".tmp"
    pq.write_table(pa.table({
        "id": pa.array(ids, type=pa.string()),
        "ipa_phonemes_spaced_punct": pa.array([recs[i][0] for i in ids], type=pa.string()),
        "ipa_phonemes_spaced": pa.array([recs[i][1] for i in ids], type=pa.string()),
    }), tmp_f)
    os.replace(tmp_f, out_f)
    # anything else in the dir is from an older pass and must not linger
    for old in glob.glob(str(dst / "*.parquet")):
        if os.path.basename(old) != "train-00000-of-00001.parquet":
            os.remove(old)

    warn = ""
    if missing_shard or bad_row:
        warn = f"  [warn] unmatched shard={missing_shard} row_out_of_range={bad_row}"
    print(f"[merge2] {code}: {len(ids)} clips -> {out_f}{warn}", flush=True)
    return len(ids)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", default=None)
    args = ap.parse_args()
    codes = [args.code] if args.code else sorted(
        d for d in os.listdir(ASR2) if os.path.isdir(os.path.join(ASR2, d))
    )
    total = sum(merge(c) for c in codes)
    print(f"[merge2] DONE {total} clips across {len(codes)} configs", flush=True)


if __name__ == "__main__":
    main()
