"""Ingest English audio + ghana-english-g2p IPA into the omniASR MIXTURE_PARQUET layout.

Target side is the *g2p* IPA, not ASR-read IPA. That is the whole point: the Ghanaian
recogniser transcribes English in a convention no g2p can reproduce (76% UER, 8.3% OOV
against ghana-english-g2p), and inference has only a g2p. Finetuning the checkpoint on g2p
targets gives a recogniser whose output convention matches what we can produce at synthesis
time, so its transcriptions are usable as TTS training text.

Mirrors scripts/ingest.py: same SCHEMA, same ogg re-encode, same length and CTC-feasibility
filters, same PUA-proxy target encoding (one codepoint per IPA unit, because char_tokenizer
segments by character). Differences: reads local parquet rather than the Hub, writes its own
corpus partition, and holds out a dev split.

Writes <out>/version=0/corpus=ghana_english/split={train,dev}/language=eng_Latn/part-*.parquet

Usage:
    python ingest_english.py [--workers 10] [--dev 500]
"""
import argparse, io, json, os, glob
import multiprocessing as mp
from functools import partial
from pathlib import Path

import numpy as np
import pyarrow as pa, pyarrow.parquet as pq
import soundfile as sf
import torch, torchaudio

GHANA = "/mnt/volume_d2wey28/data/ghana-speech/English_eng"
G2P = "/mnt/volume_d2wey28/data/ghana-speech-IPA-g2p/English_eng/train-00000-of-00001.parquet"
VOCAB = "/mnt/volume_d2wey28/projects/ghana-phoneme-asr/vocab_en/phonemes.json"
CORPUS, LANG = "ghana_english", "eng_Latn"
COLUMN = "ipa_phonemes_spaced_punct"

SR = 16_000
ROW_GROUP = 100
MAX_SECONDS = 39.0
MIN_SECONDS = 0.4
FRAME_HOP = 320

SCHEMA = pa.schema([
    ("text", pa.string()),
    ("audio_bytes", pa.list_(pa.int8())),
    ("audio_size", pa.int64()),
    ("corpus", pa.string()),
    ("split", pa.string()),
    ("language", pa.string()),
])


def to_ogg(raw):
    try:
        data, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
        wav = torch.from_numpy(data).mean(dim=1)
    except Exception:
        wav, sr = torchaudio.load(io.BytesIO(raw))
        wav = wav.mean(dim=0)
    if sr != SR:
        wav = torchaudio.functional.resample(wav, sr, SR)
    buf = io.BytesIO()
    sf.write(buf, wav.numpy(), SR, format="OGG", subtype="VORBIS")
    return buf.getvalue(), int(wav.numel())


def ctc_feasible(text, n_samples):
    """CTC needs a frame per label plus a blank between identical neighbours; targets that
    do not fit yield infinite loss rather than an error, so drop them here."""
    repeats = sum(1 for a, b in zip(text, text[1:]) if a == b)
    return n_samples // FRAME_HOP >= len(text) + repeats


def do_shard(shard, out_root, proxy, dev_ids):
    targets = {}
    t = pq.read_table(G2P, columns=["id", COLUMN])
    for i, s in zip(t.column("id").to_pylist(), t.column(COLUMN).to_pylist()):
        if s:
            targets[i] = "".join(proxy[u] for u in s.split() if u in proxy)

    out = {"train": {k: [] for k in SCHEMA.names}, "dev": {k: [] for k in SCHEMA.names}}
    stats = dict(kept=0, no_text=0, bad_length=0, ctc=0, failed=0, samples=0)
    for rb in pq.ParquetFile(shard).iter_batches(batch_size=64, columns=["id", "audio"]):
        ids = rb.column("id").to_pylist()
        blobs = rb.column("audio").field("bytes").to_pylist()
        for r_id, raw in zip(ids, blobs):
            text = targets.get(r_id)
            if not text:
                stats["no_text"] += 1
                continue
            if not raw:
                stats["failed"] += 1
                continue
            try:
                ogg, n = to_ogg(raw)
            except Exception:
                stats["failed"] += 1
                continue
            if not (MIN_SECONDS <= n / SR <= MAX_SECONDS):
                stats["bad_length"] += 1
                continue
            if not ctc_feasible(text, n):
                stats["ctc"] += 1
                continue
            split = "dev" if r_id in dev_ids else "train"
            r = out[split]
            r["text"].append(text)
            # int8 is signed: reinterpret rather than iterating bytes (0..255 overflows)
            r["audio_bytes"].append(np.frombuffer(ogg, dtype=np.int8))
            r["audio_size"].append(n)
            r["corpus"].append(CORPUS)
            r["split"].append(split)
            r["language"].append(LANG)
            stats["kept"] += 1
            stats["samples"] += n

    stem = Path(shard).stem
    for split, rows in out.items():
        if not rows["text"]:
            continue
        dest = Path(out_root) / f"version=0/corpus={CORPUS}/split={split}/language={LANG}"
        dest.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.table(rows, schema=SCHEMA), dest / f"part-{stem}.parquet",
                       row_group_size=ROW_GROUP, compression="zstd")
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/mnt/volume_d2wey28/projects/ghana-phoneme-asr/data_en")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--dev", type=int, default=500)
    args = ap.parse_args()

    proxy = json.loads(Path(VOCAB).read_text())["proxy"]
    all_ids = pq.read_table(G2P, columns=["id"]).column("id").to_pylist()
    # deterministic hold-out: every Nth id, so dev spans the corpus rather than one shard
    step = max(1, len(all_ids) // args.dev)
    dev_ids = set(all_ids[::step][:args.dev])
    print(f"[ingest-en] {len(all_ids)} labelled clips | dev held out: {len(dev_ids)}", flush=True)

    shards = sorted(glob.glob(os.path.join(GHANA, "*.parquet")))
    fn = partial(do_shard, out_root=args.out, proxy=proxy, dev_ids=dev_ids)
    tot = dict(kept=0, no_text=0, bad_length=0, ctc=0, failed=0, samples=0)
    with mp.Pool(args.workers) as pool:
        for i, st in enumerate(pool.imap_unordered(fn, shards), 1):
            for k in tot:
                tot[k] += st[k]
            if i % 10 == 0:
                print(f"[ingest-en] {i}/{len(shards)} shards, {tot['kept']} clips", flush=True)

    hours = tot["samples"] / SR / 3600
    print(f"\n[ingest-en] kept {tot['kept']} clips ({hours:.1f} h) | dropped: "
          f"no_text={tot['no_text']} bad_length={tot['bad_length']} "
          f"ctc_infeasible={tot['ctc']} decode_failed={tot['failed']}")

    dist = Path(args.out) / "language_distribution.tsv"
    dist.write_text(f"corpus\tlanguage\thours\n{CORPUS}\t{LANG}\t{hours:.4f}\n")
    print(f"[ingest-en] wrote {dist}")


if __name__ == "__main__":
    main()
