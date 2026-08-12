"""Transcribe English_eng audio to IPA with ghananlpcommunity/xlsr-twi-codeswitch-ipa.

A Wav2Vec2 CTC phoneme recogniser fine-tuned on Ghanaian English-Twi code-switched
speech: English audio is phonemised under Twi phonology, matching the accent in the
ghana-english-tts corpus (Apache-2.0, no gated/AGPL dependency).

GPU single-process: measured ~375x realtime on H200 (batch 12, bf16 autocast), so
200h transcribes in ~30 min. Output JSONL per shard, same schema as the Ghanaian
run:  ASR_IPA/English_eng/<shard_stem>.jsonl  ->  {"id", "ipa", "ipa_punct"}

Usage:
    python transcribe_english_codeswitch_asr.py [--shards N]
"""
import argparse
import glob
import io
import json
import os
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import pyarrow.parquet as pq
from transformers import Wav2Vec2ForCTC, Wav2Vec2FeatureExtractor
from huggingface_hub import hf_hub_download

MODEL = "ghananlpcommunity/xlsr-twi-codeswitch-ipa"
SRC = os.environ.get("EN_AUDIO", "/mnt/volume_d2wey28/data/ghana-speech/English_eng")
OUT = os.environ.get("ASR_IPA_OUT", "/mnt/volume_d2wey28/data/ghana-speech-ASR-IPA")
MIN_SAMPLES = 640
BATCH_BUDGET = int(os.environ.get("BATCH_BUDGET", "1500000"))  # total padded samples


def ctc_decode(ids, inv):
    """Greedy CTC: collapse runs, drop blank (id 0)."""
    out, prev = [], None
    for i in ids:
        if i != prev and i != 0:
            out.append(inv[i])
        prev = i
    return " ".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", type=int, default=0, help="0 = all")
    args = ap.parse_args()

    fe = Wav2Vec2FeatureExtractor.from_pretrained(MODEL)
    model = Wav2Vec2ForCTC.from_pretrained(MODEL).eval().cuda()
    vocab = json.load(open(hf_hub_download(MODEL, "vocab.json")))
    inv = {int(i): u for u, i in vocab.items()}
    print(f"[en-asr] model loaded ({len(vocab)} tokens), 16kHz, GPU", flush=True)

    shards = sorted(glob.glob(os.path.join(SRC, "*.parquet")))
    if args.shards:
        shards = shards[:args.shards]
    total = len(shards)
    t0 = time.time()
    done = 0
    audio_secs = 0.0

    for f in shards:
        stem = Path(f).stem
        dst = Path(OUT) / "English_eng"
        dst.mkdir(parents=True, exist_ok=True)
        out_f = dst / f"{stem}.jsonl"
        if out_f.exists():
            done += 1
            continue
        rows = pq.read_table(f, columns=["id", "audio", "duration"]).to_pydict()
        items = []
        for r_id, ab, dur in zip(rows["id"], rows["audio"], rows["duration"]):
            try:
                a, sr = sf.read(io.BytesIO(ab["bytes"]), dtype="float32")
            except Exception:
                continue
            if a.ndim > 1:
                a = a.mean(axis=1)
            if a.shape[0] >= MIN_SAMPLES:
                items.append((r_id, a))
        items.sort(key=lambda it: it[1].shape[0])

        out = {}
        batch, samples = [], 0
        for i in range(len(items)):
            batch.append(i)
            samples += items[i][1].shape[0]
            if samples >= BATCH_BUDGET or len(batch) >= 64 or i == len(items) - 1:
                sub = [items[j] for j in batch]
                xs = fe([a for _, a in sub], sampling_rate=16000,
                        padding=True, return_tensors="pt")
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(input_values=xs.input_values.cuda(),
                                   attention_mask=xs.attention_mask.cuda()).logits
                ids = logits.argmax(-1).cpu().tolist()
                for (cid, _a), row in zip(sub, ids):
                    out[cid] = ctc_decode(row, inv)
                batch, samples = [], 0

        with open(out_f, "w", encoding="utf-8") as fh:
            for r_id in rows["id"]:
                ipa = out.get(r_id)
                if ipa:
                    fh.write(json.dumps({"id": r_id, "ipa": ipa, "ipa_punct": ipa},
                                        ensure_ascii=False) + "\n")
        done += 1
        audio_secs += sum(items[i][1].shape[0] / 16000 for i in range(len(items)))
        el = time.time() - t0
        rate = audio_secs / el if el else 0
        print(f"[en-asr] {done}/{total} shards | {audio_secs/3600:.1f}h "
              f"in {el/60:.1f}min ({rate:.0f}x realtime)", flush=True)

    print(f"[en-asr] DONE {done}/{total} shards in {(time.time()-t0)/60:.1f}min", flush=True)


if __name__ == "__main__":
    main()
