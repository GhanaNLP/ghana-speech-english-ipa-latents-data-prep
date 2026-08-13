"""Finetune the Ghanaian CTC checkpoint on English with ghana-english-g2p targets.

Purpose: produce a recogniser whose English output is in the *g2p* convention, so its
transcriptions can serve as TTS training text that inference can actually reproduce. The
Ghanaian model transcribes English its own way (76% UER against g2p, 8.3% OOV), and at
synthesis time there is no ASR — only a g2p — so ASR-read English is undriveable.

Why a bespoke loop rather than the omnilingual-asr recipe: that recipe is a fairseq2 library
driven by a runner we could not locate (no console script, no `python -m fairseq2`, no main
in recipe.py). Every piece it would give us we already have and have exercised today —
model loading, the normalisation contract, padded-sample batching — so the loop is smaller
than the config would have been.

What it preserves from the recipe (ctc-ghana-ipa.yaml):
  - per-utterance input normalisation (`normalize_audio: true`) via frontend.normalize_padded_
  - bf16 autocast, AdamW at 1e-5, encoder unfrozen from step 0
  - batches budgeted by *padded* samples rather than row count

Ids matter: targets use vocab_en/tokens.txt, whose ids for the 172 original units are
unchanged from the checkpoint's vocab (verified by build_en_vocab.py), so 55 of the 70
English phonemes inherit trained output rows and only the appended ones start cold. The
9812-wide head means no parameter shape changes.

Usage:
    python finetune_english_ctc.py --steps 6000 --out runs/en_ctc
"""
from __future__ import annotations

import argparse, io, json, math, os, random, sys, time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch

sys.path.insert(0, "/mnt/volume_d2wey28/projects/ipa-asr-merged/src")
from ghana_ipa_asr.batch import load_model, make_batches  # noqa: E402
from ghana_ipa_asr.frontend import normalize_padded_  # noqa: E402

ASR = Path("/mnt/volume_d2wey28/projects/ghana-phoneme-asr")
AUDIO = Path("/mnt/volume_d2wey28/data/ghana-speech/English_eng")
G2P = Path("/mnt/volume_d2wey28/data/ghana-speech-IPA-g2p/English_eng/train-00000-of-00001.parquet")
SR, FRAME_HOP, BLANK = 16_000, 320, 0
MAX_SECONDS, MIN_SECONDS = 39.0, 0.4


def load_vocab():
    ids = {}
    for line in (ASR / "vocab_en" / "tokens.txt").read_text(encoding="utf-8").splitlines():
        if line.strip():
            sym, i = line.rsplit(" ", 1)
            ids[sym] = int(i)
    return ids


def ctc_feasible(n_labels, n_repeats, n_samples):
    return n_samples // FRAME_HOP >= n_labels + n_repeats


def proxy_to_id(vocab):
    """PUA proxy codepoint -> output id.

    The ingested `text` column stores one Private Use Area codepoint per IPA unit (that is
    how char_tokenizer keeps `kʰ` atomic), so decode through the proxy map rather than
    re-reading the g2p parquet.
    """
    spec = json.loads((ASR / "vocab_en" / "phonemes.json").read_text())
    return {c: vocab[u] for u, c in spec["proxy"].items() if u in vocab}


class Batcher:
    """Padded-sample-budgeted batches, read sequentially with a shuffle buffer.

    Random access per clip would re-read a whole 100-row row group to use one row, so the
    reader walks row groups in order and shuffles inside a buffer instead — the same
    approach as the recipe's example_shuffle_window.
    """

    def __init__(self, files, p2id, budget, max_rows, window=4000, seed=0):
        self.files, self.p2id = files, p2id
        self.budget, self.max_rows, self.window = budget, max_rows, window
        self.rng = random.Random(seed)

    def _clips(self):
        files = list(self.files)
        self.rng.shuffle(files)
        for f in files:
            pf = pq.ParquetFile(f)
            for rg in range(pf.metadata.num_row_groups):
                t = pf.read_row_group(rg, columns=["text", "audio_bytes"])
                texts = t.column("text").to_pylist()
                blobs = t.column("audio_bytes").to_pylist()
                for txt, blob in zip(texts, blobs):
                    labels = [self.p2id[c] for c in txt if c in self.p2id]
                    if not labels:
                        continue
                    try:
                        raw = np.asarray(blob, dtype=np.int8).tobytes()
                        wav, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=False)
                    except Exception:
                        continue
                    if wav.ndim > 1:
                        wav = wav.mean(axis=1)
                    if sr != SR or not (MIN_SECONDS <= wav.shape[0] / SR <= MAX_SECONDS):
                        continue
                    reps = sum(1 for a, b in zip(labels, labels[1:]) if a == b)
                    if not ctc_feasible(len(labels), reps, wav.shape[0]):
                        continue
                    yield wav, labels

    def epoch(self):
        buf, out = [], []
        for item in self._clips():
            buf.append(item)
            if len(buf) < self.window:
                continue
            self.rng.shuffle(buf)
            for it in buf:
                out.append(it)
                if len(out) >= self.max_rows or \
                        (len(out) + 1) * max(len(w) for w, _ in out) > self.budget:
                    yield out
                    out = []
            buf = []
        for it in buf:
            out.append(it)
            if len(out) >= self.max_rows:
                yield out
                out = []
        if out:
            yield out


def forward_loss(model, batch, keep, device):
    wavs = [w for w, _ in batch]
    lens = [w.shape[0] for w in wavs]
    pad = max(lens)
    x = torch.zeros(len(wavs), pad, dtype=torch.float32, device=device)
    for i, w in enumerate(wavs):
        x[i, : w.shape[0]] = torch.from_numpy(w).to(device, non_blocking=True)
    normalize_padded_(x, lens)

    from fairseq2.nn.batch_layout import BatchLayout
    bl = BatchLayout(shape=(x.shape[0], x.shape[1]), seq_lens=lens)
    with torch.autocast(device, dtype=torch.bfloat16):
        logits, out_bl = model(x, bl)
    logits = logits[..., :keep].float()
    out_lens = getattr(out_bl, "seq_lens", None) or [max(1, n // FRAME_HOP) for n in lens]

    logp = torch.log_softmax(logits, dim=-1).transpose(0, 1)  # [T, B, V]
    targets = torch.tensor([i for _, lab in batch for i in lab], dtype=torch.int32, device=device)
    tgt_lens = torch.tensor([len(lab) for _, lab in batch], dtype=torch.int32, device=device)
    inp_lens = torch.tensor([int(v) for v in out_lens], dtype=torch.int32, device=device)
    return torch.nn.functional.ctc_loss(
        logp, targets, inp_lens, tgt_lens, blank=BLANK, reduction="mean", zero_infinity=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--budget", type=int, default=SR * 300, help="padded samples per batch")
    ap.add_argument("--max-rows", type=int, default=16)
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--dev", type=int, default=500)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--out", default=str(ASR / "runs" / "en_ctc"))
    args = ap.parse_args()

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    device = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    vocab = load_vocab()
    keep = max(vocab.values()) + 1
    print(f"[en-ctc] vocab {len(vocab)} symbols, head sliced to {keep}", flush=True)

    model, _, _ = load_model(ASR / "release", device)
    model.train()
    for m in model.modules():           # recipe trains with layer_drop on; load_model zeroes it
        if hasattr(m, "layer_drop_p"):
            m.layer_drop_p = 0.1

    p2id = proxy_to_id(vocab)
    part = ASR / "data_en" / "version=0" / "corpus=ghana_english"
    train_files = sorted((part / "split=train" / "language=eng_Latn").glob("*.parquet"))
    dev_files = sorted((part / "split=dev" / "language=eng_Latn").glob("*.parquet"))
    n_train = sum(pq.ParquetFile(f).metadata.num_rows for f in train_files)
    n_dev = sum(pq.ParquetFile(f).metadata.num_rows for f in dev_files)
    print(f"[en-ctc] train {n_train} clips in {len(train_files)} files | dev {n_dev}", flush=True)
    assert train_files, f"no ingested train data under {part}"

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=args.steps, pct_start=0.05, anneal_strategy="cos")

    batcher = Batcher(train_files, p2id, args.budget, args.max_rows)
    step, t0, run = 0, time.time(), []
    while step < args.steps:
        for batch in batcher.epoch():
            loss = forward_loss(model, batch, keep, device) / args.accum
            loss.backward()
            if (step + 1) % args.accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); opt.zero_grad(set_to_none=True)
            sched.step()
            run.append(loss.item() * args.accum)
            step += 1
            if step % args.log_every == 0:
                el = time.time() - t0
                print(f"[en-ctc] step {step}/{args.steps} loss {np.mean(run[-args.log_every:]):.4f} "
                      f"lr {sched.get_last_lr()[0]:.2e} | {el/step:.2f}s/step "
                      f"| eta {(args.steps-step)*el/step/3600:.1f}h", flush=True)
            if step % args.save_every == 0 or step == args.steps:
                d = out / f"step_{step:07d}"; d.mkdir(parents=True, exist_ok=True)
                torch.save({"model": model.state_dict(), "step": step}, d / "model.pt")
                print(f"[en-ctc] saved {d}", flush=True)
            if step >= args.steps:
                break
    print(f"[en-ctc] DONE {step} steps in {(time.time()-t0)/3600:.2f}h", flush=True)


if __name__ == "__main__":
    main()
