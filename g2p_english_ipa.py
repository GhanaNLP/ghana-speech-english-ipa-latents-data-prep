"""Phonemise the English corpus with ghana-english-g2p, for ASR finetuning targets.

Why: the Ghanaian 42-language recogniser transcribes English into its own convention
(`serve the` -> `s ɛ f d ɛ`), which no g2p can reproduce — measured 76% UER and 8.3% OOV
against ghana-english-g2p output. Since inference has no ASR, only a g2p, training a TTS on
ASR-read English makes English undriveable at synthesis time.

The fix is to make an English recogniser that speaks the *g2p* convention: finetune the
Ghanaian CTC checkpoint on (English audio, g2p IPA) pairs. This script produces the target
side of those pairs, in exactly the spaced-IPA-with-punctuation convention
build_english_ipa_dataset.py established, so nothing downstream changes shape.

Output: <OUT>/English_eng/train-00000-of-00001.parquet with
id, ipa_phonemes_spaced_punct, ipa_phonemes_spaced — the same layout the latent relabel and
the ASR data prep already read.

Usage:
    python g2p_english_ipa.py [--out /mnt/.../ghana-speech-IPA-g2p]
"""
import argparse, glob, os, re, time
from pathlib import Path

import pyarrow as pa, pyarrow.parquet as pq
from ghana_english_g2p import GhanaEnglishG2P

GHANA = "/mnt/volume_d2wey28/data/ghana-speech"
CODE = "English_eng"
KEEP_PUNCT = set(".,;:!?()/—–")
WORD_RE = re.compile(r"[^\W_]+")

_CACHE = {}


def phonemize(g2p, text):
    """Spaced IPA with punctuation kept, aligned to the original text.

    Identical to build_english_ipa_dataset.phonemize: ghana-english-g2p drops punctuation
    and apostrophes, so we tokenise with the same regex and re-insert the kept punctuation
    as standalone units, matching ghana-g2p's sep=" ", punctuation=True convention.
    """
    if not text or not text.strip():
        return None, None
    r = g2p.convert(text)
    if not r.phones:
        return None, None
    for w, ph in zip(r.words, r.phones):
        _CACHE[w] = ph
    out, idx, prev_end = [], 0, 0
    for m in WORD_RE.finditer(text):
        for ch in text[prev_end:m.start()]:
            if ch in KEEP_PUNCT:
                out.append(ch)
        if idx < len(r.phones):
            out.extend(r.phones[idx])
        prev_end = m.end()
        idx += 1
    for ch in text[prev_end:]:
        if ch in KEEP_PUNCT:
            out.append(ch)
    if not any(u not in KEEP_PUNCT for u in out):
        return None, None
    return " ".join(out), " ".join(u for u in out if u not in KEEP_PUNCT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/mnt/volume_d2wey28/data/ghana-speech-IPA-g2p")
    args = ap.parse_args()

    g2p = GhanaEnglishG2P()
    ids, sp, sq = [], [], []
    n = skipped = 0
    t0 = time.time()
    for f in sorted(glob.glob(os.path.join(GHANA, CODE, "*.parquet"))):
        t = pq.read_table(f, columns=["id", "text"])
        for i, txt in zip(t.column("id").to_pylist(), t.column("text").to_pylist()):
            n += 1
            a, b = phonemize(g2p, txt)
            if not a:
                skipped += 1
                continue
            ids.append(i)
            sp.append(a)
            sq.append(b)
        print(f"[g2p-en] {os.path.basename(f)}: {len(ids)} done, "
              f"{(time.time()-t0)/60:.1f}min", flush=True)

    dst = Path(args.out) / CODE
    dst.mkdir(parents=True, exist_ok=True)
    out_f = dst / "train-00000-of-00001.parquet"
    pq.write_table(pa.table({
        "id": pa.array(ids, type=pa.string()),
        "ipa_phonemes_spaced_punct": pa.array(sp, type=pa.string()),
        "ipa_phonemes_spaced": pa.array(sq, type=pa.string()),
    }), out_f)

    units = {}
    for s in sq:
        for u in s.split():
            units[u] = units.get(u, 0) + 1
    print(f"\n[g2p-en] {len(ids)}/{n} clips phonemised ({skipped} skipped) -> {out_f}")
    print(f"[g2p-en] distinct phoneme units: {len(units)}")
    print("[g2p-en] inventory:", " ".join(sorted(units)))


if __name__ == "__main__":
    main()
