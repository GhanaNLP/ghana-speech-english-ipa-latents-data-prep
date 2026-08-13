"""Extend the Ghanaian phoneme vocab with the English-only symbols, ids preserved.

The CTC checkpoint we finetune from learned one output row per phoneme id, where the id
comes from a SentencePiece char model over Private Use Area proxy codepoints (one per IPA
unit, because char_tokenizer segments by character and units like `kʰ` are multi-character).

So the ids must not move. Building a fresh English-only vocab would renumber everything —
`a` might land on a different id than the checkpoint learned — and the finetune would start
by fighting a scrambled head instead of inheriting a useful one. Instead the existing 172
units keep their exact proxies and order, and the English-only symbols are appended after
them, taking fresh proxies above the highest one in use.

55 of the 70 English phonemes are already in the Ghanaian inventory, so they inherit trained
rows; only the remaining 15 start cold. The head has room: `arch: 300m` carries omniASR's
9812-wide output and only ~176 ids were ever targets.

Writes <out>/phonemes.json and <out>/phoneme_spm.{model,vocab}, then verifies that every
original unit still maps to the same SentencePiece id as the old model.

Usage:
    python build_en_vocab.py --inventory /tmp/en_inventory.json --out vocab_en
"""
import argparse, json, tempfile
from pathlib import Path

import sentencepiece as spm

ASR = Path("/mnt/volume_d2wey28/projects/ghana-phoneme-asr")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inventory", default="/tmp/en_inventory.json")
    ap.add_argument("--out", default=str(ASR / "vocab_en"))
    args = ap.parse_args()

    old = json.loads((ASR / "vocab" / "phonemes.json").read_text())
    units, proxy = list(old["units"]), dict(old["proxy"])
    en = json.loads(Path(args.inventory).read_text())["union"]

    new = [u for u in en if u not in proxy]
    nxt = max(ord(c) for c in proxy.values()) + 1
    for u in new:
        proxy[u] = chr(nxt)
        units.append(u)
        nxt += 1
    print(f"[vocab] {len(old['units'])} existing + {len(new)} english-only = {len(units)} units")
    print(f"[vocab] appended: {' '.join(new)}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "phonemes.json").write_text(
        json.dumps({"units": units, "proxy": proxy}, ensure_ascii=False, indent=1))

    chars = [proxy[u] for u in units]
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as f:
        for c in chars:
            f.write(c * 8 + "\n")
        corpus = f.name

    prefix = out / "phoneme_spm"
    spm.SentencePieceTrainer.train(
        input=corpus, model_prefix=str(prefix), model_type="char",
        vocab_size=len(chars) + 4, character_coverage=1.0,
        pad_id=0, unk_id=1, bos_id=2, eos_id=3,
        add_dummy_prefix=False, remove_extra_whitespaces=False,
        normalization_rule_name="identity",
    )

    new_sp = spm.SentencePieceProcessor(model_file=str(prefix.with_suffix(".model")))
    old_sp = spm.SentencePieceProcessor(
        model_file=str(ASR / "vocab" / "phoneme_spm.model"))
    print(f"[vocab] spm size: {old_sp.get_piece_size()} -> {new_sp.get_piece_size()}")

    moved = [u for u in old["units"]
             if old_sp.piece_to_id(proxy[u]) != new_sp.piece_to_id(proxy[u])]
    missing = [u for u in units if new_sp.piece_to_id(proxy[u]) == new_sp.unk_id()]
    print(f"[vocab] original units whose id MOVED: {len(moved)}"
          + (f" -> {moved[:8]}" if moved else "  (checkpoint head stays aligned)"))
    print(f"[vocab] units missing from spm: {len(missing)} {missing[:5]}")

    # tokens.txt for the ONNX export path: '<symbol> <id>' per line
    toks = out / "tokens.txt"
    with toks.open("w", encoding="utf-8") as fh:
        for sym, i in [("<pad>", 0), ("<unk>", 1), ("<s>", 2), ("</s>", 3)]:
            fh.write(f"{sym} {i}\n")
        for u in units:
            fh.write(f"{u} {new_sp.piece_to_id(proxy[u])}\n")
    print(f"[vocab] wrote {toks} ({len(units) + 4} lines)")
    if moved:
        raise SystemExit("ids moved — do not train on this vocab without remapping the head")


if __name__ == "__main__":
    main()
