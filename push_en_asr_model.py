"""Publish the Ghanaian English phoneme ASR model to the Hub with a card."""
import glob, json, os, time
from huggingface_hub import HfApi

P = "/mnt/volume_d2wey28/projects/ghana-phoneme-asr"
REPO = "ghananlpcommunity/ghana-english-phoneme-asr"
CK = f"{P}/release_en/checkpoint/model/pp_00/tp_00/sdp_00.pt"

while not os.path.exists(CK):
    time.sleep(60)

va = [json.loads(l) for l in open(glob.glob(f"{P}/run_en/*/metrics/valid.jsonl")[0])]
best = min(va, key=lambda r: r["Unit Error Rate (UER)"])
uer, step = round(best["Unit Error Rate (UER)"], 2), best["Step"]

CARD = f"""---
license: cc-by-4.0
language:
- en
tags:
- automatic-speech-recognition
- phoneme-recognition
- ipa
- ghana
pipeline_tag: automatic-speech-recognition
---

# Ghanaian English Phoneme ASR

Speech to **IPA phonemes** for **Ghanaian English**, in the same convention that
[`GhanaNLP/ghana-english-g2p`](https://github.com/GhanaNLP/ghana-english-g2p) produces.

| | |
|---|---|
| Accuracy | **{uer}% UER** against g2p on held-out clips (best step {step}) |
| Finetuned from | [`ghananlpcommunity/ghana-speech-phoneme-asr`](https://huggingface.co/ghananlpcommunity/ghana-speech-phoneme-asr) (42 Ghanaian languages) |
| Data | 200 h Ghanaian English, targets from `ghana-english-g2p` |
| Inventory | 188 units: the Ghanaian 172 plus 16 English-only symbols |

## Why this model exists

The 42-language Ghanaian recogniser transcribes English into *its own* convention: *serve the*
comes out `s ɛ f d ɛ`, and symbols like `ð`, `iː`, `ɜː` barely appear. Measured against
`ghana-english-g2p` that is **76% UER, with 8.3% of units outside its inventory**.

For TTS that is fatal. Training text can come from an ASR, but at synthesis time there is no
ASR — only a g2p. Labels a g2p cannot reproduce make the English portion of a voice
undriveable. So this model was finetuned on **g2p targets**: it still reads what the speaker
actually said, but writes it in the convention you can generate at inference —
**{uer}% UER against g2p, down from 76%**.

The residual disagreement is wanted, not error. A model at 0% UER would merely be reproducing
g2p, adding nothing over running g2p on the text. The gap is where the recogniser hears a real
Ghanaian English realisation that canonical g2p does not predict.

## Inventory

The Ghanaian model's 172 units keep their **exact output ids**, so each phoneme the two share
inherited a trained output row instead of starting cold — 55 of the 70 English phonemes.
Appended English-only symbols: `/ n̩ y æ æː ɑ ɑː ɒ ɕ ɚ ɜː ɬ ɹ ʌ θ ᵻ`.

That inventory is the union of three sources: the g2p lexicon (63 phones across 104,715
words), its bundled espeak-ng fallback probed over every lexicon word (56), and the corpus
itself (67). Each contributed symbols the others missed — `ɚ` and `ᵻ` come only from espeak,
`ɔ̃` only from the corpus — so any single source would have left gaps that surface at
inference as symbols the model has no id for.

## Usage

Two things about this model family are easy to get wrong, and neither fails loudly:

- **normalise the input** — per-utterance zero mean, unit variance (`normalize_audio: true`).
  Raw waveforms still decode fluently, about 12% UER worse.
- **window long audio** — the encoder collapses silently past ~10 s; a 30 s clip can decode to
  a single unit.

Both are handled for you by [`GhanaNLP/ghana-ipa-asr`](https://github.com/GhanaNLP/ghana-ipa-asr):

```bash
ghana-ipa-asr batch --model <this repo> --data <parquet shards> --out out/ --window-seconds 6
```

## Files

- `checkpoint/` — fairseq2 CTC checkpoint (wav2vec2_asr, arch 300m)
- `config/model_arch.yaml` — architecture
- `onnx/tokens.txt` — id to symbol map (192 entries: 4 special + 188 units)
- `phonemes.json` — unit to Private-Use-Area proxy codepoint map

An ONNX export for sherpa-onnx or mobile can be produced with `export_onnx.py` from the
training repo, pointed at `onnx/tokens.txt`.

## Datasets built with it

- [`ghanaopendata/ghana-english-speech-ipa`](https://huggingface.co/datasets/ghanaopendata/ghana-english-speech-ipa) — audio + orthography + IPA
- [`ghanaopendata/voxcpm2-ghana-english-ipa-latents`](https://huggingface.co/datasets/ghanaopendata/voxcpm2-ghana-english-ipa-latents) — precomputed VoxCPM-2 latents
"""

api = HfApi()
api.create_repo(REPO, private=False, exist_ok=True)
open("/tmp/_en_model_card.md", "w", encoding="utf-8").write(CARD)
for att in range(1, 8):
    try:
        api.upload_folder(repo_id=REPO, folder_path=f"{P}/release_en",
                          ignore_patterns=["*.tmp"])
        api.upload_file(path_or_fileobj="/tmp/_en_model_card.md", path_in_repo="README.md",
                        repo_id=REPO)
        print(f"PUSHED {REPO} | UER {uer} | step {step}", flush=True)
        break
    except Exception as e:
        print(f"retry {att}: {type(e).__name__}: {str(e)[:120]}", flush=True)
        time.sleep(20)
