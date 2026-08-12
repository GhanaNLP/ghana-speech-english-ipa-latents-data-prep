# ghana-speech-english-ipa-latents-data-prep

Data prep for the **VoxCPM-2 Ghanaian TTS** finetune: turn raw speech corpora into
**precomputed AudioVAE latents paired with IPA transcripts**, so training never
decodes audio or runs the VAE.

Produces four datasets on the Hub — the same 418,265 clips in two forms:

| dataset | contents | subsets | clips | hours |
|---|---|---|---|---|
| [`ghanaopendata/voxcpm2-ghana-ipa-latents`](https://huggingface.co/datasets/ghanaopendata/voxcpm2-ghana-ipa-latents) | AudioVAE latents | 42 Ghanaian languages | 365,295 | ~748 |
| [`ghanaopendata/voxcpm2-english-ipa-latents`](https://huggingface.co/datasets/ghanaopendata/voxcpm2-english-ipa-latents) | AudioVAE latents | Ghanaian English | 52,970 | ~201 |
| [`ghanaopendata/ghana-speech-ipa`](https://huggingface.co/datasets/ghanaopendata/ghana-speech-ipa) | **audio** + text + IPA | 42 Ghanaian languages | 365,295 | ~748 |
| [`ghanaopendata/ghana-english-speech-ipa`](https://huggingface.co/datasets/ghanaopendata/ghana-english-speech-ipa) | **audio** + text + IPA | Ghanaian English | 52,970 | ~201 |

The **latent** datasets are consumed by `train_voxcpm_finetune.py` with
`train_manifest: ghana-latents` — no audio decoding or VAE pass at train time. The
**audio** datasets are the same clips with real FLAC audio, for listening, checking
transcripts, or training anything that is not VoxCPM-2.

Two deliberate differences between the pairs:

- the latents keep `split` as a **column**, because `train_voxcpm_finetune.py` filters on
  `r["split"]`; the audio datasets use real `train`/`validation` **splits**
- in the latents `text` holds the **IPA** (the trainer re-tokenizes `text` directly, so
  graphemes there would silently train on the wrong units) with the orthography in
  `raw_text`; the audio datasets name them `ipa` and `text`

## Pipeline

```
ghana-speech (audio parquets)
      │
      ├─ ghana-ipa-asr batch ───────────► ghana-speech-ASR-IPA2/<code>/*.parquet
      │    GPU CTC phoneme ASR at ~2100x realtime, IPA read off the actual audio.
      │    Driver: asr2.sh. (transcribe_ghana_gpu_asr.py is the superseded version —
      │    it skipped input normalisation; see below.)
      │
      ├─ merge_asr2_ipa.py ─────────────► ghana-speech-IPA/<code>/*.parquet
      │    (shard, row) → id → IPA lookup, replaces the old g2p labels
      │
      ├─ precompute_voxcpm2_ipa_latents.py ──► voxcpm2-ipa-latents/*.parquet
      │    AudioVAE encode, 20 h cap per language  (the expensive step)
      │
      ├─ relabel_latents_asr_ipa.py ────► voxcpm2-ipa-latents-asr/*.parquet
      │    swap transcripts WITHOUT re-encoding; drop unlabelable rows
      │
      ├─ push_latents_v2.py ────────────► the two latent datasets
      │
      ├─ build_ipa_audio_datasets.py ───► ghana-speech-ipa-audio/*.parquet
      │    same clips, WAV -> FLAC, audio + orthography + IPA
      │
      └─ push_ipa_audio.py ─────────────► the two audio datasets
```

`finish_all.sh` chains merge → relabel → rebuild → push → server-side duplication to a
second org, computing the card counts from the built data so they cannot go stale.

`build_ipa_from_sidecar.py` is the generic version of the same join for **any** HF audio
dataset: point `ghana-ipa-asr batch` at its shards, then attach the resulting IPA back onto
audio + original transcript. Joins on `(shard, row)`, so it works on datasets with no id
column or repeated ids.

`build_english_ipa_dataset.py` prepares the English side as a 43rd config;
`transcribe_english_codeswitch_asr.py` and `transcribe_ghana_asr.py` are the earlier
CPU/sherpa transcription paths, kept for reference.

## Two things here are non-obvious

### Relabelling latents without re-encoding

The latents were originally built from `ghana-g2p` *predicted* IPA. Replacing those with
ASR-read IPA should not cost another VAE pass — the `feat` column is unaffected. But the
latent parquets carried **no `id` column**, and the g2p text that drove the original row
filter had been deleted, so the surviving-row set could not be re-simulated. Naive
positional matching silently shifts labels wherever ASR and g2p coverage differ (~0.04%
of clips), corrupting every later row in a shard.

`relabel_latents_asr_ipa.py` instead recovers each row's clip id by **greedy duration
subsequence matching**. The precompute stored

```
feat_t = ceil(n_samples / patch_len) * patch_size     # 2560, 4
```

which is derivable from the audio **header** alone — no decode, no VAE. The old `feat_t`
sequence is an in-order subsequence of the shard's decodable-clip durations, so one walk
recovers the mapping. A duration collision can mislabel a single row but resynchronises
immediately, so errors stay local instead of cascading.

Result: **445,492 / 445,492 rows aligned**, `feat` bytes bit-identical, and the recovered
`raw_text` word count correlates **0.904** with clip duration (shuffled control: 0.002) —
an independent confirmation the ids are right.

Published rows therefore carry both representations: `text`/`ipa` (phonemes, the training
input) and `raw_text` (the original orthography), plus `id` so the no-id problem never
recurs. `text` stays IPA because the finetune script re-tokenizes `text` directly — putting
graphemes there would silently train on the wrong units.

### Why 6.1% of clips are dropped rather than relabelled

4% of clips came back with no phonemes at all. Those are **not** ASR weaknesses — they are
source-level segmentation failures. Their written transcript averages **1.14 words/sec**
against 2.95 for clips that decoded (e.g. 8 s of audio labelled `"1 KORINTOFƆ 1."`, 28 s
labelled a single short sentence), so the old g2p label was equally wrong.

`transcribe_retry_empty_asr.py` retries them with long clips split at low-energy cut
points; it recovers ~57%, but at **half** the phoneme density — still incomplete, because
there is speech no transcript accounts for. So the retry output is not used and those rows
are dropped, along with rows under 2 phonemes/sec. Corpus phoneme rate after filtering:
median 9.6/sec, p1 3.1.

## Transcription: use `ghana-ipa-asr batch`, not the script in here

`transcribe_ghana_gpu_asr.py` is **superseded and kept only for history.** It drove the raw
ONNX graph through onnxruntime-gpu and fed it **raw waveforms**, but that encoder was trained
with per-utterance normalisation (`normalize_audio: true` — zero mean, unit variance). Raw
input yields fluent-looking IPA that is measurably worse — **~12.2% UER against ~1.7%** — and
it published four datasets that way before anyone noticed. Normalised input recovers pause
commas, aspiration (`kʰ` where raw gives plain `k`) and glottal stops:

```
raw : h e n o k m e t ɪ s a l a , l a m e k .
norm: h e n o k , m e t ɪ s a l a , l a m e k .
```

The datasets were re-transcribed on 2026-08-12 with
[`GhanaNLP/ghana-ipa-asr`](https://github.com/GhanaNLP/ghana-ipa-asr):

```bash
ghana-ipa-asr validate --shard <shard>.parquet --n 48   # 1.8% UER vs reference decoder
ghana-ipa-asr batch --data <dir-of-shards> --out <outdir>
```

That package now owns the batch path (~2100× realtime on one H200, measured on this corpus)
and keeps normalisation in a single `frontend.py` that every inference path calls, so it
cannot be skipped again. Use it for new work; do not resurrect the script here.

## Environment

Built for a single H200 (140 GB VRAM, CUDA 12.8), bf16 + TF32, one virtualenv per project,
with data and checkpoints on a large volume rather than root. Paths are currently
hardcoded to that machine's layout (`/mnt/volume_d2wey28/...`).
