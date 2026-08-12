#!/bin/bash
set -e
source /tmp/v2_env.sh
source /mnt/volume_d2wey28/projects/voxcpm2-ghana-ipa/.venv/bin/activate
cd /mnt/volume_d2wey28/projects/voxcpm2-ghana-ipa/VoxCPM/training/ghana-tts-training

echo "=== waiting for twi ASR $(date -u +%H:%M:%S)"
until grep -q "TWI HEALTH ASR DONE" /tmp/twi_health_asr2.log; do sleep 30; done

echo "=== BUILD $(date -u +%H:%M:%S)"
rm -rf /mnt/volume_d2wey28/data/twi-health-ipa
python build_ipa_from_sidecar.py \
  --data /mnt/volume_d2wey28/data/twi-health-500hrs/data \
  --sidecar /mnt/volume_d2wey28/data/twi-health-ASR-IPA \
  --out /mnt/volume_d2wey28/data/twi-health-ipa \
  --text-col transcription --workers 10 2>&1 | tail -3

echo "=== PUSH $(date -u +%H:%M:%S)"
S_SRC=/mnt/volume_d2wey28/data/twi-health-ipa \
S_REPO=ghananlpcommunity/twi-health-asr-gemini-500hrs-ipa \
S_WIPE=1 S_TEXT_COL=transcription S_YAML_LANGS=tw \
S_TITLE="Twi Health Speech — Audio, Transcript and IPA" \
S_SUMMARY="Twi health-domain speech with both a written transcript and an **IPA phoneme sequence read off the audio** by ASR. Built from [\`ghananlpcommunity/twi-health-asr-gemini-500hrs\`](https://huggingface.co/datasets/ghananlpcommunity/twi-health-asr-gemini-500hrs) by adding the IPA column." \
S_SOURCE="Audio and \`transcription\` from [\`ghananlpcommunity/twi-health-asr-gemini-500hrs\`](https://huggingface.co/datasets/ghananlpcommunity/twi-health-asr-gemini-500hrs), unchanged apart from a lossless WAV to FLAC re-encode." \
S_NOTES="
## How the IPA was produced

Read off the audio by [\`GhanaNLP/ghana-ipa-asr\`](https://github.com/GhanaNLP/ghana-ipa-asr)
(\`ghana-ipa-asr batch\`), with per-utterance input normalisation and **6-second windowing**.

Windowing matters here: the source clips are 30 seconds long, and the encoder collapses on
long audio without raising an error — unwindowed, 96% of these clips decoded to almost
nothing (median 0.0 phonemes/sec against 8-13/s for real speech). Clips are split at the
quietest frame near each boundary and their phonemes concatenated.

Clips still under 2 phonemes/second are excluded.
" \
python push_simple_audio.py 2>&1 | grep -vE "^Creating|^Uploading|^Generating|it/s\]|ba/s\]|examples/s\]" | tail -4
echo "=== TWI FINISH DONE $(date -u +%H:%M:%S)"
