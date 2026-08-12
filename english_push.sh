#!/bin/bash
set -e
source /tmp/v2_env.sh
source /tmp/v2_notes2.sh
source /mnt/volume_d2wey28/projects/voxcpm2-ghana-ipa/.venv/bin/activate
cd /mnt/volume_d2wey28/projects/voxcpm2-ghana-ipa/VoxCPM/training/ghana-tts-training
D=/mnt/volume_d2wey28/data

echo "=== waiting for the Ghana audio push $(date -u +%H:%M:%S)"
until grep -q "AUDIO DONE" /tmp/ghana_only.log; do sleep 60; done

# the Ghana audio push ran with the pre-fix script, so its card lacks the configs block
echo "=== FIX GHANA AUDIO CARD $(date -u +%H:%M:%S)"
IPA_AUDIO_SRC=$D/ghana-speech-ipa-audio A_META_ONLY=1 A_EXCLUDE=English_eng \
A_REPO=ghanaopendata/ghana-speech-ipa \
A_CLIPS_HOURS="369,347 clips · ~747 h" A_NOTES="$NOTES" \
A_SOURCE_TEXT="Audio from the \`ghana-speech\` corpus (capped at 20 h per language)." \
python push_ipa_audio.py 2>&1 | tail -2

EN_NOTES="$NOTES
Ghanaian English is transcribed by the same Ghanaian-language recogniser as the rest of the
corpus, so \`ipa\` records **Ghanaian English realisations as spoken** — th-stopping and final
devoicing, e.g. *serve the* as \`s ɛ f d ɛ\` — rather than a US or UK dictionary pronunciation.
Clips average 13.8 s, long enough that 6-second windowing is what makes them decodable at
all: without it a third of them fell below 2 phonemes/second."

echo "=== PUSH ENGLISH LATENTS $(date -u +%H:%M:%S)"
V2_SRC=$D/voxcpm2-ipa-latents-asr V2_WIPE=1 V2_ONLY=English_eng \
V2_REPO=ghanaopendata/voxcpm2-ghana-english-ipa-latents \
V2_PRETTY="VoxCPM2 Ghanaian English — Precomputed AudioVAE Latents" \
V2_YAML_LANGS=en V2_CLIPS_HOURS="52,936 clips · ~201 h" \
V2_LANGS="Ghanaian English (\`English_eng\`)" V2_NOTES="$EN_NOTES" \
V2_DID_NOTE="language id 42 (continues the numbering of the 42 Ghanaian configs, so the two datasets can be trained together)" \
V2_PHONEMIZATION="- Transcripts are **read off the audio by ASR**, not predicted from written text — see below.
- This replaces earlier [\`GhanaNLP/ghana-english-g2p\`](https://github.com/GhanaNLP/ghana-english-g2p) labels, which were *predicted* and did not capture Ghanaian English realisations.
- The 42 Ghanaian languages are at \`ghanaopendata/voxcpm2-ghana-speech-ipa-latents\`.
- Audio for these same clips: \`ghanaopendata/ghana-english-speech-ipa\`." \
V2_SOURCE_TEXT="Derived from [\`ghanaopendata/ghana-english-tts-clean2\`](https://huggingface.co/datasets/ghanaopendata/ghana-english-tts-clean2) (first 200 h)." \
python push_latents_v2.py 2>&1 | grep -vE "^Creating|^Uploading|^Generating|it/s\]|ba/s\]|examples/s\]" | tail -3

echo "=== PUSH ENGLISH AUDIO $(date -u +%H:%M:%S)"
IPA_AUDIO_SRC=$D/ghana-speech-ipa-audio A_WIPE=1 A_ONLY=English_eng \
A_REPO=ghanaopendata/ghana-english-speech-ipa \
A_PRETTY="Ghanaian English Speech — Audio with IPA Transcripts" \
A_YAML_LANGS=en A_CLIPS_HOURS="52,936 clips · ~201 h" A_SIZE_CAT="10K<n<100K" \
A_LANGS="Ghanaian English (\`English_eng\`)" A_NOTES="$EN_NOTES" \
A_SOURCE_TEXT="Audio from [\`ghanaopendata/ghana-english-tts-clean2\`](https://huggingface.co/datasets/ghanaopendata/ghana-english-tts-clean2) (first 200 h). The 42 Ghanaian languages are at \`ghanaopendata/ghana-speech-ipa\`." \
python push_ipa_audio.py 2>&1 | grep -vE "^Creating|^Uploading|^Generating|it/s\]|ba/s\]|examples/s\]" | tail -3

echo "=== DUPLICATE ENGLISH TO ghananlpcommunity $(date -u +%H:%M:%S)"
python - <<PY
import json, urllib.request
from huggingface_hub import HfApi, HfFolder
api, tok = HfApi(), HfFolder.get_token()
for name in ["voxcpm2-ghana-english-ipa-latents", "ghana-english-speech-ipa"]:
    src, dst = f"ghanaopendata/{name}", f"ghananlpcommunity/{name}"
    try: api.delete_repo(dst, repo_type="dataset", missing_ok=True)
    except Exception as e: print("  [warn]", type(e).__name__)
    req = urllib.request.Request(f"https://huggingface.co/api/datasets/{src}/duplicate",
        data=json.dumps({"repository": dst}).encode(),
        headers={"Authorization": f"Bearer {tok}", "Content-Type": "application/json"}, method="POST")
    try:
        print("  duplicated ->", json.load(urllib.request.urlopen(req, timeout=600)).get("url"), flush=True)
    except Exception as e:
        print("  [FAIL]", name, e, getattr(e, "read", lambda: b"")().decode()[:120], flush=True)
PY
echo "=== ENGLISH PUSH DONE $(date -u +%H:%M:%S)"
