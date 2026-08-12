#!/bin/bash
# Publish the 42 Ghanaian configs only (latents + audio), then duplicate to
# ghananlpcommunity. English is held back: the Ghanaian-language recogniser mangles it
# (34.8% of clips under 2 phonemes/sec on 13.8 s median clips), so it gets redone with
# GhanaNLP/english-ipa-asr before publishing.
set -e
source /tmp/v2_env.sh
source /tmp/v2_notes2.sh
source /mnt/volume_d2wey28/projects/voxcpm2-ghana-ipa/.venv/bin/activate
cd /mnt/volume_d2wey28/projects/voxcpm2-ghana-ipa/VoxCPM/training/ghana-tts-training

LAT=/mnt/volume_d2wey28/data/voxcpm2-ipa-latents-asr
AUD=/mnt/volume_d2wey28/data/ghana-speech-ipa-audio
GH_CLIPS="369,347 clips · ~747 h"
GH_LANGS="42 Ghanaian languages (Akuapem Twi, Asante Twi, Anyin, Avatime, Bassar-Ntcham, Bimoba, Birifor-Southern, Bissa, Buli, Chumburung, Dagaare, Dagbani, Dangme, Deg, Ewe, Fante, Fulfulde-Maasina, Gikyode, Gonja, Hausa, Kabiye, Kasem, Konkomba, Konni, Kusaal, Lelemi, Mampruli, Nawuri, Ninkare, Nkonya, Ntrubo, Nzema, Paasaal, Sehwi, Sekpele, Selee, Sisaala-Tumulung, Siwu, Tampulma, Tem, Tuwuli, Vagla)"

echo "=== PUSH LATENTS GHANA $(date -u +%H:%M:%S)"
V2_SRC=$LAT V2_WIPE=1 V2_EXCLUDE=English_eng \
V2_REPO=ghanaopendata/voxcpm2-ghana-speech-ipa-latents \
V2_CLIPS_HOURS="$GH_CLIPS" V2_LANGS="$GH_LANGS" V2_NOTES="$NOTES" \
V2_PHONEMIZATION="- Transcripts are **read off the audio by ASR**, not predicted from written text — see below.
- This replaces earlier [\`GhanaNLP/ghana-g2p\`](https://github.com/GhanaNLP/ghana-g2p) labels, which were *predicted* pronunciations of the written transcript and did not always match what the speaker said.
- Audio for these same clips: \`ghanaopendata/ghana-speech-ipa\`." \
V2_SOURCE_TEXT="Derived from the \`ghana-speech\` audio parquets, capped at 20 h per language. AudioVAE latents are unchanged from the previous release; only the transcripts were replaced." \
python push_latents_v2.py 2>&1 | grep -vE "^Creating|^Uploading|^Generating|it/s\]|ba/s\]|examples/s\]" | tail -5
echo "=== LATENTS DONE $(date -u +%H:%M:%S)"

echo "=== PUSH AUDIO GHANA $(date -u +%H:%M:%S)"
IPA_AUDIO_SRC=$AUD A_WIPE=1 A_EXCLUDE=English_eng \
A_REPO=ghanaopendata/ghana-speech-ipa \
A_CLIPS_HOURS="$GH_CLIPS" A_LANGS="$GH_LANGS" A_NOTES="$NOTES" \
A_SOURCE_TEXT="Audio from the \`ghana-speech\` corpus (capped at 20 h per language)." \
python push_ipa_audio.py 2>&1 | grep -vE "^Creating|^Uploading|^Generating|it/s\]|ba/s\]|examples/s\]" | tail -6
echo "=== AUDIO DONE $(date -u +%H:%M:%S)"

echo "=== DUPLICATE TO ghananlpcommunity $(date -u +%H:%M:%S)"
python - <<'PY'
import json, urllib.request
from huggingface_hub import HfApi, HfFolder
api, tok = HfApi(), HfFolder.get_token()
for name in ["voxcpm2-ghana-speech-ipa-latents", "ghana-speech-ipa"]:
    src, dst = f"ghanaopendata/{name}", f"ghananlpcommunity/{name}"
    try:
        api.delete_repo(dst, repo_type="dataset", missing_ok=True)
    except Exception as e:
        print(f"  [warn] delete {dst}: {type(e).__name__}", flush=True)
    req = urllib.request.Request(
        f"https://huggingface.co/api/datasets/{src}/duplicate",
        data=json.dumps({"repository": dst}).encode(),
        headers={"Authorization": f"Bearer {tok}", "Content-Type": "application/json"},
        method="POST")
    try:
        r = json.load(urllib.request.urlopen(req, timeout=600))
        print(f"  duplicated {src} -> {r.get('url')}", flush=True)
    except Exception as e:
        body = getattr(e, "read", lambda: b"")()
        print(f"  [FAIL] {src}: {e} {body.decode()[:150]}", flush=True)
PY
echo "=== GHANA ALL DONE $(date -u +%H:%M:%S)"
