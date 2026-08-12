#!/bin/bash
# Runs ON the H200. Rebuilds everything from the corrected (normalised) ASR output and
# republishes all four datasets, then duplicates them to ghananlpcommunity server-side.
# Progress in /tmp/finish_all.log
set -e
source /tmp/v2_env.sh
source /mnt/volume_d2wey28/projects/voxcpm2-ghana-ipa/.venv/bin/activate
cd /mnt/volume_d2wey28/projects/voxcpm2-ghana-ipa/VoxCPM/training/ghana-tts-training

D=/mnt/volume_d2wey28/data
LAT=$D/voxcpm2-ipa-latents-asr
AUD=$D/ghana-speech-ipa-audio

echo "=== MERGE $(date -u +%H:%M:%S)"
python merge_asr2_ipa.py 2>&1 | tail -4

echo "=== RELABEL $(date -u +%H:%M:%S)"
rm -f "$LAT"/*.parquet                      # IPA changed: every row must be rewritten
python relabel_latents_asr_ipa.py --workers 10 --min-rate 2.0 2>&1 | tail -4

echo "=== BUILD AUDIO $(date -u +%H:%M:%S)"
rm -rf "$AUD"                               # ipa column changed: rebuild all shards
python build_ipa_audio_datasets.py --workers 10 2>&1 | tail -3

# ---- counts straight from the data, so the cards can never be stale ----
eval "$(python - <<'PY'
import glob, os, pyarrow.parquet as pq
from collections import Counter
L = "/mnt/volume_d2wey28/data/voxcpm2-ipa-latents-asr"
rows, secs = Counter(), Counter()
for f in glob.glob(L + "/*.parquet"):
    c = os.path.basename(f).split("__")[0]
    t = pq.read_table(f, columns=["feat_t"]).column("feat_t").to_pylist()
    rows[c] += len(t); secs[c] += sum(t) * 640 / 16000
gh = [c for c in rows if c != "English_eng"]
gr, gs = sum(rows[c] for c in gh), sum(secs[c] for c in gh)
er, es = rows["English_eng"], secs["English_eng"]
print(f'export GH_CLIPS="{gr:,} clips · ~{gs/3600:.0f} h"')
print(f'export EN_CLIPS="{er:,} clips · ~{es/3600:.0f} h"')
print(f'export GH_N={gr}; export EN_N={er}')
PY
)"
echo "=== counts: GH=$GH_CLIPS | EN=$EN_CLIPS"

NOTES='
## How the IPA was produced

Read off the audio by the CTC phoneme recogniser in
[`GhanaNLP/ghana-ipa-asr`](https://github.com/GhanaNLP/ghana-ipa-asr) (`ghana-ipa-asr batch`),
feeding the encoder the **per-utterance normalised** waveforms it was trained on
(`normalize_audio: true`, statistics over valid samples only). The front-end was validated
against the reference int8 decoder at **1.8% UER** before the run.

> Transcripts published before 2026-08-12 were produced without that normalisation, which
> costs ~12.2% UER against ~1.7%. If you pulled this dataset earlier, re-pull.

Clips whose ASR output is empty or implausibly sparse are excluded. Those are source-level
segmentation failures rather than recogniser failures — their written transcript does not
match the audio length either (1.14 words/sec against 2.95 for the rest).

Pipeline:
[`GhanaNLP/ghana-speech-english-ipa-latents-data-prep`](https://github.com/GhanaNLP/ghana-speech-english-ipa-latents-data-prep)
'
GH_LANGS="42 Ghanaian languages (Akuapem Twi, Asante Twi, Anyin, Avatime, Bassar-Ntcham, Bimoba, Birifor-Southern, Bissa, Buli, Chumburung, Dagaare, Dagbani, Dangme, Deg, Ewe, Fante, Fulfulde-Maasina, Gikyode, Gonja, Hausa, Kabiye, Kasem, Konkomba, Konni, Kusaal, Lelemi, Mampruli, Nawuri, Ninkare, Nkonya, Ntrubo, Nzema, Paasaal, Sehwi, Sekpele, Selee, Sisaala-Tumulung, Siwu, Tampulma, Tem, Tuwuli, Vagla)"

echo "=== PUSH LATENTS GHANA $(date -u +%H:%M:%S)"
V2_SRC=$LAT V2_WIPE=1 V2_EXCLUDE=English_eng \
V2_REPO=ghanaopendata/voxcpm2-ghana-speech-ipa-latents \
V2_CLIPS_HOURS="$GH_CLIPS" V2_LANGS="$GH_LANGS" V2_NOTES="$NOTES" \
V2_PHONEMIZATION="- Transcripts are **read off the audio by ASR**, not predicted from written text — see below.
- This replaces earlier [\`GhanaNLP/ghana-g2p\`](https://github.com/GhanaNLP/ghana-g2p) labels, which were *predicted* pronunciations of the written transcript and did not always match what the speaker said.
- Ghanaian English is published separately at \`ghanaopendata/voxcpm2-ghana-english-ipa-latents\`.
- Audio for these same clips: \`ghanaopendata/ghana-speech-ipa\`." \
V2_SOURCE_TEXT="Derived from the \`ghana-speech\` audio parquets, capped at 20 h per language. AudioVAE latents are unchanged from the previous release; only the transcripts were replaced." \
python push_latents_v2.py 2>&1 | grep -vE "^Creating|^Uploading|^Generating|it/s\]|ba/s\]" | tail -5

echo "=== PUSH LATENTS ENGLISH $(date -u +%H:%M:%S)"
V2_SRC=$LAT V2_WIPE=1 V2_ONLY=English_eng \
V2_REPO=ghanaopendata/voxcpm2-ghana-english-ipa-latents \
V2_PRETTY="VoxCPM2 Ghanaian English — Precomputed AudioVAE Latents" \
V2_YAML_LANGS=en V2_CLIPS_HOURS="$EN_CLIPS" V2_LANGS="Ghanaian English (\`English_eng\`)" \
V2_NOTES="$NOTES" \
V2_DID_NOTE="language id 42 (continues the numbering of the 42 Ghanaian configs, so the two datasets can be trained together)" \
V2_PHONEMIZATION="- Transcripts are **read off the audio by ASR**, not predicted from written text — see below.
- This replaces earlier [\`GhanaNLP/ghana-english-g2p\`](https://github.com/GhanaNLP/ghana-english-g2p) labels, which were *predicted* and did not capture Ghanaian English realisations.
- The 42 Ghanaian languages are at \`ghanaopendata/voxcpm2-ghana-speech-ipa-latents\`.
- Audio for these same clips: \`ghanaopendata/ghana-english-speech-ipa\`." \
V2_SOURCE_TEXT="Derived from [\`ghanaopendata/ghana-english-tts-clean2\`](https://huggingface.co/datasets/ghanaopendata/ghana-english-tts-clean2) (first 200 h)." \
python push_latents_v2.py 2>&1 | grep -vE "^Creating|^Uploading|^Generating|it/s\]|ba/s\]" | tail -5

echo "=== PUSH AUDIO GHANA $(date -u +%H:%M:%S)"
IPA_AUDIO_SRC=$AUD A_WIPE=1 A_EXCLUDE=English_eng \
A_REPO=ghanaopendata/ghana-speech-ipa \
A_CLIPS_HOURS="$GH_CLIPS" A_LANGS="$GH_LANGS" A_NOTES="$NOTES" \
A_SOURCE_TEXT="Audio from the \`ghana-speech\` corpus (capped at 20 h per language). Ghanaian English is published separately at \`ghanaopendata/ghana-english-speech-ipa\`." \
python push_ipa_audio.py 2>&1 | grep -vE "^Creating|^Uploading|^Generating|it/s\]|ba/s\]|examples/s\]" | tail -6

echo "=== PUSH AUDIO ENGLISH $(date -u +%H:%M:%S)"
IPA_AUDIO_SRC=$AUD A_WIPE=1 A_ONLY=English_eng \
A_REPO=ghanaopendata/ghana-english-speech-ipa \
A_PRETTY="Ghanaian English Speech — Audio with IPA Transcripts" \
A_YAML_LANGS=en A_CLIPS_HOURS="$EN_CLIPS" A_SIZE_CAT="10K<n<100K" \
A_LANGS="Ghanaian English (\`English_eng\`)" A_NOTES="$NOTES" \
A_SOURCE_TEXT="Audio from [\`ghanaopendata/ghana-english-tts-clean2\`](https://huggingface.co/datasets/ghanaopendata/ghana-english-tts-clean2) (first 200 h). The 42 Ghanaian languages are at \`ghanaopendata/ghana-speech-ipa\`." \
python push_ipa_audio.py 2>&1 | grep -vE "^Creating|^Uploading|^Generating|it/s\]|ba/s\]|examples/s\]" | tail -6

echo "=== DUPLICATE TO ghananlpcommunity $(date -u +%H:%M:%S)"
python - <<'PY'
import json, urllib.request
from huggingface_hub import HfApi, HfFolder
api, tok = HfApi(), HfFolder.get_token()
PAIRS = [
    "voxcpm2-ghana-speech-ipa-latents",
    "voxcpm2-ghana-english-ipa-latents",
    "ghana-speech-ipa",
    "ghana-english-speech-ipa",
]
for name in PAIRS:
    src, dst = f"ghanaopendata/{name}", f"ghananlpcommunity/{name}"
    # the community copies carry the old bad IPA; delete so the duplicate is exact
    try:
        api.delete_repo(dst, repo_type="dataset", missing_ok=True)
    except Exception as e:
        print(f"  [warn] could not delete {dst}: {type(e).__name__}", flush=True)
    req = urllib.request.Request(
        f"https://huggingface.co/api/datasets/{src}/duplicate",
        data=json.dumps({"repository": dst}).encode(),
        headers={"Authorization": f"Bearer {tok}", "Content-Type": "application/json"},
        method="POST")
    try:
        r = json.load(urllib.request.urlopen(req, timeout=300))
        print(f"  duplicated {src} -> {r.get('url')}", flush=True)
    except Exception as e:
        body = getattr(e, "read", lambda: b"")()
        print(f"  [FAIL] {src}: {e} {body.decode()[:150]}", flush=True)
PY

echo "=== FINISH ALL DONE $(date -u +%H:%M:%S)"
