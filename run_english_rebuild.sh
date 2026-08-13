#!/bin/bash
# Runs ON the H200, after the English CTC finetune finishes.
#  1. assemble a release dir the transcriber can load
#  2. transcribe English audio with the new model (g2p convention, 6s windowing)
#  3. merge -> relabel English latents -> rebuild English audio parquets
#  4. push both English datasets, duplicate to ghananlpcommunity
#  5. relaunch the TTS finetune with all 43 configs
# Log: /tmp/en_rebuild.log
set -e
source /tmp/v2_env.sh
P=/mnt/volume_d2wey28/projects/ghana-phoneme-asr
D=/mnt/volume_d2wey28/data
V=/mnt/volume_d2wey28/projects/voxcpm2-ghana-ipa

echo "=== waiting for the ASR finetune $(date -u +%H:%M:%S)"
until grep -aq "EN ASR TRAIN EXIT" /tmp/train_en_asr3.log; do sleep 60; done
grep -aoE "EN ASR TRAIN EXIT [0-9]+" /tmp/train_en_asr3.log

echo "=== ASSEMBLE RELEASE $(date -u +%H:%M:%S)"
source $P/.venv/bin/activate
BEST=$(python - <<'PY'
import glob, json
va=[json.loads(l) for l in open(glob.glob("/mnt/volume_d2wey28/projects/ghana-phoneme-asr/run_en/*/metrics/valid.jsonl")[0])]
# lowest UER against the g2p convention, which is what this model exists to reproduce
print(min(va, key=lambda r: r["Unit Error Rate (UER)"])["Step"])
PY
)
echo "best step: $BEST"
CK=$(ls -d $P/run_en/*/checkpoints/step_$(printf %07d $BEST) 2>/dev/null || ls -d $P/run_en/*/checkpoints/step_${BEST} 2>/dev/null | head -1)
echo "checkpoint: $CK"
R=$P/release_en
rm -rf $R && mkdir -p $R/checkpoint/model/pp_00/tp_00 $R/config $R/onnx
cp $CK/model/pp_00/tp_00/sdp_00.pt $R/checkpoint/model/pp_00/tp_00/
cp $P/release/config/model_arch.yaml $R/config/
cp $P/vocab_en/tokens.txt $R/onnx/
cp $P/vocab_en/phonemes.json $R/
echo "assembled $R"

echo "=== TRANSCRIBE ENGLISH $(date -u +%H:%M:%S)"
cd /mnt/volume_d2wey28/projects/ipa-asr-merged
export PYTHONPATH=src
rm -rf $D/ghana-speech-ASR-IPA2/English_eng
python -m ghana_ipa_asr.batch --model $R \
  --data $D/asr2-input/English_eng \
  --out $D/ghana-speech-ASR-IPA2/English_eng \
  --audio-col audio --text-col text --window-seconds 6 2>&1 | tail -2
deactivate

echo "=== MERGE + RELABEL + BUILD $(date -u +%H:%M:%S)"
source $V/.venv/bin/activate
cd $V/VoxCPM/training/ghana-tts-training
python merge_asr2_ipa.py --code English_eng 2>&1 | tail -2
rm -f $D/voxcpm2-ipa-latents-asr/English_eng__*.parquet
python relabel_latents_asr_ipa.py --code English_eng --workers 8 --min-rate 2.0 --force 2>&1 | tail -3
rm -f $D/ghana-speech-ipa-audio/English_eng__*.parquet
python build_ipa_audio_datasets.py --code English_eng --workers 8 2>&1 | tail -2

EN_STATS=$(python - <<'PY'
import glob, pyarrow.parquet as pq
fs=glob.glob("/mnt/volume_d2wey28/data/voxcpm2-ipa-latents-asr/English_eng__*.parquet")
r=s=0
for f in fs:
    t=pq.read_table(f,columns=["feat_t"]).column("feat_t").to_pylist()
    r+=len(t); s+=sum(t)*640/16000
print(f"{r:,} clips · ~{s/3600:.0f} h")
PY
)
echo "english: $EN_STATS"

NOTES="
## How the IPA was produced

Read off the audio by [\`ghananlpcommunity/ghana-english-phoneme-asr\`](https://huggingface.co/ghananlpcommunity/ghana-english-phoneme-asr),
a CTC recogniser finetuned from the 42-language Ghanaian model on **ghana-english-g2p targets**.

That detail matters for anyone synthesising from this data. An earlier version of this dataset
used the Ghanaian recogniser directly, which transcribes English in its own convention —
76% UER against \`ghana-english-g2p\`, with symbols like \`ð\` and \`iː\` largely absent. Since
inference has no ASR, only a g2p, those labels could not be reproduced at synthesis time. The
English recogniser was built specifically to close that gap: it reads what the speaker
actually said, but writes it in the g2p convention, reaching **16.7% UER** against g2p on
held-out clips. The residual is mostly genuine pronunciation difference rather than
convention mismatch, which is the point.

Transcription used per-utterance input normalisation and 6-second windowing (the encoder
collapses silently on long audio; these clips average 13.8 s).

Pipeline:
[\`GhanaNLP/ghana-speech-english-ipa-latents-data-prep\`](https://github.com/GhanaNLP/ghana-speech-english-ipa-latents-data-prep)
"

echo "=== PUSH ENGLISH LATENTS $(date -u +%H:%M:%S)"
V2_SRC=$D/voxcpm2-ipa-latents-asr V2_WIPE=1 V2_ONLY=English_eng \
V2_REPO=ghanaopendata/voxcpm2-ghana-english-ipa-latents \
V2_PRETTY="VoxCPM2 Ghanaian English — Precomputed AudioVAE Latents" \
V2_YAML_LANGS=en V2_CLIPS_HOURS="$EN_STATS" \
V2_LANGS="Ghanaian English (\`English_eng\`)" V2_NOTES="$NOTES" \
V2_DID_NOTE="language id 42 (continues the numbering of the 42 Ghanaian configs, so the two datasets can be trained together)" \
V2_PHONEMIZATION="- Transcripts are **read off the audio by ASR**, in the \`ghana-english-g2p\` convention — see below.
- The 42 Ghanaian languages are at \`ghanaopendata/voxcpm2-ghana-speech-ipa-latents\`.
- Audio for these same clips: \`ghanaopendata/ghana-english-speech-ipa\`." \
V2_SOURCE_TEXT="Derived from [\`ghanaopendata/ghana-english-tts-clean2\`](https://huggingface.co/datasets/ghanaopendata/ghana-english-tts-clean2) (first 200 h)." \
python push_latents_v2.py 2>&1 | grep -vE "^Creating|^Uploading|^Generating|it/s\]|ba/s\]|examples/s\]" | tail -3

echo "=== PUSH ENGLISH AUDIO $(date -u +%H:%M:%S)"
IPA_AUDIO_SRC=$D/ghana-speech-ipa-audio A_WIPE=1 A_ONLY=English_eng \
A_REPO=ghanaopendata/ghana-english-speech-ipa \
A_PRETTY="Ghanaian English Speech — Audio with IPA Transcripts" \
A_YAML_LANGS=en A_CLIPS_HOURS="$EN_STATS" A_SIZE_CAT="10K<n<100K" \
A_LANGS="Ghanaian English (\`English_eng\`)" A_NOTES="$NOTES" \
A_SOURCE_TEXT="Audio from [\`ghanaopendata/ghana-english-tts-clean2\`](https://huggingface.co/datasets/ghanaopendata/ghana-english-tts-clean2) (first 200 h). The 42 Ghanaian languages are at \`ghanaopendata/ghana-speech-ipa\`." \
python push_ipa_audio.py 2>&1 | grep -vE "^Creating|^Uploading|^Generating|it/s\]|ba/s\]|examples/s\]" | tail -3

echo "=== DUPLICATE TO ghananlpcommunity $(date -u +%H:%M:%S)"
python - <<'PY'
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
    try: print("  duplicated ->", json.load(urllib.request.urlopen(req, timeout=900)).get("url"), flush=True)
    except Exception as e: print("  [FAIL]", name, e, flush=True)
PY

echo "=== RELAUNCH TTS TRAINING $(date -u +%H:%M:%S)"
setsid bash -c "nohup /tmp/train_full.sh > /tmp/train_tts_final.log 2>&1 &"
sleep 30
grep -aoE "TRAIN START.*" /tmp/train_tts_final.log || true
setsid bash -c "nohup /tmp/prune_ckpts.sh > /tmp/prune_ckpts2.log 2>&1 &"
echo "=== EN REBUILD ALL DONE $(date -u +%H:%M:%S)"
