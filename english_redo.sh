#!/bin/bash
set -e
source /tmp/v2_env.sh
D=/mnt/volume_d2wey28/data

echo "=== waiting for twi ASR to free the GPU $(date -u +%H:%M:%S)"
until grep -q "TWI HEALTH ASR DONE" /tmp/twi_health_asr2.log; do sleep 30; done

echo "=== ENGLISH ASR (windowed) $(date -u +%H:%M:%S)"
source /mnt/volume_d2wey28/projects/ghana-phoneme-asr/.venv/bin/activate
cd /mnt/volume_d2wey28/projects/ipa-asr-merged
export PYTHONPATH=src
rm -rf $D/ghana-speech-ASR-IPA2/English_eng
python -m ghana_ipa_asr.batch \
  --model /mnt/volume_d2wey28/projects/ghana-phoneme-asr/release \
  --data $D/asr2-input/English_eng \
  --out $D/ghana-speech-ASR-IPA2/English_eng \
  --audio-col audio --text-col text --window-seconds 6 2>&1 | tail -2
deactivate

echo "=== MERGE + RELABEL + BUILD (English only) $(date -u +%H:%M:%S)"
source /mnt/volume_d2wey28/projects/voxcpm2-ghana-ipa/.venv/bin/activate
cd /mnt/volume_d2wey28/projects/voxcpm2-ghana-ipa/VoxCPM/training/ghana-tts-training
python merge_asr2_ipa.py --code English_eng 2>&1 | tail -2
rm -f $D/voxcpm2-ipa-latents-asr/English_eng__*.parquet
python relabel_latents_asr_ipa.py --code English_eng --workers 8 --min-rate 2.0 --force 2>&1 | tail -3
rm -f $D/ghana-speech-ipa-audio/English_eng__*.parquet
python build_ipa_audio_datasets.py --code English_eng --workers 8 2>&1 | tail -2

echo "=== ENGLISH STATS $(date -u +%H:%M:%S)"
python - <<PY
import glob, numpy as np, pyarrow.parquet as pq
PUNCT=set(".,;:!?()/—–")
fs=sorted(glob.glob("/mnt/volume_d2wey28/data/voxcpm2-ipa-latents-asr/English_eng__*.parquet"))
rows=0; secs=0.0; r=[]
for f in fs:
    t=pq.read_table(f, columns=["text","feat_t"])
    for txt,ft in zip(t.column("text").to_pylist(), t.column("feat_t").to_pylist()):
        rows+=1; s=ft*640/16000; secs+=s
        u=len([x for x in txt.split() if x not in PUNCT])
        if s>0: r.append(u/s)
r=np.array(r)
print(f"english kept: {rows} clips, {secs/3600:.0f} h")
print("rate: p1=%.1f p10=%.1f median=%.1f p90=%.1f"%tuple(np.percentile(r,[1,10,50,90])))
t=pq.read_table(fs[0], columns=["text","raw_text"]).slice(0,3).to_pylist()
for x in t:
    print("  raw:", x["raw_text"][:60])
    print("  ipa:", x["text"][:60])
PY
echo "=== ENGLISH REDO DONE $(date -u +%H:%M:%S)"
