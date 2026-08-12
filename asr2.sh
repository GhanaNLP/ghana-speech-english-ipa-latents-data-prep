#!/bin/bash
# Re-transcribe with the CORRECT front-end (per-utterance normalisation), using
# phoneme-asr-batch/phonemise.py instead of our raw-waveform ONNX script.
# Only the shards the latents actually use are processed (~208 of 434).
set -e
source /mnt/volume_d2wey28/projects/ghana-phoneme-asr/.venv/bin/activate
export TMPDIR=/mnt/volume_d2wey28/tmp
MODEL=/mnt/volume_d2wey28/projects/ghana-phoneme-asr/release
IN=/mnt/volume_d2wey28/data/asr2-input
OUT=/mnt/volume_d2wey28/data/ghana-speech-ASR-IPA2
cd /mnt/volume_d2wey28/projects/phoneme-asr-batch

echo "=== staging shards $(date -u +%H:%M:%S)"
python - <<'PY'
import glob, os
LAT = "/mnt/volume_d2wey28/data/voxcpm2-ipa-latents-asr"
GHANA = "/mnt/volume_d2wey28/data/ghana-speech"
IN = "/mnt/volume_d2wey28/data/asr2-input"
n = 0
for f in sorted(glob.glob(LAT + "/*.parquet")):
    base = os.path.basename(f)
    code, shard = base.split("__", 1)
    src = os.path.join(GHANA, code, shard)
    if not os.path.exists(src):
        continue
    d = os.path.join(IN, code)
    os.makedirs(d, exist_ok=True)
    dst = os.path.join(d, shard)
    if not os.path.islink(dst):
        os.symlink(src, dst)
    n += 1
print(f"staged {n} shards across {len(os.listdir(IN))} configs", flush=True)
PY

echo "=== transcribing $(date -u +%H:%M:%S)"
for d in "$IN"/*/; do
  code=$(basename "$d")
  python phonemise.py --model "$MODEL" --data "$d" --out "$OUT/$code" \
      --audio-col audio --text-col text 2>&1 | tail -2
  echo "--- $code done $(date -u +%H:%M:%S)"
done
echo "=== ASR2 ALL DONE $(date -u +%H:%M:%S)"
