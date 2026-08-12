"""Push a single-config audio dataset (audio + transcript + IPA) to the Hub.

For datasets that are one corpus rather than a set of per-language subsets — so no
`split` column to fan out and no `dataset_id`. Sibling of push_ipa_audio.py, which
handles the per-language layout.

`audio` is cast to the `Audio` feature so the Hub player works and `ds[0]["audio"]`
decodes to a waveform. Existing files are deleted in one commit first (`S_WIPE=1`), so a
re-push replaces rather than merges with older shards.

Env:
  S_SRC     parquet dir to publish
  S_REPO    target dataset repo
  S_TITLE / S_SUMMARY / S_SOURCE / S_NOTES / S_YAML_LANGS / S_SIZE_CAT / S_TEXT_COL
  S_WIPE=1  delete existing files first
"""
import glob, os, time

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")

import pyarrow.parquet as pq
from datasets import Audio, load_dataset
from huggingface_hub import CommitOperationDelete, HfApi

SRC = os.environ["S_SRC"]
REPO = os.environ["S_REPO"]
TITLE = os.environ.get("S_TITLE", REPO.split("/")[-1])
SUMMARY = os.environ.get("S_SUMMARY", "")
SOURCE = os.environ.get("S_SOURCE", "")
NOTES = os.environ.get("S_NOTES", "")
YAML_LANGS = os.environ.get("S_YAML_LANGS", "tw")
SIZE_CAT = os.environ.get("S_SIZE_CAT", "10K<n<100K")
TEXT_COL = os.environ.get("S_TEXT_COL", "transcription")

files = sorted(glob.glob(os.path.join(SRC, "*.parquet")))
assert files, f"no parquet at {SRC}"
rows = sum(pq.ParquetFile(f).metadata.num_rows for f in files)
hours = sum(sum(pq.read_table(f, columns=["duration"]).column("duration").to_pylist())
            for f in files) / 3600
print(f"[simple-push] {REPO}: {len(files)} shards, {rows} clips, {hours:.0f} h", flush=True)

api = HfApi()
api.create_repo(REPO, repo_type="dataset", private=False, exist_ok=True)

if os.environ.get("S_WIPE") == "1":
    stale = [f for f in api.list_repo_files(REPO, repo_type="dataset")
             if f != ".gitattributes"]
    if stale:
        api.create_commit(
            REPO, repo_type="dataset",
            operations=[CommitOperationDelete(path_in_repo=f) for f in stale],
            commit_message="wipe before full re-push (avoid mixing old and new shards)")
        print(f"[simple-push] wiped {len(stale)} existing files", flush=True)

for att in range(1, 16):
    try:
        ds = load_dataset("parquet", data_files=files, split="train")
        ds = ds.cast_column("audio", Audio(sampling_rate=16000))
        ds.push_to_hub(REPO, commit_message="Add audio + transcript + IPA")
        print(f"[simple-push] pushed {len(ds)} clips", flush=True)
        break
    except Exception as e:
        print(f"[simple-push] retry {att}: {type(e).__name__}: {str(e)[:140]}", flush=True)
        time.sleep(15)
else:
    raise RuntimeError("push failed")

CARD = f"""---
license: cc-by-4.0
task_categories:
- automatic-speech-recognition
- text-to-speech
language:
{chr(10).join(f"- {l.strip()}" for l in YAML_LANGS.split(",") if l.strip())}
pretty_name: {TITLE}
size_categories:
- {SIZE_CAT}
---

# {TITLE}

{SUMMARY}

```python
from datasets import load_dataset
ds = load_dataset("{REPO}", split="train")
ds[0]["audio"]            # decoded waveform, 16 kHz
ds[0]["{TEXT_COL}"]       # transcript
ds[0]["ipa"]              # IPA phonemes, space-separated
```

- **{rows:,} clips · ~{hours:.0f} h**
- audio: **FLAC, 16 kHz mono** (lossless re-encode of the source WAV)

## Format
| column | type | notes |
|---|---|---|
| `id` | string | clip id, from the source audio filename |
| `audio` | audio | FLAC, 16 kHz mono — decodes to a waveform |
| `{TEXT_COL}` | string | transcript, as published in the source dataset |
| `ipa` | string | **IPA phonemes**, space-separated, punctuation kept |
| `duration` | float64 | seconds |

## Source
{SOURCE}
{NOTES}
"""
open("/tmp/_README_simple.md", "w").write(CARD)
for att in range(1, 16):
    try:
        api.upload_file(path_or_fileobj="/tmp/_README_simple.md", path_in_repo="README.md",
                        repo_id=REPO, repo_type="dataset")
        print("PUSH_SIMPLE_AUDIO_DONE", flush=True)
        break
    except Exception as e:
        print(f"[simple-push] meta retry {att}: {type(e).__name__}: {str(e)[:120]}", flush=True)
        time.sleep(10)
