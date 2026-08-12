"""Push the audio+text+IPA datasets: one subset per language, real train/validation splits.

Unlike the latent datasets — whose `split` stays a *column* because
`train_voxcpm_finetune.py` filters on `r["split"]` — this dataset is for general use,
so the splits are actual HF splits and the column is dropped.

`audio` is cast to the `Audio` feature so the Hub player works and
`ds[0]["audio"]` decodes to a waveform; the FLAC bytes live in the parquet, there are
no external file references.

Env:
  IPA_AUDIO_SRC   parquet dir produced by build_ipa_audio_datasets.py
  A_REPO          target dataset repo
  A_ONLY/A_EXCLUDE  comma-separated config filters (English goes to its own repo)
  A_META_ONLY=1   only rewrite README/dataset_infos
"""
import glob, json, os, time

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")

from datasets import Audio, DatasetDict, load_dataset
from huggingface_hub import HfApi

SRC = os.environ.get("IPA_AUDIO_SRC", "/mnt/volume_d2wey28/data/ghana-speech-ipa-audio")
REPO = os.environ.get("A_REPO", "ghanaopendata/ghana-speech-ipa")
PRETTY = os.environ.get("A_PRETTY", "Ghana Speech — Audio with IPA Transcripts")
YAML_LANGS = os.environ.get("A_YAML_LANGS", "ak,ee,dag,fat,tw,ha")
CLIPS_HOURS = os.environ.get("A_CLIPS_HOURS", "")
LANGS = os.environ.get("A_LANGS", "")
SOURCE_TEXT = os.environ.get("A_SOURCE_TEXT", "")
NOTES = os.environ.get("A_NOTES", "")
SIZE_CAT = os.environ.get("A_SIZE_CAT", "100K<n<1M")

api = HfApi()
api.create_repo(REPO, repo_type="dataset", private=False, exist_ok=True)

if os.environ.get("A_WIPE") == "1":
    # push_to_hub replaces the shards of the configs it writes, but leaves files from
    # any config/split it is not touching. After a schema or row-count change that
    # means stale shards linger and the viewer serves a mix of old and new. Delete
    # everything first, in one commit, so the push is a true replace rather than a
    # merge. The repo itself survives, keeping its URL, likes and discussions.
    from huggingface_hub import CommitOperationDelete

    stale = [f for f in api.list_repo_files(REPO, repo_type="dataset")
             if f != ".gitattributes"]
    if stale:
        api.create_commit(
            REPO, repo_type="dataset",
            operations=[CommitOperationDelete(path_in_repo=f) for f in stale],
            commit_message="wipe before full re-push (avoid mixing old and new shards)",
        )
        print(f"[audio-push] wiped {len(stale)} existing files from {REPO}", flush=True)

files = sorted(glob.glob(os.path.join(SRC, "*.parquet")))
assert files, f"no files at {SRC}"
codes = sorted({os.path.basename(f).split("__")[0] for f in files})
ONLY = [c for c in os.environ.get("A_ONLY", "").split(",") if c.strip()]
EXCLUDE = [c for c in os.environ.get("A_EXCLUDE", "").split(",") if c.strip()]
if ONLY:
    codes = [c for c in codes if c in ONLY]
if EXCLUDE:
    codes = [c for c in codes if c not in EXCLUDE]
assert codes, f"no configs left after A_ONLY={ONLY} A_EXCLUDE={EXCLUDE}"
print(f"[audio-push] {REPO}: {len(codes)} subsets", flush=True)

if os.environ.get("A_META_ONLY") != "1":
    for code in codes:
        cfiles = sorted(glob.glob(os.path.join(SRC, f"{code}__*.parquet")))
        for att in range(1, 16):
            try:
                ds = load_dataset("parquet", data_files=cfiles, split="train")
                dd = DatasetDict({
                    "train": ds.filter(lambda r: r["split"] == "train"),
                    "validation": ds.filter(lambda r: r["split"] == "dev"),
                })
                dd = DatasetDict({
                    k: v.remove_columns("split").cast_column("audio", Audio(sampling_rate=16000))
                    for k, v in dd.items()
                })
                dd.push_to_hub(REPO, config_name=code, commit_message=f"Add {code}")
                print(f"[audio-push] {code}: train={len(dd['train'])} "
                      f"validation={len(dd['validation'])}", flush=True)
                break
            except Exception as e:
                print(f"[audio-push] {code} retry {att}: {type(e).__name__}: {str(e)[:120]}",
                      flush=True)
                time.sleep(10)
        else:
            raise RuntimeError(f"failed to push {code}")

# push_to_hub registers each subset by writing a `configs:` block into the README's YAML,
# and this script then overwrites that README — which de-registers every subset, so
# load_dataset(repo, "<language>") fails with "Available: ['default']" and the viewer
# errors. So the block has to be regenerated here, splits included.
CONFIGS_YAML = "configs:\n" + "\n".join(
    f"- config_name: {c}\n  data_files:\n"
    f"  - split: train\n    path: {c}/train-*\n"
    f"  - split: validation\n    path: {c}/validation-*"
    for c in codes
)

CARD = f"""---
license: cc-by-4.0
task_categories:
- text-to-speech
- automatic-speech-recognition
language:
{chr(10).join(f"- {l.strip()}" for l in YAML_LANGS.split(",") if l.strip())}
pretty_name: {PRETTY}
size_categories:
- {SIZE_CAT}
{CONFIGS_YAML}
---

# {PRETTY}

Speech with **both** transcript forms: the original orthography and the **IPA phoneme
sequence** read off the audio by ASR. Each **language is a subset**, with real
`train`/`validation` splits.

```python
from datasets import load_dataset
ds = load_dataset("{REPO}", "{codes[0]}", split="train")
ds[0]["audio"]   # decoded waveform, 16 kHz
ds[0]["text"]    # original orthography
ds[0]["ipa"]     # IPA phonemes
```

- **{CLIPS_HOURS}** across {len(codes)} subsets
- {LANGS}
- audio: **FLAC, 16 kHz mono** (lossless re-encode of the source WAV)

## Subsets (config_name = language code)
{chr(10).join(f"- `{c}`" for c in codes)}

## Format
| column | type | notes |
|---|---|---|
| `id` | string | clip id (a few source shards repeat ids, so it is not a unique key) |
| `audio` | audio | FLAC, 16 kHz mono — decodes to a waveform |
| `text` | string | **original written transcript** in the language's orthography |
| `ipa` | string | **IPA phonemes**, space-separated, punctuation kept |
| `duration` | float64 | seconds |
| `language` | string | config code |
| `dataset_id` | int32 | language id, shared with the latent datasets |

## Relationship to the latent datasets

This is the audio twin of
[`ghanaopendata/voxcpm2-ghana-speech-ipa-latents`](https://huggingface.co/datasets/ghanaopendata/voxcpm2-ghana-speech-ipa-latents)
and
[`ghanaopendata/voxcpm2-ghana-english-ipa-latents`](https://huggingface.co/datasets/ghanaopendata/voxcpm2-ghana-english-ipa-latents):
**the same clips**, the same per-language ids, and the same train/dev assignment — those
carry precomputed VoxCPM-2 AudioVAE latents instead of audio, for training without a
decode step. Use this one to listen, to check transcripts, or to train anything that needs
real audio.

## Source
{SOURCE_TEXT}
{NOTES}
"""
open("/tmp/_README_ipa_audio.md", "w").write(CARD)
for att in range(1, 16):
    try:
        api.upload_file(path_or_fileobj="/tmp/_README_ipa_audio.md", path_in_repo="README.md",
                        repo_id=REPO, repo_type="dataset")
        print("PUSH_IPA_AUDIO_DONE", flush=True)
        break
    except Exception as e:
        print(f"[audio-push] meta retry {att}: {type(e).__name__}: {str(e)[:120]}", flush=True)
        time.sleep(10)
