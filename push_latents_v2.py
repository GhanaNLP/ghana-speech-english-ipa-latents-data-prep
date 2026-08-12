import os, time, glob, json
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
from huggingface_hub import HfApi
from datasets import load_dataset, load_dataset_builder
from datasets.info import DatasetInfo

SRC = os.environ.get("V2_SRC", "/mnt/volume_d2wey28/data/voxcpm2-ipa-latents")
GLOB = os.environ.get("V2_GLOB", "*.parquet")
# Canonical repo id. This was renamed on the Hub; pushing to the old name still works
# (the Hub follows the redirect) but the datasets-server 404s on a stale alias with
# "The dataset has been renamed", which silently breaks the dataset viewer.
REPO = os.environ.get("V2_REPO", "ghanaopendata/voxcpm2-ghana-speech-ipa-latents")
PRETTY = os.environ.get("V2_PRETTY", "VoxCPM2 Ghana — Precomputed AudioVAE Latents")
LANGS = os.environ.get("V2_LANGS",
    "42 Ghanaian languages (Akuapem Twi, Asante Twi, Anyin, Avatime, Bassar-Ntcham, "
    "Bimoba, Birifor-Southern, Bissa, Buli, Chumburung, Dagaare, Dagbani, Dangme, Deg, "
    "Ewe, Fante, Fulfulde-Maasina, Gikyode, Gonja, Hausa, Kabiye, Kasem, Konkomba, "
    "Konni, Kusaal, Lelemi, Mampruli, Nawuri, Ninkare, Nkonya, Ntrubo, Nzema, Paasaal, "
    "Sehwi, Sekpele, Selee, Sisaala-Tumulung, Siwu, Tampulma, Tem, Tuwuli, Vagla)")
CLIPS_HOURS = os.environ.get("V2_CLIPS_HOURS", "392,521 clips · ~840 h")
PHONEMIZATION = os.environ.get("V2_PHONEMIZATION",
    "- The 42 Ghanaian languages were phonemized with "
    "[`GhanaNLP/ghana-g2p`](https://github.com/GhanaNLP/ghana-g2p) "
    "(via the `ghana-speech-IPA` pipeline).\n"
    "- English is phonemized with "
    "[`GhanaNLP/ghana-english-g2p`](https://github.com/GhanaNLP/ghana-english-g2p) "
    "(curated lexicon + espeak fallback) and published separately at "
    "`ghanaopendata/voxcpm2-ghana-english-ipa-latents`.")
SOURCE_TEXT = os.environ.get("V2_SOURCE_TEXT",
    "Derived from the `ghana-speech` audio parquets and their `ghana-speech-IPA` "
    "phonemizations, capped at 20 h per language.")
DID_NOTE = os.environ.get("V2_DID_NOTE",
    "language id (sorted position of `CODE` among the Ghanaian configs)")

api = HfApi()
if os.environ.get("V2_RESET") == "1":
    print(f"[push] deleting existing {REPO} (reset)", flush=True)
    api.delete_repo(REPO, repo_type="dataset", missing_ok=True)
api.create_repo(REPO, repo_type="dataset", private=False, exist_ok=True)

if os.environ.get("V2_WIPE") == "1":
    # push_to_hub replaces the shards of the configs it writes, but leaves files from
    # any config/split it is not touching — so after a schema or row-count change the
    # repo would serve a mix of old and new. Delete everything first, in one commit,
    # making the push a true replace. The repo keeps its URL, likes and discussions.
    from huggingface_hub import CommitOperationDelete

    stale = [f for f in api.list_repo_files(REPO, repo_type="dataset")
             if f != ".gitattributes"]
    if stale:
        api.create_commit(
            REPO, repo_type="dataset",
            operations=[CommitOperationDelete(path_in_repo=f) for f in stale],
            commit_message="wipe before full re-push (avoid mixing old and new shards)",
        )
        print(f"[push] wiped {len(stale)} existing files from {REPO}", flush=True)

print(f"[push] {REPO} (public), subset per language", flush=True)

files = sorted(glob.glob(os.path.join(SRC, GLOB)))
assert files, f"no files at {SRC}/{GLOB}"
codes = sorted({os.path.basename(f).split("__")[0] for f in files})
# English lives in its own repo, so the two pushes select configs by name rather
# than by glob (a code can't be excluded with a glob pattern)
ONLY = [c for c in os.environ.get("V2_ONLY", "").split(",") if c.strip()]
EXCLUDE = [c for c in os.environ.get("V2_EXCLUDE", "").split(",") if c.strip()]
if ONLY:
    codes = [c for c in codes if c in ONLY]
if EXCLUDE:
    codes = [c for c in codes if c not in EXCLUDE]
assert codes, f"no configs left after V2_ONLY={ONLY} V2_EXCLUDE={EXCLUDE}"
files = [f for f in files if os.path.basename(f).split("__")[0] in codes]
print(f"[push] {len(codes)} subsets: {codes}", flush=True)

if os.environ.get("V2_META_ONLY") != "1":
    for code in codes:
        cfiles = sorted(glob.glob(os.path.join(SRC, f"{code}__*.parquet")))
        for att in range(1, 16):
            try:
                ds = load_dataset("parquet", data_files=cfiles, split="train")
                ds.push_to_hub(REPO, config_name=code, commit_message=f"Add {code}")
                print(f"[push] {code}: {len(ds)} clips", flush=True)
                break
            except Exception as e:
                print(f"[push] {code} retry {att}: {type(e).__name__}: {str(e)[:120]}", flush=True)
                time.sleep(10)
        else:
            raise RuntimeError(f"failed to push {code}")

# --- dataset_infos.json (registers each language as a named subset) ---
sample = files[0]
base_info = load_dataset_builder("parquet", data_files=[os.path.join(SRC, os.path.basename(sample))])
if base_info.info.features is not None:
    features_json = base_info.info.features.to_dict()
else:
    # newer datasets versions leave builder features unresolved until prepare;
    # the parquet schema carries everything we need
    import pyarrow.parquet as _pq
    from datasets import Features
    features_json = Features.from_arrow_schema(_pq.read_schema(sample)).to_dict()
infos = {}
for i, code in enumerate(codes):
    infos[code] = {
        "description": "", "citation": "", "homepage": "", "license": "",
        "features": features_json,
        "post_processed": None, "supervised_keys": None,
        "builder_name": "parquet", "dataset_name": code, "config_name": code,
        "version": {"version_str": "0.0.0", "major": 0, "minor": 0, "patch": 0},
        "splits": None, "download_checksums": None, "download_size": None,
        "post_processing_size": None, "dataset_size": None, "size_in_bytes": None,
    }
for code in codes:
    DatasetInfo.from_dict(infos[code])  # validate round-trip
open("/tmp/_v2_dataset_infos.json", "w").write(json.dumps(infos, indent=2))
print(f"[push] wrote dataset_infos.json for {len(infos)} configs", flush=True)

YAML_LANGS = os.environ.get("V2_YAML_LANGS", "ak,ee,dag,fat,tw,ha")
# appended verbatim after the Source section (known limitations, caveats, ...)
NOTES = os.environ.get("V2_NOTES", "")

# push_to_hub registers each subset by writing a `configs:` block into the README's YAML,
# and this script then overwrites that README — which de-registers every subset, so
# load_dataset(repo, "<language>") fails with "Available: ['default']" and the viewer
# errors. So the block has to be regenerated here.
CONFIGS_YAML = "configs:\n" + "\n".join(
    f"- config_name: {c}\n  data_files:\n  - split: train\n    path: {c}/train-*"
    for c in codes
)

CARD = f"""---
license: cc-by-4.0
task_categories:
- text-to-speech
language:
{chr(10).join(f"- {l.strip()}" for l in YAML_LANGS.split(",") if l.strip())}
pretty_name: {PRETTY}
size_categories:
- 100K<n<1M
{CONFIGS_YAML}
---

# {PRETTY}

Precomputed **VoxCPM-2 AudioVAE latents** for a Ghanaian multilingual TTS fine-tune,
ready for training with the official `train_voxcpm_finetune.py`
(`train_manifest: ghana-latents`). No audio decoding or VAE encoding needed at train
time — the latent `feat` is fed straight to the VoxCPM-2 model with the IPA transcript.

Each **language is a dataset subset**:

```python
from datasets import load_dataset
ds = load_dataset("{REPO}", "{codes[0]}", split="train")
```

- **{CLIPS_HOURS}** across {len(codes)} subsets
- {LANGS}
- AudioVAE from VoxCPM-2: **64-dim, hop 640 (~25 fps)**

## Subsets (config_name = language code)
{chr(10).join(f"- `{c}`" for c in codes)}

## Phonemization
Transcripts in `text` are **IPA phonemes** (space-separated, punctuation kept).
{PHONEMIZATION}

> **Inference note:** a TTS fine-tuned on these latents was trained on **IPA text**.
> To synthesize new utterances, phonemize the input text into the same
> space-separated IPA convention (`ghana-g2p` for Ghanaian languages,
> `ghana-english-g2p` for English) and pass that IPA string to the model. Note the
> training labels are *ASR-read* pronunciations while a g2p phonemizer produces
> *predicted* ones, so the two conventions agree on inventory but can differ on
> individual words.

## Format (each subset: parquet shards `CODE__*.parquet`)
| column | type | notes |
|---|---|---|
| `id` | string | clip id, joinable back to the source audio dataset (a few source shards repeat ids, so it is not a unique key) |
| `feat` | binary | fp16 AudioVAE latent, shape `[feat_t, 64]`. Reconstruct: `np.frombuffer(feat, np.float16).reshape(feat_t, 64)` |
| `feat_t` | int32 | number of latent frames (~25 per second) |
| `text` | string | **IPA phoneme transcript** (space-separated, punctuation kept) — the training input |
| `raw_text` | string | the **original written transcript** in the language's orthography |
| `text_ids` | list[int32] | Llama token ids of `text` (informational; train re-tokenizes) |
| `dataset_id` | int32 | {DID_NOTE} |
| `split` | string | `train` / `dev` (first 40 clips per language) |

`text` holds IPA rather than orthography because the finetune script re-tokenizes
`text` directly. `raw_text` keeps the orthography available for inspection,
filtering, and training a grapheme model on the same latents.

## Source
{SOURCE_TEXT}
{NOTES}
"""
open("/tmp/_README_v2_lat.md", "w").write(CARD)

for att in range(1, 16):
    try:
        api.upload_file(path_or_fileobj="/tmp/_README_v2_lat.md", path_in_repo="README.md", repo_id=REPO, repo_type="dataset")
        api.upload_file(path_or_fileobj="/tmp/_v2_dataset_infos.json", path_in_repo="dataset_infos.json", repo_id=REPO, repo_type="dataset")
        print("PUSH_LATENTS_V2_DONE", flush=True)
        break
    except Exception as e:
        print(f"[push] meta retry {att}: {type(e).__name__}: {str(e)[:120]}", flush=True)
        time.sleep(10)
