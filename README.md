# DataGate

DataGate is a local-first, CPU-only **pre-flight auditor for ML datasets and training pipelines**. Point it
at a local folder or a remote dataset link, and optionally at your training code and DataLoaders. It catches
silent data and pipeline problems before you spend GPU hours on a training run.

> **Status: MVP v0.1 (Phases 1–3) + Phase 4 semantic checks.** Included:
> - ingestion: local files and remote streaming from HTTP, Hugging Face, Kaggle and Google Drive
> - data checks: integrity and schema, leakage (exact and near duplicates, temporal, group), label
>   distribution and shortcuts
> - a static pipeline-code linter and a live DataLoader probe, linked to the data findings
> - opt-in embedding checks: semantic duplicates, outliers, distribution shift and label errors
> - reporting (terminal, JSON, SARIF, offline HTML)
>
> See [PLAN.md](PLAN.md) and [PROGRESS.md](PROGRESS.md).

## Install

**With Python 3.10+ (any OS):** download the wheel from the
[latest release](https://github.com/akshat-1/DataGate/releases/latest), or install from source:

```bash
uv tool install datagate-0.1.2-py3-none-any.whl   # or: pipx install ...; from a checkout: uv tool install .
datagate doctor          # check the environment and optional extras
datagate demo --check    # audit bundled synthetic datasets and a buggy demo repo with seeded bugs (<10 s)
```

**Without Python:** the release also has a standalone `datagate` executable for Linux (x86-64, arm64), macOS
(Apple silicon) and Windows (x86-64). Unpack it and run it, for example
`tar -xzf datagate-0.1.2-linux-x86_64.tar.gz && ./datagate-0.1.2-linux-x86_64/datagate demo --check`.
It is a command-line program: run it from a terminal (on Windows, PowerShell: `.\datagate.exe demo`). Double-clicking it only shows the help. Every audit, report, `fix`, `ci-diff`, `view` and `benchmark` feature works from it. Two limits:
`probe` can only import what the executable bundles (numpy, pyarrow, Pillow), so to probe torch loaders,
install the wheel into your training environment; the `semantic` and `cloud` extras need the wheel as well.
The macOS executable is not notarized: after downloading, run
`xattr -d com.apple.quarantine datagate` once. Check downloads against `SHA256SUMS.txt`.

## Usage

```bash
# local folders and files: CSV/TSV/JSONL(.gz)/Parquet, image folders, .txt folders,
# Hugging Face save_to_disk directories, and .zip/.tar(.gz) archives
datagate audit ./data --out report.html --out report.json --out report.sarif

# remote links are streamed under hard caps and never blindly downloaded
datagate audit hf://datasets/org/name --inspect-only          # manifest, sizes, footers; no samples
datagate audit https://huggingface.co/datasets/org/name --max-samples 20000 --max-download-mb 500
datagate audit https://example.com/train.parquet --remote-files "*.parquet"
datagate audit https://example.com/data.tar.gz --full-stream  # exact scan (archive guards stay on)
datagate audit https://www.kaggle.com/datasets/owner/slug      # or kaggle.com/competitions/<name>
datagate audit https://drive.google.com/drive/folders/<id>     # shared files, folders and Sheets
```

What the checks catch, beyond file integrity:

- **leakage across splits:**
  - exact duplicates: content hashes, plus normalized feature rows for tabular data
  - near-duplicate images: perceptual hashes, so resized or re-encoded copies match
  - near-duplicate texts: MinHash, so lightly edited copies match
  - identical samples with conflicting labels
  - evaluation rows timestamped inside the training period (checked per series for time series)
  - overlapping time windows
  - the same user, patient or document in more than one split
- **label distribution:** class imbalance, labels that occur only in evaluation splits, train classes missing
  from evaluation, and label shift between splits.
- **spurious shortcuts:** resolution, colour mode, file type, file size, text length or file-name patterns
  that predict the label.

### Training code and DataLoaders

```bash
# static linter: parses your code, never runs it
datagate check-code ./src --target-column price --out code.sarif

# live probe: imports module:function, which returns {"train": dl, "val": dl}, a (train, val[, test]) tuple
# or one loader, then reads a few batches per loader in a subprocess (CPU only unless --allow-gpu)
datagate probe mypkg.data:get_loaders --pythonpath . --kwargs '{"root": "data"}' --batches 10

# everything in one report; data findings are linked to the code that causes them
datagate audit ./data --code ./src --probe mypkg.data:get_loaders --out report.html
```

> **`probe` and `audit --probe` import and execute your code.** Run them only on code you trust. The probe
> runs in a separate process with a timeout (`--timeout`, default 120 s), and CUDA is hidden from it unless
> you pass `--allow-gpu`. `check-code` only parses files.

In a notebook, `datagate.probe_loaders(train_dl, val_dl)` runs the same checks in-process and returns the
report object.

| rule | catches | default |
|---|---|---|
| `FIT_BEFORE_SPLIT` | a scaler, imputer, vectorizer, PCA or selector fitted on data that is split afterwards | HIGH |
| `TRAIN_EVAL_NORM_DRIFT` | train/eval pipelines with different `Normalize` values, final size or `ToTensor` scaling | HIGH |
| `RANDOM_AUG_IN_EVAL` | random crops, flips, jitter etc. in an evaluation pipeline (torchvision, albumentations) | HIGH |
| `EVAL_SHUFFLE_OR_TRAIN_UNSHUFFLED` | an unshuffled training loader or a shuffled evaluation loader | WARN |
| `DROP_LAST_EVAL_DATA` | `drop_last=True` on an evaluation loader | HIGH |
| `UNSEEDED_DATALOADER_WORKERS` | `num_workers>0` without `worker_init_fn` while the dataset draws random numbers; HIGH when an RNG object built in `__init__` is copied into every worker | WARN/HIGH |
| `TARGET_LEAK_FEATURE_COL` | the target column left in the features, or columns that look recorded after the outcome (WARN) | HIGH |
| `PROBE_LOADER_ERROR` / `PROBE_EMPTY_LOADER` | a loader that crashes, hangs or yields nothing | CRITICAL/HIGH |
| `PROBE_NAN_INF_BATCH` | NaN or Inf in real batches | CRITICAL |
| `PROBE_UNNORMALIZED_INPUT` / `PROBE_UINT8_INPUT` | float inputs still in 0–255, or uint8 tensors | HIGH/INFO |
| `PROBE_DOUBLE_NORMALIZED` | evaluation inputs normalized twice (ImageNet, 0.5/0.5, CIFAR, MNIST or your own literals) | HIGH |
| `PROBE_TRAIN_VAL_RANGE_DRIFT` | per-channel mean/std of eval inputs far from train | HIGH |
| `PROBE_*SHAPE*` / `PROBE_DTYPE_MISMATCH` / `PROBE_LABEL_RANGE` | shape, dtype and label-range inconsistencies between loaders | WARN–HIGH |
| `PROBE_EVAL_NONDETERMINISTIC` | evaluation batches that change between two passes | HIGH |

Linter rules fire only when the train/eval role is clear from names, dict keys, function names or `if
is_train:` branches. Silence one with `# datagate: ignore[RULE]` on the line (or a comment line just above),
or with `code.ignore_rules` in config.

### Semantic checks (opt-in)

```bash
pip install 'datagate[semantic]'     # fastembed (ONNX, CPU) + scikit-learn; no torch needed
datagate audit ./data --semantic                      # text: bge-small-en-v1.5, images: CLIP ViT-B/32
datagate audit ./data --semantic --label-noise --out report.html   # also writes label_suspects.csv
datagate audit ./data --embeddings my_embeddings.parquet           # your own vectors (sample_id, embedding)
datagate audit ./data --semantic --encoder hashing                 # model-free baseline, nothing downloaded
datagate demo --semantic --check                                   # offline demo of all four checks
```

| rule | catches | default |
|---|---|---|
| `SEMANTIC_DUP_CROSS_SPLIT` | paraphrases, heavy crops and re-renders of training samples in eval splits that no hash matched | HIGH |
| `EMBEDDING_OUTLIER` | eval samples far from every training neighbour (above Q3 + 3·IQR of train's own distances) | INFO/WARN |
| `CLUSTER_SHIFT` | an embedding cluster ≥ 5× over-represented in an eval split, or absent from train | WARN |
| `COVARIATE_SHIFT` | a train-vs-eval classifier reaching out-of-fold ROC AUC ≥ 0.75 (HIGH ≥ 0.85) | WARN/HIGH |
| `SUSPECTED_LABEL_ERROR` | samples whose out-of-fold kNN + linear-probe predictions confidently disagree with the label (tabular data uses its own features, no model needed) | WARN |

Notes:
- The first `--semantic` run downloads the ONNX model for the data's modality once into `~/.cache/datagate/models`.
  That is the only network access the semantic layer makes. `datagate doctor` shows which models are cached.
- Embeddings are computed for a deterministic sample per split (by default 20,000 train and 5,000 per eval
  split; `--semantic-max-samples`). Findings from a sample are marked as estimates.
- Pairs that the exact or near-duplicate hash rules already reported are not repeated.
- Label-error ranking runs only when the labels are clearly predictable from the features (out-of-fold
  balanced accuracy at least halfway between chance and perfect); otherwise the report says why it was skipped.

Matching uses multi-index hashing and LSH bands, so it does not compare every pair. It also skips very
common hash buckets, such as blank images.

Splits come from file and folder names (`train`/`val`/`test` and synonyms), from a `split` column, or from
`.datagate.yaml`. Labels, text, ids, groups and timestamps are inferred from column names. Override any of
them with flags such as `--label-column`, or in config.

Every remote report carries a **Scan Coverage Badge** (`Remote Full Stream`, `Remote Bounded Sample` or
`Metadata Only`; `Code Only` for `check-code`/`probe`). Findings from a bounded scan are marked as estimates, not observed facts.

### Large archives, buckets and shards

```bash
datagate audit https://example.com/images.zip --max-samples 2000   # stratified per split/class over Range reads
datagate audit "https://example.com/shards/train-{0000..0099}.tar"  # WebDataset: evenly spaced shards
pip install 'datagate[cloud]'
datagate audit s3://bucket/dataset/ --anon                          # also gs:// az:// abfs:// (default credential chains)
```

ZIP central directories and uncompressed `.tar` headers are read over HTTP Range requests, so a bounded scan
samples every class without downloading the archive. `.tar.gz` cannot be seeked, so it is streamed in order;
a bounded scan of a class-sorted stream is flagged with `REMOTE_SAMPLING_SKEW`. Transient errors (429, 5xx,
resets) are retried with jittered backoff that honours `Retry-After`.

### CI: caching and report diffs

```bash
datagate audit hf://datasets/org/name --cache-dir .datagate-cache --out new.json   # unchanged sources are not re-read
datagate ci-diff base.json new.json --fail-on new:HIGH,schema-change,leakage-increase --markdown pr-comment.md
datagate cache info --cache-dir .datagate-cache
```

The cache stores per-sample fingerprints, never media or text. A report is reused only when every file's
validator (ETag, LFS oid, CRC or mtime) is strong and unchanged. When the same pinned source returns different
content, the audit reports `UPSTREAM_DRIFT`. `ci-diff` matches findings by rule and scope, so findings that only
grew with the data are not reported as new. It also reports per-split counts, schema changes and label-distribution
shift, and labels plain growth as expected.

### Fixing what was found

```bash
datagate fix ./data --report report.json --out-dir fixes/ --code ./src   # --strategy auto|group|time|dedup
datagate audit ./data --manifest fixes/splits_manifest.csv --exclude fixes/exclude_ids.json   # verify
cd src && patch -p1 < ../fixes/code_fixes.diff                           # after reviewing the patch
```

`fix` never modifies data or code. It writes `exclude_ids.json` (conflicting-label duplicates and cross-split
copies; `--keep train|eval` chooses which copy stays), `splits_manifest.csv` (a leak-free re-split that keeps
duplicate clusters and groups together, or cuts by time with an optional `--embargo`), and a unified diff with
conservative patches for the static code findings.

### Profiling DataLoaders

```bash
# time every loader: per-sample fetch vs transform, collate, main-loop stalls, worker memory
datagate probe mypkg.data:get_loaders --profile --step-ms 40 --sweep-workers 0,2,4,8
```

`--profile` rebuilds each torch `DataLoader` around a timing wrapper with the same sampler, collate and worker
settings, then reads `--profile-batches` batches (default 30). `--step-ms` simulates your training step, so
the report can say what share of the step would be spent waiting for data. `--sweep-workers` measures each
worker count and recommends the smallest one within 10% of the best throughput. Other iterables are timed per
batch only.

| rule | catches |
|---|---|
| `LOADER_WORKER_STARVATION` | the training step would wait on data (stall share with `--step-ms`, or ≥ 20 ms per batch) |
| `LOADER_IO_BOUND` / `LOADER_TRANSFORM_BOUND` | why: most of `__getitem__` is waiting rather than CPU, or spent in `dataset.transform` |
| `LOADER_COLLATE_OVERHEAD` | `collate_fn` takes ≥ 30% of data time |
| `LOADER_BATCH_SPIKES` | batches far slower than the median (slow files, cache misses) |
| `LOADER_WORKER_MEMORY_GROWTH` | worker RSS growing steadily (caches, copy-on-access of Python objects) |
| `LOADER_SLOW_STARTUP` | first batch much slower than the rest, while workers are not persistent |
| `LOADER_PROFILE_SUMMARY` (INFO) | throughput, the breakdown, the sweep and suggested `num_workers` / `prefetch_factor` / `persistent_workers` |

### Triage viewer

```bash
datagate audit ./data --out report.json
datagate view report.json --dataset ./data --out-dir triage/ --open
```

This serves a local page for going through findings. It shows duplicate pairs side by side, with an overlay
slider for images and word highlights for text files. It also lists label suspects with their suggested class,
and draws label distribution charts. Keys: `j`/`k` move between findings, `n`/`p` step through evidence, `a`
excludes the sample and `r` keeps it. Decisions are stored in the browser; **Export** writes
`triage/exclude_ids.json` (readable by `audit --exclude`) and `relabel_suggestions.csv`.

For remote datasets, add `--save-evidence DIR` to the audit. While the scan streams, it writes small previews
(JPEGs of at most 256 px, or text and table-row snippets) to a size-capped spool (`--evidence-max-mb`, default
256). Afterwards it keeps only the samples that appear as evidence in a finding, with `DIR/index.json`.
Nothing is downloaded a second time. `datagate view report.json --evidence DIR` serves those previews; an
`evidence/` folder next to the report is picked up automatically.

```bash
datagate audit hf://datasets/org/name --save-evidence evidence/ --out report.json
datagate view report.json            # finds ./evidence next to report.json
```

The viewer binds only to 127.0.0.1. It rejects requests whose Host header is not a loopback name, and it
needs the per-session token printed at start-up. It serves media only from inside `--dataset` or the evidence
folder, after resolving symlinks, and it never writes to the dataset. It loads nothing from the network.

### Benchmark

```bash
datagate benchmark --out bench/ -j 8          # 50 seeded scenarios + clean controls, fully offline
datagate benchmark --list --only remote       # filter by name glob or category
```

Each scenario runs in its own subprocess, with no credentials and a private HOME. `scorecard.md` reports recall
per rule, the false-positive rate on clean controls, wall time and peak memory. `scorecard.json` is reproducible
for a given seed, except for its `perf` block. `benchmarks/run_public_audit.py` (opt-in, live) turns an audit of
a public dataset into a page from `benchmarks/public_audits/TEMPLATE.md`.

## Presets and configuration

| preset | checks | remote caps | fails on |
|---|---|---|---|
| `quick` | integrity, schema, exact duplicates, code linter, probe (5 batches) | 5k samples / 100 MB | CRITICAL |
| `standard` (default) | everything enabled | 20k / 500 MB | CRITICAL |
| `strict` | everything, with tighter thresholds | 20k / 500 MB | HIGH |

```yaml
# .datagate.yaml
preset: standard
dataset: {label_column: target, splits: {train: data/train, test: data/holdout}}
remote: {max_samples: 50000, files: ["*.parquet"]}
checks: {disable: [CONSTANT_FEATURE], severity_overrides: {MIXED_IMAGE_MODES: INFO}}
code: {paths: [src], target_columns: [price], ignore_rules: [EVAL_SHUFFLE_OR_TRAIN_UNSHUFFLED]}
semantic: {enabled: true, label_noise: true, max_train: 20000, max_eval: 5000}
thresholds: {semantic_text_cosine: 0.92, covariate_auc_warn: 0.75}
```

## Exit codes

`0` pass · `1` a finding at or above `fail_on` · `2` usage/config error · `3` remote access error (auth,
gated, private, rate-limited) · `4` internal error · `130` interrupted (temp files are always removed).

## Credentials

Credentials are read only from standard locations:

- `HF_TOKEN` (or `~/.cache/huggingface/token`)
- `KAGGLE_USERNAME`/`KAGGLE_KEY` (or `~/.kaggle/kaggle.json`)
- `GOOGLE_API_KEY`, which is optional and only used to list Drive folders with file sizes
- cloud buckets: the standard AWS, Google Cloud and Azure credential chains (or `--anon` for public buckets)

They are never accepted as flags, and they are scrubbed from every log and report. Query-string secrets in
URLs, such as signed download URLs, are redacted too.

Credentials are sent only to their own provider's API host. Redirects to storage hosts (signed URLs) are
followed without them. Google Drive files must be shared as "Anyone with the link".

## Development

```bash
uv pip install -e ".[dev]"
ruff check src tests && mypy src && pytest     # offline: sockets are limited to localhost
```
