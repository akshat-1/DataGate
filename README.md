<div align="center">

# DataGate

**Pre-flight checks for ML datasets and training pipelines: find data bugs before they cost GPU hours.**

[![CI](https://github.com/akshat-1/DataGate/actions/workflows/ci.yml/badge.svg)](https://github.com/akshat-1/DataGate/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/akshat-1/DataGate)](https://github.com/akshat-1/DataGate/releases/latest)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue)
![Platforms](https://img.shields.io/badge/platforms-Linux%20%7C%20macOS%20%7C%20Windows-lightgrey)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

</div>

DataGate is a command-line tool that audits a dataset, and optionally the code that loads it, **before** you
train. Point it at a local folder or a remote dataset link (Hugging Face, Kaggle, Google Drive, HTTP, S3/GCS/Azure).
It reports corrupt files, leakage between train and test, label problems, shortcut features, and bugs in your
transforms and DataLoaders. The output is a terminal summary plus HTML, JSON and SARIF reports.

- **Local-first and CPU-only.** It needs no GPU, no account and no server, and your data never leaves your
  machine.
- **Safe on remote data.** It reads remote datasets as a bounded, sampled stream instead of downloading them,
  and every report says whether it is a full scan or an estimate.
- **Read-only.** It never modifies your data or code. Fixes are written as separate files for you to review.
- **CI-ready.** Exit codes, SARIF, report diffs and a fingerprint cache let it gate a pipeline.

---

## Contents

- [What it detects](#what-it-detects)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Usage](#usage)
  - [Desktop app (browser UI)](#desktop-app-browser-ui)
  - [Auditing datasets](#auditing-datasets)
  - [Remote datasets](#remote-datasets)
  - [Training code and DataLoaders](#training-code-and-dataloaders)
  - [Profiling DataLoaders](#profiling-dataloaders)
  - [Semantic checks](#semantic-checks-optional)
  - [Fixing what was found](#fixing-what-was-found)
  - [Triage viewer](#triage-viewer)
  - [CI integration](#ci-integration)
  - [Benchmark](#benchmark)
- [Reports](#reports)
- [Configuration](#configuration)
- [Credentials and security](#credentials-and-security)
- [Rule reference](#rule-reference)
- [Exit codes](#exit-codes)
- [Development](#development)
- [License](#license)

---

## What it detects

DataGate has 78 rules in six categories. The full list is in the [rule reference](#rule-reference).

| Category | Examples |
|---|---|
| **Integrity** | corrupt or truncated images, decompression bombs, zero-byte files, bad text encodings and mojibake, NaN/Inf values, constant or empty columns, missing labels, schema drift between splits |
| **Leakage** | exact and near-duplicate images (perceptual hash), texts (MinHash) and tabular rows across splits; duplicates with conflicting labels; eval data timestamped inside the training period; the same user, patient or document in several splits |
| **Distribution** | class imbalance, labels unseen in train, label shift, spurious shortcuts (for example one class that is all grayscale) and, optionally, embedding duplicates, outliers, covariate shift and likely label errors |
| **Pipeline code** | preprocessing fitted before the split, train/eval normalization mismatch, random augmentation in eval, shuffling mistakes, `drop_last` on eval, unseeded workers, the target left in the features |
| **Loader runtime** | NaN batches, unnormalized or double-normalized inputs, shape/dtype/label mismatches, nondeterministic eval batches, data-loading bottlenecks, worker memory growth |
| **Remote coverage** | bounded-scan notices, sampling skew in ordered archives, hosts without Range support, upstream data that changed |

---

## Installation

The [latest release](https://github.com/akshat-1/DataGate/releases/latest) has two kinds of downloads:

| Download | Use it when |
|---|---|
| **Standalone executable** (`datagate-<ver>-<platform>`) | You want to audit datasets without installing Python. |
| **Python wheel** (`datagate-<ver>-py3-none-any.whl`) | You want to probe PyTorch DataLoaders, use the semantic or cloud extras, or use DataGate from Python. |

Every artifact is listed in `SHA256SUMS.txt` on the release page.

### Option 1: Standalone executable (no Python required)

<details open>
<summary><b>Linux</b> (x86-64 or arm64; glibc 2.35+, e.g. Ubuntu 22.04+, Debian 12+, Fedora 36+)</summary>

```bash
ARCH=$(uname -m | sed 's/aarch64/arm64/')          # x86_64 or arm64
VER=0.1.2
curl -LO https://github.com/akshat-1/DataGate/releases/download/v$VER/datagate-$VER-linux-$ARCH.tar.gz
tar -xzf datagate-$VER-linux-$ARCH.tar.gz

mkdir -p ~/.local/bin && cp datagate-$VER-linux-$ARCH/datagate ~/.local/bin/   # put it on your PATH
datagate --version
```

If `datagate` is not found, add `export PATH="$HOME/.local/bin:$PATH"` to `~/.bashrc` and open a new terminal.
If you see `GLIBC_2.xx not found`, your distribution is too old for the executable; use the wheel instead.
</details>

<details>
<summary><b>macOS</b> (Apple silicon)</summary>

```bash
VER=0.1.2
curl -LO https://github.com/akshat-1/DataGate/releases/download/v$VER/datagate-$VER-macos-arm64.tar.gz
tar -xzf datagate-$VER-macos-arm64.tar.gz
cd datagate-$VER-macos-arm64
xattr -d com.apple.quarantine datagate              # the binary is not notarized
./datagate --version
sudo cp datagate /usr/local/bin/                    # optional: put it on your PATH
```

On Intel Macs, use the wheel.
</details>

<details>
<summary><b>Windows</b> (x86-64)</summary>

1. Download `datagate-0.1.2-windows-x86_64.zip` from the release page, right-click it and choose
   **Extract All…**.
2. Open the extracted folder, type `powershell` in File Explorer's address bar and press **Enter**.
3. Run it:

```powershell
.\datagate.exe --version
.\datagate.exe demo
```

Double-clicking `datagate.exe` opens the DataGate app in your web browser (keep the console window open
while you use it). Every command also works from PowerShell or Command Prompt. If SmartScreen warns about an unrecognized app, choose **More info → Run anyway** (the binary
is not code-signed). To run `datagate` from any folder, move `datagate.exe` to a folder such as
`C:\Tools\datagate`, run `setx PATH "$env:PATH;C:\Tools\datagate"`, and open a new terminal.
</details>

The executables bundle numpy, pyarrow and Pillow. They support every command, but `probe` can only import
what is bundled, so it cannot run loaders that need PyTorch or your own packages. For that, install the wheel
into your training environment.

### Option 2: Python package (Python 3.10–3.13, any OS)

DataGate is distributed through GitHub releases, not PyPI. Install the wheel by URL:

```bash
WHEEL=https://github.com/akshat-1/DataGate/releases/download/v0.1.2/datagate-0.1.2-py3-none-any.whl

# as an isolated command-line tool
pipx install "$WHEEL"                     # or: uv tool install "$WHEEL"

# or into your training environment, so `probe` can import your code and PyTorch
pip install "$WHEEL"

# with optional extras
pip install "datagate[semantic,cloud,profile] @ $WHEEL"
```

| Extra | Adds | Needed for |
|---|---|---|
| `semantic` | fastembed (ONNX, CPU), scikit-learn | `--semantic`, `--label-noise` |
| `cloud` | fsspec, s3fs, gcsfs, adlfs | `s3://`, `gs://`, `az://`, `abfs://` |
| `profile` | psutil | per-worker memory in `probe --profile` on macOS and Windows |
| `torch` | torch | probing PyTorch DataLoaders (usually already installed in your environment) |
| `all` | all of the above | |

### Option 3: From source

```bash
git clone https://github.com/akshat-1/DataGate.git
cd DataGate
pipx install .                            # or: uv tool install .   /   pip install ".[semantic,cloud]"
```

### Verify the installation

```bash
datagate --version
datagate doctor          # Python, dependencies, optional extras, credentials found (never shown), temp space
datagate demo --check    # audits bundled datasets with seeded bugs; exits non-zero if any bug is missed
```

---

## Quick start

Prefer clicking to typing? Run `datagate ui` (or double-click `datagate.exe` on Windows). It opens a local
browser app where you pick a folder, paste a link or choose your training code, and read the results.
See [Desktop app](#desktop-app-browser-ui).

```bash
# 1. See it work on bundled example datasets (about 10 seconds; writes reports to the current folder)
datagate demo

# 2. Audit your own dataset
datagate audit ./data --out report.html --out report.json

# 3. Add your training code: a static check of the code, plus a live run of your DataLoaders
datagate audit ./data --code ./src --probe mypkg.data:get_loaders --out report.html

# 4. Go through duplicate pairs and label suspects in the browser
datagate view report.json --dataset ./data --open
```

Open `report.html` in any browser. It is a single offline file.

---

## Usage

Run `datagate <command> --help` for every option of a command.

| Command | Purpose |
|---|---|
| `ui` | Browser app: pick a folder, paste a link or choose code, run the audit and read the results |
| `audit` | Audit a dataset (local path or remote link), optionally with code linting and a DataLoader probe |
| `check-code` | Statically lint ML training code; never executes it |
| `probe` | Run your DataLoaders for a few batches in a subprocess and check them; `--profile` finds bottlenecks |
| `fix` | Propose exclusions, a leak-free re-split and code patches (never modifies anything) |
| `view` | Local browser UI to triage findings and export decisions |
| `ci-diff` | Compare two audits: new, worsened and resolved findings, schema and distribution changes |
| `cache` | Inspect or clear the fingerprint cache |
| `benchmark` | Score DataGate on 50 seeded scenarios and clean controls, offline |
| `demo` | Audit bundled synthetic datasets and a buggy demo repo |
| `doctor` | Check the installation, optional extras and environment |

### Desktop app (browser UI)

```bash
datagate ui                 # opens http://127.0.0.1:<port>/?token=… in your default browser
datagate ui --no-browser    # print the link instead (e.g. over SSH with port forwarding)
```

- **Choose a source.** *Folder / file* has a built-in folder browser. *Link* accepts Hugging Face, Kaggle,
  Google Drive, HTTP(S) and S3 / GCS / Azure URLs and shows what it detected as you type. *Code only* runs the
  static training-code check.
- **Options.** Check depth (quick / standard / strict), splits, an optional code folder to check alongside the
  data, remote sampling limits, and column overrides.
- **Results.** A plain-language verdict, severity counts, what was scanned, label-distribution bars per split,
  and findings grouped by severity. Each finding explains what it means and shows examples, code locations
  and how to fix it. Search and filter by category.
- **Reports.** Download the same results as HTML, JSON or SARIF. Recent runs stay in the sidebar for the
  session.

The app listens on 127.0.0.1 only and needs the random token in its link. It never modifies your data; the
folder browser lists names and sizes only.

### Auditing datasets

```bash
datagate audit ./data                                         # terminal summary only
datagate audit ./data --out report.html --out report.json --out report.sarif
datagate audit ./data --preset strict --fail-on HIGH          # stricter thresholds; fail on HIGH and above
datagate audit ./data --splits train,test                     # audit only these splits
datagate audit ./data.csv --split-column fold --label-column target --time-column date --group-column user_id
```

**Supported inputs:** CSV, TSV, JSONL (optionally gzipped), Parquet, Arrow, image folders
(`train/cat/*.jpg`), folders of `.txt` files, Hugging Face `save_to_disk` directories, and `.zip` /
`.tar(.gz)` archives.

**Inference:** splits come from file and folder names (`train`, `val`, `valid`, `dev`, `test`, `holdout`,
…), a `split` column or the config (`dataset.splits` maps split names to paths). Labels, text, ids, groups
and timestamps are inferred from column names. Every inference appears in the report, and any of them can be
overridden with a flag (`--label-column`, `--text-column`, `--id-column`, `--group-column`, `--time-column`,
`--image-column`) or in the config.

### Remote datasets

Remote datasets are read as a stream under hard limits and are never downloaded in full by default.

```bash
datagate audit https://huggingface.co/datasets/org/name               # or hf://datasets/org/name[@rev]
datagate audit https://www.kaggle.com/datasets/owner/slug             # or kaggle.com/competitions/<name>
datagate audit https://drive.google.com/drive/folders/<id>            # shared files, folders and Sheets
datagate audit https://example.com/train.parquet
datagate audit "https://example.com/shards/train-{0000..0099}.tar"    # WebDataset shards
datagate audit s3://bucket/dataset/ --anon                            # gs:// az:// abfs:// too (cloud extra)
```

| Option | Effect |
|---|---|
| `--inspect-only` | Metadata only: file list, sizes, Parquet footers, inferred splits and columns, and an estimate of the cost of a scan |
| `--max-samples N`, `--max-download-mb N` | Sample and transfer caps (defaults: 20,000 samples / 500 MB) |
| `--remote-files "*.parquet"` | Only read files matching the glob |
| `--full-stream` | Read everything for an exact scan (the archive-bomb and row-size guards stay on) |
| `--cache-dir DIR` | Reuse fingerprints of unchanged files on later runs |

ZIP central directories and uncompressed TAR headers are read with HTTP Range requests, so a bounded scan
samples every split and class without downloading the archive. Multi-file Parquet datasets are sampled across
files and row groups. Each remote report carries a **scan coverage badge** (`Remote Full Stream`,
`Remote Bounded Sample` or `Metadata Only`), and findings from a sample are labeled as estimates.

### Training code and DataLoaders

```bash
# Static linter: parses your code and never runs it
datagate check-code ./src --target-column price --out code.sarif

# Live probe: imports module:function and reads a few batches from each loader in a subprocess
datagate probe mypkg.data:get_loaders --pythonpath . --kwargs '{"root": "data"}' --batches 10

# Everything in one report; data findings are linked to the code that causes them
datagate audit ./data --code ./src --probe mypkg.data:get_loaders --out report.html
```

The probed function may return `{"train": loader, "val": loader}`, a `(train, val[, test])` tuple or a single
loader. Batches may be tuples, lists or dicts of PyTorch tensors or NumPy arrays. In a notebook,
`datagate.probe_loaders(train_dl, val_dl)` runs the same checks in-process.

> [!WARNING]
> `probe` and `audit --probe` **import and run your code**. Use them only on code you trust. The probe runs in
> a separate process with a timeout (`--timeout`, default 120 s), and GPUs are hidden from it unless you
> pass `--allow-gpu`. `check-code` only parses files.

Linter rules fire only when the train/eval role is clear from names, dict keys, function names or
`if is_train:` branches. To silence a finding, add `# datagate: ignore[RULE_CODE]` on the line (or on the
comment line above it), or list the rule under `code.ignore_rules` in the config.

### Profiling DataLoaders

```bash
datagate probe mypkg.data:get_loaders --profile --step-ms 40 --sweep-workers 0,2,4,8
```

`--profile` times every PyTorch `DataLoader` with the same sampler, collate function and worker settings. It
measures per-sample fetch and transform time, collate time, main-loop stalls and worker memory.
`--step-ms` simulates your training step, so the report can say how much of each step would be spent waiting
for data. `--sweep-workers` measures each worker count and recommends the smallest one within 10% of the
best throughput. The findings name the bottleneck (I/O, transforms, collate, startup or memory growth) and
suggest `num_workers`, `prefetch_factor` and `persistent_workers` settings.

### Semantic checks (optional)

These need the `semantic` extra.

```bash
datagate audit ./data --semantic                          # text: bge-small-en-v1.5, images: CLIP ViT-B/32 (ONNX, CPU)
datagate audit ./data --semantic --label-noise            # also writes label_suspects.csv
datagate audit ./data --embeddings vectors.parquet        # your own embeddings (sample_id, embedding)
datagate audit ./data --semantic --encoder hashing        # model-free baseline; downloads nothing
```

These checks find paraphrased or heavily cropped copies that hashing misses, embedding outliers, cluster and
covariate shift between splits, and likely label errors (out-of-fold kNN plus a linear probe, with
confident-learning thresholds). The first run downloads the ONNX model once to `~/.cache/datagate/models`,
and that is the only network access these checks make. Embeddings are computed on a deterministic sample
(`--semantic-max-samples`).

### Fixing what was found

```bash
datagate fix ./data --report report.json --out-dir fixes/ --code ./src      # --strategy auto|group|time|dedup
datagate audit ./data --manifest fixes/splits_manifest.csv --exclude fixes/exclude_ids.json   # verify the fix
cd src && patch -p1 < ../fixes/code_fixes.diff                              # after reviewing it
```

`fix` never changes your data or code. It writes:

- `exclude_ids.json`: duplicates with conflicting labels and cross-split copies (`--keep train|eval` chooses
  which copy stays).
- `splits_manifest.csv`: a leak-free re-split that keeps duplicate clusters and groups together, or splits
  by time with an optional `--embargo`, while preserving label proportions.
- `code_fixes.diff`: conservative patches for the static code findings, with paths relative to the `--code`
  folder.

### Triage viewer

```bash
datagate view report.json --dataset ./data --out-dir triage/ --open
```

A local web page to go through the findings:

- duplicate pairs side by side, with an overlay slider for images and highlighted matching words for text;
- label suspects with their suggested class;
- label distribution charts.

Keyboard: `j`/`k` move between findings, `n`/`p` move between evidence, `a` excludes a sample and `r` keeps
it. **Export** writes `triage/exclude_ids.json` (accepted by `audit --exclude`) and
`relabel_suggestions.csv`.

For remote datasets, add `--save-evidence evidence/` to the audit. It saves small previews of the samples a
finding refers to, without a second download. `view` picks up an `evidence/` folder next to the report
automatically.

The viewer listens only on `127.0.0.1`, needs the per-session token printed at start-up, serves files only
from inside `--dataset` or the evidence folder, and loads nothing from the internet.

### CI integration

```bash
datagate audit ./data --fail-on HIGH --out report.sarif --out report.json     # exit code 1 on HIGH+ findings
datagate ci-diff base.json report.json --fail-on new:HIGH,schema-change,leakage-increase --markdown pr-comment.md
datagate audit hf://datasets/org/name --cache-dir .datagate-cache --out report.json   # skip unchanged files
```

`ci-diff` matches findings by rule and scope rather than by sample, so findings that only grew with the data
are not reported as new, and plain dataset growth is labeled as expected. It also reports per-split counts,
schema changes and label-distribution shift. The cache stores per-sample fingerprints only, never media or
text. When a pinned source returns different content, the audit reports `UPSTREAM_DRIFT`.

<details>
<summary>Example GitHub Actions workflow</summary>

```yaml
name: data-audit
on: [pull_request]
jobs:
  audit:
    runs-on: ubuntu-latest
    permissions: {contents: read, security-events: write}
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with: {python-version: "3.12"}
      - run: pip install https://github.com/akshat-1/DataGate/releases/download/v0.1.2/datagate-0.1.2-py3-none-any.whl
      - run: datagate audit ./data --code ./src --fail-on HIGH --out datagate.sarif --out datagate.html
      - if: always()
        uses: github/codeql-action/upload-sarif@v3
        with: {sarif_file: datagate.sarif}
      - if: always()
        uses: actions/upload-artifact@v4
        with: {name: datagate-report, path: datagate.html}
```

With the SARIF upload, findings appear in the pull request and in the repository's **Security** tab.
</details>

### Benchmark

```bash
datagate benchmark --out bench/ -j 8           # 50 seeded scenarios + clean controls, fully offline
datagate benchmark --list --only remote        # filter by name glob or category
```

`bench/scorecard.md` reports recall per rule, the false-positive rate on clean controls, run time and peak
memory.

---

## Reports

| Format | How to get it | Contents |
|---|---|---|
| Terminal | always (`--quiet` / `--verbose` adjust it) | source, coverage badge, per-split summary, findings grouped by severity |
| HTML | `--out report.html` | single offline file: filters, evidence with thumbnails, label charts |
| JSON | `--out report.json` | complete machine-readable report (input to `fix`, `view` and `ci-diff`) |
| SARIF 2.1.0 | `--out report.sarif` | for GitHub code scanning and other SARIF viewers; code findings point to file and line |

Every finding has a rule code, a severity (`INFO`, `WARN`, `HIGH`, `CRITICAL`), affected counts, evidence
samples, a recommended fix, and a confidence basis: `exact_observed` for a full scan, `bounded_estimate` for
a sampled one. Reports are deterministic for a given seed.

---

## Configuration

Settings come from command-line flags, then `.datagate.yaml` in the current folder (or `--config FILE`), then
the preset defaults. Flags take precedence.

| Preset | Checks | Remote caps | Fails on |
|---|---|---|---|
| `quick` | integrity, schema, exact duplicates, code linter, probe (5 batches) | 5k samples / 100 MB | CRITICAL |
| `standard` (default) | everything enabled | 20k / 500 MB | CRITICAL |
| `strict` | everything, with tighter thresholds | 20k / 500 MB | HIGH |

```yaml
# .datagate.yaml
preset: standard
fail_on: HIGH
dataset:
  label_column: target
  splits: {train: data/train, test: data/holdout}
remote: {max_samples: 50000, max_download_mb: 1000, files: ["*.parquet"]}
checks:
  disable: [CONSTANT_FEATURE]
  severity_overrides: {MIXED_IMAGE_MODES: INFO}
code: {paths: [src], target_columns: [price], ignore_rules: [EVAL_SHUFFLE_OR_TRAIN_UNSHUFFLED]}
semantic: {enabled: true, label_noise: true, max_train: 20000, max_eval: 5000}
thresholds: {semantic_text_cosine: 0.92, covariate_auc_warn: 0.75}
report: {max_evidence: 20}
```

Unknown keys are rejected. Keys that look like secrets (`token`, `password`, `api_key`…) are refused: see
below.

---

## Credentials and security

Credentials are read **only** from the standard environment variables and files. They are never accepted as
command-line flags or config keys.

| Source | Credentials |
|---|---|
| Hugging Face | `HF_TOKEN`, or `~/.cache/huggingface/token`; needed for gated and private datasets |
| Kaggle | `KAGGLE_USERNAME` + `KAGGLE_KEY`, or `~/.kaggle/kaggle.json` |
| Google Drive | none for files shared with "Anyone with the link"; `GOOGLE_API_KEY` (optional) lists folders with file sizes |
| S3 / GCS / Azure | the providers' default credential chains, or `--anon` for public buckets |

- **Secrets stay private.** Credential values are scrubbed from every log and report, and so are secrets in
  URL query strings, such as signed download links.
- **Credentials go only to their own provider.** Each credential is sent only to that provider's API host.
  Redirects to storage hosts are followed without it.
- **No GPU by default.** Data checks never use a GPU, and the probe hides GPUs unless you pass `--allow-gpu`.
- **Temporary files are cleaned up.** They live in a private directory that is removed on exit, including
  after Ctrl-C. `datagate doctor --clean` removes any left over from a crash.

---

## Rule reference

Default severities are listed. Use `checks.severity_overrides` to change a rule's severity, and
`checks.disable` or `--preset` to switch rules off.

<details>
<summary><b>Integrity</b> (24 rules)</summary>

| Rule | Detects |
|---|---|
| `CORRUPT_IMAGE` | images that fail to decode, including truncated files |
| `IMAGE_DECOMPRESSION_BOMB` | images whose pixel count exceeds the safety limit |
| `MIXED_IMAGE_MODES` | RGB, RGBA, L, etc. mixed within a split or class |
| `EXTREME_ASPECT_RATIO` / `TINY_IMAGE` | aspect ratio above 5:1 / images smaller than 16 px |
| `EXT_FORMAT_MISMATCH` | a file extension that does not match the actual format |
| `IMAGE_SHAPE_DRIFT` | channel counts that differ between splits |
| `ZERO_BYTE_FILE` / `UNREADABLE_PATH` | empty files, broken symlinks, permission errors |
| `MALFORMED_ROW` / `ROW_TOO_LARGE` / `OVERSIZED_MEMBER` | unparseable rows, rows over the size cap, archive members over the cap |
| `BAD_TEXT_ENCODING` / `REPLACEMENT_CHARS` / `MOJIBAKE` / `CONTROL_CHARS` / `EMPTY_TEXT` | text decoding and content problems |
| `NAN_INF_VALUES` | NaN or Inf in features (HIGH when in the label) |
| `CONSTANT_FEATURE` / `ALL_NULL_COLUMN` | columns that carry no information |
| `MISSING_LABEL` | rows without a label |
| `SCHEMA_MISMATCH` | columns missing from, or typed differently in, an eval split |
| `HEADER_ISSUE` / `POSSIBLY_HEADERLESS` | duplicate or empty header names; a CSV that seems to lack a header |
</details>

<details>
<summary><b>Leakage</b> (12 rules)</summary>

| Rule | Detects |
|---|---|
| `EXACT_DUP_CROSS_SPLIT` / `EXACT_DUP_WITHIN_SPLIT` | identical samples across or within splits |
| `CONFLICTING_LABEL_DUP` | identical samples with different labels (CRITICAL) |
| `NEAR_DUP_IMAGE_CROSS_SPLIT` | resized or re-encoded image copies across splits (perceptual hash) |
| `NEAR_DUP_TEXT_CROSS_SPLIT` | lightly edited text copies across splits (MinHash) |
| `TABULAR_ROW_DUP_CROSS_SPLIT` | identical feature rows across splits after normalization |
| `SEMANTIC_DUP_CROSS_SPLIT` | paraphrases and heavy crops found by embeddings (`--semantic`) |
| `TEMPORAL_OVERLAP` / `TEMPORAL_WINDOW_OVERLAP` | eval rows dated inside the training period; overlapping windows |
| `GROUP_OVERLAP` | the same user, patient, document, etc. in several splits |
| `REPEATED_SHORT_TEXT` / `NEAR_DUP_HOT_BUCKET` | informational: template answers, very common hashes such as blank images |
</details>

<details>
<summary><b>Distribution</b> (10 rules)</summary>

| Rule | Detects |
|---|---|
| `CLASS_IMBALANCE` | largest/smallest class ratio above the preset threshold |
| `UNSEEN_EVAL_LABEL` / `MISSING_EVAL_LABEL` | eval labels absent from train / train classes absent from eval |
| `LABEL_SHIFT` | label distributions that differ between splits (total variation distance) |
| `SPURIOUS_SHORTCUT` | resolution, colour mode, file type, size, text length or file-name patterns that predict the label |
| `EMBEDDING_OUTLIER` / `CLUSTER_SHIFT` / `COVARIATE_SHIFT` | embedding outliers and train/eval shift (`--semantic`) |
| `SUSPECTED_LABEL_ERROR` | samples whose predicted label confidently disagrees with the given one (`--label-noise`) |
| `SEMANTIC_SKIPPED` | informational: why a semantic check could not run |
</details>

<details>
<summary><b>Pipeline code</b> (8 rules, static)</summary>

| Rule | Detects | Default |
|---|---|---|
| `FIT_BEFORE_SPLIT` | a scaler, imputer, vectorizer, PCA or selector fitted on data that is split afterwards | HIGH |
| `TRAIN_EVAL_NORM_DRIFT` | train/eval pipelines with different `Normalize` values, output size or `ToTensor` scaling | HIGH |
| `RANDOM_AUG_IN_EVAL` | random crops, flips, jitter etc. in an eval pipeline (torchvision, albumentations, timm) | HIGH |
| `EVAL_SHUFFLE_OR_TRAIN_UNSHUFFLED` | an unshuffled training loader or a shuffled eval loader | WARN |
| `DROP_LAST_EVAL_DATA` | `drop_last=True` on an eval loader | HIGH |
| `UNSEEDED_DATALOADER_WORKERS` | random augmentation with `num_workers>0` and no `worker_init_fn`; HIGH when one RNG is copied into every worker | WARN/HIGH |
| `TARGET_LEAK_FEATURE_COL` | the target column left in the features, or columns that look recorded after the outcome | HIGH/WARN |
| `CODE_PARSE_ERROR` | files that could not be parsed | INFO |
</details>

<details>
<summary><b>Loader runtime</b> (20 rules: <code>probe</code> and <code>probe --profile</code>)</summary>

| Rule | Detects |
|---|---|
| `PROBE_LOADER_ERROR` / `PROBE_EMPTY_LOADER` | a loader that crashes, hangs or yields nothing |
| `PROBE_NAN_INF_BATCH` | NaN or Inf in real batches |
| `PROBE_UNNORMALIZED_INPUT` / `PROBE_UINT8_INPUT` | float inputs still in 0–255 / uint8 tensors |
| `PROBE_DOUBLE_NORMALIZED` | eval inputs normalized twice |
| `PROBE_TRAIN_VAL_RANGE_DRIFT` | per-channel eval statistics far from train |
| `PROBE_SHAPE_INCONSISTENT` / `PROBE_TRAIN_VAL_SHAPE_MISMATCH` / `PROBE_DTYPE_MISMATCH` | shape and dtype inconsistencies |
| `PROBE_LABEL_RANGE` | eval labels outside the train range, negative or float labels |
| `PROBE_EVAL_NONDETERMINISTIC` | eval batches that change between two passes |
| `LOADER_WORKER_STARVATION` | the training step would wait on data |
| `LOADER_IO_BOUND` / `LOADER_TRANSFORM_BOUND` / `LOADER_COLLATE_OVERHEAD` | where the data time goes |
| `LOADER_BATCH_SPIKES` / `LOADER_SLOW_STARTUP` | outlier batches; a slow first batch without persistent workers |
| `LOADER_WORKER_MEMORY_GROWTH` | worker memory growing steadily |
| `LOADER_PROFILE_SUMMARY` | throughput, time breakdown, worker sweep and suggested settings |
</details>

<details>
<summary><b>Remote coverage</b> (4 rules)</summary>

| Rule | Detects |
|---|---|
| `REMOTE_BOUNDED_SCAN` | the scan was sampled; findings are estimates |
| `REMOTE_SAMPLING_SKEW` | the sample may not be representative (e.g. a class-sorted stream) |
| `REMOTE_RANGE_UNSUPPORTED` | the host does not support Range requests |
| `UPSTREAM_DRIFT` | a pinned source returned different content than before |
</details>

---

## Exit codes

| Code | Meaning |
|---|---|
| `0` | Completed; no finding at or above `fail_on` |
| `1` | At least one finding at or above `fail_on` (`--fail-on`, or the preset) |
| `2` | Usage or configuration error |
| `3` | Remote access error: authentication, gated or private dataset, rules not accepted, rate limit |
| `4` | Internal error (rerun with `--debug` for a traceback) |
| `130` | Interrupted; temporary files are still removed |

---

## Development

```bash
git clone https://github.com/akshat-1/DataGate.git && cd DataGate
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

ruff check src tests          # lint
mypy src                      # type check
pytest                        # tests run offline: network access is limited to localhost
python packaging/build_exe.py # build the standalone executable (needs: pip install pyinstaller)
```

CI runs on Linux, macOS and Windows with Python 3.10–3.13. Pushing a tag `vX.Y.Z` that matches the version in
`pyproject.toml` builds, tests and publishes a release. See [PLAN.md](PLAN.md) for the design and
[PROGRESS.md](PROGRESS.md) for the implementation log.

## License

[MIT](LICENSE)
