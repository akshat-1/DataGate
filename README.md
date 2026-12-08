# DataGate

DataGate is a local-first, CPU-only **pre-flight auditor for ML datasets**. Point it at a local folder or a
remote dataset link and it catches silent data problems before you spend GPU hours on a training run.

> **Status: Phase 1 of the MVP.** Integrity and schema checks are done, plus local and remote streaming
> (HTTP and Hugging Face) and the reporting layer. Kaggle and Google Drive connectors, leakage detection,
> and the code linter / DataLoader probe arrive in Phases 2–3 (see [PLAN.md](PLAN.md) and
> [PROGRESS.md](PROGRESS.md)).

## Install

```bash
uv tool install .        # or: pipx install .
datagate doctor          # check the environment and optional extras
datagate demo --check    # audit bundled synthetic datasets with seeded bugs (<10 s)
```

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
```

Splits come from file and folder names (`train`/`val`/`test` and synonyms), from a `split` column, or from
`.datagate.yaml`. Labels, text, ids, groups and timestamps are inferred from column names. Override any of
them with flags such as `--label-column`, or in config.

Every remote report carries a **Scan Coverage Badge** (`Remote Full Stream`, `Remote Bounded Sample` or
`Metadata Only`). Findings from a bounded scan are marked as estimates, not observed facts.

## Presets and configuration

| preset | checks | remote caps | fails on |
|---|---|---|---|
| `quick` | integrity, schema, exact dups | 5k samples / 100 MB | CRITICAL |
| `standard` (default) | everything enabled | 20k / 500 MB | CRITICAL |
| `strict` | everything, with tighter thresholds | 20k / 500 MB | HIGH |

```yaml
# .datagate.yaml
preset: standard
dataset: {label_column: target, splits: {train: data/train, test: data/holdout}}
remote: {max_samples: 50000, files: ["*.parquet"]}
checks: {disable: [CONSTANT_FEATURE], severity_overrides: {MIXED_IMAGE_MODES: INFO}}
```

## Exit codes

`0` pass · `1` a finding at or above `fail_on` · `2` usage/config error · `3` remote access error (auth,
gated, private, rate-limited) · `4` internal error · `130` interrupted (temp files are always removed).

## Credentials

Credentials are read only from standard locations: `HF_TOKEN` (or `~/.cache/huggingface/token`) and
`KAGGLE_USERNAME`/`KAGGLE_KEY` (or `~/.kaggle/kaggle.json`). They are never accepted as flags, and they
are scrubbed from every log and report. Query-string secrets in URLs are redacted too.

## Development

```bash
uv pip install -e ".[dev]"
ruff check src tests && mypy src && pytest     # offline: sockets are limited to localhost
```
