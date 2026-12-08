# DataGate — Progress

Active phase: **Phase 1 complete (exit gate passed)**. Next: Phase 2 (leakage, temporal/group guards, distribution checks, Kaggle & Google Drive).

Dev environment: `/home/akshat/Documents/Diffusion/.venv311` (Python 3.11.14). DataGate is installed editable with `uv pip install -e .`, plus the missing deps only. Nothing already in the venv was upgraded.

## Phase 1: Local + streaming remote ingestion, integrity checks, reporting (CORE-01…05)

| Task | Status | Main modules | Tests |
|---|---|---|---|
| P1.0 Scaffold: package, CLI, CI, hermetic tests | ✅ | `pyproject.toml`, `cli/main.py`, `.github/workflows/ci.yml`, `tests/conftest.py` | `test_cli.py` |
| P1.1 Config & presets (`quick`/`standard`/`strict`, secret-key rejection) | ✅ | `config/{schema,presets,loader}.py` | `test_config.py` |
| P1.2 Local connectors (CSV/TSV/JSONL(.gz)/Parquet/Arrow, image & text folders, HF `save_to_disk`, zip/tar) | ✅ | `connectors/{filetree,layout,readers,dataset,factory}.py` | `test_layout.py`, `test_readers.py`, `test_detectors.py` |
| P1.3 Resolver & budget guard (byte/sample caps, member/row/ratio caps, staging + SIGINT/SIGTERM cleanup) | ✅ | `remote/{resolver,budget,http_client,remote_file}.py` | `test_resolver.py`, `test_budget.py`, `test_remote_file.py`, `test_sigint.py` |
| P1.4 HTTP & Hugging Face streaming + `--inspect-only` | ✅ | `remote/{http_stream,huggingface}.py`, `core/engine.py` | `test_remote_http.py`, `test_remote_hf.py` |
| P1.5 Integrity & schema checks | ✅ | `checks/integrity/{files,images,text,tabular,schema}.py`, `core/features.py` | `test_detectors.py` |
| P1.6 Reporting (terminal/JSON/SARIF/offline HTML + coverage badges), `demo`, `doctor` | ✅ | `reporting/*`, `demo/*`, `cli/{demo,doctor}.py` | `test_reporting.py`, `test_demo.py` |

### Test results (2026-12-08)
- `pytest`: **138 passed** in about 17 s. Fully offline: pytest-socket allows only loopback hosts, and CUDA is hidden.
- `ruff check src tests`: clean. `mypy src`: no issues in 52 files.
- Every test asserts that no `datagate-*` temp dir leaks (autouse fixture).

### Exit gate
- ✅ `datagate demo --check` runs end to end in **≈1.3 s** on CPU and catches **11/11** seeded bugs across tabular, image and text. Its JSON and HTML reports are valid. The clean variants of the same fixtures produce no HIGH or CRITICAL findings.
- ✅ The 50k-row CSV and Parquet streaming test keeps Python heap below 64 MB and the Arrow pool below 256 MB, and two runs give byte-identical JSON reports.
- ✅ Mock-HTTP remote audits:
  - `--max-samples` and `--max-download-mb` are enforced, and the byte cap is never exceeded.
  - Bytes counted by DataGate equal the bytes the server sent for Range reads.
  - `--inspect-only` reads under 10% of a 200k-row Parquet file.
  - The badge and the confidence basis on findings are stamped correctly.
  - SIGINT during staging exits 130 and leaves no temp files.

### Benchmarks (local, CPU, this machine)

| Dataset | Samples | Time | Throughput |
|---|---|---|---|
| Parquet, 2 splits | 500,000 rows | 0.55 s | ≈ 916k rows/s |
| CSV, 2 splits | 500,000 rows | 0.69 s | ≈ 722k rows/s |
| Image folder (32×32 PNG/JPEG) | 4,004 images | 1.01 s | ≈ 4k images/s |

Peak RSS for all three runs: about 245 MB.

### Edge cases handled
- **Single-split datasets:** cross-split checks are skipped. Rows come from a split column when present, otherwise they go to `train`.
- **Files without a split token** next to split-named files (e.g. `sample_submission.csv`) are ignored, and the report records that inference.
- **Bad headers:** duplicate, empty or `Unnamed: N` headers raise `HEADER_ISSUE`. Numeric-looking headers raise `POSSIBLY_HEADERLESS`. Duplicate column names don't crash role inference.
- **Bad paths:** broken symlinks, symlink loops, unreadable files and unsafe archive member paths (`..`, absolute) become `UNREADABLE_PATH` findings.
- **Query secrets and tokens** are scrubbed from logs and every report format. HF tokens go only to HF hosts and are dropped on cross-host redirects.
- **Truncated remote streams** (byte cap or broken gzip) are cut at the last complete line. A custom decompressor keeps all data before the cut, which `GzipFile` does not.
- **CSV type conflicts:** a column whose type changes mid-file is widened (int → float → string). Local files restart the read; remote streams re-parse the current block.
- **Zip bombs:** the member size and compression-ratio guard blocks them, and decompressed output is metered because declared sizes can lie.
- **Hosts without Range support:** small archives are staged within the budget; anything over budget fails with an actionable message.

### Known limitations / notes for later phases
- Pyarrow's streaming CSV reader pulls the whole input from Python file objects. Remote CSV therefore goes through a block parser (256 KB blocks); over-read is bounded to about two blocks.
- The remote CSV block parser splits on newlines, so quoted fields containing newlines are not supported in remote streams.
- Bounded scans split the sample cap evenly across splits; a split smaller than its share leaves the rest of its share unused.
- Remote ZIP members are read in archive order. Stratified central-directory sampling is Phase 5 (OPT-03).
- Kaggle, Google Drive and cloud-bucket links are recognized but exit 2 with "ships in Phase 2" (Kaggle/Drive) or "planned for a later release" (cloud).
- `datagate demo` writes to `./datagate-demo` by default (gitignored).

## Phase 2: not started
## Phase 3: not started
