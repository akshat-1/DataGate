# DataGate — Progress

Active phase: **Phase 2 complete (exit gate passed)**. Next: Phase 3 (static pipeline linter, DataLoader probe, combined audit). After Phase 3 comes the MVP v0.1 review stop.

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

## Phase 2: Leakage, temporal/group, distribution, Kaggle & Google Drive (CORE-06…09)

| Task | Status | Main modules | Tests |
|---|---|---|---|
| P2.0 Fingerprints:<br>• perceptual hashes (pHash/dHash)<br>• one-permutation MinHash over byte 5-grams<br>• normalized row hashes<br>• compact per-sample store (~40 B/sample) | ✅ | `core/hashing.py`, `core/features.py`, `checks/leakage/store.py` | `test_leakage.py` (primitives) |
| P2.1 Kaggle connector:<br>• datasets and competitions<br>• Basic auth only to the API host<br>• signed-URL redirects followed without credentials<br>• zipped-on-serve files read as archives<br>• `RulesNotAccepted` / `AuthRequired` | ✅ | `remote/kaggle.py` | `test_remote_kaggle_gdrive.py` |
| P2.2 Google Drive connector:<br>• files, with the large-file confirm form<br>• folders, via the embedded view or the v3 API with `GOOGLE_API_KEY`<br>• Sheets as CSV export<br>• private / quota / not-found pages classified | ✅ | `remote/gdrive.py`, `RemoteTree(resolver=)`, `HttpClient.peek` | `test_remote_kaggle_gdrive.py` |
| P2.3 Exact and near duplicates:<br>• within- and cross-split duplicates<br>• conflicting labels, benign short texts<br>• near-duplicate images (multi-index hashing) and texts (LSH, 12×5 bands)<br>• tabular row duplicates with a low-entropy downgrade<br>• hot-bucket guard | ✅ | `checks/leakage/{exact,near,pairs}.py` | `test_leakage.py`, `test_neardup_scale.py` |
| P2.4 Temporal and group guards:<br>• overlap (per series for time series)<br>• val/test order<br>• window overlap<br>• group overlap from a column or a file-name pattern, with plausibility checks | ✅ | `checks/leakage/{temporal,group}.py` | `test_leakage.py` |
| P2.5 Distribution:<br>• imbalance, unseen and missing eval labels, label shift (TVD + χ²)<br>• shortcuts (purity/coverage + Cramér's V, numeric stumps)<br>• bounded-sample skew | ✅ | `checks/distribution/{labels,shortcuts,remote_skew}.py` | `test_leakage.py`, `test_remote_http.py` |
| P2.6 Demo and reporting:<br>• 5 seeded leakage/shortcut datasets<br>• pair evidence (both sides, thumbnails) in the HTML report | ✅ | `demo/leakage.py`, `report.html.j2` | `test_demo.py` |

### Test results (2026-12-08)
- `pytest`: **175 passed** in about 31 s. Offline, CPU-only; no test leaks a temp dir.
- `ruff`: clean. `mypy src`: no issues in 68 files.

### Exit gate
- ✅ Each seeded fixture is caught, and its clean counterpart gives **zero HIGH/CRITICAL** leakage or distribution findings:
  - (a) a train image at 0.8× + JPEG q70 in val → `NEAR_DUP_IMAGE_CROSS_SPLIT`, with thumbnails of both images
  - (b) a 3-word-edited text in test → `NEAR_DUP_TEXT_CROSS_SPLIT`
  - (c) val timestamps before the train end → `TEMPORAL_OVERLAP`, checked per series
  - (d) `user_id` shared between train and test → `GROUP_OVERLAP` CRITICAL
  - (e) one class all grayscale → `SPURIOUS_SHORTCUT` HIGH
- ✅ Mock-provider tests:
  - **HF:** streamed leakage, marked as an estimate when the scan is bounded.
  - **Kaggle:** manifest pagination, `--remote-files`, Range reads on signed URLs, credentials never sent to storage, missing credentials → exit 3, competition 403 → message pointing at the rules page.
  - **Drive:** confirm flow, embedded folder view, API-key folder listing, private, quota, Sheets.
  - **HTTP:** a class-sorted tar.gz raises `REMOTE_SAMPLING_SKEW` when bounded.
- ✅ Scale: matching 20k image hashes takes 0.09 s and 50k text signatures 0.11 s. Candidates examined stay far below all pairs: under 5% (images) and under 1% (texts), asserted in the tests.
- ✅ `datagate demo --check`: **18/18** seeded bugs across 8 datasets in about 0.6 s.

### Benchmarks (local, CPU, standard preset; leakage/distribution checks on)

| Dataset | Samples | Time | Throughput |
|---|---|---|---|
| Parquet, 2 splits (row hashing) | 500,000 rows | 0.73 s | ≈ 689k rows/s |
| Image folder, 32×32 PNG (decode + pHash/dHash + pixel hash) | 2,000 images | 0.79 s | ≈ 2.5k images/s |
| JSONL text, 30–120 words (normalize + MinHash + LSH) | 50,000 texts | 3.99 s | ≈ 12.5k texts/s |

Peak RSS ≈ 430 MB, running all three in one process.

### Design notes / edge cases
- **MinHash choice:** classic 64-permutation MinHash cost about 8.9 s per 50k texts. One-permutation hashing with rotation densification estimates Jaccard just as well (bias under 0.003, sd 0.03–0.06) and is about 2× faster end to end. The batched and per-document paths produce identical signatures (tested).
- **Shingles:** byte 5-grams instead of word n-grams. With 3 edits in 80 words, word 3-grams give J ≈ 0.79 while byte 5-grams give J ≈ 0.88, above the 0.8 threshold.
- **Near-duplicate images:** a pair needs pHash ≤ d **and** dHash ≤ 2d+2. Measured: resize/JPEG/brightness edits stay at pHash ≤ 4; unrelated images are ≥ 16 apart. A 5% crop is *not* reliably detected; Phase 4 semantic embeddings cover crops.
- **False-positive guards:**
  - Tabular duplicates are downgraded to WARN when fewer than 3 feature columns exist or more than 5% of rows repeat within a split.
  - Temporal overlap is capped at WARN when the timestamp column was inferred and the data is not a time series.
  - An inferred group column with fewer than 10 groups is WARN, and group overlap is skipped for time series unless the group column is set in config.
  - File-name groups are used only when plausible: ≥ 5 groups, ≥ 2 samples per group, the largest group under 50%, and the group is not the label. Such findings are WARN unless `dataset.group_pattern` is set.
  - A file-name pattern that contains the label is not counted as a shortcut, since it is a naming convention.
- **Label rules** are skipped for regression targets: non-integer floats with > 20 distinct values, or > 50 distinct values covering > 5% of rows.
- **Kaggle** resolves up to 64 files' signed URLs before planning, which reads headers only. Beyond 64 it resolves lazily and rejects files that are only served zipped, with a hint.
- **Drive:** folder listings without `GOOGLE_API_KEY` have no sizes, so bounded-scan byte estimates are unavailable there.
## Phase 3: not started
