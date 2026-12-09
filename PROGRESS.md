# DataGate — Progress

Active phase: **Phase 4 complete (exit gate passed).** Part II was approved on 2026-12-09 after the MVP v0.1 review. Next: Phase 5 (advanced remote sampling, cloud buckets, `ci-diff`, `fix`, benchmark harness).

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

## Phase 3: Static linter, live DataLoader probe, combined audit (CORE-10/11), MVP v0.1

| Task | Status | Main modules | Tests |
|---|---|---|---|
| P3.1 Static linter:<br>• import alias resolution<br>• train/eval roles from names, dict keys, function names, `if is_train`/`mode ==` branches, early returns, call kwargs<br>• per-scope event facts and 7 rules<br>• suppression comments, `code.ignore_rules`, `CODE_PARSE_ERROR` | ✅ | `checks/code_static/{imports,roles,analyzer,rules,engine}.py` | `test_code_static.py` (buggy and clean corpus in `tests/fixtures/code/`) |
| P3.2 Live probe:<br>• subprocess runner with timeout, CUDA hidden unless `--allow-gpu`, crash isolation<br>• batch normalization (tuple/dict/tensor, torch duck-typed)<br>• streaming per-channel stats<br>• 12 `PROBE_*` rules, two-pass determinism hashes<br>• `datagate.probe_loaders()` in-process helper | ✅ | `checks/loader_probe/{runner,batch,stats,rules,__init__}.py` | `test_loader_probe.py` |
| P3.3 Combined audit:<br>• `audit --code --probe`, `check-code`, `probe` commands<br>• correlation: group/duplicate leak → split call (GroupShuffleSplit), temporal leak → shuffled split (TimeSeriesSplit), double normalization → eval `Normalize` sites<br>• `Code Only` badge, linked code in terminal/HTML/SARIF | ✅ | `core/engine.py`, `reporting/correlate.py`, `cli/{audit,code_cmds}.py` | `test_code_probe.py` |
| P3.4 Demo and docs:<br>• bundled buggy repo + numpy loaders (`demo/assets/buggy_repo/`)<br>• `demo --check` covers data, code and probe<br>• README usage, rule table, code-execution warning | ✅ | `demo/assets/`, `cli/demo.py`, `README.md` | `test_demo.py` |

### Test results (2026-12-08)
- `pytest`: **205 passed** in about 38 s. Offline (loopback-only sockets), `CUDA_VISIBLE_DEVICES=""`, no temp-dir leaks.
- `ruff`: clean (intentionally buggy fixture code is excluded). `mypy src`: no issues in 83 files.

### Exit gate
- ✅ The mini PyTorch E2E fixture (`tests/fixtures/mini_torch_repo`, real torch/torchvision v2 on CPU) is caught in one `audit --code --probe` run:
  - `TRAIN_EVAL_NORM_DRIFT` (eval crop 36 vs train 32)
  - `UNSEEDED_DATALOADER_WORKERS` HIGH (fixed-seed `default_rng` in `__init__`, `num_workers=2`)
  - `PROBE_DOUBLE_NORMALIZED` (matched as ImageNet, linked to the eval `Normalize` line)
  - `PROBE_NAN_INF_BATCH`
  - `PROBE_EVAL_NONDETERMINISTIC` (val `RandomSampler`)
- ✅ The buggy corpus gives exactly the expected rule/line set per file (14 findings). The clean corpus, including a Lightning-style module, sklearn pipelines in CV, label encoding before the split, loaders in loops and comprehensions, `p=0` and `p=1` flips, gives **zero** findings.
- ✅ Real code: 0 findings on the 55-file Diffusion project and 0 on the 185 files of installed torchvision.
- ✅ `datagate demo --check`: **27/27** seeded bugs across 9 demos (8 datasets + the pipeline demo: 1 data, 6 code, 2 probe) in about 1.2 s.

### Benchmarks (local, CPU)

| What | Size | Time |
|---|---|---|
| `check-code` (parse + facts + rules) | 185 files (torchvision) | 1.39 s |
| `check-code` | 55 files (Diffusion project) | 0.53 s |
| `probe`, numpy loaders (subprocess start + 10 batches/loader) | 3 loaders | ≈ 0.3 s |
| `probe`, mini torch repo (torch import, 2 workers, 2 passes over val) | 2 loaders | ≈ 2.2 s |
| `audit --code --probe` (300 rows + 2 files + torch probe) | sample report | 2.9 s |

### Design notes / edge cases
- **Precision first:** a linter rule fires only when the role is known. Unknown-role pipelines and loaders (`shuffle=is_train`, `**kwargs`, loaders built in loops or comprehensions) are skipped.
- `TRAIN_EVAL_NORM_DRIFT` pairs pipelines by family (dict, function or variable stem). With no family match it falls back to the only train pipeline in the file. Augmentation-only sub-pipelines (no Normalize/Resize/ToTensor) are not compared. Literals resolve through module constants.
- `FIT_BEFORE_SPLIT` follows simple data lineage (assignments, `fit_transform` outputs) within a scope. Estimators inside `Pipeline`/`make_pipeline` are never flagged. Label encoders are excluded, since they only learn the class set.
- `UNSEEDED_DATALOADER_WORKERS` resolves `num_workers` from literals, constants and argparse defaults, and resolves the dataset class across files. A class name defined in more than one file is skipped as ambiguous.
- A suppression comment on the line above applies only when that line is a standalone comment.
- Source files with a UTF-8 BOM parse correctly.
- **Probe safety:** the runner exits with `os._exit` after printing a marker-prefixed JSON line, so hanging worker teardown cannot block it. Error messages are scrubbed. Crash (no marker), timeout and setup errors become `PROBE_LOADER_ERROR` with the stderr tail.
- **Probe heuristics:**
  - Variable sequence lengths of integer token inputs are not shape inconsistencies.
  - Label `-100` (ignore index) is not a negative label.
  - Double normalization is checked against the linter's own `Normalize` literals first, then ImageNet / 0.5 / CIFAR-10 / MNIST, then a generic rule (std inflated over 2.5× with a strongly negative mean).
  - Determinism compares xxh64 hashes of the first 3 eval batches across two passes.

### Known limitations
- The linter is intra-procedural: transforms passed through function arguments or config objects (Hydra, YAML) have unknown roles and are skipped.
- Correlation links to every split or `Normalize` site found (up to 3). It does not trace which call produced the audited files.
- Only labelled `train`/eval loaders are compared. A probe target that returns a lone unnamed loader is treated as train.

## Phase 4: Semantic intelligence (OPT-01/02), `datagate[semantic]`

| Task | Status | Main modules | Tests |
|---|---|---|---|
| P4.1 Encoders:<br>• FastEmbed (ONNX, CPU; bge-small-en-v1.5 / CLIP ViT-B/32), lazy model load<br>• precomputed `.parquet` / `.npz` keyed by sample id<br>• model-free hashing baseline (words + char 4-grams; RGB histogram) | ✅ | `intelligence/encoders.py` | `test_semantic.py` (fake `fastembed` module) |
| P4.2 Bounded sampling: deterministic bottom-k by seeded id hash per split (20k train / 5k eval), pixels kept only for samples that can still enter the sample, float16 storage | ✅ | `intelligence/sampler.py`, `core/features.py` | `test_semantic.py` |
| P4.3 Semantic leaks: eval→train top-1 cosine (blocked BLAS), pairs already found by exact/near hash rules suppressed, label conflicts noted, thumbnails | ✅ | `intelligence/{knn,detector}.py` | `test_semantic_audit.py` |
| P4.4 Outliers (k=10 mean distance vs train Q3 + 3·IQR), cluster shift (MiniBatchKMeans on a 64-d PCA projection), covariate shift (5-fold OOF logistic domain classifier) | ✅ | `intelligence/{detector,shift}.py` | both |
| P4.5 Label noise: 5-fold OOF kNN + logistic probe, confident-learning thresholds, ranked suspects, `label_suspects.csv`; tabular data uses standardized numerics + one-hot features (no model) | ✅ | `intelligence/{label_noise,tabular}.py`, `cli/output.py` | both |
| P4.6 CLI/config/docs: `--semantic`, `--encoder`, `--embeddings`, `--label-noise`, `--semantic-max-samples`; `semantic:` config block; `doctor` model cache; `demo --semantic` (offline) | ✅ | `cli/{audit,demo,doctor}.py`, `config/*` | `test_demo.py`, `test_semantic_audit.py` |

### Test results (2026-12-09)
- `pytest`: **226 passed** in about 72 s (1 perf and 1 live test deselected by default). Offline, CUDA hidden.
- `ruff`: clean. `mypy src`: no issues in 92 files.

### Exit gate
- ✅ Caught with the offline encoders, and the clean counterparts give no WARN-or-higher findings:
  - reworded texts (clauses reordered, about 20% of words dropped, 10% swapped; MinHash Jaccard 0.37–0.54, so the hash rules miss them): **8/8**, cosine 0.73–0.84 vs at most 0.31 for unrelated texts
  - 55% centre crops scaled back up (pHash misses them): **6/6**, with thumbnails of both images
- ✅ Shift:
  - a third of the test split from an unseen topic → `CLUSTER_SHIFT` (the cluster is absent from train)
  - a fully shifted test split → `COVARIATE_SHIFT` HIGH (AUC 1.00) plus `EMBEDDING_OUTLIER`
- ✅ Label noise on Gaussian blobs with 10% flips: precision@|flips| **0.99–1.00** and recall within 1.5×|flips| **1.00** over 3 seeds × 2 overlaps (targets: ≥ 0.6 and ≥ 0.5).
- ✅ Missing extras: with scikit-learn hidden, a core audit still works and `--semantic` exits 2 with the `pip install 'datagate[semantic]'` hint.
- ✅ Determinism: two bounded runs give identical findings.

### Benchmarks (CPU; this machine's OpenBLAS runs the generic "Prescott" kernel at ≈ 57 GFLOP/s)

| Run | Samples | Time |
|---|---|---|
| Text, hashing encoder, all semantic checks | 20k train + 5k test | 16 s (encode ≈ 6 s, kNN ≈ 4 s, shift ≈ 3 s) |
| Same + label noise (10k-sample cap) | 20k + 5k | 17 s |
| Tabular label noise (blobs) | 1,200 rows | 0.4 s |
| `demo --semantic --check` | 13 demos | ≈ 10 s |

### Design notes / edge cases
- **No faiss:** with the sample caps, exact blocked BLAS search is fast enough and needs no extra dependency.
- **Hashing baseline thresholds** were calibrated on the fixtures (text 0.65, images 0.95). The plan's 0.92/0.93 defaults apply to FastEmbed models and precomputed vectors; any `thresholds.semantic_*_cosine` in config wins.
- **Short texts** (< 5 tokens) are not paired, so template answers don't match each other.
- **Label noise** is skipped (with a `SEMANTIC_SKIPPED` note) when out-of-fold balanced accuracy is below halfway between chance and perfect. Without this gate, labels unrelated to the content flagged about half of all samples. Classes with fewer than 5 samples are excluded.
- **HTML report:** long detail lists (suspects, top outliers) are trimmed to 10 entries; the JSON report and `label_suspects.csv` keep all of them.
- **Bug fixed along the way:** Rich treated `[semantic]` in error hints as markup and dropped it. CLI error text and printed paths are now escaped.

### Known limitations
- `fastembed` is not installed in the shared dev venv (adding it could upgrade shared packages), so the real-model path is covered by a fake-module adapter test plus an opt-in `-m live` test that is skipped here. The 0.92/0.93 thresholds are the plan's values and have not been calibrated locally.
- Time series get label-noise analysis only; shift checks would flag intended temporal splits.
- Only train-vs-eval pairs are compared (not val-vs-test).

## Phase 5: Advanced remote, cloud, CI diff, fix, benchmarks (OPT-03…07)

| Task | Status | Main modules | Tests |
|---|---|---|---|
| P5.1 Archive peeking & sampling:<br>• remote ZIP: stratified pick per (split, class) by seeded hash, coalesced Range reads<br>• uncompressed `.tar` indexed over Range (local and remote; falls back to streaming past 50k members)<br>• WebDataset brace-expanded shard sets, evenly spaced shards, `.cls/.label/.json` joins<br>• multi-Parquet row-group planning across shards | ✅ | `connectors/{filetree,dataset,readers}.py`, `remote/webdataset.py` | `test_remote_archives.py` |
| P5.2 Cloud & resilience:<br>• `s3://` `gs://` `az://` `abfs://` via fsspec (`datagate[cloud]`), default credential chains, `--anon`<br>• retry policy: 429/5xx/resets, full jitter, `Retry-After`, 6 attempts / 90 s, then `RateLimited` | ✅ | `remote/{cloud_store,http_client}.py` | `test_cloud.py`, `test_retry.py` |
| P5.3 Fingerprint cache (SQLite) + `UPSTREAM_DRIFT`; `datagate cache info/clear`; `datagate ci-diff` (stable keys, worsened rule, schema/label-TVD deltas, benign growth, Markdown/JSON) | ✅ | `remediation/{fingerprint_cache,ci_diff}.py` | `test_fingerprint_cache.py`, `test_ci_diff.py` |
| P5.4 `datagate fix`: exclusions, dedup/group/time re-splits (`--keep`, `--ratios`, `--embargo`), `code_fixes.diff`; `audit --manifest/--exclude` apply them virtually | ✅ | `remediation/{fixer,code_patches,overrides}.py` | `test_fix.py` |
| P5.5 `datagate benchmark`: 50 seeded scenarios (8 integrity, 9 leakage, 5 distribution, 6 remote, 7 code, 5 probe, 10 clean controls), each in its own subprocess with a private HOME and no credentials; `scorecard.json/md`; opt-in public-audit template | ✅ | `bench/{scenarios,worker,runner,public_audit}.py`, `benchmarks/` | `test_benchmark.py` |

### Test results (2026-12-09)
- `pytest`: **281 passed** in about 80 s (1 perf and 1 live test deselected). Offline, CUDA hidden.
- `ruff`: clean. `mypy src`: no issues in 112 files.

### Exit gate
- ✅ RemoteZip mock (10 classes × 200 JPEGs, budget 100 samples): every class sampled, under 15% of the archive bytes read.
- ✅ `ci-diff`: benign growth passes and injected leakage fails, both for local datasets and over the mock remote.
- ✅ `fix` → re-audit with `--manifest/--exclude`: zero leakage findings for the group, dedup, time (+embargo) and conflicting-label cases; SHA-256 of every original file unchanged. Generated code patches apply with `patch -p1`, still parse, and clear the patched findings. The `seed_worker` helper was checked with real torch workers: distinct streams per worker, reproducible across runs.
- ✅ `datagate benchmark` offline: **50/50 scenarios, recall 100% (40/40), benign false-positive rate 0% (0/10)**. The deterministic part of `scorecard.json` is byte-identical across runs and job counts.

### Benchmarks (`datagate benchmark -j 1`, this machine)
- 28 s for all 50 scenarios (7 s with `-j 8`). Median wall time 0.5 s per scenario, most of it interpreter and import start-up.
- Peak RSS per worker: 113–167 MiB.

### Design notes / edge cases
- **The benchmark found a real false positive.** Tabular rows that keep only a few low-cardinality columns collide by chance. The old guard (fewer than 3 feature columns, or a within-split duplicate rate above 5%, taken globally) missed this when one split had fewer columns, so it reported CRITICAL `CONFLICTING_LABEL_DUP`. The same fixed 5% rule also downgraded a real bug (10% duplicated continuous rows). It is replaced by an expected-chance estimate: per split and column, the value counts give a collision probability; the expected chance pairs are C(n,2)·Πq (or n_a·n_b·Πp_ab across splits). Findings are downgraded to WARN only when the observed pairs are within 2·E + 3·√E. Regression tests cover both directions.
- Benchmark scenarios live in the package (`datagate.bench`), so the installed CLI can run them. The mock server and provider emulators moved to `datagate.testing` for the same reason; `tests/support` re-exports them.
- Benchmark workers strip `HF_*`, `KAGGLE_*`, `GOOGLE_*`, `AWS_*`, `AZURE_*` and `DATAGATE_*` variables and get a private HOME, so real tokens and caches never reach a run.
- Code patches are conservative. Anything ambiguous (multi-line transforms, fit-before-split, target columns) gets a `TODO(datagate fix)` comment or is listed as needing a manual fix.

### Known limitations
- No mid-scan `--resume`: detector state is not serializable without pickle. Unchanged sources are skipped through the fingerprint cache instead.
- `s3fs`/`gcsfs`/`adlfs`/`moto` are not installed in the shared venv (installing could upgrade shared packages). Cloud support is covered by fsspec `memory://` contract tests.
- Kaggle and Drive expose only weak validators (size or name), so their cache entries are never reused as unchanged, and drift is judged on content hashes.
- When one split is small, the per-split sample quotas are not redistributed to the others.
- Private Google Drive (service account / ADC) is not implemented; Drive files must be shared by link.

## Phase 6: Profiler & triage viewer (OPT-08/09)

| Task | Status | Main modules | Tests |
|---|---|---|---|
| P6.1 `probe --profile`:<br>• each torch DataLoader rebuilt around `ProfiledDataset`/`ProfiledIterable`, timed `transform`, timed `collate_fn`<br>• per-process JSON-lines records (works with fork and spawn)<br>• main-loop stall per batch, `--step-ms` simulated consumer<br>• worker RSS via psutil or `/proc`, least-squares growth<br>• 7 `LOADER_*` rules plus an INFO summary with hints; `--sweep-workers` knee | ✅ | `profiler/{instrument,analyze,hints,memory,runner}.py` | `test_profiler.py`, `test_profile.py` |
| P6.2 `datagate view`:<br>• stdlib `ThreadingHTTPServer` on 127.0.0.1, Host-header guard, per-session token (header for API/POST, query for page and images), strict CSP<br>• media served only from inside `--dataset` (resolved real path)<br>• vanilla-JS SPA: pair view with overlay slider, text diff highlight, keyboard triage, label-suspect queue, SVG charts, localStorage decisions<br>• `POST /api/export` writes only `exclude_ids.json` and `relabel_suggestions.csv` | ✅ | `viewer/{server,api,server_paths}.py`, `viewer/static/*`, `cli/view_cmd.py` | `test_viewer.py` |
| Exit gate: scripted new-user journey | ✅ | – | `test_new_user_journey.py` |

### Test results (2026-12-09)
- `pytest`: **320 passed** in about 105 s (1 perf and 1 live test deselected). Offline, CUDA hidden.
- `ruff`: clean. `mypy src`: no issues in 123 files.

### Exit gate
- ✅ `test_new_user_journey.py`, scripted and timed. It runs `doctor`, then an `audit` of an HF-emulator dataset (train/test Parquet with 20 leaked rows and shared `user_id`s) plus the mini torch repo. It then uses `view` through its API to inspect every duplicate pair and export them, re-audits with the exported exclusions (fewer duplicates), runs `fix` (re-split plus code patches), re-audits virtually (zero leakage findings), and finally `ci-diff` against the original passes. **About 4 s total** (limit 5 min, target under 1 min); `doctor` accounts for 3.5 s of that, because it imports torch.
- ✅ Viewer security tests:
  - path traversal (`..`, absolute paths, Windows drive, a symlink escaping the root, ids not in the report) gives 404, and the secret is never served;
  - a bad or foreign-port Host header gives 403;
  - a missing or bad token gives 403;
  - POST with only a query token gives 403, and a non-JSON body gives 415;
  - the export contents are checked, and so is the dataset tree hash before and after;
  - a socket spy confirms only loopback connections, and the static assets contain no external URLs and no `innerHTML`/`eval`.
- ✅ The profiler finds every planted problem (I/O-bound, transform-bound, slow collate, spikes, memory growth, slow startup), and the clean loader gets only the summary.

### Benchmarks (this machine, CPU)
- Profiling 7 loaders × 30 batches takes about 6.6 s, including the subprocess and torch import. A `--sweep-workers 0,2,4` run on an I/O-bound loader (4 ms sleep per sample) measured 243, 499 and 1029 samples/s, and recommended `num_workers=4`.

### Design notes / edge cases
- **The viewer tests found a real layout bug.** `val/cat/copy_of_train.png` was assigned to *train*, because the file name's token beat the directory. Split inference now ranks an exact split directory first, then split tokens in directory names, then tokens in the file name. Regression cases were added to `test_layout.py`.
- The profiler measures I/O versus CPU with `process_time`. Native decoders that run in extra threads count as CPU, so `LOADER_IO_BOUND` is conservative.
- The worker-memory rule needs a steady trend (r² ≥ 0.7) and at least 64 MB of growth. The epoch extrapolation uses the dataset length divided by the worker count, and is HIGH at 2 GB or more per worker.
- A loader that cannot be rebuilt (for example a custom DataLoader subclass) falls back to batch-level timing of the original.

### Follow-ups (completed)
- **`audit --save-evidence DIR`** (`reporting/evidence_store.py`). An `EvidenceSpool` detector rides the scan. For images it re-encodes the pixels the feature extractor already decoded (the keep-pixels predicates of the spool and the semantic sampler are OR-combined); for text samples and table rows it writes snippets. The spool lives in `DIR/.spool` under a byte cap (`--evidence-max-mb`). After the audit, only evidence samples are moved to `DIR/media/`, `DIR/index.json` is written, and the spool is removed, also on error. The fingerprint-cache shortcut is disabled with this flag, because a cache hit skips the stream. `datagate view --evidence DIR` (or `./evidence` auto-detected next to the report) serves these previews, with the same real-path containment check. Tests (`test_save_evidence.py`):
  - remote ZIP previews (both sides of a duplicate pair, JPEG ≤ 256 px, only evidence samples kept, spool removed);
  - **identical `bytes_transferred` with and without the flag**;
  - the viewer serving remote previews and refusing a tampered `../` index entry;
  - HF Parquet row previews (JSON);
  - the cap reached (`spool_full`), and `--evidence-max-mb 0` gives exit 2.
- **Automated browser walkthrough** (`tests/browser/test_viewer_browser.py`, marker `browser`). Headless Chrome is driven over the DevTools protocol (the `websockets` dev dependency); the test is skipped when no Chrome/Chromium is found (`DATAGATE_CHROME` overrides the path). It covers the former manual checklist:
  - text and severity filters, `j`/`k`;
  - an image pair with both images decoded and the overlay slider, then `a`, with the decision stored in localStorage;
  - text-diff `<mark>`s on the differing words;
  - the suspects queue: `a` relabel and `x` exclude, which survive a page reload;
  - one SVG chart per split;
  - Export toast plus file contents.
  
  It also asserts: no console errors or exceptions (CSP violations would show here), hostile `<img onerror>` text in the report stays inert, and every request goes to 127.0.0.1. Screenshots are kept when `DATAGATE_BROWSER_SHOTS=dir` is set. **It found two real issues.** First, a stale-response race: selecting a finding while a previous evidence request was in flight let the old response re-render the pair view; it showed on Windows CI. Responses for superseded navigations are now dropped (a sequence number). Second, the browser's automatic `/favicon.ico` request had no token, so it got a 403 and a console error. The page now declares an inline empty icon.


## Cross-platform CI (GitHub Actions, `.github/workflows/ci.yml`)

| Job | Matrix | What runs |
|---|---|---|
| `lint` | ubuntu, py3.12 | `ruff check src tests`, `mypy src` (CI uses numpy 2 type stubs) |
| `test` | ubuntu and Windows × py3.10–3.13, macOS × py3.10 and 3.13 (10 jobs; scarce macOS runners cancelled queued jobs) | full offline `pytest`, `datagate demo --check`, `datagate doctor` |
| `torch` | ubuntu / macOS / Windows, py3.12 + CPU torch | full suite including probe/profiler/mini-torch tests, then `datagate benchmark -j 4` (scorecards uploaded as artifacts) |

The first CI rounds found these portability problems, and all are fixed:
- dev extras lacked `scikit-learn`, `fsspec` and `psutil`; they were available locally from the shared venv;
- numpy 2 stubs reject `ndarray.min()` without arguments; it is now `np.min`;
- Windows has no `resource` module: the benchmark falls back to psutil's peak working set. POSIX SIGINT delivery is skipped on Windows. The demo time limit is 10 s on Linux and 45 s on hosted macOS/Windows runners;
- macOS configures only 127.0.0.1, so the "other host" mock server (auth not forwarded on cross-host redirects) is addressed as `localhost` there (`datagate.testing.mock_http.other_host_server`);
- rich treats `FORCE_COLOR=0` as *forcing* colour, so `cache info` now prints its summary without highlighting or wrapping;
- full benchmark tests get a 900 s timeout on slow hosted runners. The demo time limit is enforced only on Linux, because a hosted Windows runner once took 56 s.
- **A real thread-safety bug (found on Windows/py3.13): "OrderedDict mutated during iteration".** Feature extraction decodes payloads on a thread pool, and `tarfile` member readers seek and read the shared `RemoteFile` without locking (`zipfile` does lock). The visible failure was the cache crash; the worse risk was one thread reading another member's bytes. Tar members are now read whole under a per-archive lock, and `RemoteFile`'s segment cache is lock-guarded. A regression test forces constant thread switches: it fails 3/3 runs without the fix and passes with it.
- **Status (2026-12-09, final):** every job has a passing result on the current code. On `57f897a`: lint, all Ubuntu and Windows jobs, macOS py3.10 and py3.13, and the Ubuntu and Windows torch jobs passed. macOS torch passed on `84326a8` (later commits change docs only). Hosted macOS arm64 runners are often unavailable (*"not acquired by Runner … capacity constraints"*), so cancelled macOS jobs usually need `gh run rerun <id> --failed`. Markdown-only pushes no longer trigger CI (`paths-ignore`).

## Release v0.1.0 (GitHub Releases, `.github/workflows/release.yml`)
Pushing a tag `vX.Y.Z` that matches pyproject's version builds, verifies and publishes:
- the **wheel and sdist** (pure Python, one wheel for every OS), each install-tested from the wheel on Linux, macOS and Windows with py3.10 and 3.13 (`datagate demo --check`);
- **standalone executables** (PyInstaller, `packaging/build_exe.py`) for linux-x86_64 (built on Ubuntu 22.04 for an older glibc), linux-arm64, macos-arm64 and windows-x86_64, each smoke-tested on its own runner with an empty HOME (`--version`, `demo --check`, `doctor`);
- `SHA256SUMS.txt`, with notes from `packaging/release-notes/<tag>.md`.

Child processes (probe runner, profiler, benchmark workers) go through `datagate._launch.module_command`: `python -m` normally, and a self-invocation with a private flag inside a bundle. Checked locally on Linux: the bundled binary (95 MB) passes `demo --check`, `doctor`, `view` (static assets served) and **`benchmark`: 50/50 scenarios** with a stripped environment. The executables leave out torch, sklearn and fastembed. In a bundle, a probe import error gets a hint to install the wheel instead.
