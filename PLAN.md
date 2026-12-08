# DataGate — Complete Coding Agent Master Plan

## 1. Mission, Landscape & Product Differentiation

Build **DataGate**, a local-first, zero-GPU-required **Silent ML Dataset & DataLoader Auditor** that inspects both **local datasets** and **remote dataset links** (Hugging Face, Kaggle, Google Drive, direct HTTP/HTTPS, and cloud buckets) alongside **training pipeline code** to catch hidden data integrity failures, cross-split leakage, and transform bugs *before* an expensive training run starts.

### Existing Landscape & How DataGate Differs

| Existing Category | Examples | What They Do Well | Where They Fall Short | How DataGate Differs |
| --- | --- | --- | --- | --- |
| **Post-Model Label & Image Auditors** | Cleanlab Datalab, CleanVision | Strong label-error scoring (with model predictions) and single-split image checks (blur, dark, grayscale) | Often require pre-computed model outputs/embeddings for full value; do not audit PyTorch/Hugging Face `DataLoader` code, worker seeds, or train/eval transform parity | **Pre-flight & pipeline-aware:** audits raw files, cross-split leaks, *and* DataLoader/transform code together before any model is trained |
| **Data Validation & Monitoring Suites** | Deepchecks, Great Expectations, Evidently | Mature tabular validation rules and production drift dashboards | Heavy SDK boilerplate; largely tabular-centric or post-training; weak on multimodal near-duplicate leakage, remote links, and custom PyTorch pipelines | **Zero-boilerplate CLI + single portable report** across tabular, image, text, and time-series datasets |
| **Visual Curation & Large-Scale ETL** | FiftyOne, Hugging Face DataTrove | Great interactive visual browsing (FiftyOne) or cluster-scale LLM corpus cleaning (DataTrove) | Heavy database/cluster setup; typically assume datasets are already downloaded locally or hosted on a cluster | **Stream-first remote + local auditor** that audits links in minutes under strict disk/bandwidth caps without forcing massive downloads |
| **Static ML Leakage Linters** | Academic IDE plugins (e.g., LeakageDetector) | Catch classic scikit-learn code bugs (such as scaling before splitting) | Code-only; blind to actual data artifacts, corrupted files, near-duplicate images/text across splits, and runtime batch distributions | **Combined static + artifact + live batch inspection** linking dataset issues directly to the pipeline code producing them |

**Core Product Positioning:** *"Point it at a local folder, a Kaggle/Drive/Hugging Face link, or your training script to catch silent leakage, broken transforms, and corrupt samples in minutes—without downloading gigabytes or burning GPU hours."*

---

## 2. Agent Operating Rules & Guardrails

Follow these rules across all phases:

1. **Work strictly phase by phase.** Complete every task and pass every exit gate in the active phase before starting the next phase.
2. **Stop at the MVP boundary.** Do not begin Part II (Optional / High-End Features) until Part I (Phases 1–3) passes all automated and manual gates and receives explicit user approval.
3. **Stay local-first, zero-cost, and zero-GPU for the core.** Part I must run cleanly on a standard CPU laptop with no cloud accounts, paid APIs, or mandatory GPU dependencies. Optional embedding and label-noise checks in Part II must degrade gracefully on CPU and remain off unless enabled.
4. **Stream remote datasets first; never blindly download.** Resolve remote URLs using this strict priority order:
1. **Metadata & manifest inspection first** (file listings, sizes, Parquet footers, split names before transferring sample bytes).
2. **True streaming or HTTP Range partial reads** (zero persistent disk footprint wherever the host supports it).
3. **Bounded ephemeral staging only as fallback** (strictly capped by `--max-download-mb` into a temporary directory automatically wiped on normal exit, exception, or `SIGINT`).
4. **Honest provenance reporting** (every remote report displays a prominent Scan Coverage Badge separating observed facts from bounded-sample estimates).


5. **Design for bounded memory and safe remote handling.** Process samples in streaming chunks so auditing 100k+ rows or images stays memory-safe. Enforce per-file uncompressed size limits and single-row byte caps inside the remote budget guard to block zip bombs and malformed oversized rows.
6. **Never mutate user datasets destructively.** All audits are strictly read-only. Remediation tools in Part II must emit new manifest/index files or patch suggestions rather than overwriting raw user files.
7. **Keep reports deterministic and CI tests offline.** Use fixed seeds, stable finding sorting, and deterministic hashing. Never rely on live external websites inside unit or CI tests—test Hugging Face, Kaggle, Google Drive, and HTTP Range behavior using local mock HTTP servers and recorded API fixtures. Provide a separate opt-in manual smoke-test script for real public URLs.
8. **Fail transparently on gated or unsupported links.** If a Kaggle competition requires accepting rules, a Google Drive link is private, or a host blocks Range requests, print one clear, actionable error explaining why and the exact token or flag needed—do not hang or silently pull a multi-gigabyte archive.
9. **Track progress continuously.** Update `PROGRESS.md` after every completed task with status, test results, benchmark timings, and known edge cases.

---

## 3. Target Repository Layout

Establish this modular structure in Phase 1 so later phases plug in without rewrites:

```text
datagate/
├── PLAN.md                          # This master plan
├── PROGRESS.md                      # Phase & task checklist updated by the agent
├── pyproject.toml                   # Isolated CLI packaging (uv / pipx friendly)
├── src/datagate/
│   ├── cli/                         # Commands: audit, check-code, probe, ci-diff, fix, demo, doctor, benchmark
│   ├── config/                      # .datagate.yaml loader, presets (quick/standard/strict), thresholds
│   ├── connectors/
│   │   ├── local/                   # Local folders, CSV/Parquet/JSONL, local HF Arrow, PyTorch DataLoader
│   │   └── remote/
│   │       ├── resolver.py          # URL parser & scheme router (HF, Kaggle, GDrive, HTTP, S3/GCS/Azure)
│   │       ├── budget.py            # Byte counter, sample cap, zip-bomb/row caps, temp-dir & SIGINT cleanup
│   │       ├── huggingface.py       # Hub streaming & Parquet footer/row-group reader
│   │       ├── kaggle.py            # Manifest inspector + selective file / bounded archive fetcher
│   │       ├── gdrive.py            # Public file/folder resolver, large-file confirm handler, optional auth
│   │       ├── http_stream.py       # Direct CSV/Parquet/JSONL streaming + remote ZIP/TAR reader
│   │       └── cloud_store.py       # [Phase 5+] s3://, gs://, az:// read-only streaming connector
│   ├── checks/
│   │   ├── integrity/               # Corrupt files, NaNs/Infs, schema/shape/channel consistency
│   │   ├── leakage/                 # Exact & near-duplicate hashes, group/entity overlap, temporal leakage
│   │   ├── distribution/            # Class skew, unseen labels, spurious metadata shortcuts
│   │   ├── code_static/             # AST linter for DataLoader, split, seed, and train/eval transform bugs
│   │   └── loader_probe/            # Bounded live batch probe (shapes, value ranges, worker determinism)
│   ├── reporting/                   # Terminal summary, portable single-file HTML report, JSON/SARIF, Coverage Badges
│   ├── intelligence/                # [Phase 4+] Local embedding leakage/OOD shift, model-free label-noise ranker
│   ├── remediation/                 # [Phase 5+] Non-destructive clean-split manifests, dedup lists, CI diff gate
│   ├── profiler/                    # [Phase 6+] DataLoader throughput, worker starvation & I/O bottleneck analyzer
│   └── viewer/                      # [Phase 6+] Read-only local web triage viewer for flagged pairs & labels
├── benchmarks/                      # [Phase 5+] Synthetic bug-injection suite + public dataset audit fixtures
└── tests/
    ├── unit/                        # Individual detectors, hashing, AST rules, URL resolver, budget guards
    ├── integration/                 # End-to-end local + mock-HTTP remote audits across all modalities & PyTorch
    └── smoke_live/                  # Opt-in manual live URL checks (excluded from default CI)

```

---

## 4. Shared Contracts (Keep Stable Across Phases)

Define these five contracts in Phase 1 and reuse them across all modules:

* **Config Presets (`.datagate.yaml`):**
* `quick` — Fast pre-flight scan (integrity, exact duplicates, schema, static code lints, small batch probe; bounded remote defaults).
* `standard` — Default full audit (adds near-duplicate detection, temporal/group checks, spurious shortcut detection).
* `strict` — Release/CI gate mode (tighter leakage and drift tolerances; fails exit code on any `HIGH` or `CRITICAL` finding).


* **Canonical Finding Schema:** Every detector outputs structured findings with: `finding_id`, `rule_code`, `category` (`integrity`, `leakage`, `distribution`, `pipeline_code`, `loader_runtime`, `remote_coverage`), `severity` (`INFO`, `WARN`, `HIGH`, `CRITICAL`), `confidence_basis` (`exact_observed` or `bounded_estimate`), `summary`, `affected_count`, `affected_ratio`, `evidence_samples` (bounded list of IDs/paths/lines), and `recommended_fix`.
* **Unified Dataset Adapter Contract:** Both local and remote connectors expose split-aware, streaming iterators returning normalized records (`sample_id`, `split`, `modality`, `payload_ref`, `label`, `metadata`, `group_id`, `timestamp`) so detectors work identically regardless of source.
* **Normalized Remote Metadata Block (included in every remote JSON/HTML report):**
* `source_url` (with any query tokens or secrets scrubbed before logging), `provider`, `access_mode` (`stream`, `range_read`, `bounded_temp`, `inspect_only`), `total_remote_bytes` (when known), `bytes_transferred`, `samples_scanned`, `is_complete_scan` (`true`/`false`), `coverage_badge` (`Remote Full Stream`, `Remote Bounded Sample`, or `Metadata Only`), and `coverage_note`.


* **Credential Safety Rule:** Read tokens strictly from standard existing environment variables or standard user config files (such as `HF_TOKEN`, local Kaggle credentials, or existing cloud CLI profiles). Never require secrets inside CLI flags, and never write tokens into reports or logs.
* **Consistent CLI Ergonomics:**
* `datagate audit <local-path-or-url> [--splits train,val,test] [--preset quick|standard|strict] [--code <repo-or-file.py>] [--out report.html]`
* Remote flags on `audit`: `[--remote-mode bounded|full-stream|inspect-only] [--max-samples 20000] [--max-download-mb 500] [--remote-files "*.parquet"]`
* `datagate check-code <repo-or-file.py>`
* `datagate probe <module:get_loaders> [--batches 20]`
* `datagate demo` | `datagate doctor`



---

## 5. Complete Feature Split (At-a-Glance Scope Map)

### Category A: Non-Negotiable Features (Part I — MVP v0.1)

| ID | Feature | Phase |
| --- | --- | --- |
| `CORE-01` | Local Multi-Source Ingestion (CSV, Parquet, JSONL, image folders, text files, local HF Arrow) | Phase 1 |
| `CORE-02` | Universal Remote Link Resolver & Hard Budget Guard (URL auto-routing, byte/sample caps, zip-bomb/row caps, automatic temp cleanup) | Phase 1 |
| `CORE-03` | Streaming HTTP/HTTPS & Hugging Face Hub Connectors + `--inspect-only` Manifest Preview | Phase 1 |
| `CORE-04` | Sample Integrity & Schema Scanner (corrupt files, NaNs/Infs, encodings, channel/shape/schema drift) | Phase 1 |
| `CORE-05` | Portable Reporting (`terminal`, `JSON`, `SARIF`, single-file offline `HTML` with Remote Coverage Badges) + Presets, `demo` & `doctor` | Phase 1 |
| `CORE-06` | Kaggle & Google Drive Link Connectors (manifest-first file listing, `--remote-files` targeting, public file/folder/archive handling) | Phase 2 |
| `CORE-07` | Exact & Near-Duplicate Cross-Split Leakage Detection (content hash, image perceptual hash, text MinHash, tabular normalized hash) | Phase 2 |
| `CORE-08` | Temporal & Group/Entity Split Integrity Guards | Phase 2 |
| `CORE-09` | Class Imbalance, Unseen Labels, Spurious Metadata Shortcuts & Bounded Remote Sampling Skew Warnings | Phase 2 |
| `CORE-10` | Static Data-Pipeline Code Linter (AST checks for split/scaler/transform/worker-seed bugs without running code) | Phase 3 |
| `CORE-11` | Bounded Live DataLoader Sanity Probe (shapes, normalization ranges, NaNs, train/val parity, eval determinism) | Phase 3 |

### Category B: Optional & High-End Features (Part II — v1.0)

| ID | Feature | Phase |
| --- | --- | --- |
| `OPT-01` | Local Embedding-Space Semantic Leakage, Outliers & Cluster Shift (opt-in extra, CPU-safe) | Phase 4 |
| `OPT-02` | Lightweight Model-Free Label-Noise Estimator (out-of-fold kNN/linear probe shortlist) | Phase 4 |
| `OPT-03` | Smart Remote Archive Peeking & Multi-Shard Sampling (HTTP Range ZIP directory sampling, WebDataset/multi-Parquet shard sampling) | Phase 5 |
| `OPT-04` | Cloud Object Storage Connectors (`s3://`, `gs://`, `az://`) + Private Auth & 429 Backoff Resilience | Phase 5 |
| `OPT-05` | Local & Remote `ci-diff` Drift Gate + Opt-In Lightweight Fingerprint Cache (`--cache-dir`) | Phase 5 |
| `OPT-06` | Non-Destructive Auto-Remediation (`datagate fix`: exclusion lists, clean split manifests, code diff snippets) | Phase 5 |
| `OPT-07` | Public Bug-Injection Benchmark & Reproducible Dataset Audit Harness (`datagate benchmark`) | Phase 5 |
| `OPT-08` | DataLoader Throughput & Bottleneck Profiler (`datagate probe --profile`: I/O vs. transform vs. collation, worker hints) | Phase 6 |
| `OPT-09` | Read-Only Local Interactive Triage Web Viewer (`127.0.0.1` pair inspection, label review, manifest export) | Phase 6 |

---

## 6. Part I — Non-Negotiable Core (MVP v0.1)

Complete Phases 1–3 before starting any optional features.

### Phase 1: Local + Streaming Remote Ingestion, Integrity Checks & Reporting

**Covers:** `CORE-01`, `CORE-02`, `CORE-03`, `CORE-04`, `CORE-05`

**Tasks:**

1. **Scaffold package, CLI & config presets:** Configure isolated installation via `uv tool install .` or `pipx install .`. Support `.datagate.yaml` with `quick`, `standard`, and `strict` presets and clean non-zero exit codes for CI scripts.
2. **Build local dataset connectors (`connectors/local/`):** Support tabular files (CSV, Parquet, JSONL) with auto-detected or explicit split columns/files, image folders (class-per-folder or manifest CSV), text datasets (JSONL/CSV/Parquet), and local Hugging Face Arrow directories (optional extra, detected gracefully).
3. **Build remote URL resolver & budget guard (`connectors/remote/resolver.py`, `budget.py`):**
* Auto-detect local paths vs. URLs (`hf://`, `huggingface.co/datasets/...`, `[kaggle.com/](https://kaggle.com/)...`, `[drive.google.com/](https://drive.google.com/)...`, and generic `http://`/`https://`) inside the unified `datagate audit` command.
* Enforce default remote caps (`--max-samples 20000`, `--max-download-mb 500`, overridable with `--full-stream` or custom values), per-file uncompressed size limits (zip-bomb defense), single-row byte caps, and automatic temp-folder cleanup on normal exit, exception, or `SIGINT`.


4. **Build direct HTTP/HTTPS & Hugging Face streaming connectors (`http_stream.py`, `huggingface.py`):**
* Stream remote CSV, TSV, JSONL, and Parquet files (including Parquet footer metadata inspection) and `.zip`/`.tar`/`.tar.gz` streams without full disk downloads where supported.
* Support `datagate audit <url> --inspect-only` to display file counts, split structure, estimated remote size, and planned scan budget in seconds before transferring sample data.


5. **Implement sample integrity & schema checks (`checks/integrity`):**
* Flag corrupt/unreadable image files, zero-byte files, broken text encodings, empty/whitespace-only text samples, and missing target labels.
* Detect NaN/Inf numeric values, constant/zero-variance features, unexpected image channels/modes (such as mixed RGB/RGBA/grayscale), extreme aspect ratios, and schema mismatches across `train`, `val`, and `test`.


6. **Build reporting outputs, `demo` & `doctor` (`reporting/`):**
* Output severity-grouped terminal summaries, JSON, SARIF, and a self-contained single-file offline HTML report with prominent **Scan Coverage Badges** separating observed findings from bounded-sample estimates.
* Ship `datagate demo` (bundled synthetic buggy tabular, image, and text fixtures) and `datagate doctor` (verifying installed optional extras and environment health).



**Edge Cases to Handle:**

* Single-split datasets without `val`/`test` (run integrity, within-split duplicates, and distribution checks cleanly).
* Mixed or missing column headers, unreadable symlinks, URLs containing query secrets (scrub before logging), and interrupted remote streams (`Ctrl-C`).

**Phase 1 Exit Gate (Must Pass Before Phase 2):**

* `datagate demo` runs end-to-end on CPU in under 10 seconds, catches all seeded corruption/schema bugs, and produces valid terminal, JSON, and offline HTML reports.
* Streaming test on a 50k-row synthetic tabular fixture completes with bounded memory and deterministic output.
* Remote audit test against a local mock HTTP server serving Parquet/CSV fixtures enforces `--max-samples` and `--max-download-mb`, supports `--inspect-only`, stamps the Coverage Badge accurately, and leaves zero temporary files on disk.

---

### Phase 2: Leakage, Temporal/Group Guards, Shortcuts, Kaggle & Google Drive

**Covers:** `CORE-06`, `CORE-07`, `CORE-08`, `CORE-09`

**Tasks:**

1. **Implement Kaggle link connector (`connectors/remote/kaggle.py`):**
* Parse `[kaggle.com/datasets/](https://kaggle.com/datasets/)...` and `[kaggle.com/competitions/](https://kaggle.com/competitions/)...` URLs.
* Fetch and display the dataset file manifest and sizes first; support `--remote-files` globs to scan specific CSV/Parquet files selectively, or pull bounded archive subsets using the user's existing local Kaggle credentials when required. Emit clear setup messages when credentials or competition rules acceptance are missing.


2. **Implement Google Drive link connector (`connectors/remote/gdrive.py`):**
* Support public/shared single files (including large-file download confirmation flows), public `.zip` archives, and public shared folder listings under the budget guard.
* Emit clear, actionable messages when a Drive link is private, deleted, or rate-limited.


3. **Implement exact & near-duplicate cross-split leakage detection (`checks/leakage`):**
* **Exact duplicates:** Content hashing within splits and across `train` vs. `val`/`test` (flagging cross-split matches and conflicting labels on identical samples as `CRITICAL`).
* **Image near-duplicates:** Perceptual hashing with bucketed indexing to catch resized, recompressed, or lightly altered images across splits.
* **Text near-duplicates:** Normalized shingling / MinHash LSH to catch copied paragraphs, prompt templates, or slightly edited rows leaking across splits.
* **Tabular near-duplicates:** Normalized feature-row hashing (ignoring ID columns) to catch duplicated records across splits.


4. **Implement temporal & group split integrity guards (`checks/leakage`):**
* **Temporal leakage:** Verify chronological split ordering when a timestamp/date column is configured or inferred; flag validation/test timestamps inside or before the training window and overlapping sliding-window ranges.
* **Group/entity leakage:** When a group key (user ID, patient ID, document ID, device/vessel ID, or video/source prefix) is provided or inferred, flag entities shared across train and eval splits.


5. **Implement label sanity, spurious shortcuts & remote sampling warnings (`checks/distribution`):**
* Flag severe class imbalance, classes present in eval splits that never appear in train (or vice versa), and major train-vs-eval target shifts.
* Detect **spurious metadata shortcuts** where non-semantic attributes (image resolution, color mode, file extension, text length, or filename/path patterns) strongly predict the target class.
* Emit an explicit `remote_coverage` warning whenever a bounded sequential remote scan encounters suspiciously few classes or splits (common in alphabetically sorted archives) and suggest `--remote-files` or `--full-stream`.



**Edge Cases to Handle:**

* Avoid naive $O(N^2)$ all-pairs comparisons in near-duplicate detection; use bucketed indexes/LSH so large splits remain fast.
* Distinguish benign repeated short categories/labels from true cross-split text leakage.

**Phase 2 Exit Gate (Must Pass Before Phase 3):**

* Integration tests prove DataGate catches: (a) a resized/re-saved image duplicated across `train` and `val`, (b) a slightly edited text sample leaked into `test`, (c) a future-to-past timestamp overlap, (d) shared group/user IDs across splits, and (e) a class whose images are all grayscale while other classes are RGB.
* Mocked integration tests verify URL parsing, manifest inspection, missing-auth guidance, rate-limit handling, and cross-split leakage detection on streamed fixtures for Hugging Face, Kaggle, Google Drive, and direct HTTP.
* Clean, properly stratified fixtures produce zero false `HIGH`/`CRITICAL` alerts.

---

### Phase 3: Static Pipeline Linter & Live DataLoader Probe (MVP Release)

**Covers:** `CORE-10`, `CORE-11` — **Complete MVP v0.1 Release**

**Tasks:**

1. **Implement static ML data-pipeline linter (`checks/code_static`):**
* Parse Python training/data scripts statically (AST-based; no code execution or ML framework install required) and flag high-impact silent bugs:
* `FIT_BEFORE_SPLIT` — Scalers, encoders, imputers, or vectorizers fit on full data prior to train/val/test splitting.
* `TRAIN_EVAL_NORM_DRIFT` — Mismatched normalization means/stds, resize dimensions, or channel order between training and eval/inference transforms.
* `RANDOM_AUG_IN_EVAL` — Stochastic augmentations (random crop/flip/jitter/mixup) left enabled in eval/test pipelines.
* `EVAL_SHUFFLE_OR_TRAIN_UNSHUFFLED` — Missing `shuffle=True` (or sampler) on training DataLoader, or unintended `shuffle=True` on sequential/eval loaders.
* `UNSEEDED_DATALOADER_WORKERS` — Multi-worker PyTorch DataLoader (`num_workers` greater than 0) using NumPy/Python randomness without a `worker_init_fn`.
* `DROP_LAST_EVAL_DATA` — `drop_last=True` enabled on validation/test DataLoaders.
* `TARGET_LEAK_FEATURE_COL` — Target column or post-outcome feature retained in feature selection expressions.




2. **Implement bounded live DataLoader probe (`checks/loader_probe`):**
* Provide `datagate probe` (and a lightweight optional Python helper `datagate.probe_loaders(train_loader, val_loader)`) that pulls a small number of batches (default 10–20) without running a model forward pass.
* Inspect and compare actual batch outputs: tensor shapes, dtypes, min/max/mean/std value ranges (flagging unnormalized 0–255 tensors or double-normalized inputs), NaN/Inf batches, label range/dtype mismatches, train-vs-val value-range parity, and deterministic repeatability on eval loaders across two consecutive passes.


3. **Unify combined audit workflow & polish MVP v0.1:**
* Allow `datagate audit <local-or-url> --code <repo-or-file.py>` to merge dataset/remote findings and pipeline-code findings into one unified report.
* Write a concise `README.md` with quickstart examples (local folder, Kaggle/HF/Drive URL, and PyTorch pipeline), full rule reference table, and a 45-second walkthrough.



**Phase 3 Exit Gate (MVP v0.1 Complete — Pause for User Review):**

* End-to-end test on a realistic mini PyTorch repo catches both static code bugs (eval normalization mismatch, missing `worker_init_fn`) and live batch bugs (double-normalized val tensor, NaN batch, non-deterministic eval pass).
* All Phase 1–3 unit and integration tests pass cleanly in CI with zero GPU requirement and zero external network calls.
* **STOP HERE:** Present MVP v0.1 summary, rule coverage, benchmark timings, and sample HTML report to the user before starting Part II.

---

## 7. Part II — Optional & High-End Differentiators (v1.0)

Start these phases only after MVP v0.1 is verified and approved. Implement in order unless the user reprioritizes.

### Phase 4: Semantic Intelligence — Embedding Leakage & Model-Free Label Noise

**Covers:** `OPT-01`, `OPT-02`

**Tasks:**

1. **Add optional local embedding analyzer (`intelligence/embeddings`):**
* Support user-supplied precomputed embeddings or optional small local encoders (packaged as an opt-in extra so the core install stays lightweight).
* Detect **semantic cross-split leaks** that defeat hashing—such as heavily cropped/color-jittered images or paraphrased text appearing in both `train` and `test`.
* Flag extreme embedding outliers and severe cluster-level covariate shift between training and evaluation splits.


2. **Add lightweight model-free label-noise ranker (`intelligence/label_noise`):**
* Run fast local out-of-fold kNN or linear probing on extracted features/embeddings to surface the top suspected mislabeled samples with confidence scores and suggested alternate classes—requiring no full deep-model training.



**Phase 4 Exit Gate:**

* Tests confirm paraphrased text duplicates and heavily cropped image duplicates across splits are caught when semantic mode is enabled, while all core commands still work cleanly without optional embedding packages installed.
* Synthetic 10% label-flip fixture ranks a clear majority of flipped samples near the top of the flagged shortlist.

---

### Phase 5: Advanced Remote Streaming, Remediation, CI Diffs & Benchmarks

**Covers:** `OPT-03`, `OPT-04`, `OPT-05`, `OPT-06`, `OPT-07`

**Tasks:**

1. **Add smart remote archive peeking & multi-shard sampling (`connectors/remote/http_stream.py`):**
* On range-capable HTTP hosts, inspect remote ZIP central directories or stream TAR headers to sample evenly across subdirectories/classes rather than reading only the first class alphabetically.
* Sample evenly across numbered remote shards (e.g., `shard-{0000..0100}.tar` or multi-part Parquet directories).


2. **Add cloud object storage connectors & auth/retry resilience (`connectors/remote/cloud_store.py`):**
* Support read-only streaming from `s3://`, `gs://`, and `az://` using the user's existing local cloud CLI credentials.
* Add optional private-folder/gated-repo token support (read from standard environment variables/profiles), automatic exponential backoff on HTTP 429/transient throttling, and clean resume markers.


3. **Implement `datagate ci-diff` & opt-in fingerprint cache (`remediation/ci_diff`):**
* Compare two audit snapshots (local-to-local, or a saved remote audit JSON against a live URL) and emit a Markdown PR comment highlighting newly introduced leakage, schema changes, class-balance shifts, and pipeline lint regressions, with configurable CI fail exit codes.
* Add optional `--cache-dir` storing lightweight sample fingerprints/hashes (never raw media) to speed up repeated remote audits and detect silent upstream drift.


4. **Implement non-destructive auto-remediation (`remediation/fixer`):**
* Provide `datagate fix` that leaves raw files untouched and writes deduplicated exclusion lists, regenerated group-/time-safe split manifests (CSV/JSON), and concise diff snippets for static pipeline code fixes.


5. **Build reproducible benchmark & public audit harness (`benchmarks/`):**
* Create 30+ injected failure scenarios across tabular, image, text, time-series, remote links, and PyTorch DataLoaders measuring detection recall, benign false-positive rate, throughput (samples/sec), and peak RAM.
* Include a clean template for publishing real-world public dataset audit reports.



**Phase 5 Exit Gate:**

* Range-read test against a local mock HTTP server serving a multi-class ZIP archive samples every class while transferring under 15% of total archive bytes.
* `datagate ci-diff` distinguishes a benign dataset expansion from an introduced leakage regression in both local and mocked-remote workflows.
* `datagate fix` outputs a cleaned split manifest that passes a follow-up `datagate audit` with zero leakage findings.
* `datagate benchmark` runs offline in one command and writes a reproducible Markdown/JSON scorecard.

---

### Phase 6: DataLoader Performance Profiler & Local Triage Viewer

**Covers:** `OPT-08`, `OPT-09`

**Tasks:**

1. **Implement DataLoader bottleneck profiler (`profiler/`):**
* Extend `datagate probe --profile` to break down sample fetch/disk I/O time, CPU transform time, and batch collation overhead.
* Detect worker starvation, abnormal batch-time spikes, and growing worker memory across batches, emitting concrete tuning hints (`num_workers` range, `persistent_workers`, `pin_memory`).


2. **Build read-only local triage web viewer (`viewer/`):**
* Bind strictly to `127.0.0.1` with zero external network calls.
* Allow rapid side-by-side inspection of near-duplicate image/text pairs, top suspected label errors, distribution/shortcut charts, and one-click export of curated `exclude_ids.json` manifests.



**Phase 6 Exit Gate (v1.0 Release):**

* A new user can install DataGate, run `doctor`, audit a remote link or local multi-split dataset + PyTorch script, inspect a flagged cross-split duplicate pair in the local viewer, export an exclusion manifest, and pass a `ci-diff` check in under 5 minutes.

---

## 8. Explicit Non-Goals (Do Not Build)

Do not implement any of the following unless explicitly instructed later:

* Cloud SaaS hosting, user accounts, hosted dataset uploads, or telemetry.
* A full dataset annotation/labeling studio or human-workforce management tool.
* Training loop orchestration, experiment tracking, or hyperparameter tuning frameworks.
* Distributed Spark/Ray cluster infrastructure in v0.1–v1.0 (optimize single-machine streaming and multiprocessing first).
* Automatic silent overwriting of user datasets or training scripts.
* Storing user API keys or cloud tokens inside DataGate config files, reports, or logs.

---

## 9. Agent Execution Loop (Use Every Session)

For every task inside a phase, execute this exact cycle:

1. **Read `PROGRESS.md**` and select the next unfinished task in the active phase.
2. **State a concise mini-plan** (files to create/edit + tests to add) before modifying code.
3. **Implement cleanly** within the module boundaries defined in Section 3.
4. **Write and run automated tests** (unit + offline integration with local mock servers for remote code) covering both seeded bugs and clean fixtures to guard against false positives.
5. **Update `PROGRESS.md**` with completed items, test results, and observed timing/memory metrics.
6. **At every Phase Exit Gate**, run the full test suite, verify every exit criterion, and report a brief status summary before moving forward (and pause for human approval at the end of Phase 3).
