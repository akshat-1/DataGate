"""Rule registry: the single source of truth for rule metadata (SARIF, README table, overrides)."""

from __future__ import annotations

from dataclasses import dataclass

from datagate.core.models import Category, Severity

INFO, WARN, HIGH, CRIT = Severity.INFO, Severity.WARN, Severity.HIGH, Severity.CRITICAL


@dataclass(frozen=True)
class RuleSpec:
    code: str
    category: Category
    severity: Severity
    title: str
    description: str
    fix: str


RULES: dict[str, RuleSpec] = {}


def _r(code: str, category: Category, severity: Severity, title: str, description: str, fix: str) -> None:
    RULES[code] = RuleSpec(code, category, severity, title, description, fix)


INT, REM = Category.INTEGRITY, Category.REMOTE_COVERAGE
LEAK, DIST = Category.LEAKAGE, Category.DISTRIBUTION
CODE, PROBE = Category.PIPELINE_CODE, Category.LOADER_RUNTIME

# ---- integrity -------------------------------------------------------------------------------
_r("ZERO_BYTE_FILE", INT, WARN, "Zero-byte file", "A dataset file is empty (0 bytes).",
   "Remove or regenerate the empty files before training.")
_r("UNREADABLE_PATH", INT, WARN, "Unreadable path",
   "A path could not be read (broken symlink, permission error or symlink loop).",
   "Fix the symlink target or permissions, or exclude the path from the dataset.")
_r("MALFORMED_ROW", INT, WARN, "Malformed row", "A record could not be parsed (invalid JSON line or CSV row).",
   "Repair or drop the malformed records; check for stray delimiters, quotes or truncated writes.")
_r("ROW_TOO_LARGE", INT, WARN, "Oversized row", "A single record exceeds the configured row byte cap.",
   "Inspect the oversized rows; raise remote.max_row_kb only if they are expected.")
_r("OVERSIZED_MEMBER", INT, HIGH, "Oversized or zip-bomb archive member",
   "An archive member exceeds the per-file uncompressed size cap or the max compression ratio.",
   "Inspect the archive; raise remote.max_member_mb / max_compression_ratio only for trusted sources.")
_r("CORRUPT_IMAGE", INT, HIGH, "Corrupt / unreadable image", "An image file fails to decode or is truncated.",
   "Re-export or remove the corrupt images; a DataLoader will crash or silently skip them mid-epoch.")
_r("IMAGE_DECOMPRESSION_BOMB", INT, HIGH, "Image decompression bomb",
   "An image declares more pixels than the safety limit.",
   "Verify the image is legitimate; downscale it or exclude it from the dataset.")
_r("MIXED_IMAGE_MODES", INT, WARN, "Mixed image color modes",
   "Images in the same dataset use different color modes (e.g. RGB, RGBA, L).",
   "Convert all images to one mode (e.g. `Image.convert('RGB')`) in preprocessing or the loader.")
_r("EXTREME_ASPECT_RATIO", INT, WARN, "Extreme aspect ratio",
   "Images with an extreme width/height ratio are distorted badly by fixed-size resizing.",
   "Check for corrupt crops or banners; pad/letterbox or exclude extreme images.")
_r("TINY_IMAGE", INT, WARN, "Tiny image", "Images smaller than the minimum side length are likely placeholders.",
   "Check for thumbnails/placeholders and exclude them.")
_r("EXT_FORMAT_MISMATCH", INT, INFO, "Extension / format mismatch",
   "The file extension does not match the decoded image format.",
   "Rename files to their real format; some loaders dispatch on extension.")
_r("BAD_TEXT_ENCODING", INT, WARN, "Invalid text encoding", "Text is not valid UTF-8.",
   "Re-encode the source as UTF-8 using the detected encoding.")
_r("REPLACEMENT_CHARS", INT, WARN, "Unicode replacement characters",
   "Text contains U+FFFD replacement characters, a sign of lossy decoding upstream.",
   "Re-extract the text from the original source with the correct encoding.")
_r("MOJIBAKE", INT, INFO, "Probable mojibake", "Text contains UTF-8-decoded-as-Latin-1 artifacts (e.g. 'Ã©').",
   "Fix the double-encoding upstream (e.g. with `ftfy`) before tokenization.")
_r("EMPTY_TEXT", INT, WARN, "Empty or whitespace-only text", "Text samples are empty or whitespace only.",
   "Drop empty samples or fix the extraction step that produced them.")
_r("CONTROL_CHARS", INT, INFO, "Control characters in text",
   "Text contains non-printable control characters.", "Strip control characters during preprocessing.")
_r("NAN_INF_VALUES", INT, WARN, "NaN / Inf values", "Numeric columns contain NaN or infinite values.",
   "Impute (fit the imputer on train only) or drop rows with NaN/Inf; NaNs propagate into losses silently.")
_r("CONSTANT_FEATURE", INT, WARN, "Constant feature", "A column has a single distinct value (zero variance).",
   "Drop the constant column; it carries no signal and can break scalers (division by zero std).")
_r("ALL_NULL_COLUMN", INT, WARN, "All-null column", "A column contains only null values.",
   "Drop the column or fix the upstream join/extraction that left it empty.")
_r("MISSING_LABEL", INT, HIGH, "Missing target labels", "Samples have no target label.",
   "Drop unlabeled samples from supervised splits or route them to a separate unlabeled pool.")
_r("SCHEMA_MISMATCH", INT, HIGH, "Schema mismatch across splits",
   "Splits disagree on columns or column types.",
   "Align the split schemas; missing columns or type drift break eval-time feature pipelines.")
_r("HEADER_ISSUE", INT, WARN, "Problematic column headers",
   "Column headers are duplicated, empty or auto-generated (e.g. 'Unnamed: 0').",
   "Give every column a unique, meaningful name; drop exported index columns.")
_r("POSSIBLY_HEADERLESS", INT, INFO, "File may be missing a header row",
   "All header names look like data values, so the first data row may have been used as a header.",
   "Add a header row or read the file with explicit column names.")
_r("IMAGE_SHAPE_DRIFT", INT, WARN, "Image mode / channel drift across splits",
   "The dominant image color mode differs between splits.",
   "Apply the same color conversion to every split.")

# ---- leakage ---------------------------------------------------------------------------------
_r("EXACT_DUP_WITHIN_SPLIT", LEAK, WARN, "Exact duplicates within a split",
   "Identical samples appear more than once inside the same split, over-weighting them in training/eval.",
   "Deduplicate within each split (keep one copy per content hash).")
_r("EXACT_DUP_CROSS_SPLIT", LEAK, HIGH, "Exact duplicates across splits",
   "Identical samples appear in both the training split and an evaluation split, inflating eval metrics.",
   "Remove the duplicated samples from the evaluation split (or re-split by content hash).")
_r("CONFLICTING_LABEL_DUP", LEAK, CRIT, "Identical samples with conflicting labels",
   "The same content appears with different labels, which is label noise the model cannot learn.",
   "Review the conflicting samples, keep the correct label, and drop the rest.")
_r("REPEATED_SHORT_TEXT", LEAK, INFO, "Repeated short texts",
   "Very short texts (e.g. 'yes', 'ok', template answers) repeat across samples/splits; usually benign.",
   "No action needed unless these short texts are meant to be unique samples.")
_r("NEAR_DUP_IMAGE_CROSS_SPLIT", LEAK, HIGH, "Near-duplicate images across splits",
   "Resized, re-encoded or lightly edited copies of training images appear in an evaluation split.",
   "Remove the near-duplicates from the evaluation split, or re-split by perceptual-hash cluster.")
_r("NEAR_DUP_TEXT_CROSS_SPLIT", LEAK, HIGH, "Near-duplicate texts across splits",
   "Slightly edited copies of training texts (high shingle overlap) appear in an evaluation split.",
   "Remove the near-duplicates from the evaluation split, or re-split by MinHash cluster.")
_r("TABULAR_ROW_DUP_CROSS_SPLIT", LEAK, HIGH, "Duplicated records across splits",
   "Rows with identical (normalized) feature values, ignoring id columns, appear in train and eval splits.",
   "Drop the duplicated records from the evaluation split or split by a stable record key.")
_r("NEAR_DUP_HOT_BUCKET", LEAK, INFO, "Very common perceptual hashes skipped",
   "Some perceptual-hash buckets were extremely common (e.g. blank images) and were skipped for speed.",
   "Inspect blank/constant images; they are usually placeholders.")
_r("TEMPORAL_OVERLAP", LEAK, HIGH, "Temporal leakage across splits",
   "Evaluation samples are timestamped inside or before the training window, so the model sees the future.",
   "Split chronologically: every eval timestamp should be after the last training timestamp.")
_r("TEMPORAL_WINDOW_OVERLAP", LEAK, HIGH, "Overlapping time windows across splits",
   "Evaluation time windows overlap training windows (common with sliding-window datasets).",
   "Add a gap (embargo) between train and eval windows so no time range is shared.")
_r("GROUP_OVERLAP", LEAK, HIGH, "Group / entity leakage across splits",
   "The same entity (user, patient, document, device, source) appears in both train and eval splits.",
   "Split by group (e.g. GroupShuffleSplit / GroupKFold) so each entity lives in exactly one split.")

# ---- distribution ----------------------------------------------------------------------------
_r("CLASS_IMBALANCE", DIST, WARN, "Severe class imbalance",
   "The most common class vastly outnumbers the rarest class.",
   "Use stratified splits, class weights or resampling, and report per-class / balanced metrics.")
_r("UNSEEN_EVAL_LABEL", DIST, HIGH, "Labels present only in evaluation splits",
   "Evaluation splits contain classes that never appear in training.",
   "Fix the split (stratify by label) or remove the classes the model cannot have learned.")
_r("MISSING_EVAL_LABEL", DIST, WARN, "Training classes missing from evaluation",
   "Some training classes never appear in an evaluation split, so they are never measured.",
   "Stratify the split by label so every class is evaluated.")
_r("LABEL_SHIFT", DIST, WARN, "Label distribution shift between splits",
   "The label distribution of an evaluation split differs strongly from training.",
   "Stratify by label, or confirm the shift is intended (and report per-class metrics).")
_r("SPURIOUS_SHORTCUT", DIST, HIGH, "Spurious metadata shortcut",
   "A non-semantic attribute (resolution, color mode, file type, length, filename pattern) almost "
   "perfectly predicts the label, so a model can learn the shortcut instead of the content.",
   "Normalize the attribute across classes (resize, convert mode, re-encode) or rebalance its values.")

# ---- pipeline code (static) -------------------------------------------------------------------
_r("FIT_BEFORE_SPLIT", CODE, HIGH, "Preprocessor fitted before the train/test split",
   "A scaler/encoder/imputer/vectorizer/selector is fitted on the full dataset before it is split, so "
   "statistics of the evaluation rows leak into training.",
   "Split first, then fit on the training split only (or wrap the step in a Pipeline passed to CV).")
_r("TRAIN_EVAL_NORM_DRIFT", CODE, HIGH, "Train and eval preprocessing disagree",
   "The training and evaluation transform pipelines use different normalization, input size, scaling or "
   "colour order, so the model is evaluated on inputs it was not trained on.",
   "Make the deterministic part of both pipelines identical (same Normalize mean/std, final size, ToTensor).")
_r("RANDOM_AUG_IN_EVAL", CODE, HIGH, "Random augmentation in the evaluation pipeline",
   "A stochastic transform runs on evaluation data, making metrics noisy and non-reproducible.",
   "Replace random transforms in eval with deterministic ones (e.g. Resize + CenterCrop).")
_r("EVAL_SHUFFLE_OR_TRAIN_UNSHUFFLED", CODE, WARN, "DataLoader shuffling looks inverted",
   "A training DataLoader does not shuffle (batches follow file order) or an evaluation DataLoader shuffles.",
   "Use shuffle=True (or a sampler) for training and shuffle=False for evaluation.")
_r("UNSEEDED_DATALOADER_WORKERS", CODE, WARN, "Random augmentation in workers without worker seeding",
   "The dataset draws random numbers in worker processes without a worker_init_fn. An RNG object created "
   "with a fixed seed in __init__ is copied into every worker, which then produce identical 'random' "
   "augmentations.",
   "Pass worker_init_fn that reseeds per worker (np.random.seed(torch.initial_seed() % 2**32)) and create "
   "per-sample RNGs inside __getitem__ or from torch.utils.data.get_worker_info().")
_r("DROP_LAST_EVAL_DATA", CODE, HIGH, "Evaluation DataLoader drops its last batch",
   "drop_last=True on an evaluation loader silently skips samples, biasing metrics.",
   "Use drop_last=False for validation/test loaders.")
_r("TARGET_LEAK_FEATURE_COL", CODE, HIGH, "Target column used as a feature",
   "The feature matrix still contains the target (or a column computed after the outcome).",
   "Drop the target and any post-outcome columns from the features before training.")
_r("CODE_PARSE_ERROR", CODE, INFO, "Python file could not be parsed",
   "A file could not be parsed, so it was skipped by the pipeline linter.",
   "Fix the syntax error or exclude the file.")

# ---- loader runtime (probe) --------------------------------------------------------------------
_r("PROBE_LOADER_ERROR", PROBE, CRIT, "DataLoader raised an error",
   "Iterating the loader raised an exception (or timed out), so training would crash or hang.",
   "Fix the error shown in the details; run the loader once outside training to reproduce.")
_r("PROBE_EMPTY_LOADER", PROBE, HIGH, "DataLoader yields no batches",
   "The loader produced zero batches (empty dataset, wrong path, or drop_last with a tiny dataset).",
   "Check the dataset path/filters and batch_size/drop_last settings.")
_r("PROBE_NAN_INF_BATCH", PROBE, CRIT, "NaN/Inf values in batches",
   "Batches contain NaN or Inf values, which poison gradients and metrics.",
   "Find the samples producing NaN/Inf (division by zero std, bad files, log of zero) and fix or drop them.")
_r("PROBE_UNNORMALIZED_INPUT", PROBE, HIGH, "Float inputs still in 0-255 range",
   "Float input tensors range up to 255, so pixel scaling/normalization was skipped.",
   "Scale inputs to [0, 1] (ToTensor / ToDtype(scale=True)) and normalize.")
_r("PROBE_UINT8_INPUT", PROBE, INFO, "uint8 inputs reach the model",
   "Batches are uint8; most models expect float inputs.",
   "Convert to float and scale (e.g. v2.ToDtype(torch.float32, scale=True)) unless the model expects uint8.")
_r("PROBE_DOUBLE_NORMALIZED", PROBE, HIGH, "Evaluation inputs normalized twice",
   "Evaluation inputs look like already-normalized values normalized again (mean shifted and std inflated "
   "exactly as a second Normalize would do).",
   "Remove the duplicated Normalize from the evaluation pipeline.")
_r("PROBE_TRAIN_VAL_RANGE_DRIFT", PROBE, HIGH, "Train and eval input statistics differ",
   "Per-channel mean/std of evaluation inputs differ strongly from training inputs.",
   "Compare the train and eval preprocessing; they should produce the same value range.")
_r("PROBE_SHAPE_INCONSISTENT", PROBE, WARN, "Input shapes vary within a loader",
   "Non-batch input dimensions change between batches.",
   "Resize/crop to a fixed size or pad consistently in collate_fn.")
_r("PROBE_TRAIN_VAL_SHAPE_MISMATCH", PROBE, HIGH, "Train and eval input shapes differ",
   "Training and evaluation batches have different non-batch shapes.",
   "Use the same final input size for training and evaluation.")
_r("PROBE_DTYPE_MISMATCH", PROBE, HIGH, "Train and eval dtypes differ",
   "Inputs or labels have different dtypes in training and evaluation batches.",
   "Make both pipelines produce the same dtypes (e.g. float32 inputs, int64 labels).")
_r("PROBE_LABEL_RANGE", PROBE, WARN, "Suspicious label values",
   "Evaluation labels fall outside the training label set, are negative, or are float where training labels "
   "are integers.",
   "Check the label mapping is shared between splits (same class_to_idx) and label dtypes match.")
_r("PROBE_EVAL_NONDETERMINISTIC", PROBE, HIGH, "Evaluation batches change between passes",
   "Two passes over the evaluation loader produced different batches (shuffling or random transforms).",
   "Use shuffle=False and deterministic transforms for evaluation.")

# ---- loader runtime (profiler, `probe --profile`) ----------------------------------------------
_r("LOADER_WORKER_STARVATION", PROBE, WARN, "Training would wait on the DataLoader",
   "Producing batches takes longer than the (simulated) training step, or is slow with num_workers=0, so the "
   "accelerator would sit idle waiting for data.",
   "Raise num_workers (see the suggested range), make samples cheaper to load, or cache preprocessed data.")
_r("LOADER_IO_BOUND", PROBE, WARN, "DataLoader is I/O-bound",
   "Most of __getitem__ time is spent waiting (disk, network, decompression in other threads), not on CPU.",
   "Copy data to local fast storage, pack small files into shards (WebDataset/Parquet), or use more workers "
   "than CPU cores.")
_r("LOADER_TRANSFORM_BOUND", PROBE, WARN, "DataLoader is transform-bound",
   "Most of the per-sample time is spent in dataset.transform (decoding/augmentation).",
   "Pre-resize images offline, use cheaper/fused transforms (v2 on tensors), or move augmentation to the GPU.")
_r("LOADER_COLLATE_OVERHEAD", PROBE, WARN, "collate_fn is expensive",
   "Collating a batch takes a large share of data-loading time.",
   "Return arrays/tensors from __getitem__ (not Python lists/dicts of scalars), pre-pad, or vectorise collate_fn.")
_r("LOADER_BATCH_SPIKES", PROBE, WARN, "Batch latency spikes",
   "Some batches take far longer than the median (slow files, cache misses, GC pauses), stalling training.",
   "Increase prefetch_factor, find the slow samples (huge files, remote reads), and keep workers persistent.")
_r("LOADER_WORKER_MEMORY_GROWTH", PROBE, WARN, "DataLoader worker memory grows",
   "Worker RSS grows steadily while serving samples: a cache in the dataset, or copy-on-access of Python "
   "objects (refcount writes un-share forked pages).",
   "Store metadata in numpy/Arrow arrays instead of Python lists of objects, and avoid unbounded caches in "
   "the dataset.")
_r("LOADER_SLOW_STARTUP", PROBE, WARN, "Slow DataLoader start-up",
   "The first batch takes much longer than the following ones; workers are re-created every epoch.",
   "Use persistent_workers=True, and move expensive setup out of worker_init_fn/__init__ where possible.")
_r("LOADER_PROFILE_SUMMARY", PROBE, INFO, "DataLoader profile",
   "Throughput, timing breakdown and suggested settings measured by `probe --profile`.",
   "Apply the suggested settings and re-profile; use --sweep-workers to measure worker counts directly.")

# ---- remote coverage -------------------------------------------------------------------------
_r("REMOTE_BOUNDED_SCAN", REM, INFO, "Remote scan was bounded",
   "Only part of the remote dataset was scanned; ratios are estimates from the sampled portion.",
   "Re-run with --full-stream (or larger --max-samples/--max-download-mb) for exact results.")
# ---- semantic (Phase 4, opt-in) ----------------------------------------------------------------
_r("SEMANTIC_DUP_CROSS_SPLIT", LEAK, HIGH, "Semantic duplicates across splits",
   "Evaluation samples are near-identical in embedding space to training samples (paraphrases, heavy crops, "
   "re-renders) although no byte or perceptual hash matched.",
   "Review the pairs; drop the evaluation copies or re-split by embedding cluster so variants stay together.")
_r("EMBEDDING_OUTLIER", DIST, INFO, "Embedding outliers",
   "Samples are far from every training neighbour in embedding space (off-domain, corrupt or mislabeled "
   "content).", "Inspect the listed samples; remove junk or add similar training data if they are legitimate.")
_r("CLUSTER_SHIFT", DIST, WARN, "Evaluation cluster missing from training",
   "A region of embedding space is heavily over-represented in an evaluation split relative to train "
   "(or absent from train), so evaluation measures a different population.",
   "Re-split with stratification over clusters, or collect training data for the under-covered region.")
_r("COVARIATE_SHIFT", DIST, WARN, "Covariate shift between splits",
   "A classifier separates training from evaluation samples well above chance (out-of-fold ROC AUC), so "
   "their input distributions differ.",
   "If unintended, re-split randomly or by the intended unit; if intended (time/domain split), document it.")
_r("SUSPECTED_LABEL_ERROR", DIST, WARN, "Suspected label errors",
   "Out-of-fold predictions from kNN and linear probes confidently disagree with the given label "
   "(confident learning). The ranked list is in details and label_suspects.csv.",
   "Review the top suspects first; fix or drop confirmed errors and re-audit.")
_r("SEMANTIC_SKIPPED", DIST, INFO, "Semantic analysis skipped or partial",
   "An embedding analysis could not run (too few samples, a single split, or embeddings missing for most "
   "samples).", "Provide more samples, an evaluation split, or embeddings keyed by the report's sample ids.")
_r("REMOTE_SAMPLING_SKEW", REM, WARN, "Bounded remote sample looks skewed",
   "The bounded remote scan saw suspiciously few classes/splits or long same-label runs (typical of "
   "sorted archives), so findings may not represent the full dataset.",
   "Re-run with --remote-files to target specific files, a larger --max-samples, or --full-stream.")
_r("REMOTE_RANGE_UNSUPPORTED", REM, INFO, "Remote host does not support Range requests",
   "The host ignored HTTP Range requests, so files were streamed sequentially or staged.",
   "Prefer a host/mirror that supports Range requests for faster, smaller partial reads.")
_r("UPSTREAM_DRIFT", REM, WARN, "Upstream data changed since the last audit",
   "The remote source's files (ETag / content id / size) or the content hashes of re-scanned samples differ "
   "from the previous audit recorded in the fingerprint cache: the data behind the same URL changed.",
   "Pin an immutable revision (Hugging Face `@<commit>`, versioned object URLs) and review the change with "
   "`datagate ci-diff` before re-baselining.")


def spec(code: str) -> RuleSpec:
    try:
        return RULES[code]
    except KeyError as exc:  # pragma: no cover - programming error
        raise KeyError(f"unregistered rule code {code}") from exc
