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

# ---- remote coverage -------------------------------------------------------------------------
_r("REMOTE_BOUNDED_SCAN", REM, INFO, "Remote scan was bounded",
   "Only part of the remote dataset was scanned; ratios are estimates from the sampled portion.",
   "Re-run with --full-stream (or larger --max-samples/--max-download-mb) for exact results.")
_r("REMOTE_SAMPLING_SKEW", REM, WARN, "Bounded remote sample looks skewed",
   "The bounded remote scan saw suspiciously few classes/splits or long same-label runs (typical of "
   "sorted archives), so findings may not represent the full dataset.",
   "Re-run with --remote-files to target specific files, a larger --max-samples, or --full-stream.")
_r("REMOTE_RANGE_UNSUPPORTED", REM, INFO, "Remote host does not support Range requests",
   "The host ignored HTTP Range requests, so files were streamed sequentially or staged.",
   "Prefer a host/mirror that supports Range requests for faster, smaller partial reads.")


def spec(code: str) -> RuleSpec:
    try:
        return RULES[code]
    except KeyError as exc:  # pragma: no cover - programming error
        raise KeyError(f"unregistered rule code {code}") from exc
