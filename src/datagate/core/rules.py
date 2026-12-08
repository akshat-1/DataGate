"""Rule registry: the single source of truth for rule metadata (SARIF, README table, overrides)."""

from __future__ import annotations

from dataclasses import dataclass

from datagate.core.models import Category, Severity

INFO, WARN, HIGH = Severity.INFO, Severity.WARN, Severity.HIGH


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

# ---- remote coverage -------------------------------------------------------------------------
_r("REMOTE_BOUNDED_SCAN", REM, INFO, "Remote scan was bounded",
   "Only part of the remote dataset was scanned; ratios are estimates from the sampled portion.",
   "Re-run with --full-stream (or larger --max-samples/--max-download-mb) for exact results.")
_r("REMOTE_RANGE_UNSUPPORTED", REM, INFO, "Remote host does not support Range requests",
   "The host ignored HTTP Range requests, so files were streamed sequentially or staged.",
   "Prefer a host/mirror that supports Range requests for faster, smaller partial reads.")


def spec(code: str) -> RuleSpec:
    try:
        return RULES[code]
    except KeyError as exc:  # pragma: no cover - programming error
        raise KeyError(f"unregistered rule code {code}") from exc
