"""Rule codes `datagate demo --check` must catch for each seeded fixture."""

EXPECTED: dict[str, set[str]] = {
    "tabular": {"NAN_INF_VALUES", "CONSTANT_FEATURE", "MISSING_LABEL", "SCHEMA_MISMATCH"},
    "images": {"CORRUPT_IMAGE", "ZERO_BYTE_FILE", "MIXED_IMAGE_MODES", "EXTREME_ASPECT_RATIO"},
    "text": {"BAD_TEXT_ENCODING", "EMPTY_TEXT", "MISSING_LABEL"},
    "image_near": {"NEAR_DUP_IMAGE_CROSS_SPLIT"},
    "text_near": {"NEAR_DUP_TEXT_CROSS_SPLIT", "EXACT_DUP_CROSS_SPLIT", "CONFLICTING_LABEL_DUP"},
    "temporal": {"TEMPORAL_OVERLAP"},
    "group": {"GROUP_OVERLAP"},
    "shortcut": {"SPURIOUS_SHORTCUT"},
}
