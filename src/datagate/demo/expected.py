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
    # group-leaking dataset + bundled buggy training repo (static linter) + numpy loaders (live probe)
    "pipeline": {"GROUP_OVERLAP", "TARGET_LEAK_FEATURE_COL", "FIT_BEFORE_SPLIT", "RANDOM_AUG_IN_EVAL",
                 "TRAIN_EVAL_NORM_DRIFT", "EVAL_SHUFFLE_OR_TRAIN_UNSHUFFLED", "DROP_LAST_EVAL_DATA",
                 "PROBE_NAN_INF_BATCH", "PROBE_DOUBLE_NORMALIZED"},
}

# `datagate demo --semantic` (offline: hashing encoder, no model download)
EXPECTED_SEMANTIC: dict[str, set[str]] = {
    "semantic_text": {"SEMANTIC_DUP_CROSS_SPLIT"},
    "semantic_images": {"SEMANTIC_DUP_CROSS_SPLIT"},
    "semantic_shift": {"CLUSTER_SHIFT"},
    "label_noise": {"SUSPECTED_LABEL_ERROR"},
}
