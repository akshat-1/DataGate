"""Infer splits, labels, modality and column roles from file paths and schemas."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import PurePosixPath

import pyarrow as pa
import pyarrow.compute as pc

from datagate.config.schema import DatasetConfig
from datagate.connectors.filetree import Entry
from datagate.core.errors import DatasetLayoutError
from datagate.core.records import ColumnRoles, Modality

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp", ".tif", ".tiff"}
TEXT_EXT = {".txt"}
TABULAR_SUFFIXES: dict[str, str] = {
    ".csv": "csv", ".tsv": "tsv", ".parquet": "parquet", ".pq": "parquet", ".jsonl": "jsonl",
    ".ndjson": "jsonl", ".arrow": "arrow", ".feather": "arrow",
}
COMPRESSED = {".gz": "gzip", ".bz2": "bz2", ".xz": "xz", ".zst": "zstd"}
ARCHIVE_SUFFIXES = (".zip", ".tar", ".tar.gz", ".tgz", ".tar.bz2", ".tbz2", ".tar.xz", ".txz")

SPLIT_TOKENS = {
    "train": "train", "training": "train", "trn": "train",
    "val": "val", "valid": "val", "validation": "val", "dev": "val", "eval": "val",
    "test": "test", "testing": "test", "tst": "test", "holdout": "test",
}
SPLIT_ORDER = {"train": 0, "val": 1, "test": 2}
GENERIC_DIRS = {"images", "image", "imgs", "img", "data", "files", "pictures", "photos", "samples", "jpg",
                "png", "raw", "dataset", "datasets", "texts", "text", "docs", "documents"}
_TOKEN_SPLIT = re.compile(r"[/_\-. ]+")

LABEL_NAMES = ("label", "labels", "target", "class", "y", "category", "sentiment", "class_label", "outcome")
TEXT_NAMES = ("text", "sentence", "content", "review", "prompt", "document", "body", "question", "utterance",
              "context", "passage")
ID_NAMES = ("id", "uuid", "index", "idx", "sample_id", "row_id", "image_id", "guid")
GROUP_NAMES = ("user_id", "patient_id", "subject_id", "customer_id", "doc_id", "document_id", "device_id",
               "vessel_id", "video_id", "session_id", "source_id", "author_id", "speaker_id")
TIME_NAMES = ("timestamp", "date", "time", "datetime", "ds", "created_at", "event_time", "event_date")
SPLIT_COLUMN_NAMES = ("split", "fold", "set", "subset", "partition")


def file_format(path: str) -> str | None:
    """Return 'csv'/'tsv'/'jsonl'/'parquet'/'arrow' (+ '.gz' etc), 'image', 'text', 'zip', 'tar' or None."""
    name = PurePosixPath(path).name.lower()
    if name.endswith(".zip"):
        return "zip"
    if name.endswith(ARCHIVE_SUFFIXES):
        return "tar"
    suffix = PurePosixPath(name).suffix
    comp = COMPRESSED.get(suffix)
    if comp:
        inner = PurePosixPath(name[: -len(suffix)]).suffix
        base = TABULAR_SUFFIXES.get(inner)
        return f"{base}.{suffix[1:]}" if base in ("csv", "tsv", "jsonl") else None
    if suffix in TABULAR_SUFFIXES:
        return TABULAR_SUFFIXES[suffix]
    if suffix in IMAGE_EXT:
        return "image"
    if suffix in TEXT_EXT:
        return "text"
    return None


def canonical_split(name: str) -> str:
    return SPLIT_TOKENS.get(name.lower(), name)


def split_from_path(path: str) -> str | None:
    """Split named by a path. Directories win over file names (`val/cat/copy_of_train.png` is val):
    an exact split directory first, then split tokens in directory names, then tokens in the file name."""
    parts = PurePosixPath(path).parts
    dirs, name = parts[:-1], parts[-1] if parts else ""
    for seg in reversed(dirs):
        if seg.lower() in SPLIT_TOKENS:
            return SPLIT_TOKENS[seg.lower()]
    for seg in (*reversed(dirs), name):
        for token in _TOKEN_SPLIT.split(seg.lower()):
            if token in SPLIT_TOKENS:
                return SPLIT_TOKENS[token]
    return None


def label_from_path(path: str) -> str | None:
    parent = PurePosixPath(path).parent
    if str(parent) in ("", "."):
        return None
    name = parent.name
    if _names_split(name) or name.lower() in GENERIC_DIRS:  # a folder that names the split is not a class
        return None
    return name


def _names_split(seg: str) -> bool:
    low = seg.lower()
    return low in SPLIT_TOKENS or any(t in SPLIT_TOKENS for t in _TOKEN_SPLIT.split(low))


CLASS_LAYOUT_MIN_SHARE = 0.8


def folder_labels(paths: list[str], prefixes: dict[str, str] | None = None) -> tuple[dict[str, str | None], str | None]:
    """Class labels from `[<split dir>/]<class>/<file>` layouts, or none at all with the reason.

    The anchor is the deepest directory that names the split (or a configured split prefix, or the
    directories every file shares). A folder that names the split is never also the class. If most
    files do not sit exactly one folder below their anchor (plots scattered through a code repo,
    say), the folder names are not classes and no labels are inferred.
    """
    prefixes = prefixes or {}
    split_dirs: list[tuple[str, ...]] = [PurePosixPath(p).parts[:-1] for p in paths]
    common: tuple[str, ...] = ()
    if split_dirs:
        first = split_dirs[0]
        n = min(len(d) for d in split_dirs)
        k = 0
        while k < n and all(d[k] == first[k] for d in split_dirs):
            k += 1
        common = first[:k]
    labels: dict[str, str | None] = {}
    nested = one_level = 0
    for path, dirs in zip(paths, split_dirs, strict=True):
        if path in prefixes:
            start = len(PurePosixPath(prefixes[path]).parts) if prefixes[path] else 0
        else:
            start = len(common)
            for i in range(len(dirs) - 1, len(common) - 1, -1):
                if _names_split(dirs[i]):
                    start = i + 1
                    break
        rest = dirs[start:]
        if rest:
            nested += 1
            if len(rest) == 1:
                one_level += 1
        labels[path] = label_from_path(path) if len(rest) == 1 else None
    if nested and one_level / nested < CLASS_LAYOUT_MIN_SHARE:
        return dict.fromkeys(paths), (f"no class labels inferred: only {one_level} of {nested} files in "
                                      f"sub-folders sit in a <class>/<file> layout (pass --manifest for labels)")
    named = [v for v in labels.values() if v]
    if named and (len(set(named)) < 2 or len(named) < 0.5 * len(paths)):
        return dict.fromkeys(paths), (f"no class labels inferred: folder names give {len(set(named))} class(es) "
                                      f"for {len(named)} of {len(paths)} files (pass --manifest for labels)")
    return labels, None


def order_splits(splits: list[str]) -> list[str]:
    return sorted(set(splits), key=lambda s: (SPLIT_ORDER.get(s, 3), s))


def is_eval_split(split: str) -> bool:
    return split != "train"


@dataclass
class FileTask:
    path: str
    fmt: str
    split: str | None
    size: int | None


@dataclass
class SampleFileTask:
    path: str
    split: str
    label: str | None
    size: int | None
    kind: str  # image | text


@dataclass
class DatasetPlan:
    kind: str  # tabular | image | text_files | hf_arrow | archive
    file_tasks: list[FileTask] = field(default_factory=list)
    sample_tasks: list[SampleFileTask] = field(default_factory=list)
    archives: list[FileTask] = field(default_factory=list)
    inferences: list[str] = field(default_factory=list)
    problem_entries: list[Entry] = field(default_factory=list)
    zero_byte: list[Entry] = field(default_factory=list)

    @property
    def splits(self) -> list[str]:
        names = [t.split for t in self.file_tasks if t.split] + [t.split for t in self.sample_tasks]
        return order_splits(names)


def plan_layout(entries: list[Entry], ds: DatasetConfig, default_split: str = "train") -> DatasetPlan:
    plan = _plan_layout(entries, ds, default_split)
    unsupported = Counter(PurePosixPath(e.path).suffix.lower() or "(no extension)"
                          for e in entries if e.status == "ok" and not file_format(e.path))
    if unsupported:
        plan.inferences.append("skipped files in formats DataGate does not read: "
                               + ", ".join(f"{ext} ({n})" for ext, n in unsupported.most_common(5))
                               + (", ..." if len(unsupported) > 5 else ""))
    return plan


def _plan_layout(entries: list[Entry], ds: DatasetConfig, default_split: str = "train") -> DatasetPlan:
    problems = [e for e in entries if e.status != "ok"]
    ok = [e for e in entries if e.status == "ok"]
    forced: dict[str, str] = {}
    forced_prefix: dict[str, str] = {}
    if ds.splits:
        for split, prefix in ds.splits.items():
            pref = prefix.strip("/").replace("\\", "/")
            for e in ok:
                if e.path == pref or e.path.startswith(pref + "/"):
                    forced[e.path] = split
                    forced_prefix[e.path] = pref if e.path != pref else str(PurePosixPath(pref).parent).strip(".")
        ok = [e for e in ok if e.path in forced]
        if not ok:
            raise DatasetLayoutError("none of the configured dataset.splits paths matched any file",
                                     hint=f"configured: {ds.splits}")

    def split_of(path: str) -> str | None:
        return forced.get(path) or split_from_path(path)

    by_fmt: dict[str, list[Entry]] = defaultdict(list)
    for e in ok:
        fmt = file_format(e.path)
        if fmt:
            by_fmt[fmt].append(e)

    # local Hugging Face `save_to_disk` directories
    names = {PurePosixPath(e.path).name for e in ok}
    if "dataset_dict.json" in names or ("dataset_info.json" in names and by_fmt.get("arrow")):
        plan = DatasetPlan(kind="hf_arrow", problem_entries=problems)
        for e in by_fmt.get("arrow", []):
            parent = PurePosixPath(e.path).parent
            arrow_split = forced.get(e.path) or (canonical_split(parent.name) if str(parent) not in ("", ".")
                                                 else default_split)
            plan.file_tasks.append(FileTask(e.path, "arrow", arrow_split, e.size))
        plan.inferences.append("layout: Hugging Face Arrow directory (save_to_disk)")
        return _drop_zero(plan)

    images = by_fmt.get("image", [])
    texts = by_fmt.get("text", [])
    tabular = [e for f, es in by_fmt.items() if f.split(".")[0] in ("csv", "tsv", "jsonl", "parquet", "arrow")
               for e in es]
    archives = by_fmt.get("zip", []) + by_fmt.get("tar", [])

    if images and len(images) >= len(tabular):
        plan = DatasetPlan(kind="image", problem_entries=problems)
        labels, why = folder_labels([e.path for e in images], forced_prefix)
        for e in images:
            plan.sample_tasks.append(SampleFileTask(e.path, split_of(e.path) or default_split, labels[e.path],
                                                    e.size, "image"))
        n_labels = len({t.label for t in plan.sample_tasks if t.label})
        plan.inferences.append(f"layout: image folder, {len(images)} images, {n_labels} class folders")
        if why:
            plan.inferences.append(why)
        if tabular:
            plan.inferences.append(f"ignored {len(tabular)} tabular file(s) next to images "
                                   "(pass --manifest to use one as labels)")
        _note_splits(plan, [t.split for t in plan.sample_tasks], forced)
        return _drop_zero(plan)

    if tabular:
        plan = DatasetPlan(kind="tabular", problem_entries=problems)
        tagged = [(e, split_of(e.path)) for e in tabular]
        has_tags = any(s for _, s in tagged)
        for e, file_split in tagged:
            fmt = file_format(e.path) or "csv"
            if has_tags and not file_split:
                plan.inferences.append(f"ignored {e.path} (no split token in its name while other files have one)")
                continue
            plan.file_tasks.append(FileTask(e.path, fmt, file_split, e.size))
        if not has_tags:
            plan.inferences.append("no split names in file paths: using a split column if present, else "
                                   "treating all rows as split 'train'")
        else:
            _note_splits(plan, [t.split for t in plan.file_tasks if t.split], forced)
        return _drop_zero(plan)

    if texts:
        plan = DatasetPlan(kind="text_files", problem_entries=problems)
        labels, why = folder_labels([e.path for e in texts], forced_prefix)
        for e in texts:
            plan.sample_tasks.append(SampleFileTask(e.path, split_of(e.path) or default_split, labels[e.path],
                                                    e.size, "text"))
        plan.inferences.append(f"layout: text-file folder, {len(texts)} files")
        if why:
            plan.inferences.append(why)
        _note_splits(plan, [t.split for t in plan.sample_tasks], forced)
        return _drop_zero(plan)

    if archives:
        plan = DatasetPlan(kind="archive", problem_entries=problems)
        plan.archives = [FileTask(e.path, file_format(e.path) or "zip", split_of(e.path), e.size) for e in archives]
        return plan

    if problems and not ok:
        plan = DatasetPlan(kind="tabular", problem_entries=problems)
        plan.inferences.append("no readable files")
        return plan
    raise DatasetLayoutError(
        "no supported data files found (CSV/TSV/JSONL/Parquet/Arrow, images, .txt or archives)",
        hint="point DataGate at the dataset folder or file, or configure dataset.splits in .datagate.yaml",
    )


def _note_splits(plan: DatasetPlan, splits: list[str], forced: dict[str, str]) -> None:
    found = order_splits([s for s in splits if s])
    source = "dataset.splits config" if forced else "path names"
    plan.inferences.append(f"splits from {source}: {', '.join(found) or 'none'}")


def _drop_zero(plan: DatasetPlan) -> DatasetPlan:
    zero_paths = set()
    for t in plan.file_tasks:
        if t.size == 0:
            plan.zero_byte.append(Entry(t.path, 0))
            zero_paths.add(t.path)
    for s in plan.sample_tasks:
        if s.size == 0:
            plan.zero_byte.append(Entry(s.path, 0))
            zero_paths.add(s.path)
    plan.file_tasks = [t for t in plan.file_tasks if t.path not in zero_paths]
    plan.sample_tasks = [t for t in plan.sample_tasks if t.path not in zero_paths]
    return plan


# ---- column roles ----------------------------------------------------------------------------
def _find(names: dict[str, str], candidates: tuple[str, ...]) -> str | None:
    for cand in candidates:
        if cand in names:
            return names[cand]
    return None


def _ftype(table: pa.Table, name: str) -> pa.DataType:
    for f in table.schema:
        if f.name == name:
            return f.type
    raise KeyError(name)


def _fcol(table: pa.Table, name: str) -> pa.ChunkedArray:
    return table.column(table.column_names.index(name))


def infer_roles(table: pa.Table, ds: DatasetConfig) -> tuple[ColumnRoles, Modality, list[str]]:
    """Infer column roles from a first batch. Explicit config always wins."""
    notes: list[str] = []
    cols = table.column_names
    lower = {c.lower(): c for c in cols}
    roles = ColumnRoles()

    def pick(explicit: str | None, cands: tuple[str, ...], role: str, check=None) -> str | None:
        if explicit:
            if explicit not in cols:
                raise DatasetLayoutError(f"configured {role} column '{explicit}' not found",
                                         hint=f"available columns: {cols}")
            return explicit
        found = _find(lower, cands)
        if found and (check is None or check(found)):
            notes.append(f"{role} column inferred as '{found}' (name match)")
            return found
        return None

    def unique_per_row(col: str) -> bool:
        arr = _fcol(table, col)
        return table.num_rows > 0 and pc.count_distinct(arr).as_py() == table.num_rows

    def repeated(col: str) -> bool:
        arr = _fcol(table, col)
        return table.num_rows > 1 and pc.count_distinct(arr).as_py() < table.num_rows

    roles.split = pick(ds.split_column, SPLIT_COLUMN_NAMES, "split",
                       lambda c: pc.count_distinct(_fcol(table, c)).as_py() <= 10)
    roles.label = pick(ds.label_column, LABEL_NAMES, "label")
    roles.id = pick(ds.id_column, ID_NAMES, "id", unique_per_row)
    if roles.id is None and not ds.id_column:
        for c in cols:
            if c.lower().endswith("_id") and c not in GROUP_NAMES and unique_per_row(c):
                roles.id = c
                notes.append(f"id column inferred as '{c}' (unique *_id)")
                break
    roles.group = pick(ds.group_column, GROUP_NAMES, "group", repeated)
    roles.timestamp = ds.timestamp_column
    if roles.timestamp and roles.timestamp not in cols:
        raise DatasetLayoutError(f"configured timestamp column '{roles.timestamp}' not found")
    if not roles.timestamp:
        for c in cols:
            t = _ftype(table, c)
            if pa.types.is_timestamp(t) or pa.types.is_date(t):
                roles.timestamp = c
                notes.append(f"timestamp column inferred as '{c}' (temporal dtype)")
                break
        else:
            found = _find(lower, TIME_NAMES)
            if found:
                roles.timestamp = found
                notes.append(f"timestamp column inferred as '{found}' (name match)")

    # image payload column (e.g. Hugging Face image parquet: struct<bytes, path>)
    if ds.image_column:
        if ds.image_column not in cols:
            raise DatasetLayoutError(f"configured image column '{ds.image_column}' not found")
        roles.image = ds.image_column
    else:
        for c in cols:
            t = _ftype(table, c)
            if pa.types.is_struct(t) and t.get_field_index("bytes") >= 0:
                roles.image = c
                notes.append(f"image column inferred as '{c}' (struct with bytes)")
                break
    if roles.image:
        return roles, Modality.IMAGE, notes

    roles.text = pick(ds.text_column, TEXT_NAMES, "text",
                      lambda c: pa.types.is_string(_ftype(table, c))
                      or pa.types.is_large_string(_ftype(table, c)))
    if roles.text is None and not ds.text_column:
        best, best_len = None, 0.0
        for c in cols:
            t = _ftype(table, c)
            if c in roles.non_feature() or not (pa.types.is_string(t) or pa.types.is_large_string(t)):
                continue
            arr = _fcol(table, c).drop_null()
            if len(arr) == 0:
                continue
            mean_len = pc.mean(pc.utf8_length(arr)).as_py() or 0.0
            uniq = pc.count_distinct(arr).as_py() / len(arr)
            if mean_len >= 50 and uniq >= 0.5 and mean_len > best_len:
                best, best_len = c, mean_len
        if best:
            roles.text = best
            notes.append(f"text column inferred as '{best}' (long, mostly-unique strings)")
    if roles.text:
        return roles, Modality.TEXT, notes
    modality = Modality.TIMESERIES if roles.timestamp and roles.group else Modality.TABULAR
    return roles, modality, notes
