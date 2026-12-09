"""Tree-based dataset adapter: layout plan -> split-aware streaming SampleChunks.

Works identically over LocalTree, ZipTree (local or remote) and RemoteTree, so local and remote
datasets flow through the same detectors.
"""

from __future__ import annotations

import logging
import tarfile
from collections import defaultdict
from collections.abc import Iterator
from functools import partial
from pathlib import Path, PurePosixPath
from typing import IO, Any

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from datagate.config.loader import ResolvedConfig
from datagate.connectors.filetree import (
    FileTree,
    LocalTree,
    TarIndexTooLarge,
    TarIndexTree,
    TreeInfo,
    ZipTree,
    unsafe_member,
)
from datagate.connectors.layout import (
    DatasetPlan,
    FileTask,
    SampleFileTask,
    canonical_split,
    file_format,
    infer_roles,
    label_from_path,
    order_splits,
    plan_layout,
    split_from_path,
)
from datagate.connectors.readers import (
    decode_text,
    iter_arrow,
    iter_csv,
    iter_jsonl,
    iter_parquet,
    parquet_summary,
    plan_row_groups,
)
from datagate.connectors.remote.budget import Budget, MeteredReader, Staging
from datagate.core.determinism import h64, hex_id
from datagate.core.errors import BudgetExhausted, MemberTooLarge, RemoteAccessError
from datagate.core.models import DatasetManifest, ManifestFile
from datagate.core.records import ColumnRoles, EventSink, Modality, PayloadRef, SampleChunk

log = logging.getLogger("datagate.dataset")
IMAGE_CHUNK = 256


class _Stop(Exception):
    pass


class TreeDatasetAdapter:
    def __init__(self, tree: FileTree, cfg: ResolvedConfig, budget: Budget, events: EventSink,
                 staging: Staging, *, split_filter: list[str] | None = None, id_prefix: str = "",
                 default_split: str = "train") -> None:
        self.tree = tree
        self.default_split = default_split
        self.cfg = cfg
        self.budget = budget
        self.events = events
        self.staging = staging
        self.split_filter = [canonical_split(s) for s in split_filter] if split_filter else None
        self.id_prefix = id_prefix
        self.chunk_size = cfg.raw.chunk_size
        self.complete = True
        self.inferences: list[str] = []
        self.roles: ColumnRoles | None = None
        self.modality: Modality | None = None
        self.files_total = 0
        self.files_scanned = 0
        self._plan: DatasetPlan | None = None
        self._role_cache: dict[tuple[str, ...], tuple[ColumnRoles, Modality]] = {}
        self._parquet_files: dict[str, Any] = {}
        self._rg_plan: dict[str, list[int]] | None = None
        self._rg_known: set[str] = set()

    @property
    def info(self) -> TreeInfo:
        return self.tree.info

    def close(self) -> None:
        for pf in self._parquet_files.values():
            closer = getattr(pf, "close", None)
            if closer is not None:
                closer()
        self._parquet_files.clear()
        self.tree.close()

    # -- planning -----------------------------------------------------------------------------
    def plan(self) -> DatasetPlan:
        if self._plan is not None:
            return self._plan
        plan = plan_layout(self.tree.walk(), self.cfg.raw.dataset, self.default_split)
        for e in plan.problem_entries:
            self.events.emit("UNREADABLE_PATH", self._sid(e.path), e.error or e.status)
        for e in plan.zero_byte:
            self.events.emit("ZERO_BYTE_FILE", self._sid(e.path), "file is empty",
                             split=split_from_path(e.path), sample_id=self._sid(e.path))
        if self.split_filter:
            keep = set(self.split_filter)
            plan.sample_tasks = [t for t in plan.sample_tasks if t.split in keep]
            plan.file_tasks = [t for t in plan.file_tasks if t.split is None or t.split in keep]
        self.inferences.extend(plan.inferences)
        self.files_total = len(plan.file_tasks) + len(plan.sample_tasks) + len(plan.archives)
        self._plan = plan
        return plan

    def describe(self, read_footers: bool = True) -> DatasetManifest:
        plan = self.plan()
        files: list[ManifestFile] = []
        for t in plan.file_tasks:
            mf = ManifestFile(path=t.path, size=t.size, format=t.fmt, split=t.split)
            if read_footers and t.fmt == "parquet":
                try:
                    src = self.tree.open_seekable(t.path)
                    mf.rows, mf.row_groups, mf.columns = parquet_summary(src)
                except (OSError, pa.ArrowException, RemoteAccessError, BudgetExhausted) as exc:
                    self.inferences.append(f"could not read Parquet footer of {t.path}: {exc}")
            files.append(mf)
        for a in plan.archives:
            files.append(ManifestFile(path=a.path, size=a.size, format=a.fmt, split=a.split))
        per_split: dict[str, int] = defaultdict(int)
        for s in plan.sample_tasks:
            per_split[s.split] += 1
        for split, n in sorted(per_split.items()):
            files.append(ManifestFile(path=f"<{n} {plan.kind} files>", size=sum(
                t.size or 0 for t in plan.sample_tasks if t.split == split), format=plan.kind, split=split, rows=n))
        sizes = [f.size for f in files if f.size is not None]
        rows = [f.rows for f in files if f.rows is not None]
        return DatasetManifest(
            provider=self.info.provider,
            root=self.info.display,
            files=files,
            splits=plan.splits,
            total_bytes=sum(sizes) if sizes else None,
            total_rows=sum(rows) if rows else None,
            image_files=sum(1 for s in plan.sample_tasks if s.kind == "image"),
            inferences=list(self.inferences),
        )

    # -- iteration ----------------------------------------------------------------------------
    def iter_chunks(self) -> Iterator[SampleChunk]:
        plan = self.plan()
        try:
            if plan.kind in ("image", "text_files"):
                yield from self._sample_file_chunks(plan.sample_tasks)
            elif plan.kind == "archive":
                yield from self._archive_chunks(plan.archives)
            else:
                yield from self._tabular_chunks(plan.file_tasks)
        except _Stop:
            self.complete = False
        except BudgetExhausted:
            self.complete = False

    def _take(self, chunk: SampleChunk) -> SampleChunk | None:
        allowed = self.budget.take_samples(len(chunk))
        if allowed < len(chunk):
            self.complete = False
        if allowed == 0:
            raise _Stop()
        return chunk.head(allowed)

    def _sid(self, path: str) -> str:
        return f"{self.id_prefix}{path}"

    def _quotas(self, splits: list[str]) -> dict[str, int] | None:
        cap = self.budget.samples_left
        if cap is None or len(splits) < 2:
            return None
        base = cap // len(splits)
        quotas = {s: base for s in splits}
        quotas[splits[0]] += cap - base * len(splits)
        return quotas

    # tabular / text-in-table ----------------------------------------------------------------
    def _tabular_chunks(self, tasks: list[FileTask]) -> Iterator[SampleChunk]:
        split_names = order_splits([t.split for t in tasks if t.split])
        quotas = self._quotas(split_names) if all(t.split for t in tasks) else None
        ordered = sorted(tasks, key=lambda t: (split_names.index(t.split) if t.split in split_names else 99, t.path))
        used: dict[str, int] = defaultdict(int)
        self._plan_parquet(ordered, quotas)
        for task in ordered:
            if quotas and task.split and used[task.split] >= quotas[task.split]:
                self.complete = False
                continue
            self.files_scanned += 1
            try:
                for chunk in self._read_table_file(task):
                    if quotas and task.split:
                        room = quotas[task.split] - used[task.split]
                        if room <= 0:
                            self.complete = False
                            break
                        if len(chunk) > room:
                            chunk = chunk.head(room)
                            self.complete = False
                    taken = self._take(chunk)
                    if taken is None:
                        break
                    used[taken.split] += len(taken)
                    yield taken
            except (_Stop, BudgetExhausted):
                raise
            except MemberTooLarge as exc:
                self.events.emit("OVERSIZED_MEMBER", self._sid(task.path), exc.reason)
            except RemoteAccessError:
                raise
            except (OSError, pa.ArrowException, ValueError, EOFError, tarfile.TarError) as exc:
                self.events.emit("UNREADABLE_PATH", self._sid(task.path), f"could not read file: {exc}"[:300])

    def _plan_parquet(self, tasks: list[FileTask], quotas: dict[str, int] | None) -> None:
        """Bounded scans over Parquet: read every footer (a few KB each), then spread the sample quota over evenly
        spaced row groups of all files in a split instead of reading the first file's leading rows."""
        if self.budget.max_samples is None:
            return
        by_split: dict[str | None, list[FileTask]] = defaultdict(list)
        for t in tasks:
            if t.fmt == "parquet":
                by_split[t.split].append(t)
        plan: dict[str, list[int]] = {}
        for split, group in by_split.items():
            quota = quotas[split] if quotas and split in quotas else self.budget.samples_left
            if quota is None:
                continue
            rgs: list[tuple[str, int, int]] = []
            for t in group:
                try:
                    pf = pq.ParquetFile(self.tree.open_seekable(t.path))
                except (OSError, pa.ArrowException, RemoteAccessError, BudgetExhausted) as exc:
                    self.inferences.append(f"could not read Parquet footer of {t.path}: {exc}")
                    continue
                self._parquet_files[t.path] = pf
                md = pf.metadata
                rgs.extend((t.path, i, md.row_group(i).num_rows) for i in range(md.num_row_groups))
            if sum(r for _, _, r in rgs) <= quota:
                continue
            self.complete = False  # some row groups will not be read, even if the picked ones fill the quota exactly
            self._rg_known.update(p for p, _, _ in rgs)
            plan.update(plan_row_groups(rgs, quota))
            files = len({p for p, _, _ in rgs})
            self.inferences.append(
                f"bounded Parquet scan{f' of {split}' if split else ''}: {sum(len(v) for v in plan.values())} of "
                f"{len(rgs)} row groups across {files} file(s), evenly spaced")
        if self._rg_known:
            self._rg_plan = plan

    def _read_table_file(self, task: FileTask) -> Iterator[SampleChunk]:
        fmt = task.fmt
        base = fmt.split(".")[0]
        if base in ("csv", "tsv"):
            local = self.tree.local_path(task.path)
            opener: Any = (lambda: local) if local else partial(self.tree.open, task.path)
            row = 0
            for table in iter_csv(opener, delimiter="\t" if base == "tsv" else ",", fmt=fmt,
                                  chunk_size=self.chunk_size, path=self._sid(task.path), events=self.events,
                                  reopenable=True, member_limit=self.budget.max_member_bytes):
                ids = [f"{self._sid(task.path)}:{row + i + 2}" for i in range(table.num_rows)]  # +2: header, 1-based
                row += table.num_rows
                yield from self._table_to_chunks(table, task, ids)
        elif base == "jsonl":
            src: IO[bytes] | str = self.tree.local_path(task.path) or self.tree.open(task.path)
            for table, lines in iter_jsonl(src, fmt=fmt, chunk_size=self.chunk_size, path=self._sid(task.path),
                                           events=self.events, budget=self.budget):
                ids = [f"{self._sid(task.path)}:{n}" for n in lines]
                yield from self._table_to_chunks(table, task, ids)
        elif base == "parquet":
            pf: Any = self._parquet_files.pop(task.path, None) or self.tree.open_seekable(task.path)
            planned = self._rg_plan.get(task.path) if self._rg_plan is not None else None
            if self._rg_plan is not None and planned is None and task.path in self._rg_known:
                if hasattr(pf, "close"):
                    pf.close()
                return  # bounded scan: no row group of this file was picked
            for start, table in iter_parquet(pf, chunk_size=self.chunk_size, budget=self.budget, path=task.path,
                                             row_groups=planned):
                ids = [f"{self._sid(task.path)}:{start + i}" for i in range(table.num_rows)]
                yield from self._table_to_chunks(table, task, ids)
            if self.budget.exhausted:
                self.complete = False
        elif base == "arrow":
            src = self.tree.open_seekable(task.path)
            row = 0
            for table in iter_arrow(src, chunk_size=self.chunk_size):
                ids = [f"{self._sid(task.path)}:{row + i}" for i in range(table.num_rows)]
                row += table.num_rows
                yield from self._table_to_chunks(table, task, ids)

    def _roles_for(self, table: pa.Table, path: str) -> tuple[ColumnRoles, Modality]:
        key = tuple(table.column_names)
        if key not in self._role_cache:
            roles, modality, notes = infer_roles(table, self.cfg.raw.dataset)
            for n in notes:
                if n not in self.inferences:
                    self.inferences.append(n)
            self._role_cache[key] = (roles, modality)
            if self.roles is None:
                self.roles, self.modality = roles, modality
        return self._role_cache[key]

    def _table_to_chunks(self, table: pa.Table, task: FileTask, ids: list[str]) -> Iterator[SampleChunk]:
        roles, modality = self._roles_for(table, task.path)
        if task.split is not None:
            yield self._make_chunk(table, task.split, task.path, roles, modality, ids)
            return
        if roles.split is None:
            yield self._make_chunk(table, self.default_split, task.path, roles, modality, ids)
            return
        col = pc.cast(table.column(roles.split), pa.string())
        values = [canonical_split(v) if v is not None else "unassigned" for v in col.to_pylist()]
        groups: dict[str, list[int]] = defaultdict(list)
        for i, v in enumerate(values):
            groups[v].append(i)
        for split in order_splits(list(groups)):
            if self.split_filter and split not in self.split_filter:
                continue
            idx = groups[split]
            sub = table.take(pa.array(idx, type=pa.int64()))
            yield self._make_chunk(sub, split, task.path, roles, modality, [ids[i] for i in idx])

    def _make_chunk(self, table: pa.Table, split: str, path: str, roles: ColumnRoles, modality: Modality,
                    ids: list[str]) -> SampleChunk:
        if roles.id:
            ids = [self._sid(str(v)) if v is not None else ids[i]
                   for i, v in enumerate(table.column(table.column_names.index(roles.id)).to_pylist())]

        names = table.column_names

        def col(name: str | None) -> list[Any] | None:
            return table.column(names.index(name)).to_pylist() if name else None

        chunk = SampleChunk(split=split, modality=modality, sample_ids=ids, source_file=self._sid(path),
                            roles=roles, labels=col(roles.label), table=table, group_ids=col(roles.group),
                            timestamps=col(roles.timestamp))
        if modality == Modality.TEXT and roles.text:
            chunk.texts = [None if v is None else str(v) for v in table.column(roles.text).to_pylist()]
        if modality == Modality.IMAGE and roles.image:
            refs = []
            for v in table.column(roles.image).to_pylist():
                data = v.get("bytes") if isinstance(v, dict) else None
                refs.append(PayloadRef(kind="bytes", data=data or b"", size=len(data or b""),
                                       path=(v or {}).get("path") if isinstance(v, dict) else None))
            chunk.images = refs
            chunk.table = table.drop_columns([roles.image])
        return chunk

    # image / text files ---------------------------------------------------------------------
    def _sample_file_chunks(self, tasks: list[SampleFileTask]) -> Iterator[SampleChunk]:
        splits = order_splits([t.split for t in tasks])
        quotas = self._quotas(splits)
        bounded = self.budget.max_samples is not None
        any_label = any(t.label for t in tasks)
        for split in splits:
            split_tasks = [t for t in tasks if t.split == split]
            if bounded:
                split_tasks = _interleave_by_label(split_tasks, self.cfg.raw.seed)
            if quotas and len(split_tasks) > quotas[split]:
                split_tasks = split_tasks[: quotas[split]]
                self.complete = False
            kind = split_tasks[0].kind if split_tasks else "image"
            step = IMAGE_CHUNK if kind == "image" else self.chunk_size
            off = 0
            while off < len(split_tasks):
                left = self.budget.samples_left
                if left is not None and left <= 0:
                    self.complete = False
                    raise _Stop()
                batch = split_tasks[off: off + (step if left is None else min(step, left))]
                off += len(batch)
                prefetch = getattr(self.tree, "prefetch", None)
                if prefetch is not None and self.info.is_remote:
                    prefetch([t.path for t in batch])
                self.files_scanned += len(batch)
                chunk = self._files_chunk(batch, split, kind, any_label)
                taken = self._take(chunk)
                if taken is not None:
                    yield taken

    def _files_chunk(self, batch: list[SampleFileTask], split: str, kind: str, any_label: bool) -> SampleChunk:
        ids = [self._sid(t.path) for t in batch]
        labels = [t.label for t in batch] if any_label else None
        roles = ColumnRoles(label="<folder>" if any_label else None)
        if kind == "image":
            refs = [PayloadRef(kind="file", path=t.path, size=t.size, opener=partial(self.tree.open, t.path))
                    for t in batch]
            return SampleChunk(split=split, modality=Modality.IMAGE, sample_ids=ids, source_file=self.info.display,
                               roles=roles, labels=labels, images=refs)
        texts: list[str | None] = []
        for t in batch:
            try:
                with self.tree.open(t.path) as fh:
                    data = fh.read(int(self.budget.max_member_bytes or 1 << 30) + 1)
                text, issue = decode_text(data)
                if issue:
                    self.events.emit("BAD_TEXT_ENCODING", self._sid(t.path), issue, split, self._sid(t.path))
                texts.append(text)
            except (OSError, MemberTooLarge) as exc:
                self.events.emit("UNREADABLE_PATH", self._sid(t.path), str(exc)[:200], split, self._sid(t.path))
                texts.append(None)
        return SampleChunk(split=split, modality=Modality.TEXT, sample_ids=ids, source_file=self.info.display,
                           roles=roles, labels=labels, texts=texts)

    # archives inside a folder / single archive targets -------------------------------------
    def _archive_chunks(self, archives: list[FileTask]) -> Iterator[SampleChunk]:
        for task in archives:
            self.files_scanned += 1
            if task.fmt == "zip":
                handle = self.tree.open_seekable(task.path)
                fileobj: Any = open(handle, "rb") if isinstance(handle, str) else handle  # noqa: SIM115 - handle outlives this scope; closed by its owner
                try:
                    sub_info = TreeInfo(provider=self.info.provider, display=f"{self.info.display}!{task.path}",
                                        is_remote=self.info.is_remote, access_modes=self.info.access_modes)
                    sub = TreeDatasetAdapter(ZipTree(fileobj, self.budget, sub_info), self.cfg, self.budget,
                                             self.events, self.staging, split_filter=self.split_filter,
                                             id_prefix=f"{self._sid(task.path)}!",
                                             default_split=self._archive_split(task.path))
                    yield from self._delegate(sub)
                finally:
                    fileobj.close()
            else:
                indexed = self._tar_index(task)
                if indexed is not None:
                    yield from self._delegate(indexed)
                    continue
                tar = TarStreamAdapter(partial(self.tree.open, task.path), f"{self._sid(task.path)}!", self.cfg,
                                       self.budget, self.events, self.staging, self.info,
                                       split_filter=self.split_filter, default_split=self._archive_split(task.path))
                yield from self._delegate(tar)

    def _tar_index(self, task: FileTask) -> TreeDatasetAdapter | None:
        """Plain (uncompressed) tar with random access -> indexed tree, so bounded scans can stratify."""
        if not task.path.lower().endswith(".tar"):
            return None
        if self.info.is_remote and not getattr(self.tree, "range_ok", lambda p: False)(task.path):
            return None
        handle = self.tree.open_seekable(task.path)
        fileobj: Any = open(handle, "rb") if isinstance(handle, str) else handle  # noqa: SIM115 - owned by the tree
        sub_info = TreeInfo(provider=self.info.provider, display=f"{self.info.display}!{task.path}",
                            is_remote=self.info.is_remote, access_modes=self.info.access_modes)
        try:
            tree = TarIndexTree(fileobj, self.budget, sub_info)
        except TarIndexTooLarge as exc:
            fileobj.close()
            self.inferences.append(f"{task.path}: tar read as a stream ({exc})")
            return None
        return TreeDatasetAdapter(tree, self.cfg, self.budget, self.events, self.staging,
                                  split_filter=self.split_filter, id_prefix=f"{self._sid(task.path)}!",
                                  default_split=self._archive_split(task.path))

    def _archive_split(self, path: str) -> str:
        """Members without split tokens inherit the archive's own split (`test.zip`) or this adapter's."""
        return split_from_path(path) or self.default_split

    def _delegate(self, sub: Any) -> Iterator[SampleChunk]:
        yield from sub.iter_chunks()
        self.inferences.extend(n for n in sub.inferences if n not in self.inferences)
        if self.roles is None:
            self.roles, self.modality = sub.roles, sub.modality
        if not sub.complete:
            self.complete = False
            raise _Stop()


class TarStreamAdapter:
    """Sequential tar(.gz/.bz2/.xz) reader: images/text processed in-stream, tables spooled to staging."""

    def __init__(self, opener: Any, id_prefix: str, cfg: ResolvedConfig, budget: Budget, events: EventSink,
                 staging: Staging, info: TreeInfo, *, split_filter: list[str] | None = None,
                 default_split: str | None = None) -> None:
        self.opener = opener
        self.default_split = default_split or "train"
        self.id_prefix = id_prefix
        self.cfg = cfg
        self.budget = budget
        self.events = events
        self.staging = staging
        self.info = info
        self.split_filter = [canonical_split(s) for s in split_filter] if split_filter else None
        self.complete = True
        self.inferences: list[str] = ["layout: sequential tar stream (split/class from member paths)"]
        self.roles: ColumnRoles | None = None
        self.modality: Modality | None = None
        self.files_scanned = 0

    def iter_chunks(self) -> Iterator[SampleChunk]:
        buffers: dict[tuple[str, str], list[tuple[str, str | None, bytes]]] = defaultdict(list)
        spool_root = self.staging.open() / f"tar-{hex_id(self.id_prefix)}"
        spooled = 0
        any_label = False
        stream = self.opener()
        try:
            with tarfile.open(fileobj=stream, mode="r|*") as tf:
                for member in tf:
                    if not member.isfile():
                        continue
                    name = member.name
                    sid = f"{self.id_prefix}{name}"
                    if unsafe_member(name):
                        self.events.emit("UNREADABLE_PATH", sid, "unsafe member path (skipped)")
                        continue
                    fmt = file_format(name)
                    if fmt is None or fmt in ("zip", "tar"):
                        continue
                    split = split_from_path(name) or self.default_split
                    if self.split_filter and split not in self.split_filter:
                        continue
                    try:
                        self.budget.check_member(name, member.size)
                    except MemberTooLarge as exc:
                        self.events.emit("OVERSIZED_MEMBER", sid, exc.reason, split, sid)
                        continue
                    if member.size == 0:
                        self.events.emit("ZERO_BYTE_FILE", sid, "file is empty", split, sid)
                        continue
                    fh = tf.extractfile(member)
                    if fh is None:
                        continue
                    self.files_scanned += 1
                    if fmt in ("image", "text"):
                        data = MeteredReader(fh, name, self.budget.max_member_bytes).read()
                        label = label_from_path(name)
                        any_label = any_label or label is not None
                        key = (split, fmt)
                        buffers[key].append((sid, label, data))
                        limit = IMAGE_CHUNK if fmt == "image" else self.cfg.raw.chunk_size
                        if len(buffers[key]) >= limit:
                            yield from self._flush(key, buffers.pop(key), any_label)
                    else:
                        target = spool_root / name
                        target.parent.mkdir(parents=True, exist_ok=True)
                        with open(target, "wb") as out:
                            reader = MeteredReader(fh, name, self.budget.max_member_bytes)
                            while piece := reader.read(1 << 20):
                                out.write(piece)
                        spooled += 1
        except (_Stop, BudgetExhausted):
            self.complete = False
        except (tarfile.TarError, EOFError, OSError, zlib_error()) as exc:
            if self.budget.exhausted:
                self.complete = False
            else:
                self.events.emit("UNREADABLE_PATH", self.id_prefix.rstrip("!"), f"tar stream error: {exc}"[:200])
        finally:
            stream.close()
        try:
            for key in sorted(buffers):
                yield from self._flush(key, buffers[key], any_label)
        except _Stop:
            self.complete = False
            return
        if spooled and self.modality is None and self.complete:
            sub = TreeDatasetAdapter(LocalTree(spool_root), self.cfg, self.budget, self.events, self.staging,
                                     split_filter=self.split_filter, id_prefix=self.id_prefix,
                                     default_split=self.default_split)
            yield from sub.iter_chunks()
            self.inferences.extend(sub.inferences)
            self.roles, self.modality = sub.roles, sub.modality
            self.complete = self.complete and sub.complete

    def _flush(self, key: tuple[str, str], items: list[tuple[str, str | None, bytes]],
               any_label: bool) -> Iterator[SampleChunk]:
        split, fmt = key
        ids = [s for s, _, _ in items]
        labels = [lab for _, lab, _ in items] if any_label else None
        roles = ColumnRoles(label="<folder>" if any_label else None)
        if fmt == "image":
            self.modality = self.modality or Modality.IMAGE
            chunk = SampleChunk(split=split, modality=Modality.IMAGE, sample_ids=ids, source_file=self.info.display,
                                roles=roles, labels=labels,
                                images=[PayloadRef(kind="bytes", data=d, size=len(d), path=s) for s, _, d in items])
        else:
            self.modality = self.modality or Modality.TEXT
            texts: list[str | None] = []
            for sid, _, d in items:
                text, issue = decode_text(d)
                if issue:
                    self.events.emit("BAD_TEXT_ENCODING", sid, issue, split, sid)
                texts.append(text)
            chunk = SampleChunk(split=split, modality=Modality.TEXT, sample_ids=ids, source_file=self.info.display,
                                roles=roles, labels=labels, texts=texts)
        self.roles = self.roles or roles
        allowed = self.budget.take_samples(len(chunk))
        if allowed < len(chunk):
            self.complete = False
        if allowed == 0:
            raise _Stop()
        yield chunk.head(allowed)


def zlib_error() -> type[Exception]:
    import zlib

    return zlib.error


def _interleave_by_label(tasks: list[SampleFileTask], seed: int = 0) -> list[SampleFileTask]:
    """Round-robin across class folders so bounded scans see every class early. Within a class the order is a
    seeded hash of the path, so a bounded sample is not biased towards alphabetically early files."""
    by_label: dict[str, list[SampleFileTask]] = defaultdict(list)
    for t in sorted(tasks, key=lambda t: h64(t.path, seed=seed)):
        by_label[t.label or ""].append(t)
    queues = [by_label[k] for k in sorted(by_label)]
    out: list[SampleFileTask] = []
    i = 0
    while queues:
        nxt = []
        for q in queues:
            if i < len(q):
                out.append(q[i])
                nxt.append(q)
        queues = [q for q in nxt if i + 1 < len(q)]
        i += 1
    return out


def open_local_tree(path: Path) -> FileTree:
    return LocalTree(path)


def archive_name(path: str) -> str:
    return PurePosixPath(path).name
