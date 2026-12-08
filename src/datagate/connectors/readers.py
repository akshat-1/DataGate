"""Streaming format readers producing pyarrow tables of bounded size.

Readers never hold a whole file in memory. Remote streams that hit the byte budget are
truncated at the last complete line, so a partial row is never parsed.
"""

from __future__ import annotations

import bz2
import codecs
import io
import json
import logging
import lzma
import re
import zlib
from collections.abc import Callable, Iterator
from typing import IO, Any

import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.parquet as pq
from charset_normalizer import from_bytes

from datagate.connectors.remote.budget import Budget
from datagate.core.errors import BudgetExhausted, MemberTooLarge
from datagate.core.records import EventSink

log = logging.getLogger("datagate.readers")
CSV_NULLS = ["", "NULL", "null", "NA", "N/A", "n/a", "#N/A", "None"]
_CSV_COL_ERR = re.compile(r"In CSV column #(\d+): CSV conversion error to (\w+)")


class SafeLineReader(io.RawIOBase):
    """Delivers only complete lines once the source is cut short (budget hit / truncated gzip)."""

    def __init__(self, raw: IO[bytes]) -> None:
        self._raw = raw
        self._buf = bytearray()
        self._ready = bytearray()
        self.truncated = False
        self._eof = False

    def readable(self) -> bool:
        return True

    def _fill(self) -> None:
        while not self._ready and not self._eof:
            try:
                piece = self._raw.read(256 * 1024)
            except (BudgetExhausted, EOFError):
                self.truncated, self._eof = True, True
                self._buf.clear()  # drop the trailing partial line
                return
            except OSError as exc:  # truncated gzip/bz2/xz payloads surface as OSError
                if "end" in str(exc).lower() or "truncat" in str(exc).lower():
                    self.truncated, self._eof = True, True
                    self._buf.clear()
                    return
                raise
            if not piece:
                self._eof = True
                self._ready += self._buf
                self._buf.clear()
                return
            self._buf += piece
            cut = self._buf.rfind(b"\n")
            if cut >= 0:
                self._ready += self._buf[: cut + 1]
                del self._buf[: cut + 1]

    def readinto(self, b: bytearray | memoryview) -> int:  # type: ignore[override]
        self._fill()
        n = min(len(b), len(self._ready))
        b[:n] = self._ready[:n]
        del self._ready[:n]
        return n

    def close(self) -> None:
        try:
            self._raw.close()
        finally:
            super().close()


class TranscodingReader(io.RawIOBase):
    """Streams any-encoding bytes out as UTF-8 (encoding guessed from the first 64 KiB)."""

    def __init__(self, raw: Any) -> None:
        self._raw = raw
        head = raw.read(65536)
        best = from_bytes(head).best()
        enc = best.encoding if best is not None else "latin-1"
        try:
            self._dec = codecs.getincrementaldecoder(enc)(errors="replace")
        except LookupError:
            self._dec = codecs.getincrementaldecoder("latin-1")(errors="replace")
        self._out = self._dec.decode(head).encode("utf-8")
        self._done = False

    def readable(self) -> bool:
        return True

    def readinto(self, b: bytearray | memoryview) -> int:  # type: ignore[override]
        while not self._out and not self._done:
            piece = self._raw.read(65536)
            if not piece:
                self._out = self._dec.decode(b"", final=True).encode("utf-8")
                self._done = True
            else:
                self._out = self._dec.decode(piece).encode("utf-8")
        n = min(len(b), len(self._out))
        b[:n] = self._out[:n]
        self._out = self._out[n:]
        return n

    def close(self) -> None:
        try:
            self._raw.close()
        finally:
            super().close()


class DecompressStream(io.RawIOBase):
    """Incremental gzip/bz2/xz decoder that keeps every byte decoded before a truncation point
    (GzipFile discards the last block) and caps decompressed output (zip-bomb guard)."""

    def __init__(self, raw: IO[bytes], kind: str, limit: int | None = None, name: str = "stream") -> None:
        self._raw = raw
        self._kind = kind
        self._dec: Any = self._new()
        self._out = b""
        self._done = False
        self.limit = limit
        self.name = name
        self.produced = 0

    def _new(self) -> Any:
        if self._kind == "gzip":
            return zlib.decompressobj(31)
        if self._kind == "bz2":
            return bz2.BZ2Decompressor()
        return lzma.LZMADecompressor()

    def readable(self) -> bool:
        return True

    def readinto(self, b: bytearray | memoryview) -> int:  # type: ignore[override]
        while not self._out:
            if self._done:
                return 0
            chunk = self._raw.read(65536)
            if not chunk:
                self._done = True
                if not self._dec.eof:
                    raise EOFError("compressed stream ended before its end-of-stream marker")
                return 0
            try:
                data = self._dec.decompress(chunk)
                while self._dec.eof and self._dec.unused_data:  # concatenated members
                    rest = self._dec.unused_data
                    if not rest.strip(b"\0"):
                        break
                    self._dec = self._new()
                    data += self._dec.decompress(rest)
            except (zlib.error, OSError, lzma.LZMAError) as exc:
                self._done = True
                raise EOFError(f"corrupt compressed data: {exc}") from exc
            self.produced += len(data)
            if self.limit is not None and self.produced > self.limit:
                raise MemberTooLarge(self.name, f"decompressed past the {self.limit}-byte cap")
            self._out = data
        n = min(len(b), len(self._out))
        b[:n] = self._out[:n]
        self._out = self._out[n:]
        return n

    def close(self) -> None:
        try:
            self._raw.close()
        finally:
            super().close()


def decompress(stream: IO[bytes], fmt: str, limit: int | None = None) -> IO[bytes]:
    for suffix, kind in ((".gz", "gzip"), (".bz2", "bz2"), (".xz", "xz")):
        if fmt.endswith(suffix):
            return DecompressStream(stream, kind, limit)  # type: ignore[return-value]
    return stream


def decode_text(data: bytes) -> tuple[str, str | None]:
    """Decode bytes as UTF-8; on failure guess the encoding. Returns (text, issue or None)."""
    try:
        return data.decode("utf-8"), None
    except UnicodeDecodeError:
        best = from_bytes(data).best()
        enc = best.encoding if best is not None else "latin-1"
        try:
            return data.decode(enc, errors="replace"), f"not valid UTF-8 (looks like {enc})"
        except LookupError:
            return data.decode("latin-1", errors="replace"), "not valid UTF-8 (decoded as latin-1)"


# ---- CSV / TSV -------------------------------------------------------------------------------
def iter_csv(open_source: Callable[[], IO[bytes] | str], *, delimiter: str, fmt: str, chunk_size: int,
             path: str, events: EventSink, reopenable: bool, member_limit: int | None = None) -> Iterator[pa.Table]:
    src = open_source()
    if isinstance(src, str):
        yield from _iter_csv_local(src, open_source, delimiter=delimiter, fmt=fmt, chunk_size=chunk_size,
                                   path=path, events=events)
    else:
        yield from _iter_csv_stream(src, delimiter=delimiter, fmt=fmt, chunk_size=chunk_size, path=path,
                                    events=events, member_limit=member_limit)


def _convert(overrides: dict[str, pa.DataType]) -> pacsv.ConvertOptions:
    return pacsv.ConvertOptions(column_types=overrides, strings_can_be_null=True, null_values=CSV_NULLS)


def _widen(msg: str, names: list[str], overrides: dict[str, pa.DataType]) -> bool:
    m = _CSV_COL_ERR.search(msg)
    if not m or int(m.group(1)) >= len(names):
        return False
    col = names[int(m.group(1))]
    current = overrides.get(col)
    if current is not None and pa.types.is_string(current):
        return False
    overrides[col] = pa.float64() if m.group(2) in ("int64", "int32") and current is None else pa.string()
    return True


def _iter_csv_local(src: str, open_source: Callable[[], IO[bytes] | str], *, delimiter: str, fmt: str,
                    chunk_size: int, path: str, events: EventSink) -> Iterator[pa.Table]:
    """Native pyarrow streaming for local files; type conflicts restart with that column widened."""
    overrides: dict[str, pa.DataType] = {}
    emitted = 0
    transcode = False
    for _attempt in range(25):
        stream: Any = pa.input_stream(src, compression="detect")
        if transcode:
            stream = TranscodingReader(stream)
        skip = emitted
        try:
            reader = pacsv.open_csv(
                stream,
                read_options=pacsv.ReadOptions(block_size=1 << 20),
                parse_options=pacsv.ParseOptions(delimiter=delimiter, newlines_in_values=False),
                convert_options=_convert(overrides),
            )
            for batch in reader:
                table = pa.Table.from_batches([batch])
                if skip:
                    if table.num_rows <= skip:
                        skip -= table.num_rows
                        continue
                    table = table.slice(skip)
                    skip = 0
                for off in range(0, table.num_rows, chunk_size):
                    part = table.slice(off, chunk_size)
                    emitted += part.num_rows
                    yield part
            return
        except pa.ArrowInvalid as exc:
            msg = str(exc)
            if "UTF8" in msg.upper() and not transcode:
                events.emit("BAD_TEXT_ENCODING", path, "file is not valid UTF-8; re-read with detected encoding")
                transcode = True
                continue
            if _widen(msg, _csv_header(open_source, delimiter, fmt), overrides):
                continue
            events.emit("MALFORMED_ROW", path, f"CSV parse error: {msg.splitlines()[0][:200]}")
            return
        finally:
            stream.close()


def _iter_csv_stream(raw: IO[bytes], *, delimiter: str, fmt: str, chunk_size: int, path: str,
                     events: EventSink, block_bytes: int = 256 * 1024,
                     member_limit: int | None = None) -> Iterator[pa.Table]:
    """Remote streams: parse bounded line blocks so we never read ahead of what is consumed."""
    lines = SafeLineReader(decompress(raw, fmt, member_limit))
    reader = io.BufferedReader(lines, 64 * 1024)
    overrides: dict[str, pa.DataType] = {}
    bad_encoding_noted = False
    try:
        header = reader.readline()
        if not header.strip():
            return
        names = [c.strip().strip('"') for c in header.decode("utf-8", "replace").rstrip("\r\n").split(delimiter)]
        pending = 0
        while True:
            block = bytearray()
            for line in reader:
                block += line
                if len(block) >= block_bytes:
                    break
            if not block:
                return
            data = bytes(header) + bytes(block)
            try:
                data.decode("utf-8")
            except UnicodeDecodeError:
                if not bad_encoding_noted:
                    events.emit("BAD_TEXT_ENCODING", path, "file is not valid UTF-8; decoded with detected encoding")
                    bad_encoding_noted = True
                data = decode_text(data)[0].encode("utf-8")
            table = None
            for _ in range(len(names) + 1):
                try:
                    table = pacsv.read_csv(
                        io.BytesIO(data),
                        read_options=pacsv.ReadOptions(use_threads=False),
                        parse_options=pacsv.ParseOptions(delimiter=delimiter, newlines_in_values=False),
                        convert_options=_convert(overrides),
                    )
                    break
                except pa.ArrowInvalid as exc:
                    if not _widen(str(exc), names, overrides):
                        events.emit("MALFORMED_ROW", path, f"CSV parse error near row {pending + 2}: "
                                    f"{str(exc).splitlines()[0][:160]}")
                        return
            if table is None:
                return
            if not overrides:  # pin the inferred types so later blocks parse consistently
                overrides.update({f.name: f.type for f in table.schema if not pa.types.is_null(f.type)})
            for off in range(0, table.num_rows, chunk_size):
                yield table.slice(off, chunk_size)
            pending += table.num_rows
            if lines.truncated and not reader.peek(1):
                return
    finally:
        reader.close()


def _csv_header(open_source: Callable[[], IO[bytes] | str], delimiter: str, fmt: str) -> list[str]:
    src = open_source()
    fh: Any = pa.input_stream(src, compression="detect") if isinstance(src, str) else decompress(src, fmt)
    try:
        first = b""
        while b"\n" not in first:
            piece = fh.read(65536)
            if not piece:
                break
            first += piece
        line = first.split(b"\n", 1)[0].decode("utf-8", "replace").rstrip("\r")
        return [c.strip().strip('"') for c in line.split(delimiter)]
    finally:
        fh.close()


# ---- JSONL -----------------------------------------------------------------------------------
def iter_jsonl(src: IO[bytes] | str, *, fmt: str, chunk_size: int, path: str, events: EventSink,
               budget: Budget) -> Iterator[tuple[pa.Table, list[int]]]:
    """Yield (table, source line numbers). Bad lines become events, never exceptions."""
    stream: Any
    if isinstance(src, str):
        raw: IO[bytes] = open(src, "rb")  # noqa: SIM115 - handle outlives this scope; closed by its owner
        stream = decompress(raw, fmt, budget.max_member_bytes)
    else:
        stream = SafeLineReader(decompress(src, fmt, budget.max_member_bytes))
    if isinstance(stream, io.RawIOBase):  # raw readers have no efficient readline
        stream = io.BufferedReader(stream, 1 << 20)
    rows: list[Any] = []
    lines: list[int] = []
    try:
        for lineno, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            if not budget.check_row(path, len(line)):
                events.emit("ROW_TOO_LARGE", path, f"line {lineno}: {len(line)} bytes", sample_id=f"{path}:{lineno}")
                continue
            text, issue = decode_text(line)
            if issue:
                events.emit("BAD_TEXT_ENCODING", path, f"line {lineno}: {issue}", sample_id=f"{path}:{lineno}")
            try:
                obj = json.loads(text)
            except json.JSONDecodeError as exc:
                events.emit("MALFORMED_ROW", path, f"line {lineno}: invalid JSON ({exc.msg})",
                            sample_id=f"{path}:{lineno}")
                continue
            if not isinstance(obj, dict):
                obj = {"value": obj}
            rows.append(obj)
            lines.append(lineno)
            if len(rows) >= chunk_size:
                yield _rows_to_table(rows), lines
                rows, lines = [], []
        if rows:
            yield _rows_to_table(rows), lines
    finally:
        stream.close()


def _rows_to_table(rows: list[dict[str, Any]]) -> pa.Table:
    try:
        return pa.Table.from_pylist(rows)
    except (pa.ArrowInvalid, pa.ArrowTypeError, OverflowError):
        keys: dict[str, set[type]] = {}
        for r in rows:
            for k, v in r.items():
                if v is not None:
                    keys.setdefault(k, set()).add(type(v))
        bad = {k for k, ts in keys.items() if (len(ts - {int, float}) > 0 and len(ts) > 1)
               or any(t in (dict, list) for t in ts)}
        fixed = [{k: (_to_str(v) if k in bad and v is not None else v) for k, v in r.items()} for r in rows]
        try:
            return pa.Table.from_pylist(fixed)
        except (pa.ArrowInvalid, pa.ArrowTypeError, OverflowError):
            return pa.Table.from_pylist([{k: _to_str(v) for k, v in r.items()} for r in rows])


def _to_str(v: Any) -> str | None:
    if v is None:
        return None
    if isinstance(v, (dict, list)):
        return json.dumps(v, sort_keys=True, ensure_ascii=False)
    return str(v)


# ---- Parquet / Arrow -------------------------------------------------------------------------
def iter_parquet(src: IO[bytes] | str | pq.ParquetFile, *, chunk_size: int, budget: Budget, path: str,
                 columns: list[str] | None = None,
                 row_groups: list[int] | None = None) -> Iterator[tuple[int, pa.Table]]:
    """Yield (first row number, table slice) per chunk, reading whole row groups (all, or the planned subset)."""
    pf = src if isinstance(src, pq.ParquetFile) else pq.ParquetFile(src)
    md = pf.metadata
    starts = [0]
    for rg in range(md.num_row_groups):
        starts.append(starts[-1] + md.row_group(rg).num_rows)
    local = isinstance(src, str)
    for rg in (range(md.num_row_groups) if row_groups is None else row_groups):
        rgm = md.row_group(rg)
        compressed = sum(rgm.column(i).total_compressed_size for i in range(rgm.num_columns))
        if budget.max_bytes is not None and budget.allowance(compressed) < compressed and not local:
            budget.exhausted_reason = budget.exhausted_reason or "--max-download-mb cap"
            return
        table = pf.read_row_group(rg, columns=columns)
        for off in range(0, table.num_rows, chunk_size):
            yield starts[rg] + off, table.slice(off, chunk_size)


def plan_row_groups(groups: list[tuple[str, int, int]], quota: int) -> dict[str, list[int]]:
    """Choose row groups spread evenly over all files of a split until `quota` rows are covered.

    `groups` is (file, row group, rows) in file order. Picks follow a bit-reversal (van der Corput) order over the
    global row-group sequence, so any prefix of the picks is spread across the whole split, not its first file.
    """
    n = len(groups)
    picked: dict[str, list[int]] = {}
    if n == 0:
        return picked
    bits = max(1, (n - 1).bit_length())
    order = sorted(range(n), key=lambda i: int(format(i, f"0{bits}b")[::-1], 2))
    rows = 0
    chosen = []
    for i in order:
        if rows >= quota:
            break
        chosen.append(i)
        rows += groups[i][2]
    for i in sorted(chosen):
        f, rg, _ = groups[i]
        picked.setdefault(f, []).append(rg)
    return picked


def parquet_summary(src: IO[bytes] | str) -> tuple[int, int, list[str]]:
    pf = pq.ParquetFile(src)
    return pf.metadata.num_rows, pf.metadata.num_row_groups, pf.schema_arrow.names


def iter_arrow(src: IO[bytes] | str, *, chunk_size: int) -> Iterator[pa.Table]:
    source: Any = pa.memory_map(src) if isinstance(src, str) else src
    try:
        reader: Any = pa.ipc.open_stream(source)
        batches = iter(reader)
    except pa.ArrowInvalid:
        if isinstance(src, str):
            source = pa.memory_map(src)
        else:
            src.seek(0)
        file_reader = pa.ipc.open_file(source)
        batches = (file_reader.get_batch(i) for i in range(file_reader.num_record_batches))
    pending: list[pa.RecordBatch] = []
    rows = 0
    for batch in batches:
        pending.append(batch)
        rows += batch.num_rows
        if rows >= chunk_size:
            table = pa.Table.from_batches(pending)
            for off in range(0, table.num_rows, chunk_size):
                yield table.slice(off, chunk_size)
            pending, rows = [], 0
    if pending:
        yield pa.Table.from_batches(pending)
