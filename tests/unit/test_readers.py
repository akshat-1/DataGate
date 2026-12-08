import gzip
import io

import pytest

from datagate.connectors.readers import SafeLineReader, decode_text, decompress, iter_csv, iter_jsonl
from datagate.connectors.remote.budget import Budget
from datagate.core.errors import BudgetExhausted
from datagate.core.records import EventSink


class CappedStream(io.RawIOBase):
    def __init__(self, data: bytes, cap: int):
        self.data, self.cap, self.pos = data, cap, 0

    def readable(self):
        return True

    def readinto(self, b):
        if self.pos >= self.cap:
            raise BudgetExhausted("cap")
        n = min(len(b), self.cap - self.pos, 7)
        b[:n] = self.data[self.pos:self.pos + n]
        self.pos += n
        return n


def test_safe_line_reader_drops_partial_line():
    data = b"a,b\n1,2\n3,4\n5,6\n"
    r = SafeLineReader(CappedStream(data, 13))  # cut inside "5,6"
    assert r.read() == b"a,b\n1,2\n3,4\n" and r.truncated


def test_safe_line_reader_truncated_gzip():
    gz = gzip.compress(b"x,y\n" + b"".join(f"{i},{i * 7919 % 10007}\n".encode() for i in range(5000)))
    r = SafeLineReader(decompress(io.BytesIO(gz[: len(gz) // 2]), "csv.gz"))
    out = r.read()
    assert out.startswith(b"x,y\n0,0\n1,7919\n") and len(out) > 1000 and out.endswith(b"\n") and r.truncated


def test_stream_csv_widens_types_across_blocks():
    rows = b"a,b\n" + b"1,x\n" * 20000 + b"1.5,y\n" + b"abc,z\n"
    events = EventSink()
    tables = list(iter_csv(lambda: io.BytesIO(rows), delimiter=",", fmt="csv", chunk_size=4096, path="p",
                           events=events, reopenable=True))
    assert sum(t.num_rows for t in tables) == 20002
    assert not [e for e in events.events if e.rule_code == "MALFORMED_ROW"]


def test_local_csv_restart_widening(tmp_path):
    p = tmp_path / "x.csv"
    p.write_bytes(b"a,b\n" + b"1,x\n" * 300000 + b"oops,y\n")
    tables = list(iter_csv(lambda: str(p), delimiter=",", fmt="csv", chunk_size=50000, path="x", events=EventSink(),
                           reopenable=True))
    assert sum(t.num_rows for t in tables) == 300001


def test_jsonl_bad_lines_become_events(tmp_path):
    p = tmp_path / "x.jsonl"
    p.write_bytes(b'{"a": 1}\nnot json\n{"a": "two"}\n' + '{"a": "caf\xe9"}\n'.encode("latin-1") + b"\n[1,2]\n")
    events = EventSink()
    tables = list(iter_jsonl(str(p), fmt="jsonl", chunk_size=10, path="x", events=events, budget=Budget()))
    assert sum(t.num_rows for t, _ in tables) == 4
    codes = sorted(e.rule_code for e in events.events)
    assert codes == ["BAD_TEXT_ENCODING", "MALFORMED_ROW"]


@pytest.mark.parametrize("data,issue", [("héllo".encode(), False), ("héllo".encode("latin-1"), True)])
def test_decode_text(data, issue):
    text, problem = decode_text(data)
    assert (problem is not None) == issue and text.startswith("h")


def test_decompress_cap_blocks_bombs():
    from datagate.core.errors import MemberTooLarge

    bomb = gzip.compress(b"a,b\n" + b"0,0\n" * 2_000_000)
    with pytest.raises(MemberTooLarge):
        decompress(io.BytesIO(bomb), "csv.gz", limit=1_000_000).read()
