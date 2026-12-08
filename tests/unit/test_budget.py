import gzip
import io
import zipfile

import pytest

from datagate.connectors.remote.budget import Budget, MeteredReader, Staging
from datagate.core.errors import BudgetExhausted, MemberTooLarge


def test_byte_cap_is_never_exceeded():
    b = Budget(max_bytes=100)
    b.charge_bytes(60)
    with pytest.raises(BudgetExhausted):
        b.charge_bytes(41)
    assert b.bytes_transferred == 60 and b.exhausted
    assert b.allowance(100) == 40


def test_sample_cap_truncates():
    b = Budget(max_samples=10)
    assert b.take_samples(7) == 7
    assert b.take_samples(7) == 3
    assert b.take_samples(1) == 0 and b.exhausted


def test_member_guards():
    b = Budget(max_member_bytes=1000, max_compression_ratio=50)
    with pytest.raises(MemberTooLarge):
        b.check_member("x", 5000)
    with pytest.raises(MemberTooLarge, match="ratio"):
        b.check_member("y", 900, 10)
    b.check_member("z", 900, 100)


def test_metered_reader_catches_lying_gzip_bomb():
    bomb = gzip.compress(b"\0" * (8 * 1024 * 1024))
    reader = MeteredReader(gzip.GzipFile(fileobj=io.BytesIO(bomb)), "bomb.gz", limit=1024 * 1024)
    with pytest.raises(MemberTooLarge):
        while reader.read(65536):
            pass


def test_zip_ratio_guard_on_real_archive():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("z.bin", b"\0" * 2_000_000)
    info = zipfile.ZipFile(io.BytesIO(buf.getvalue())).getinfo("z.bin")
    with pytest.raises(MemberTooLarge):
        Budget(max_compression_ratio=200).check_member("z.bin", info.file_size, info.compress_size)


def test_staging_cleans_up_on_exception():
    with pytest.raises(RuntimeError), Staging() as st:
        path = st.open()
        (path / "f").write_text("x")
        raise RuntimeError("boom")
    assert not path.exists()
