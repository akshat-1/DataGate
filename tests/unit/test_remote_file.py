import io

import pyarrow.parquet as pq

from datagate.connectors.remote.budget import Budget
from datagate.connectors.remote.http_client import HttpClient
from datagate.connectors.remote.remote_file import RemoteFile
from tests.support.fixtures import parquet_bytes, tabular_table


def test_random_access_matches_local(server):
    data = bytes(range(256)) * 4000
    url = server.add("/blob.bin", data)
    with HttpClient(Budget()) as client:
        rf = RemoteFile(client, url, len(data), min_fetch=1000)
        rf.seek(5000)
        assert rf.read(300) == data[5000:5300]
        rf.seek(-10, io.SEEK_END)
        assert rf.read() == data[-10:]
        rf.seek(5100)
        before = len(server.log)
        assert rf.read(100) == data[5100:5200]  # served from cache
        assert len(server.log) == before


def test_parquet_footer_reads_only_a_fraction(server):
    data = parquet_bytes(tabular_table(60_000), row_group_size=5000)
    url = server.add("/t.parquet", data)
    budget = Budget()
    with HttpClient(budget) as client:
        pf = pq.ParquetFile(RemoteFile(client, url, len(data), min_fetch=16 * 1024))
        assert pf.metadata.num_rows == 60_000
    assert budget.bytes_transferred < len(data) / 4


def test_auth_header_not_forwarded_across_hosts(server):
    from tests.support.mock_http import MockServer

    other = MockServer(host="127.0.0.2").start()
    try:
        _check_redirect(server, other)
    finally:
        other.stop()


def _check_redirect(server, other):
    first = server.add("/start", redirect=other.add("/final", b"ok"))
    with HttpClient(Budget()) as client:
        client.add_auth("127.0.0.1", {"Authorization": "Bearer SECRET"})
        client.get_small(first)
    start_req = next(r for r in server.log if r.path == "/start")
    final_req = next(r for r in other.log if r.path == "/final")
    assert start_req.headers.get("authorization") == "Bearer SECRET"
    assert "authorization" not in final_req.headers
