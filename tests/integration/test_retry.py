"""P5.2: retry/backoff on 429 and 5xx with Retry-After, without real sleeping."""

import pytest

from datagate.connectors.remote.budget import Budget
from datagate.connectors.remote.http_client import HttpClient, RetryPolicy
from datagate.core.engine import run_audit
from datagate.core.errors import RateLimited, RemoteAccessError
from tests.support.fixtures import csv_bytes, tabular_table


def test_transient_errors_are_retried_with_retry_after(server, cfg_factory, retry_sleeps):
    data = csv_bytes(tabular_table(200, seed=3))
    url = server.add("/r/train.csv", data, statuses=[429, 503, 502], headers={"Retry-After": "2"})
    report = run_audit(url, cfg_factory())
    assert report.dataset.total_samples == 200
    assert retry_sleeps[:3] == [2.0, 2.0, 2.0]


def test_backoff_is_jittered_capped_and_seeded():
    a = RetryPolicy(seed=1)
    b = RetryPolicy(seed=1)
    da = [a.delay(i, None) for i in range(1, 7)]
    assert da == [b.delay(i, None) for i in range(1, 7)]
    assert all(0 <= d <= min(20.0, 0.5 * 2 ** (i - 1)) for i, d in enumerate(da, 1))
    assert RetryPolicy().delay(1, "120") is None  # longer than the 90 s total budget: give up now


def test_persistent_429_gives_up_with_resume_hint(server, retry_sleeps):
    url = server.add("/r/limited.csv", b"x", status=429)
    clock = iter(range(0, 10_000, 1))
    client = HttpClient(Budget(max_bytes=None, max_samples=None),
                        retry=RetryPolicy(clock=lambda: float(next(clock))))
    with pytest.raises(RateLimited) as exc:
        client.get_small(url)
    assert "attempts" in str(exc.value) and "--cache-dir" in (exc.value.hint or "")
    assert len(retry_sleeps) == 5  # 6 attempts in total
    client.close()


def test_total_retry_time_is_capped(server, retry_sleeps):
    url = server.add("/r/slow.csv", b"x", status=503)
    now = [0.0]

    def sleep(s):
        now[0] += s

    client = HttpClient(Budget(max_bytes=None, max_samples=None),
                        retry=RetryPolicy(base=40, cap=40, max_total=90, clock=lambda: now[0], sleep=sleep))
    with pytest.raises(RemoteAccessError, match="HTTP 503"):
        client.get_small(url)
    assert now[0] <= 90
    client.close()
