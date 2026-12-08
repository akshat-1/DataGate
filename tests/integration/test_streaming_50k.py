"""Phase 1 exit gate: 50k-row streaming audit with bounded memory and deterministic output."""

import tracemalloc

import pyarrow as pa
import pytest

from datagate.core.engine import run_audit
from datagate.reporting.json_out import to_json
from tests.support.fixtures import csv_bytes, parquet_bytes, tabular_table


@pytest.mark.parametrize("fmt", ["csv", "parquet"])
def test_50k_rows_bounded_memory_deterministic(tmp_path, cfg_factory, fmt):
    table = tabular_table(50_000, seed=3)
    train, test = table.slice(0, 40_000), table.slice(40_000)
    writer = csv_bytes if fmt == "csv" else parquet_bytes
    (tmp_path / f"train.{fmt}").write_bytes(writer(train))
    (tmp_path / f"test.{fmt}").write_bytes(writer(test))

    pool = pa.default_memory_pool()
    tracemalloc.start()
    first = run_audit(str(tmp_path), cfg_factory())
    _, py_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert first.dataset.total_samples == 50_000
    assert py_peak < 64 * 1024 * 1024, f"python peak {py_peak / 1e6:.1f} MB"
    assert pool.max_memory() < 256 * 1024 * 1024, f"arrow peak {pool.max_memory() / 1e6:.1f} MB"
    second = run_audit(str(tmp_path), cfg_factory())
    strip = lambda r: r.model_copy(update={"perf": {}})  # noqa: E731
    assert to_json(strip(first)) == to_json(strip(second))
