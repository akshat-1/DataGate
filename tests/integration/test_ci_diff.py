"""P5.3 exit gate: ci-diff passes benign growth and fails injected leakage, locally and over the mock remote."""

import json

import pyarrow as pa
import pytest

from datagate.cli.main import main
from datagate.core.engine import run_audit
from datagate.core.errors import UsageError
from datagate.remediation.ci_diff import diff_reports, parse_fail_on
from tests.support.fixtures import csv_bytes, tabular_table


def _more(table, n, seed, tag):
    """`table` plus `n` new rows from the same distribution (real growth appends; it does not resample)."""
    if n == 0:
        return table
    extra = tabular_table(n, seed=seed)
    extra = extra.set_column(0, "id", pa.array([f"{tag}-{i}" for i in range(n)]))
    return pa.concat_tables([table, extra])


def _frames(n_train=400, n_test=150, *, grow=0, leak=0, extra_col=False, flip_test=False):
    train = _more(tabular_table(n_train, seed=1), grow, 11, "g-train")
    test = _more(tabular_table(n_test, seed=2), grow // 3, 12, "g-test")
    if leak:
        test = pa.concat_tables([test, train.slice(0, leak).set_column(
            0, "id", pa.array([f"leak-{i}" for i in range(leak)]))])
    if extra_col:
        train = train.append_column("note", pa.array(["x"] * train.num_rows))
        test = test.append_column("note", pa.array(["x"] * test.num_rows))
    if flip_test:
        labels = ["pos" if i % 10 else "neg" for i in range(test.num_rows)]
        test = test.set_column(test.column_names.index("label"), "label", pa.array(labels))
    return train, test


def _write(root, **kw):
    root.mkdir(parents=True, exist_ok=True)
    train, test = _frames(**kw)
    (root / "train.csv").write_bytes(csv_bytes(train))
    (root / "test.csv").write_bytes(csv_bytes(test))
    return str(root)


def test_benign_growth_passes_and_is_labelled(tmp_path, cfg_factory):
    base = run_audit(_write(tmp_path / "v1"), cfg_factory())
    new = run_audit(_write(tmp_path / "v2", grow=120), cfg_factory())
    result = diff_reports(base, new)
    assert result.exit_code == 0 and result.benign_growth, result.failures
    assert {d.split: (d.base_samples, d.new_samples) for d in result.splits} == {
        "train": (400, 520), "test": (150, 190)}
    assert not result.by_status("new") or all(c.finding.severity.rank < 2 for c in result.by_status("new"))


def test_injected_leakage_fails(tmp_path, cfg_factory):
    base = run_audit(_write(tmp_path / "v1"), cfg_factory())
    new = run_audit(_write(tmp_path / "v2", grow=60, leak=25), cfg_factory())
    result = diff_reports(base, new)
    assert result.exit_code == 1 and not result.benign_growth
    assert any("new or worsened" in f for f in result.failures)
    assert "TABULAR_ROW_DUP_CROSS_SPLIT" in {c.finding.rule_code for c in result.by_status("new")}
    assert result.leakage_new > result.leakage_base


def test_schema_change_and_balance_shift(tmp_path, cfg_factory):
    base = run_audit(_write(tmp_path / "v1"), cfg_factory())
    schema = run_audit(_write(tmp_path / "v2", extra_col=True), cfg_factory())
    r1 = diff_reports(base, schema, "schema-change")
    assert r1.exit_code == 1 and "note" in r1.splits[0].added_columns
    shifted = run_audit(_write(tmp_path / "v3", flip_test=True), cfg_factory())
    r2 = diff_reports(base, shifted, "balance-shift:0.1")
    assert r2.exit_code == 1 and "test" in r2.failures[0]
    assert diff_reports(base, shifted, "none").exit_code == 0


def test_cli_with_report_files_writes_markdown_and_json(tmp_path):
    v1, v2 = _write(tmp_path / "v1"), _write(tmp_path / "v2", grow=60, leak=25)
    r1, r2 = tmp_path / "r1.json", tmp_path / "r2.json"
    assert main(["audit", v1, "--out", str(r1), "-q"]) in (0, 1)
    assert main(["audit", v2, "--out", str(r2), "-q"]) in (0, 1)
    md, js = tmp_path / "diff.md", tmp_path / "diff.json"
    code = main(["ci-diff", str(r1), str(r2), "--markdown", str(md), "--json", str(js), "-q"])
    assert code == 1
    text = md.read_text()
    assert "ci-diff failed" in text and "TABULAR_ROW_DUP_CROSS_SPLIT" in text and "| train |" in text
    data = json.loads(js.read_text())
    assert data["passed"] is False and any(f["status"] == "new" for f in data["findings"])
    # identical inputs always pass
    assert main(["ci-diff", str(r1), str(r1), "-q"]) == 0


def test_cli_audits_datasets_directly_and_rejects_bad_conditions(tmp_path):
    v1, v2 = _write(tmp_path / "v1"), _write(tmp_path / "v2", grow=90)
    assert main(["ci-diff", v1, v2, "-q"]) == 0
    assert main(["ci-diff", v1, v2, "--fail-on", "sometimes", "-q"]) == 2
    with pytest.raises(UsageError):
        parse_fail_on("new:LOUD")


def _remote_csv(server, path, **kw):
    train, test = _frames(**kw)
    both = pa.concat_tables([train.append_column("split", pa.array(["train"] * train.num_rows)),
                             test.append_column("split", pa.array(["test"] * test.num_rows))])
    return server.add(path, csv_bytes(both), headers={"ETag": f'"{path}"'})


def test_remote_benign_growth_passes_and_leak_fails(server, tmp_path):
    base = _remote_csv(server, "/v1/data.csv")
    grown = _remote_csv(server, "/v2/data.csv", grow=120)
    leaky = _remote_csv(server, "/v3/data.csv", grow=60, leak=25)
    cache = str(tmp_path / "cache")
    assert main(["ci-diff", base, grown, "--full-stream", "--cache-dir", cache, "-q"]) == 0
    assert main(["ci-diff", base, leaky, "--full-stream", "--cache-dir", cache, "-q"]) == 1


def test_worsened_requires_meaningful_ratio_change():
    from datagate.core.findings import make_finding
    from datagate.core.models import Scope
    from datagate.remediation.ci_diff import _compare

    def f(count, total):
        return make_finding("MISSING_LABEL", "x", affected_count=count, total=total, scope=Scope(column="label"))

    assert _compare(f(10, 1000), f(11, 1000), 1000, 1000) == "unchanged"  # +0.1 pp
    assert _compare(f(10, 1000), f(30, 1000), 1000, 1000) == "worsened"  # +2 pp, +200 %
    assert _compare(f(30, 1000), f(10, 1000), 1000, 1000) == "improved"
