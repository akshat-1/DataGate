"""Phase 6 exit gate: a new user's whole journey, scripted and timed.

doctor -> audit a mock-remote (HF emulator) multi-split dataset together with a training repo
-> view (API-driven pair inspection) -> export decisions -> fix -> re-audit -> ci-diff passes.
"""

from __future__ import annotations

import json
import shutil
import threading
import time
from pathlib import Path

import httpx
import numpy as np
import pyarrow as pa

from datagate.cli.main import main
from datagate.viewer.server import load_report, make_server
from tests.support.fake_hosts import mount_hf_dataset
from tests.support.fixtures import parquet_bytes, tabular_table

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
LEAK_RULES = {"TABULAR_ROW_DUP_CROSS_SPLIT", "EXACT_DUP_CROSS_SPLIT", "GROUP_OVERLAP", "CONFLICTING_LABEL_DUP"}


def _dataset() -> dict[str, bytes]:
    rng = np.random.RandomState(7)
    train = tabular_table(600, seed=1)
    train = train.append_column("user_id", pa.array([f"u{int(v)}" for v in rng.randint(0, 120, 600)]))
    test = tabular_table(150, seed=2)
    test = test.append_column("user_id", pa.array([f"u{int(v)}" for v in rng.randint(100, 160, 150)]))
    leaked = train.slice(0, 20).set_column(0, "id", pa.array([f"leak-{i}" for i in range(20)]))
    test = pa.concat_tables([test, leaked])
    return {"data/train-00000-of-00001.parquet": parquet_bytes(train, 200),
            "data/test-00000-of-00001.parquet": parquet_bytes(test, 200)}


def _rules(path: Path) -> set[str]:
    return {f["rule_code"] for f in json.loads(path.read_text())["findings"]}


def test_new_user_journey(server, monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("HF_ENDPOINT", server.base)
    mount_hf_dataset(server, "acme/churn", _dataset())
    url = "hf://datasets/acme/churn"
    repo = tmp_path / "repo"
    shutil.copytree(FIXTURES / "mini_torch_repo", repo, ignore=shutil.ignore_patterns("__pycache__"))
    timings: dict[str, float] = {}
    t_all = time.perf_counter()

    def step(name, fn):
        t0 = time.perf_counter()
        out = fn()
        timings[name] = round(time.perf_counter() - t0, 2)
        return out

    # 1. environment check
    assert step("doctor", lambda: main(["doctor"])) == 0

    # 2. audit remote data + training code in one report
    report = tmp_path / "report.json"
    code = step("audit", lambda: main(["audit", url, "--code", str(repo), "--full-stream", "--out", str(report),
                                       "--out", str(tmp_path / "report.html"), "-q"]))
    assert code == 1  # CRITICAL/HIGH leakage is present
    rules = _rules(report)
    assert {"TABULAR_ROW_DUP_CROSS_SPLIT", "GROUP_OVERLAP"} <= rules
    assert {"TRAIN_EVAL_NORM_DRIFT", "UNSEEDED_DATALOADER_WORKERS"} <= rules

    # 3. triage in the viewer through its API, then export decisions
    data = load_report(report)
    server_v, state, _ = make_server(data, None, tmp_path / "triage")
    th = threading.Thread(target=server_v.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    th.start()
    try:
        base = f"http://127.0.0.1:{server_v.server_address[1]}"
        with httpx.Client(base_url=base, headers={"X-DataGate-Token": state.token}, timeout=10) as c:
            t0 = time.perf_counter()
            overview = c.get("/api/findings").json()
            dup = next(f for f in overview["findings"] if f["rule_code"] == "TABULAR_ROW_DUP_CROSS_SPLIT")
            excluded = []
            for i in range(dup["n_evidence"]):
                pair = c.get(f"/api/pair/{dup['finding_id']}/{i}").json()
                assert pair["sample"]["split"] == "test" and pair["related"]["split"] == "train"
                assert pair["sample"]["media_url"] is None  # remote rows: no local media to serve
                excluded.append({"sample_id": pair["sample"]["sample_id"], "reason": "dup of train"})
            res = c.post("/api/export", json={"exclude": excluded}).json()
            timings["view"] = round(time.perf_counter() - t0, 2)
    finally:
        server_v.shutdown()
        server_v.server_close()
    assert res["excluded"] == len(excluded) >= 1

    # 4. the viewer's exclusions remove the duplicate leak (evidence is capped, so check the drop)
    after_view = tmp_path / "after_view.json"
    step("audit+exclude", lambda: main(["audit", url, "--full-stream", "--exclude",
                                        str(tmp_path / "triage" / "exclude_ids.json"), "--out", str(after_view), "-q"]))
    before_n = next(f["affected_count"] for f in data["findings"] if f["rule_code"] == "TABULAR_ROW_DUP_CROSS_SPLIT")
    after_f = [f for f in json.loads(after_view.read_text())["findings"]
               if f["rule_code"] == "TABULAR_ROW_DUP_CROSS_SPLIT"]
    assert not after_f or after_f[0]["affected_count"] < before_n

    # 5. fix: leak-free re-split + code patches, then re-audit virtually
    fixes = tmp_path / "fixes"
    assert step("fix", lambda: main(["fix", url, "--report", str(report), "--code", str(repo), "--full-stream",
                                     "--out-dir", str(fixes), "-q"])) == 0
    assert (fixes / "code_fixes.diff").read_text().strip()
    fixed = tmp_path / "fixed.json"
    step("audit+fix", lambda: main(["audit", url, "--full-stream", "--manifest", str(fixes / "splits_manifest.csv"),
                                    "--exclude", str(fixes / "exclude_ids.json"), "--out", str(fixed), "-q"]))
    assert not (_rules(fixed) & LEAK_RULES), _rules(fixed) & LEAK_RULES

    # 6. CI gate: the fixed dataset passes against the original baseline
    assert step("ci-diff", lambda: main(["ci-diff", str(report), str(fixed), "--markdown",
                                         str(tmp_path / "diff.md"), "-q"])) == 0
    assert "resolved" in (tmp_path / "diff.md").read_text().lower()

    total = time.perf_counter() - t_all
    with capsys.disabled():
        print(f"\nnew-user journey: {total:.1f}s  {timings}")
    assert total < 300, timings
