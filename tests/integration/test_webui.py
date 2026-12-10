"""`datagate ui`: the local browser app (server API, guards, running audits)."""

from __future__ import annotations

import csv
import re
import threading
import time
from pathlib import Path

import httpx
import pytest

from datagate.webui.server import browse, detect, make_server, validate_request

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "code"


@pytest.fixture()
def ui():
    server, state, url = make_server()
    t = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    t.start()
    base = url.split("/?")[0]
    with httpx.Client(base_url=base, headers={"X-DataGate-Token": state.token}, timeout=30) as client:
        yield client, state, url
    server.shutdown()
    server.server_close()
    state.pool.shutdown(wait=True)


def _wait(client: httpx.Client, job_id: str, timeout: float = 120) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["status"] in ("done", "error"):
            return job
        time.sleep(0.1)
    raise AssertionError("job did not finish")


def _csv(path: Path, rows: list[tuple[str, str]]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["text", "label"])
        w.writerows(rows)


def test_page_static_and_headers(ui):
    client, state, _ = ui
    r = client.get(f"/?token={state.token}")
    assert r.status_code == 200 and state.token in r.text and "<script src=\"/static/ui.js" in r.text
    assert "default-src 'none'" in r.headers["content-security-policy"]
    assert not re.search(r'(?:src|href)="(?:https?:)?//', r.text)  # no external resources
    assert client.get("/static/ui.js").status_code == 200
    assert client.get("/static/ui.css").status_code == 200
    assert client.get("/static/../server.py").status_code == 404
    info = client.get("/api/info").json()
    assert info["presets"] == ["quick", "standard", "strict"]
    rules = client.get("/api/rules").json()
    assert rules["TRAIN_EVAL_NORM_DRIFT"]["title"]


def test_token_and_host_guards(ui):
    client, state, url = ui
    base = url.split("/?")[0]
    with httpx.Client(base_url=base, timeout=5) as anon:
        assert anon.get("/").status_code == 403
        assert anon.get("/api/jobs").status_code == 403
        assert anon.get("/api/jobs", headers={"X-DataGate-Token": "nope"}).status_code == 403
        # POST needs the header, not the query token (a cross-site form cannot set it)
        r = anon.post(f"/api/run?token={state.token}", json={"mode": "code", "code": str(FIXTURES)})
        assert r.status_code == 403
    assert client.get("/api/jobs", headers={"Host": "evil.example"}).status_code == 403
    r = client.post("/api/run", content=b"mode=code", headers={"Content-Type": "application/x-www-form-urlencoded"})
    assert r.status_code == 415


def test_browse_lists_names_only(tmp_path):
    (tmp_path / "train").mkdir()
    (tmp_path / ".hidden").mkdir()
    (tmp_path / "a.csv").write_bytes(b"x\n1\n")
    out = browse(str(tmp_path))
    assert [d["name"] for d in out["dirs"]] == [".hidden", "train"]
    assert out["files"] == [{"name": "a.csv", "size": 4, "hidden": False}]
    assert out["parent"] == str(tmp_path.resolve().parent)
    with pytest.raises(ValueError):
        browse(str(tmp_path / "a.csv"))
    assert browse(None)["path"] == str(Path.home().resolve())


def test_detect_and_validation(tmp_path):
    assert detect(str(tmp_path)) == {"ok": True, "provider": "local", "label": "Local folder / file", "remote": False}
    assert not detect(str(tmp_path / "missing"))["ok"]
    hf = detect("https://huggingface.co/datasets/org/name")
    assert hf["ok"] and hf["remote"] and "Hugging Face" in hf["label"]
    assert not detect("")["ok"]
    with pytest.raises(ValueError, match="mode"):
        validate_request({"mode": "shell"})
    with pytest.raises(ValueError, match="preset"):
        validate_request({"mode": "dataset", "target": str(tmp_path), "preset": "max"})
    with pytest.raises(ValueError, match="does not exist"):
        validate_request({"mode": "code", "code": str(tmp_path / "nope")})
    with pytest.raises(ValueError, match="whole number"):
        validate_request({"mode": "dataset", "target": str(tmp_path), "max_samples": "lots"})
    req = validate_request({"mode": "dataset", "target": str(tmp_path), "splits": "train, test", "max_samples": "50"})
    assert req["splits"] == ["train", "test"] and req["max_samples"] == 50 and req["remote_mode"] == "bounded"


def test_code_check_run_and_downloads(ui):
    client, state, _ = ui
    r = client.post("/api/run", json={"mode": "code", "code": str(FIXTURES / "buggy"), "preset": "standard"})
    assert r.status_code == 202, r.text
    job = _wait(client, r.json()["id"])
    assert job["status"] == "done", job
    rep = job["report"]
    assert rep["coverage_badge"] == "Code Only" and rep["code_files_scanned"] > 0
    assert any(f["category"] == "pipeline_code" for f in rep["findings"])
    assert job["summary"]["findings"] == len(rep["findings"])
    listing = client.get("/api/jobs").json()
    assert listing[0]["id"] == job["id"] and "report" not in listing[0]
    for fmt, needle in (("html", "<html"), ("json", '"findings"'), ("sarif", '"2.1.0"')):
        d = client.get(f"/api/jobs/{job['id']}/download", params={"format": fmt, "token": state.token})
        assert d.status_code == 200 and needle in d.text
        assert "attachment" in d.headers["content-disposition"]
    assert client.get(f"/api/jobs/{job['id']}/download?format=exe").status_code == 404
    assert client.get("/api/jobs/doesnotexist").status_code == 404


def test_dataset_audit_run_finds_cross_split_leak(ui, tmp_path):
    client, _, _ = ui
    shared = "this exact review text appears in both the training split and the test split of the data"
    _csv(tmp_path / "train.csv", [(shared, "pos")] + [(f"training review number {i} with enough words to be text", "pos" if i % 2 else "neg") for i in range(40)])
    _csv(tmp_path / "test.csv", [(shared, "pos")] + [(f"held out review number {i} with plenty of other words here", "pos" if i % 2 else "neg") for i in range(20)])
    before = sorted((p.name, p.stat().st_mtime_ns) for p in tmp_path.iterdir())
    r = client.post("/api/run", json={"mode": "dataset", "target": str(tmp_path), "preset": "standard"})
    assert r.status_code == 202, r.text
    job = _wait(client, r.json()["id"])
    assert job["status"] == "done", job
    rep = job["report"]
    assert {s["name"] for s in rep["dataset"]["splits"]} == {"train", "test"}
    assert "EXACT_DUP_CROSS_SPLIT" in {f["rule_code"] for f in rep["findings"]}
    assert sorted((p.name, p.stat().st_mtime_ns) for p in tmp_path.iterdir()) == before  # read-only


def test_failed_run_reports_error(ui, tmp_path):
    client, _, _ = ui
    (tmp_path / "notes.md").write_text("no python here")
    r = client.post("/api/run", json={"mode": "code", "code": str(tmp_path)})
    job = _wait(client, r.json()["id"])
    assert job["status"] == "error" and "no Python files" in job["error"]
    bad = client.post("/api/run", json={"mode": "dataset", "target": str(tmp_path / "missing")})
    assert bad.status_code == 400 and "does not exist" in bad.json()["error"]
