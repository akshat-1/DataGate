"""`datagate view` server: API, security guards (Host, token, traversal), export, no outbound traffic."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import socket
import threading
from pathlib import Path

import httpx
import numpy as np
import pytest
from PIL import Image

from datagate.cli.main import main
from datagate.viewer.server import make_server
from datagate.viewer.server_paths import safe_relpath

STATIC = Path(__file__).resolve().parents[2] / "src" / "datagate" / "viewer" / "static"


def _img(path: Path, seed: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.random.RandomState(seed).randint(0, 255, (24, 24, 3), dtype=np.uint8)
    Image.fromarray(arr).save(path)


@pytest.fixture(scope="module")
def audited(tmp_path_factory):
    root = tmp_path_factory.mktemp("viewer")
    ds = root / "ds"
    for split, n in (("train", 12), ("val", 4)):
        for cls in ("cat", "dog"):
            for i in range(n):
                _img(ds / split / cls / f"{cls}_{i:02d}.png", hash((split, cls, i)) % 10_000 + (0 if split == "train" else 50_000))
    shutil.copy(ds / "train" / "cat" / "cat_00.png", ds / "val" / "cat" / "copy_of_train.png")
    (root / "secret.txt").write_text("TOP SECRET")
    (ds / "train" / "cat" / "escape.png").symlink_to(root / "secret.txt")
    report = root / "report.json"
    assert main(["audit", str(ds), "--out", str(report), "-q"]) in (0, 1)
    data = json.loads(report.read_text())
    return root, ds, data


@pytest.fixture()
def viewer(audited, tmp_path):
    _root, ds, data = audited
    # plant a report entry pointing at the escaping symlink, as a tampered/odd report might
    data = json.loads(json.dumps(data))
    data["findings"].append({**data["findings"][0], "finding_id": "planted", "evidence_samples": [
        {"sample_id": "train/cat/escape.png", "split": "train"}, {"sample_id": "../secret.txt", "split": "train"}]})
    server, state, _url = make_server(data, ds, tmp_path / "triage")
    t = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    with httpx.Client(base_url=base, headers={"X-DataGate-Token": state.token}, timeout=10) as client:
        yield client, state, base, ds, tmp_path / "triage"
    server.shutdown()
    server.server_close()


def _tree_digest(root: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(root.rglob("*")):
        h.update(str(p.relative_to(root)).encode())
        if p.is_file() and not p.is_symlink():
            h.update(p.read_bytes())
    return h.hexdigest()


def _dup_finding(client):
    findings = client.get("/api/findings").json()["findings"]
    return next(f for f in findings if f["rule_code"] == "EXACT_DUP_CROSS_SPLIT")


def test_index_and_headers(viewer):
    client, state, *_ = viewer
    r = client.get(f"/?token={state.token}", headers={"X-DataGate-Token": ""})
    assert r.status_code == 200
    assert f'content="{state.token}"' in r.text
    assert "default-src 'none'" in r.headers["content-security-policy"]
    assert r.headers["x-content-type-options"] == "nosniff"
    assert client.get("/static/app.js").status_code == 200


def test_token_required(viewer):
    _, state, base, *_ = viewer
    with httpx.Client(base_url=base, timeout=5) as anon:
        assert anon.get("/api/findings").status_code == 403
        assert anon.get("/").status_code == 403
        assert anon.get("/api/findings", headers={"X-DataGate-Token": "nope"}).status_code == 403
        assert anon.get(f"/api/findings?token={state.token}").status_code == 200


def test_bad_host_rejected(viewer):
    client, *_ = viewer
    assert client.get("/api/findings", headers={"Host": "evil.example:80"}).status_code == 403
    assert client.get("/api/findings", headers={"Host": "127.0.0.1:1"}).status_code == 403
    port = client.base_url.port
    assert client.get("/api/findings", headers={"Host": f"localhost:{port}"}).status_code == 200


def test_pair_and_media(viewer):
    client, *_ = viewer
    dup = _dup_finding(client)
    assert dup["pairs"] >= 1
    pair = client.get(f"/api/pair/{dup['finding_id']}/0").json()
    ids = {pair["sample"]["sample_id"], pair["related"]["sample_id"]}
    assert any("copy_of_train" in s for s in ids)
    r = client.get(pair["sample"]["media_url"])
    assert r.status_code == 200 and r.headers["content-type"] == "image/png"
    assert r.content[:8] == b"\x89PNG\r\n\x1a\n"
    assert client.get(f"/api/pair/{dup['finding_id']}/999").status_code == 404


@pytest.mark.parametrize("sid", ["../secret.txt", "train/cat/escape.png", "/etc/passwd", "..%2Fsecret.txt",
                                 "train/cat/cat_01.png", "train/../../secret.txt", "C:\\Windows\\win.ini", ""])
def test_media_traversal_refused(viewer, sid):
    client, *_ = viewer
    r = client.get("/api/media", params={"sid": sid})
    assert r.status_code == 404
    assert b"TOP SECRET" not in r.content


def test_safe_relpath():
    assert safe_relpath("a/b.png") == "a/b.png"
    for bad in ("../x", "/abs", "a/../../x", "C:/x", "a\\..\\..\\x", "x\x00y", ""):
        assert safe_relpath(bad) is None


def test_export(viewer):
    client, state, base, ds, out = viewer
    before = _tree_digest(ds)
    dup = _dup_finding(client)
    pair = client.get(f"/api/pair/{dup['finding_id']}/0").json()
    sid = pair["sample"]["sample_id"]
    body = {"exclude": [{"sample_id": sid, "reason": "dup"}, {"sample_id": "not/in/report.png"}],
            "relabel": [{"sample_id": sid, "split": "val", "given": "cat", "suggested": "dog"}]}
    # CSRF-style requests: query token only, or a non-JSON content type, are refused
    with httpx.Client(base_url=base, timeout=5) as anon:
        assert anon.post(f"/api/export?token={state.token}", json=body).status_code == 403
    assert client.post("/api/export", content=json.dumps(body),
                       headers={"Content-Type": "text/plain"}).status_code == 415
    r = client.post("/api/export", json=body)
    assert r.status_code == 200, r.text
    res = r.json()
    assert res["excluded"] == 1 and res["relabelled"] == 1 and res["ignored_unknown"] == 1
    ex = json.loads((out / "exclude_ids.json").read_text())
    assert ex["exclude"] == [sid] and ex["generated_by"] == "datagate view"
    rows = (out / "relabel_suggestions.csv").read_text().splitlines()
    assert rows[0] == "sample_id,split,given,suggested" and rows[1] == f"{sid},val,cat,dog"
    assert _tree_digest(ds) == before
    assert client.put("/api/export").status_code in (403, 405)


def test_exported_exclusions_apply_to_audit(viewer, tmp_path):
    client, _, _, ds, out = viewer
    dup = _dup_finding(client)
    pair = client.get(f"/api/pair/{dup['finding_id']}/0").json()
    client.post("/api/export", json={"exclude": [{"sample_id": pair["sample"]["sample_id"]}]})
    rep = tmp_path / "after.json"
    main(["audit", str(ds), "--exclude", str(out / "exclude_ids.json"), "--out", str(rep), "-q"])
    rules = {f["rule_code"] for f in json.loads(rep.read_text())["findings"]}
    assert "EXACT_DUP_CROSS_SPLIT" not in rules


def test_static_assets_have_no_external_urls():
    for name in ("index.html", "app.js", "app.css"):
        text = (STATIC / name).read_text()
        urls = set(re.findall(r"https?://[^\s\"')]+", text))
        assert urls <= {"http://www.w3.org/2000/svg"}, (name, urls)
        assert "innerHTML" not in text and "eval(" not in text


def test_no_outbound_connections(viewer, monkeypatch):
    client, *_ = viewer
    seen: list[object] = []
    real = socket.socket.connect

    def spy(self, addr):
        seen.append(addr)
        return real(self, addr)

    monkeypatch.setattr(socket.socket, "connect", spy)
    dup = _dup_finding(client)
    pair = client.get(f"/api/pair/{dup['finding_id']}/0").json()
    client.get(pair["sample"]["media_url"])
    client.get("/api/labels/suspects")
    with httpx.Client(base_url=str(client.base_url), headers=dict(client.headers), timeout=5) as fresh:
        fresh.get("/api/findings")
    assert seen and all(a[0] in ("127.0.0.1", "::1") for a in seen if isinstance(a, tuple))


def test_cli_rejects_bad_report(tmp_path):
    bad = tmp_path / "x.json"
    bad.write_text("[]")
    assert main(["view", str(bad)]) == 2
    assert main(["view", str(tmp_path / "missing.json")]) == 2
    assert os.path.exists(bad)
