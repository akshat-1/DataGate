"""`audit --save-evidence`: previews captured while streaming a remote dataset, served by `datagate view`."""

from __future__ import annotations

import io
import json
import threading
import zipfile

import httpx
import numpy as np
import pyarrow as pa
import pytest
from PIL import Image

from datagate.cli.main import main
from datagate.viewer.server import load_report, make_server
from tests.support.fake_hosts import mount_hf_dataset
from tests.support.fixtures import parquet_bytes, tabular_table


def _png(seed: int, size: int = 400) -> bytes:
    arr = np.random.RandomState(seed).randint(0, 255, (size // 8, size // 8, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).resize((size, size), Image.NEAREST).save(buf, "PNG")
    return buf.getvalue()


def _image_zip() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as zf:
        for split, n in (("train", 10), ("val", 4)):
            for c in ("cat", "dog"):
                for i in range(n):
                    zf.writestr(f"ds/{split}/{c}/{c}{i}.png", _png(hash((split, c, i)) % 100_000))
        zf.writestr("ds/val/cat/leaked.png", _png(hash(("train", "cat", 3)) % 100_000))
    return buf.getvalue()


@pytest.fixture()
def image_remote(server, tmp_path):
    url = server.add("/imgs.zip", _image_zip())
    report, ev = tmp_path / "report.json", tmp_path / "evidence"
    code = main(["audit", url, "--full-stream", "--save-evidence", str(ev), "--out", str(report), "-q"])
    assert code in (0, 1)
    return url, report, ev


def test_image_previews_only_for_evidence(image_remote):
    _, report, ev = image_remote
    data = json.loads(report.read_text())
    dup = next(f for f in data["findings"] if f["rule_code"] == "EXACT_DUP_CROSS_SPLIT")
    pair = dup["evidence_samples"][0]
    index = json.loads((ev / "index.json").read_text())
    for sid in (pair["sample_id"], pair["related_sample_id"]):
        entry = index["samples"][sid]
        assert entry["kind"] == "image"
        with Image.open(ev / entry["file"]) as im:
            assert im.format == "JPEG" and max(im.size) <= 256
    assert not (ev / ".spool").exists()
    assert len(list((ev / "media").iterdir())) == len(index["samples"]) < index["samples_seen"]


def test_no_extra_download(server, image_remote, tmp_path):
    url, report, _ = image_remote
    plain = tmp_path / "plain.json"
    main(["audit", url, "--full-stream", "--no-cache", "--out", str(plain), "-q"])
    with_ev = json.loads(report.read_text())["remote"]["bytes_transferred"]
    without = json.loads(plain.read_text())["remote"]["bytes_transferred"]
    assert with_ev == without


def test_viewer_serves_remote_previews(image_remote, tmp_path):
    _, report, ev = image_remote
    # tamper: an index entry escaping the evidence folder must be refused
    idx = json.loads((ev / "index.json").read_text())
    (tmp_path / "secret.txt").write_text("TOP SECRET")
    data = load_report(report)
    dup = next(f for f in data["findings"] if f["rule_code"] == "EXACT_DUP_CROSS_SPLIT")
    victim = dup["evidence_samples"][0]["related_sample_id"]
    idx["samples"]["escape"] = {"split": "train", "kind": "text", "file": "../secret.txt"}
    data["findings"][0]["evidence_samples"].append({"sample_id": "escape", "split": "train"})
    (ev / "index.json").write_text(json.dumps(idx))
    srv, state, _ = make_server(data, None, tmp_path / "triage", evidence=ev)
    threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
    try:
        base = f"http://127.0.0.1:{srv.server_address[1]}"
        with httpx.Client(base_url=base, headers={"X-DataGate-Token": state.token}, timeout=10) as c:
            pair = c.get(f"/api/pair/{dup['finding_id']}/0").json()
            assert pair["related"]["sample_id"] == victim and pair["related"]["media_url"]
            r = c.get(pair["related"]["media_url"])
            assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"
            bad = c.get("/api/media", params={"sid": "escape"})
            assert bad.status_code == 404 and b"SECRET" not in bad.content
    finally:
        srv.shutdown()
        srv.server_close()


def test_tabular_row_previews_and_cap(server, monkeypatch, tmp_path):
    monkeypatch.setenv("HF_ENDPOINT", server.base)
    train = tabular_table(300, seed=1)
    test = pa.concat_tables([tabular_table(80, seed=2),
                             train.slice(0, 5).set_column(0, "id", pa.array([f"leak-{i}" for i in range(5)]))])
    mount_hf_dataset(server, "acme/rows", {"data/train-0.parquet": parquet_bytes(train),
                                            "data/test-0.parquet": parquet_bytes(test)})
    report, ev = tmp_path / "r.json", tmp_path / "ev"
    main(["audit", "hf://datasets/acme/rows", "--save-evidence", str(ev), "--out", str(report), "-q"])
    data = json.loads(report.read_text())
    dup = next(f for f in data["findings"] if f["rule_code"] == "TABULAR_ROW_DUP_CROSS_SPLIT")
    sid = dup["evidence_samples"][0]["sample_id"]
    index = json.loads((ev / "index.json").read_text())
    assert index["samples"][sid]["kind"] == "row"
    row = json.loads((ev / index["samples"][sid]["file"]).read_text())
    assert row["id"].startswith("leak-") and "label" in row
    # a tiny cap stops spooling early and says so
    ev2 = tmp_path / "ev2"
    main(["audit", "hf://datasets/acme/rows", "--save-evidence", str(ev2), "--evidence-max-mb", "0.001", "-q"])
    assert json.loads((ev2 / "index.json").read_text())["spool_full"] is True
    assert main(["audit", "hf://datasets/acme/rows", "--save-evidence", str(ev2), "--evidence-max-mb", "0", "-q"]) == 2
