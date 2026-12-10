"""Browser walkthrough of `datagate view` in headless Chrome, driven over the DevTools protocol.

Covers the manual checklist: filtering and j/k navigation, image pairs with the overlay slider, a/r triage,
text-diff highlighting, the label-suspect queue (decisions survive a reload), distribution charts and Export.
It also asserts no CSP violations / console errors, no injected markup from report text, and that the page
only talks to 127.0.0.1. Skipped when no Chrome/Chromium binary is available.
"""

from __future__ import annotations

import asyncio
import base64
import glob
import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from datagate.cli.main import main
from datagate.viewer.server import make_server

websockets = pytest.importorskip("websockets")


def _find_chrome() -> str | None:
    env = os.environ.get("DATAGATE_CHROME")
    if env and Path(env).exists():
        return env
    for name in ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser", "chrome"):
        p = shutil.which(name)
        if p:
            return p
    for p in ("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
              r"C:\Program Files\Google\Chrome\Application\chrome.exe",
              r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"):
        if Path(p).exists():
            return p
    cached = sorted(glob.glob(os.path.expanduser("~/.cache/ms-playwright/chromium-*/chrome-linux64/chrome")))
    return cached[-1] if cached else None


CHROME = _find_chrome()
pytestmark = [pytest.mark.browser, pytest.mark.timeout(240),
              pytest.mark.skipif(CHROME is None, reason="no Chrome/Chromium binary (set DATAGATE_CHROME)")]

XSS = '<img src=x onerror="window.__xss=1">'


def _img(path: Path, seed: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.random.RandomState(seed).randint(0, 255, (12, 12, 3), dtype=np.uint8)
    Image.fromarray(arr).resize((48, 48), Image.NEAREST).save(path)


def _dataset_and_report(root: Path) -> tuple[Path, dict]:
    ds = root / "ds"
    for split, n in (("train", 10), ("val", 4)):
        for cls in ("cat", "dog"):
            for i in range(n):
                _img(ds / split / cls / f"{cls}{i}.png", (hash((split, cls, i)) % 50_000) + (0 if split == "train" else 60_000))
    shutil.copy(ds / "train" / "cat" / "cat1.png", ds / "val" / "cat" / "copy.png")
    shutil.copy(ds / "train" / "dog" / "dog2.png", ds / "val" / "dog" / "copy.png")
    out = root / "report.json"
    assert main(["audit", str(ds), "--out", str(out), "-q"]) in (0, 1)
    report = json.loads(out.read_text())
    # text pair + label suspects + hostile text, appended to exercise the UI (the viewer only reads JSON)
    (ds / "notes").mkdir()
    (ds / "notes" / "a.txt").write_text("the quick brown fox jumps over the lazy dog near the river bank")
    (ds / "notes" / "b.txt").write_text("the quick brown fox leaps over the lazy cat near the river bank")
    base = report["findings"][0]
    report["findings"] += [
        {**base, "finding_id": "textpair", "rule_code": "NEAR_DUP_TEXT_CROSS_SPLIT", "severity": "HIGH",
         "category": "leakage", "summary": "near-duplicate text " + XSS, "details": {},
         "evidence_samples": [{"sample_id": "notes/b.txt", "split": "val", "related_sample_id": "notes/a.txt",
                               "related_split": "train", "detail": "jaccard 0.71 " + XSS}]},
        {**base, "finding_id": "suspects", "rule_code": "SUSPECTED_LABEL_ERROR", "severity": "WARN",
         "category": "distribution", "summary": "2 samples look mislabeled",
         "evidence_samples": [{"sample_id": "train/cat/cat4.png", "split": "train"}],
         "details": {"classes": ["cat", "dog"], "suspects": [
             {"sample_id": "train/cat/cat4.png", "split": "train", "given": "cat", "suggested": "dog",
              "p_given": 0.08, "p_suggested": 0.9, "margin": -0.82},
             {"sample_id": "train/dog/dog5.png", "split": "train", "given": "dog", "suggested": "cat",
              "p_given": 0.12, "p_suggested": 0.8, "margin": -0.68}]}},
    ]
    return ds, report


class Page:
    """Minimal CDP client for one page target."""

    def __init__(self, ws) -> None:
        self.ws, self.next_id = ws, 0
        self.pending: dict[int, asyncio.Future] = {}
        self.events: list[dict] = []
        self.reader = asyncio.create_task(self._read())

    async def _read(self) -> None:
        async for raw in self.ws:
            msg = json.loads(raw)
            if "id" in msg and msg["id"] in self.pending:
                self.pending.pop(msg["id"]).set_result(msg)
            elif "method" in msg:
                self.events.append(msg)

    async def send(self, method: str, **params):
        self.next_id += 1
        fut = asyncio.get_running_loop().create_future()
        self.pending[self.next_id] = fut
        await self.ws.send(json.dumps({"id": self.next_id, "method": method, "params": params}))
        msg = await asyncio.wait_for(fut, 30)
        if "error" in msg:
            raise RuntimeError(f"{method}: {msg['error']}")
        return msg.get("result", {})

    async def js(self, expr: str):
        res = await self.send("Runtime.evaluate", expression=expr, awaitPromise=True, returnByValue=True)
        if "exceptionDetails" in res:
            raise RuntimeError(f"JS error in {expr!r}: {res['exceptionDetails']}")
        return res["result"].get("value")

    async def wait(self, expr: str, timeout: float = 10.0):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            v = await self.js(expr)
            if v:
                return v
            await asyncio.sleep(0.05)
        state = await self.js("JSON.stringify({list: document.querySelectorAll('#list li').length, "
                              "sel: document.querySelectorAll('#list li.sel').length, "
                              "toast: document.getElementById('toast').textContent, "
                              "detail: document.getElementById('detail').innerText.slice(0, 300)})")
        logs = [e["params"] for e in self.events if e["method"] in ("Log.entryAdded", "Runtime.exceptionThrown",
                                                                   "Runtime.consoleAPICalled")]
        raise AssertionError(f"timed out waiting for: {expr}\npage: {state}\nlogs: {str(logs)[:1500]}")

    async def key(self, k: str) -> None:
        for kind in ("keyDown", "keyUp"):
            await self.send("Input.dispatchKeyEvent", type=kind, key=k, text=k if kind == "keyDown" else "",
                            code=f"Key{k.upper()}", windowsVirtualKeyCode=ord(k.upper()))
        await asyncio.sleep(0.05)


async def _walkthrough(url: str, port: int, shots: Path) -> dict:
    with urllib_open(f"http://127.0.0.1:{port}/json/list") as fh:
        target = next(t for t in json.load(fh) if t["type"] == "page")
    async with websockets.connect(target["webSocketDebuggerUrl"], max_size=50_000_000) as ws:
        p = Page(ws)
        for domain in ("Page", "Runtime", "Log", "Network"):
            await p.send(f"{domain}.enable")
        await p.send("Page.navigate", url=url)
        n = await p.wait("document.querySelectorAll('#list li').length")
        out: dict = {"findings_listed": n}

        # filter by text, then by severity
        await p.js("(()=>{const q=document.getElementById('q'); q.value='EXACT_DUP';"
                   "q.dispatchEvent(new Event('input')); return 1})()")
        out["filtered"] = await p.js("document.querySelectorAll('#list li').length")
        await p.js("(()=>{const q=document.getElementById('q'); q.value='';"
                   "q.dispatchEvent(new Event('input')); return 1})()")
        await p.js("(()=>{const c=document.querySelector('#sev-filters input[value=WARN]'); c.click(); return 1})()")
        out["warn_hidden"] = await p.js("[...document.querySelectorAll('#list .sev')].every(e=>e.textContent!=='WARN')")
        await p.js("document.querySelector('#sev-filters input[value=WARN]').click()")

        # j/k navigation
        await p.wait("!!document.querySelector('#list li.sel')")
        first = await p.js("document.querySelector('#list li.sel .rule').textContent")
        await p.key("j")
        second = await p.wait("(()=>{const s=document.querySelector('#list li.sel .rule').textContent;"
                              f"return s!=={json.dumps(first)} && s}})()")
        await p.key("k")
        out["jk"] = [first, second, await p.wait("document.querySelector('#list li.sel .rule').textContent")]

        # image pair: both images decoded, overlay slider present; triage with a / r
        idx = await p.js("[...document.querySelectorAll('#list li .rule')].findIndex(e=>e.textContent==='EXACT_DUP_CROSS_SPLIT')")
        await p.js(f"document.querySelectorAll('#list li')[{idx}].click()")
        await p.wait("(document.querySelector('#detail h2')||{}).textContent==='HIGHEXACT_DUP_CROSS_SPLIT'"
                     " && document.querySelectorAll('#pairbox .side .sid').length===2")
        await p.wait("[...document.querySelectorAll('#pairbox .side img')].filter(i=>i.complete&&i.naturalWidth>0).length===2")
        out["overlay"] = await p.wait("!!document.querySelector('#pairbox .compare input, #pairbox input[type=range]')")
        sid = await p.wait("(()=>{const s=document.querySelectorAll('#pairbox .side .sid');"
                           "return s.length===2 && s[1].textContent})()")
        await p.key("a")
        out["excluded"] = await p.wait("(()=>{const d=JSON.parse(localStorage.getItem(Object.keys(localStorage)"
                                       ".find(k=>k.startsWith('datagate-view'))));"
                                       f"return d.exclude[{json.dumps(sid)}] ? 1 : 0}})()")
        out["excluded_sid"] = sid
        await p.send("Page.captureScreenshot")  # exercise rendering; saved below

        # text pair: differing words highlighted, hostile text inert
        idx = await p.js("[...document.querySelectorAll('#list li .rule')].findIndex(e=>e.textContent==='NEAR_DUP_TEXT_CROSS_SPLIT')")
        await p.js(f"document.querySelectorAll('#list li')[{idx}].click()")
        marks = await p.wait("(()=>{const m=[...document.querySelectorAll('#pairbox mark')].map(e=>e.textContent);"
                             "return m.length>=2 && m})()")
        out["marks"] = sorted(set(marks))
        shot = await p.send("Page.captureScreenshot")
        (shots / "pairs.png").write_bytes(base64.b64decode(shot["data"]))

        # label suspects: relabel with 'a', exclude with 'x'; decisions survive a reload
        await p.js("document.querySelector('[data-tab=suspects]').click()")
        await p.wait("document.querySelectorAll('#sus tr').length===2")
        await p.key("a")
        await p.key("x")
        await p.send("Page.reload")
        await p.wait("document.querySelectorAll('#sus tr').length===2")
        out["suspect_decisions"] = await p.js("[...document.querySelectorAll('#sus tr')].map(r=>r.lastChild.textContent)")

        # charts
        await p.js("document.querySelector('[data-tab=charts]').click()")
        out["charts"] = await p.wait("document.querySelectorAll('#charts svg').length")

        # export
        await p.js("document.getElementById('export').click()")
        out["toast"] = await p.wait("(()=>{const t=document.getElementById('toast').textContent;"
                                    "return t.startsWith('wrote') && t})()")
        shot = await p.send("Page.captureScreenshot")
        (shots / "export.png").write_bytes(base64.b64decode(shot["data"]))

        out["xss"] = await p.js("window.__xss || document.querySelectorAll('#list img, #detail img[src=x]').length")
        out["console_errors"] = [e["params"]["entry"]["text"] for e in p.events
                                 if e["method"] == "Log.entryAdded" and e["params"]["entry"]["level"] == "error"]
        out["exceptions"] = [e for e in p.events if e["method"] == "Runtime.exceptionThrown"]
        out["hosts"] = sorted({e["params"]["request"]["url"].split("/")[2] for e in p.events
                               if e["method"] == "Network.requestWillBeSent"
                               and e["params"]["request"]["url"].startswith("http")})
        p.reader.cancel()
        return out


def urllib_open(url: str):
    import urllib.request

    return urllib.request.urlopen(url, timeout=10)


def test_viewer_browser_walkthrough(tmp_path):
    ds, report = _dataset_and_report(tmp_path)
    server, _state, url = make_server(report, ds, tmp_path / "triage")
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
    profile = Path(tempfile.mkdtemp(prefix="dg-chrome-", dir=tmp_path))
    proc = subprocess.Popen([CHROME, "--headless=new", "--remote-debugging-port=0", f"--user-data-dir={profile}",
                             "--no-first-run", "--no-default-browser-check", "--disable-gpu", "--no-sandbox",
                             "--disable-background-networking", "--disable-component-update",
                             "--disable-sync", "--window-size=1280,900", "about:blank"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        port_file = profile / "DevToolsActivePort"
        deadline = time.time() + 30
        port = None
        while port is None and time.time() < deadline:
            try:  # Windows: Chrome holds the file locked (or half-written) for a moment after creating it
                port = int(port_file.read_text().split()[0])
            except (OSError, ValueError, IndexError):
                time.sleep(0.1)
        assert port is not None, "Chrome did not start"
        shots = Path(os.environ.get("DATAGATE_BROWSER_SHOTS") or tmp_path)  # set to keep screenshots
        shots.mkdir(parents=True, exist_ok=True)
        out = asyncio.run(_walkthrough(url, port, shots))
    finally:
        proc.terminate()
        try:
            proc.wait(10)
        except subprocess.TimeoutExpired:
            proc.kill()
        server.shutdown()
        server.server_close()

    assert out["findings_listed"] == len(report["findings"])
    assert out["filtered"] == 1 and out["warn_hidden"]
    assert out["jk"][0] == out["jk"][2] != out["jk"][1]
    assert out["overlay"] and out["excluded"] == 1
    assert {"leaps", "cat"} <= set(out["marks"]) and {"jumps", "dog"} <= set(out["marks"])
    assert out["suspect_decisions"] == ["relabel → dog", "exclude"]
    assert out["charts"] == 2
    assert out["toast"].startswith("wrote")
    assert not out["xss"]
    assert not out["console_errors"] and not out["exceptions"], (out["console_errors"], out["exceptions"])
    assert out["hosts"] and all(h.startswith("127.0.0.1:") for h in out["hosts"]), out["hosts"]
    ex = json.loads((tmp_path / "triage" / "exclude_ids.json").read_text())
    assert out["excluded_sid"] in ex["exclude"] and "train/dog/dog5.png" in ex["exclude"]
    rows = (tmp_path / "triage" / "relabel_suggestions.csv").read_text().splitlines()
    assert rows[1] == "train/cat/cat4.png,train,cat,dog"
