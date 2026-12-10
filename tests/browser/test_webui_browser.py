"""Browser walkthrough of `datagate ui` in headless Chrome: pick a folder with the built-in browser, run an
audit from the form, read the results, filter findings, switch to a code check and a link. Asserts no CSP
violations / console errors, no markup injected from dataset names, and that the page only talks to 127.0.0.1.
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from datagate.webui.server import make_server
from tests.browser.test_viewer_browser import CHROME, Page, urllib_open

websockets = pytest.importorskip("websockets")
pytestmark = [pytest.mark.browser, pytest.mark.timeout(240),
              pytest.mark.skipif(CHROME is None, reason="no Chrome/Chromium binary (set DATAGATE_CHROME)")]

# hostile folder name shown by the folder browser; Windows forbids < > " in names, so use what it allows
XSS_DIR = ("x' onmouseover='window.__xss=1' &amp; {{x}}" if sys.platform == "win32"
           else '<img src=x onerror="window.__xss=1">')
FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "code"


def _dataset(root: Path) -> Path:
    ds = root / "pets"
    rng = np.random.RandomState(0)
    for split, n in (("train", 12), ("test", 5)):
        for cls in ("cat", "dog"):
            d = ds / split / cls
            d.mkdir(parents=True)
            for i in range(n):
                arr = rng.randint(0, 255, (12, 12, 3), dtype=np.uint8)
                Image.fromarray(arr).resize((48, 48), Image.NEAREST).save(d / f"{cls}{i}.png")
    (ds / "test" / "cat" / "leak.png").write_bytes((ds / "train" / "cat" / "cat3.png").read_bytes())
    (ds / "train" / "dog" / "broken.png").write_bytes(b"\x89PNG\r\n\x1a\nnot really")
    (root / XSS_DIR.replace("/", "_")).mkdir()
    return ds


def _js_str(s: str) -> str:
    return json.dumps(s)


async def _walkthrough(url: str, port: int, root: Path, ds: Path, shots: Path) -> dict:
    with urllib_open(f"http://127.0.0.1:{port}/json/list") as fh:
        target = next(t for t in json.load(fh) if t["type"] == "page")
    out: dict = {}
    async with websockets.connect(target["webSocketDebuggerUrl"], max_size=50_000_000) as ws:
        p = Page(ws)
        for domain in ("Page", "Runtime", "Log", "Network"):
            await p.send(f"{domain}.enable")
        await p.send("Page.navigate", url=url)
        await p.wait("document.getElementById('version').textContent.startsWith('v')")
        out["welcome"] = await p.js("!document.getElementById('welcome').classList.contains('hidden')")

        # folder browser: open at root, see the hostile name as text, open 'pets', select it
        await p.js(f"document.getElementById('folder-input').value={_js_str(str(root))}")
        await p.js("document.querySelector('[data-browse=folder-input]').click()")
        await p.wait("!document.getElementById('browser').classList.contains('hidden') && "
                     "document.querySelectorAll('#browser-list li.dir').length>=2")
        out["listed"] = await p.js("[...document.querySelectorAll('#browser-list li.dir')].map(l=>l.textContent)")
        await p.js("(()=>{const li=[...document.querySelectorAll('#browser-list li.dir')].find(l=>l.textContent.endsWith('pets'));"
                   "li.dispatchEvent(new MouseEvent('dblclick',{bubbles:true}))})()")
        await p.wait(f"document.getElementById('browser-path').value==={_js_str(str(ds))}")
        out["children"] = await p.js("[...document.querySelectorAll('#browser-list li.dir')].map(l=>l.textContent.slice(3))")
        await p.js("document.getElementById('browser-select').click()")
        out["picked"] = await p.js("document.getElementById('folder-input').value")
        out["detect"] = await p.wait("(()=>{const d=document.getElementById('detect');"
                                     "return !d.classList.contains('hidden') && d.textContent})()")

        # run the audit from the form and wait for the results
        await p.js("document.getElementById('run-btn').click()")
        await p.wait("!document.getElementById('results').classList.contains('hidden')", timeout=120)
        out["verdict"] = await p.js("document.querySelector('#verdict .v-title').textContent")
        out["rules"] = await p.js("[...document.querySelectorAll('#findings .finding .mono')].map(e=>e.textContent.split(' · ')[0])")
        out["splits"] = await p.js("[...document.querySelectorAll('table.splits tbody td:first-child')].map(e=>e.textContent)")
        out["bars"] = await p.js("document.querySelectorAll('#labels .bar-row').length")
        out["bar_width"] = await p.js("document.querySelector('#labels .bar-fill').style.width")
        out["dl"] = await p.js("document.getElementById('dl-html').getAttribute('href')")
        shot = await p.send("Page.captureScreenshot")
        (shots / "ui-results.png").write_bytes(base64.b64decode(shot["data"]))

        # filters: search narrows the list
        await p.js("(()=>{const s=document.getElementById('f-search'); s.value='corrupt'; s.dispatchEvent(new Event('input'))})()")
        out["filtered"] = await p.js("document.querySelectorAll('#findings .finding').length")
        await p.js("(()=>{const s=document.getElementById('f-search'); s.value=''; s.dispatchEvent(new Event('input'))})()")

        # code check from the 'Code only' tab
        await p.js("document.querySelector('[data-src=code]').click()")
        await p.js(f"document.getElementById('code-only-input').value={_js_str(str(FIXTURES / 'buggy'))}")
        await p.js("document.getElementById('run-btn').click()")
        await p.wait("document.getElementById('res-title').textContent.startsWith('Code check')", timeout=120)
        await p.wait("!document.getElementById('results').classList.contains('hidden')", timeout=120)
        out["code_tiles"] = await p.js("[...document.querySelectorAll('#tiles .t-lbl')].map(e=>e.textContent)")
        out["history"] = await p.js("document.querySelectorAll('#history li').length")

        # link tab: detection of a Hugging Face URL; bad input shows a form error, not a crash
        await p.js("document.querySelector('[data-src=link]').click()")
        await p.js("document.querySelector('.chip').click()")
        out["link_detect"] = await p.wait("(()=>{const t=document.getElementById('detect').textContent;"
                                          "return t.includes('Hugging Face') && t})()")
        await p.js("document.querySelector('[data-src=folder]').click()")
        await p.js(f"document.getElementById('folder-input').value={_js_str(str(root / 'missing'))}")
        await p.js("document.getElementById('run-btn').click()")
        out["form_error"] = await p.wait("(()=>{const e=document.getElementById('form-error');"
                                         "return !e.classList.contains('hidden') && e.textContent})()")

        # reopen the first run from history
        await p.js("document.querySelectorAll('#history li')[1].click()")
        await p.wait("document.getElementById('res-title').textContent.startsWith('Dataset audit')")

        out["xss"] = await p.js("window.__xss || 0")
        out["console_errors"] = [e["params"]["entry"]["text"] for e in p.events
                                 if e["method"] == "Log.entryAdded" and e["params"]["entry"]["level"] == "error"]
        out["exceptions"] = [e for e in p.events if e["method"] == "Runtime.exceptionThrown"]
        out["hosts"] = sorted({e["params"]["request"]["url"].split("/")[2] for e in p.events
                               if e["method"] == "Network.requestWillBeSent"
                               and e["params"]["request"]["url"].startswith("http")})
    return out


def test_webui_browser_walkthrough(tmp_path):
    tmp_path = tmp_path.resolve()  # the folder browser shows resolved paths (macOS: /var -> /private/var)
    ds = _dataset(tmp_path)
    server, state, url = make_server()
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
    profile = Path(tempfile.mkdtemp(prefix="dg-chrome-", dir=tmp_path))
    proc = subprocess.Popen([CHROME, "--headless=new", "--remote-debugging-port=0", f"--user-data-dir={profile}",
                             "--no-first-run", "--no-default-browser-check", "--disable-gpu", "--no-sandbox",
                             "--disable-background-networking", "--disable-component-update",
                             "--disable-sync", "--window-size=1366,900", "about:blank"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        port_file = profile / "DevToolsActivePort"
        deadline = time.time() + 30
        port = None
        while port is None and time.time() < deadline:
            try:
                port = int(port_file.read_text().split()[0])
            except (OSError, ValueError, IndexError):
                time.sleep(0.1)
        assert port is not None, "Chrome did not start"
        shots = Path(os.environ.get("DATAGATE_BROWSER_SHOTS") or tmp_path)
        shots.mkdir(parents=True, exist_ok=True)
        out = asyncio.run(_walkthrough(url, port, tmp_path, ds, shots))
    finally:
        proc.terminate()
        try:
            proc.wait(10)
        except subprocess.TimeoutExpired:
            proc.kill()
        server.shutdown()
        server.server_close()
        state.pool.shutdown(wait=True)

    assert out["welcome"]
    assert any(XSS_DIR.replace("/", "_") in name for name in out["listed"]) and not out["xss"]
    assert set(out["children"]) == {"test", "train"}
    assert out["picked"] == str(ds) and "Local folder" in out["detect"]
    assert "serious" in out["verdict"]
    assert {"CORRUPT_IMAGE", "EXACT_DUP_CROSS_SPLIT"} <= set(out["rules"]), out["rules"]
    assert out["splits"] == ["test", "train"] or set(out["splits"]) == {"test", "train"}
    assert out["bars"] == 2 and out["bar_width"].endswith("%")
    assert "/download?format=html&token=" in out["dl"]
    assert out["filtered"] == 1
    assert "Python files checked" in out["code_tiles"] and out["history"] == 2
    assert "does not exist" in out["form_error"]
    errors = [e for e in out["console_errors"] if "status of 400" not in e]  # the deliberate bad-path run
    assert not errors and not out["exceptions"], (errors, out["exceptions"])
    assert out["hosts"] and all(h.startswith("127.0.0.1:") for h in out["hosts"]), out["hosts"]
