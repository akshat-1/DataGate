"""Ctrl-C during a remote staging download exits 130 and leaves no temporary files."""

import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pytest

from tests.support.fixtures import image_zip


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX SIGINT delivery to a child process")
def test_sigint_cleans_up_staging(server):
    data = image_zip(classes=4, per_class=40)
    url = server.add("/slow/imgs.zip", data, range_ok=False, chunk_size=4096, stall_after=8192)
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[2])}
    proc = subprocess.Popen([sys.executable, "-m", "datagate", "audit", url, "-q"], env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    staged = []
    deadline = time.time() + 20
    while time.time() < deadline:
        staged = list(Path(tempfile.gettempdir()).glob(f"datagate-{proc.pid}-*"))
        if staged and any(server.log) and any(p.iterdir() for p in staged if p.exists()):
            break
        time.sleep(0.05)
    assert staged, "staging dir never appeared"
    proc.send_signal(signal.SIGINT)
    _out, err = proc.communicate(timeout=20)
    assert proc.returncode == 130, err.decode()
    assert not list(Path(tempfile.gettempdir()).glob(f"datagate-{proc.pid}-*"))
