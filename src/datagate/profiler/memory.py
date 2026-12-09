"""Process RSS without hard dependencies: psutil when installed, /proc on Linux, else getrusage peak."""

from __future__ import annotations

import os
import sys


def current_rss_bytes(pid: int | None = None) -> int | None:
    pid = pid or os.getpid()
    try:
        import psutil

        return int(psutil.Process(pid).memory_info().rss)
    except Exception:  # psutil missing or process gone
        pass
    try:
        with open(f"/proc/{pid}/status", encoding="ascii") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    if pid == os.getpid():
        try:
            import resource

            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            return int(peak if sys.platform == "darwin" else peak * 1024)
        except Exception:  # Windows has no resource module
            return None
    return None
