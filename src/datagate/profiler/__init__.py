"""DataLoader performance profiler (`datagate probe --profile`).

`instrument` runs inside the probe subprocess (it executes user code), `analyze` turns its compact timing
summary into LOADER_* findings in the parent, and `hints` derives concrete DataLoader settings.
"""
