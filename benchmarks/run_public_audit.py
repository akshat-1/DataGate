"""Opt-in, live: audit a public dataset and write a filled-in public-audit page.

    python benchmarks/run_public_audit.py URL --name NAME [--max-samples N]   # runs `datagate audit` (network)
    python benchmarks/run_public_audit.py --report report.json --name NAME   # only fills the template

Writes benchmarks/public_audits/NAME.md (and NAME.json for the report). Nothing here runs in the test suite.
"""

from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from pathlib import Path

from datagate.bench.public_audit import render_file

HERE = Path(__file__).resolve().parent / "public_audits"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("target", nargs="?", help="dataset URL or path to audit (live network access)")
    ap.add_argument("--report", type=Path, help="existing report JSON instead of auditing")
    ap.add_argument("--name", required=True, help="output file stem, e.g. imdb")
    ap.add_argument("--max-samples", type=int, default=20000)
    args = ap.parse_args()
    if not args.target and not args.report:
        ap.error("give a TARGET to audit or --report")
    report = args.report or HERE / f"{args.name}.json"
    cmd = ["datagate", "audit", args.target or "", "--max-samples", str(args.max_samples), "--out", str(report)]
    if args.target:
        proc = subprocess.run(cmd, check=False)
        if proc.returncode not in (0, 1):
            return proc.returncode
    page = render_file(report, HERE / "TEMPLATE.md", title=args.name,
                       command=shlex.join(cmd) if args.target else f"datagate audit <target> --out {report.name}")
    out = HERE / f"{args.name}.md"
    out.write_text(page, encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
