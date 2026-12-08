"""JSON report output (schema-versioned, deterministic field order)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from datagate.core.models import AuditReport


def to_json(report: AuditReport) -> str:
    return report.model_dump_json(indent=2) + "\n"


def write_json(report: AuditReport, path: Path) -> None:
    path.write_text(to_json(report), encoding="utf-8")


def report_json_schema() -> dict[str, Any]:
    return AuditReport.model_json_schema()


def load_report(path: Path) -> AuditReport:
    return AuditReport.model_validate(json.loads(path.read_text(encoding="utf-8")))
