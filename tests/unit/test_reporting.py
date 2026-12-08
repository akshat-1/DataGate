import json

import jsonschema

from datagate.core.engine import run_audit
from datagate.core.models import AuditReport
from datagate.reporting.html import render_html
from datagate.reporting.json_out import report_json_schema, to_json
from datagate.reporting.sarif import to_sarif

# Minimal structural subset of the SARIF 2.1.0 schema (the full schema is not vendored to stay offline).
SARIF_SUBSET = {
    "type": "object",
    "required": ["version", "runs"],
    "properties": {
        "version": {"const": "2.1.0"},
        "runs": {"type": "array", "minItems": 1, "items": {
            "type": "object", "required": ["tool", "results"],
            "properties": {
                "tool": {"type": "object", "required": ["driver"], "properties": {"driver": {
                    "type": "object", "required": ["name", "rules"],
                    "properties": {"rules": {"type": "array", "items": {
                        "type": "object", "required": ["id", "shortDescription"]}}}}}},
                "results": {"type": "array", "items": {
                    "type": "object", "required": ["ruleId", "level", "message", "locations"],
                    "properties": {
                        "level": {"enum": ["error", "warning", "note", "none"]},
                        "message": {"type": "object", "required": ["text"]},
                        "locations": {"type": "array", "items": {"type": "object", "required": ["physicalLocation"]}},
                    }}},
            }}},
    },
}


def _report(tmp_path, cfg_factory):
    (tmp_path / "train.csv").write_text("f,c,label\n1,k,a\nnan,k,\n3,k,<script>alert(1)</script>\n")
    (tmp_path / "test.csv").write_text("f,label,extra\n1,a,1\n")
    return run_audit(str(tmp_path), cfg_factory())


def test_json_roundtrip_and_schema(tmp_path, cfg_factory):
    report = _report(tmp_path, cfg_factory)
    data = json.loads(to_json(report))
    jsonschema.validate(data, report_json_schema())
    assert AuditReport.model_validate(data) == report


def test_sarif_structure(tmp_path, cfg_factory):
    sarif = to_sarif(_report(tmp_path, cfg_factory))
    jsonschema.validate(sarif, SARIF_SUBSET)
    rule_ids = [r["id"] for r in sarif["runs"][0]["tool"]["driver"]["rules"]]
    assert all(res["ruleId"] in rule_ids for res in sarif["runs"][0]["results"])


def test_html_is_offline_and_escaped(tmp_path, cfg_factory):
    import re

    html = render_html(_report(tmp_path, cfg_factory))
    assert not re.search(r'(src|href)\s*=\s*["\']?(https?:)?//', html)
    assert "<script>alert(1)</script>" not in html
    assert 'id="coverage-badge"' in html and "Local Full Scan" in html


def test_report_is_deterministic(tmp_path, cfg_factory):
    a = _report(tmp_path, cfg_factory)
    b = _report(tmp_path, cfg_factory)
    strip = lambda r: r.model_copy(update={"perf": {}})  # noqa: E731
    assert to_json(strip(a)) == to_json(strip(b))
