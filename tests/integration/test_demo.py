import json
import sys
import time

from datagate.cli.main import main
from datagate.core.models import AuditReport
from datagate.demo.expected import EXPECTED


def test_demo_end_to_end_under_10s(tmp_path):
    t0 = time.perf_counter()
    code = main(["demo", "--check", "--quiet", "--out-dir", str(tmp_path)])
    elapsed = time.perf_counter() - t0
    assert code == 0
    # 10 s target on Linux; hosted macOS/Windows runners are much slower at process and file creation
    assert elapsed < (10 if sys.platform.startswith("linux") else 45), f"demo took {elapsed:.1f}s"
    for name, expected in EXPECTED.items():
        report = AuditReport.model_validate(json.loads((tmp_path / f"demo-{name}.json").read_text()))
        assert expected <= {f.rule_code for f in report.findings}
        html = (tmp_path / f"demo-{name}.html").read_text()
        assert "Local Full Scan" in html and "/tmp/" not in html


def test_clean_demo_fixtures_have_no_high_findings(tmp_path, cfg_factory):
    from datagate.core.engine import run_audit
    from datagate.demo.generate import make_all

    for path in make_all(tmp_path, buggy=False).values():
        report = run_audit(str(path), cfg_factory())
        bad = [f for f in report.findings if f.severity.rank >= 2]
        assert not bad, [(f.rule_code, f.summary) for f in bad]


def test_semantic_demo_catches_seeded_bugs_offline(tmp_path):
    from datagate.demo.expected import EXPECTED_SEMANTIC

    assert main(["demo", "--check", "--semantic", "--quiet", "--out-dir", str(tmp_path)]) == 0
    for name, expected in EXPECTED_SEMANTIC.items():
        report = AuditReport.model_validate(json.loads((tmp_path / f"demo-{name}.json").read_text()))
        assert expected <= {f.rule_code for f in report.findings}
