import pytest

from datagate.config.loader import resolve_config
from datagate.core.errors import ConfigError
from datagate.core.models import Severity


def test_presets(tmp_path):
    quick = resolve_config(None, {"preset": "quick"}, cwd=tmp_path)
    strict = resolve_config(None, {"preset": "strict"}, cwd=tmp_path)
    assert quick.fail_on == Severity.CRITICAL and quick.max_samples == 5000
    assert strict.fail_on == Severity.HIGH and strict.threshold("extreme_aspect_ratio") == 4.0
    assert "near_dups" not in quick.checks and "near_dups" in strict.checks


def test_yaml_and_cli_precedence(tmp_path):
    (tmp_path / ".datagate.yaml").write_text("preset: strict\nfail_on: WARN\nremote:\n  max_samples: 100\n")
    cfg = resolve_config(None, {"remote": {"max_samples": 7}}, cwd=tmp_path)
    assert cfg.preset == "strict" and cfg.fail_on == Severity.WARN and cfg.max_samples == 7


def test_full_stream_lifts_caps(tmp_path):
    cfg = resolve_config(None, {"remote": {"mode": "full-stream"}}, cwd=tmp_path)
    assert cfg.max_samples is None and cfg.max_download_bytes is None


@pytest.mark.parametrize("yaml_text", [
    "unknown_key: 1\n",
    "preset: extreme\n",
    "thresholds:\n  nope: 3\n",
    "checks:\n  disable: [NOT_A_RULE]\n",
    "remote:\n  hf_token: abc\n",
    "api_key: x\n",
])
def test_invalid_configs(tmp_path, yaml_text):
    (tmp_path / ".datagate.yaml").write_text(yaml_text)
    with pytest.raises(ConfigError):
        resolve_config(None, None, cwd=tmp_path)
