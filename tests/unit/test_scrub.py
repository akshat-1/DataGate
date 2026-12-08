import logging

from hypothesis import given
from hypothesis import strategies as st

from datagate.core.scrub import ScrubFilter, register_secret, scrub_text, scrub_url


def test_scrub_url_redacts_query_and_userinfo():
    out = scrub_url("https://alice:hunter2@host.io:8443/p/a.csv?X-Amz-Signature=abc&token=t0k&id=42")
    assert "hunter2" not in out and "alice" not in out
    assert "abc" not in out and "t0k" not in out
    assert "id=42" in out and out.startswith("https://host.io:8443/p/a.csv")


def test_registered_secrets_are_redacted_everywhere():
    register_secret("hf_SuperSecretToken123")
    assert "hf_SuperSecretToken123" not in scrub_text("auth failed for hf_SuperSecretToken123 at https://x.io/?a=1")


def test_log_filter(caplog):
    register_secret("kaggle-key-987654")
    logger = logging.getLogger("datagate.test")
    logger.addFilter(ScrubFilter())
    with caplog.at_level(logging.WARNING):
        logger.warning("fetch %s with %s", "https://h.io/f?sig=zzz", "kaggle-key-987654")
    assert "zzz" not in caplog.text and "kaggle-key-987654" not in caplog.text


@given(st.text(max_size=100), st.text(alphabet="abcdefghijklmnop0123456789", min_size=6, max_size=20))
def test_query_values_never_survive(path, secret):
    url = f"https://example.org/{path.replace('?', '')}?token={secret}"
    assert f"token={secret}" not in scrub_url(url)
