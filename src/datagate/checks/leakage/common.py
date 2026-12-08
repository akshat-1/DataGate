"""Helpers shared by leakage detectors: split ordering, pair evidence."""

from __future__ import annotations

from datagate.checks.leakage.store import FingerprintStore
from datagate.core.models import Evidence


def pair_evidence(store: FingerprintStore, a: int, b: int, detail: str | None, thumbs: bool) -> Evidence:
    """Evidence for sample `b` (usually in the eval split) duplicated from sample `a`."""
    snip_b, snip_a = store.snippet(b), store.snippet(a)
    if snip_b is not None:
        detail = f"{detail} | {snip_b!r}" if detail else repr(snip_b)
        if snip_a is not None and snip_a != snip_b:
            detail += f" ~ {snip_a!r}"
    return Evidence(
        sample_id=store.sample_ids[b],
        split=store.split_of(b),
        detail=detail,
        related_sample_id=store.sample_ids[a],
        related_split=store.split_of(a),
        thumbnail=store.thumbnail(b) if thumbs else None,
        related_thumbnail=store.thumbnail(a) if thumbs else None,
    )


def split_pair_name(store: FingerprintStore, a_code: int, b_code: int) -> str:
    return f"{store.split_names[a_code]}<->{store.split_names[b_code]}"
