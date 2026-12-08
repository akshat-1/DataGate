"""Deterministic bounded sample per split: keep the `cap` samples with the smallest seeded id hash.

Uniform over the split regardless of file order (unlike first-N), reproducible across runs, and it only
encodes samples that can still enter the sample, so cost stays near cap * (1 + ln(n / cap)).
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class Item:
    gidx: int  # global observation index (== FingerprintStore row)
    sample_id: str
    label: Any
    snippet: str | None
    vec: np.ndarray | None = None  # embedding (float16) or None for tabular rows
    row: dict[str, Any] | None = None  # raw feature values (tabular)
    tokens: int = 0


class BottomK:
    def __init__(self, cap: int) -> None:
        self.cap = cap
        self.seen = 0
        self._heap: list[tuple[int, int]] = []  # (-priority, gidx) max-heap
        self._items: dict[tuple[int, int], Item] = {}

    def wants(self, priority: int) -> bool:
        return len(self._heap) < self.cap or priority < -self._heap[0][0]

    def add(self, priority: int, item: Item) -> None:
        key = (priority, item.gidx)
        if len(self._heap) < self.cap:
            heapq.heappush(self._heap, (-priority, item.gidx))
        elif priority < -self._heap[0][0]:
            neg, g = heapq.heapreplace(self._heap, (-priority, item.gidx))
            self._items.pop((-neg, g), None)
        else:
            return
        self._items[key] = item

    @property
    def complete(self) -> bool:
        return self.seen <= self.cap

    def items(self) -> list[Item]:
        return [self._items[k] for k in sorted(self._items, key=lambda k: k[1])]
