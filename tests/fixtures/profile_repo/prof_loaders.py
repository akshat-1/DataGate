"""Loaders with known performance problems, for `probe --profile` tests (CPU only, small)."""

import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


def _burn(seconds):
    t = time.process_time()
    while time.process_time() - t < seconds:
        pass


class Base(Dataset):
    def __init__(self, n=256, transform=None, sleep=0.0, spike_every=0, grow_kb=0):
        self.n, self.transform, self.sleep = n, transform, sleep
        self.spike_every, self.grow_kb, self.cache = spike_every, grow_kb, []

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        if self.sleep:
            time.sleep(self.sleep)
        if self.spike_every and i % self.spike_every == self.spike_every - 1:
            time.sleep(0.15)
        if self.grow_kb:
            self.cache.append(b"x" * (self.grow_kb << 10))
        x = np.full((3, 8, 8), i % 7, dtype=np.float32)
        if self.transform is not None:
            x = self.transform(x)
        return torch.from_numpy(x), i % 3


class SlowTransform:
    def __call__(self, x):
        _burn(0.003)
        return x * 0.5


def slow_collate(batch):
    _burn(0.012)
    return torch.stack([b[0] for b in batch]), torch.tensor([b[1] for b in batch])


def slow_init(worker_id):
    time.sleep(0.8)


def get_loaders(kind="all"):
    loaders = {
        "io": DataLoader(Base(sleep=0.004), batch_size=8),
        "transform": DataLoader(Base(transform=SlowTransform()), batch_size=8),
        "collate": DataLoader(Base(), batch_size=8, collate_fn=slow_collate),
        "clean": DataLoader(Base(), batch_size=8),
        "spiky": DataLoader(Base(spike_every=24), batch_size=8),
        "memory": DataLoader(Base(n=512, grow_kb=384), batch_size=8, num_workers=1),
        "startup": DataLoader(Base(), batch_size=8, num_workers=2, worker_init_fn=slow_init),
    }
    if kind == "all":
        return loaders
    return {k: loaders[k] for k in kind.split(",")}
