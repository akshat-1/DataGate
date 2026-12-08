"""A small PyTorch pipeline with realistic, seeded bugs (used by the end-to-end test).

Bugs: eval crop size differs from train, the dataset RNG is created once in __init__ and copied
into every worker, the validation set normalizes inside the dataset *and* in its transform,
one validation sample is NaN, and the validation sampler reshuffles on every pass.
"""

import numpy as np
import torch
import torchvision.transforms.v2 as T
from torch.utils.data import DataLoader, Dataset, RandomSampler

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

train_tf = T.Compose([T.RandomResizedCrop(32, antialias=True), T.RandomHorizontalFlip(), T.Normalize(MEAN, STD)])
val_tf = T.Compose([T.Resize(40, antialias=True), T.CenterCrop(36), T.Normalize(MEAN, STD)])


class SyntheticImages(Dataset):
    def __init__(self, n, transform, normalize_inside=False, nan_index=None):
        self.n = n
        self.transform = transform
        self.normalize_inside = normalize_inside
        self.nan_index = nan_index
        self.rng = np.random.default_rng(0)

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        g = torch.Generator().manual_seed(i)
        x = torch.rand(3, 48, 48, generator=g)
        x = x * float(0.9 + 0.1 * self.rng.random())  # "augmentation" drawn from the shared RNG
        if self.normalize_inside:
            x = T.functional.normalize(x, MEAN, STD)
        x = self.transform(x)
        if i == self.nan_index:
            x[0, 0, 0] = float("nan")
        return x, i % 4


def get_loaders(n_train=96, n_val=48):
    train_ds = SyntheticImages(n_train, train_tf)
    val_ds = SyntheticImages(n_val, val_tf, normalize_inside=True, nan_index=5)
    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=16, sampler=RandomSampler(val_ds))
    return {"train": train_loader, "val": val_loader}
