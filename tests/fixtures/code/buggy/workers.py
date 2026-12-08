import argparse
import random

import numpy as np
from torch.utils.data import DataLoader, Dataset


class AugDataset(Dataset):
    def __init__(self, n):
        self.n = n
        self.rng = np.random.default_rng(0)

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        return self.rng.random(3) + i


class NoisyDataset(Dataset):
    def __len__(self):
        return 10

    def __getitem__(self, i):
        return np.random.rand(3) * random.random()


parser = argparse.ArgumentParser()
parser.add_argument("--num-workers", type=int, default=8)
args = parser.parse_args()

train_loader = DataLoader(AugDataset(100), batch_size=8, shuffle=True, num_workers=4)
noisy = NoisyDataset()
train_noisy_loader = DataLoader(noisy, batch_size=8, shuffle=True, num_workers=args.num_workers)
