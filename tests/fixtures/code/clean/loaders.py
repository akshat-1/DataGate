import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


def seed_worker(worker_id):
    np.random.seed(torch.initial_seed() % 2**32)


class AugDataset(Dataset):
    def __len__(self):
        return 10

    def __getitem__(self, i):
        rng = np.random.default_rng(i)
        return rng.random(3)


def make_loaders(train_ds, val_ds, is_train=True):
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=4, worker_init_fn=seed_worker)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=4)
    any_loader = DataLoader(val_ds, shuffle=is_train)
    aug_loader = DataLoader(AugDataset(), num_workers=2, shuffle=True)
    return train_loader, val_loader, any_loader, aug_loader


class LitModule:
    def train_dataloader(self):
        return DataLoader(self.train_ds, batch_size=32, shuffle=True)

    def val_dataloader(self):
        return DataLoader(self.val_ds, batch_size=32)
