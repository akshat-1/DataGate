import torch
from torch.utils.data import DataLoader

for split in ["train", "val"]:
    loader = DataLoader(ds[split], batch_size=32, shuffle=(split == "train"))

loaders = {x: DataLoader(image_datasets[x], batch_size=4, shuffle=True, num_workers=4) for x in ["train", "val"]}
test_loader = DataLoader(test_set, batch_size=1, shuffle=False)
train_loader = DataLoader(train_set, batch_sampler=sampler)
