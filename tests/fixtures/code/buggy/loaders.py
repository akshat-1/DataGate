from torch.utils.data import DataLoader

from mydata import ImageDataset

train_ds = ImageDataset("train")
val_ds = ImageDataset("val")
train_loader = DataLoader(train_ds, batch_size=32)
val_loader = DataLoader(val_ds, batch_size=64, shuffle=True, drop_last=True)
