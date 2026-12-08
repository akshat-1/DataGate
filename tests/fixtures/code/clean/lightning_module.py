import albumentations as A
import torchvision.transforms as T
from torch.utils.data import DataLoader


class DM:
    def setup(self):
        self.train_tf = T.Compose([T.RandomCrop(32, padding=4), T.RandomHorizontalFlip(), T.ToTensor(), T.Normalize((0.49, 0.48, 0.44), (0.25, 0.24, 0.26))])
        self.test_tf = T.Compose([T.ToTensor(), T.Normalize((0.49, 0.48, 0.44), (0.25, 0.24, 0.26))])

    def train_dataloader(self):
        return DataLoader(self.train_ds, batch_size=128, shuffle=True, num_workers=4)

    def test_dataloader(self):
        return DataLoader(self.test_ds, batch_size=256, num_workers=4)

    def predict_dataloader(self):
        return DataLoader(self.test_ds, batch_size=256)


def get_aug(phase):
    if phase == "train":
        return A.Compose([A.RandomResizedCrop(size=(224, 224)), A.Normalize()])
    elif phase == "valid":
        return A.Compose([A.Resize(224, 224), A.Normalize()])
