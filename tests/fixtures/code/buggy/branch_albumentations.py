import albumentations as A
from albumentations.pytorch import ToTensorV2


def build_transforms(is_train: bool):
    if is_train:
        return A.Compose([A.RandomResizedCrop(size=(256, 256)), A.HorizontalFlip(p=0.5), A.Normalize(), ToTensorV2()])
    return A.Compose([A.Resize(256, 256), A.HorizontalFlip(p=0.5), A.Normalize(), ToTensorV2()])
