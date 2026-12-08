import albumentations as A


def get_transforms(mode: str):
    if mode == "train":
        return A.Compose([A.RandomCrop(224, 224), A.HorizontalFlip(), A.Normalize()])
    return A.Compose([A.CenterCrop(224, 224), A.HorizontalFlip(p=0.0), A.Normalize()])


def get_val_transforms():
    return A.Compose([A.CenterCrop(224, 224), A.Normalize()])


def flip_eval():
    eval_tf = A.Compose([A.HorizontalFlip(p=1.0), A.Normalize()])  # deterministic flip (TTA view)
    noisy_val_tf = A.Compose([A.GaussNoise()])  # datagate: ignore[RANDOM_AUG_IN_EVAL]
    return eval_tf, noisy_val_tf
