"""Demo training script with seeded pipeline bugs (analysed statically, never executed by `datagate demo`)."""

import pandas as pd
import torchvision.transforms as T
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

df = pd.concat([pd.read_csv("train.csv"), pd.read_csv("test.csv")])
y = df["label"]
X = df.drop(columns=["user_id"])  # BUG: the target column 'label' stays in the features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)  # BUG: scaler sees the evaluation rows
X_tr, X_te, y_tr, y_te = train_test_split(X_scaled, y, test_size=0.25)  # BUG: rows of one user land on both sides
model = LogisticRegression().fit(X_tr, y_tr)

train_tf = T.Compose([T.RandomResizedCrop(224), T.RandomHorizontalFlip(), T.ToTensor(),
                      T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
val_tf = T.Compose([T.Resize(256), T.RandomCrop(224), T.ToTensor(),  # BUG: random crop at evaluation
                    T.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])])  # BUG: different normalization


def loaders(train_ds, val_ds):
    train_loader = DataLoader(train_ds, batch_size=32)  # BUG: training data is never shuffled
    val_loader = DataLoader(val_ds, batch_size=64, drop_last=True)  # BUG: drops evaluation samples
    return train_loader, val_loader
