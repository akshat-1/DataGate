import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("data.csv")
X = df.drop(columns=["label"])
y = df["label"]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_tr, X_te, y_tr, y_te = train_test_split(X_scaled, y, test_size=0.2)


def text_model(texts, labels):
    vec = TfidfVectorizer()
    vec.fit(texts)
    a, b, c, d = train_test_split(texts, labels)
    return vec.transform(a), vec.transform(b), c, d
