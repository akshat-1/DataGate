import pandas as pd

df = pd.read_csv("customers.csv")
y = df["churn"]
X = df.drop(columns=["customer_id"])


def other(frame):
    target = frame["readmitted"]
    features = frame[["age", "bmi", "readmitted"]]
    X_post = frame[["age", "discharge_disposition"]]
    return features, X_post, target
