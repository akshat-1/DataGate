import pandas as pd
from sklearn.model_selection import KFold, train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.svm import SVC

df = pd.read_csv("x.csv")
le = LabelEncoder()
df["label"] = le.fit_transform(df["label"])   # label encoding before split is harmless
y = df["label"]
X = df.drop("label", axis=1)
X_train, X_test, y_train, y_test = train_test_split(X, y)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
pipe = Pipeline([("s", StandardScaler()), ("m", SVC())])
GridSearchCV(pipe, {}, cv=KFold(5)).fit(X_train, y_train)
features = df[["a", "b", "c"]]
X2 = df.drop(["label", "id"], axis=1)
