import os
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
import joblib

os.makedirs("model", exist_ok=True)

# ----- Synthetic training dataset -----
np.random.seed(42)
n = 1500
ages = np.random.randint(20, 65, size=n)
income = np.random.randint(100000, 2500000, size=n)
risk = np.random.choice(["Low", "Medium", "High"], size=n, p=[0.35, 0.4, 0.25])
horizon = np.random.randint(1, 15, size=n)

def label_row(a, inc, r, h):
    if r == "Low" or (inc < 400000 and h < 3):
        return "Debt"
    if r == "Medium" and h <= 5:
        return "Balanced"
    if r == "Medium" and h > 5:
        return "Equity"
    if r == "High" and h >= 3:
        return "Aggressive"
    return "Balanced"

target = [label_row(a, inc, r, h) for a, inc, r, h in zip(ages, income, risk, horizon)]
df = pd.DataFrame({
    "age": ages, "income": income, "risk": risk,
    "horizon": horizon, "fund_category": target
})

X = df[["age", "income", "risk", "horizon"]]
y = df["fund_category"]

num_features = ["age", "income", "horizon"]
cat_features = ["risk"]

num_transformer = Pipeline([("scaler", StandardScaler())])
cat_transformer = Pipeline([("ohe", OneHotEncoder(handle_unknown="ignore"))])

preprocessor = ColumnTransformer([
    ("num", num_transformer, num_features),
    ("cat", cat_transformer, cat_features)
])

clf = Pipeline([
    ("preproc", preprocessor),
    ("rf", RandomForestClassifier(n_estimators=150, random_state=42))
])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.18, random_state=42)
clf.fit(X_train, y_train)

print("Train accuracy:", clf.score(X_train, y_train))
print("Test accuracy:", clf.score(X_test, y_test))

joblib.dump(clf, "model/mutual_fund_recommender.pkl")
print("✅ Model saved to model/mutual_fund_recommender.pkl")
