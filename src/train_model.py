from pathlib import Path
import json
import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

from data_loader import load_dataset


df = load_dataset()
df = df.drop(columns=["Unnamed: 0", "offer_description"], errors="ignore")

df["price_in_euro"] = (
    df["price_in_euro"].astype(str)
    .str.replace(".", "", regex=False)
    .str.replace(",", ".", regex=False)
)
df["price_in_euro"] = pd.to_numeric(df["price_in_euro"], errors="coerce")

for col in ["year", "power_kw", "power_ps", "mileage_in_km"]:
    if col in df.columns:
        df[col] = (
            df[col].astype(str)
            .str.extract(r"(\d+\.?\d*)")[0]
        )
        df[col] = pd.to_numeric(df[col], errors="coerce")

df = df.dropna(subset=["price_in_euro"])
df = df[(df["price_in_euro"] >= 1000) & (df["price_in_euro"] <= 200000)]

features = [
    "brand", "model", "color", "year", "power_kw", "power_ps",
    "transmission_type", "fuel_type", "mileage_in_km"
]

df = df[[c for c in features if c in df.columns] + ["price_in_euro"]]
df = df.sample(n=min(50000, len(df)), random_state=42)

X = df.drop(columns=["price_in_euro"])
y = df["price_in_euro"]

num_cols = X.select_dtypes(include=["number"]).columns.tolist()
cat_cols = X.select_dtypes(include=["object"]).columns.tolist()

preprocessor = ColumnTransformer([
    ("num", SimpleImputer(strategy="median"), num_cols),
    ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1))
    ]), cat_cols)
])

model = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor", HistGradientBoostingRegressor(random_state=42, max_iter=200))
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Trainiere schnelles Modell...")
model.fit(X_train, y_train)

preds = model.predict(X_test)

metrics = {
    "mae": round(mean_absolute_error(y_test, preds), 2),
    "rmse": round(mean_squared_error(y_test, preds) ** 0.5, 2),
    "r2": round(r2_score(y_test, preds), 4),
    "training_rows": len(X_train),
    "test_rows": len(X_test),
    "model": "HistGradientBoostingRegressor"
}

Path("models").mkdir(exist_ok=True)

joblib.dump(model, "models/autoscope_model.pkl")

with open("models/model_metrics.json", "w", encoding="utf-8") as f:
    json.dump(metrics, f, indent=4)

print("Fertig.")
print(metrics)