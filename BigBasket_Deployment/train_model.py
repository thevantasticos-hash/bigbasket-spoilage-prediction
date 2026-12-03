from pathlib import Path
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix
)

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "enhanced_smart_waste_dataset_v4.csv"
MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "is_spoiled_random_forest.joblib"

TARGET = "IsSpoiled"
FEATURES = [
    "StockQty",
    "DailySaleAvg",
    "DaysUntilExpiry",
    "TemperatureSensitive",
    "TemperatureSupport",
    "OnPromotion",
]

def train_and_save():
    df = pd.read_csv(DATA_PATH, sep=None, engine="python")

    if TARGET not in df.columns:
        raise ValueError(f"Kolom target {TARGET} tidak ditemukan.")

    df[TARGET] = (
        df[TARGET].astype(str).str.strip().str.lower()
        .map({
            "true": 1, "false": 0, "1": 1, "0": 0,
            "yes": 1, "no": 0
        })
    )
    df = df.dropna(subset=[TARGET]).copy()
    df[TARGET] = df[TARGET].astype(int)

    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"Fitur tidak ditemukan di dataset: {missing}")

    X = df[FEATURES].copy()
    y = df[TARGET].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    numeric_features = X_train.select_dtypes(
        include=["int64", "float64", "int32", "float32"]
    ).columns.tolist()
    categorical_features = X_train.select_dtypes(
        exclude=["int64", "float64", "int32", "float32"]
    ).columns.tolist()

    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer(transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ])

    model = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=100,
            criterion="gini",
            max_depth=None,
            random_state=42,
            class_weight="balanced",
            n_jobs=-1
        ))
    ])

    model.fit(X_train, y_train)
    pred = model.predict(X_test)

    metrics = {
        "test_rows": int(len(X_test)),
        "accuracy": float(accuracy_score(y_test, pred)),
        "precision": float(precision_score(y_test, pred, zero_division=0)),
        "recall": float(recall_score(y_test, pred, zero_division=0)),
        "f1_score": float(f1_score(y_test, pred, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_test, pred, labels=[0, 1]).tolist(),
        "classification_report": classification_report(
            y_test, pred, target_names=["Not Spoiled", "Spoiled"],
            zero_division=0, output_dict=True
        )
    }

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    return model, metrics

if __name__ == "__main__":
    _, results = train_and_save()
    print("Model berhasil disimpan:", MODEL_PATH)
    print("Evaluasi test set:")
    for key, value in results.items():
        print(f"{key}: {value}")
