"""
Train the 'deployed' model on the reference dataset and save it.

This is the model whose health we will monitor. Kept intentionally simple —
in production it could be anything; monitoring is orthogonal to model choice.
"""
from __future__ import annotations

import joblib
import pandas as pd
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "data" / "reference.csv"
MODEL_OUT = ROOT / "data" / "model.joblib"

FEATURES = [
    "age", "income", "employment_years",
    "debt_ratio", "num_credit_lines", "late_payments_2y",
]
TARGET = "default"


def main() -> None:
    df = pd.read_csv(REF)
    X, y = df[FEATURES], df[TARGET]

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y,
    )
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, random_state=42)),
    ])
    pipe.fit(X_tr, y_tr)

    auc_tr = roc_auc_score(y_tr, pipe.predict_proba(X_tr)[:, 1])
    auc_te = roc_auc_score(y_te, pipe.predict_proba(X_te)[:, 1])
    print(f"Train AUC: {auc_tr:.3f}  |  Test AUC: {auc_te:.3f}")

    joblib.dump({"model": pipe, "features": FEATURES, "target": TARGET}, MODEL_OUT)
    print(f"Model saved -> {MODEL_OUT}")


if __name__ == "__main__":
    main()
