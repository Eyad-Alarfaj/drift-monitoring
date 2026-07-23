"""
Score each incoming batch against the reference dataset using Evidently.

Produces per-batch:
  - An HTML drift report (human-readable, saved to reports/)
  - A row in reports/drift_metrics.csv summarizing:
      * dataset_drift_share    -> fraction of features that drifted
      * dataset_drift_detected -> Evidently's overall drift flag
      * prediction_drift_score -> drift on the model's own predictions
      * auc_reference / auc_current / auc_drop -> real performance decay
      * per-feature drift scores (PSI / Wasserstein / chi2 depending on type)

Because we have true labels in the simulated batches we can also compute
performance drift — the gold standard signal that the model is failing.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import roc_auc_score

from evidently import ColumnMapping
from evidently.report import Report
from evidently.metric_preset import DataDriftPreset, TargetDriftPreset

ROOT = Path(__file__).resolve().parents[1]
REF_PATH = ROOT / "data" / "reference.csv"
BATCH_DIR = ROOT / "data" / "batches"
MODEL_PATH = ROOT / "data" / "model.joblib"
REPORT_DIR = ROOT / "reports"


def score(df: pd.DataFrame, model, features: list[str]) -> pd.DataFrame:
    df = df.copy()
    df["prediction"] = model.predict_proba(df[features])[:, 1]
    return df


def extract_metrics(report: Report) -> dict:
    """Pull the numbers we care about out of Evidently's JSON payload."""
    payload = json.loads(report.json())
    metrics = payload["metrics"]

    out: dict = {"per_feature_drift": {}}
    for m in metrics:
        mid = m.get("metric", "")
        res = m.get("result", {})
        if mid == "DatasetDriftMetric":
            out["dataset_drift_share"] = res.get("share_of_drifted_columns")
            out["dataset_drift_detected"] = res.get("dataset_drift")
        elif mid == "DataDriftTable":
            for col, info in (res.get("drift_by_columns") or {}).items():
                out["per_feature_drift"][col] = {
                    "drift_detected": info.get("drift_detected"),
                    "drift_score": info.get("drift_score"),
                    "stattest": info.get("stattest_name"),
                }
        elif mid == "ColumnDriftMetric" and res.get("column_name") == "prediction":
            out["prediction_drift_score"] = res.get("drift_score")
            out["prediction_drift_detected"] = res.get("drift_detected")
    return out


def main() -> None:
    REPORT_DIR.mkdir(exist_ok=True)
    bundle = joblib.load(MODEL_PATH)
    model, features, target = bundle["model"], bundle["features"], bundle["target"]

    ref = pd.read_csv(REF_PATH)
    ref_scored = score(ref, model, features)
    auc_ref = roc_auc_score(ref[target], ref_scored["prediction"])

    mapping = ColumnMapping(
        target=target,
        prediction="prediction",
        numerical_features=features,
    )

    rows = []
    batch_files = sorted(BATCH_DIR.glob("batch_*.csv"))
    for batch_path in batch_files:
        cur = pd.read_csv(batch_path)
        cur_scored = score(cur, model, features)
        auc_cur = roc_auc_score(cur[target], cur_scored["prediction"])

        report = Report(metrics=[DataDriftPreset(), TargetDriftPreset()])
        report.run(reference_data=ref_scored, current_data=cur_scored,
                   column_mapping=mapping)
        html_path = REPORT_DIR / f"{batch_path.stem}.html"
        report.save_html(str(html_path))

        m = extract_metrics(report)
        row = {
            "batch": batch_path.stem,
            "auc_reference": round(auc_ref, 3),
            "auc_current": round(auc_cur, 3),
            "auc_drop": round(auc_ref - auc_cur, 3),
            "dataset_drift_share": m.get("dataset_drift_share"),
            "dataset_drift_detected": m.get("dataset_drift_detected"),
            "prediction_drift_score": m.get("prediction_drift_score"),
            "prediction_drift_detected": m.get("prediction_drift_detected"),
        }
        for feat, info in m["per_feature_drift"].items():
            row[f"drift_score__{feat}"] = info["drift_score"]
        rows.append(row)
        print(f"{batch_path.stem}: drift_share={row['dataset_drift_share']}  "
              f"auc_drop={row['auc_drop']:+.3f}  -> {html_path.name}")

    df = pd.DataFrame(rows)
    df.to_csv(REPORT_DIR / "drift_metrics.csv", index=False)
    print(f"\nWrote {REPORT_DIR / 'drift_metrics.csv'}")


if __name__ == "__main__":
    main()
