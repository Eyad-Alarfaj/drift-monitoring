"""
Rule-based alerting on the drift metrics produced in Phase 3.

Health tiers (traffic-light model — this is what shows on the dashboard):

  GREEN   healthy         : <25% of features drifted AND prediction stable
                            AND AUC drop < 0.03
  YELLOW  investigate     : any single warning signal
  RED     model failing   : >=50% features drifted OR AUC drop >= 0.05
                            OR prediction distribution drifted

The alert log is written to reports/alerts.csv and printed to stdout.
In a real production system this function would push to Slack / PagerDuty /
email — the interface stays the same.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
METRICS_PATH = ROOT / "reports" / "drift_metrics.csv"
ALERTS_PATH = ROOT / "reports" / "alerts.csv"

FEATURE_DRIFT_WARN = 0.25
FEATURE_DRIFT_CRIT = 0.50
AUC_DROP_WARN = 0.03
AUC_DROP_CRIT = 0.05


def classify(row: pd.Series) -> tuple[str, list[str]]:
    reasons: list[str] = []
    share = row["dataset_drift_share"] or 0.0
    auc_drop = row["auc_drop"] or 0.0
    pred_drift = bool(row.get("prediction_drift_detected", False))

    critical = False
    warn = False

    if share >= FEATURE_DRIFT_CRIT:
        critical = True
        reasons.append(f"{share:.0%} of features drifted (>= {FEATURE_DRIFT_CRIT:.0%})")
    elif share >= FEATURE_DRIFT_WARN:
        warn = True
        reasons.append(f"{share:.0%} of features drifted")

    if auc_drop >= AUC_DROP_CRIT:
        critical = True
        reasons.append(f"AUC dropped {auc_drop:.3f} vs reference")
    elif auc_drop >= AUC_DROP_WARN:
        warn = True
        reasons.append(f"AUC dropped {auc_drop:.3f} vs reference")

    if pred_drift:
        warn = True
        reasons.append("prediction distribution drifted")

    status = "RED" if critical else ("YELLOW" if warn else "GREEN")
    return status, reasons


def top_drifted_features(row: pd.Series, k: int = 3) -> list[tuple[str, float]]:
    cols = [c for c in row.index if c.startswith("drift_score__")]
    pairs = [(c.removeprefix("drift_score__"), float(row[c])) for c in cols
             if pd.notna(row[c])]
    pairs.sort(key=lambda t: t[1], reverse=True)
    return pairs[:k]


def main() -> None:
    df = pd.read_csv(METRICS_PATH)
    alerts = []
    for _, row in df.iterrows():
        status, reasons = classify(row)
        top = top_drifted_features(row)
        top_str = ", ".join(f"{name}({score:.2f})" for name, score in top)
        alerts.append({
            "batch": row["batch"],
            "status": status,
            "reasons": " | ".join(reasons) if reasons else "all clear",
            "top_drifted_features": top_str,
        })
        icon = {"GREEN": "OK  ", "YELLOW": "WARN", "RED": "CRIT"}[status]
        print(f"[{icon}] {row['batch']}: {alerts[-1]['reasons']}")
        if status != "GREEN":
            print(f"        top drifted -> {top_str}")

    pd.DataFrame(alerts).to_csv(ALERTS_PATH, index=False)
    print(f"\nAlerts written -> {ALERTS_PATH}")


if __name__ == "__main__":
    main()
