"""
Simulate 6 monthly batches of 'incoming' loan applications after the model
went to production.

Drift story (realistic recession scenario):
  Batch 1 (month 1): identical distribution to reference -> no drift.
  Batch 2 (month 2): tiny natural noise -> still healthy.
  Batch 3 (month 3): early economic slowdown -> incomes dip a bit,
                     debt ratios creep up. Mild feature drift.
  Batch 4 (month 4): recession hits -> incomes fall further, more late
                     payments, more credit lines opened. Stronger drift.
  Batch 5 (month 5): concept drift begins -> at the SAME debt ratio,
                     defaults are now more likely (borrowers' cushions
                     eroded). The input->output relationship changed,
                     which the feature-only view will UNDER-detect.
  Batch 6 (month 6): full recession -> heavy feature drift + strong
                     concept drift. Model should be clearly failing.

Each batch has 1500 rows and includes the true 'default' label so we can
also measure real performance degradation.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "batches"
RNG = np.random.default_rng(2026)
N_PER_BATCH = 1500

# (income_mult, debt_add, late_pay_mult, concept_shift)
# concept_shift is added to the logit — it raises default probability at
# the SAME feature values (that is exactly what concept drift means).
BATCH_CONFIG = [
    {"month": 1, "income_mult": 1.00, "debt_add": 0.00, "late_pay_mult": 1.0, "concept_shift": 0.0},
    {"month": 2, "income_mult": 0.98, "debt_add": 0.01, "late_pay_mult": 1.0, "concept_shift": 0.0},
    {"month": 3, "income_mult": 0.90, "debt_add": 0.05, "late_pay_mult": 1.3, "concept_shift": 0.0},
    {"month": 4, "income_mult": 0.80, "debt_add": 0.10, "late_pay_mult": 1.7, "concept_shift": 0.2},
    {"month": 5, "income_mult": 0.72, "debt_add": 0.14, "late_pay_mult": 2.1, "concept_shift": 0.6},
    {"month": 6, "income_mult": 0.65, "debt_add": 0.18, "late_pay_mult": 2.6, "concept_shift": 1.0},
]


def sample_batch(cfg: dict, rng: np.random.Generator) -> pd.DataFrame:
    n = N_PER_BATCH
    age = rng.normal(40, 10, n).clip(21, 75)
    income = rng.lognormal(mean=10.7, sigma=0.45, size=n) * cfg["income_mult"]
    employment_years = rng.gamma(shape=2.0, scale=3.5, size=n).clip(0, 40)
    debt_ratio = (rng.beta(2, 5, n) * 0.9 + cfg["debt_add"]).clip(0, 1.0)
    num_credit_lines = rng.poisson(3 + 0.5 * (cfg["month"] - 1), n).clip(0, 15)
    late_payments_2y = rng.poisson(0.4 * cfg["late_pay_mult"], n).clip(0, 10)

    logit = (
        -3.2
        + 3.5 * debt_ratio
        + 0.55 * late_payments_2y
        - 0.00001 * income
        - 0.04 * employment_years
        + 0.15 * (num_credit_lines > 6).astype(float)
        + cfg["concept_shift"]                   # concept drift term
    )
    p_default = 1 / (1 + np.exp(-logit))
    default = rng.binomial(1, p_default)

    return pd.DataFrame({
        "age": age.round(1),
        "income": income.round(2),
        "employment_years": employment_years.round(2),
        "debt_ratio": debt_ratio.round(4),
        "num_credit_lines": num_credit_lines,
        "late_payments_2y": late_payments_2y,
        "default": default,
    })


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary_rows = []
    for cfg in BATCH_CONFIG:
        df = sample_batch(cfg, RNG)
        path = OUT_DIR / f"batch_{cfg['month']:02d}.csv"
        df.to_csv(path, index=False)
        summary_rows.append({
            "batch": path.name,
            "month": cfg["month"],
            "n": len(df),
            "mean_income": round(df["income"].mean(), 0),
            "mean_debt_ratio": round(df["debt_ratio"].mean(), 3),
            "mean_late_pmts": round(df["late_payments_2y"].mean(), 2),
            "default_rate": round(df["default"].mean(), 3),
        })
        print(f"Wrote {path.name}  default_rate={df['default'].mean():.1%}")

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(OUT_DIR / "_summary.csv", index=False)
    print("\n--- Batch summary (vs reference) ---")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
