"""
Generate the 'reference' dataset — the world the model was trained on.

Scenario: credit-default risk. A bank trains a model in early 2024 on a
stable economy. Features are realistic and correlated with default in a
way that mirrors real lending data.

We generate this synthetically (rather than downloading a real dataset)
so that in Phase 2 we can inject *controlled* drift and know exactly
what changed — which is the whole point of a monitoring demo.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path

RNG = np.random.default_rng(42)
N = 8000
OUT = Path(__file__).resolve().parents[1] / "data" / "reference.csv"


def sample_reference(n: int, rng: np.random.Generator) -> pd.DataFrame:
    age = rng.normal(40, 10, n).clip(21, 75)
    income = rng.lognormal(mean=10.7, sigma=0.45, size=n)          # ~SAR 45k median
    employment_years = rng.gamma(shape=2.0, scale=3.5, size=n).clip(0, 40)
    debt_ratio = rng.beta(2, 5, n) * 0.9                            # 0..0.9
    num_credit_lines = rng.poisson(3, n).clip(0, 15)
    late_payments_2y = rng.poisson(0.4, n).clip(0, 10)

    # True underlying risk: higher debt ratio & late payments raise default,
    # higher income & tenure lower it. Logistic form.
    logit = (
        -3.2
        + 3.5 * debt_ratio
        + 0.55 * late_payments_2y
        - 0.00001 * income
        - 0.04 * employment_years
        + 0.15 * (num_credit_lines > 6).astype(float)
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
    df = sample_reference(N, RNG)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    rate = df["default"].mean()
    print(f"Reference dataset: {len(df)} rows -> {OUT}")
    print(f"Default rate: {rate:.3%}")


if __name__ == "__main__":
    main()
