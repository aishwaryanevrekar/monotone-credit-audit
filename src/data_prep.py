"""Load and standardize the three credit datasets.

Each loader returns:
  X: pd.DataFrame of model features (monotone features included)
  y: pd.Series of binary target (1 = bad/defaulted/distressed)
  monotone_features: list of column names where a LOWER value is always
      at least as good (fewer missed/late payments)
  monotone_ranges: dict col -> (floor, ceiling_cap) used to bound the
      per-person "how far could we improve this feature" search so the
      exhaustive enumeration stays small
"""
from pathlib import Path

import pandas as pd

RAW = Path(__file__).parent.parent / "data" / "raw"


def load_givemecredit():
    df = pd.read_parquet(RAW / "givemecredit" / "dataset_46929.pq")
    y = (df["FinancialDistressNextTwoYears"].astype(str).str.strip() == "Yes").astype(int)
    monotone_features = [
        "NumberOfTime30-59DaysPastDueNotWorse",
        "NumberOfTime60-89DaysPastDueNotWorse",
        "NumberOfTimes90DaysLate",
    ]
    X = df.drop(columns=["FinancialDistressNextTwoYears"]).copy()
    for c in monotone_features:
        X[c] = pd.to_numeric(X[c], errors="coerce").fillna(0).clip(lower=0)
    monotone_ranges = {c: (0, 6) for c in monotone_features}  # cap search depth at 6
    return X, y, monotone_features, monotone_ranges


def load_taiwan():
    df = pd.read_excel(RAW / "taiwan" / "default of credit card clients.xls", header=1)
    y = df["default payment next month"].astype(int)
    pay_cols = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
    X = df.drop(columns=["ID", "default payment next month"]).copy()
    # Binarize: 1 = late this month (delay >= 1), 0 = paid duly / no delay
    for c in pay_cols:
        X[c] = (pd.to_numeric(X[c], errors="coerce").fillna(-2) >= 1).astype(int)
    monotone_features = pay_cols
    monotone_ranges = {c: (0, 1) for c in pay_cols}  # binary: on-time vs late
    return X, y, monotone_features, monotone_ranges


def load_german():
    cols = (
        "laufkont laufzeit moral verw hoehe sparkont beszeit rate famges buerge "
        "wohnzeit verm alter weitkred wohn bishkred beruf pers telef gastarb kredit"
    ).split()
    df = pd.read_csv(RAW / "german" / "SouthGermanCredit.asc", sep=" ", names=cols, header=0)
    # kredit: 1 = good credit (per codetable), 0 = bad -> target is "bad" = 1
    y = (df["kredit"] == 0).astype(int)
    X = df.drop(columns=["kredit"]).copy()
    # moral (credit_history): 0 = delay in paying off in the past (worst) ... 4 = best.
    # Flip so that LOWER = better, matching the "lower is better" convention used
    # elsewhere: moral_inv = 4 - moral.
    X["moral_inv"] = 4 - X["moral"]
    X = X.drop(columns=["moral"])
    monotone_features = ["moral_inv"]
    monotone_ranges = {"moral_inv": (0, 4)}
    return X, y, monotone_features, monotone_ranges


LOADERS = {
    "givemecredit": load_givemecredit,
    "taiwan": load_taiwan,
    "german": load_german,
}


def load(name):
    return LOADERS[name]()
