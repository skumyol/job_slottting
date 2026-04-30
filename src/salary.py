import pandas as pd
from pathlib import Path


def load_salary_data(path="data/bls_salary.csv"):
    """Load BLS Occupational Employment Statistics salary data."""
    p = Path(path)
    if not p.exists():
        return None
    return pd.read_csv(path)


def attach_salary(slot, salary_df):
    """
    Attach salary range to a slotted job using O*NET -> SOC mapping.
    Joins on first 7 chars of onet_code (e.g., 11-3121).
    """
    if salary_df is None:
        return None

    code = str(slot.get("onet_code", ""))[:7]
    match = salary_df[salary_df["OCC_CODE"] == code]

    if len(match) == 0:
        return None

    return {
        "median": float(match.iloc[0].get("A_MEDIAN", 0)),
        "p90": float(match.iloc[0].get("A_P90", 0)),
        "p10": float(match.iloc[0].get("A_P10", 0)),
        "mean": float(match.iloc[0].get("A_MEAN", 0)),
    }
