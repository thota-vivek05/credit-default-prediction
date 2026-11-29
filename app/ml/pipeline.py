
"""
Feature Engineering Pipeline.

Transforms raw applicant data into model-ready features.
Supports vectorized processing and native missing-value handling.
"""

import numpy as np
import pandas as pd
from typing import Dict


RAW_FEATURE_NAMES = [
    "revolving_utilization",
    "age",
    "times_late_30_59",
    "debt_ratio",
    "monthly_income",
    "open_credit_lines",
    "times_late_90",
    "real_estate_loans",
    "times_late_60_89",
    "dependents",
]


FEATURE_NAMES = RAW_FEATURE_NAMES + [
    "income_per_dependent",
    "total_late_payments",
    "log_income",
    "utilization_x_debt",
]


def transform_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply identical feature engineering during training
    and inference.
    """

    df = df[RAW_FEATURE_NAMES].copy()

    # Convert all features to numeric values
    df = df.apply(pd.to_numeric, errors="coerce")

    # Replace infinite values with missing values
    df = df.replace([np.inf, -np.inf], np.nan)

    # Treat invalid negative income as missing
    df["monthly_income"] = df["monthly_income"].where(
        df["monthly_income"] >= 0
    )

    # Treat invalid negative dependents as missing
    df["dependents"] = df["dependents"].where(
        df["dependents"] >= 0
    )

    # Engineered features
    df["income_per_dependent"] = (
        df["monthly_income"] / (df["dependents"] + 1)
    )

    df["total_late_payments"] = (
        df["times_late_30_59"]
        + df["times_late_60_89"]
        + df["times_late_90"]
    )

    df["log_income"] = np.log1p(
        df["monthly_income"]
    )

    df["utilization_x_debt"] = (
        df["revolving_utilization"] * df["debt_ratio"]
    )

    # Cap extreme values
    df["revolving_utilization"] = (
        df["revolving_utilization"].clip(0, 1)
    )

    df["debt_ratio"] = df["debt_ratio"].clip(0, 10)

    # Handle any infinite engineered values
    df = df.replace([np.inf, -np.inf], np.nan)

    return df[FEATURE_NAMES]


def engineer_features(data: Dict) -> pd.DataFrame:
    """Transform a single applicant."""

    df = pd.DataFrame([data])

    return transform_features(df)


def engineer_features_batch(
    records: list | pd.DataFrame
) -> pd.DataFrame:
    """Transform multiple applicants efficiently."""

    if isinstance(records, pd.DataFrame):
        df = records
    else:
        df = pd.DataFrame(records)

    return transform_features(df)
