"""Shared data-cleaning and feature-engineering code.

Used by BOTH train.py and app.py so the app prepares data exactly the way
the model saw it during training (avoids train/serve skew).
"""
import numpy as np
import pandas as pd

SERVICE_COLS = [
    "PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
]

NUMERIC_FEATURES = [
    "SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges",
    "num_services", "avg_monthly_spend", "charge_ratio",
]
CATEGORICAL_FEATURES = [
    "gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod", "tenure_group",
]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def clean_raw(df: pd.DataFrame) -> pd.DataFrame:
    """Fix data-quality problems in the raw Telco file."""
    df = df.copy()
    # TotalCharges is text because 11 rows are blank (brand-new customers, tenure = 0)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(0.0)
    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create engineered features. Works on raw-schema rows (with or without Churn)."""
    df = df.copy()
    df["num_services"] = sum((df[c] == "Yes").astype(int) for c in SERVICE_COLS)
    df["avg_monthly_spend"] = np.where(
        df["tenure"] > 0, df["TotalCharges"] / df["tenure"].replace(0, np.nan), df["MonthlyCharges"]
    )
    # >1 means the customer now pays more per month than their historical average
    df["charge_ratio"] = df["MonthlyCharges"] / df["avg_monthly_spend"].replace(0, np.nan)
    df["charge_ratio"] = df["charge_ratio"].fillna(1.0)
    df["tenure_group"] = pd.cut(
        df["tenure"], bins=[-1, 12, 24, 48, 72],
        labels=["0-12m", "13-24m", "25-48m", "49-72m"],
    ).astype(str)
    return df


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    return add_features(clean_raw(df))


SEGMENT_FEATURES = [
    "tenure", "MonthlyCharges", "TotalCharges", "num_services",
    "contract_months", "is_fiber", "autopay",
]
CONTRACT_MONTHS = {"Month-to-month": 1, "One year": 12, "Two year": 24}
CLV_FEATURES = [
    "tenure", "MonthlyCharges", "num_services", "contract_months",
    "is_fiber", "autopay", "SeniorCitizen",
]


def behaviour_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Numeric behavioural features used for K-Means segmentation and the CLV regression."""
    out = pd.DataFrame(index=df.index)
    out["tenure"] = df["tenure"]
    out["MonthlyCharges"] = df["MonthlyCharges"]
    out["TotalCharges"] = df["TotalCharges"]
    out["num_services"] = df["num_services"]
    out["contract_months"] = df["Contract"].map(CONTRACT_MONTHS)
    out["is_fiber"] = (df["InternetService"] == "Fiber optic").astype(int)
    out["autopay"] = df["PaymentMethod"].str.contains("automatic").astype(int)
    out["SeniorCitizen"] = df["SeniorCitizen"]
    return out
