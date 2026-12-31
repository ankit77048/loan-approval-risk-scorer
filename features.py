"""Shared feature engineering logic for training and inference."""

from __future__ import annotations

import numpy as np
import pandas as pd

ANNUAL_INTEREST_RATE = 0.085  # 8.5% benchmark annual interest rate

RAW_NUMERIC_COLS = [
    "ApplicantIncome",
    "CoapplicantIncome",
    "LoanAmount",
    "Loan_Amount_Term",
    "Credit_History",
]

RAW_CATEGORICAL_COLS = [
    "Gender",
    "Married",
    "Dependents",
    "Education",
    "Self_Employed",
    "Property_Area",
]

ENGINEERED_NUMERIC_COLS = [
    "Total_Income",
    "Log_Total_Income",
    "Monthly_EMI",
    "EMI_to_Income_Ratio",
    "Loan_to_Income_Ratio",
    "Balance_Income",
    "Income_per_Dependent",
]

FEATURE_NUMERIC_COLS = RAW_NUMERIC_COLS + ENGINEERED_NUMERIC_COLS
FEATURE_CATEGORICAL_COLS = RAW_CATEGORICAL_COLS


def calculate_monthly_emi(
    loan_amount_thousands: pd.Series,
    term_months: pd.Series,
    annual_rate: float = ANNUAL_INTEREST_RATE,
) -> pd.Series:
    """Calculate standard reducing-balance monthly EMI."""
    principal = pd.to_numeric(loan_amount_thousands, errors="coerce").fillna(128.0) * 1000.0
    n = pd.to_numeric(term_months, errors="coerce").fillna(360.0).clip(lower=12.0)
    r = annual_rate / 12.0
    factor = np.power(1.0 + r, n)
    emi = principal * (r * factor) / np.maximum(factor - 1.0, 1e-9)
    return emi


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create domain-specific banking & affordability features.

    Safe for both batch training DataFrames and single-row inference DataFrames.
    """
    out = df.copy()

    # Coerce numeric columns cleanly (preserve NaNs for raw columns so SimpleImputer handles them)
    app_inc = pd.to_numeric(out["ApplicantIncome"], errors="coerce").fillna(0.0).clip(lower=0.0)
    coapp_inc = pd.to_numeric(out["CoapplicantIncome"], errors="coerce").fillna(0.0).clip(lower=0.0)
    loan_amt = pd.to_numeric(out["LoanAmount"], errors="coerce")
    term = pd.to_numeric(out["Loan_Amount_Term"], errors="coerce")

    # 1. Combined household income
    out["Total_Income"] = app_inc + coapp_inc
    out["Log_Total_Income"] = np.log1p(out["Total_Income"])

    # 2. Estimated Monthly EMI (using 8.5% annual benchmark rate)
    loan_amt_for_emi = loan_amt.fillna(128.0)
    term_for_emi = term.fillna(360.0).clip(lower=12.0)
    out["Monthly_EMI"] = calculate_monthly_emi(loan_amt_for_emi, term_for_emi)

    # 3. Core affordability ratio: EMI / Total Monthly Income
    out["EMI_to_Income_Ratio"] = out["Monthly_EMI"] / (out["Total_Income"] + 1.0)

    # 4. Total Loan Principal / Annualized Income
    out["Loan_to_Income_Ratio"] = (loan_amt_for_emi * 1000.0) / (out["Total_Income"] * 12.0 + 1.0)

    # 5. Disposable monthly income left after paying EMI
    out["Balance_Income"] = out["Total_Income"] - out["Monthly_EMI"]

    # 6. Income per household member (Applicant + Dependents)
    dep_num = (
        out["Dependents"]
        .astype(str)
        .str.replace("+", "", regex=False)
        .replace({"nan": "0", "None": "0"})
    )
    dep_num = pd.to_numeric(dep_num, errors="coerce").fillna(0.0).clip(lower=0.0)
    out["Income_per_Dependent"] = out["Total_Income"] / (dep_num + 1.0)

    # Drop Loan_ID if present
    if "Loan_ID" in out.columns:
        out = out.drop(columns=["Loan_ID"])

    return out
