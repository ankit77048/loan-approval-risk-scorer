"""End-to-end training, hyperparameter tuning, and model comparison script.

Trains and compares Logistic Regression, Random Forest, and XGBoost using
Stratified K-Fold CV + GridSearchCV / RandomizedSearchCV, then saves the
best pipeline and evaluation metrics for the Streamlit web application.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from features import (
    FEATURE_CATEGORICAL_COLS,
    FEATURE_NUMERIC_COLS,
    engineer_features,
)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "loan_data.csv"
MODELS_DIR = BASE_DIR / "models"
MODEL_PATH = MODELS_DIR / "best_loan_model.joblib"
METRICS_PATH = MODELS_DIR / "model_metrics.json"


def build_preprocessor() -> ColumnTransformer:
    """Build numeric and categorical preprocessing pipeline."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, FEATURE_NUMERIC_COLS),
            ("cat", categorical_pipeline, FEATURE_CATEGORICAL_COLS),
        ]
    )


def evaluate_model(
    name: str,
    model: Pipeline,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    cv_auc: float | None = None,
    best_params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute comprehensive binary classification metrics."""
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    return {
        "Model": name,
        "Accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "Precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "Recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "F1_Score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "ROC_AUC": round(float(roc_auc_score(y_test, y_proba)), 4),
        "CV_ROC_AUC": round(float(cv_auc), 4) if cv_auc is not None else None,
        "Best_Params": best_params or {},
        "Confusion_Matrix": confusion_matrix(y_test, y_pred).tolist(),
    }


def train_and_save(data_path: Path = DATA_PATH) -> dict[str, Any]:
    """Run full training, tuning, model comparison, and artifact persistence."""
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found at {data_path}")

    raw_df = pd.read_csv(data_path)
    if "Loan_Status" not in raw_df.columns:
        raise ValueError("Target column 'Loan_Status' missing from dataset.")

    # Separate features & target, apply domain feature engineering
    y = (raw_df["Loan_Status"].astype(str).str.strip().str.upper() == "Y").astype(int).values
    X_raw = raw_df.drop(columns=["Loan_Status"])
    X = engineer_features(X_raw)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    preprocessor = build_preprocessor()

    results: list[dict[str, Any]] = []
    trained_pipelines: dict[str, Pipeline] = {}

    # 1. Logistic Regression (Baseline + GridSearchCV)
    lr_pipe = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("clf", LogisticRegression(max_iter=2000, random_state=42)),
        ]
    )
    lr_pipe.fit(X_train, y_train)
    results.append(evaluate_model("Logistic Regression (Baseline)", lr_pipe, X_test, y_test))

    lr_grid = GridSearchCV(
        estimator=Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("clf", LogisticRegression(max_iter=2000, random_state=42)),
            ]
        ),
        param_grid={
            "clf__C": [0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0],
            "clf__class_weight": [None, "balanced"],
        },
        scoring="roc_auc",
        cv=cv,
        n_jobs=-1,
    )
    lr_grid.fit(X_train, y_train)
    lr_best = lr_grid.best_estimator_
    trained_pipelines["Logistic Regression (Tuned)"] = lr_best
    results.append(
        evaluate_model(
            "Logistic Regression (Tuned)",
            lr_best,
            X_test,
            y_test,
            cv_auc=lr_grid.best_score_,
            best_params={k.replace("clf__", ""): v for k, v in lr_grid.best_params_.items()},
        )
    )

    # 2. Random Forest (Baseline + RandomizedSearchCV)
    rf_pipe = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("clf", RandomForestClassifier(random_state=42)),
        ]
    )
    rf_pipe.fit(X_train, y_train)
    results.append(evaluate_model("Random Forest (Baseline)", rf_pipe, X_test, y_test))

    rf_search = RandomizedSearchCV(
        estimator=Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("clf", RandomForestClassifier(random_state=42)),
            ]
        ),
        param_distributions={
            "clf__n_estimators": [150, 250, 400],
            "clf__max_depth": [4, 6, 8, 10, None],
            "clf__min_samples_split": [2, 5, 10],
            "clf__min_samples_leaf": [1, 2, 4],
            "clf__class_weight": [None, "balanced"],
        },
        n_iter=15,
        scoring="roc_auc",
        cv=cv,
        random_state=42,
        n_jobs=-1,
    )
    rf_search.fit(X_train, y_train)
    rf_best = rf_search.best_estimator_
    trained_pipelines["Random Forest (Tuned)"] = rf_best
    results.append(
        evaluate_model(
            "Random Forest (Tuned)",
            rf_best,
            X_test,
            y_test,
            cv_auc=rf_search.best_score_,
            best_params={k.replace("clf__", ""): v for k, v in rf_search.best_params_.items()},
        )
    )

    # 3. XGBoost (Baseline + RandomizedSearchCV)
    xgb_pipe = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "clf",
                XGBClassifier(
                    random_state=42,
                    eval_metric="logloss",
                    n_jobs=-1,
                ),
            ),
        ]
    )
    xgb_pipe.fit(X_train, y_train)
    results.append(evaluate_model("XGBoost (Baseline)", xgb_pipe, X_test, y_test))

    xgb_search = RandomizedSearchCV(
        estimator=Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                (
                    "clf",
                    XGBClassifier(
                        random_state=42,
                        eval_metric="logloss",
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        param_distributions={
            "clf__n_estimators": [100, 200, 300],
            "clf__max_depth": [2, 3, 4, 5],
            "clf__learning_rate": [0.01, 0.03, 0.05, 0.1],
            "clf__subsample": [0.7, 0.85, 1.0],
            "clf__colsample_bytree": [0.7, 0.85, 1.0],
            "clf__reg_lambda": [1.0, 2.0, 5.0],
        },
        n_iter=15,
        scoring="roc_auc",
        cv=cv,
        random_state=42,
        n_jobs=-1,
    )
    xgb_search.fit(X_train, y_train)
    xgb_best = xgb_search.best_estimator_
    trained_pipelines["XGBoost (Tuned)"] = xgb_best
    results.append(
        evaluate_model(
            "XGBoost (Tuned)",
            xgb_best,
            X_test,
            y_test,
            cv_auc=xgb_search.best_score_,
            best_params={k.replace("clf__", ""): v for k, v in xgb_search.best_params_.items()},
        )
    )

    # Select best tuned model by ROC-AUC (tie-break by Accuracy)
    tuned_results = [r for r in results if "(Tuned)" in r["Model"]]
    best_result = max(tuned_results, key=lambda r: (r["ROC_AUC"], r["Accuracy"]))
    best_model_name = best_result["Model"]
    best_pipeline = trained_pipelines[best_model_name]

    # Save artifacts
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, MODEL_PATH)

    summary_payload = {
        "best_model_name": best_model_name,
        "best_metrics": best_result,
        "dataset_summary": {
            "rows": int(len(raw_df)),
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "approval_rate": round(float(y.mean()), 4),
            "missing_values_total": int(raw_df.isna().sum().sum()),
        },
        "model_comparison": results,
    }
    METRICS_PATH.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    # Print clean summary table to stdout
    print("\n=== Model Comparison (Holdout Test Set) ===")
    comp_df = pd.DataFrame(
        [
            {
                "Model": r["Model"],
                "Accuracy": r["Accuracy"],
                "Precision": r["Precision"],
                "Recall": r["Recall"],
                "F1": r["F1_Score"],
                "ROC-AUC": r["ROC_AUC"],
                "CV ROC-AUC": r["CV_ROC_AUC"],
            }
            for r in results
        ]
    )
    print(comp_df.to_string(index=False))
    print(f"\nBest Selected Model: {best_model_name}")
    print(f"Best Params: {best_result['Best_Params']}")
    print("\nClassification Report (Best Model):")
    print(classification_report(y_test, best_pipeline.predict(X_test), target_names=["Rejected", "Approved"]))
    print(f"Saved pipeline -> {MODEL_PATH}")
    print(f"Saved metrics  -> {METRICS_PATH}")

    return summary_payload


if __name__ == "__main__":
    train_and_save()
