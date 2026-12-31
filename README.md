# Loan Approval Prediction & Risk Scoring App

A machine learning web app that estimates loan approval probability and default risk based on applicant financial and demographic details.

**Live App:** [loan-approval-risk-scorer.streamlit.app](https://loan-approval-risk-scorer-jgcycduyxjg7pkykzutqgs.streamlit.app/)

## About the Project

Instead of returning a plain Yes/No output, this app uses `predict_proba()` to show an approval probability score and risk tier:

- **65% and above:** Approved (Low Risk)
- **45% – 64.9%:** Borderline (Manual Review)
- **Below 45%:** Rejected (High Risk)

The app has three tabs: a real-time risk score predictor with a gauge chart, a model comparison view, and basic exploratory charts built from the dataset.

## Feature Engineering

All derived features live in `features.py` so training and inference use the exact same logic:

- `Total_Income` — Combined applicant and co-applicant monthly income
- `Log_Total_Income` — Log-transformed income to reduce skewness
- `Monthly_EMI` — Estimated monthly installment at an 8.5% annual rate over the loan term
- `EMI_to_Income_Ratio` — Monthly EMI divided by total monthly income
- `Loan_to_Income_Ratio` — Total loan amount divided by annual income
- `Balance_Income` — Remaining monthly income after EMI
- `Income_per_Dependent` — Household income divided by applicant + dependents

## Models & Pipeline

Preprocessing is handled with a `ColumnTransformer` (`SimpleImputer`, `StandardScaler`, and `OneHotEncoder`) inside a Scikit-Learn `Pipeline` to avoid data leakage.

In `train_model.py`, three classification models are trained and compared using 5-fold Stratified Cross-Validation:

- **Logistic Regression** (tuned with `GridSearchCV`)
- **Random Forest** (tuned with `RandomizedSearchCV`)
- **XGBoost** (tuned with `RandomizedSearchCV`)

The model with the highest ROC-AUC score (using Accuracy as a tie-breaker) is saved to `models/best_loan_model.joblib`, along with its evaluation metrics in `models/model_metrics.json`. If those files are missing on first run, `app.py` trains and caches the model automatically.

## Dataset

`data/loan_data.csv` contains 614 synthetic loan applications modeled on the standard Loan Prediction schema (`ApplicantIncome`, `CoapplicantIncome`, `LoanAmount`, `Loan_Amount_Term`, `Credit_History`, `Property_Area`, etc.) with missing values across 7 columns to test imputation. It can be swapped with any CSV that uses the same column names.

## Project Structure

```text
├── app.py              # Streamlit web app
├── features.py         # Shared feature engineering functions
├── train_model.py      # Model training, tuning, and evaluation
├── requirements.txt    # Python dependencies
└── data/
    └── loan_data.csv   # Sample loan dataset
