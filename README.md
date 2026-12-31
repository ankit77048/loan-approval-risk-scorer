# 🏦 Loan Approval Prediction & Risk Scoring Web App

An end-to-end machine learning classification project built with **Python, Pandas, Scikit-Learn, XGBoost, Plotly, and Streamlit** that predicts loan eligibility **with calibrated approval probability (Risk Score)** instead of a simple Yes/No label.

> **Live Demo:** `https://loan-approval-risk-scorer-jgcycduyxjg7pkykzutqgs.streamlit.app/`

---

## Why This Project Stands Out

1. **Probability / Risk Scoring (`predict_proba()`)**
   - Outputs exact **Approval Probability %** and **Default Risk %** with an interactive gauge meter.
   - Maps scores into 3 realistic banking tiers:
     - **≥ 65%**: Approved (Low Risk)
     - **45% – 64.9%**: Borderline (Manual Review Recommended)
     - **< 45%**: Rejected (High Risk)

2. **Domain-Driven Feature Engineering (`features.py`)**
   - `Total_Income` = `ApplicantIncome + CoapplicantIncome`
   - `Log_Total_Income` = `log1p(Total_Income)` (reduces income skewness)
   - `Monthly_EMI` = Standard reducing-balance EMI calculated at 8.5% p.a. over `Loan_Amount_Term`
   - `EMI_to_Income_Ratio` = `Monthly_EMI / Total_Income` (core lender affordability ratio)
   - `Loan_to_Income_Ratio` = `(LoanAmount * 1000) / (Total_Income * 12)`
   - `Balance_Income` = `Total_Income - Monthly_EMI` (disposable monthly income after EMI)
   - `Income_per_Dependent` = `Total_Income / (Dependents + 1)`

3. **Model Comparison & Hyperparameter Tuning (`train_model.py`)**
   - Compares **Logistic Regression**, **Random Forest**, and **XGBoost** (Baseline vs. Tuned).
   - Uses **5-Fold Stratified Cross-Validation** with `GridSearchCV` (Logistic Regression) and `RandomizedSearchCV` (Random Forest & XGBoost) optimizing **ROC-AUC**.
   - Automatically selects and saves the best pipeline (`models/best_loan_model.joblib`) along with full evaluation metrics (`models/model_metrics.json`).

4. **Production-Clean Architecture & Zero-Config Deployment**
   - Uses `sklearn.pipeline.Pipeline` + `ColumnTransformer` (`SimpleImputer`, `StandardScaler`, `OneHotEncoder`) to prevent data leakage.
   - `app.py` automatically trains and caches the pipeline on first launch if model artifacts aren't found—making **Streamlit Community Cloud** deployment completely frictionless.

---

## Project Structure

```text
loan-approval-app/
├── app.py                  # Interactive Streamlit web app (3 tabs)
├── features.py             # Shared feature engineering module
├── train_model.py          # Preprocessing, tuning & model comparison script
├── requirements.txt        # Deployment dependencies
├── .gitignore
├── README.md
├── data/
│   └── loan_data.csv       # 614-row loan dataset (classic schema + missing values)
└── models/                 # Auto-created after running train_model.py or app.py
    ├── best_loan_model.joblib
    └── model_metrics.json
```

---

## Quick Start (Run Locally)

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train, tune & compare Logistic Regression, Random Forest, and XGBoost
python train_model.py

# 3. Launch the interactive Streamlit web app
streamlit run app.py
```

---

## Deploy Free on Streamlit Community Cloud (Get Your Live Link)

1. Create a new public repository on **GitHub** (e.g., `loan-approval-risk-scorer`).
2. Push all files from this folder to GitHub:
   ```bash
   git init
   git add .
   git commit -m "Initial commit: Loan Approval Prediction & Risk Scoring App"
   git branch -M main
   git remote add origin https://github.com/<your-username>/loan-approval-risk-scorer.git
   git push -u origin main
   ```
3. Go to **[share.streamlit.io](https://share.streamlit.io)** and sign in with GitHub.
4. Click **New app**, choose your repository, branch `main`, and main file path `app.py`.
5. Click **Deploy** — within 2 minutes you'll have a shareable live link to add directly to your resume!

---

## Dataset Note

`data/loan_data.csv` follows the classic Loan Prediction dataset schema (`Loan_ID`, `Gender`, `Married`, `Dependents`, `Education`, `Self_Employed`, `ApplicantIncome`, `CoapplicantIncome`, `LoanAmount`, `Loan_Amount_Term`, `Credit_History`, `Property_Area`, `Loan_Status`) with **614 rows** and realistic missing values across 7 columns so the imputation pipeline runs end-to-end. You can swap it directly with any CSV sharing the same column names (such as the Kaggle Loan Prediction dataset).

---

## Resume-Ready Bullet Points

- Built an end-to-end loan approval & risk scoring ML web app in **Python, Scikit-Learn, XGBoost, Plotly, and Streamlit** using `predict_proba()` to display calibrated approval probabilities and risk tiers instead of binary outputs.
- Engineered domain-specific banking features (`Total_Income`, `Monthly_EMI`, `EMI_to_Income_Ratio`, `Balance_Income`, `Income_per_Dependent`) inside a leak-free `ColumnTransformer` preprocessing pipeline with automated missing value imputation.
- Benchmarked and tuned **Logistic Regression**, **Random Forest**, and **XGBoost** via 5-fold Stratified Cross-Validation (`GridSearchCV` / `RandomizedSearchCV`), comparing Accuracy, F1-Score, and ROC-AUC, and deployed the live interactive dashboard on Streamlit Community Cloud.
