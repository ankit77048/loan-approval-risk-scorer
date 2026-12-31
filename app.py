"""Interactive Loan Approval Prediction & Risk Scoring Web App.

Highlights:
- Uses predict_proba() to output exact Approval Probability & Default Risk %.
- Displays engineered banking features (Total_Income, Monthly_EMI, EMI_to_Income_Ratio).
- Compares Logistic Regression, Random Forest, and XGBoost (Baseline vs Tuned).
- Auto-trains & caches the ML pipeline on first launch for seamless Streamlit Cloud deployment.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from features import ANNUAL_INTEREST_RATE, engineer_features
from train_model import DATA_PATH, METRICS_PATH, MODEL_PATH, train_and_save

st.set_page_config(
    page_title="Loan Approval & Risk Scoring App",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle modern fintech styling
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    .decision-card {
        padding: 1.25rem 1.5rem;
        border-radius: 12px;
        margin-bottom: 1rem;
        border: 1px solid rgba(128, 128, 128, 0.2);
    }
    .approved-card {
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.14), rgba(5, 150, 105, 0.06));
        border-left: 6px solid #10b981;
    }
    .review-card {
        background: linear-gradient(135deg, rgba(245, 158, 11, 0.15), rgba(217, 119, 6, 0.06));
        border-left: 6px solid #f59e0b;
    }
    .rejected-card {
        background: linear-gradient(135deg, rgba(239, 68, 68, 0.14), rgba(220, 38, 38, 0.06));
        border-left: 6px solid #ef4444;
    }
    .decision-title { font-size: 1.45rem; font-weight: 700; margin: 0 0 0.25rem 0; }
    .decision-sub { font-size: 1rem; opacity: 0.9; margin: 0; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Training and tuning ML models on first launch...")
def load_artifacts():
    """Load trained pipeline & metrics JSON, training automatically if missing."""
    if not MODEL_PATH.exists() or not METRICS_PATH.exists():
        train_and_save(DATA_PATH)
    model = joblib.load(MODEL_PATH)
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    return model, metrics


@st.cache_data
def load_dataset() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    return engineer_features(df)


def make_risk_gauge(prob_pct: float) -> go.Figure:
    """Create interactive Plotly probability gauge (0-100%)."""
    bar_color = "#10b981" if prob_pct >= 65 else "#f59e0b" if prob_pct >= 45 else "#ef4444"
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=prob_pct,
            number={"suffix": "%", "font": {"size": 40}},
            title={"text": "Approval Probability", "font": {"size": 16}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1},
                "bar": {"color": bar_color, "thickness": 0.32},
                "bgcolor": "rgba(0,0,0,0)",
                "steps": [
                    {"range": [0, 45], "color": "rgba(239, 68, 68, 0.16)"},
                    {"range": [45, 65], "color": "rgba(245, 158, 11, 0.18)"},
                    {"range": [65, 100], "color": "rgba(16, 185, 129, 0.18)"},
                ],
                "threshold": {
                    "line": {"color": "#111827", "width": 3},
                    "thickness": 0.75,
                    "value": 65,
                },
            },
        )
    )
    fig.update_layout(height=270, margin=dict(l=20, r=20, t=40, b=10))
    return fig


def get_risk_drivers(raw_row: dict, eng_row: pd.Series) -> list[tuple[str, str]]:
    """Return human-readable positive/warning drivers based on banking heuristics."""
    drivers: list[tuple[str, str]] = []
    if raw_row["Credit_History"] == 1.0:
        drivers.append(("🟢", "Strong Credit History: meets past repayment guidelines (strongest approval driver)."))
    else:
        drivers.append(("🔴", "Poor/Missing Credit History: significantly increases predicted default risk."))

    emi_ratio = float(eng_row["EMI_to_Income_Ratio"])
    if emi_ratio <= 0.25:
        drivers.append(("🟢", f"Healthy EMI Burden ({emi_ratio*100:.1f}% of monthly income is comfortably below 25%)."))
    elif emi_ratio <= 0.38:
        drivers.append(("🟡", f"Moderate EMI Burden ({emi_ratio*100:.1f}% of monthly income; lenders watch ratios above 30%)."))
    else:
        drivers.append(("🔴", f"High EMI Burden ({emi_ratio*100:.1f}% of monthly income exceeds typical bank comfort limits)."))

    if raw_row["CoapplicantIncome"] > 0:
        drivers.append(("🟢", f"Co-applicant Income adds ${raw_row['CoapplicantIncome']:,.0f}/month to household repayment capacity."))

    if raw_row["Property_Area"] == "Semiurban":
        drivers.append(("🟢", "Semiurban property area historically shows higher loan approval stability in this dataset."))

    if raw_row["Education"] == "Graduate":
        drivers.append(("🟢", "Graduate applicant profile correlates positively with approval odds."))

    return drivers


def main() -> None:
    model, metrics = load_artifacts()
    df_eda = load_dataset()

    # Header
    st.title("🏦 Loan Approval Prediction & Risk Scoring App")
    best_name = metrics["best_model_name"]
    best_acc = metrics["best_metrics"]["Accuracy"] * 100
    best_auc = metrics["best_metrics"]["ROC_AUC"]
    st.caption(
        f"Active Pipeline: **{best_name}**  |  Test Accuracy: **{best_acc:.1f}%**  |  "
        f"ROC-AUC: **{best_auc:.3f}**  |  Built with Scikit-Learn, XGBoost, Plotly & Streamlit"
    )

    tab_predict, tab_models, tab_eda = st.tabs(
        ["🎯 Risk Score Predictor", "📊 Model Comparison & Tuning", "🔍 EDA & Business Insights"]
    )

    # ------------------------------------------------------------------
    # TAB 1: LIVE PROBABILITY PREDICTOR
    # ------------------------------------------------------------------
    with tab_predict:
        with st.sidebar:
            st.header("Applicant Details")
            st.write("Adjust financial and demographic inputs to calculate real-time approval probability.")

            gender = st.selectbox("Gender", ["Male", "Female"])
            married = st.selectbox("Married", ["Yes", "No"])
            dependents = st.selectbox("Dependents", ["0", "1", "2", "3+"])
            education = st.selectbox("Education", ["Graduate", "Not Graduate"])
            self_employed = st.selectbox("Self Employed", ["No", "Yes"])
            property_area = st.selectbox("Property Area", ["Semiurban", "Urban", "Rural"])

            st.divider()
            st.subheader("Financials")
            applicant_income = st.number_input(
                "Applicant Monthly Income ($)", min_value=0, max_value=100000, value=5500, step=250
            )
            coapplicant_income = st.number_input(
                "Co-applicant Monthly Income ($)", min_value=0, max_value=100000, value=2000, step=250
            )
            loan_amount = st.slider(
                "Loan Amount (in $ thousands)", min_value=20, max_value=650, value=140, step=5
            )
            loan_term = st.selectbox(
                "Loan Term (Months)", [120, 180, 240, 300, 360, 480], index=4
            )
            credit_label = st.radio(
                "Credit History",
                ["Good (Meets Guidelines = 1)", "Poor (Missed/Defaults = 0)"],
                index=0,
            )
            credit_history = 1.0 if "1" in credit_label else 0.0

        raw_input = {
            "Gender": gender,
            "Married": married,
            "Dependents": dependents,
            "Education": education,
            "Self_Employed": self_employed,
            "ApplicantIncome": float(applicant_income),
            "CoapplicantIncome": float(coapplicant_income),
            "LoanAmount": float(loan_amount),
            "Loan_Amount_Term": float(loan_term),
            "Credit_History": credit_history,
            "Property_Area": property_area,
        }

        input_df = engineer_features(pd.DataFrame([raw_input]))
        eng_row = input_df.iloc[0]

        # Key ML upgrade: predict_proba() instead of binary predict()
        proba = float(model.predict_proba(input_df)[0][1])
        prob_pct = proba * 100.0
        risk_pct = (1.0 - proba) * 100.0

        if prob_pct >= 65.0:
            card_cls = "approved-card"
            decision_text = f"✅ Loan Approved (Approval Probability: {prob_pct:.1f}%)"
            sub_text = f"Estimated Default / Rejection Risk: {risk_pct:.1f}% — Low Risk Applicant Profile"
        elif prob_pct >= 45.0:
            card_cls = "review-card"
            decision_text = f"⚠️ Borderline — Manual Review Recommended (Approval Probability: {prob_pct:.1f}%)"
            sub_text = f"Estimated Default / Rejection Risk: {risk_pct:.1f}% — Verify income documents or adjust loan tenure"
        else:
            card_cls = "rejected-card"
            decision_text = f"❌ Loan Rejected / High Risk (Approval Probability: {prob_pct:.1f}%)"
            sub_text = f"Estimated Default / Rejection Risk: {risk_pct:.1f}% — Consider reducing loan amount or improving credit score"

        st.markdown(
            f"""
            <div class="decision-card {card_cls}">
                <p class="decision-title">{decision_text}</p>
                <p class="decision-sub">{sub_text}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        col_gauge, col_metrics = st.columns([1.05, 1.35])

        with col_gauge:
            st.plotly_chart(make_risk_gauge(prob_pct), use_container_width=True)

        with col_metrics:
            st.subheader("Engineered Financial Features")
            st.caption(
                f"Computed automatically in real time using an {ANNUAL_INTEREST_RATE*100:.1f}% annual benchmark interest rate."
            )
            m1, m2 = st.columns(2)
            m1.metric("Total Monthly Income", f"${eng_row['Total_Income']:,.0f}")
            m2.metric("Estimated Monthly EMI", f"${eng_row['Monthly_EMI']:,.0f}")

            m3, m4 = st.columns(2)
            m3.metric(
                "EMI-to-Income Ratio",
                f"{eng_row['EMI_to_Income_Ratio']*100:.1f}%",
                delta="Healthy" if eng_row["EMI_to_Income_Ratio"] <= 0.30 else "High Burden",
                delta_color="normal" if eng_row["EMI_to_Income_Ratio"] <= 0.30 else "inverse",
            )
            m4.metric("Balance Monthly Income", f"${eng_row['Balance_Income']:,.0f}")

        st.subheader("Applicant Risk Drivers")
        for icon, msg in get_risk_drivers(raw_input, eng_row):
            st.markdown(f"- {icon} {msg}")

    # ------------------------------------------------------------------
    # TAB 2: MODEL COMPARISON & HYPERPARAMETER TUNING
    # ------------------------------------------------------------------
    with tab_models:
        st.subheader("Baseline vs. Tuned Model Performance")
        st.write(
            "All three algorithms share the exact same preprocessing pipeline (`SimpleImputer`, `StandardScaler`, `OneHotEncoder`) "
            "and engineered features, evaluated with **5-Fold Stratified Cross-Validation** (`GridSearchCV` / `RandomizedSearchCV`)."
        )

        comp_df = pd.DataFrame(metrics["model_comparison"])
        display_df = comp_df[
            ["Model", "Accuracy", "Precision", "Recall", "F1_Score", "ROC_AUC", "CV_ROC_AUC"]
        ].rename(columns={"F1_Score": "F1-Score", "ROC_AUC": "ROC-AUC", "CV_ROC_AUC": "CV ROC-AUC"})

        st.dataframe(
            display_df.style.format(
                {
                    "Accuracy": "{:.2%}",
                    "Precision": "{:.2%}",
                    "Recall": "{:.2%}",
                    "F1-Score": "{:.2%}",
                    "ROC-AUC": "{:.4f}",
                    "CV ROC-AUC": lambda v: f"{v:.4f}" if pd.notna(v) else "—",
                }
            ).highlight_max(subset=["Accuracy", "ROC-AUC"], color="#d1fae5"),
            use_container_width=True,
            hide_index=True,
        )

        melted = display_df.melt(
            id_vars="Model",
            value_vars=["Accuracy", "F1-Score", "ROC-AUC"],
            var_name="Metric",
            value_name="Score",
        )
        fig_comp = px.bar(
            melted,
            x="Model",
            y="Score",
            color="Metric",
            barmode="group",
            title="Model Comparison: Accuracy vs F1-Score vs ROC-AUC",
            height=400,
        )
        fig_comp.update_layout(yaxis_range=[0.4, 1.0], xaxis_tickangle=-20)
        st.plotly_chart(fig_comp, use_container_width=True)

        st.subheader("Best Hyperparameters Found")
        tuned_rows = [r for r in metrics["model_comparison"] if "(Tuned)" in r["Model"]]
        cols = st.columns(len(tuned_rows))
        for col, row in zip(cols, tuned_rows):
            with col:
                st.markdown(f"**{row['Model']}**")
                st.json(row["Best_Params"])

    # ------------------------------------------------------------------
    # TAB 3: EDA & BUSINESS INSIGHTS
    # ------------------------------------------------------------------
    with tab_eda:
        ds = metrics["dataset_summary"]
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Total Applications", f"{ds['rows']:,}")
        k2.metric("Overall Approval Rate", f"{ds['approval_rate']*100:.1f}%")
        k3.metric("Missing Values Imputed", f"{ds['missing_values_total']:,}")
        k4.metric("Holdout Test Split", f"{ds['test_rows']:,} rows")

        c1, c2 = st.columns(2)
        with c1:
            ch_df = (
                df_eda.dropna(subset=["Credit_History"])
                .groupby("Credit_History")["Loan_Status"]
                .apply(lambda s: (s == "Y").mean() * 100)
                .reset_index(name="Approval Rate (%)")
            )
            ch_df["Credit_History"] = ch_df["Credit_History"].map(
                {0.0: "Poor (0)", 1.0: "Good (1)"}
            )
            fig_ch = px.bar(
                ch_df,
                x="Credit_History",
                y="Approval Rate (%)",
                color="Credit_History",
                text_auto=".1f",
                title="Approval Rate by Credit History (Key Driver)",
            )
            fig_ch.update_layout(showlegend=False, yaxis_range=[0, 100])
            st.plotly_chart(fig_ch, use_container_width=True)

        with c2:
            pa_df = (
                df_eda.groupby("Property_Area")["Loan_Status"]
                .apply(lambda s: (s == "Y").mean() * 100)
                .reset_index(name="Approval Rate (%)")
            )
            fig_pa = px.bar(
                pa_df,
                x="Property_Area",
                y="Approval Rate (%)",
                color="Property_Area",
                text_auto=".1f",
                title="Approval Rate by Property Area",
            )
            fig_pa.update_layout(showlegend=False, yaxis_range=[0, 100])
            st.plotly_chart(fig_pa, use_container_width=True)

        fig_emi = px.histogram(
            df_eda,
            x="EMI_to_Income_Ratio",
            color="Loan_Status",
            barmode="overlay",
            nbins=30,
            opacity=0.68,
            title="Distribution of Engineered Feature: EMI-to-Income Ratio",
            labels={"EMI_to_Income_Ratio": "EMI / Total Monthly Income"},
        )
        fig_emi.add_vline(x=0.30, line_dash="dash", annotation_text="30% Safe Threshold")
        st.plotly_chart(fig_emi, use_container_width=True)


if __name__ == "__main__":
    main()
