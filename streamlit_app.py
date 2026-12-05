"""Beginner-friendly loan approval prediction demo."""

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from loan_model import FEATURE_COLUMNS, train_model


DATABASE_PATH = Path(__file__).resolve().parent / "data" / "loans.db"


st.set_page_config(page_title="Loan approval predictor", page_icon=":material/account_balance:", layout="centered")
st.title("Loan approval predictor")
st.caption("Explore a LightGBM model trained on synthetic applicant and credit-history data.")
st.warning(
    "This demo uses synthetic data for learning only. Do not use it to make real lending decisions."
)

if not DATABASE_PATH.exists():
    st.error("The SQLite database is missing. In the project folder, run `python generate_data.py`.")
    st.stop()

database_updated_at = DATABASE_PATH.stat().st_mtime


@st.cache_resource
def get_trained_model(database_path: str, updated_at: float):
    del updated_at
    return train_model(Path(database_path))


with st.spinner("Training the demo model..."):
    model, explainer, metrics = get_trained_model(str(DATABASE_PATH), database_updated_at)

st.subheader("Model check")
metric_columns = st.columns(2)
metric_columns[0].metric("Test accuracy", f"{metrics['accuracy']:.1%}")
metric_columns[1].metric("Test ROC AUC", f"{metrics['roc_auc']:.3f}")

st.subheader("Try an application")
st.write("Enter the applicant's details, then submit to see the model's estimate.")

with st.form("application_form"):
    annual_income = st.number_input("Annual income ($)", min_value=10_000, max_value=500_000, value=65_000, step=5_000)
    loan_amount = st.number_input("Loan amount ($)", min_value=1_000, max_value=200_000, value=20_000, step=1_000)
    credit_score = st.slider("Credit score", min_value=300, max_value=850, value=690)
    employment_years = st.number_input("Years employed", min_value=0.0, max_value=50.0, value=8.0, step=1.0)
    loan_term_months = st.selectbox("Loan term", [12, 24, 36, 48, 60], index=2, format_func=lambda months: f"{months} months")
    debt_to_income = st.slider("Debt-to-income ratio", min_value=0.0, max_value=1.0, value=0.30, step=0.01, format="%.2f")
    past_defaults = st.number_input("Past defaults", min_value=0, max_value=10, value=0, step=1)
    credit_utilization = st.slider("Credit utilization", min_value=0.0, max_value=1.0, value=0.30, step=0.01, format="%.2f")
    open_credit_accounts = st.number_input("Open credit accounts", min_value=1, max_value=30, value=5, step=1)
    credit_history_years = st.number_input("Credit history (years)", min_value=0.5, max_value=50.0, value=10.0, step=0.5)
    submitted = st.form_submit_button("Estimate approval", type="primary")

if submitted:
    applicant = pd.DataFrame(
        [
            {
                "annual_income": annual_income,
                "loan_amount": loan_amount,
                "credit_score": credit_score,
                "employment_years": employment_years,
                "loan_term_months": loan_term_months,
                "debt_to_income": debt_to_income,
                "past_defaults": past_defaults,
                "credit_utilization": credit_utilization,
                "open_credit_accounts": open_credit_accounts,
                "credit_history_years": credit_history_years,
            }
        ],
        columns=FEATURE_COLUMNS,
    )
    approval_index = list(model.classes_).index(1)
    approval_probability = float(model.predict_proba(applicant)[0, approval_index])
    prediction = "Approved" if approval_probability >= 0.5 else "Rejected"

    st.subheader("Estimate")
    if prediction == "Approved":
        st.success(f"Model estimate: {prediction} ({approval_probability:.1%} probability)")
    else:
        st.info(f"Model estimate: {prediction} ({approval_probability:.1%} probability)")

    explanation = explainer(applicant)
    shap_values = np.asarray(explanation.values)
    if shap_values.ndim == 3:
        shap_values = shap_values[0, :, approval_index]
    else:
        shap_values = shap_values[0]

    contributions = pd.DataFrame(
        {"Feature": FEATURE_COLUMNS, "SHAP impact": shap_values}
    ).sort_values("SHAP impact", key=lambda values: values.abs(), ascending=False)
    st.caption("SHAP impact shows how each input shifts the model's approval probability.")
    st.bar_chart(contributions, x="Feature", y="SHAP impact")
    st.dataframe(contributions, hide_index=True)
