"""Streamlit loan portfolio dashboard and individual application demo."""

import pickle
import sqlite3
from pathlib import Path

import pandas as pd
import shap
import streamlit as st

from train_model import DATABASE_PATH, FEATURE_COLUMNS, MODEL_PATH, load_data


PORTFOLIO_QUERY = """
    SELECT
        a.annual_income,
        a.loan_amount,
        a.credit_score,
        a.employment_years,
        a.loan_term_months,
        a.debt_to_income,
        a.loan_status,
        c.past_defaults,
        c.credit_utilization,
        c.open_credit_accounts,
        c.credit_history_years
    FROM applicants AS a
    INNER JOIN credit_history AS c ON c.applicant_id = a.applicant_id
    ORDER BY a.applicant_id
"""

DISPLAY_NAMES = {
    "annual_income": "Annual income",
    "loan_amount": "Loan amount",
    "credit_score": "Credit score",
    "employment_years": "Years employed",
    "loan_term_months": "Loan term",
    "debt_to_income_ratio": "Estimated debt-to-income ratio",
    "past_defaults": "Past defaults",
    "credit_utilization": "Credit utilization",
    "open_credit_accounts": "Open credit accounts",
    "credit_history_years": "Credit history length",
}


st.set_page_config(
    page_title="Loan approval underwriter",
    page_icon=":material/account_balance:",
    layout="wide",
)
st.title("Loan approval workspace")
st.caption("Explore the synthetic loan portfolio or assess a sample application.")
st.warning(
    "Learning demo only: this app uses synthetic data and is not suitable for real lending decisions."
)

if not DATABASE_PATH.is_file():
    st.error(f"SQLite database not found: {DATABASE_PATH}. Run `python generate_data.py` first.")
    st.stop()
if not MODEL_PATH.is_file():
    st.error(f"Trained model not found: {MODEL_PATH}. Run `python train_model.py` first.")
    st.stop()

database_modified_at = DATABASE_PATH.stat().st_mtime
model_modified_at = MODEL_PATH.stat().st_mtime


@st.cache_data
def load_portfolio(database_path: str, modified_at: float) -> pd.DataFrame:
    del modified_at
    with sqlite3.connect(database_path) as connection:
        return pd.read_sql_query(PORTFOLIO_QUERY, connection)


@st.cache_resource
def load_model(model_path: str, modified_at: float):
    del modified_at
    with Path(model_path).open("rb") as model_file:
        return pickle.load(model_file)


@st.cache_resource
def load_explainer(
    model_path: str,
    model_modified_at: float,
    database_path: str,
    database_modified_at: float,
):
    model = load_model(model_path, model_modified_at)
    background, _ = load_data(Path(database_path))
    background = background.sample(n=min(100, len(background)), random_state=42)
    return shap.TreeExplainer(
        model,
        data=background,
        model_output="probability",
        feature_perturbation="interventional",
    )


portfolio = load_portfolio(str(DATABASE_PATH), database_modified_at)
if portfolio.empty:
    st.error("No joined applicant records were found in the SQLite database.")
    st.stop()

portfolio["credit_score_band"] = pd.cut(
    portfolio["credit_score"],
    bins=[299, 600, 650, 700, 750, 850],
    labels=["300–600", "601–650", "651–700", "701–750", "751–850"],
)
portfolio["approved"] = portfolio["loan_status"].eq("Approved")
approval_rate = float(portfolio["approved"].mean())

portfolio_tab, underwriter_tab = st.tabs(["Portfolio Analytics", "Live Underwriter"])

with portfolio_tab:
    st.subheader("Portfolio at a glance")
    with st.container(horizontal=True):
        st.metric("Applications", f"{len(portfolio):,}", border=True)
        st.metric("Approval rate", f"{approval_rate:.1%}", border=True)
        st.metric("Average loan amount", f"${portfolio['loan_amount'].mean():,.0f}", border=True)
        st.metric("Average credit score", f"{portfolio['credit_score'].mean():.0f}", border=True)

    outcome_counts = (
        portfolio["loan_status"]
        .value_counts()
        .rename_axis("Decision")
        .reset_index(name="Applications")
    )
    approval_by_score = (
        portfolio.groupby("credit_score_band", observed=False)["approved"]
        .mean()
        .mul(100)
        .rename("Approval rate (%)")
        .reset_index()
        .dropna()
    )
    average_loan_by_outcome = (
        portfolio.groupby("loan_status", as_index=False)["loan_amount"]
        .mean()
        .rename(columns={"loan_status": "Decision", "loan_amount": "Average loan amount"})
    )

    chart_left, chart_right = st.columns(2)
    with chart_left:
        with st.container(border=True):
            st.subheader("Application outcomes")
            st.bar_chart(outcome_counts, x="Decision", y="Applications")
    with chart_right:
        with st.container(border=True):
            st.subheader("Approval rate by credit score")
            st.bar_chart(approval_by_score, x="credit_score_band", y="Approval rate (%)")

    chart_left, chart_right = st.columns(2)
    with chart_left:
        with st.container(border=True):
            st.subheader("Average loan amount by decision")
            st.bar_chart(average_loan_by_outcome, x="Decision", y="Average loan amount")
    with chart_right:
        with st.container(border=True):
            st.subheader("Income and loan amount")
            st.scatter_chart(
                portfolio,
                x="annual_income",
                y="loan_amount",
                color="loan_status",
            )

with underwriter_tab:
    st.subheader("Enter applicant details")
    st.write("Submit the form to see the model estimate and its strongest feature contributions.")

    with st.form("underwriter_form"):
        input_left, input_right = st.columns(2)
        with input_left:
            annual_income = st.number_input(
                "Annual income ($)", min_value=10_000, max_value=500_000, value=65_000, step=5_000
            )
            loan_amount = st.number_input(
                "Loan amount ($)", min_value=1_000, max_value=200_000, value=20_000, step=1_000
            )
            credit_score = st.slider("Credit score", 300, 850, 690)
            employment_years = st.number_input(
                "Years employed", min_value=0.0, max_value=50.0, value=8.0, step=1.0
            )
            loan_term_months = st.selectbox(
                "Loan term", [12, 24, 36, 48, 60], index=2, format_func=lambda value: f"{value} months"
            )
        with input_right:
            current_debt_to_income = st.slider(
                "Current debt-to-income ratio",
                min_value=0.0,
                max_value=1.0,
                value=0.30,
                step=0.01,
                format="%.2f",
                help="Existing monthly debt payments divided by gross monthly income.",
            )
            past_defaults = st.number_input("Past defaults", min_value=0, max_value=10, value=0, step=1)
            credit_utilization = st.slider(
                "Credit utilization", min_value=0.0, max_value=1.0, value=0.30, step=0.01, format="%.2f"
            )
            open_credit_accounts = st.number_input(
                "Open credit accounts", min_value=1, max_value=30, value=5, step=1
            )
            credit_history_years = st.number_input(
                "Credit history (years)", min_value=0.5, max_value=50.0, value=10.0, step=0.5
            )
        submitted = st.form_submit_button("Evaluate application", type="primary")

    if submitted:
        estimated_payment_ratio = (
            12 * loan_amount / loan_term_months / annual_income
        )
        applicant = pd.DataFrame(
            [
                {
                    "annual_income": annual_income,
                    "loan_amount": loan_amount,
                    "credit_score": credit_score,
                    "employment_years": employment_years,
                    "loan_term_months": loan_term_months,
                    "debt_to_income_ratio": current_debt_to_income + estimated_payment_ratio,
                    "past_defaults": past_defaults,
                    "credit_utilization": credit_utilization,
                    "open_credit_accounts": open_credit_accounts,
                    "credit_history_years": credit_history_years,
                }
            ],
            columns=FEATURE_COLUMNS,
        )
        model = load_model(str(MODEL_PATH), model_modified_at)
        approval_index = list(model.classes_).index(1)
        approval_probability = float(model.predict_proba(applicant)[0, approval_index])
        decision = "Approval" if approval_probability >= 0.5 else "Rejection"

        st.subheader("Model estimate")
        with st.container(horizontal=True):
            st.metric("Prediction", decision, border=True)
            st.metric("Approval probability", f"{approval_probability:.1%}", border=True)
            st.metric(
                "Estimated DTI with loan",
                f"{applicant.loc[0, 'debt_to_income_ratio']:.1%}",
                border=True,
            )

        with st.spinner("Preparing the SHAP explanation..."):
            explainer = load_explainer(
                str(MODEL_PATH),
                model_modified_at,
                str(DATABASE_PATH),
                database_modified_at,
            )
            shap_values = explainer(applicant).values

        shap_values = shap_values[0] if shap_values.ndim == 2 else shap_values[0, :, approval_index]
        reasons = (
            pd.DataFrame(
                {
                    "Reason": [DISPLAY_NAMES[name] for name in FEATURE_COLUMNS],
                    "Impact (percentage points)": shap_values * 100,
                }
            )
            .assign(
                magnitude=lambda frame: frame["Impact (percentage points)"].abs(),
                Direction=lambda frame: frame["Impact (percentage points)"].map(
                    lambda value: "Increases approval" if value >= 0 else "Decreases approval"
                ),
            )
            .nlargest(6, "magnitude")
            .sort_values("Impact (percentage points)")
            .drop(columns="magnitude")
        )
        st.subheader("Top reasons behind the estimate")
        st.caption(
            "SHAP shows how each input shifts the model's approval probability: "
            "positive values increase it; negative values decrease it."
        )
        st.bar_chart(
            reasons,
            x="Impact (percentage points)",
            y="Reason",
            horizontal=True,
        )
        st.dataframe(
            reasons,
            hide_index=True,
            column_config={
                "Impact (percentage points)": st.column_config.NumberColumn(
                    format="%.2f pp"
                )
            },
        )

