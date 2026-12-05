"""Data loading, model training, and SHAP explanations for the loan app."""

import sqlite3
from pathlib import Path

import pandas as pd
import shap
from lightgbm import LGBMClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split


FEATURE_COLUMNS = [
    "annual_income",
    "loan_amount",
    "credit_score",
    "employment_years",
    "loan_term_months",
    "debt_to_income",
    "past_defaults",
    "credit_utilization",
    "open_credit_accounts",
    "credit_history_years",
]


def load_training_data(database_path: Path) -> tuple[pd.DataFrame, pd.Series]:
    """Join both SQLite tables and return model features and approval labels."""
    query = """
        SELECT
            a.annual_income,
            a.loan_amount,
            a.credit_score,
            a.employment_years,
            a.loan_term_months,
            a.debt_to_income,
            c.past_defaults,
            c.credit_utilization,
            c.open_credit_accounts,
            c.credit_history_years,
            a.loan_status
        FROM applicants AS a
        JOIN credit_history AS c ON c.applicant_id = a.applicant_id
        ORDER BY a.applicant_id
    """
    with sqlite3.connect(database_path) as connection:
        data = pd.read_sql_query(query, connection)

    if data.empty:
        raise ValueError(
            f"No loan records found in {database_path}. Run `python generate_data.py` first."
        )
    features = data[FEATURE_COLUMNS]
    target = (data["loan_status"] == "Approved").astype("int8")
    if target.nunique() != 2:
        raise ValueError("Training data must include both approved and rejected applications.")
    return features, target


def train_model(database_path: Path) -> tuple[LGBMClassifier, shap.TreeExplainer, dict[str, float]]:
    """Train a LightGBM model and return it with its explainer and test metrics."""
    features, target = load_training_data(database_path)
    x_train, x_test, y_train, y_test = train_test_split(
        features, target, test_size=0.2, random_state=42, stratify=target
    )

    model = LGBMClassifier(
        n_estimators=160,
        learning_rate=0.05,
        num_leaves=15,
        random_state=42,
        verbosity=-1,
    )
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)
    probabilities = model.predict_proba(x_test)[:, list(model.classes_).index(1)]
    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
    }

    background = x_train.sample(n=min(100, len(x_train)), random_state=42)
    explainer = shap.TreeExplainer(
        model,
        data=background,
        model_output="probability",
        feature_perturbation="interventional",
    )
    return model, explainer, metrics
