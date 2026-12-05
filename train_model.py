"""Train and save a LightGBM loan approval model from the SQLite database."""

import pickle
import sqlite3
from pathlib import Path

import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split


PROJECT_DIR = Path(__file__).resolve().parent
DATABASE_PATH = PROJECT_DIR / "data" / "loans.db"
MODEL_PATH = PROJECT_DIR / "loan_model.pkl"

QUERY = """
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

FEATURE_COLUMNS = [
    "annual_income",
    "loan_amount",
    "credit_score",
    "employment_years",
    "loan_term_months",
    "debt_to_income_ratio",
    "past_defaults",
    "credit_utilization",
    "open_credit_accounts",
    "credit_history_years",
]


def load_data(database_path: Path) -> tuple[pd.DataFrame, pd.Series]:
    """Fetch joined records and calculate an estimated debt-to-income ratio."""
    if not database_path.is_file():
        raise FileNotFoundError(
            f"Database not found: {database_path}. Run `python generate_data.py` first."
        )

    with sqlite3.connect(database_path) as connection:
        data = pd.read_sql_query(QUERY, connection)

    if data.empty:
        raise ValueError(f"No joined applicant records found in {database_path}.")
    if (data["annual_income"] <= 0).any() or (data["loan_term_months"] <= 0).any():
        raise ValueError("Annual income and loan term must be greater than zero.")

    # Add the estimated monthly installment-to-income ratio to the existing DTI.
    monthly_payment_ratio = (
        12 * data["loan_amount"] / data["loan_term_months"] / data["annual_income"]
    )
    features = data.drop(columns=["loan_status"])
    features["debt_to_income_ratio"] = features.pop("debt_to_income") + monthly_payment_ratio
    features = features[FEATURE_COLUMNS]
    target = (data["loan_status"] == "Approved").astype("int8")

    if target.nunique() != 2:
        raise ValueError("Training data must include both approved and rejected applications.")
    return features, target


def main() -> None:
    features, target = load_data(DATABASE_PATH)
    x_train, x_test, y_train, y_test = train_test_split(
        features, target, test_size=0.2, random_state=42, stratify=target
    )

    model = LGBMClassifier(
        n_estimators=160,
        learning_rate=0.05,
        num_leaves=15,
        class_weight="balanced",
        random_state=42,
        verbosity=-1,
    )
    model.fit(x_train, y_train)

    predictions = model.predict(x_test)
    approval_probabilities = model.predict_proba(x_test)[:, list(model.classes_).index(1)]
    precision = precision_score(y_test, predictions, pos_label=1, zero_division=0)
    recall = recall_score(y_test, predictions, pos_label=1, zero_division=0)
    roc_auc = roc_auc_score(y_test, approval_probabilities)

    with MODEL_PATH.open("wb") as model_file:
        pickle.dump(model, model_file)

    print(f"Training records: {len(x_train):,}; test records: {len(x_test):,}")
    print(f"Positive class: Approved ({int(target.sum()):,} of {len(target):,} records)")
    print(f"Precision (Approved): {precision:.3f}")
    print(f"Recall (Approved):    {recall:.3f}")
    print(f"ROC-AUC:              {roc_auc:.3f}")
    print(f"Saved trained model to: {MODEL_PATH}")


if __name__ == "__main__":
    main()
