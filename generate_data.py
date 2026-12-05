"""Create a small, realistic synthetic loan dataset in SQLite."""

import argparse
import sqlite3
from pathlib import Path

import numpy as np


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_DB_PATH = PROJECT_DIR / "data" / "loans.db"


def generate_data(
    output_path: Path = DEFAULT_DB_PATH,
    records: int = 2_000,
    seed: int = 42,
) -> Path:
    """Generate applicant and credit-history records and return the database path."""
    if records < 1:
        raise ValueError("records must be at least 1")

    output_path = Path(output_path).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    annual_income = np.clip(rng.lognormal(np.log(65_000), 0.48, records), 20_000, 300_000)
    loan_amount = np.clip(
        annual_income * rng.uniform(0.12, 0.70, records), 5_000, 150_000
    )
    credit_score = np.clip(np.rint(rng.normal(690, 55, records)), 300, 850).astype(int)
    employment_years = np.clip(rng.normal(8, 6, records), 0, 40).round(1)
    loan_term_months = rng.choice([12, 24, 36, 48, 60], records)
    debt_to_income = np.clip(rng.beta(2.3, 5.0, records) + (loan_amount / annual_income) * 0.12, 0.02, 0.75)
    default_chance = np.clip(0.04 + (700 - credit_score) / 1_000, 0.02, 0.35)
    past_defaults = rng.binomial(2, default_chance)
    credit_utilization = np.clip(
        rng.beta(2.2, 4.5, records) + (700 - credit_score) / 1_500, 0.01, 0.99
    )
    open_credit_accounts = np.clip(rng.poisson(5, records) + 1, 1, 18)
    credit_history_years = np.clip(rng.normal(10, 5, records), 0.5, 35).round(1)

    loan_to_income = loan_amount / annual_income
    approval_score = (
        0.45
        + 0.9 * ((credit_score - 660) / 55)
        - 3.5 * (debt_to_income - 0.30)
        - 1.6 * (loan_to_income - 0.35)
        - 1.0 * past_defaults
        - 0.8 * (credit_utilization - 0.35)
        + 0.035 * (employment_years - 8)
    )
    approval_probability = 1 / (1 + np.exp(-approval_score))
    loan_status = np.where(rng.random(records) < approval_probability, "Approved", "Rejected")

    applicants = [
        (
            float(annual_income[i].round(2)),
            float(loan_amount[i].round(2)),
            int(credit_score[i]),
            float(employment_years[i]),
            int(loan_term_months[i]),
            float(debt_to_income[i].round(3)),
            str(loan_status[i]),
        )
        for i in range(records)
    ]
    credit_history = [
        (
            i + 1,
            int(past_defaults[i]),
            float(credit_utilization[i].round(3)),
            int(open_credit_accounts[i]),
            float(credit_history_years[i]),
        )
        for i in range(records)
    ]

    with sqlite3.connect(output_path) as connection:
        connection.execute("PRAGMA foreign_keys = ON")
        connection.executescript(
            """
            DROP TABLE IF EXISTS credit_history;
            DROP TABLE IF EXISTS applicants;

            CREATE TABLE applicants (
                applicant_id INTEGER PRIMARY KEY,
                annual_income REAL NOT NULL CHECK (annual_income > 0),
                loan_amount REAL NOT NULL CHECK (loan_amount > 0),
                credit_score INTEGER NOT NULL CHECK (credit_score BETWEEN 300 AND 850),
                employment_years REAL NOT NULL CHECK (employment_years >= 0),
                loan_term_months INTEGER NOT NULL CHECK (loan_term_months > 0),
                debt_to_income REAL NOT NULL CHECK (debt_to_income BETWEEN 0 AND 1),
                loan_status TEXT NOT NULL CHECK (loan_status IN ('Approved', 'Rejected'))
            );

            CREATE TABLE credit_history (
                history_id INTEGER PRIMARY KEY,
                applicant_id INTEGER NOT NULL UNIQUE,
                past_defaults INTEGER NOT NULL CHECK (past_defaults >= 0),
                credit_utilization REAL NOT NULL CHECK (credit_utilization BETWEEN 0 AND 1),
                open_credit_accounts INTEGER NOT NULL CHECK (open_credit_accounts > 0),
                credit_history_years REAL NOT NULL CHECK (credit_history_years > 0),
                FOREIGN KEY (applicant_id) REFERENCES applicants (applicant_id)
            );
            """
        )
        connection.executemany(
            """
            INSERT INTO applicants (
                annual_income, loan_amount, credit_score, employment_years,
                loan_term_months, debt_to_income, loan_status
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            applicants,
        )
        connection.executemany(
            """
            INSERT INTO credit_history (
                applicant_id, past_defaults, credit_utilization,
                open_credit_accounts, credit_history_years
            ) VALUES (?, ?, ?, ?, ?)
            """,
            credit_history,
        )

    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a synthetic loan database.")
    parser.add_argument("--records", type=int, default=2_000, help="Number of applicants.")
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_DB_PATH,
        help=f"Database file to create (default: {DEFAULT_DB_PATH}).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for repeatable data.")
    args = parser.parse_args()

    try:
        database_path = generate_data(args.output, args.records, args.seed)
    except ValueError as error:
        parser.error(str(error))
    print(f"Created {args.records:,} synthetic applicants in {database_path}")


if __name__ == "__main__":
    main()
