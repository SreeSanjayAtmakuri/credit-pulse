# AI-Enhanced Loan Approval & Risk Analytics System

An end-to-end credit risk and loan underwriting application built with **Python, SQLite, LightGBM, SHAP, and Streamlit**.

Traditional loan approval models often act as "black boxes," giving a yes/no output without explaining why an applicant was flagged. We built this project to combine gradient-boosted risk scoring with **SHAP (SHapley Additive exPlanations)** so loan officers can inspect both portfolio-level trends and applicant-specific approval/rejection drivers in real time.

## Key Features

- **Relational SQL Data Layer:** Stores applicant demographics and credit bureau records across normalized tables in SQLite (`data/loans.db`), using SQL `JOIN` queries to assemble training features.
- **Domain Feature Engineering:** Computes financial risk indicators such as adjusted Debt-to-Income (DTI) ratio by factoring estimated monthly loan installments against gross monthly income.
- **Gradient Boosted Risk Scoring:** Trains a **LightGBM** classifier tuned for imbalanced credit default patterns and evaluates Precision, Recall, and ROC-AUC.
- **Explainable Underwriting (SHAP):** Generates local feature-attribution breakdowns for every individual applicant so decisions are transparent and auditable.
- **Interactive Underwriter Dashboard:** A two-tab Streamlit web application featuring portfolio analytics and a live applicant risk simulator.

## Project Files

- `data/loans.db` contains the generated applicant and credit bureau records; keep it tracked in Git so the deployed app can load it directly.
- `generate_data.py` creates the SQLite database and populates 2,000 realistic sample records.
- `loan_model.py` loads the relational tables, trains the LightGBM classifier, and configures SHAP explanations.
- `train_model.py` runs the SQL join, computes the adjusted DTI feature, logs evaluation metrics, and saves `loan_model.pkl`.
- `loan_model.pkl` is the serialized model artifact used for live inference.
- `app.py` provides the main Streamlit dashboard with portfolio charts and an individual underwriter view with SHAP breakdowns.
- `streamlit_app.py` runs the standalone interactive prediction interface.
- `requirements.txt` lists all required Python dependencies.

## Set up on Windows

From this project folder, run:

```powershell
uv venv
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
.\.venv\Scripts\python.exe generate_data.py
.\.venv\Scripts\python.exe train_model.py
.\.venv\Scripts\streamlit.exe run app.py
