# CreditPulse AI — Loan Approval & Risk Analytics System

An end-to-end credit risk and loan underwriting application built with **Python, SQLite, LightGBM, SHAP, and Streamlit**.

Traditional loan approval models often operate as "black boxes," outputting an approval or rejection without explaining why an applicant was flagged. **CreditPulse AI** combines gradient-boosted risk scoring with **SHAP (SHapley Additive exPlanations)** so loan officers and risk managers can inspect both portfolio-level trends and applicant-specific decision drivers in real time.

---

## Live Deployments

- **Enhanced Production UI (v2):** [https://creditpulseai-v2.streamlit.app/](https://creditpulseai-v2.streamlit.app/)
- **Base Development Model (v1):** [https://creditpulseai.streamlit.app/](https://creditpulseai.streamlit.app/)

---

## Why We Use This System (Problem & Value Proposition)

- **Eliminates Manual Bottlenecks:** Automates initial credit risk screening so loan officers can evaluate applications in seconds rather than days.
- **Regulatory & Audit Transparency:** Financial regulations require lenders to provide clear, justifiable reasons when denying credit. SHAP feature attributions translate model predictions into plain-English approval and rejection drivers.
- **Cost-Aware Risk Balance:** Loan defaults are an imbalanced minority class. Optimizing for **ROC-AUC, Precision, and Recall** prevents costly defaults while minimizing false rejections of creditworthy borrowers.
- **Enterprise-Style Data Pipeline:** Uses normalized relational tables and SQL `JOIN` queries rather than flat CSV files to mirror real banking data warehouses.

---

## Key Use Cases

1. **Automated Loan Underwriting Triage:** Instantly score incoming personal or commercial loan applications with default probability estimates.
2. **Adverse Action & Compliance Reporting:** Generate transparent reason codes explaining how factors like Credit Score, Debt-to-Income (DTI) ratio, and past delinquencies impacted an applicant's score.
3. **Portfolio Risk Monitoring:** Track approval rates, default distributions, and exposure across income brackets and credit tiers via interactive visual analytics.
4. **What-If Sensitivity Simulation:** Allow loan officers to adjust loan amounts, tenures, or applicant debt levels to see how restructuring a loan changes its approval outcome.

---

## Key Features

- **Relational SQL Data Layer:** Stores applicant demographics and credit bureau records across normalized tables in SQLite (`data/loans.db`), using SQL `JOIN` queries to assemble training features.
- **Domain Feature Engineering:** Computes financial risk indicators such as adjusted Debt-to-Income (DTI) ratio by factoring estimated monthly loan installments against gross monthly income.
- **Gradient Boosted Risk Scoring:** Trains a **LightGBM** classifier tuned for imbalanced credit default patterns and evaluates Precision, Recall, and ROC-AUC.
- **Explainable Underwriting (SHAP):** Generates local feature-attribution breakdowns for every individual applicant so decisions are transparent and auditable.
- **Interactive Underwriter Dashboard:** A two-tab Streamlit web application featuring portfolio analytics and a live applicant risk simulator.

---

## Project Structure

```text
├── data/
│   └── loans.db            # SQLite relational database (applicants & credit_history tables)
├── generate_data.py        # Generates 2,000+ realistic records and populates data/loans.db
├── loan_model.py           # Configures LightGBM training logic and SHAP explainability
├── train_model.py          # Executes SQL JOINs, engineers DTI features, logs metrics, saves model
├── loan_model.pkl          # Serialized model artifact used for real-time inference
├── app.py                  # Main Streamlit application (Portfolio Analytics + Live Underwriter)
├── streamlit_app.py        # Standalone interactive prediction interface
└── requirements.txt        # Python dependencies for local and cloud deployment
