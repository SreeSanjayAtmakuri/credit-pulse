# Loan approval prediction

A beginner-friendly demo that stores synthetic applications in SQLite, trains a
LightGBM classifier, and uses SHAP to explain individual model estimates. No
separate database server or external data download is needed.

> **Learning demo only:** The generated records are synthetic. Do not use this
> model or its estimates to make real lending decisions.

## Project files

- `generate_data.py` creates the SQLite database and its 2,000 sample records.
- `loan_model.py` loads the two tables, trains the model, and prepares SHAP explanations.
- `train_model.py` trains a LightGBM model from a SQL join, prints evaluation
  metrics, and saves `loan_model.pkl`.
- `app.py` provides portfolio charts and an individual underwriter view with
  probability estimates and SHAP explanations.
- `streamlit_app.py` runs the interactive prediction demo.
- `data/loans.db` contains the generated sample records; keep it in source control so the deployed app can load it.

## Set up on Windows

From this project folder, run:

```powershell
uv venv
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
.\.venv\Scripts\python.exe generate_data.py
.\.venv\Scripts\python.exe train_model.py
.\.venv\Scripts\streamlit.exe run app.py
```

The generator can be run again to recreate the database. It accepts optional
`--records`, `--seed`, and `--output` arguments.

The training script reports metrics for the `Approved` class. Its engineered
debt-to-income estimate adds the estimated monthly loan installment divided by
gross monthly income to the existing DTI value. It assumes no interest and
should be treated as a synthetic-data demo, not a financial measure.

## Database tables

- `applicants`: income, requested loan, credit score, employment, loan term,
  debt-to-income ratio, and the synthetic `loan_status` target.
- `credit_history`: past defaults, credit utilization, number of open accounts,
  and credit-history length. Each row links to one applicant.

`app.py` loads the saved model and uses the SQLite data for portfolio charts
and SHAP background data. Rerun `train_model.py` to rebuild the model. The
training script's test metrics are a basic model check, not a guarantee of
real-world performance.
