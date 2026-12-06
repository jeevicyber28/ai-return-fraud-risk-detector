# AI-Powered Return Fraud Risk Detection System

A Streamlit decision-support application for scoring e-commerce return requests, reviewing behavioral signals, tracking outcomes, and exporting masked reports. The interface uses a blue and white theme. The project is designed for the AI Risk Manager Hackathon and portfolio demonstrations.

## What the application does

- Scores one return request or a validated CSV batch and assigns Low, Medium, or High risk.
- Shows local feature perturbation explanations and a compact list of risk indicators.
- Uses previous requests for a known pseudonymous customer to update prior return count and recency.
- Stores request details and review decisions in SQLite. First run asks you to create an administrator; no default password is shipped.
- Provides analytics, a flagged request review queue, an audit log, and formula-safe CSV and Markdown exports.
- Masks email addresses and replaces order/customer IDs with keyed pseudonyms before live requests are saved. A random local key is created in `data/.pii_pepper`; deployments should inject `RETURN_FRAUD_PII_PEPPER` from a secret manager instead.

## Project structure

```text
ai-return-fraud-risk-detector/
├── app.py                    # Streamlit pages and user workflows
├── requirements.txt
├── README.md
├── .streamlit/config.toml    # Blue and white theme
├── data/                     # Generated synthetic CSV and local SQLite database
├── models/                   # Trained pipeline and evaluation metrics
├── src/
│   ├── bootstrap.py          # First-run dataset/model/database setup
│   ├── config.py             # Paths, categories, thresholds, and cost assumptions
│   ├── data_generator.py     # Reproducible synthetic return dataset
│   ├── database.py           # SQLite, authentication, review queue, audit events
│   ├── explainer.py          # Risk scoring and local explanations
│   ├── features.py           # Pre-request behavioral feature engineering
│   ├── ml_pipeline.py        # CV model selection and temporal holdout evaluation
│   ├── reporting.py          # CSV and Markdown exports
│   ├── security.py           # Validation, password hashes, pseudonymization
│   └── ui_styles.py          # Blue and white UI components
└── tests/                    # Unit and integration tests
```

## Build and run step by step

Use Python 3.10 or newer. From PowerShell in this folder:

1. Create and activate a virtual environment:

   ```powershell
   py -3.11 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. Install the project dependencies:

   ```powershell
   python -m pip install --upgrade pip
   python -m pip install -r requirements.txt
   ```

3. (Optional) Set a stable pseudonymization secret before generating data. If omitted, the app creates a random local key in `data/.pii_pepper`. Keep the same value while using the same SQLite database; changing it prevents new requests from matching older pseudonymous customer IDs.

   ```powershell
   $env:RETURN_FRAUD_PII_PEPPER = (python -c "import secrets; print(secrets.token_hex(32))")
   ```

   Save the generated value in your local secret manager if you need it across sessions. Never commit it. For deployments, inject the secret from a secret manager.

4. Generate the reproducible 2,400-row synthetic dataset and train/evaluate the model:

   ```powershell
   python -m src.data_generator
   python -m src.ml_pipeline
   ```

   Training writes `data/sample_returns.csv`, `models/fraud_model.joblib`, and `models/model_metrics.json`. The app can also create these automatically on first launch.

5. Launch the dashboard:

   ```powershell
   python -m streamlit run app.py
   ```

6. On the first visit, create the administrator account in the browser. Use a unique password of at least 12 characters. Then sign in and explore the overview, real-time analyzer, transaction management, review queue, model evaluation, and report pages.

On the managed Windows environment used to assemble this project, Windows Application Control blocked Pandas' compiled extension from loading. I could syntax-compile the Python source, but could not execute training or pytest here; no model metrics are claimed or bundled. If the same policy affects your machine, use a Python environment approved by your administrator, then run the commands above.

## Testing instructions

Run the automated suite from the project root:

```powershell
python -m pytest -v
```

Manual demonstration flow:

1. Open **Model Performance & Cost** and inspect the selected model, temporal holdout metrics, confusion matrix, threshold table, and stated cost assumptions.
2. In **Real-Time Risk Analyzer**, submit a request with a unique order ID. Observe the score, risk tier, feature perturbation chart, and saved record.
3. Submit another request using the same customer ID. The saved prior request count and return recency will be used when scoring.
4. Open **Admin Review Panel**, change a flagged item to an appropriate status, and verify the timestamped audit entry.
5. Download the CSV and Markdown reports. Confirm that the export contains pseudonymous identifiers and masked email only.

The database and trained model are local demo artifacts. The project does not issue refunds, contact customers, or make final fraud determinations.

## Git and GitHub

Initialize version control after reviewing the ignore rules:

```powershell
git init
git add .
git status --short
git commit -m "Build return fraud risk detection demo"
```

The SQLite database, local pseudonymization key, virtual environment, and serialized model are ignored. The synthetic CSV and model evaluation JSON are suitable to include. Create an empty repository on GitHub, add its URL as `origin`, then push the `main` branch.

## Machine-learning method and honest limits

- The sample rows and labels are synthetic. The generator assigns latent behavioral profiles and samples outcomes from a noisy rule-based probability; it is not a merchant dataset and does not establish real-world fraud performance.
- Training sorts the synthetic records by request time, holds the latest 20% out for one final evaluation, and performs 5-fold stratified cross-validation on the earlier training portion to select among Logistic Regression, Random Forest, and HistGradientBoosting.
- The held-out report contains precision, recall, F1, ROC-AUC, PR-AUC, confusion matrix, and train/test F1 gap. Threshold sensitivity is reported separately from the default 0.50 evaluation threshold. Risk bands are Low below 0.35, Medium from 0.35 to below 0.70, and High at or above 0.70.
- False-positive cost uses a configurable per-review/customer-friction estimate. Missed-fraud loss and prevented loss use order value multiplied by an assumed recovery rate. These are illustrative estimates, not observed merchant costs or savings.
- Explanations replace one feature at a time with a training baseline and measure the resulting model score change. This is a local diagnostic aid; correlated inputs mean the changes are not causal proof.
- For a real deployment, use verified merchant outcomes, validate feature availability at decision time, monitor drift and subgroup error rates, calibrate scores, tune thresholds to review capacity, and add a production identity/authorization and data-retention design. SQLite and this demo authentication are intended for a local hackathon application, not a multi-tenant production service.

## Security notes

- Passwords are stored as salted PBKDF2-HMAC-SHA256 hashes, never as plaintext.
- User-provided fields are normalized and range-checked before scoring. SQL uses bound parameters.
- Raw email and raw IDs are not persisted for live requests. Email is masked; IDs are keyed pseudonyms. The pseudonymization secret is an environment variable and must remain stable for history matching.
- CSV exports neutralize spreadsheet formula prefixes.
- Synthetic example IDs and emails are fake. Do not put real customer data into the demo database without a deployment-specific security review, encryption/backup plan, access policy, and retention schedule.
learn grow and perform
