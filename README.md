# FinGuard AI
**Financial risk monitoring and anomaly detection | AI Engineering portfolio project**

[![CI](https://github.com/ghanmiioussemaa/FinGuard/actions/workflows/ci.yml/badge.svg)](https://github.com/ghanmiioussemaa/FinGuard/actions)

FinGuard combines specialized ML components with a LangGraph reporting workflow for human review of suspicious transactions.

## Architecture
```mermaid
flowchart TD
 A[Transaction] --> B[Isolation Forest]
 A --> C[Random Forest]
 A --> D[Risk rules]
 B --> E[Supervisor]
 C --> E
 D --> E
 E --> F[LangGraph report]
 F --> G[Optional Groq LLM]
 E --> H[PostgreSQL]
 E --> I[SHAP explanation]
 E --> J[Streamlit dashboard]
```

The dashboard uses the local scoring engine; the V2 API adds orchestration, persistence and SHAP. The LLM receives aggregate scores only and falls back to deterministic reporting when unavailable.

## Quick start
```bash
pip install -r requirements-v2.txt
python -m pytest
uvicorn api_v2:app --reload
# Separate terminal:
streamlit run dashboard.py
```
API documentation: http://localhost:8000/docs

Docker: copy .env.example to .env, set a local database password and optionally GROQ_API_KEY and GROQ_MODEL, then run `docker compose up --build`. Never commit secrets.

## API
- GET /metrics — held-out synthetic evaluation
- POST /analyze — original scoring
- POST /v2/analyze — graph report and optional persistence
- POST /v2/explain — absolute SHAP feature contributions for the fraud model

Example payload: `{"amount":100,"hour":12,"velocity":2,"foreign":0}`.

## Evaluation
Synthetic data is generated deterministically. A separate baseline benchmark supports the [ULB credit card fraud dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud). Download creditcard.csv and run `python benchmark.py creditcard.csv`. It reports ROC-AUC, average precision, precision, recall and F1 on a stratified holdout. This baseline uses anonymized PCA features and is not the same model as the synthetic transaction engine. Real-data results have not yet been measured.

## Status and limitations
Research prototype; not a production fraud decision system. Risk scores are heuristic, not calibrated probabilities. V2 integrations and container deployment require runtime validation. No authentication or production privacy controls. Dashboard screenshots will be added after a verified local run.

## Author
Oussema Ghanmi — Data Science engineering student, ENSI.
