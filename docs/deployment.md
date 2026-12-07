# Deployment
## Local full stack
Copy .env.example to .env, choose a local URL-safe database password, and run docker compose up --build. The API is at localhost:8000/docs and dashboard at localhost:8501. The local services are bound to loopback.

## Streamlit Community Cloud (synthetic demo only)
Sign in at https://share.streamlit.io/ with GitHub, select ghanmiioussemaa/FinGuard, branch main, entrypoint dashboard.py, and deploy. Do not upload confidential transaction data. The standalone dashboard does not need a Groq key or database.

The public cloud application must be created from an authenticated hosting account. No hosted URL is claimed yet. For production, add authentication, authorization, rate limiting, TLS, secret management, encrypted storage, retention policies and a validation process.
