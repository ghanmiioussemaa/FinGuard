from api import app, Transaction, engine
from orchestration import build_graph
from explain import explain_fraud
from storage import save_assessment
from monitoring import drift_report
from fastapi import HTTPException
import pandas as pd
import psycopg

graph = build_graph(engine)

@app.get("/health")
def health():
    return {"status":"ok","model":"synthetic-prototype"}

@app.post("/v2/analyze")
def analyze_v2(transaction: Transaction):
    state = graph.invoke({"transaction": transaction.model_dump()})
    assessment = state["assessment"]
    try:
        persisted = save_assessment(assessment)
    except psycopg.Error:
        raise HTTPException(503,"Assessment storage unavailable")
    return {"assessment":assessment,"report":state["report"],"route":state["route"],"attributions":state["attributions"],"report_source":state["report_source"],"persisted":persisted}

@app.post("/v2/explain")
def explain(transaction: Transaction):
    return explain_fraud(engine, pd.DataFrame([transaction.model_dump()]))

@app.post("/v2/drift")
def drift(transactions: list[Transaction]):
    if not 1 <= len(transactions) <= 10000:
        raise HTTPException(422,"Provide 1 to 10000 transactions")
    return drift_report(pd.DataFrame([t.model_dump() for t in transactions])).to_dict("records")
