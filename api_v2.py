from api import app, Transaction, engine
from orchestration import build_graph
from explain import explain_fraud
from storage import save_assessment
import pandas as pd

graph = build_graph(engine)

@app.post("/v2/analyze")
def analyze_v2(transaction: Transaction):
    state = graph.invoke({"transaction": transaction.model_dump()})
    assessment = state["assessment"]
    return {"assessment": assessment, "report": state["report"], "persisted": save_assessment(assessment)}

@app.post("/v2/explain")
def explain(transaction: Transaction):
    return explain_fraud(engine, pd.DataFrame([transaction.model_dump()]))
