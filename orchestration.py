import os
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langchain_groq import ChatGroq
import pandas as pd
from engine import Supervisor

class State(TypedDict, total=False):
    transaction: dict
    assessment: dict
    report: str

def build_graph(engine=None):
    engine = engine or Supervisor()
    def assess(state):
        return {"assessment": engine.analyze(pd.DataFrame([state["transaction"]])).to_dict("records")[0]}
    def report(state):
        assessment = state["assessment"]
        fallback = assessment["explanation"]
        if not os.getenv("GROQ_API_KEY"):
            return {"report": fallback}
        # Send scores only, not raw financial records.
        scores = {k: float(assessment[k]) for k in ("anomaly_score","fraud_score","rule_score","risk_score")}
        try:
            llm = ChatGroq(model=os.environ["GROQ_MODEL"], temperature=0)
            response = llm.invoke([("system","Explain these heuristic risk scores for human review. Do not claim fraud is proven or recommend automatic blocking."),("human",str(scores))])
            return {"report": str(response.content)}
        except Exception:
            return {"report": fallback}
    graph = StateGraph(State)
    graph.add_node("assess", assess)
    graph.add_node("report", report)
    graph.add_edge(START,"assess")
    graph.add_edge("assess","report")
    graph.add_edge("report",END)
    return graph.compile()
