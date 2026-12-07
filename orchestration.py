import os
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langchain_groq import ChatGroq
import pandas as pd
from engine import Supervisor
from explain import explain_fraud

class State(TypedDict, total=False):
    transaction: dict
    assessment: dict
    report: str
    route: str
    attributions: list
    report_source: str

def build_graph(engine=None):
    engine = engine or Supervisor()
    def assess(state):
        assessment = engine.analyze(pd.DataFrame([state["transaction"]])).to_dict("records")[0]
        return {"assessment": assessment, "route": "review" if assessment["alert"] else "routine"}
    def routine(state):
        return {"report":state["assessment"]["explanation"],"report_source":"deterministic","attributions":[]}
    def investigate(state):
        return {"attributions":explain_fraud(engine,pd.DataFrame([state["transaction"]]))}
    def report(state):
        assessment = state["assessment"]
        fallback = {"report":assessment["explanation"],"report_source":"deterministic"}
        if not os.getenv("GROQ_API_KEY") or not os.getenv("GROQ_MODEL"):
            return fallback
        scores = {k: float(assessment[k]) for k in ("anomaly_score","fraud_score","rule_score","risk_score")}
        try:
            llm = ChatGroq(model=os.environ["GROQ_MODEL"], temperature=0,timeout=15,max_retries=1)
            response = llm.invoke([("system","Explain these heuristic risk scores for human review. Do not claim fraud is proven or recommend automatic blocking."),("human",str(scores))])
            return {"report":str(response.content),"report_source":"groq"}
        except Exception:
            return fallback
    graph = StateGraph(State)
    graph.add_node("assess",assess)
    graph.add_node("routine",routine)
    graph.add_node("investigate",investigate)
    graph.add_node("report",report)
    graph.add_edge(START,"assess")
    graph.add_conditional_edges("assess",lambda s:s["route"],{"review":"investigate","routine":"routine"})
    graph.add_edge("investigate","report")
    graph.add_edge("routine",END)
    graph.add_edge("report",END)
    return graph.compile()
