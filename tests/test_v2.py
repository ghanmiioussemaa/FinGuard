import pandas as pd
from fastapi.testclient import TestClient
from api_v2 import app, engine
from orchestration import build_graph
from monitoring import drift_report
from engine import synthetic

NORMAL = {"amount":10,"hour":12,"velocity":1,"foreign":0}
RISKY = {"amount":10000,"hour":2,"velocity":30,"foreign":1}

def test_routes(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    graph = build_graph(engine)
    for tx in (NORMAL, RISKY):
        result = graph.invoke({"transaction":tx})
        assert result["route"] == ("review" if result["assessment"]["alert"] else "routine")
        assert bool(result["report"])
        if result["route"] == "review":
            assert len(result["attributions"]) == 4

def test_api(monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    client = TestClient(app)
    assert client.get("/health").json()["status"] == "ok"
    result = client.post("/v2/analyze",json=RISKY)
    assert result.status_code == 200, result.text
    assert result.json()["persisted"] is False
    assert client.post("/v2/explain",json=NORMAL).status_code == 200
    assert client.post("/v2/analyze",json={**NORMAL,"amount":-1}).status_code == 422

def test_drift():
    ref=synthetic(500,seed=7)
    same=drift_report(ref,ref)
    assert (same.psi==0).all()
    shifted=ref.copy()
    shifted["amount"]*=100
    assert drift_report(shifted,ref).set_index("feature").loc["amount","psi"]>.25

def test_postgres(monkeypatch):
    import os
    import pytest
    import psycopg
    from storage import save_assessment
    url=os.getenv("TEST_DATABASE_URL")
    if not url:
        pytest.skip("Postgres integration requires TEST_DATABASE_URL")
    monkeypatch.setenv("DATABASE_URL",url)
    assert save_assessment({"risk_score":0.42})
    with psycopg.connect(url) as conn:
        assert conn.execute("SELECT count(*) FROM assessments WHERE payload->>'risk_score' = '0.42'").fetchone()[0]>=1
