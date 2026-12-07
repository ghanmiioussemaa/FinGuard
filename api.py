from fastapi import FastAPI
from pydantic import BaseModel, Field
import pandas as pd
from engine import Supervisor
app=FastAPI(title='FinGuard AI')
engine=Supervisor()
class Transaction(BaseModel):
    amount: float = Field(ge=0)
    hour: int = Field(ge=0,le=23)
    velocity: int = Field(ge=0)
    foreign: int = Field(ge=0,le=1)
@app.get('/metrics')
def metrics(): return engine.metrics
@app.post('/analyze')
def analyze(transaction: Transaction):
    return engine.analyze(pd.DataFrame([transaction.model_dump()])).to_dict('records')[0]
