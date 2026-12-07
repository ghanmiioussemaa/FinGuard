import numpy as np
import shap
from engine import FEATURES

def explain_fraud(engine, transactions):
    x = transactions[FEATURES]
    explainer = shap.TreeExplainer(engine.fraud.model)
    values = explainer(x).values
    if values.ndim == 3:
        values = values[:,:,1]
    return [{"feature": name, "mean_abs_shap": float(score)} for name,score in zip(FEATURES,np.abs(values).mean(axis=0))]
