import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import average_precision_score, roc_auc_score

FEATURES = ['amount', 'hour', 'velocity', 'foreign']

def synthetic(n=5000, seed=42):
    rng = np.random.default_rng(seed)
    fraud = rng.random(n) < .04
    return pd.DataFrame({'amount': rng.lognormal(4 + fraud*1.6, 1), 'hour': rng.integers(0,24,n), 'velocity': rng.poisson(2+fraud*5), 'foreign': rng.binomial(1,.1+fraud*.5), 'fraud': fraud.astype(int)})

class AnomalyAgent:
    def fit(self, x):
        self.model = IsolationForest(random_state=42).fit(x)
        return self
    def score(self,x):
        return np.clip(.5-self.model.decision_function(x),0,1)

class FraudAgent:
    def fit(self,x,y):
        self.model = RandomForestClassifier(n_estimators=100, class_weight='balanced',random_state=42).fit(x,y)
        return self
    def score(self,x):
        return self.model.predict_proba(x)[:,1]

class RiskAgent:
    def score(self,x):
        return np.clip(.4*(x.amount>500)+.3*(x.velocity>5)+.2*x.foreign+.1*(x.hour<5),0,1)

class Supervisor:
    def __init__(self):
        train,test = train_test_split(synthetic(),test_size=.25,random_state=42,stratify=synthetic().fraud)
        self.anomaly=AnomalyAgent().fit(train.loc[train.fraud==0,FEATURES])
        self.fraud=FraudAgent().fit(train[FEATURES],train.fraud)
        self.risk=RiskAgent()
        scores=self.analyze(test[FEATURES]).risk_score
        self.metrics={'roc_auc':float(roc_auc_score(test.fraud,scores)), 'average_precision':float(average_precision_score(test.fraud,scores))}
    def analyze(self,x):
        x=x[FEATURES].copy()
        if not np.isfinite(x.to_numpy()).all() or (x.amount<0).any() or not x.hour.between(0,23).all() or (x.velocity<0).any() or not x.foreign.isin([0,1]).all():
            raise ValueError('Invalid transaction features')
        out=x.copy()
        out['anomaly_score']=self.anomaly.score(x)
        out['fraud_score']=self.fraud.score(x)
        out['rule_score']=self.risk.score(x)
        out['risk_score']=.3*out.anomaly_score+.5*out.fraud_score+.2*out.rule_score
        out['alert']=out.risk_score>=.5
        out['explanation']=[f'Anomaly={a:.2f}; fraud model={f:.2f}; rules={r:.2f}' for a,f,r in zip(out.anomaly_score,out.fraud_score,out.rule_score)]
        return out
