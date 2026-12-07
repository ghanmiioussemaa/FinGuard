"""Separate benchmark on ULB anonymized credit-card data; not the live synthetic model."""
import argparse
import json
from pathlib import Path
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_fscore_support
from sklearn.model_selection import train_test_split

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("csv",nargs="?")
    parser.add_argument("--output",default="artifacts/benchmark.json")
    args=parser.parse_args()
    if args.csv:
        data=pd.read_csv(args.csv)
    else:
        data=fetch_openml(data_id=1597,as_frame=True).frame
    data=data.drop_duplicates()
    features=["Time","Amount"]+[f"V{i}" for i in range(1,29)]
    x,y=data[features].astype(float),data["Class"].astype(int)
    xt,xv,yt,yv=train_test_split(x,y,test_size=.2,stratify=y,random_state=42)
    model=RandomForestClassifier(n_estimators=100,class_weight="balanced",random_state=42,n_jobs=-1)
    model.fit(xt,yt)
    anomaly=IsolationForest(n_estimators=100,random_state=42,n_jobs=-1).fit(xt[yt==0])
    scores=model.predict_proba(xv)[:,1]
    p,r,f,_=precision_recall_fscore_support(yv,scores>=.5,average="binary",zero_division=0)
    anomaly_scores=-anomaly.decision_function(xv)
    result={"dataset":"ULB credit card fraud","split":"stratified 80/20, seed 42","train_rows":len(yt),"test_rows":len(yv),"test_positives":int(yv.sum()),"random_forest":{"roc_auc":roc_auc_score(yv,scores),"average_precision":average_precision_score(yv,scores),"precision":p,"recall":r,"f1":f},"isolation_forest":{"roc_auc":roc_auc_score(yv,anomaly_scores),"average_precision":average_precision_score(yv,anomaly_scores)}}
    path=Path(args.output)
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
if __name__=="__main__": main()
