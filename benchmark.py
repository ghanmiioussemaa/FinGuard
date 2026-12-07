"""Evaluate a separate supervised baseline on the public ULB credit-card fraud dataset."""
import argparse
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_fscore_support
from sklearn.model_selection import train_test_split

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("csv")
    args=parser.parse_args()
    data=pd.read_csv(args.csv).drop_duplicates()
    features=["Time","Amount"]+[f"V{i}" for i in range(1,29)]
    x,y=data[features],data["Class"]
    xt,xv,yt,yv=train_test_split(x,y,test_size=.2,stratify=y,random_state=42)
    model=RandomForestClassifier(n_estimators=100,class_weight="balanced",random_state=42,n_jobs=-1)
    model.fit(xt,yt)
    scores=model.predict_proba(xv)[:,1]
    p,r,f,_=precision_recall_fscore_support(yv,scores>=.5,average="binary",zero_division=0)
    print({"roc_auc":roc_auc_score(yv,scores),"average_precision":average_precision_score(yv,scores),"precision":p,"recall":r,"f1":f,"test_rows":len(yv)})
if __name__=="__main__": main()
