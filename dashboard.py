import streamlit as st
import pandas as pd
from engine import Supervisor, synthetic
from monitoring import drift_report

st.set_page_config(page_title="FinGuard AI",layout="wide")
st.title("FinGuard AI | Financial Risk Monitoring")
st.caption("Synthetic-trained research prototype • Human review only")
@st.cache_resource
def model(): return Supervisor()
file=st.sidebar.file_uploader("Upload transaction CSV",type="csv")
threshold=st.sidebar.slider("Review threshold",0.0,1.0,0.5,0.05)
st.sidebar.info("Do not upload sensitive or confidential financial data.")
try:
    data=pd.read_csv(file) if file else synthetic(500,seed=123)
    if not 1<=len(data)<=10000:
        raise ValueError("Provide 1 to 10000 transactions")
    result=model().analyze(data)
    result["alert"]=result.risk_score>=threshold
    a,b,c,d=st.columns(4)
    a.metric("Transactions scored",len(result))
    b.metric("Alerts",int(result.alert.sum()))
    c.metric("Mean risk",f"{result.risk_score.mean():.3f}")
    d.metric("Review rate",f"{result.alert.mean():.1%}")
    overview, alerts, drift, evaluation=st.tabs(["Overview","Review queue","Feature drift","Evaluation"])
    with overview:
        st.subheader("Risk score distribution")
        histogram=pd.cut(result.risk_score,bins=10,include_lowest=True).value_counts(sort=False)
        histogram.index=histogram.index.astype(str)
        st.bar_chart(histogram)
        st.subheader("Highest-risk transactions")
        st.dataframe(result.sort_values("risk_score",ascending=False).head(20),use_container_width=True)
    with alerts:
        st.dataframe(result[result.alert].sort_values("risk_score",ascending=False))
        st.download_button("Export risk report",result.to_csv(index=False),"risk_report.csv")
    with drift:
        st.caption("PSI compares current data against a synthetic reference. Thresholds are illustrative.")
        st.dataframe(drift_report(data))
    with evaluation:
        st.caption("Held-out synthetic evaluation; not real-world performance.")
        st.json(model().metrics)
except (ValueError,KeyError,TypeError) as e:
    st.error(str(e))
