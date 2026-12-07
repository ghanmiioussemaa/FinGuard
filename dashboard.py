import streamlit as st
import pandas as pd
from engine import Supervisor, synthetic
st.set_page_config(page_title='FinGuard AI',layout='wide')
st.title('FinGuard AI | Financial Risk Monitoring')
@st.cache_resource
def model(): return Supervisor()
file=st.file_uploader('Upload transaction CSV',type='csv')
try:
    data=pd.read_csv(file) if file else synthetic(500,seed=123)
    result=model().analyze(data)
    st.metric('Alerts',int(result.alert.sum()))
    st.metric('Mean risk score',f'{result.risk_score.mean():.3f}')
    st.bar_chart(result.risk_score.value_counts(bins=10).sort_index().rename_axis('Risk interval'))
    st.dataframe(result.sort_values('risk_score',ascending=False))
    st.download_button('Export report',result.to_csv(index=False),'risk_report.csv')
except (ValueError,KeyError,TypeError) as e: st.error(str(e))
st.caption('Research demo using synthetic training data; not validated for real financial decisions.')
