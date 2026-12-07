import pytest
from engine import Supervisor, synthetic

def test_scores():
    model=Supervisor()
    result=model.analyze(synthetic(100,123))
    assert len(result)==100
    assert result.risk_score.between(0,1).all()
    assert 0<=model.metrics['roc_auc']<=1

def test_invalid():
    model=Supervisor()
    x=synthetic(10); x.loc[0,'amount']=-1
    with pytest.raises(ValueError): model.analyze(x)
