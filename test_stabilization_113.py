from datetime import datetime, timezone
import json
import pytest
from screener.storage import Store
from screener.merge_state import merge_state
from screener.binance import SpotMarketClient, SpotDataError
from screener.dynamics import build_dynamics

def test_observation_retry_and_merge(tmp_path):
    a,b=Store(tmp_path/'a'),Store(tmp_path/'b')
    base=dict(fetched_at=datetime(2026,12,27,tzinfo=timezone.utc),contract_type='PERPETUAL',row_count=1,symbols=[{'symbol':'X','market':{'price':1}}],diagnostics_phase='BASE')
    post={**base,'diagnostics_phase':'POST_NOTIFICATION','symbols':[{'symbol':'X','market':{'price':1},'market_dynamics':{'x':2}}]}
    a.record_candidate_observation(base); b.record_candidate_observation(base)
    path=a.record_candidate_observation(post,replace_base=True)
    a.record_candidate_observation(post,replace_base=True); a.record_candidate_observation(base)
    assert len(path.read_text().splitlines())==1
    merge_state(a.data_dir,b.data_dir); merge_state(b.data_dir,a.data_dir)
    assert json.loads(path.read_text())['diagnostics_phase']=='POST_NOTIFICATION'
    with pytest.raises(ValueError): a.record_candidate_observation({**base,'symbols':[{'symbol':'X','market':{'price':2}}]})

def test_spot_rate_limit_stops_requests(monkeypatch):
    c=SpotMarketClient(min_interval_sec=0)
    calls=[]
    class Response:
        status_code=429
        headers={'Retry-After':'120'}
    def get(*a,**k): calls.append(1); return Response()
    monkeypatch.setattr(c.session,'get',get)
    for _ in range(2):
        with pytest.raises(SpotDataError): c._get_json('/test')
    assert len(calls)==1 and c.retry_after_seconds==120

def test_spot_cooldown_merge_independent(tmp_path):
    a,b=Store(tmp_path/'a'),Store(tmp_path/'b')
    a.record_binance_cooldown(120,spot=True)
    merge_state(a.data_dir,b.data_dir)
    assert b.binance_cooldown_remaining(spot=True)>0
    assert b.binance_cooldown_remaining()==0

def test_expired_dynamics_budget(tmp_path):
    assert build_dynamics(tmp_path,datetime.now(timezone.utc),'PERPETUAL',[{'symbol':'X'}],{'X'},deadline=0)=={}
