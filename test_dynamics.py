from datetime import datetime, timedelta, timezone
import json
from screener.dynamics import build_dynamics
from screener.observation import hourly_name

def test_point_in_time_and_missing(tmp_path):
    now=datetime(2026,12,27,12,tzinfo=timezone.utc)
    def row(price,flow): return {'symbol':'X','price':price,'futures_imbalance_4h':flow}
    records=[{'fetched_at':(now+timedelta(minutes=m)).isoformat(),'contract_type':'PERPETUAL','symbols':[{'symbol':'X','market':row(10,flow)}]} for m,flow in [(-30,2),(-29,99),(1,100)]]
    for record in records:
        with (tmp_path/hourly_name(record["fetched_at"])).open("a") as out:
            out.write(json.dumps(record)+"\n")
    d=build_dynamics(tmp_path,now,'PERPETUAL',[row(11,5)],{'X'})['X']
    assert d['changes']['futures_imbalance_4h:30m']['value']==3
    assert d['changes']['futures_imbalance_4h:15m']['value']==-94
    assert d['changes']['pfr_oiw_pct:30m']['value'] is None
    assert d['long_hypotheses']['SPOT_LIQ_SEQUENCE'] is None

def test_no_history(tmp_path):
    d=build_dynamics(tmp_path,datetime.now(timezone.utc),'PERPETUAL',[{'symbol':'X'}],{'X'})['X']
    assert all(v['status']=='UNAVAILABLE' for v in d['changes'].values())

def test_anchor_falls_back_to_available_field(tmp_path):
    now=datetime(2026,12,27,12,tzinfo=timezone.utc)
    records=[{'fetched_at':(now-timedelta(minutes=m)).isoformat(),'contract_type':'PERPETUAL','symbols':[{'symbol':'X','market':market}]} for m,market in [(30,{}),(35,{'futures_imbalance_4h':2})]]
    for record in records:
        with (tmp_path/hourly_name(record["fetched_at"])).open("a") as out:
            out.write(json.dumps(record)+"\n")
    d=build_dynamics(tmp_path,now,'PERPETUAL',[{'symbol':'X','futures_imbalance_4h':5}],{'X'})['X']['changes']['futures_imbalance_4h:30m']
    assert d['value']==3 and d['actual_minutes']==35

def test_rank_quality_and_population():
    from screener.dynamics import snapshot
    rows=[{'symbol':'X','oi_chg24_pct':2},{'symbol':'BTC','oi_chg24_pct':1},{'symbol':'BAD','oi_chg24_pct':999,'quality_flags':['BAD']}]
    result=snapshot(rows,min_rank_rows=2)
    assert result['X']['oi_chg24_pct_population']==2
    assert result['X']['oi_chg24_pct_relative_median']==0.5
    assert result['BAD']['oi_chg24_pct_rank'] is None
    assert snapshot(rows,min_rank_rows=3)['X']['oi_chg24_pct_rank'] is None


def test_delta_quality_and_evidence(tmp_path):
    now=datetime(2026,12,27,12,tzinfo=timezone.utc)
    records=[{'fetched_at':(now-timedelta(minutes=m)).isoformat(),'contract_type':'PERPETUAL','symbols':[{'symbol':'X','market':{'spot_imbalance_4h':v,'liq_long24_usd':100},'derived':{'quality_flags':['FLAG']}}]} for m,v in [(480,1),(120,3)]]
    for record in records:
        with (tmp_path/hourly_name(record["fetched_at"])).open("a") as out:
            out.write(json.dumps(record)+"\n")
    d=build_dynamics(tmp_path,now,'PERPETUAL',[{'symbol':'X','spot_imbalance_4h':4,'liq_long24_usd':50}],{'X'})['X']
    assert d['changes']['spot_imbalance_4h:120m']['quality_status']=='FLAGGED'
    assert d['stage_evidence']['spot_imbalance_4h']['value']==2
    assert d['stage_evidence']['spot_imbalance_4h']['actual_minutes']==360
