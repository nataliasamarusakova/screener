import json
from datetime import datetime, timezone, timedelta
from screener.observation import reconcile
from screener.merge_state import merge_state
from screener.dynamics import build_dynamics

def test_recomputed_timestamp_idempotence():
    a={'diagnostics_phase':'POST_NOTIFICATION','symbols':[], 'available_at':'2026-12-27T00:00:00Z'}
    b={**a,'available_at':'2026-12-27T00:01:00Z'}
    assert reconcile(a,b)==reconcile(b,a)==a

def test_isolated_analytics_conflict(tmp_path):
    a,b=tmp_path/'a',tmp_path/'b'
    from screener.state_schema import ensure_state_schema
    for folder,count in [(a,2),(b,1)]:
        ensure_state_schema(folder,create=True)
        d=folder/'candidate_observations';d.mkdir(parents=True)
        (d/'2026-12-27-00.jsonl').write_text(json.dumps({'fetched_at':'2026-12-27T00:00:00+00:00','contract_type':'PERPETUAL','row_count':count,'symbols':[]})+'\n')
    before=(b/'candidate_observations/2026-12-27-00.jsonl').read_bytes()
    merge_state(a,b,isolate_analytics=True)
    assert (b/'notifications.jsonl').exists()
    assert (b/'candidate_observations/2026-12-27-00.jsonl').read_bytes()==before
    assert len(list((b/'analytics_conflicts').glob('*.json')))==1
    merge_state(a,b,isolate_analytics=True)
    assert len(list((b/'analytics_conflicts').glob('*.json')))==1

def test_missing_current_value_quality(tmp_path):
    now=datetime(2026,12,27,12,tzinfo=timezone.utc)
    rec={'fetched_at':(now-timedelta(minutes=15)).isoformat(),'contract_type':'PERPETUAL','universe_coverage':'FULL','symbols':[{'symbol':'X','market':{'price':1},'derived':{'quality_flags':[]}}]}
    (tmp_path/'2026-12-27-11.jsonl').write_text(json.dumps(rec)+'\n')
    d=build_dynamics(tmp_path,now,'PERPETUAL',[{'symbol':'X','quality_flags':[]}],{'X'})['X']['changes']['price:15m']
    assert d['status']=='UNAVAILABLE' and d['quality_status']=='UNKNOWN'
