"""Independent second-pass retention and concurrency regressions."""
from datetime import datetime, timedelta, timezone

import pytest
from screener.storage import Store
from screener.models import MarketRow
from screener.merge_state import merge_state


def test_prune_crash_after_manifest_removal_leaves_only_safe_orphan_rows(tmp_path,monkeypatch):
    a=Store(tmp_path/'a'); b=Store(tmp_path/'b'); now=datetime.now(timezone.utc)
    a.add_snapshot(now-timedelta(days=40),'PERPETUAL',[MarketRow('BTC','BTC',price=10)])
    a.add_snapshot(now,'PERPETUAL',[MarketRow('BTC','BTC',price=20)])
    original=Store._rewrite_jsonl
    calls=[]
    def interrupted(path,records):
        calls.append(path.name)
        if path.name=='market_rows.jsonl': raise OSError('injected crash')
        return original(path,records)
    monkeypatch.setattr(Store,'_rewrite_jsonl',staticmethod(interrupted))
    with pytest.raises(OSError,match='injected crash'): a.prune()
    assert calls[:2]==['snapshots.jsonl','market_rows.jsonl']
    fresh=Store(a.data_dir)
    assert len(fresh._snapshot_manifests())==1
    assert len(list(fresh._read_jsonl(fresh.market_rows_path)))==2  # safe orphan
    assert [r['price'] for r in fresh.recent_symbol_history('BTC')]==[20]
    merge_state(a.data_dir,b.data_dir)
    assert [r['price'] for r in Store(b.data_dir).recent_symbol_history('BTC')]==[20]
    monkeypatch.setattr(Store,'_rewrite_jsonl',staticmethod(original))
    fresh.prune()
    assert len(list(fresh._read_jsonl(fresh.market_rows_path)))==1


def test_stale_store_prune_does_not_remove_other_instances_fresh_snapshot(tmp_path):
    a=Store(tmp_path); b=Store(tmp_path); now=datetime.now(timezone.utc)
    a.add_snapshot(now-timedelta(hours=4),'PERPETUAL',[MarketRow('BTC','BTC',price=10)])
    assert [r['price'] for r in a.recent_symbol_history('BTC')]==[10]
    b.add_snapshot(now,'PERPETUAL',[MarketRow('BTC','BTC',price=20)])
    # Deliberately do not refresh A cache before pruning. Both snapshots fresh.
    a.prune()
    fresh=Store(tmp_path)
    assert len(fresh._snapshot_manifests())==2
    assert [r['price'] for r in fresh.recent_symbol_history('BTC')]==[10,20]


def test_reader_cache_revalidates_other_instance_append_and_atomic_merge(tmp_path):
    a=Store(tmp_path/'a'); b=Store(tmp_path/'a'); c=Store(tmp_path/'c'); now=datetime.now(timezone.utc)
    a.add_snapshot(now-timedelta(hours=8),'PERPETUAL',[MarketRow('BTC','BTC',price=10)])
    assert [r['price'] for r in a.recent_symbol_history('BTC')]==[10]
    b.add_snapshot(now-timedelta(hours=4),'PERPETUAL',[MarketRow('BTC','BTC',price=20)])
    assert [r['price'] for r in a.recent_symbol_history('BTC')]==[10,20]
    c.add_snapshot(now,'PERPETUAL',[MarketRow('BTC','BTC',price=30)])
    merge_state(c.data_dir,b.data_dir)
    assert [r['price'] for r in a.recent_symbol_history('BTC')]==[10,20,30]


def test_two_store_instances_do_not_lose_independent_candidate_clocks(tmp_path,monkeypatch):
    import threading
    from concurrent.futures import ThreadPoolExecutor, TimeoutError
    a=Store(tmp_path); b=Store(tmp_path); now=datetime.now(timezone.utc).replace(minute=0,second=0,microsecond=0)
    started=threading.Event(); second_entered=threading.Event(); go=threading.Event()
    original=Store._bounded_candidate_rewrite
    def racing(self,path,records):
        if self is a:
            started.set(); assert go.wait(2)
        else: second_entered.set()
        return original(self,path,records)
    monkeypatch.setattr(Store,'_bounded_candidate_rewrite',racing)
    def write(store,t): return store.record_candidate_observation({'fetched_at':t,'row_count':1,'contract_type':'PERPETUAL','symbols':[{'symbol':'BTC'}]})
    with ThreadPoolExecutor(max_workers=2) as pool:
        one=pool.submit(write,a,now+timedelta(minutes=1))
        assert started.wait(2)
        two=pool.submit(write,b,now+timedelta(minutes=2))
        try:
            with pytest.raises(TimeoutError): two.result(timeout=.1)
            assert not second_entered.is_set()
        finally: go.set()
        path=one.result(timeout=2);assert two.result(timeout=2)==path
    assert len(list(Store._read_jsonl(path)))==2


def test_poll_state_monotonic_across_store_instances_and_equal_hash_watermark(tmp_path):
    a=Store(tmp_path); b=Store(tmp_path); now=datetime.now(timezone.utc)
    old=[MarketRow('BTC','BTC',price=10)]; new=[MarketRow('BTC','BTC',price=20)]
    b.record_poll('PERPETUAL',new,polled_at=now)
    a.record_poll('PERPETUAL',old,polled_at=now-timedelta(minutes=5))
    assert a.poll_unchanged('PERPETUAL',new) and not a.poll_unchanged('PERPETUAL',old)
    with pytest.raises(ValueError,match='same timestamp'):a.record_poll('PERPETUAL',old,polled_at=now)
    b.record_poll('PERPETUAL',new,polled_at=now+timedelta(minutes=5))
    a.record_poll('PERPETUAL',old,polled_at=now+timedelta(minutes=1))
    assert a.poll_unchanged('PERPETUAL',new)


def _reference_rows(n):
    return [dict(symbol=f'C{i}',spot_imbalance_4h=10+n,chg24_pct=1.,market_cap_usd=1e8,price=100+n) for i in range(25)]


def test_ess_anchor_selects_first_distinct_valid_actual_raw_clock(tmp_path):
    from screener.history import ResearchHistory
    h=ResearchHistory(tmp_path); t=datetime(2026,12,31,12,tzinfo=timezone.utc)
    def raw(at,n): return h.record_clock('PERPETUAL',at,at+timedelta(seconds=1),_reference_rows(n),source_poll_hash=str(n))
    a=raw(t-timedelta(hours=8),0)
    raw(t-timedelta(hours=4),0)  # same raw content as predecessor, not a new anchor
    b=raw(t-timedelta(hours=4)+timedelta(minutes=5),1)
    anchors=list(h.iter_anchor_observations(contract_type='PERPETUAL',since=t-timedelta(days=1),before=t))
    assert [r['clock_id'] for r in anchors]==[a,b]
    assert all(r['_ess_anchor_verified'] for r in anchors)
    assert all('_ess_anchor_verified' not in x for x in h.iter_observations())


def test_ess_anchor_nonconsecutive_same_content_remains_distinct(tmp_path):
    from screener.history import ResearchHistory
    h=ResearchHistory(tmp_path); t=datetime(2026,12,31,12,tzinfo=timezone.utc)
    def raw(at,n): return h.record_clock('PERPETUAL',at,at+timedelta(seconds=1),_reference_rows(n),source_poll_hash=str(n))
    a=raw(t-timedelta(hours=8),0)
    raw(t-timedelta(hours=8)+timedelta(minutes=5),1)  # actual B unselected
    later_a=raw(t-timedelta(hours=4),0)
    anchors=list(h.iter_anchor_observations(contract_type='PERPETUAL',since=t-timedelta(days=1),before=t))
    assert [r['clock_id'] for r in anchors]==[a,later_a]


def test_telegram_retry_after_monotonic_persist_merge_expiry_and_ordinary_poll(tmp_path):
    a=Store(tmp_path/'a'); b=Store(tmp_path/'b'); now=datetime(2026,12,31,12,tzinfo=timezone.utc)
    assert a.telegram_cooldown_remaining(now)==0
    assert a.record_telegram_cooldown(100,now)==now+timedelta(seconds=100)
    assert a.record_telegram_cooldown(5,now)==now+timedelta(seconds=100)
    a.record_poll('PERPETUAL',[MarketRow('BTC','BTC',price=20)],polled_at=now)
    a.prune()
    assert Store(a.data_dir).telegram_cooldown_remaining(now+timedelta(seconds=20))==80
    b.record_telegram_cooldown(200,now)
    merge_state(a.data_dir,b.data_dir); assert b.telegram_cooldown_remaining(now)==200
    merge_state(b.data_dir,a.data_dir); assert a.telegram_cooldown_remaining(now)==200
    assert a.telegram_cooldown_remaining(now+timedelta(seconds=201))==0
    assert a.record_telegram_cooldown(1e80,now)==datetime.max.replace(tzinfo=timezone.utc)
    assert a.record_telegram_cooldown(10,now)==datetime.max.replace(tzinfo=timezone.utc)
    assert a.telegram_cooldown_remaining(now)>1e10


@pytest.mark.parametrize('bad',[None,'','not-time','2026-12-31T12:00:00',123])
def test_telegram_cooldown_malformed_state_fails_closed_in_reads_and_merge(tmp_path,bad):
    import json
    a=Store(tmp_path/'a'); b=Store(tmp_path/'b')
    a.poll_state_path.write_text(json.dumps({'schema_version':1,'contracts':{},'telegram_retry_until':bad}))
    raw=a.poll_state_path.read_bytes()
    with pytest.raises(ValueError,match='telegram_retry_until'):a.telegram_cooldown_remaining()
    with pytest.raises(ValueError,match='telegram_retry_until'):a.record_telegram_cooldown(100)
    with pytest.raises(ValueError,match='telegram_retry_until'):merge_state(a.data_dir,b.data_dir)
    assert a.poll_state_path.read_bytes()==raw


def test_telegram_cooldown_concurrent_instances_keep_longest(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    now=datetime(2026,12,31,12,tzinfo=timezone.utc)
    stores=[Store(tmp_path) for _ in range(8)]
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda p:p[0].record_telegram_cooldown(p[1],now),zip(stores,[1,500,40,130,1000,55,80,2])))
    assert Store(tmp_path).telegram_cooldown_remaining(now)==1000


def test_ess_legacy_p1_unchanged_flag_does_not_hide_nonconsecutive_raw_a(tmp_path):
    from screener.history import ResearchHistory
    h=ResearchHistory(tmp_path); t=datetime(2026,12,31,12,tzinfo=timezone.utc)
    def raw(at,n,**metadata):
        return h.record_clock('PERPETUAL',at,at+timedelta(seconds=1),_reference_rows(n),source_poll_hash=str(n),
              metadata={'source_scope':'FILTERED_COINALYZE_TABLE',**metadata})
    a=raw(t-timedelta(hours=8),0)
    raw(t-timedelta(hours=8)+timedelta(minutes=5),1)
    later=raw(t-timedelta(hours=4),0,coinalyze_unchanged_vs_last_poll=True)
    raw(t-timedelta(hours=4)+timedelta(minutes=5),0,research_raw_unchanged=True,coinalyze_unchanged_vs_last_poll=False)
    anchors=list(h.iter_anchor_observations(contract_type='PERPETUAL',since=t-timedelta(days=1),before=t))
    assert [r['clock_id'] for r in anchors]==[a,later]
    obs=list(h.iter_observations())
    assert 'coinalyze_unchanged_vs_last_poll' not in obs[2]
    assert obs[2]['metadata']['coinalyze_unchanged_vs_last_poll'] is True
    assert obs[3]['coinalyze_unchanged_vs_last_poll'] is True
