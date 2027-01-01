"""Regression evidence for state isolation and journal concurrency (offline)."""
import hashlib
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import pytest

from screener.history import ResearchHistory
from screener.merge_state import merge_state, _write_atomic
from screener.models import MarketRow
from screener.rearm_failed_notification import rearm_failed_notification
from screener.storage import Store


def test_wrong_type_analytics_quarantined_but_critical_preserved(tmp_path):
    src, dst = tmp_path/"src", tmp_path/"dst"
    s=Store(src); Store(dst)
    s.record_notification("sent", 123, recipient_key="r", contract_type="PERPETUAL")
    p=src/"decision_attempts"/"2026-12-31-12.jsonl"
    p.parent.mkdir()
    raw=json.dumps({"decision_id":["unhashable"],"attempted_at":"2026-12-31T12:05:00+00:00"})+"\n"
    p.write_text(raw)
    merge_state(src,dst,isolate_analytics=True)
    assert Store(dst).notification_exists("sent",recipient_key="r",contract_type="PERPETUAL")
    assert len(list((dst/"analytics_conflicts").glob("*.json")))==1
    assert p.read_text()==raw
    merge_state(src,dst,isolate_analytics=True)
    assert len(Store(dst)._current_notification_records())==1


def test_symlink_refused_before_any_source_write(tmp_path):
    outside=tmp_path/"outside"
    outside.write_bytes(b"")
    state=tmp_path/"state"
    state.mkdir()
    (state/"market_rows.jsonl").symlink_to(outside)
    with pytest.raises(ValueError,match="symlink"):
        Store(state)
    assert outside.read_bytes()==b""
    assert not (state/"state_schema.json").exists()


@pytest.mark.parametrize("version",[99,True,None])
def test_bad_poll_schema_fails_closed_in_reads_writes_merge(tmp_path,version):
    src,dst=tmp_path/"src",tmp_path/"dst"
    s=Store(src); Store(dst)
    row=MarketRow("BTC","BTC",price=100)
    s.record_poll("PERPETUAL",[row])
    bad=json.loads(s.poll_state_path.read_text())
    bad["schema_version"]=version
    raw=json.dumps(bad)
    s.poll_state_path.write_text(raw)
    with pytest.raises(ValueError,match="schema"):
        s.binance_cooldown_remaining()
    with pytest.raises(ValueError,match="schema"):
        s.record_poll("PERPETUAL",[row])
    with pytest.raises(ValueError,match="schema"):
        s.poll_unchanged("PERPETUAL",[row])
    with pytest.raises(ValueError,match="schema"):
        merge_state(src,dst)
    assert s.poll_state_path.read_text()==raw


def test_native_stage_rejects_foreign_duplicate_or_wrong_roster(tmp_path):
    h=ResearchHistory(tmp_path)
    now=datetime.now(timezone.utc)
    cid=h.record_clock("PERPETUAL",now,now,[MarketRow("BTC","BTC")])
    for symbols in ([{"symbol":"SOL"}],[{"symbol":"BTC"},{"symbol":"BTC"}]):
        with pytest.raises(ValueError,match="symbol"):
            h.record_decisions(cid,{"symbols":symbols},decided_at=now,stage="native_outcomes")
    with pytest.raises(ValueError,match="selected_count"):
        h.record_decisions(cid,{"symbols":[{"symbol":"BTC"}],"selected_count":2},decided_at=now,stage="native_outcomes")
    assert h.record_decisions(cid,{"symbols":[{"symbol":"BTC"}],"selected_count":1},decided_at=now,stage="native_outcomes")
    wrong=h.record_clock("ALL_CONTRACTS",now,now,[MarketRow("BTC","BTC")])
    with pytest.raises(ValueError,match="perpetual"):
        h.record_decisions(wrong,{"symbols":[{"symbol":"BTC"}]},decided_at=now,stage="native_outcomes")


def test_long_b_cannot_consume_snapshot_four_minutes_in_future(tmp_path):
    store=Store(tmp_path)
    now=datetime.now(timezone.utc)
    latest=now+timedelta(minutes=4)
    for lag in (8,4,0):
        store.add_snapshot(latest-timedelta(hours=lag),"PERPETUAL",
                           [MarketRow("BTC","BTC",spot_imbalance_4h=10)])
    assert store.spot_sequence_status("BTC",as_of=now,contract_type="PERPETUAL") is None
    assert store.spot_sequence_status("BTC",as_of=latest,contract_type="PERPETUAL") is True


def test_rearm_and_merge_do_not_lose_concurrent_success_marker(tmp_path,monkeypatch):
    s=Store(tmp_path/"state")
    s.record_notification("failed",recipient_key="r",contract_type="PERPETUAL",
                          event_state="FAILED",delivery_status="FAILED")
    ready=threading.Event()
    entered=threading.Event()
    def writer():
        ready.wait(2)
        entered.set()
        Store(s.data_dir).record_notification("new-sent",123,recipient_key="r",contract_type="PERPETUAL")
    with ThreadPoolExecutor(max_workers=1) as pool:
        future=pool.submit(writer)
        def race(path,content):
            ready.set()
            assert entered.wait(2)
            with pytest.raises(TimeoutError):
                future.result(timeout=.1)
            return _write_atomic(path,content)
        monkeypatch.setattr("screener.rearm_failed_notification._write_atomic",race)
        result=rearm_failed_notification(s.data_dir,"failed","r","PERPETUAL",apply=True)
        future.result(timeout=3)
    assert result["applied"] and Store(s.data_dir).notification_exists("new-sent",recipient_key="r",contract_type="PERPETUAL")
    assert not Store(s.data_dir).notification_exists("failed",recipient_key="r",contract_type="PERPETUAL")

    src=Store(tmp_path/"src")
    src.record_notification("remote-sent",124,recipient_key="r",contract_type="PERPETUAL")
    ready.clear(); entered.clear()
    def second():
        ready.wait(2)
        entered.set()
        Store(s.data_dir).record_notification("during-merge",125,recipient_key="r",contract_type="PERPETUAL")
    with ThreadPoolExecutor(max_workers=1) as pool:
        future=pool.submit(second)
        def merge_race(path,content):
            if path.name=="notifications.jsonl":
                ready.set()
                assert entered.wait(2)
                with pytest.raises(TimeoutError):
                    future.result(timeout=.1)
            return _write_atomic(path,content)
        monkeypatch.setattr("screener.merge_state._write_atomic",merge_race)
        merge_state(src.data_dir,s.data_dir)
        future.result(timeout=3)
    keys={r["event_key"] for r in Store(s.data_dir)._current_notification_records()}
    assert keys=={"new-sent","remote-sent","during-merge"}


def test_p1_delivery_generation_and_readonly_terminal_reason(tmp_path):
    h=ResearchHistory(tmp_path)
    base=hashlib.sha256(b"PERPETUAL|event").hexdigest()
    intent={"event_key_sha256":base,"contract_type":"PERPETUAL","decision_id":"a"*32,
            "message_sha256":"b"*64,"action":"P1_ENTRY","generation":0,
            "quote_event_ms":1,"entry_reference":100.}
    did=h.prepare_delivery("c"*64,"BTC","LONG","P1_ENTRY",base,intent=intent)
    assert h.delivery_record(did)["intent"]==intent
    h.finish_delivery(did,"REJECT",reason="DEFINITE_TRANSIENT_REJECT")
    assert h.delivery_record(did)["reason"]=="DEFINITE_TRANSIENT_REJECT"
    retry=hashlib.sha256(f"{base}|1".encode()).hexdigest()
    with pytest.raises(ValueError,match="identity"):
        h.prepare_delivery("c"*64,"BTC","LONG","P1_ENTRY",retry,intent=intent)
    assert h.prepare_delivery("c"*64,"BTC","LONG","P1_ENTRY",retry,intent={**intent,"generation":1})
    with pytest.raises(ValueError,match="generation"):
        h.prepare_delivery("c"*64,"BTC","LONG","P1_ENTRY",base,intent={**intent,"generation":3})
    with pytest.raises(ValueError,match="Unknown"):
        h.prepare_delivery("c"*64,"BTC","LONG","BOGUS","episode")


def test_prune_does_not_remove_concurrent_sent_marker(tmp_path,monkeypatch):
    s=Store(tmp_path)
    s.record_notification("expired",recipient_key="r",contract_type="PERPETUAL")
    expired=s._current_notification_records()[0]
    expired={**expired,"sent_at":(datetime.now(timezone.utc)-timedelta(days=400)).isoformat()}
    s._rewrite_jsonl(s.notifications_path,[expired])
    ready=threading.Event()
    entered=threading.Event()
    original=Store._rewrite_jsonl
    def writer():
        ready.wait(2)
        entered.set()
        Store(s.data_dir).record_notification("new-sent",123,recipient_key="r",contract_type="PERPETUAL")
    with ThreadPoolExecutor(max_workers=1) as pool:
        future=pool.submit(writer)
        def race(path,records):
            if path.name=="notifications.jsonl":
                ready.set()
                assert entered.wait(2)
                with pytest.raises(TimeoutError):
                    future.result(timeout=.1)
            return original(path,records)
        monkeypatch.setattr(Store,"_rewrite_jsonl",staticmethod(race))
        assert s.prune()["notifications_deleted"]==1
        future.result(timeout=3)
    assert Store(s.data_dir).notification_exists("new-sent",recipient_key="r",contract_type="PERPETUAL")


def test_merge_failure_between_rows_and_manifest_keeps_committed_history(tmp_path,monkeypatch):
    src,dst=Store(tmp_path/"src"),Store(tmp_path/"dst")
    now=datetime.now(timezone.utc)
    src.add_snapshot(now,"PERPETUAL",[MarketRow("BTC","BTC",price=20)])
    dst.add_snapshot(now-timedelta(hours=4),"PERPETUAL",[MarketRow("BTC","BTC",price=10)])
    old_manifest=dst.snapshots_path.read_bytes()
    def interrupt(path,content):
        if path.name=="snapshots.jsonl":
            raise OSError("injected interrupt after rows")
        return _write_atomic(path,content)
    monkeypatch.setattr("screener.merge_state._write_atomic",interrupt)
    with pytest.raises(OSError,match="injected"):
        merge_state(src.data_dir,dst.data_dir)
    assert dst.snapshots_path.read_bytes()==old_manifest
    assert [r["price"] for r in Store(dst.data_dir).recent_symbol_history("BTC")]==[10]
    monkeypatch.setattr("screener.merge_state._write_atomic",_write_atomic)
    merge_state(src.data_dir,dst.data_dir)
    assert [r["price"] for r in Store(dst.data_dir).recent_symbol_history("BTC")]==[10,20]


def test_prune_preserves_resolved_historical_p1_lineage_and_does_not_block_pair(tmp_path):
    import hashlib
    from screener.service import _p1_unresolved_pair
    s=Store(tmp_path)
    h=ResearchHistory(tmp_path)
    old=datetime.now(timezone.utc)-timedelta(days=400)
    recipient="hmac-sha256:"+"c"*64
    event="BTC|LONG A|old-confirmed"
    def claim(key,state,status):
        base=hashlib.sha256(f"PERPETUAL|{key}".encode()).hexdigest()
        intent={"event_key_sha256":base,"contract_type":"PERPETUAL",
                "decision_id":"a"*32,"message_sha256":"b"*64,"action":state,"generation":0}
        if state=="P1_ENTRY":
            intent.update(quote_event_ms=int(old.timestamp()*1000),entry_reference=100.)
        did=h.prepare_delivery(recipient,"BTC","LONG",state,base,prepared_at=old,intent=intent)
        h.finish_delivery(did,status,completed_at=old+timedelta(seconds=1))
    claim(event,"P1_ENTRY","SENT")
    claim("CANCEL|"+event,"P1_CANCEL","UNKNOWN")
    common={"recipient_key":recipient,"contract_type":"PERPETUAL","event_group":"BTC|LONG A",
            "fingerprint":"f","direction":"LONG","invalidation_level":99.}
    s.record_notification(event,123,event_state="ACTIVE",delivery_status="SENT",**common)
    s.record_notification("CANCEL|"+event+"|close",event_state="CANCELLED",delivery_status="UNKNOWN",
                          related_event_keys=[event],**common)
    # Even old unrelated lifecycle records must be retained: do not infer
    # lineage links or forget a reversal de-duplication marker.
    s.record_notification("unrelated",recipient_key="r",contract_type="PERPETUAL")
    rows=[{**r,"sent_at":(old+timedelta(minutes=i)).isoformat()}
          for i,r in enumerate(s._current_notification_records())]
    s._rewrite_jsonl(s.notifications_path,rows)
    before=s.notifications_path.read_bytes()
    assert _p1_unresolved_pair(h,s,recipient,"BTC","PERPETUAL")==[]
    assert s.prune(notification_retention_days=180)["notifications_deleted"]==0
    assert s.notifications_path.read_bytes()==before
    assert _p1_unresolved_pair(h,Store(tmp_path),recipient,"BTC","PERPETUAL")==[]
    assert not Store(tmp_path).active_notification_states(recipient_keys=[recipient])
