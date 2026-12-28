import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
import pytest
from screener import service
from screener.dynamics import build_dynamics
from screener.storage import Store


@pytest.mark.parametrize("direction,breach", [("LONG", 98), ("SHORT", 102)])
def test_only_post_signal_closes_invalidate(direction, breach):
    hour = 3600000
    now = int(datetime.now(timezone.utc).timestamp()*1000)
    end = now//hour*hour-1
    last = dict(open_time_ms=end-hour+1, close_time_ms=end, close=breach)
    active = dict(direction=direction, invalidation_level=100,
                  signal_opened_at_ms=end+1, entry_reference_1h_open_time_ms=end-hour+1)
    assert not service._event_invalidated(last,active)[0]
    active.update(signal_opened_at_ms=end-1000,entry_reference_1h_open_time_ms=end-3*hour+1)
    earlier = SimpleNamespace(open_time_ms=end-2*hour+1, close_time_ms=end-hour, close=breach)
    assert not service._event_invalidated(dict(last,close=100),active,[earlier])[0]
    assert service._event_invalidated(last,active,[earlier])[0]


@pytest.mark.parametrize("state",["CANCELLED","REVERSED"])
def test_corrupt_analytics_replay_without_telegram(tmp_path,state):
    store = Store(tmp_path)
    store.signal_outcomes_dir.mkdir(exist_ok=True)
    file = store.signal_outcomes_dir / "2026-01.jsonl"
    file.write_bytes(b"{")
    common = dict(event_group="X|LONG A", fingerprint="abc", contract_type="PERPETUAL",
                  delivery_status="SENT",direction="LONG",invalidation_level=99)
    for recipient in ("a","b"):
        store.record_notification("entry",recipient_key=recipient,event_state="ACTIVE",
                                  entry_reference_1h_open_time_ms=3600000,signal_opened_at_ms=7200001,
                                  signal_telemetry={"extension_atr_at_sent":1.25},**common)
        store.record_notification("exit",recipient_key=recipient,event_state=state,
                                  related_event_keys=["entry"],outcome_as_of_1h_open_time_ms=7200000,**common)
    assert file.read_bytes()==b"{"
    original = store.notifications_path.read_bytes()
    assert len(original.splitlines())==4
    file.unlink()
    for _ in range(2):
        restored = Store(tmp_path)
        restored.prune(isolate_analytics=True)
        assert restored.notifications_path.read_bytes()==original
        assert not restored.active_notification_states(recipient_keys=["a","b"])
        events = restored.signal_outcomes()
        assert [x["outcome_event"] for x in events]==["SIGNAL_OPENED","SIGNAL_"+state]
        assert events[0]["extension_atr_at_sent"]==1.25


def test_dynamic_history_skips_invalid_records_at_utc_midnight(tmp_path):
    now = datetime(2026,12,28,1,tzinfo=timezone(timedelta(hours=3)))
    past = now-timedelta(minutes=30)
    rec = dict(fetched_at=past.isoformat(),contract_type="PERPETUAL",universe_coverage="FULL",
               symbols=[None,dict(symbol="X",market=dict(price=5,oi_chg24_pct=1),derived=dict(quality_flags=[]))])
    (tmp_path/"2026-12-27-21.jsonl").write_bytes(b'null\n\xff\n'+json.dumps(rec).encode()+b'\n')
    changes = build_dynamics(tmp_path,now,"PERPETUAL",[dict(symbol="X",price=7,oi_chg24_pct=2)],
                             {"X"},min_rank_rows=1)["X"]["changes"]
    assert changes["price:15m"]["value"]==2
    assert changes["oi_chg24_pct_rank:30m"]["value"] is None


def test_timeout_optional_failure_preserves_cancellation(monkeypatch):
    settings = SimpleNamespace(telegram_chat_ids=["a"], telegram_storage_hash_key="key",
        binance_base_url="",binance_request_interval_sec=0,binance_http_proxy=None,
        binance_vpn_enabled=False,p1={})
    store = SimpleNamespace(active_notification_states=lambda **kw:[dict(event_group="X|LONG A",pair="XUSDT")])
    monkeypatch.setattr(service,"BinanceClient",lambda *a,**kw:SimpleNamespace(fetch_candles=lambda *a:[]))
    monkeypatch.setattr(service,"_collect_notifications",lambda *a,**kw:[dict(type="cancellation",sent=True)])
    def broken(*a,**kw):
        raise ValueError("invalid outcome")
    monkeypatch.setattr(service,"_record_signal_progress",broken)
    result = service._maintain_active_positions_after_coinalyze_timeout(settings,store)
    assert result["progress_failed"] and result["notifications"][0]["sent"]
