import json
from datetime import datetime, timezone, timedelta
import pytest
from screener.service import _oi_window_status, _oi_flow, _cached_15m_context
from screener.storage import Store
from screener.merge_state import merge_state


@pytest.mark.parametrize("quality", ["CLEAN", "FLAGGED", "UNKNOWN"])
def test_quality_propagation(quality):
    context = dict(oi_window_status="AVAILABLE", oi_change_base_1h_pct=2,
                   oi_change_base_previous_1h_pct=1)
    change = dict(value=3, quality_status=quality)
    assert _oi_flow(context, change) == (1, None if quality == "UNKNOWN" else True, quality)
    context["oi_window_status"] = "DATA_GAP"
    assert _oi_flow(context, change) == (None, None, "UNKNOWN")


def test_oi_window():
    rows = [dict(timestamp=i*300000, sumOpenInterest="100") for i in range(25)]
    now = rows[-1]["timestamp"]
    assert _oi_window_status(rows, now) == "AVAILABLE"
    assert _oi_window_status(rows, now+900001) == "STALE_OR_FUTURE"
    assert _oi_window_status(rows, now-1) == "STALE_OR_FUTURE"
    assert _oi_window_status(rows[1:], now) == "SHORT_HISTORY"
    rows[5]["timestamp"] += 1
    assert _oi_window_status(rows, now) == "DATA_GAP"
    rows[5]["timestamp"] -= 1
    for value in ["NaN", "inf", "0", "-1", None]:
        rows[12]["sumOpenInterest"] = value
        assert _oi_window_status(rows, now) == "INVALID"


def test_prune_isolation_preserves_critical_guard(tmp_path):
    store = Store(tmp_path)
    folder = store.candidate_observations_dir
    folder.mkdir(exist_ok=True)
    file = folder / "2026-12-27-12.jsonl"
    file.write_bytes(b"{")
    with pytest.raises(ValueError):
        store.prune()
    store.prune(isolate_analytics=True)
    assert file.read_bytes() == b"{"
    (tmp_path/"notifications.jsonl").write_bytes(b"{")
    with pytest.raises(ValueError):
        store.prune(isolate_analytics=True)


def test_cache_utc_and_invalid_rows(tmp_path):
    store = Store(tmp_path)
    now = datetime(2026,12,27,12,5,tzinfo=timezone.utc)
    folder = store.candidate_observations_dir
    folder.mkdir(exist_ok=True)
    def row(symbol, stamp):
        return dict(symbol=symbol,context_15m_collected_at=stamp,
                    context_15m=dict(last_closed_close_time_ms=int(now.timestamp()*1000)//900000*900000-1))
    data = dict(fetched_at=now.isoformat(), contract_type="PERPETUAL",
                symbols=[None,row("A","2026-12-27T15:04:00+03:00"),
                         row("B","2026-12-27T10:06:00-02:00"),row("C","bad")])
    (folder/"2026-12-27-12.jsonl").write_text(json.dumps(data))
    assert set(_cached_15m_context(store, now, "PERPETUAL")) == {"A"}


def test_ninety_days_retry(tmp_path):
    src, dst = tmp_path/"runner", tmp_path/"branch"
    from screener.state_schema import ensure_state_schema
    ensure_state_schema(src,create=True)
    folder = src/"candidate_observations"
    folder.mkdir(parents=True)
    for n in range(90):
        day = datetime(2026,9,1,tzinfo=timezone.utc)+timedelta(days=n)
        for hour in range(24):
            stamp = day+timedelta(hours=hour)
            with (folder/f"{stamp:%Y-%m-%d-%H}.jsonl").open("w") as f:
                for m in range(0,60,5):
                    f.write(json.dumps(dict(record_type="candidate_observation",contract_type="PERPETUAL",
                                            fetched_at=(stamp+timedelta(minutes=m)).isoformat(),symbols=[]))+"\n")
    bad = folder/"2026-09-10-10.jsonl"
    bad.write_bytes(b"{")
    for _ in range(2):
        merge_state(src,dst,isolate_analytics=True)
        files = list((dst/folder.name).glob("*.jsonl"))
        assert len(files)==90*24-1 and sum(len(f.read_bytes().splitlines()) for f in files)==90*288-12
        conflicts = list((dst/"analytics_conflicts").glob("*.json"))
        assert len(conflicts)==1
        assert list(json.loads(conflicts[0].read_text())["files"]) == [bad.name]
