"""Offline v2 native evidence, real immutable history and mock exchange."""
from datetime import datetime, timedelta, timezone
import time

import pytest

from screener.binance import BinanceRateLimitError
from screener.history import ResearchHistory
from screener.models import Candle
from screener.research_native import archive_native, BAR_MS, BARS, FUNDING_LOOKBACK_MS, SOURCE_INTEGRITY_POLICY
from screener.research_runtime import ResearchRun


def make_run(tmp_path, stamp=None, n=95, contract="PERPETUAL", coverage="FULL"):
    sample = stamp or datetime(2026, 12, 31, 12, 0, 7, tzinfo=timezone.utc)
    available = sample + timedelta(seconds=2)
    rows = [{"symbol": f"C{i:03}", "market": {"symbol": f"C{i:03}", "price": 1.}}
            for i in reversed(range(n))]
    history = ResearchHistory(tmp_path)
    cid = history.record_clock(contract, sample, available, rows, row_count=n,
                               source_health={}, source_poll_hash="native-test", metadata={})
    return ResearchRun(history, cid, {"contract_type": contract, "universe_coverage": coverage,
                         "symbols": rows, "fetched_at": sample.isoformat(),
                         "available_at": available.isoformat()}, sample, {}, [])


class OfflineExchange:
    def __init__(self):
        self.calls = []
        self.optional_deadline = None
        self.last_candle_fetch_meta = {}

    def resolve_symbol(self, symbol):
        self.calls.append(("resolve", symbol))
        return symbol + "USDT"

    def fetch_candles(self, pair, interval, *, limit, start_time_ms, end_time_ms, min_candles, allow_stale):
        self.calls.append(("candles", pair, interval, limit, start_time_ms, end_time_ms, min_candles, allow_stale))
        assert interval == "5m" and limit == BARS and min_candles == 1 and allow_stale
        return [Candle(t, t+BAR_MS-1, 100., 110., 90., 105., 1., 100., 2, 0.5, 50.)
                for t in range(start_time_ms, end_time_ms+1, BAR_MS)]

    def fetch_funding_rate_history(self, pair, *, limit, start_time_ms, end_time_ms):
        self.calls.append(("funding", pair, start_time_ms, end_time_ms))
        return [{"symbol": pair, "fundingTime": start_time_ms, "fundingRate": "0.00010001",
                 "markPrice": "103.0200", "rateType": "Regular"}]


def test_rotation_complete_window_literal_and_immutable(tmp_path):
    run = make_run(tmp_path)
    b = OfflineExchange()
    d = archive_native(run, b, deadline=time.monotonic()+10)
    assert d["source_integrity_policy"] == SOURCE_INTEGRITY_POLICY
    expected_cutoff = int(run.sample_started_at.timestamp()*1000)//BAR_MS*BAR_MS
    assert d["cutoff_ms"] == expected_cutoff and d["bars_end_ms_inclusive"] == expected_cutoff-1
    assert d["bars_start_ms"] == expected_cutoff-48*BAR_MS
    assert d["funding_start_ms"] == expected_cutoff-FUNDING_LOOKBACK_MS
    assert d["rotation_bucket"] == 0
    assert [s["symbol"] for s in d["symbols"]] == [f"C{i:03}" for i in range(0,95,12)]
    assert d["attempted_count"] == 8 and d["status"] == "COMPLETED"
    for r in d["symbols"]:
        assert r["candles"]["observed_count"] == 48
        assert r["candles"]["bars"][-1][1] == d["bars_end_ms_inclusive"]
        assert r["funding"]["settlements"][0]["markPrice"] == "103.0200"
        assert r["funding"]["settlements"][0]["fundingRate"] == "0.00010001"
        assert r["funding"]["coverage_verified"] is False
        assert datetime.fromisoformat(r["funding"]["available_at"]) >= run.sample_started_at
    saved = list(run.history.iter_decisions(clock_id=run.clock_id, stage="native_outcomes"))
    assert len(saved) == 1 and saved[0]["decisions"] == d
    assert len(b.calls)==24
    assert archive_native(run,b,deadline=time.monotonic()+10) == d
    assert len(b.calls)==24  # does not mutate already persisted observation
    assert b.optional_deadline is None


def test_all_12_clock_buckets_cover_stable_roster_exactly(tmp_path):
    sample=datetime(2026,12,31,12,0,0,tzinfo=timezone.utc)
    seen=[]
    b=OfflineExchange()
    for i in range(12):
        run=make_run(tmp_path, sample+timedelta(minutes=5*i))
        d=archive_native(run,b,deadline=time.monotonic()-1)
        assert not d["attempted_count"]
        assert all(r["candles"]["reason"]=="DEADLINE" for r in d["symbols"])
        seen.extend(r["symbol"] for r in d["symbols"])
    assert sorted(seen)==[f"C{i:03}" for i in range(95)] and not b.calls


def test_partial_gap_future_and_empty_not_assumed_zero(tmp_path):
    class Gap(OfflineExchange):
        def fetch_candles(self,*a,**kw):
            rows=super().fetch_candles(*a,**kw)
            future=rows[-1].open_time_ms+BAR_MS
            return rows[:10]+rows[11:]+[Candle(future,future+BAR_MS-1,1,1,1,1,0,0,0)]
        def fetch_funding_rate_history(self,*a,**kw):
            return []
    d=archive_native(make_run(tmp_path,n=1),Gap(),deadline=time.monotonic()+10)
    item=d["symbols"][0]
    assert item["candles"]["status"]=="PARTIAL" and item["candles"]["observed_count"]==47
    assert item["candles"]["missing_open_times_ms"]==[d["bars_start_ms"]+10*BAR_MS]
    assert item["candles"]["rejected"]==1
    assert item["funding"]["status"]=="EMPTY_RETURNED" and not item["funding"]["coverage_verified"]
    assert item["funding"]["settlements"]==[]


def test_attempt_cap_and_unknown_mark(tmp_path):
    class Unknown(OfflineExchange):
        def fetch_funding_rate_history(self,*a,**kw):
            rows=super().fetch_funding_rate_history(*a,**kw)
            rows[0]["markPrice"]=None
            return rows
    run=make_run(tmp_path,n=160)
    d=archive_native(run,Unknown(),deadline=time.monotonic()+10)
    assert d["selected_count"]==14 and d["attempted_count"]==12
    assert all(r["funding"]["status"]=="PARTIAL" for r in d["symbols"][:12])
    assert d["symbols"][0]["funding"]["settlements"][0]["markPrice"] is None
    assert all(r["candles"]["reason"]=="ATTEMPT_CAP" for r in d["symbols"][12:])


def test_abort_persisted_before_propagated(tmp_path):
    class Aborted(OfflineExchange):
        def fetch_funding_rate_history(self,*a,**kw):
            raise BinanceRateLimitError("offline test",retry_after_seconds=55)
    run=make_run(tmp_path)
    b=Aborted()
    with pytest.raises(BinanceRateLimitError) as err:
        archive_native(run,b,deadline=time.monotonic()+10)
    assert err.value.retry_after_seconds==55 and len(b.calls)==2
    stage=next(run.history.iter_decisions(clock_id=run.clock_id,stage="native_outcomes"))["decisions"]
    assert stage["status"]=="ABORTED" and stage["attempted_count"]==1
    assert stage["symbols"][0]["candles"]["status"]=="COMPLETE"
    assert stage["symbols"][0]["funding"]["reason"]=="BINANCE_ABORT"
    assert all(x["funding"]["reason"]=="BINANCE_ABORT" for x in stage["symbols"][1:])
    assert b.optional_deadline is None


def test_wrong_scope_no_calls_no_stage(tmp_path):
    run=make_run(tmp_path,contract="UNKNOWN")
    b=OfflineExchange()
    assert archive_native(run,b,deadline=time.monotonic()+10) is None
    assert not list(run.history.iter_decisions()) and not b.calls


def test_preexisting_deadline_can_only_shorten(tmp_path):
    run=make_run(tmp_path)
    b=OfflineExchange()
    b.optional_deadline=time.monotonic()-1
    d=archive_native(run,b,deadline=time.monotonic()+10)
    assert not b.calls and not d["attempted_count"]
    assert b.optional_deadline<time.monotonic()
