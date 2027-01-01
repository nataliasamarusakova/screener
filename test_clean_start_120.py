"""Reproducible regressions from the independent 1.2.0 audit; entirely offline."""
import json
from datetime import datetime, timezone, timedelta
from types import SimpleNamespace
import pytest

from screener import service
from screener.coinalyze import CoinalyzeError, IncompleteUniverseError, parse_table
from screener.config import DEFAULT_P1_CONFIG
from screener.metrics import analyze_universe, _flow_rank_bounds, _rank_tail_count
from screener.models import MarketRow, ScenarioResult, Candle
from screener.storage import Store
from screener.state_schema import ensure_state_schema
from test_coinalyze import FIXTURE_HTML
from test_stabilization_117 import _settings, _scrape, _record
from test_notification_lifecycle import _activate_short, _enriched, FakeTelegram, _recipient_key


@pytest.mark.parametrize("missing", [0,1,5,20])
def test_full_universe_rank_uncertainty(missing):
    # N fixed at 40, top 30%=12; 11 strictly above value 20.
    known = [-30]*(40-missing-12)+[20]+[30]*11
    bounds=_flow_rank_bounds(20,known,40,_rank_tail_count(40,.30),20,clean=True)
    assert bounds["buy_best_rank"]==12
    assert bounds["buy_worst_rank"]==12+missing
    assert bounds["buy"] is (True if missing==0 else None)
    if missing:
        top=_flow_rank_bounds(30,known,40,12,20,clean=True)
        assert top["buy"] is (True if missing<12 else None)
    assert _flow_rank_bounds(-30,known,40,12,20,clean=True)["buy"] is False


def test_interior_missing_cell_rejects_complete_table_instead_of_shifted_flow():
    assert len(parse_table(FIXTURE_HTML)[0])==2
    broken=FIXTURE_HTML.replace("<td>+0.0080%</td>","",1)
    assert broken!=FIXTURE_HTML
    with pytest.raises(CoinalyzeError,match="cells"):
        parse_table(broken)


def _long_candidate():
    now=datetime.now(timezone.utc)
    n=int(now.timestamp()*1000)
    opened=n-60_000-3_599_999
    row=MarketRow(symbol="TEST",name="TEST",price=100,chg24_pct=3,
        oi_usd=100_000_000,volume24_usd=300_000_000,market_cap_usd=1_000_000_000,
        oi_chg4h_pct=2,fr_oiw_pct=.001,pfr_oiw_pct=.001,ls_ratio_1d=1,
        futures_imbalance_4h=10,spot_imbalance_4h=10)
    r=ScenarioResult(symbol="TEST",name="TEST",scenario="LONG A — Trend Continuation",
        direction="LONG",checks=[],quality_flags=[],status="CONFIRMED_SIGNAL",
        technical={"binance_symbol":"TESTUSDT","last_closed_1h":{"open_time_ms":opened,"close_time_ms":n-60000,"close":100.0},
          "trend_retest_long":{"confirmed":True,"level":99.2,"atr14":1,"retest_open_time_ms":opened},
          "coinalyze_sample_started_at_ms":n,"source_poll_hash":"verified-source"})
    return now,row,r


@pytest.mark.parametrize("bid,expected,reason",[(99.99,True,None),(99.1,False,"EXECUTABLE_EXIT_QUOTE_INVALIDATION_CROSSED"),(99.8,False,"ROUND_TRIP_COST_R_OUT_OF_RANGE")])
def test_exit_quote_and_combined_cost(tmp_path,bid,expected,reason):
    now,market,result=_long_candidate()
    row=analyze_universe([market],DEFAULT_P1_CONFIG)[0][0]
    settings=_settings(tmp_path)
    class Quote:
        def fetch_book_ticker(self,pair):
            assert pair=="TESTUSDT"
            return {"best_bid":bid,"best_ask":100.0,"event_time_ms":int(now.timestamp()*1000)}
    assert service._pre_send_price_guard(result,row,settings,binance_client=Quote(),fetched_at=now) is expected
    decision=result.technical["pre_send_decision"]
    assert decision["best_bid"]==bid and decision["source_poll_hash"]=="verified-source"
    assert decision["guard_metrics"]["trigger_close_to_quote_minutes"]==pytest.approx(1.0)
    assert "round_trip_cost_r" in decision["guard_metrics"]
    if reason:
        assert result.technical["pre_send_guard_rejection"]["reason"]==reason
    else:
        store=Store(tmp_path)
        service._persist_decision_attempt(store,result,"event","hmac-sha256:a","PERPETUAL",reversal=False)
        service._persist_decision_attempt(store,result,"event","hmac-sha256:a","PERPETUAL",reversal=False)
        records=store._read_hourly_jsonl(store.decision_attempts_dir,timestamp_field="attempted_at")
        assert len(records)==1 and records[0]["decision_id"]==decision["decision_id"]


def test_all_guard_checks_retained_after_first_atr_failure(tmp_path):
    now,market,result=_long_candidate()
    result.technical["trend_retest_long"]["atr14"]=5.0
    row=analyze_universe([market],DEFAULT_P1_CONFIG)[0][0]
    class Quote:
        def fetch_book_ticker(self,pair): return {"best_bid":99.99,"best_ask":100.0,"event_time_ms":int(now.timestamp()*1000)}
    assert not service._pre_send_price_guard(result,row,_settings(tmp_path),binance_client=Quote(),fetched_at=now)
    rejected=result.technical["pre_send_guard_rejection"]
    assert rejected["reason"]=="LIVE_EXTENSION_ATR_OUT_OF_RANGE"
    assert rejected["guard_metrics"]["drift_r"]==0 and rejected["guard_metrics"]["entry_delay_minutes"]==1
    assert rejected["guard_metrics"]["round_trip_fee_r"]>0
    assert len(rejected["guard_checks"])>=10


def test_deferred_4h_context_cannot_hide_long_a(tmp_path):
    now,market,_=_long_candidate()
    settings=_settings(tmp_path)
    settings.p1["thresholds"]["strong_flow_min_rows"]=1
    settings.p1["structure"]["long_retest_require_bullish_4h"]=True
    rows,stats=analyze_universe([market],settings.p1)
    diagnostics={}
    assert service._preliminary_candidate_symbols(rows,stats,settings,Store(tmp_path),as_of=now,selection_diagnostics=diagnostics)=={"TEST"}
    assert diagnostics["TEST"]["status"]=="CHART_SELECTED"
    from screener.scenarios import evaluate_scenarios
    result=[r for r in evaluate_scenarios(rows[0],stats,settings.p1,technical={"context_4h":{"ema20":99,"ema50":100}},history=[],as_of=now) if r.scenario.startswith("LONG A")][0]
    assert any(c.name=="4H EMA20/EMA50 bullish context" and c.passed is False for c in result.checks)
    assert result.status!="CONFIRMED_SIGNAL"


@pytest.mark.parametrize("error,error_prefix",[(IncompleteUniverseError,"COINALYZE_INCOMPLETE_UNIVERSE"),(CoinalyzeError,"COINALYZE_SOURCE_ERROR")])
def test_invalid_source_still_cancels_active_no_new_poll(tmp_path,monkeypatch,error,error_prefix):
    settings=_settings(tmp_path)
    store=Store(tmp_path)
    _activate_short(store,_enriched()[0])
    now=datetime.now(timezone.utc)
    old=_scrape(now-timedelta(hours=5),1,1)
    store.record_poll(old.contract_type,old.rows,polled_at=old.fetched_at)
    before=store.poll_state_path.read_bytes()
    monkeypatch.setattr(service,"fetch_table",lambda **kwargs: (_ for _ in ()).throw(error("fixture")))
    class Binance:
        def __init__(self,*args,**kwargs): pass
        def fetch_candles(self,*args,**kwargs):
            h=int(now.timestamp()*1000)//3600000*3600000-3600000
            return [Candle(h,h+3599999,.766,.767,.765,.766,1,1,1)]
    monkeypatch.setattr(service,"BinanceClient",Binance)
    monkeypatch.setattr(service,"_record_signal_progress",lambda *a,**k:0)
    monkeypatch.setattr(service,"TelegramClient",FakeTelegram)
    FakeTelegram.sent=[]
    result=service.run_scan_once(settings)
    assert result["status"]==error_prefix+"_MAINTENANCE_OK"
    assert result["poll_state_updated"] is False and store.poll_state_path.read_bytes()==before
    assert [r["type"] for r in result["notifications"]]==["cancellation"]
    assert len(FakeTelegram.sent)==1


def test_zero_state_mocked_cli_and_reject_wrong_state(tmp_path,monkeypatch,capsys):
    from screener import cli
    now=datetime.now(timezone.utc)
    fresh=tmp_path/"fresh"
    settings=_settings(fresh)
    # This legacy P1/CLI clean-start test intentionally isolates optional
    # research transport; its time-dependent native bucket has dedicated tests.
    settings.research_enabled = False
    settings.research_native_enabled = False
    settings.research_telegram_enabled = False
    monkeypatch.setattr(cli,"load_settings",lambda:settings)
    monkeypatch.setattr(service,"fetch_table",lambda **kwargs:_scrape(now,1,1))
    monkeypatch.setattr(service,"_technical_for_symbol",lambda *a,**k:{})
    monkeypatch.setattr(service,"_archive_universe_candles_1h",lambda *a,**k:0)
    monkeypatch.setattr(service,"TelegramClient",FakeTelegram)
    FakeTelegram.sent=[]
    monkeypatch.setattr("sys.argv",["screener"])
    cli.main()
    assert "Scan: OK" in capsys.readouterr().out
    assert not FakeTelegram.sent
    assert json.loads((fresh/"state_schema.json").read_text())["state_schema"]=="2.0"
    assert len(list((fresh/"candidate_observations").glob("????-??-??-??.jsonl")))==1
    wrong=tmp_path/"prior"; wrong.mkdir()
    original=b'{"old":true}\n'
    (wrong/"notifications.jsonl").write_bytes(original)
    with pytest.raises(ValueError,match="schema marker missing"):
        ensure_state_schema(wrong,create=True)
    assert (wrong/"notifications.jsonl").read_bytes()==original and not (wrong/"state_schema.json").exists()


def _open_active(store,opened,quote=False):
    store.record_notification("event",recipient_key="recipient",contract_type="PERPETUAL",
      event_group="BTC|LONG A",fingerprint="f",event_state="ACTIVE",direction="LONG",
      invalidation_level=99.,pair="BTCUSDT",scenario_code="LONG A",delivery_status="SENT",
      entry_reference=100.,entry_reference_time_ms=opened,entry_reference_1h_open_time_ms=opened-3600000,
      entry_reference_type="BINANCE_USDM_BEST_ASK_QUOTE_AT_SIGNAL" if quote else "BINANCE_FUTURES_LAST_CLOSED_1H_CLOSE",
      signal_opened_at_ms=opened,shadow_maker_fee_bps=2.,shadow_taker_fee_bps=5.,
      shadow_entry_execution_type="TAKER",shadow_exit_execution_type="TAKER",shadow_notional_usd=1000.)
    return store.active_notification_states(recipient_keys=["recipient"])


def test_terminal_progress_retries_partial_shadow_model_write(tmp_path,monkeypatch):
    stamp=1_790_000_000_000//3600000*3600000
    # The fixture has no first-hour native history. Open in the final 5m
    # bucket so no post-signal 5m remainder is expected; the test isolates
    # recovery from a partial journal write, not missing-path semantics.
    signal_open=stamp+55*60_000
    bar=Candle(stamp+3600000,stamp+7199999,100.,102.,99.8,101.,1,1,1)
    a,b=Store(tmp_path/"a"),Store(tmp_path/"b")
    for store in [a,b]:
        active=_open_active(store,signal_open,True)
        store.record_notification("closed",recipient_key="recipient",contract_type="PERPETUAL",
            event_group="BTC|LONG A",fingerprint="f",event_state="CANCELLED",direction="LONG",
            invalidation_level=99.,pair="BTCUSDT",scenario_code="LONG A",delivery_status="SENT",
            related_event_keys=["event"],outcome_as_of_1h_open_time_ms=bar.open_time_ms)
        assert not store.active_notification_states(recipient_keys=["recipient"])
        assert len(store.pending_terminal_progress(recipient_keys=["recipient"]))==1
    real=a.record_signal_outcome
    calls=[]
    def interrupt(record):
        if record["outcome_event"]=="SHADOW_EXIT_PROGRESS":
            calls.append(1)
            if len(calls)==2: raise OSError("injected partial model journal write")
        return real(record)
    monkeypatch.setattr(a,"record_signal_outcome",interrupt)
    with pytest.raises(OSError):
        service._record_signal_progress(a,a.pending_terminal_progress(recipient_keys=["recipient"]),{"BTCUSDT":[bar]})
    assert not [r for r in a.signal_outcomes() if r["outcome_event"]=="SIGNAL_PROGRESS"]
    monkeypatch.setattr(a,"record_signal_outcome",real)
    for store in [a,b]:
        assert service._record_signal_progress(store,store.pending_terminal_progress(recipient_keys=["recipient"]),{"BTCUSDT":[bar]})==1
        assert not store.pending_terminal_progress(recipient_keys=["recipient"])
    def models(store):
        return [r for r in store.signal_outcomes() if r["outcome_event"] in {"SHADOW_EXIT_PROGRESS","SIGNAL_PROGRESS"}]
    assert models(a)==models(b)
    outcomes=[r for r in models(a) if r["outcome_event"]=="SHADOW_EXIT_PROGRESS"]
    assert all(r["data_quality"]["path_validation_status"]=="CENSORED_INITIAL_INTERVAL" for r in outcomes)
    assert all(r["validation_net_r"] is None and r["net_r"] is None for r in outcomes)
    assert any(r["conditional_net_r"] is not None for r in outcomes)


def test_reversal_tries_other_confirmation_after_newest_guard_rejects(tmp_path,monkeypatch):
    from test_notification_lifecycle import _settings as notify_settings
    rows=_enriched(); row=rows[0]; symbol=row.symbol
    store=Store(tmp_path)
    settings=notify_settings()
    now=datetime.now(timezone.utc)
    h=int(now.timestamp()*1000)//3600000*3600000-3600000
    store.record_notification("old-long",recipient_key=_recipient_key(),contract_type="PERPETUAL",
          event_group=f"{symbol}|LONG A",fingerprint="old-long-fp",event_state="ACTIVE",
          direction="LONG",invalidation_level=101.,pair="FILUSDT",scenario_code="LONG A",
          delivery_status="SENT",entry_reference_1h_open_time_ms=h-3600000)
    last={"open_time_ms":h,"close_time_ms":h+3599999,"close":100.}
    def candidate(code,structure):
        return ScenarioResult(symbol=symbol,name="Filecoin",scenario=code,direction="SHORT",checks=[],
          quality_flags=[],status="CONFIRMED_SIGNAL",technical={"binance_symbol":"FILUSDT","last_closed_1h":last,**structure})
    b=candidate("SHORT B — Spot Distribution",{"trend_retest_short":{"confirmed":True,"level":101.,"atr14":1.,"retest_open_time_ms":h-3600000}})
    e=candidate("SHORT E — Failed Short Squeeze",{"failed_breakout_rejection":{"confirmed":True,"failed_level":101.,"atr14":1.,"failure_open_time_ms":h}})
    monkeypatch.setattr(service,"_has_required_confirmation",lambda *a,**k:True)
    monkeypatch.setattr(service,"_event_invalidated",lambda *a,**k:(True,101.,100.))
    calls=[]
    def guard(candidate,*a,**k):
        calls.append(candidate.scenario)
        if candidate.scenario.startswith("SHORT E"):
            candidate.technical["pre_send_guard_rejection"]={"rejected_at":now.isoformat(),"reason":"TEST"}
            return False
        return True
    monkeypatch.setattr(service,"_pre_send_price_guard",guard)
    monkeypatch.setattr(service,"TelegramClient",FakeTelegram)
    FakeTelegram.sent=[]
    outcomes=service._collect_notifications([b,e],rows,settings,store,True,False,contract_type="PERPETUAL",technical_by_symbol={symbol:{"last_closed_1h":last}})
    assert calls==[e.scenario,b.scenario]
    assert len(FakeTelegram.sent)==1
    assert [r["type"] for r in outcomes if r["sent"]]==["reversal"]
    active=store.active_notification_states(recipient_keys=[_recipient_key()])
    assert len(active)==1 and active[0]["direction"]=="SHORT" and active[0]["scenario_code"]=="SHORT B"


def test_stale_source_blocks_new_signal_even_with_fresh_quote(tmp_path):
    now,market,result=_long_candidate()
    result.technical["coinalyze_sample_started_at_ms"]=int((now-timedelta(minutes=6)).timestamp()*1000)
    row=analyze_universe([market],DEFAULT_P1_CONFIG)[0][0]
    class Quote:
        def fetch_book_ticker(self,pair):return {"best_bid":99.99,"best_ask":100.,"event_time_ms":int(now.timestamp()*1000)}
    assert not service._pre_send_price_guard(result,row,_settings(tmp_path),binance_client=Quote(),fetched_at=now)
    assert result.technical["pre_send_guard_rejection"]["reason"]=="STALE_COINALYZE_OBSERVATION"


def test_full_median_bounds_do_not_silently_admit_long_d(tmp_path):
    now,market,_=_long_candidate()
    from dataclasses import replace
    settings=_settings(tmp_path)
    rows=[replace(market,symbol=f"X{i}",futures_imbalance_4h=f) for i,f in enumerate([1.,2.,3.,4.,5.,None,None])]
    enriched,stats=analyze_universe(rows,settings.p1)
    assert stats.median_f==3.
    assert stats.median_f_lower==2. and stats.median_f_upper==4.
    from screener.scenarios import evaluate_scenarios
    r=[r for r in evaluate_scenarios(enriched[2],stats,settings.p1,technical={},history=[],as_of=now) if r.scenario.startswith("LONG D")][0]
    assert next(c for c in r.checks if c.name=="F not below universe median").passed is None


def test_rejection_compact_bounded_does_not_mutate_notification_state(tmp_path,monkeypatch):
    from screener import storage
    store=Store(tmp_path)
    now=datetime.now(timezone.utc)
    original=store.notifications_path.read_bytes()
    base={"contract_type":"PERPETUAL","event_key":"event","recipient_key":"hmac-sha256:a","reason":"TEST","last_closed_1h_open_time_ms":1,"rejected_at":now.isoformat(),"decision_id":"decision","source_market":{"x":"Z"*1024},"guard_metrics":{"drift_r":0}}
    assert store.record_pre_send_rejection(base)
    record=store.pre_send_rejections()[0]
    assert "source_market" not in record and record["decision_id"]=="decision"
    path=next(store.pre_send_rejections_dir.glob("*.jsonl"));before=path.read_bytes()
    monkeypatch.setattr(storage,"MAX_CANDIDATE_BYTES",len(before))
    with pytest.raises(ValueError,match="safe Git size"):
        store.record_pre_send_rejection({**base,"rejected_at":(now+timedelta(seconds=1)).isoformat()})
    assert path.read_bytes()==before and store.notifications_path.read_bytes()==original


def test_hourly_decision_merge_cap_quarantines_only_analytics(tmp_path,monkeypatch):
    from screener import merge_state as merger
    from screener.merge_state import merge_state
    source,target=Store(tmp_path/"source"),Store(tmp_path/"target")
    stamp=datetime(2026,12,28,12,0,tzinfo=timezone.utc)
    base={"attempted_at":stamp.isoformat(),"event_key":"event","recipient_key":"hmac-sha256:a","contract_type":"PERPETUAL","decision_status":"REJECT","source_market":{"x":"Z"*100}}
    source.record_decision_attempt({**base,"decision_id":"one"})
    target.record_decision_attempt({**base,"decision_id":"two"})
    # Core notification must remain recoverable even if a combined analytics
    # partition would be too large to push.
    source.record_notification("sent",recipient_key="hmac-sha256:a",contract_type="PERPETUAL",event_group="BTC|LONG A",fingerprint="f",event_state="ACTIVE",direction="LONG",invalidation_level=99.,pair="BTCUSDT",scenario_code="LONG A",delivery_status="SENT")
    partition=target.decision_attempts_dir/"2026-12-28-12.jsonl"
    before=partition.read_bytes()
    monkeypatch.setattr(merger,"MAX_CANDIDATE_BYTES",len(before)+10)
    merge_state(source.data_dir,target.data_dir,isolate_analytics=True)
    assert partition.read_bytes()==before
    assert target.active_notification_states(recipient_keys=["hmac-sha256:a"])
    assert list((target.data_dir/"analytics_conflicts").glob("*.json"))


def test_unversioned_merge_refused_and_store_cannot_bypass(tmp_path):
    from screener.merge_state import merge_state
    old=tmp_path/"old";old.mkdir()
    original=b'{"record_type":"notification"}\n'
    (old/"notifications.jsonl").write_bytes(original)
    target=tmp_path/"target"
    for create in (True,False):
        with pytest.raises(ValueError,match="schema marker missing"):
            Store(old,create_files=create)
    with pytest.raises(ValueError,match="schema marker missing"):
        merge_state(old,target)
    assert (old/"notifications.jsonl").read_bytes()==original and not target.exists()
