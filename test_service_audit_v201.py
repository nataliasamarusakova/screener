"""Regression cases for independently reproduced 2.0.0 service/data defects."""
from datetime import datetime, timezone, timedelta
import json
import sqlite3

import pytest
from screener import service
from screener.binance import BinanceIPBanError
from screener.dynamics import build_dynamics
from screener.history import ResearchHistory
from screener.metrics import analyze_universe
from screener.models import MarketRow, Candle
from screener.observation import hourly_name
from screener.storage import Store
from scripts import fetch_research_candles as fetcher
from test_research_runtime_v2 import _setup


def test_research_delivery_does_not_depend_on_disabled_p1_charts(tmp_path, monkeypatch):
    settings, sent = _setup(monkeypatch, tmp_path, [datetime.now(timezone.utc)-timedelta(seconds=2)])
    settings.p1_control_alerts_enabled = False
    def forbidden(*args, **kwargs):
        pytest.fail("Disabled new P1 control must not require preliminary chart work")
    monkeypatch.setattr(service, "_preliminary_candidate_symbols", forbidden)
    monkeypatch.setattr(service, "_technical_for_symbol", forbidden)
    result = service.run_scan_once(settings)
    assert result["research_notifications"][0]["status"] == "SENT"
    assert len(sent) == 1
    assert {r["stage"] for r in ResearchHistory(tmp_path).iter_decisions()} == {"research","research_context","p1"}


def test_disabled_p1_only_charts_active_and_terminal_symbols(tmp_path, monkeypatch):
    settings, sent = _setup(monkeypatch, tmp_path, [datetime.now(timezone.utc)-timedelta(seconds=2)])
    settings.p1_control_alerts_enabled = False
    monkeypatch.setattr(service, "_preliminary_candidate_symbols", lambda *a, **k:{"UNNEEDED"})
    # Preserve ACTIVE maintenance even for a symbol outside the current scrape.
    monkeypatch.setattr(Store, "active_notification_states", lambda self,**k:[{"event_group":"ACTIVE|LONG A"}])
    monkeypatch.setattr(Store, "pending_terminal_progress", lambda self,**k:[{"event_group":"PENDING|SHORT A"}])
    observed=[]
    def chart(_client,symbol,_settings,**kw):
        assert kw["include_outcome_history"] is True
        observed.append(symbol)
        return {}
    monkeypatch.setattr(service,"_technical_for_symbol",chart)
    monkeypatch.setattr(service,"_collect_notifications",lambda *a,**k:[])
    monkeypatch.setattr(service,"_record_signal_progress",lambda *a,**k:0)
    service.run_scan_once(settings)
    assert observed == ["ACTIVE","PENDING"]


def test_optional_archive_propagates_binance_guard(tmp_path):
    store = Store(tmp_path)
    rows,_ = analyze_universe([MarketRow(symbol="FAIL",name="FAIL",price=1)],{"thresholds":{}})
    class Fail:
        def resolve_symbol(self,*a):
            raise BinanceIPBanError("test 418",retry_after_seconds=120)
    with pytest.raises(BinanceIPBanError):
        service._archive_universe_candles_1h(store,Fail(),rows,{}, {},as_of=datetime.now(timezone.utc))


def test_dynamics_ignores_future_available_observation(tmp_path):
    now = datetime(2027,1,1,12,tzinfo=timezone.utc)
    fetched = now-timedelta(minutes=30)
    r={"fetched_at":fetched.isoformat(),"available_at":(now+timedelta(minutes=1)).isoformat(),
       "contract_type":"PERPETUAL","universe_coverage":"FULL",
       "symbols":[{"symbol":"X","market":{"futures_imbalance_4h":2},"derived":{"quality_flags":[]}}]}
    (tmp_path/hourly_name(r["fetched_at"])).write_text(json.dumps(r)+"\n")
    d=build_dynamics(tmp_path,now,"PERPETUAL",[{"symbol":"X","futures_imbalance_4h":10}],{"X"})["X"]
    assert d["changes"]["futures_imbalance_4h:30m"]["value"] is None


def _download(conn):
    fetcher.download_series(object(),conn,symbol="XUSDT",tf="5m",start_ms=0,end_ms=900000,
                            base_url="invalid",timeout=1,max_retries=0,request_interval=0,resume=True)


def test_downloader_invalid_grid_and_ohlc_never_complete(monkeypatch):
    conn=sqlite3.connect(":memory:")
    i=fetcher.INTERVAL_MS["5m"]
    monkeypatch.setattr(fetcher.time,"time",lambda:10*i/1000)
    rows=[[j*i+1000,"100","90","110","100","-1",j*i+5000] for j in range(3)]
    monkeypatch.setattr(fetcher,"fetch_json",lambda *a,**kw:rows)
    fetcher.init_db(conn); _download(conn)
    assert conn.execute("select rows,expected_rows,status,complete from stage2_quality").fetchone()==(0,3,"INCOMPLETE",0)
    assert conn.execute("select next_ms from stage2_checkpoint").fetchone()==(0,)


def test_downloader_resume_refetches_first_hole(monkeypatch):
    conn=sqlite3.connect(":memory:")
    i=fetcher.INTERVAL_MS["5m"]
    monkeypatch.setattr(fetcher.time,"time",lambda:10*i/1000)
    requests=[]
    def row(j):return [j*i,"100","101","99","100","1",(j+1)*i-1]
    def fetch(*a,**kw):
        requests.append(kw["params"]["startTime"])
        return [row(0),row(2)] if len(requests)==1 else [row(1),row(2)]
    monkeypatch.setattr(fetcher,"fetch_json",fetch)
    fetcher.init_db(conn); _download(conn)
    assert conn.execute("select next_ms from stage2_checkpoint").fetchone()==(i,)
    _download(conn)
    assert requests == [0,i]
    assert conn.execute("select rows,expected_rows,status,complete from stage2_quality").fetchone()==(3,3,"COMPLETE",1)


def test_shadow_ambiguous_probe_transport_abort_is_retryable(tmp_path):
    store=Store(tmp_path)
    start=(int(datetime.now(timezone.utc).timestamp()*1000)//3600000-1)*3600000
    candle=Candle(start,start+3599999,100,103,97,100,1,100,1,0.,0.)
    class Fail:
        def fetch_candles(self,*a,**kw):raise BinanceIPBanError("test 418",retry_after_seconds=120)
    with pytest.raises(BinanceIPBanError):
        service._record_shadow_exit_outcomes(store,signal_id="ID",active={"pair":"XUSDT"},candle=candle,entry=100,
            invalidation=99,direction="LONG",risk_abs=1,maker_fee_bps=2,taker_fee_bps=5,
            entry_execution_type="TAKER",exit_execution_type="TAKER",notional_usd=100,
            binance_client=Fail(),resolve_ambiguous_with_5m=True)
    assert not store.signal_outcomes()


def test_progress_does_not_pass_missing_hour_and_backfill_recovers_stop(tmp_path):
    store=Store(tmp_path); hour=(int(datetime.now(timezone.utc).timestamp()*1000)//3600000-6)*3600000
    opened=hour+55*60000
    store.record_notification('BTCUSDT_PERP|LONG A|gap',recipient_key='r',contract_type='PERPETUAL',
        event_group='BTCUSDT_PERP|LONG A',fingerprint='gap',event_state='ACTIVE',direction='LONG',
        invalidation_level=99.,pair='BTCUSDT',scenario_code='LONG A',delivery_status='SENT',
        entry_reference=100.,entry_reference_time_ms=opened,signal_opened_at_ms=opened,
        entry_reference_1h_open_time_ms=hour-3600000,entry_reference_type='BINANCE_USDM_BEST_ASK_QUOTE_AT_SIGNAL',
        shadow_maker_fee_bps=2.,shadow_taker_fee_bps=5.,shadow_entry_execution_type='TAKER',
        shadow_exit_execution_type='TAKER',shadow_notional_usd=1000.)
    a=store.active_notification_states(recipient_keys=['r'],contract_type='PERPETUAL')
    def c(i,o,h,l,cl):return Candle(hour+i*3600000,hour+(i+1)*3600000-1,o,h,l,cl,10.,1000.,1)
    partial=c(0,100,100.1,99.9,100); clean=c(1,100,100.4,99.5,100)
    missing=c(2,100,100.1,98.5,99.8); win=c(3,99.8,102.2,99.7,102.)
    assert service._record_signal_progress(store,a,{'BTCUSDT':[partial,clean]})==1
    assert service._record_signal_progress(store,a,{'BTCUSDT':[win]})==0
    sid=store.signal_outcomes()[0]['signal_id']
    latest=store.latest_signal_outcome(sid,outcome_event='SHADOW_EXIT_PROGRESS',exit_model_version='FIXED_TP_2R_STOP_1R_V1')
    assert latest['exit_status']=='OPEN'
    assert any(r.get("diagnostic_status")=="DATA_GAP" for r in store.signal_outcomes())
    assert service._record_signal_progress(store,a,{'BTCUSDT':[missing,win]})==2
    latest=store.latest_signal_outcome(sid,outcome_event='SHADOW_EXIT_PROGRESS',exit_model_version='FIXED_TP_2R_STOP_1R_V1')
    assert latest['exit_status']=='STOP_HIT' and latest['conditional_gross_r']==-1.


def test_p1_chart_budget_keeps_research_delivery_and_suppresses_new_p1(tmp_path, monkeypatch):
    stamp=datetime.now(timezone.utc)-timedelta(seconds=1)
    settings,sent=_setup(monkeypatch,tmp_path,[stamp])
    settings.p1_control_alerts_enabled=True
    tick=[100.0]
    monkeypatch.setattr(service,"monotonic",lambda:tick[0])
    monkeypatch.setattr(service,"_preliminary_candidate_symbols",lambda *a,**k:{"COIN00","COIN01"})
    calls=[]
    def chart(client,symbol,settings,**kw):
        assert client.optional_deadline<=280.0
        calls.append(symbol)
        tick[0]=281.0
        return {}
    monkeypatch.setattr(service,"_technical_for_symbol",chart)
    flags=[]
    monkeypatch.setattr(service,"_collect_notifications",lambda *a,**k:flags.append(a[4]) or [])
    result=service.run_scan_once(settings)
    assert calls==["COIN00"] and flags==[False]
    assert result["chart_budget_incomplete"] is True
    assert result["p1_alert_guard"]=="CHART_BUDGET_EXHAUSTED"
    assert result["research_notifications"][0]["status"]=="SENT" and len(sent)==1
    from screener.observation import read_candidate_day
    rows=read_candidate_day(tmp_path/"candidate_observations",stamp.strftime("%Y-%m-%d"))
    assert rows and rows[0]["decision_completed_at"]
    chart_state={r["symbol"]:r["chart_selection"]["status"] for r in rows[0]["symbols"]}
    assert chart_state["COIN01"]=="CHART_BUDGET_EXHAUSTED"


def test_universe_archive_uses_exact_source_hour_across_boundary(tmp_path):
    store=Store(tmp_path)
    as_of=datetime(2027,1,1,12,59,tzinfo=timezone.utc)
    expected=int(datetime(2027,1,1,11,0,tzinfo=timezone.utc).timestamp()*1000)
    def candle(t):return Candle(t,t+3_599_999,100,101,99,100,1,100,1)
    expected_candle,newer=candle(expected),candle(expected+3_600_000)
    rows,_=analyze_universe([MarketRow(symbol="A",name="A",price=1),
                             MarketRow(symbol="B",name="B",price=2)],{"thresholds":{}})
    class Client:
        def resolve_symbol(self,symbol):return symbol+"USDT"
        def fetch_candles(self,*a,**k):return [expected_candle,newer]
    assert service._archive_universe_candles_1h(store,Client(),rows,{"A":[expected_candle,newer]},
           {"A":{"binance_symbol":"AUSDT"}},as_of=as_of)==2
    assert {r["open_time_ms"] for r in store.universe_candles_1h()}=={expected}


def test_downloader_quarantines_old_invalid_cache_before_resume(monkeypatch):
    conn=sqlite3.connect(":memory:")
    i=fetcher.INTERVAL_MS["5m"]
    monkeypatch.setattr(fetcher.time,"time",lambda:10*i/1000)
    fetcher.init_db(conn)
    conn.execute("INSERT INTO stage2_bars VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                 ("futures_5m","XUSDT","5m",0,i-1,100,98,101,100,-2,"bad"))
    conn.execute("INSERT INTO stage2_checkpoint VALUES(?,?,?,?)",("futures_5m|XUSDT",3*i,0,"old"))
    conn.commit()
    requests=[]
    def fetch(*a,**kw):
        requests.append(kw["params"]["startTime"])
        return [[j*i,"100","101","99","100","1",(j+1)*i-1] for j in range(3)]
    monkeypatch.setattr(fetcher,"fetch_json",fetch)
    _download(conn)
    assert requests == [0]
    assert conn.execute("select raw from stage2_invalid_bars").fetchone()==("bad",)
    assert conn.execute("select rows,expected_rows,status,complete from stage2_quality").fetchone()==(3,3,"COMPLETE",1)


def _active_pair_fixture(store,settings,symbol,pair,event="active-event"):
    recipient=service._recipient_storage_key(settings.telegram_chat_ids[0],settings)
    store.record_notification(event,123,recipient_key=recipient,contract_type="PERPETUAL",
        event_group=f"{symbol}|SHORT D",fingerprint=event,event_state="ACTIVE",direction="SHORT",
        invalidation_level=11.,pair=pair,scenario_code="SHORT D",delivery_status="SENT")
    return recipient


def _current_hour_candle(close=10.):
    now=int(datetime.now(timezone.utc).timestamp()*1000)
    h=(now//3600000-1)*3600000
    return Candle(h,h+3599999,close,close+1,close-1,close,1,1,1)


def test_stale_wrong_source_still_fetches_exact_active_pair_and_progress(tmp_path,monkeypatch):
    stamp=datetime.now(timezone.utc)-timedelta(seconds=270)
    settings,sent=_setup(monkeypatch,tmp_path,[stamp],contract="ALL_CONTRACTS")
    settings.p1_control_alerts_enabled=True
    store=Store(tmp_path)
    _active_pair_fixture(store,settings,"COIN00","OLDUSDT")
    calls=[]
    class Binance:
        def __init__(self,*args,**kwargs):pass
        def resolve_symbol(self,pair):
            assert pair=="OLDUSDT"
            return pair
        def fetch_candles(self,pair,interval,limit):
            assert pair=="OLDUSDT" and interval=="1h" and limit==1000
            assert self.optional_deadline>service.monotonic()
            calls.append(pair)
            return [_current_hour_candle()]
    monkeypatch.setattr(service,"BinanceClient",Binance)
    monkeypatch.setattr(service,"_preliminary_candidate_symbols",lambda *a,**k:{"COIN01"})
    monkeypatch.setattr(service,"_technical_for_symbol",lambda *a,**k:pytest.fail("stale new-entry chart attempted"))
    seen=[]
    def progress(_store,states,candles,**kw):
        seen.extend(states)
        assert candles["OLDUSDT"][0].close==10.
        return 0
    monkeypatch.setattr(service,"_record_signal_progress",progress)
    result=service.run_scan_once(settings)
    assert calls==["OLDUSDT"] and not sent
    assert result["chart_budget_incomplete"] is True
    assert result["active_maintenance"]["cancellations_checked"]==1
    assert len(seen)==1 and seen[0]["pair"]=="OLDUSDT" and seen[0]["contract_type"]=="PERPETUAL"


def test_current_logical_chart_remapping_does_not_replace_persisted_pair(tmp_path,monkeypatch):
    stamp=datetime.now(timezone.utc)-timedelta(seconds=2)
    settings,sent=_setup(monkeypatch,tmp_path,[stamp])
    settings.p1_control_alerts_enabled=True
    store=Store(tmp_path)
    recipient=_active_pair_fixture(store,settings,"COIN00","OLDUSDT")
    calls=[]
    class Binance:
        def __init__(self,*args,**kwargs):pass
        def resolve_symbol(self,pair):return pair
        def fetch_candles(self,pair,interval,limit):
            calls.append((pair,interval))
            return [_current_hour_candle(10.)]
    monkeypatch.setattr(service,"BinanceClient",Binance)
    monkeypatch.setattr(service,"_preliminary_candidate_symbols",lambda *a,**k:{"COIN00"})
    def new_chart(_client,symbol,_settings,**kw):
        calls.append((symbol,"new-chart"))
        c=_current_hour_candle(100.)
        return {"binance_symbol":"NEWUSDT","last_closed_1h":{"open_time_ms":c.open_time_ms,
                "close_time_ms":c.close_time_ms,"close":c.close},"_candles_1h":[c]}
    monkeypatch.setattr(service,"_technical_for_symbol",new_chart)
    def progress(_store,states,candles,**kw):
        assert candles["OLDUSDT"][0].close==10. and candles["NEWUSDT"][0].close==100.
        return 0
    monkeypatch.setattr(service,"_record_signal_progress",progress)
    result=service.run_scan_once(settings)
    assert calls==[("OLDUSDT","1h"),("COIN00","new-chart")]
    assert not result["notifications"]  # unrelated new pair high cannot cancel old SHORT
    assert len(Store(tmp_path).active_notification_states(recipient_keys=[recipient]))==1


def test_timeout_later_pair_abort_preserves_earlier_verified_maintenance(tmp_path,monkeypatch):
    from screener.binance import BinanceRateLimitError
    from test_stabilization_117 import _settings
    settings=_settings(tmp_path)
    store=Store(tmp_path)
    _active_pair_fixture(store,settings,"A","AUSDT","event-a")
    _active_pair_fixture(store,settings,"B","BUSDT","event-b")
    class Binance:
        def __init__(self,*args,**kwargs):pass
        def resolve_symbol(self,pair):return pair
        def fetch_candles(self,pair,interval,limit):
            if pair=="BUSDT":raise BinanceRateLimitError("offline 429",retry_after_seconds=55)
            assert pair=="AUSDT"
            return [_current_hour_candle()]
    monkeypatch.setattr(service,"BinanceClient",Binance)
    seen=[]
    def collect(*a,**kw):
        seen.append(kw["technical_by_symbol"])
        raise OSError("injected cancellation journal failure")
    monkeypatch.setattr(service,"_collect_notifications",collect)
    with pytest.raises(BinanceRateLimitError) as err:
        service._maintain_active_positions_after_coinalyze_timeout(settings,store)
    assert err.value.retry_after_seconds==55
    assert len(seen)==1 and "AUSDT" in seen[0] and "BUSDT" not in seen[0]


def test_source_failure_telegram_cooldown_defers_cancellation_but_reads_closes(tmp_path,monkeypatch):
    from screener.coinalyze import CoinalyzeError
    from test_stabilization_117 import _settings
    import requests
    settings=_settings(tmp_path)
    store=Store(tmp_path)
    _active_pair_fixture(store,settings,"A","AUSDT")
    store.record_telegram_cooldown(30)
    before=store.poll_state_path.read_bytes()
    monkeypatch.setattr(service,"fetch_table",lambda **kw:(_ for _ in ()).throw(CoinalyzeError("offline fixture")))
    class Binance:
        def __init__(self,*args,**kwargs):pass
        def resolve_symbol(self,pair):return pair
        def fetch_candles(self,pair,interval,limit):
            assert pair=="AUSDT"
            return [_current_hour_candle(12.)] # invalidates existing SHORT level11
    monkeypatch.setattr(service,"BinanceClient",Binance)
    monkeypatch.setattr(requests,"post",lambda *a,**kw:pytest.fail("POST during persisted cooldown"))
    seen=[]
    def progress(_store,states,candles,**kw):
        seen.extend(states)
        assert candles["AUSDT"][0].close==12.
        return 0
    monkeypatch.setattr(service,"_record_signal_progress",progress)
    result=service.run_scan_once(settings)
    assert result["telegram_status"]=="COOLDOWN_ACTIVE" and result["telegram_delivery_deferred"]
    assert result["status"].endswith("MAINTENANCE_PARTIAL")
    assert result["maintenance"]["cancellations_checked"]==1 and seen
    assert store.poll_state_path.read_bytes()==before
    assert not list(ResearchHistory(tmp_path).iter_deliveries())
