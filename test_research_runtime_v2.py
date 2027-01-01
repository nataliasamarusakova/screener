"""Offline v2 entrypoint: real history, real Telegram transport, fake source/HTTP."""
from datetime import datetime, timedelta, timezone
from pathlib import Path
import requests
import pytest

from screener import service, research_runtime as rr
from screener.coinalyze import ScrapeResult
from screener.history import ResearchHistory
from screener.models import MarketRow
from screener.telegram import TelegramClient
from test_stabilization_117 import _settings


def _roster(now, *, missing=False, contract="PERPETUAL"):
    rows = [MarketRow(symbol=f"COIN{i:02}", name=f"Coin {i}", price=10+i, chg24_pct=1,
              market_cap_usd=1e8, volume24_usd=1e7*(i+1), oi_usd=2e7,
              oi_chg4h_pct=2, oi_chg24_pct=3, fr_avg_pct=.01, fr_oiw_pct=.02,
              pfr_oiw_pct=.03, ls_ratio_1d=.9, futures_imbalance_4h=10,
              spot_imbalance_4h=None if missing else 15) for i in range(30)]
    return ScrapeResult(rows, now, contract, 1, [], [], "https://coinalyze.net/", sample_started_at=now)

class _Receipt:
    status_code = 200
    def json(self):
        return {"ok":True,"result":{"message_id":123}}
    def raise_for_status(self): pass

class _Binance:
    def __init__(self,*args,**kw): pass
    def fetch_book_ticker(self,symbol):
        return {"symbol":symbol+"USDT", "best_bid":10., "best_ask":10.01,
                "event_time_ms":int(datetime.now(timezone.utc).timestamp()*1000)}

def _setup(monkeypatch, tmp_path, clock, *, missing=False, contract="PERPETUAL"):
    settings=_settings(tmp_path)
    settings.research_enabled=settings.research_telegram_enabled=True
    settings.research_native_enabled=False  # isolated transport/decision test; separate native archive tests
    monkeypatch.setattr(service, "fetch_table", lambda **kw:_roster(clock[0],missing=missing,contract=contract))
    monkeypatch.setattr(service, "_preliminary_candidate_symbols", lambda *a,**k:set())
    monkeypatch.setattr(service, "BinanceClient", _Binance)
    monkeypatch.setattr(service, "evaluate_scenarios", lambda *a,**k:[])
    monkeypatch.setattr(service, "TelegramClient", lambda *a,**k:TelegramClient(*a, min_interval_global_sec=0,min_interval_per_chat_sec=0,**k))
    sent=[]
    monkeypatch.setattr(requests, "post", lambda url,**kw: sent.append(kw["json"]["text"]) or _Receipt())
    return settings,sent


def test_cli_scan_full_watch_digest_and_unchanged_dedup(tmp_path,monkeypatch):
    now=datetime.now(timezone.utc)-timedelta(seconds=2)
    clock=[now]
    settings,sent=_setup(monkeypatch,tmp_path,clock)
    result=service.run_scan_once(settings)
    assert result["rows"]==30 and result["research_status"]=="AVAILABLE"
    assert len(result["research_notifications"])==1 and result["research_notifications"][0]["status"]=="SENT"
    assert len(sent)==1 and "WATCH" in sent[0] and "COIN29" in sent[0] and "не прогноз направления" in sent[0]
    assert not result["notifications"]
    history=ResearchHistory(tmp_path)
    raw=list(history.iter_clocks())
    assert len(raw)==1 and len(raw[0]["rows"])==30
    assert {d["stage"] for d in history.iter_decisions()}=={"research","research_context","p1"}
    assert [r["status"] for r in history.iter_deliveries()]==["PREPARED","SENT"]
    clock[0]+=timedelta(seconds=1)
    result2=service.run_scan_once(settings)
    assert len(sent)==1 and not result2["research_notifications"]
    assert len(list(history.iter_clocks()))==2  # unchanged polls still archived


def test_dry_run_never_writes_or_sends(tmp_path,monkeypatch):
    path=tmp_path/"fresh"; clock=[datetime.now(timezone.utc)-timedelta(seconds=1)]
    settings,sent=_setup(monkeypatch,path,clock)
    result=service.run_scan_once(settings,dry_run=True)
    assert result["research_candidates"]>0 and not sent
    assert not path.exists()

@pytest.mark.parametrize("missing,contract", [(True,"PERPETUAL"),(False,"ALL_CONTRACTS")])
def test_degraded_or_wrong_contract_never_sends(tmp_path,monkeypatch,missing,contract):
    settings,sent=_setup(monkeypatch,tmp_path,[datetime.now(timezone.utc)-timedelta(seconds=1)],missing=missing,contract=contract)
    result=service.run_scan_once(settings)
    assert not sent and not result["research_notifications"]
    raw=list(ResearchHistory(tmp_path).iter_clocks())
    assert len(raw)==1 and raw[0]["observed_count"]==30

def _fake_early(snapshot,history,**kw):
    states={}
    for item in snapshot["symbols"]:
        states[item["symbol"]]={"LONG":{"state":"EARLY","score":.9,"data_eligible":True,"research_only":True,
            "trade_eligible":False,"sign_count":4,"thresholds":{"q70":.5}},
            "SHORT":{"state":"WATCH"}}
        if item["symbol"]!="COIN29":
            states[item["symbol"]]["LONG"]["state"]="WATCH"
    return {"status":"AVAILABLE","states":states,"regime":"chop","paper_eligible_not_before":"2027-01-02T00:00:00Z"}

def test_directional_research_quote_and_unknown_terminal(tmp_path,monkeypatch):
    settings,sent=_setup(monkeypatch,tmp_path,[datetime.now(timezone.utc)-timedelta(seconds=2)])
    monkeypatch.setattr(rr,"evaluate_early",_fake_early)
    def post(url,**kw):
        text=kw["json"]["text"];sent.append(text)
        if "EARLY" in text: raise requests.ReadTimeout("uncertain")
        return _Receipt()
    monkeypatch.setattr(requests,"post",post)
    result=service.run_scan_once(settings)
    assert any(x["state"]=="EARLY" and x["status"]=="UNKNOWN" for x in result["research_notifications"])
    history=ResearchHistory(tmp_path)
    terminal=[r for r in history.iter_deliveries() if r["status"]=="UNKNOWN"][0]
    assert terminal["evidence"]["quotes"][0]["spread_bp"]>0
    assert terminal["evidence"]["post_attempts"][0]["payload_sha256"]
    assert len([x for x in sent if "EARLY" in x])==1
    assert not result["notifications"]
    assert "не сигнал к открытию позиции" in sent[0]


def test_stale_guard_at_delivery_and_no_order_fields(tmp_path,monkeypatch):
    settings,sent=_setup(monkeypatch,tmp_path,[datetime.now(timezone.utc)-timedelta(seconds=2)])
    run=rr.observe(settings,_roster(datetime.now(timezone.utc)-timedelta(seconds=2)),{"status":"OK"},"hash",dry_run=False)
    assert run and run.candidates
    run.sample_started_at=datetime.now(timezone.utc)-timedelta(minutes=6)
    assert rr.deliver(run,settings,TelegramClient("fake",["chat"]),_Binance(),dry_run=False,allowed=True)==[]
    assert not sent and not list(run.history.iter_deliveries())

def test_native_outcome_collection_follows_notification(tmp_path,monkeypatch):
    from screener.models import Candle
    settings,sent=_setup(monkeypatch,tmp_path,[datetime.now(timezone.utc)-timedelta(seconds=2)])
    settings.research_native_enabled=True
    calls=[]
    class Native(_Binance):
        def resolve_symbol(self,symbol):
            assert sent, "native outcome fetch must not delay research delivery"
            return symbol+"USDT"
        def fetch_candles(self,pair,interval,*,limit,start_time_ms,end_time_ms,**kwargs):
            calls.append(pair)
            assert interval=="5m" and limit==48 and end_time_ms<datetime.now(timezone.utc).timestamp()*1000
            return [Candle(t,t+299999,10.,11.,9.,10.1,100.,1000.,10,50.,500.)
                    for t in range(start_time_ms,end_time_ms+1,300000)]
        def fetch_funding_rate_history(self,pair,**kwargs):
            return []
    monkeypatch.setattr(service,"BinanceClient",Native)
    result=service.run_scan_once(settings)
    assert result["research_notifications"][0]["status"]=="SENT" and calls
    stage=next(ResearchHistory(tmp_path).iter_decisions(stage="native_outcomes"))["decisions"]
    assert stage["attempted_count"]==len(calls)
    assert all(x["candles"]["observed_count"]==48 and x["funding"]["coverage_verified"] is False
               for x in stage["symbols"])

def test_prior_claims_do_not_starve_new_candidates(tmp_path,monkeypatch):
    stamp=datetime.now(timezone.utc)-timedelta(seconds=2)
    settings,sent=_setup(monkeypatch,tmp_path,[stamp])
    def five(snapshot,history,**kw):
        result=_fake_early(snapshot,history,**kw)
        item=result["states"]["COIN29"]["LONG"]
        for symbol in ("COIN28","COIN27","COIN26","COIN25"):
            result["states"][symbol]["LONG"]={**item}
        return result
    monkeypatch.setattr(rr,"evaluate_early",five)
    run=rr.observe(settings,_roster(stamp),{"status":"OK"},"hash",dry_run=False)
    rr.persist_decisions(run,[],dry_run=False)
    tg=TelegramClient("fake",["chat-1"],min_interval_global_sec=0,min_interval_per_chat_sec=0)
    first=rr.deliver(run,settings,tg,_Binance(),dry_run=False,allowed=True)
    again=rr.deliver(run,settings,tg,_Binance(),dry_run=False,allowed=True)
    assert len(first)==3 and len(again)==3
    assert {x["symbol"] for x in first}.isdisjoint(x["symbol"] for x in again)
    assert sum(x["state"]=="EARLY" for x in first+again)==5


def test_native_abort_survives_disk_failure_and_persists_cooldown(tmp_path,monkeypatch):
    from screener.binance import BinanceRateLimitError
    from screener.models import Candle
    from screener.storage import Store
    settings,sent=_setup(monkeypatch,tmp_path,[datetime.now(timezone.utc)-timedelta(seconds=2)])
    settings.research_native_enabled=True
    class Native(_Binance):
        def resolve_symbol(self,symbol): return symbol+"USDT"
        def fetch_candles(self,pair,interval,*,limit,start_time_ms,end_time_ms,**kwargs):
            return [Candle(t,t+299999,10.,11.,9.,10.1,100.,1000.,10,50.,500.)
                    for t in range(start_time_ms,end_time_ms+1,300000)]
        def fetch_funding_rate_history(self,pair,**kwargs):
            raise BinanceRateLimitError("offline 429",retry_after_seconds=55)
    monkeypatch.setattr(service,"BinanceClient",Native)
    original=ResearchHistory.record_decisions
    def fail(self,*a,**kw):
        if kw.get("stage")=="native_outcomes": raise OSError("injected evidence write failure")
        return original(self,*a,**kw)
    monkeypatch.setattr(ResearchHistory,"record_decisions",fail)
    monkeypatch.setattr(service,"_archive_universe_candles_1h",lambda *a,**kw:pytest.fail("Binance diagnostics continued after abort"))
    result=service.run_scan_once(settings)
    assert result["research_notifications"][0]["status"]=="SENT"
    assert result["status"]=="OK" and result["diagnostics_status"]=="BINANCE_GUARD"
    assert result["native_outcomes_status"]=="BINANCE_GUARD"
    assert Store(tmp_path).binance_cooldown_remaining()>50


def test_research_quote_abort_survives_terminal_disk_failure_and_persists_cooldown(tmp_path,monkeypatch):
    from screener.binance import BinanceRateLimitError
    from screener.storage import Store
    settings,sent=_setup(monkeypatch,tmp_path,[datetime.now(timezone.utc)-timedelta(seconds=2)])
    monkeypatch.setattr(rr,"evaluate_early",_fake_early)
    class FailingQuote(_Binance):
        def fetch_book_ticker(self,symbol): raise BinanceRateLimitError("offline 429",retry_after_seconds=55)
    monkeypatch.setattr(service,"BinanceClient",FailingQuote)
    def fail(*a,**kw): raise OSError("injected terminal evidence write failure")
    monkeypatch.setattr(ResearchHistory,"finish_delivery",fail)
    monkeypatch.setattr(service,"_archive_universe_candles_1h",lambda *a,**kw:pytest.fail("Binance diagnostics continued after abort"))
    result=service.run_scan_once(settings)
    assert not sent and result["research_status"]=="QUOTE_ABORT"
    assert Store(tmp_path).binance_cooldown_remaining()>50
    assert [r["status"] for r in ResearchHistory(tmp_path).iter_deliveries()]==["PREPARED"]


def test_scan_abort_cooldown_survives_runs_journal_write_failure(tmp_path,monkeypatch):
    from screener.binance import BinanceRateLimitError
    from screener.storage import Store
    settings,sent=_setup(monkeypatch,tmp_path,[datetime.now(timezone.utc)-timedelta(seconds=2)])
    monkeypatch.setattr(service,"_preliminary_candidate_symbols",lambda *a,**kw:{"COIN01"})
    def abort(*a,**kw): raise BinanceRateLimitError("offline 429",retry_after_seconds=55)
    def fail(*a,**kw): raise OSError("injected runs journal failure")
    monkeypatch.setattr(service,"_technical_for_symbol",abort)
    monkeypatch.setattr(Store,"finish_run",fail)
    with pytest.raises(BinanceRateLimitError) as err:
        service.run_scan_once(settings)
    assert err.value.retry_after_seconds==55 and not sent
    assert Store(tmp_path).binance_cooldown_remaining()>50


def test_persisted_telegram_cooldown_defers_research_without_claim_or_poll_marker(tmp_path,monkeypatch):
    from screener.storage import Store
    stamp=datetime.now(timezone.utc)-timedelta(seconds=2)
    settings,sent=_setup(monkeypatch,tmp_path,[stamp])
    store=Store(tmp_path)
    store.record_telegram_cooldown(30)
    before=store.poll_state_path.read_bytes()
    result=service.run_scan_once(settings)
    assert not sent and result["telegram_status"]=="COOLDOWN_ACTIVE"
    assert result["telegram_delivery_deferred"] and result["retryable_delivery_failures"]
    assert result["telegram_next_eligible_at"] and result["telegram_retry_after_seconds"]>0
    assert result["research_status"]=="TELEGRAM_COOLDOWN"
    assert result["research_notifications"][0]["status"]=="DEFERRED"
    assert not result["poll_state_updated"] and store.poll_state_path.read_bytes()==before
    h=ResearchHistory(tmp_path)
    assert len(list(h.iter_clocks()))==1
    assert list(h.iter_decisions(stage="research")) and not list(h.iter_deliveries())


def test_live_429_defers_remaining_research_before_reservation(tmp_path,monkeypatch):
    from screener.storage import Store
    stamp=datetime.now(timezone.utc)-timedelta(seconds=2)
    settings,sent=_setup(monkeypatch,tmp_path,[stamp])
    def two(snapshot,history,**kw):
        result=_fake_early(snapshot,history,**kw)
        result["states"]["COIN28"]["LONG"]={**result["states"]["COIN29"]["LONG"]}
        return result
    monkeypatch.setattr(rr,"evaluate_early",two)
    class Limited(_Receipt):
        status_code=429
        def json(self):return {"ok":False,"parameters":{"retry_after":300}}
    def post(url,**kw):
        sent.append(kw["json"]["text"])
        return Limited()
    monkeypatch.setattr(requests,"post",post)
    result=service.run_scan_once(settings)
    assert len(sent)==1 and result["telegram_status"]=="COOLDOWN_ACTIVE"
    assert result["telegram_delivery_deferred"] and not result["poll_state_updated"]
    assert Store(tmp_path).telegram_cooldown_remaining()>290
    h=ResearchHistory(tmp_path)
    assert [r["status"] for r in h.iter_deliveries()]==["PREPARED","REJECT"]
    assert any(r["status"]=="DEFERRED" for r in result["research_notifications"])
    assert result["telegram_next_eligible_at"]


def test_research_quote_abort_before_any_post_is_definite_reject(tmp_path,monkeypatch):
    from screener.binance import BinanceIPBanError
    from screener.storage import Store
    settings,sent=_setup(monkeypatch,tmp_path,[datetime.now(timezone.utc)-timedelta(seconds=2)])
    monkeypatch.setattr(rr,"evaluate_early",_fake_early)
    class Abort(_Binance):
        def fetch_book_ticker(self,symbol):raise BinanceIPBanError("offline 418",retry_after_seconds=55)
    monkeypatch.setattr(service,"BinanceClient",Abort)
    result=service.run_scan_once(settings)
    assert not sent and result["research_status"]=="QUOTE_ABORT"
    assert result["diagnostics_status"]=="BINANCE_GUARD"
    assert Store(tmp_path).binance_cooldown_remaining()>50
    records=list(ResearchHistory(tmp_path).iter_deliveries())
    assert [r["status"] for r in records]==["PREPARED","REJECT"]
    assert records[-1]["reason"]=="QUOTE_GUARD_ABORT_BEFORE_POST"
    assert records[-1]["evidence"]["post_attempts"]==[]
