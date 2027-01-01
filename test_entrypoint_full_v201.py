"""Entry-point integration using real P1/ESS algorithms and sealed history.
Only external market/Telegram responses are mocked, not decision functions.
"""
from datetime import datetime,timedelta,timezone
import requests
from screener import service
from screener.coinalyze import ScrapeResult
from screener.models import MarketRow,Candle
from screener.history import ResearchHistory
from screener.state_schema import ensure_state_schema
from screener.storage import Store
from screener.telegram import TelegramClient
from screener.early import load_frozen_calibration,stamp
from test_early_v2 import anchor_history,current,T
from test_stabilization_117 import _settings


def test_full_entrypoint_frozen_scoring_market_and_native(tmp_path,monkeypatch):
    ensure_state_schema(tmp_path,create=True)
    history=ResearchHistory(tmp_path)
    store=Store(tmp_path)
    settings=_settings(tmp_path)
    settings.research_enabled=settings.research_telegram_enabled=settings.research_native_enabled=True
    settings.p1_control_alerts_enabled=True
    clock=datetime.now(timezone.utc)-timedelta(seconds=2)
    shift=clock-T
    def as_rows(snapshot):
        return [MarketRow(name=item["symbol"],**item["market"]) for item in snapshot["symbols"]]
    for item in anchor_history(25):
        fetched=stamp(item["fetched_at"])+shift
        available=stamp(item["available_at"])+shift
        rows=as_rows(item)
        history.record_clock("PERPETUAL",fetched,available,rows,row_count=len(rows),
             source_health={"status":"OK"},source_poll_hash=store._canonical_snapshot("PERPETUAL",rows))
        store.add_snapshot(fetched,"PERPETUAL",rows)
    rows=as_rows(current())
    by_symbol={r.symbol:r for r in rows}
    fetch_clock=[clock]
    monkeypatch.setattr(service,"fetch_table",lambda **kw:
        ScrapeResult(rows,fetch_clock[0],"PERPETUAL",1,[],[],"https://coinalyze.net/",sample_started_at=fetch_clock[0]))
    class Native:
        def __init__(self,*args,**kwargs):
            self.last_candle_fetch_meta={};self.optional_deadline=None
        def resolve_symbol(self,symbol):
            return symbol if symbol.endswith("USDT") else symbol+"USDT"
        def fetch_candles(self,pair,interval,limit=300,**kw):
            unit={"5m":300000,"15m":900000,"1h":3600000,"4h":14400000}[interval]
            end=kw.get("end_time_ms",int(datetime.now(timezone.utc).timestamp()*1000)//unit*unit-1)
            start=kw.get("start_time_ms",end+1-unit*limit)
            price=by_symbol[pair.removesuffix("USDT")].price
            out=[Candle(t,t+unit-1,price,price*1.001,price*.999,price,100.,100.*price,10,50.,50.*price)
                    for t in range(start,end+1,unit)]
            self.last_candle_fetch_meta[(pair,interval)]={"raw_valid_count":len(out),"contiguous_count":len(out),"gap_truncated":False}
            return out
        def fetch_book_ticker(self,symbol):
            pair=self.resolve_symbol(symbol);p=by_symbol[pair.removesuffix("USDT")].price
            return {"symbol":pair,"best_bid":p*.99975,"best_ask":p*1.00025,"event_time_ms":int(datetime.now(timezone.utc).timestamp()*1000)}
        def fetch_funding_rate_history(self,*args,**kw): return []
    monkeypatch.setattr(service,"BinanceClient",Native)
    monkeypatch.setattr(service,"TelegramClient",lambda *a,**k:TelegramClient(*a,min_interval_per_chat_sec=0,min_interval_global_sec=0,**k))
    sent=[]
    class Response:
        status_code=200
        def json(self):return {"ok":True,"result":{"message_id":123}}
        def raise_for_status(self):pass
    monkeypatch.setattr(requests,"post",lambda url,**kw:sent.append(kw["json"]["text"]) or Response())
    first=service.run_scan_once(settings)
    assert first["rows"]==90 and first["research_status"]=="AVAILABLE"
    clocks=list(history.iter_clocks())
    assert len(clocks)==26
    cid=clocks[-1]["clock_id"]
    context=next(history.iter_decisions(clock_id=cid,stage="research_context"))["decisions"]
    assert context["calibration_sha256"]==load_frozen_calibration().checksum
    assert context["history_clocks"]==20
    records=next(history.iter_decisions(clock_id=cid,stage="research"))["decisions"]
    target=next(r for r in records if r["symbol"]=="C40")
    assert target["research"]["LONG"]["state"]=="CONFIRMED"
    assert target["research"]["LONG"]["trade_eligible"] is False
    assert next(history.iter_decisions(clock_id=cid,stage="p1"))["decisions"],"P1 was not mocked"
    assert any("C40" in msg and "CONFIRMED" in msg for msg in sent)
    native=next(history.iter_decisions(clock_id=cid,stage="native_outcomes"))["decisions"]
    assert native["source_integrity_policy"]=="STRICT_RAW_UNIQUENESS_BOUNDS_V1"
    assert native["attempted_count"]>0
    before=len(sent);fetch_clock[0]=datetime.now(timezone.utc)
    second=service.run_scan_once(settings)
    assert len(sent)==before and not second["research_notifications"]
    assert len(list(history.iter_clocks()))==27
