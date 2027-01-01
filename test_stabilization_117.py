import json
from datetime import datetime, timezone, timedelta
from pathlib import Path
from types import SimpleNamespace
import subprocess

import pytest

from screener import service
from screener.coinalyze import CoinalyzeTimeoutError, ScrapeResult, parse_table
from screener.config import DEFAULT_P1_CONFIG, Settings
from screener.metrics import analyze_universe
from screener.models import MarketRow
from screener.storage import Store
from screener.observation import read_candidate_day
from screener.merge_state import merge_state
from screener.dynamics import build_dynamics


def _scrape(stamp, f=None, s=None, symbol="FILUSDT_PERP.A"):
    from test_notification_lifecycle import _market
    row = _market(symbol, symbol)
    row.futures_imbalance_4h, row.spot_imbalance_4h = f, s
    return ScrapeResult(
        rows=[row],
        fetched_at=stamp, contract_type="PERPETUAL", pages_loaded=1, headers_found=[],
        missing_columns=[], source_url="https://coinalyze.net/",
    )


def _settings(tmp_path):
    p1 = {key: value.copy() for key, value in DEFAULT_P1_CONFIG.items()}
    p1["scanner"].update(record_universe_candles_1h=False, fetch_15m_context=False,
                         market_context_max_candidates=0)
    return Settings(
        coinalyze_url="https://coinalyze.net/", coinalyze_p_sid="", coinalyze_chat_sid="",
        coinalyze_max_pages=20, coinalyze_headless=True, coinalyze_timeout_ms=30_000,
        binance_base_url="https://fapi.binance.com", binance_http_proxy="",
        binance_vpn_enabled=False, binance_kline_limit=300,
        binance_request_interval_sec=0.0, binance_fetch_orderbook=False,
        binance_orderbook_limit=100, execution_notional_usd=0.0,
        telegram_bot_token="test-token", telegram_chat_ids=["chat-1"],
        data_dir=tmp_path, log_level="INFO", dry_run=False, p1=p1,
    )


@pytest.mark.parametrize("f,s", [(None, None), (None, 1.0), (1.0, None)])
def test_systemic_flow_outage_preserves_whole_scrape_and_retries_once(tmp_path, monkeypatch, f, s):
    stamp = datetime.now(timezone.utc)
    first, second = _scrape(stamp, f, s), _scrape(stamp+timedelta(seconds=30), 2, 3, symbol="FRESH")
    calls = []
    def fetch(**kwargs):
        calls.append(kwargs)
        return first if len(calls) == 1 else second
    monkeypatch.setattr(service, "fetch_table", fetch)
    result, health = service._fetch_with_flow_recovery(_settings(tmp_path))
    assert result is second and result.rows[0].symbol == "FRESH"
    assert health["status"] == "RECOVERED_FLOW"
    assert len(health["attempts"]) == len(calls) == 2
    assert calls[1]["page_attempts"] == 1 and calls[1]["timeout_ms"] == 15000


def test_retry_failure_preserves_first_complete_nonflow_data(tmp_path, monkeypatch):
    stamp = datetime.now(timezone.utc)
    first = _scrape(stamp)
    calls = []
    def fetch(**kwargs):
        calls.append(kwargs)
        if len(calls) == 2:
            raise CoinalyzeTimeoutError("secret_should_not_be_persisted")
        return first
    monkeypatch.setattr(service, "fetch_table", fetch)
    result, health = service._fetch_with_flow_recovery(_settings(tmp_path))
    assert result is first and result.rows[0].oi_usd == 100_000_000
    assert health["status"] == "DEGRADED_FLOW"
    assert health["retry_error_type"] == "CoinalyzeTimeoutError"
    assert "secret_should_not_be_persisted" not in repr(health)


def test_partial_individual_flow_gaps_do_not_force_retry(tmp_path, monkeypatch):
    stamp = datetime.now(timezone.utc)
    first = _scrape(stamp, 0.0, 0.0)
    first.rows.append(MarketRow(symbol="NOFLOW", name="NOFLOW"))
    calls = []
    monkeypatch.setattr(service, "fetch_table", lambda **kwargs: calls.append(kwargs) or first)
    result, health = service._fetch_with_flow_recovery(_settings(tmp_path))
    assert len(calls) == 1 and result is first and health["status"] == "OK"


def test_flow_parser_distinguishes_absent_and_unparseable_cells():
    html = """<table><thead><tr><th>Coin</th><th>Price</th><th>Futures imbalance 4h</th></tr></thead>
    <tbody><tr data-coin='X'><td>X</td><td>0.01</td><td>--unknown--</td></tr></tbody></table>"""
    rows, headers, missing, required = parse_table(html)
    assert rows[0].raw["flow_cells"] == {"futures_imbalance_4h": "UNPARSEABLE", "spot_imbalance_4h": "MISSING_COLUMN"}
    assert rows[0].futures_imbalance_4h is None and rows[0].spot_imbalance_4h is None


@pytest.mark.parametrize("recovery_flow,changed", [(1,False),(2,True)])
def test_degraded_poll_retains_telemetry_and_active_checks_without_advancing(tmp_path, monkeypatch, recovery_flow, changed):
    from test_notification_lifecycle import _activate_short, _enriched, FakeTelegram, _recipient_key
    now = datetime.now(timezone.utc)
    settings = _settings(tmp_path)
    store = Store(tmp_path)
    _activate_short(store, _enriched()[0])
    prior = _scrape(now-timedelta(hours=5), 1, 1)
    store.add_snapshot(prior.fetched_at, prior.contract_type, prior.rows)
    store.record_poll(prior.contract_type, prior.rows, polled_at=prior.fetched_at)
    before_poll = store.poll_state_path.read_bytes()
    before_snapshot = store.snapshots_path.read_bytes()
    degraded = _scrape(now)
    monkeypatch.setattr(service, "fetch_table", lambda **kwargs: degraded)
    hour_open = int(now.timestamp()*1000) // 3_600_000 * 3_600_000 - 3_600_000
    technical = {"binance_symbol":"FILUSDT",
                 "last_closed_1h":{"open_time_ms":hour_open,"close_time_ms":hour_open+3599999,
                                   "open":0.766,"high":0.767,"low":0.7655,"close":0.766}}
    monkeypatch.setattr(service, "_technical_for_symbol", lambda *args, **kwargs: dict(technical))
    from screener.models import Candle
    def active_history(_client, pair):
        assert pair == "FILUSDT"
        closed = technical["last_closed_1h"]
        return dict(technical), [Candle(
            closed["open_time_ms"], closed["close_time_ms"], closed["open"],
            closed["high"], closed["low"], closed["close"], 1., 1., 1)]
    monkeypatch.setattr(service, "_fetch_active_pair_history", active_history)
    settings.research_enabled = False
    settings.research_native_enabled = False
    progress = []
    monkeypatch.setattr(service, "_record_signal_progress", lambda *args, **kwargs: progress.append(1) or 0)
    monkeypatch.setattr(service, "_archive_universe_candles_1h", lambda *args, **kwargs: 0)
    FakeTelegram.sent = []
    monkeypatch.setattr(service, "TelegramClient", FakeTelegram)
    first = service.run_scan_once(settings)
    assert first["status"] == "COINALYZE_FLOW_DEGRADED"
    assert first["snapshot_saved"] is False and first["poll_state_updated"] is False
    assert store.poll_state_path.read_bytes() == before_poll
    assert store.snapshots_path.read_bytes() == before_snapshot
    assert first["active_maintenance"]["cancellations_checked"] == 1
    assert progress and len(FakeTelegram.sent) == 1
    assert [n["type"] for n in first["notifications"]] == ["cancellation"]
    assert Store(tmp_path).active_notification_states(recipient_keys=[_recipient_key()]) == []
    record = read_candidate_day(store.candidate_observations_dir, now.strftime("%Y-%m-%d"))[0]
    assert record["source_health"]["status"] == "DEGRADED_FLOW"
    assert record["symbols"][0]["market"]["price"] == 0.765
    assert record["symbols"][0]["market"]["oi_usd"] == 100_000_000
    assert record["symbols"][0]["market"]["futures_imbalance_4h"] is None
    assert any(s["unknown"] for s in record["symbols"][0]["scenarios"])
    normal = _scrape(now+timedelta(seconds=10), recovery_flow, 1)
    monkeypatch.setattr(service, "fetch_table", lambda **kwargs: normal)
    second=service.run_scan_once(settings)
    assert second["status"] == "OK" and second["source_health"]["status"] == "RECOVERED_FLOW"
    assert second["snapshot_saved"] is changed and second["poll_state_updated"] is changed
    assert len(FakeTelegram.sent) == 1


def test_price_count_tracks_numeric_price_separately_from_change():
    rows = [MarketRow(symbol="A", name="A", price=10, chg24_pct=None),
            MarketRow(symbol="B", name="B", price=None, chg24_pct=1),
            MarketRow(symbol="C", name="C", price=0, chg24_pct=-1)]
    _, stats = analyze_universe(rows, {})
    assert (stats.price_count, stats.price_change_count, stats.price_positive_count,
            stats.price_negative_count) == (1, 2, 1, 1)


def _record(stamp, *, phase="BASE", price=1):
    return dict(record_type="candidate_observation", schema_version=1,
                fetched_at=stamp.isoformat(), contract_type="PERPETUAL", row_count=1,
                watch_symbol_count=1, universe_coverage="FULL", diagnostics_phase=phase,
                symbols=[dict(symbol="X", market={"price":price}, derived={"quality_flags":[]})])


def test_current_hour_overlap_reconciles_idempotently(tmp_path):
    runner, target = tmp_path/"runner", tmp_path/"target"
    src, dst = Store(runner), Store(target)
    stamp = datetime(2026,12,28,12,0,tzinfo=timezone.utc)
    base = _record(stamp)
    post = _record(stamp,phase="POST_NOTIFICATION")
    post["symbols"][0]["market_dynamics"] = {"x":2}
    src.record_candidate_observation(base)
    dst.record_candidate_observation(post)
    dst.record_candidate_observation(_record(stamp+timedelta(hours=1)))
    # Independent runners can have BASE versus POST for the same identity.
    assert len(read_candidate_day(dst.candidate_observations_dir,"2026-12-28")) == 2
    assert read_candidate_day(dst.candidate_observations_dir,"2026-12-28")[0]["diagnostics_phase"] == "POST_NOTIFICATION"
    for _ in range(2):
        merge_state(runner, target, isolate_analytics=True)
        assert sorted(p.name for p in dst.candidate_observations_dir.glob("*.jsonl")) == [
            "2026-12-28-12.jsonl", "2026-12-28-13.jsonl"]
        records=read_candidate_day(dst.candidate_observations_dir,"2026-12-28")
        assert len(records)==2 and records[0]["diagnostics_phase"]=="POST_NOTIFICATION"
    result=build_dynamics(dst.candidate_observations_dir,stamp+timedelta(minutes=30),
                          "PERPETUAL",[{"symbol":"X","price":3}],{"X"})
    assert result["X"]["changes"]["price:15m"]["value"]==2


def test_partition_cap_never_truncates_or_deletes_existing_state(tmp_path, monkeypatch):
    import screener.storage as storage
    store=Store(tmp_path)
    now=datetime.now(timezone.utc)
    path=store.record_candidate_observation(_record(now))
    original=path.read_bytes()
    store.notifications_path.write_bytes(b'preserve exact core bytes\n')
    monkeypatch.setattr(storage,"MAX_CANDIDATE_BYTES",len(original)+5)
    with pytest.raises(ValueError,match="partition exceeds"):
        store.record_candidate_observation(_record(now+timedelta(seconds=1)))
    assert path.read_bytes()==original
    assert store.notifications_path.read_bytes()==b'preserve exact core bytes\n'


def test_git_preflight_checks_staged_size_without_touching_state(tmp_path, monkeypatch):
    from screener import state_preflight
    calls=[]
    def mock_output(args):
        calls.append(args)
        return b"data/candidate_observations/big.jsonl\0" if args[1]=="diff" else b"101"
    monkeypatch.setattr(state_preflight.subprocess,"check_output",mock_output)
    monkeypatch.setattr(state_preflight,"MAX_GITHUB_BLOB",100)
    assert state_preflight.check()==1
    assert [a[1] for a in calls]==["diff","cat-file"]


def test_unavailable_rank_is_unknown_and_never_admits_a_signal():
    from screener.scenarios import evaluate_scenarios
    row = _scrape(datetime.now(timezone.utc), 5, 5).rows[0]
    enriched, stats = analyze_universe([row], DEFAULT_P1_CONFIG)
    assert stats.f_rank_available is False and stats.s_rank_available is False
    results=evaluate_scenarios(enriched[0],stats,DEFAULT_P1_CONFIG)
    checks={c.name:c.passed for r in results for c in r.checks}
    assert checks["F/S positive; at least one strong"] is None
    assert checks["Strong positive Spot"] is None
    assert checks["Strong negative Spot"] is False
    assert not any(r.status.startswith("CONFIRMED_SIGNAL") for r in results)


def test_degraded_retryable_cancellation_remains_active_and_retries_once(tmp_path, monkeypatch):
    from test_notification_lifecycle import _activate_short, _enriched, FakeTelegram, _recipient_key
    now=datetime.now(timezone.utc)
    settings=_settings(tmp_path)
    store=Store(tmp_path)
    _activate_short(store, _enriched()[0])
    degraded=_scrape(now)
    monkeypatch.setattr(service,"fetch_table",lambda **kwargs:degraded)
    hour_open=int(now.timestamp()*1000)//3600000*3600000-3600000
    tech={"binance_symbol":"FILUSDT","last_closed_1h":{"open_time_ms":hour_open,
          "close_time_ms":hour_open+3599999,"open":0.766,"high":0.767,"low":0.7655,"close":0.766}}
    monkeypatch.setattr(service,"_technical_for_symbol",lambda *a,**kw:dict(tech))
    from screener.models import Candle
    def active_history(_client, pair):
        assert pair == "FILUSDT"
        closed = tech["last_closed_1h"]
        return dict(tech), [Candle(
            closed["open_time_ms"], closed["close_time_ms"], closed["open"],
            closed["high"], closed["low"], closed["close"], 1., 1., 1)]
    monkeypatch.setattr(service, "_fetch_active_pair_history", active_history)
    settings.research_enabled = False
    settings.research_native_enabled = False
    monkeypatch.setattr(service,"_record_signal_progress",lambda *a,**kw:0)
    class TransientTelegram(FakeTelegram):
        calls=0
        def send(self,message,chat_ids=None):
            type(self).calls+=1
            if type(self).calls==1:
                return [{"chat_id":(chat_ids or self.chat_ids)[0],"sent":False,
                         "delivery_unknown":False,"permanent_failure":False,"error":"429"}]
            return super().send(message,chat_ids)
        def send_prepared(self, prepare, chat_ids=None):
            import hashlib
            recipient=(chat_ids or self.chat_ids)[0]
            prepared=prepare(recipient,1)
            if prepared.text is None:
                return [{"chat_id":recipient,"sent":False,"suppressed":True,"reason":prepared.reason}]
            result=self.send(prepared.text,chat_ids)[0]
            result["post_attempts"]=[{"attempt":1,"post_started_at_ms":int(datetime.now(timezone.utc).timestamp()*1000),
                "payload_sha256":hashlib.sha256(prepared.text.encode()).hexdigest(),"decision_id":prepared.decision_id,
                "outcome":"SENT" if result.get("sent") else "RATE_LIMIT_NOT_DELIVERED"}]
            return [result]
    monkeypatch.setattr(service,"TelegramClient",TransientTelegram)
    first=service.run_scan_once(settings)
    assert first["retryable_delivery_failures"] is True
    assert first["active_maintenance"]["status"]=="PARTIAL"
    assert Store(tmp_path).active_notification_states(recipient_keys=[_recipient_key()])
    degraded.fetched_at+=timedelta(seconds=10)
    second=service.run_scan_once(settings)
    assert second["retryable_delivery_failures"] is False
    assert len(second["notifications"])==1 and second["notifications"][0]["type"]=="cancellation"
    assert Store(tmp_path).active_notification_states(recipient_keys=[_recipient_key()])==[]
    degraded.fetched_at+=timedelta(seconds=10)
    third=service.run_scan_once(settings)
    assert not third["notifications"] and TransientTelegram.calls==2
