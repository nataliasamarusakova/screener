from types import SimpleNamespace
from datetime import timedelta

import pytest

from screener.metrics import analyze_universe
from screener.models import Check, ScenarioResult, MarketRow
from screener.service import _collect_notifications


class FakeStore:
    def __init__(self):
        self.exists_calls = []
        self.due_calls = []

    def notification_exists(self, key):
        self.exists_calls.append(key)
        return True

    def notification_due(self, key, cooldown):
        self.due_calls.append((key, cooldown))
        return True



def test_waiting_and_observation_scenarios_are_not_delivered():
    market = MarketRow(
        symbol="ETHUSDT_PERP", name="Ethereum", price=2000, chg24_pct=2,
        market_cap_usd=1_000_000_000, volume24_usd=200_000_000, oi_usd=100_000_000,
        oi_chg24_pct=1, oi_chg24_usd=1_000_000, oi_chg4h_pct=2, oi_chg4h_usd=3_000_000,
        fr_avg_pct=0.001, fr_oiw_pct=0.002, pfr_oiw_pct=0.003,
        liq_total24_usd=100_000, liq_long24_usd=50_000, liq_short24_usd=50_000,
        ls_ratio_1d=1.2, futures_imbalance_4h=10, spot_imbalance_4h=10,
    )
    enriched, _ = analyze_universe([market], {"thresholds": {}})
    settings = SimpleNamespace(telegram_bot_token="", telegram_chat_ids=[])
    store = FakeStore()
    for status in ("OBSERVATION", "WAIT_BOUNCE", "PREPARATION", "TRIGGER", "NOT_MET"):
        result = ScenarioResult(
            symbol=market.symbol, name=market.name, scenario="LONG A", direction="LONG",
            checks=[Check("complete", True, "yes", "yes")], quality_flags=[], status=status,
        )
        assert _collect_notifications([result], enriched, settings, store, True, False) == []


def test_short_d_is_context_only_and_cannot_become_an_entry_notification():
    from datetime import datetime, timezone
    from screener.service import _has_required_confirmation

    market = MarketRow(
        symbol="BTCUSDT_PERP", name="Bitcoin", price=100.0,
        volume24_usd=100_000_000, oi_usd=50_000_000,
        oi_vol_ratio=0.5, vol_mktcap_ratio=0.5,
        oi_chg24_pct=-2.0, oi_chg24_usd=-2_000_000,
        oi_chg4h_pct=-0.5, oi_chg4h_usd=-500_000,
        futures_imbalance_4h=-5.0, spot_imbalance_4h=-6.0,
        liq_total24_usd=1_000_000, liq_long24_usd=900_000, liq_short24_usd=100_000,
    )
    enriched, _ = analyze_universe([market], {"thresholds": {}})
    close_ms = (int(datetime.now(timezone.utc).timestamp() * 1000) // 3_600_000) * 3_600_000 - 1
    open_ms = close_ms - 3_599_999
    result = ScenarioResult(
        symbol=market.symbol, name=market.name, scenario="SHORT D — Long Liquidation Pressure",
        direction="SHORT", checks=[Check("context", True, "present", "diagnostic")],
        quality_flags=[], status="CONFIRMED_SIGNAL",
        technical={
            "binance_symbol": "BTCUSDT",
            "last_closed_1h": {
                "open_time_ms": open_ms,
                "close_time_ms": close_ms,
                "open": 100.0, "close": 99.0,
            },
            "weak_bounce_rejection": {
                "confirmed": True,
                "resistance": 101.0,
                "rejection_open_time_ms": open_ms,
            },
        },
    )

    assert _has_required_confirmation(result, enriched[0]) is False


def test_telegram_header_uses_direction_emoji_and_full_contract_ticker_for_short():
    from screener.telegram import format_alert

    market = MarketRow(symbol="INITUSDT_PERP.A", name="Initia Token", price=1.0, chg24_pct=-1.0)
    enriched, _ = analyze_universe([market], {"thresholds": {}})
    result = ScenarioResult(
        symbol=market.symbol, name=market.name, scenario="SHORT D — Long Liquidation Cascade",
        direction="SHORT", checks=[Check("cascade", True, "yes", "rule")],
        quality_flags=[], status="CONFIRMED_SIGNAL",
        technical={
            "binance_symbol": "INITUSDT",
            "weak_bounce_rejection": {"confirmed": True, "resistance": 1.02, "rejection_open_time_ms": 1_790_000_000_000},
        },
    )
    message = format_alert(result, enriched[0], result.technical)
    control, first, second = message.splitlines()[:3]
    assert control == "<b>КОНТРОЛЬНЫЙ СЦЕНАРИЙ P1 • историческая прибыльность не доказана</b>"
    assert first == "🔴 <b>SHORT</b> · Initia Token (<code>INITUSDT</code>)"
    assert second == "<b>SHORT D · CONFIRMED · P1 1/1</b>"
    assert "Initia Token" in first and "<code>INITUSDT</code>" in first


def test_telegram_header_uses_direction_emoji_and_full_contract_ticker_for_long():
    from screener.telegram import format_alert

    market = MarketRow(symbol="PARTIUSDT_PERP.A", name="Particle Network", price=0.5, chg24_pct=2.0)
    enriched, _ = analyze_universe([market], {"thresholds": {}})
    result = ScenarioResult(
        symbol=market.symbol, name=market.name, scenario="LONG A — Trend Continuation",
        direction="LONG", checks=[Check("flow", True, "yes", "rule")],
        quality_flags=[], status="CONFIRMED_SIGNAL",
        technical={
            "binance_symbol": "PARTIUSDT",
            "trend_retest_long": {"confirmed": True, "level": 0.48, "retest_open_time_ms": 1_790_000_000_000},
        },
    )
    message = format_alert(result, enriched[0], result.technical)
    control, first, second = message.splitlines()[:3]
    assert control == "<b>КОНТРОЛЬНЫЙ СЦЕНАРИЙ P1 • историческая прибыльность не доказана</b>"
    assert first == "🟢 <b>LONG</b> · Particle Network (<code>PARTIUSDT</code>)"
    assert second == "<b>LONG A · CONFIRMED · P1 1/1</b>"


def test_contract_ticker_keeps_quote_asset_and_removes_only_market_suffix():
    from screener.telegram import _contract_symbol

    assert _contract_symbol("INITUSDT_PERP.A") == "INITUSDT"
    assert _contract_symbol("PARTIUSDT_PERP") == "PARTIUSDT"
    assert _contract_symbol("BTCUSDT") == "BTCUSDT"
    assert _contract_symbol("FOO-USDT-SWAP") == "FOO-USDT"


def test_telegram_alert_is_compact_and_has_no_repeated_disclaimer():
    from screener.telegram import format_alert

    market = MarketRow(symbol="BTCUSDT_PERP", name="Bitcoin", price=70000, chg24_pct=1)
    enriched, _ = analyze_universe([market], {"thresholds": {}})
    result = ScenarioResult(
        symbol=market.symbol, name=market.name, scenario="LONG A — Trend Continuation",
        direction="LONG", checks=[Check("condition", True, "yes", "rule")],
        quality_flags=[], status="CONFIRMED_SIGNAL",
        technical={
            "binance_symbol": "BTCUSDT",
            "trend_retest_long": {"confirmed": True, "level": 69_000.0, "retest_open_time_ms": 1_790_000_000_000},
        },
    )
    message = format_alert(result, enriched[0], result.technical)
    assert len(message) <= 3900
    assert "P1 не проходили backtest" not in message
    assert "команда на вход" not in message


def test_scan_pipeline_dry_run_and_unchanged_snapshot_suppression(tmp_path, monkeypatch):
    from datetime import datetime, timezone

    import screener.service as service
    from screener.coinalyze import ScrapeResult
    from screener.config import Settings
    from screener.storage import Store

    markets = []
    for index in range(20):
        flow = 50.0 if index == 0 else 0.5
        markets.append(MarketRow(
            symbol=f"ALT{index}USDT_PERP.A", name=f"ALT{index}", price=1.0 + index,
            chg24_pct=2.0, market_cap_usd=1_000_000_000, volume24_usd=100_000_000,
            oi_usd=100_000_000, oi_chg24_pct=1.0, oi_chg24_usd=1_000_000,
            oi_chg4h_pct=2.0, oi_chg4h_usd=3_000_000, oi_vol_ratio=1.0,
            oi_mktcap_ratio=0.1, vol_mktcap_ratio=0.1, fr_avg_pct=0.01,
            pfr_avg_pct=0.01, fr_oiw_pct=0.01, pfr_oiw_pct=0.01,
            liq_total24_usd=100_000, liq_long24_usd=50_000, liq_short24_usd=50_000,
            ls_ratio_1h=1.2, ls_ratio_1d=1.2,
            futures_imbalance_4h=flow, spot_imbalance_4h=flow,
        ))

    from screener.config import DEFAULT_P1_CONFIG
    p1 = {section: values.copy() for section, values in DEFAULT_P1_CONFIG.items()}
    settings = Settings(
        coinalyze_url="https://coinalyze.net/", coinalyze_p_sid="", coinalyze_chat_sid="",
        coinalyze_max_pages=20, coinalyze_headless=True, coinalyze_timeout_ms=30_000,
        binance_base_url="https://fapi.binance.com", binance_http_proxy="",
        binance_vpn_enabled=False, binance_kline_limit=300,
        binance_request_interval_sec=0.0, binance_fetch_orderbook=False,
        binance_orderbook_limit=100, execution_notional_usd=0.0,
        telegram_bot_token="", telegram_chat_ids=[],
        data_dir=tmp_path / "data",
        log_level="INFO", dry_run=True, p1=p1,
    )
    # This P1 pipeline regression does not exercise the separate research
    # delivery/native archive. Isolate that clock-dependent path explicitly.
    settings.research_enabled = False
    settings.research_native_enabled = False
    settings.research_telegram_enabled = False
    fixed_time = datetime.now(timezone.utc)
    scraped = ScrapeResult(
        rows=markets, fetched_at=fixed_time, contract_type="PERPETUAL", pages_loaded=1,
        headers_found=[], missing_columns=[], source_url=settings.coinalyze_url,
    )
    monkeypatch.setattr(service, "fetch_table", lambda **_kwargs: scraped)
    monkeypatch.setattr(service, "_archive_universe_candles_1h", lambda *_args, **_kwargs: 0)
    monkeypatch.setattr(service, "_technical_for_symbol", lambda *_args: {
        "binance_symbol": "ALT0USDT",
        "trend_retest_long": {"confirmed": True, "level": 1.0, "retest_open_time_ms": 1_790_000_000_000, "reason": "test fixture: closed 1H retest"},
        "higher_low": {"confirmed": False, "reason": "not applicable"},
        "weak_bounce_rejection": {"confirmed": False},
        "execution_cost_assumptions": {
            "maker_fee_bps_per_side": 2.0,
            "taker_fee_bps_per_side": 5.0,
            "entry_execution_type": "TAKER",
            "exit_execution_type": "TAKER",
            "shadow_notional_usd": 1_000.0,
            "execution_type_status": "ASSUMED",
        },
    })
    # P0 on-demand context providers are isolated in this workflow test;
    # unit tests below exercise their request/parse contracts separately.
    monkeypatch.setattr(service.BinanceClient, "fetch_open_interest_history", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(service.BinanceClient, "fetch_funding_rate_history", lambda *_args, **_kwargs: [])

    class _NoSpot:
        def __init__(self, *_args, **_kwargs):
            pass

        def resolve_symbol(self, *_args, **_kwargs):
            return None

    monkeypatch.setattr(service, "SpotMarketClient", _NoSpot)

    first = service.run_scan_once(settings, dry_run=True)
    assert first["status"] == "OK"
    assert first["rows"] == 20
    assert first["snapshot_saved"] is False
    assert first["notifications"] == []
    assert not any(item.status in {"OBSERVATION", "WAIT_BOUNCE", "PREPARATION", "TRIGGER"} for item in first["results"])
    assert "output_paths" not in first
    assert not (tmp_path / "reports").exists()
    # A dry run must not even create empty persistent files/directories.
    assert not settings.data_dir.exists()

    scraped.fetched_at = fixed_time + timedelta(minutes=30)
    second = service.run_scan_once(settings, dry_run=True)
    assert second["no_new_coinalyze_data"] is False
    assert second["snapshot_saved"] is False
    assert second["notifications"] == []
    assert not settings.data_dir.exists()

    scraped.fetched_at = fixed_time + timedelta(hours=4)
    third = service.run_scan_once(settings, dry_run=True)
    assert third["no_new_coinalyze_data"] is False
    assert third["snapshot_saved"] is False
    assert not settings.data_dir.exists()

    markets[0].price += 0.01
    fourth = service.run_scan_once(settings, dry_run=True)
    assert fourth["no_new_coinalyze_data"] is False
    assert fourth["snapshot_saved"] is False
    assert not settings.data_dir.exists()

    # The last-poll marker is committed only by a successful live scan with
    # delivery configured; it is not mutated by the four preceding dry-runs.
    settings.telegram_bot_token = "test-token"
    settings.telegram_chat_ids = ["12345"]
    scraped.fetched_at = fixed_time + timedelta(hours=4, minutes=5)
    live = service.run_scan_once(settings, dry_run=False)
    assert live["status"] == "OK"
    assert live["snapshot_saved"] is True
    assert (settings.data_dir / "poll_state.json").exists()
    assert (settings.data_dir / "snapshots.jsonl").exists()
    assert (settings.data_dir / "market_rows.jsonl").exists()

    scraped.fetched_at = fixed_time + timedelta(hours=4, minutes=10)
    repeated = service.run_scan_once(settings, dry_run=False)
    assert repeated["no_new_coinalyze_data"] is True
    assert "new position openings blocked" not in repeated["alert_guard"]
    assert any("fresh 1H Binance confirmations remain eligible" in warning for warning in repeated["stats"].warnings)

    # A later scan that fails during analysis must not advance the marker; the
    # same changed table must be retried by the next successful live run.
    import pytest
    import screener.service as service_module

    saved_poll_state = (settings.data_dir / "poll_state.json").read_text(encoding="utf-8")
    markets[0].price += 0.02
    scraped.fetched_at = fixed_time + timedelta(hours=4, minutes=15)
    real_analyze = service_module.analyze_universe
    monkeypatch.setattr(service_module, "analyze_universe", lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("analysis failed")))
    with pytest.raises(RuntimeError, match="analysis failed"):
        service.run_scan_once(settings, dry_run=False)
    assert (settings.data_dir / "poll_state.json").read_text(encoding="utf-8") == saved_poll_state

    monkeypatch.setattr(service_module, "analyze_universe", real_analyze)
    retry = service.run_scan_once(settings, dry_run=False)
    assert retry["status"] == "OK"
    assert retry["no_new_coinalyze_data"] is False
    assert retry["poll_state_updated"] is True

    # A new signal that hits an exhausted 429 must remain eligible for retry:
    # the exact same Coinalyze poll is reprocessed on the next run.
    retryable_delivery = [{
        "type": "confirmed_signal", "sent": False,
        "delivery": {
            "sent": False, "delivery_unknown": False,
            "permanent_failure": False, "error": "Telegram rate limit",
        },
    }]
    saved_poll_state = (settings.data_dir / "poll_state.json").read_text(encoding="utf-8")
    markets[0].price += 0.03
    scraped.fetched_at = fixed_time + timedelta(hours=4, minutes=20)
    monkeypatch.setattr(service_module, "_collect_notifications", lambda *_args, **_kwargs: retryable_delivery)
    rate_limited = service.run_scan_once(settings, dry_run=False)
    assert rate_limited["retryable_delivery_failures"] is True
    assert rate_limited["poll_state_updated"] is False
    assert (settings.data_dir / "poll_state.json").read_text(encoding="utf-8") == saved_poll_state

    # Once the next attempt completes without a retryable delivery failure, the marker advances.
    monkeypatch.setattr(service_module, "_collect_notifications", lambda *_args, **_kwargs: [])
    redelivered = service.run_scan_once(settings, dry_run=False)
    assert redelivered["no_new_coinalyze_data"] is False
    assert redelivered["poll_state_updated"] is True

    # A global missing-column diagnostic must not block unrelated scenarios
    # or durable history. The affected scenario's own missing value is UNKNOWN.
    markets[0].price += 0.04
    scraped.fetched_at = fixed_time + timedelta(hours=8)
    scraped.missing_required_columns = ["oi_usd"]
    incomplete = service.run_scan_once(settings, dry_run=True)
    assert incomplete["snapshot_saved"] is False  # dry-run remains read-only
    assert any("P1 diagnostic fields are missing" in warning for warning in incomplete["stats"].warnings)
    assert len(Store(settings.data_dir).recent_symbol_history("ALT0USDT_PERP.A", limit=10)) == 1


def test_price_oi_snapshot_classification_marks_overlapping_windows_preliminary(tmp_path):
    from datetime import datetime, timedelta, timezone
    from screener.service import _snapshot_deltas
    from screener.storage import Store

    first_time = datetime.now(timezone.utc) - timedelta(hours=3)
    second_time = first_time + timedelta(hours=3)
    first = MarketRow(
        symbol="BTCUSDT_PERP", name="Bitcoin", price=100, oi_usd=100_000_000,
        futures_imbalance_4h=1, spot_imbalance_4h=2, fr_oiw_pct=0.001,
    )
    second = MarketRow(
        symbol="BTCUSDT_PERP", name="Bitcoin", price=101, oi_usd=102_000_000,
        futures_imbalance_4h=2, spot_imbalance_4h=3, fr_oiw_pct=0.002,
    )
    store = Store(tmp_path / "history-data")
    store.add_snapshot(first_time, "PERPETUAL", [first])
    store.add_snapshot(second_time, "PERPETUAL", [second])
    enriched, _ = analyze_universe([second], {"thresholds": {}})
    delta = _snapshot_deltas(store, enriched, second_time)["BTCUSDT_PERP"]
    assert delta["price_change_pct"] > 0
    assert delta["oi_change_pct"] > 0
    assert delta["price_x_oi_classification"].startswith("preliminary_overlapping_windows:")


def test_telegram_alert_shows_market_data_and_minimal_graph_context():
    from screener.telegram import format_alert

    market = MarketRow(
        symbol="GRASSUSDT_PERP.A", name="GRASS", price=1.0, chg24_pct=4.92,
        oi_usd=80_000_000, oi_chg24_pct=5.21, oi_chg24_usd=3_000_000,
        oi_chg4h_pct=1.50, oi_chg4h_usd=900_000,
        fr_oiw_pct=0.0096, pfr_oiw_pct=-0.0049, ls_ratio_1d=1.08,
        futures_imbalance_4h=7.6293, spot_imbalance_4h=4.2696,
        btc_corr7d=0.88, liq_long24_usd=50_000, liq_short24_usd=50_000,
        liq_total24_usd=100_000,
    )
    enriched, _ = analyze_universe([market], {"thresholds": {}})
    result = ScenarioResult(
        symbol=market.symbol, name=market.name, scenario="LONG A — Trend Continuation",
        direction="LONG", checks=[Check(f"C{i}", True, "ok", "rule") for i in range(6)],
        quality_flags=[], status="CONFIRMED_SIGNAL_WITH_WARNING",
        technical={
            "binance_symbol": "GRASSUSDT",
            "context_4h": {"ema20": 1.0, "ema50": 1.1, "last_close": 1.02, "last_confirmed_support": 0.98},
            "trend_retest_long": {"confirmed": True, "level": 0.98, "retest_open_time_ms": 1_790_000_000_000},
        },
    )
    message = format_alert(result, enriched[0], result.technical)
    assert "GRASS (<code>GRASSUSDT</code>)" in message
    assert "LONG A · CONFIRMED · P1 6/6 · WARNING" in message
    assert "Buy F/S: <code>53,81%</code> / <code>52,13%</code>" in message
    assert "Flow Gap (S−F): <code>-3,3597</code>" in message
    assert "OI 4H: <code>+1,50%</code> / <code>+$900,0k</code>" in message
    assert "OI 24H: <code>+5,21%</code> / <code>+$3,0m</code>" in message
    assert "FR / PFR / Δ:" in message
    assert "BTC Corr. 7D: <code>+0,88</code>" in message
    assert "Trigger candle:" in message and "Invalidation:" in message
    assert "PFR OI_W меняет знак" in message
    assert "15m" not in message


def test_funding_sign_reversal_is_warning_only_after_chart_confirmation(tmp_path):
    from screener.telegram import format_alert
    from screener.scenarios import evaluate_scenarios
    from copy import deepcopy
    from screener.config import DEFAULT_P1_CONFIG

    config = deepcopy(DEFAULT_P1_CONFIG)
    config["thresholds"]["strong_flow_min_rows"] = 1  # Isolate alert formatting from the universe-size guard.
    market = MarketRow(
        symbol="GRASSUSDT_PERP.A", name="GRASS", price=1.0, chg24_pct=5.09,
        market_cap_usd=1_000_000_000, volume24_usd=200_000_000, oi_usd=100_000_000,
        oi_chg24_pct=5.21, oi_chg24_usd=5_000_000,
        oi_chg4h_pct=1.67, oi_chg4h_usd=901_200,
        oi_vol_ratio=0.5, oi_mktcap_ratio=0.1, vol_mktcap_ratio=0.2,
        fr_avg_pct=0.0096, fr_oiw_pct=0.0096, pfr_oiw_pct=-0.0049,
        liq_total24_usd=100_000, liq_long24_usd=50_000, liq_short24_usd=50_000,
        ls_ratio_1d=1.08, futures_imbalance_4h=7.6293, spot_imbalance_4h=4.2696,
        btc_corr7d=0.88,
    )
    enriched, stats = analyze_universe([market], config)
    technical = {
        "trend_retest_long": {"confirmed": True, "level": 0.98, "retest_open_time_ms": 1_790_000_000_000},
    }
    results = evaluate_scenarios(enriched[0], stats, config, technical=technical)
    long_a = next(item for item in results if item.scenario.startswith("LONG A"))
    assert long_a.passed_count == 6 and long_a.total_count == 6
    assert long_a.status == "CONFIRMED_SIGNAL_WITH_WARNING"
    technical.update({
        "binance_symbol": "GRASSUSDT",
        "context_4h": {"ema20": 1.0, "ema50": 1.1, "last_close": 1.02, "last_confirmed_support": 0.98},
    })
    message = format_alert(long_a, enriched[0], technical)
    assert "CONFIRMED · P1 6/6 · WARNING" in message
    assert "PFR OI_W меняет знак относительно FR OI_W" in message


def test_short_d_keeps_usd_liquidation_ratio_diagnostic_but_never_marks_entry_confirmed():
    from screener.scenarios import evaluate_scenarios

    market = MarketRow(
        symbol="XRPUSDT_PERP.A", name="XRP", price=0.5, chg24_pct=-0.68,
        market_cap_usd=1_000_000_000, volume24_usd=200_000_000,
        oi_usd=1_052_513_986, oi_chg24_pct=-5.72, oi_chg24_usd=-60_203_800,
        oi_chg4h_pct=-0.64, oi_chg4h_usd=-1_000_000,
        fr_oiw_pct=0.0093, pfr_oiw_pct=0.0090, ls_ratio_1d=3.39,
        futures_imbalance_4h=-2.0372, spot_imbalance_4h=-7.8957,
        btc_corr7d=0.91, liq_long24_usd=2_900_000, liq_short24_usd=586_800,
        liq_total24_usd=3_486_800,
    )
    enriched, stats = analyze_universe([market], {"thresholds": {}})
    results = evaluate_scenarios(
        enriched[0], stats, {"thresholds": {}},
        technical={"weak_bounce_rejection": {"confirmed": True, "resistance": 0.51, "rejection_open_time_ms": 1_790_000_000_000}},
    )
    short_d = next(item for item in results if item.scenario.startswith("SHORT D"))
    assert abs(enriched[0].liquidation_coverage_of_oi_drop_pct - 5.79) < 0.01
    assert enriched[0].oi_drop_mostly_voluntary is None
    assert short_d.status == "OBSERVATION"
    assert short_d.technical["entry_alert_enabled"] is False
    assert abs(short_d.technical["liq_to_usd_oi_change_ratio_pct_diagnostic_only"] - 5.79) < 0.01


def test_market_summary_formatter_is_not_part_of_telegram_runtime():
    import screener.telegram as telegram_module
    assert not hasattr(telegram_module, "format_market_summary")


def test_market_summary_event_key_is_not_part_of_notification_runtime():
    import screener.service as service
    assert not hasattr(service, "_market_summary_event_key")


def test_pons_long_a_five_of_six_is_not_delivered():
    from screener.config import DEFAULT_P1_CONFIG
    from screener.scenarios import evaluate_scenarios

    markets = []
    for index in range(75):
        symbol = "PONSUSDT_PERP.A" if index == 11 else f"ALT{index:02d}USDT_PERP.A"
        markets.append(MarketRow(
            symbol=symbol, name=symbol, price=1.0, chg24_pct=5.07,
            market_cap_usd=1_000_000_000, volume24_usd=500_000_000, oi_usd=50_000_000,
            oi_chg24_pct=1.0, oi_chg24_usd=1_000_000,
            oi_chg4h_pct=2.62, oi_chg4h_usd=3_000_000,
            oi_vol_ratio=0.5, oi_mktcap_ratio=0.05, vol_mktcap_ratio=0.5,
            fr_avg_pct=0.01, fr_oiw_pct=0.0090, pfr_oiw_pct=0.0085,
            liq_total24_usd=100_000, liq_long24_usd=50_000, liq_short24_usd=50_000,
            ls_ratio_1d=1.74, futures_imbalance_4h=float(100 - index),
            spot_imbalance_4h=None if index >= 72 else float(100 - index),
        ))
    enriched, stats = analyze_universe(markets, DEFAULT_P1_CONFIG)
    pons = next(item for item in enriched if item.symbol.startswith("PONS"))
    result = next(item for item in evaluate_scenarios(pons, stats, DEFAULT_P1_CONFIG) if item.scenario.startswith("LONG A"))
    assert result.passed_count == 5 and result.total_count == 6
    assert result.status == "NOT_MET"
    settings = SimpleNamespace(telegram_bot_token="", telegram_chat_ids=[])
    outcomes = _collect_notifications([result], enriched, settings, FakeStore(), True, True)
    assert outcomes == []


def test_notification_identity_is_stable_for_metric_changes_but_changes_for_new_trigger():
    from screener.service import _notification_identity

    base = ScenarioResult(
        symbol="STRKUSDT_PERP.A", name="STRK", scenario="LONG A — Trend Continuation",
        direction="LONG", checks=[Check("flow", True, "positive", ">0")],
        quality_flags=[], status="CONFIRMED_SIGNAL",
        technical={
            "binance_symbol": "STRKUSDT",
            "trend_retest_long": {"confirmed": True, "level": 1.04, "retest_open_time_ms": 1_790_000_000_000},
        },
    )
    initial = _notification_identity(base)
    assert initial is not None
    dynamic_change = ScenarioResult(
        symbol=base.symbol, name=base.name, scenario=base.scenario, direction=base.direction,
        checks=[Check("flow", True, "changed F/S/OI", ">0")], quality_flags=[], status="CONFIRMED_SIGNAL",
        technical={**base.technical, "futures_imbalance_4h": 55, "oi_chg4h_pct": 4.5},
    )
    assert _notification_identity(dynamic_change) == initial
    new_trigger = ScenarioResult(
        symbol=base.symbol, name=base.name, scenario=base.scenario, direction=base.direction,
        checks=list(base.checks), quality_flags=[], status="CONFIRMED_SIGNAL",
        technical={"binance_symbol": "STRKUSDT", "trend_retest_long": {
            "confirmed": True, "level": 1.05, "retest_open_time_ms": 1_790_003_600_000,
        }},
    )
    assert _notification_identity(new_trigger)[1] != initial[1]


def test_market_summary_key_helper_is_not_part_of_runtime():
    import screener.service as service
    assert not hasattr(service, "_market_summary_event_key")


def test_telegram_alert_keeps_invalidation_but_omits_15m_context():
    from screener.telegram import format_alert

    market = MarketRow(symbol="STRKUSDT_PERP.A", name="STRK", price=1.0, chg24_pct=2.0)
    enriched, _ = analyze_universe([market], {"thresholds": {}})
    result = ScenarioResult(
        symbol=market.symbol, name=market.name, scenario="LONG A — Trend Continuation",
        direction="LONG", checks=[Check("flow", True, "yes", "rule")],
        quality_flags=[], status="CONFIRMED_SIGNAL",
        technical={
            "binance_symbol": "STRKUSDT",
            "context_4h": {"trend": "EMA20 < EMA50", "ema20": 1.0, "ema50": 1.1,
                           "last_close": 1.05, "last_confirmed_support": 1.0},
            "trend_retest_long": {"confirmed": True, "level": 1.04, "retest_open_time_ms": 1_790_000_000_000},
            "context_15m": {"direction": "BULLISH", "last_closed_change_pct": 0.42},
        },
    )
    message = format_alert(result, enriched[0], result.technical)
    assert "15m" not in message
    assert "Trigger candle:" in message
    assert "Invalidation: 1H close ниже <code>1,04000000</code>" in message


def test_telegram_client_retries_rate_limit_once_then_succeeds(monkeypatch):
    from screener.telegram import TelegramClient
    import screener.telegram as telegram_module

    calls = []

    class Response:
        def __init__(self, status_code, payload):
            self.status_code = status_code
            self.payload = payload
            self.headers = {}

        def json(self):
            return self.payload

        def raise_for_status(self):
            if self.status_code >= 400:
                raise telegram_module.requests.HTTPError(f"HTTP {self.status_code}")

    responses = [
        Response(429, {"ok": False, "parameters": {"retry_after": 1}}),
        Response(200, {"ok": True, "result": {"message_id": 77}}),
    ]

    def fake_post(*args, **kwargs):
        calls.append(kwargs)
        return responses.pop(0)

    sleeps = []
    clock = {"now": 100.0}
    def fake_sleep(seconds):
        sleeps.append(seconds)
        clock["now"] += seconds
    monkeypatch.setattr(telegram_module.time, "monotonic", lambda: clock["now"])
    monkeypatch.setattr(telegram_module.requests, "post", fake_post)
    monkeypatch.setattr(telegram_module.time, "sleep", fake_sleep)
    client = TelegramClient("token", ["chat-1"], min_interval_per_chat_sec=0, min_interval_global_sec=0)
    result = client.send("test message")

    assert len(calls) == 2
    assert sleeps == [1.0]
    assert result == [{"chat_id": "chat-1", "sent": True, "delivery_unknown": False, "message_id": 77}]


def test_telegram_client_retries_connect_timeout_as_definitely_not_delivered(monkeypatch):
    from screener.telegram import TelegramClient
    import screener.telegram as telegram_module

    calls = []

    class Response:
        status_code = 200

        def json(self):
            return {"ok": True, "result": {"message_id": 88}}

        def raise_for_status(self):
            return None

    def fake_post(*_args, **_kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise telegram_module.requests.exceptions.ConnectTimeout("connect timed out")
        return Response()

    monkeypatch.setattr(telegram_module.requests, "post", fake_post)
    client = TelegramClient(
        "token", ["chat-1"], min_interval_per_chat_sec=0, min_interval_global_sec=0,
    )

    result = client.send("test")

    assert len(calls) == 2
    assert result == [{"chat_id": "chat-1", "sent": True, "delivery_unknown": False, "message_id": 88}]


def test_safe_truncation_fails_closed_instead_of_silently_cutting_a_message():
    import pytest
    from screener.telegram import _safe_telegram_truncate
    assert _safe_telegram_truncate("<b>LONG</b> <code>ZROUSDT</code>") == "<b>LONG</b> <code>ZROUSDT</code>"
    with pytest.raises(ValueError, match="exceeds safe limit"):
        _safe_telegram_truncate("<b>" + ("X" * 4000) + "</b>", limit=3900)


def test_active_setup_is_not_repeated_when_chart_state_updates(tmp_path):
    from screener.service import _notification_identity
    from screener.storage import Store

    first = ScenarioResult(
        symbol="STRKUSDT_PERP.A", name="STRK", scenario="LONG A — Trend Continuation",
        direction="LONG", checks=[Check("flow", True, "ok", ">0")], quality_flags=[],
        status="CONFIRMED_SIGNAL",
        technical={"binance_symbol": "STRKUSDT", "trend_retest_long": {
            "confirmed": True, "level": 1.04, "retest_open_time_ms": 1_790_000_000_000,
        }},
    )
    changed_metrics = ScenarioResult(
        symbol=first.symbol, name=first.name, scenario=first.scenario, direction=first.direction,
        checks=list(first.checks), quality_flags=[], status="CONFIRMED_SIGNAL",
        technical={**first.technical, "futures_imbalance_4h": 18.0, "oi_chg4h_pct": 3.1},
    )
    assert _notification_identity(first) == _notification_identity(changed_metrics)
    store = Store(tmp_path / "state")
    group, event_key, fingerprint, level = _notification_identity(first)
    store.record_notification(event_key, 1, recipient_key="chat-1", contract_type="PERPETUAL", event_group=group,
        fingerprint=fingerprint, event_state="ACTIVE", direction="LONG",
        invalidation_level=level, pair="STRKUSDT", scenario_code="LONG A")
    assert store.notification_exists(event_key, recipient_key="chat-1", contract_type="PERPETUAL")
    assert len(store.active_notification_states(recipient_keys=["chat-1"])) == 1


def test_technical_for_symbol_uses_closed_15m_and_derives_24h_low_from_closed_1h():
    from datetime import datetime, timezone
    from types import SimpleNamespace
    from screener.models import Candle
    from screener.service import _technical_for_symbol

    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    intervals = {"4h": 4 * 60 * 60 * 1000, "1h": 60 * 60 * 1000, "15m": 15 * 60 * 1000}

    class FakeBinance:
        def resolve_symbol(self, symbol):
            return "STRKUSDT"

        def fetch_candles(self, symbol, interval, limit):
            assert symbol == "STRKUSDT"
            interval_ms = intervals[interval]
            rows = []
            count = 100
            for index in range(count):
                open_time = now_ms - (count - index) * interval_ms
                open_price = 100.0 + index * 0.01
                close_price = open_price + (0.5 if interval == "15m" and index == count - 1 else 0.05)
                low = open_price - 0.2
                if interval == "1h" and index == count - 2:
                    low = 95.0
                high = max(open_price, close_price) + 0.2
                rows.append(Candle(
                    open_time_ms=open_time,
                    close_time_ms=open_time + interval_ms - 1,
                    open=open_price, high=high, low=low, close=close_price,
                    volume=1000, quote_volume=100000, trades=100,
                ))
            return rows

    settings = SimpleNamespace(
        p1={"structure": {}, "scanner": {"fetch_15m_context": True}},
        binance_kline_limit=100,
        binance_fetch_orderbook=False,
        execution_notional_usd=0.0,
        maker_fee_bps=2.0,
        taker_fee_bps=5.0,
        shadow_entry_execution_type="TAKER",
        shadow_exit_execution_type="TAKER",
        shadow_notional_usd=1_000.0,
    )
    technical = _technical_for_symbol(FakeBinance(), "STRKUSDT_PERP.A", settings)
    assert technical["context_15m"]["direction"] == "BULLISH"
    assert technical["context_15m"]["last_closed_change_pct"] > 0
    assert technical["context_15m"]["source"] == "last closed Binance 15m candle"
    assert technical["range_24h_1h"]["low"] == 95.0
    assert technical["range_24h_1h"]["distance_from_low_pct"] is not None
    # First-time candidates need these candles for on-demand Futures Flow too.
    assert len(technical["_candles_1h"]) == 100


def test_telegram_pair_is_copyable_code_and_send_has_no_inline_keyboard(monkeypatch):
    import screener.telegram as telegram_module
    from screener.telegram import TelegramClient, format_alert

    market = MarketRow(symbol="ZROUSDT_PERP.A", name="LayerZero", price=2.0, chg24_pct=4.0)
    enriched, _ = analyze_universe([market], {"thresholds": {}})
    result = ScenarioResult(
        symbol=market.symbol, name=market.name, scenario="LONG A — Trend Continuation",
        direction="LONG", checks=[Check("P1", True, "pass", "rule")], quality_flags=[],
        status="CONFIRMED_SIGNAL",
        technical={"binance_symbol": "ZROUSDT", "trend_retest_long": {
            "confirmed": True, "level": 1.9, "retest_open_time_ms": 1_790_000_000_000,
        }},
    )
    message = format_alert(result, enriched[0], result.technical)
    assert "LayerZero (<code>ZROUSDT</code>)" in message

    posted = []
    class Response:
        status_code = 200
        def raise_for_status(self):
            pass
        def json(self):
            return {"ok": True, "result": {"message_id": 1}}

    def fake_post(url, **kwargs):
        posted.append(kwargs["json"])
        return Response()

    monkeypatch.setattr(telegram_module.requests, "post", fake_post)
    TelegramClient("token", ["chat-1"]).send(message)
    assert posted[0]["parse_mode"] == "HTML"
    assert "<code>ZROUSDT</code>" in posted[0]["text"]
    assert "reply_markup" not in posted[0]



def test_short_e_has_a_stable_notification_anchor_for_service_and_telegram():
    from datetime import datetime, timezone
    from screener.service import _confirmation_anchor, _has_required_confirmation, _notification_identity
    from screener.telegram import _confirmation_anchor as telegram_confirmation_anchor

    market = MarketRow(symbol="BTCUSDT_PERP", name="Bitcoin", price=99.0, chg24_pct=-1.0)
    enriched, _ = analyze_universe([market], {"thresholds": {}})
    anchor = 1_790_000_000_000
    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    close_time_ms = now_ms - 60_000
    open_time_ms = close_time_ms - (60 * 60_000 - 1)
    result = ScenarioResult(
        symbol="BTCUSDT_PERP", name="Bitcoin", scenario="SHORT E — Failed Short Squeeze",
        direction="SHORT", checks=[Check("failed breakout", True, "confirmed", "rule")],
        quality_flags=[], status="CONFIRMED_SIGNAL",
        technical={
            "binance_symbol": "BTCUSDT",
            "last_closed_1h": {
                "open_time_ms": open_time_ms,
                "close_time_ms": close_time_ms,
                "close": 99.0,
            },
            "context_4h": {
                "last_close": 99.0,
                "last_close_time_ms": close_time_ms,
                "last_confirmed_resistance": 110.0,
            },
            "failed_breakout_rejection": {
                "confirmed": True,
                "failed_level": 100.0,
                "last_close": 99.0,
                "failure_open_time_ms": anchor,
            },
        },
    )

    assert _confirmation_anchor(result) == anchor
    assert telegram_confirmation_anchor(result) == anchor
    assert _has_required_confirmation(result, enriched[0]) is True
    result.technical["context_4h"]["last_close"] = float("nan")
    result.technical["context_4h"]["last_confirmed_resistance"] = None
    assert _has_required_confirmation(result, enriched[0]) is True
    identity = _notification_identity(result)
    assert identity is not None
    assert identity[1].endswith(f"|{anchor}")



def test_telegram_request_errors_redact_bot_token_and_recipient_from_logs(monkeypatch, caplog):
    import logging
    import screener.telegram as telegram_module
    from screener.telegram import TelegramClient

    token = "123456:SECRET-BOT-TOKEN"

    def failed_post(url, **kwargs):
        recipient = kwargs.get("json", {}).get("chat_id", "")
        raise telegram_module.requests.ConnectionError(
            f"Connection failed for recipient {recipient} at {url}: timed out"
        )

    monkeypatch.setattr(telegram_module.requests, "post", failed_post)
    with caplog.at_level(logging.ERROR, logger="screener.telegram"):
        result = TelegramClient(token, ["chat-1"]).send("test message")

    assert result[0]["delivery_unknown"] is True
    assert token not in str(result)
    assert "[REDACTED]" in result[0]["error"]
    assert token not in result[0]["error"]
    assert "chat-1" not in result[0]["error"]
    assert token not in caplog.text
    assert "chat-1" not in caplog.text


def test_telegram_client_marks_non_rate_limit_4xx_as_permanent_failure(monkeypatch):
    import screener.telegram as telegram_module
    from screener.telegram import TelegramClient

    class Response:
        status_code = 400
        headers = {}

        def json(self):
            return {"ok": False, "description": "Bad Request: chat not found"}

        def raise_for_status(self):
            raise telegram_module.requests.HTTPError("HTTP 400")

    calls = []
    monkeypatch.setattr(telegram_module.requests, "post", lambda *_args, **_kwargs: calls.append(1) or Response())

    result = TelegramClient("token", ["chat-1"]).send("test message")

    assert len(calls) == 1
    assert result[0]["sent"] is False
    assert result[0]["delivery_unknown"] is False
    assert result[0]["permanent_failure"] is True


def test_telegram_client_treats_http_timeout_as_delivery_unknown(monkeypatch):
    import screener.telegram as telegram_module
    from screener.telegram import TelegramClient

    class Response:
        status_code = 408
        headers = {}

        def json(self):
            return {"description": "Request Timeout"}

        def raise_for_status(self):
            raise telegram_module.requests.HTTPError("HTTP 408")

    monkeypatch.setattr(telegram_module.requests, "post", lambda *_args, **_kwargs: Response())
    result = TelegramClient("token", ["chat-1"]).send("test message")

    assert result[0]["sent"] is False
    assert result[0]["delivery_unknown"] is True
    assert result[0].get("permanent_failure") is not True


def test_telegram_client_keeps_api_server_error_retryable(monkeypatch):
    import screener.telegram as telegram_module
    from screener.telegram import TelegramClient

    class Response:
        status_code = 200
        headers = {}

        def json(self):
            return {
                "ok": False,
                "error_code": 500,
                "description": "Internal Server Error",
            }

        def raise_for_status(self):
            return None

    monkeypatch.setattr(telegram_module.requests, "post", lambda *_args, **_kwargs: Response())
    result = TelegramClient("token", ["chat-1"]).send("test message")

    assert result[0]["sent"] is False
    assert result[0]["delivery_unknown"] is False
    assert result[0].get("permanent_failure") is not True



def test_latest_opposite_candidate_uses_confirmation_time_not_event_key_or_pivot_identity():
    from screener.service import _latest_opposite_candidate

    older_lexically_larger = ScenarioResult(
        symbol="ALTUSDT_PERP", name="ALT", scenario="LONG D — Reversal", direction="LONG",
        checks=[Check("x", True, "ok", "rule")], quality_flags=[], status="CONFIRMED_SIGNAL",
        technical={"higher_low": {
            "latest_open_time_ms": 1_700_000_000_000,
            "confirmation_open_time_ms": 1_700_007_200_000,
            "confirmation_close_time_ms": 1_700_010_799_999,
        }},
    )
    newer_lexically_smaller = ScenarioResult(
        symbol="ALTUSDT_PERP", name="ALT", scenario="LONG A — Trend", direction="LONG",
        checks=[Check("x", True, "ok", "rule")], quality_flags=[], status="CONFIRMED_SIGNAL",
        technical={"trend_retest_long": {"retest_open_time_ms": 1_700_003_600_000}},
    )
    old_candidate = (older_lexically_larger, None, ("g1", "Z|LONG D|older", "f1", 1.0))
    new_candidate = (newer_lexically_smaller, None, ("g2", "A|LONG A|newer", "f2", 1.0))

    chosen = _latest_opposite_candidate([old_candidate, new_candidate])

    assert chosen is old_candidate


def test_notification_outcome_marks_only_definite_transient_failures_retryable():
    from screener.service import _has_retryable_notification_failures

    assert _has_retryable_notification_failures([{
        "type": "confirmed_signal",
        "delivery": {"sent": False, "delivery_unknown": False, "permanent_failure": False, "error": "429"},
    }]) is True
    assert _has_retryable_notification_failures([{
        "type": "confirmed_signal",
        "delivery": {"sent": True, "delivery_unknown": False},
    }]) is False
    assert _has_retryable_notification_failures([{
        "type": "confirmed_signal",
        "delivery": {"sent": False, "delivery_unknown": True},
    }]) is False
    assert _has_retryable_notification_failures([{
        "type": "confirmed_signal",
        "delivery": {"sent": False, "delivery_unknown": False, "permanent_failure": True},
    }]) is False


def test_chart_candidate_cap_excludes_non_entry_statuses_and_keeps_real_chart_wait(monkeypatch):
    from types import SimpleNamespace
    import screener.service as service

    markets = [
        MarketRow(
            symbol="BIGUSDT_PERP", name="BIG", price=1, chg24_pct=1,
            volume24_usd=100_000_000, oi_usd=900_000_000,
            oi_vol_ratio=0.5, vol_mktcap_ratio=0.1,
            futures_imbalance_4h=10, spot_imbalance_4h=10,
        ),
        MarketRow(
            symbol="SMALLUSDT_PERP", name="SMALL", price=1, chg24_pct=1,
            volume24_usd=100_000_000, oi_usd=45_000_000,
            oi_vol_ratio=0.5, vol_mktcap_ratio=0.1,
            futures_imbalance_4h=9, spot_imbalance_4h=9,
        ),
        MarketRow(
            symbol="MIDUSDT_PERP", name="MID", price=1, chg24_pct=1,
            volume24_usd=100_000_000, oi_usd=80_000_000,
            oi_vol_ratio=0.5, vol_mktcap_ratio=0.1,
            futures_imbalance_4h=8, spot_imbalance_4h=8,
        ),
        MarketRow(
            symbol="MIDTRUEUSDT_PERP", name="MIDTRUE", price=1, chg24_pct=1,
            volume24_usd=100_000_000, oi_usd=35_000_000,
            oi_vol_ratio=0.5, vol_mktcap_ratio=0.1,
            futures_imbalance_4h=8, spot_imbalance_4h=8,
        ),
        MarketRow(
            symbol="NEARUSDT_PERP", name="NEAR", price=1, chg24_pct=1,
            volume24_usd=100_000_000, oi_usd=700_000_000,
            oi_vol_ratio=0.5, vol_mktcap_ratio=0.1,
            futures_imbalance_4h=7, spot_imbalance_4h=7,
        ),
        MarketRow(
            symbol="FLAGUSDT_PERP", name="FLAG", price=1, chg24_pct=1,
            volume24_usd=100_000_000, oi_usd=800_000_000,
            oi_vol_ratio=0.5, vol_mktcap_ratio=0.1,
            futures_imbalance_4h=6, spot_imbalance_4h=6,
        ),
        MarketRow(
            symbol="BOUNCEUSDT_PERP", name="BOUNCE", price=1, chg24_pct=1,
            volume24_usd=100_000_000, oi_usd=850_000_000,
            oi_vol_ratio=0.5, vol_mktcap_ratio=0.1,
            futures_imbalance_4h=5, spot_imbalance_4h=5,
        ),
    ]
    enriched, stats = analyze_universe(markets, {"thresholds": {}})

    class FakeStore:
        def active_notification_states(self, **_kwargs):
            return []
        def recent_symbol_history(self, *_args, **_kwargs):
            return []
        def symbol_history_is_current(self, *_args, **_kwargs):
            return True
        def spot_sequence_status(self, symbol, *_args, **_kwargs):
            return str(symbol).startswith("MIDTRUE")

    def fake_evaluate(row, *_args, **_kwargs):
        checks = [Check("a", True, "yes", "rule") for _ in range(6)]
        flags = []
        if row.symbol.startswith("BIG"):
            status = "PREPARATION"  # full prep checks are not an entry trigger
        elif row.symbol.startswith("SMALL"):
            status = "WAITING_FOR_1H_BREAKOUT_RETEST"  # all table checks pass
        elif row.symbol.startswith("MIDTRUE"):
            status = "WAITING_FOR_HISTORY_OR_HIGHER_LOW"  # Spot sequence is ready; only HL is missing
        elif row.symbol.startswith("MID"):
            status = "WAITING_FOR_HISTORY_OR_HIGHER_LOW"  # Spot sequence is not ready
        elif row.symbol.startswith("NEAR"):
            status = "NOT_MET"  # even 5/6 checks cannot be fixed by Binance candles
            checks[-1] = Check("table condition", False, "no", "rule")
        elif row.symbol.startswith("BOUNCE"):
            status = "WAIT_BOUNCE"  # contextual observation, not a fresh entry
        else:
            status = "WAITING_FOR_1H_BREAKOUT_RETEST"
            flags = ["quality flag"]
        return [ScenarioResult(
            symbol=row.symbol, name=row.market.name, scenario="LONG A", direction="LONG",
            checks=checks, quality_flags=flags, status=status,
            technical={"spot_sequence_ok": row.symbol.startswith("MIDTRUE")},
        )]

    monkeypatch.setattr(service, "evaluate_scenarios", fake_evaluate)
    settings = SimpleNamespace(
        p1={"scenario": {}, "scanner": {"max_chart_candidates": 2}},
        telegram_bot_token="", telegram_chat_ids=[],
    )

    selected = service._preliminary_candidate_symbols(enriched, stats, settings, FakeStore())

    assert selected == {"SMALLUSDT_PERP", "MIDTRUEUSDT_PERP"}


def test_unchanged_coinalyze_poll_still_allows_fresh_1h_entry_processing(tmp_path, monkeypatch):
    from datetime import datetime, timezone
    import screener.service as service
    from screener.coinalyze import ScrapeResult
    from screener.config import DEFAULT_P1_CONFIG, Settings
    from screener.storage import Store

    settings = Settings(
        coinalyze_url="https://coinalyze.net/", coinalyze_p_sid="", coinalyze_chat_sid="",
        coinalyze_max_pages=20, coinalyze_headless=True, coinalyze_timeout_ms=30_000,
        binance_base_url="https://fapi.binance.com", binance_http_proxy="", binance_vpn_enabled=False,
        binance_kline_limit=300, binance_request_interval_sec=0.0, binance_fetch_orderbook=False,
        binance_orderbook_limit=100, execution_notional_usd=0.0,
        telegram_bot_token="token", telegram_chat_ids=["123"], data_dir=tmp_path / "data",
        log_level="INFO", dry_run=False,
        p1={section: values.copy() for section, values in DEFAULT_P1_CONFIG.items()},
    )
    # This P1 pipeline regression does not exercise the separate research
    # delivery/native archive. Isolate that clock-dependent path explicitly.
    settings.research_enabled = False
    settings.research_native_enabled = False
    settings.research_telegram_enabled = False
    rows = [MarketRow(
        symbol=f"ALT{i}USDT_PERP", name=f"ALT{i}", price=1.0,
        volume24_usd=100_000_000, oi_usd=100_000_000,
        oi_vol_ratio=1.0, vol_mktcap_ratio=0.1,
        futures_imbalance_4h=1.0, spot_imbalance_4h=1.0,
    ) for i in range(20)]
    fetched_at = datetime.now(timezone.utc)
    scraped = ScrapeResult(
        rows=rows, fetched_at=fetched_at, contract_type="PERPETUAL", pages_loaded=1,
        headers_found=[], missing_columns=[], source_url=settings.coinalyze_url,
    )
    store = Store(settings.data_dir)
    store.record_poll("PERPETUAL", rows, polled_at=fetched_at)
    monkeypatch.setattr(service, "fetch_table", lambda **_kwargs: scraped)
    monkeypatch.setattr(service, "_archive_universe_candles_1h", lambda *_args, **_kwargs: 0)
    monkeypatch.setattr(service, "_technical_for_symbol", lambda *_args: {})
    allowed_values = []
    monkeypatch.setattr(
        service, "_collect_notifications",
        lambda _results, _rows, _settings, _store, allowed, _dry_run, **_kwargs: allowed_values.append(allowed) or [],
    )

    original_build = service.build_dynamics
    diagnostic_order = []
    def checked_build(*args, **kwargs):
        diagnostic_order.append(list(allowed_values))
        return original_build(*args, **kwargs)
    monkeypatch.setattr(service, "build_dynamics", checked_build)
    result = service.run_scan_once(settings, dry_run=False)

    assert result["no_new_coinalyze_data"] is True
    assert allowed_values == [True]
    # Unchanged rows are intentionally not committed as another successful poll.
    assert result["poll_state_updated"] is False

    import json
    observation_files = list((settings.data_dir / "candidate_observations").glob("*.jsonl"))
    assert len(observation_files) == 1
    assert observation_files[0].name == f"{fetched_at:%Y-%m-%d-%H}.jsonl"
    observation = json.loads(observation_files[0].read_text(encoding="utf-8").splitlines()[0])
    assert observation["row_count"] == len(rows)
    assert observation["coinalyze_unchanged_vs_last_poll"] is True
    assert observation["independent_4h_snapshot_due"] is False
    assert observation["watch_symbol_count"] == len(observation["symbols"])
    assert observation["scenario_gate_summary"]
    assert diagnostic_order == [[True]]
    assert observation["diagnostics_phase"] == "POST_NOTIFICATION"
    assert observation["diagnostics_collected_at"] >= observation["fetched_at"]


def test_higher_low_reentry_uses_confirmation_candle_after_cancellation(monkeypatch):
    from datetime import datetime, timezone
    import screener.service as service
    from screener.telegram import _confirmation_anchor as telegram_confirmation_anchor

    pivot_open = 1_790_000_000_000
    cancelled_close = pivot_open + 2 * 60 * 60_000 - 1
    confirmation_open = cancelled_close + 1
    market = MarketRow(
        symbol="ALTUSDT_PERP", name="ALT", price=1.25, chg24_pct=2.0,
        market_cap_usd=1_000_000_000, volume24_usd=100_000_000,
        oi_usd=80_000_000, oi_vol_ratio=0.8, oi_mktcap_ratio=0.08,
        vol_mktcap_ratio=0.1, fr_oiw_pct=0.01, pfr_oiw_pct=0.01,
        liq_long24_usd=100_000, liq_short24_usd=80_000,
        futures_imbalance_4h=3.0, spot_imbalance_4h=4.0,
    )
    enriched, _ = analyze_universe([market], {"thresholds": {}})
    result = ScenarioResult(
        symbol=market.symbol, name=market.name, scenario="LONG B — Spot Accumulation",
        direction="LONG", checks=[Check("complete", True, "yes", "rule")],
        quality_flags=[], status="CONFIRMED_SIGNAL",
        technical={
            "binance_symbol": "ALTUSDT",
            "pre_send_market_price_at_ms": int(datetime.now(timezone.utc).timestamp() * 1000),
            "higher_low": {
                "confirmed": True,
                "previous_low": 1.10,
                "latest_low": 1.20,
                "atr14": 0.05,
                "latest_open_time_ms": pivot_open,
                "confirmation_open_time_ms": confirmation_open,
                "confirmation_close_time_ms": confirmation_open + 60 * 60_000 - 1,
            },
            "spot_sequence_ok": True,
            "last_closed_1h": {
                "open_time_ms": confirmation_open,
                "close_time_ms": confirmation_open + 60 * 60_000 - 1,
                "close": 1.25,
                "open": 1.22,
                "high": 1.27,
                "low": 1.19,
            },
        },
    )

    # The pivot predates cancellation, but its confirming 1H candle is newer.
    confirmation_close = confirmation_open + 60 * 60_000 - 1
    assert service._confirmation_anchor(result) == confirmation_close
    assert telegram_confirmation_anchor(result) == confirmation_close
    identity = service._notification_identity(result)
    assert identity is not None and identity[1].endswith(f"|{confirmation_close}")

    class Store:
        def __init__(self, cancelled_at=cancelled_close):
            self.cancelled_at = cancelled_at
            self.recorded = []

        def active_notification_states(self, *, recipient_keys):
            return []

        def notification_exists(self, *_args, **_kwargs):
            return False

        def latest_cancelled_close_time_ms(self, *_args, **_kwargs):
            return self.cancelled_at

        def reversal_markers(self, **_kwargs):
            return []

        def record_notification(self, *args, **kwargs):
            self.recorded.append((args, kwargs))

    class FakeTelegram:
        configured = True

        def __init__(self, *_args):
            pass

        def send(self, _message, chat_ids=None):
            return [{"chat_id": chat_ids[0], "sent": True, "delivery_unknown": False, "message_id": 10}]

    monkeypatch.setattr(service, "TelegramClient", FakeTelegram)
    monkeypatch.setattr(service, "_has_required_confirmation", lambda *_args: True)
    settings = type("Settings", (), {
        "telegram_bot_token": "token",
        "telegram_chat_ids": ["chat-1"],
        "telegram_storage_hash_key": "stable-key",
        "maker_fee_bps": 2.0,
        "taker_fee_bps": 5.0,
        "shadow_entry_execution_type": "TAKER",
        "shadow_exit_execution_type": "TAKER",
        "shadow_notional_usd": 1_000.0,
        "p1": {"structure": {"pre_send_max_entry_delay_minutes": 1_000_000.0}},
    })()
    store = Store()
    outcomes = service._collect_notifications([result], enriched, settings, store, True, False)

    assert len(outcomes) == 1 and outcomes[0]["sent"] is True
    assert len(store.recorded) == 1
    assert store.recorded[0][0][0] == identity[1]

    # If cancellation and Higher Low confirmation close on the same candle,
    # the trigger was not confirmed strictly after cancellation and is blocked.
    same_candle_store = Store(cancelled_at=confirmation_close)
    same_candle_outcomes = service._collect_notifications(
        [result], enriched, settings, same_candle_store, True, False
    )
    assert same_candle_outcomes == []
    assert same_candle_store.recorded == []


def test_telegram_rate_limit_wait_is_not_capped_at_thirty_seconds(monkeypatch):
    import screener.telegram as telegram_module
    from screener.telegram import TelegramClient

    class Response:
        def __init__(self, status, payload):
            self.status_code = status
            self.payload = payload

        def json(self):
            return self.payload

        def raise_for_status(self):
            if self.status_code >= 400:
                raise telegram_module.requests.HTTPError(f"HTTP {self.status_code}")

    responses = [
        Response(429, {"ok": False, "parameters": {"retry_after": 75}}),
        Response(200, {"ok": True, "result": {"message_id": 55}}),
    ]
    sleeps = []
    clock = {"now": 100.0}
    def fake_sleep(seconds):
        sleeps.append(seconds)
        clock["now"] += seconds
    monkeypatch.setattr(telegram_module.time, "monotonic", lambda: clock["now"])
    monkeypatch.setattr(telegram_module.requests, "post", lambda *_args, **_kwargs: responses.pop(0))
    monkeypatch.setattr(telegram_module.time, "sleep", fake_sleep)
    client = TelegramClient("token", ["chat-1"], min_interval_per_chat_sec=0, min_interval_global_sec=0)

    result = client.send("rate-limited message")

    assert result[0]["sent"] is True
    assert sleeps == [75.0]


def test_telegram_client_enforces_conservative_per_chat_send_interval(monkeypatch):
    import screener.telegram as telegram_module
    from screener.telegram import TelegramClient

    class Response:
        status_code = 200

        def json(self):
            return {"ok": True, "result": {"message_id": 1}}

        def raise_for_status(self):
            return None

    clock = {"now": 100.0}
    sleeps = []

    def fake_sleep(seconds):
        sleeps.append(seconds)
        clock["now"] += seconds

    monkeypatch.setattr(telegram_module.time, "monotonic", lambda: clock["now"])
    monkeypatch.setattr(telegram_module.time, "sleep", fake_sleep)
    monkeypatch.setattr(telegram_module.requests, "post", lambda *_args, **_kwargs: Response())
    client = TelegramClient("token", ["chat-1"])

    assert client.send("first")[0]["sent"] is True
    assert client.send("second")[0]["sent"] is True
    assert sleeps == [3.05]


def test_telegram_client_enforces_bot_wide_broadcast_pacing(monkeypatch):
    import screener.telegram as telegram_module
    from screener.telegram import TelegramClient

    class Response:
        status_code = 200

        def json(self):
            return {"ok": True, "result": {"message_id": 1}}

        def raise_for_status(self):
            return None

    clock = {"now": 100.0}
    sleeps = []

    def fake_sleep(seconds):
        sleeps.append(seconds)
        clock["now"] += seconds

    monkeypatch.setattr(telegram_module.time, "monotonic", lambda: clock["now"])
    monkeypatch.setattr(telegram_module.time, "sleep", fake_sleep)
    monkeypatch.setattr(telegram_module.requests, "post", lambda *_args, **_kwargs: Response())
    client = TelegramClient("token", ["chat-1", "chat-2", "chat-3"])

    result = client.send("one message to each recipient")

    assert all(item["sent"] for item in result)
    assert sleeps == [0.04, 0.04]


def test_telegram_429_cooldown_applies_before_sending_to_other_recipients(monkeypatch):
    import screener.telegram as telegram_module
    from screener.telegram import TelegramClient

    class Response:
        def __init__(self, status, payload):
            self.status_code = status
            self.payload = payload

        def json(self):
            return self.payload

        def raise_for_status(self):
            if self.status_code >= 400:
                raise telegram_module.requests.HTTPError(f"HTTP {self.status_code}")

    responses = [
        Response(429, {"parameters": {"retry_after": 10}}),
        Response(429, {"parameters": {"retry_after": 10}}),
        Response(429, {"parameters": {"retry_after": 10}}),
        Response(200, {"ok": True, "result": {"message_id": 2}}),
    ]
    recipients = []
    clock = {"now": 100.0}
    sleeps = []

    def fake_sleep(seconds):
        sleeps.append(seconds)
        clock["now"] += seconds

    def fake_post(_url, *, json, timeout):
        recipients.append(json["chat_id"])
        return responses.pop(0)

    monkeypatch.setattr(telegram_module.time, "monotonic", lambda: clock["now"])
    monkeypatch.setattr(telegram_module.time, "sleep", fake_sleep)
    monkeypatch.setattr(telegram_module.requests, "post", fake_post)
    client = TelegramClient(
        "token", ["chat-1", "chat-2"],
        min_interval_per_chat_sec=0, min_interval_global_sec=0,
    )

    result = client.send("broadcast")

    assert recipients == ["chat-1", "chat-1", "chat-1", "chat-2"]
    assert sleeps == [10.0, 10.0, 10.0]
    assert result[0]["sent"] is False
    assert result[1]["sent"] is True


def test_telegram_alert_escapes_untrusted_coinalyze_coin_name():
    from screener.telegram import format_alert

    market = MarketRow(symbol="INITUSDT_PERP.A", name='<b>Injected</b> & "quoted"', price=1.0, chg24_pct=-1.0)
    enriched, _ = analyze_universe([market], {"thresholds": {}})
    result = ScenarioResult(
        symbol=market.symbol, name=market.name, scenario="SHORT D — Long Liquidation Cascade",
        direction="SHORT", checks=[Check("cascade", True, "yes", "rule")],
        quality_flags=[], status="CONFIRMED_SIGNAL",
        technical={"binance_symbol": "INITUSDT", "weak_bounce_rejection": {"confirmed": True, "resistance": 1.02}},
    )

    message = format_alert(result, enriched[0], result.technical)

    assert '&lt;b&gt;Injected&lt;/b&gt; &amp; "quoted"' in message
    assert "<b>Injected</b>" not in message


def test_short_c_confirmation_anchor_uses_retest_not_initial_break():
    from screener.service import _confirmation_anchor, _notification_identity
    from screener.telegram import _confirmation_anchor as telegram_confirmation_anchor

    market = MarketRow(symbol="ALTUSDT_PERP", name="ALT", price=1.0, chg24_pct=-2.0)
    result = ScenarioResult(
        symbol=market.symbol, name=market.name, scenario="SHORT C — Bearish Structure Break",
        direction="SHORT", checks=[Check("P1", True, "pass", "rule")],
        quality_flags=[], status="CONFIRMED_SIGNAL",
        technical={
            "binance_symbol": "ALTUSDT",
            "bearish_structure_break": {
                "confirmed": True,
                "break_open_time_ms": 1_790_000_000_000,
                "level": 0.95,
            },
            "trend_retest_short": {
                "confirmed": True,
                "retest_open_time_ms": 1_790_000_360_000,
                "level": 0.95,
            },
        },
    )

    expected_anchor = 1_790_000_360_000
    assert _confirmation_anchor(result) == expected_anchor
    assert telegram_confirmation_anchor(result) == expected_anchor
    identity = _notification_identity(result)
    assert identity is not None
    assert identity[1].endswith(f"|{expected_anchor}")


def test_signal_warnings_are_not_silently_capped_at_two():
    from screener.telegram import _signal_warnings

    market = MarketRow(
        symbol="ALTUSDT_PERP", name="ALT", price=1.0, chg24_pct=3.0,
        oi_chg24_pct=-1.0, oi_chg4h_usd=250_000,
        fr_oiw_pct=0.01, pfr_oiw_pct=-0.01, btc_corr7d=0.86,
    )
    enriched, _ = analyze_universe([market], {"thresholds": {}})
    result = ScenarioResult(
        symbol=market.symbol, name=market.name, scenario="LONG A — Trend Continuation",
        direction="LONG", checks=[Check("P1", True, "pass", "rule")],
        quality_flags=[], status="CONFIRMED_SIGNAL_WITH_WARNING",
    )
    warnings = _signal_warnings(
        result, enriched[0], {"context_4h": {"ema20": 0.9, "ema50": 1.0}}
    )

    assert len(warnings) == 5
    assert any("PFR OI_W" in warning for warning in warnings)
    assert any("EMA20 ниже EMA50" in warning for warning in warnings)
    assert any("OI 4H мало" in warning for warning in warnings)
    assert any("Цена растёт при падающем OI" in warning for warning in warnings)
    assert any("BTC Corr. 7D" in warning for warning in warnings)


def test_active_signal_progress_records_cumulative_mfe_mae_and_unknown_intrabar_order(tmp_path):
    from screener.models import Candle
    from screener.service import _record_signal_progress
    from screener.storage import Store

    store = Store(tmp_path / "data")
    event_key = "BTCUSDT_PERP.A|LONG A|1790000000000"
    store.record_notification(
        event_key, recipient_key="recipient", contract_type="PERPETUAL",
        event_group="BTCUSDT_PERP.A|LONG A", fingerprint="fp",
        event_state="ACTIVE", direction="LONG", invalidation_level=99.0,
        pair="BTCUSDT", scenario_code="LONG_A", delivery_status="SENT",
        entry_reference=100.0, entry_reference_time_ms=1_790_000_000_000,
                               signal_opened_at_ms=1_790_000_000_000,
        entry_reference_1h_open_time_ms=1_789_996_400_000,
        entry_reference_type="BINANCE_FUTURES_LAST_CLOSED_1H_CLOSE",
        strategy_version="1.1.0-p0",
        shadow_maker_fee_bps=2.0, shadow_taker_fee_bps=5.0,
        shadow_entry_execution_type="TAKER", shadow_exit_execution_type="TAKER",
        shadow_notional_usd=1_000.0,
    )
    active = store.active_notification_states(recipient_keys=["recipient"], contract_type="PERPETUAL")
    first = Candle(
        open_time_ms=1_790_003_600_000, close_time_ms=1_790_007_199_999,
        open=100.0, high=103.0, low=98.0, close=101.0,
        volume=100.0, quote_volume=10_000.0, trades=10,
    )
    assert _record_signal_progress(store, active, {"BTCUSDT": [first]}) == 1
    progress = store.latest_signal_outcome(
        store.signal_outcomes()[0]["signal_id"], outcome_event="SIGNAL_PROGRESS"
    )
    assert abs(progress["mfe_pct"] - 3.0) < 1e-9
    assert abs(progress["mae_pct"] + 2.0) < 1e-9
    assert progress["first_touch_invalidation_bar_open_time_ms"] == first.open_time_ms
    assert progress["first_touch_invalidation_time_precision"] == "WITHIN_1H_BAR_UNKNOWN"
    assert progress["data_quality"]["intrabar_order"] == "UNKNOWN"

    second = Candle(
        open_time_ms=1_790_007_200_000, close_time_ms=1_790_010_799_999,
        open=101.0, high=105.0, low=97.0, close=102.0,
        volume=100.0, quote_volume=10_000.0, trades=10,
    )
    assert _record_signal_progress(store, active, {"BTCUSDT": [second]}) == 1
    updated = store.latest_signal_outcome(progress["signal_id"], outcome_event="SIGNAL_PROGRESS")
    assert abs(updated["mfe_pct"] - 5.0) < 1e-9
    assert abs(updated["mae_pct"] + 3.0) < 1e-9
    assert updated["first_touch_invalidation_bar_open_time_ms"] == first.open_time_ms


def test_market_context_does_not_promote_stale_oi_or_spot_flow_to_current_features():
    from datetime import datetime, timezone
    from types import SimpleNamespace

    from screener.models import Candle
    from screener.service import _market_context_for_symbol

    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)

    class FuturesClient:
        def fetch_open_interest_history(self, symbol, *, period, limit):
            return [
                {"symbol": symbol, "timestamp": now_ms - 30 * 60_000, "sumOpenInterest": "100", "sumOpenInterestValue": "1000"},
                {"symbol": symbol, "timestamp": now_ms - 25 * 60_000, "sumOpenInterest": "101", "sumOpenInterestValue": "1010"},
            ]

        def fetch_funding_rate_history(self, symbol, *, limit):
            return [{
                "symbol": symbol, "fundingTime": now_ms - 8 * 60 * 60_000,
                "fundingRate": "0.0001", "markPrice": "1.0", "rateType": "Regular",
            }]

    class SpotClient:
        def resolve_symbol(self, symbol):
            return SimpleNamespace(
                spot_symbol="ALTUSDT", spot_base_asset="ALT", futures_base_asset="ALT",
                quote_asset="USDT", base_multiplier=1.0,
            )

        def fetch_candles(self, symbol, interval, *, limit, start_time_ms=None, end_time_ms=None):
            last_open = (now_ms // 300_000) * 300_000 - 25 * 60_000
            return [
                Candle(
                    open_time_ms=last_open - (11 - i) * 300_000,
                    close_time_ms=last_open - (11 - i) * 300_000 + 299_999,
                    open=1.0, high=1.1, low=0.9, close=1.0,
                    volume=100.0, quote_volume=100.0, trades=10,
                    taker_buy_base_volume=60.0, taker_buy_quote_volume=60.0,
                )
                for i in range(12)
            ]

    settings = SimpleNamespace(p1={"scanner": {
        "market_context_oi_limit": 500,
        "market_context_funding_limit": 200,
        "market_context_kline_limit": 300,
    }})
    futures_candle = Candle(
        open_time_ms=now_ms - 3_600_000, close_time_ms=now_ms - 1,
        open=1.0, high=1.1, low=0.9, close=1.0,
        volume=100.0, quote_volume=100.0, trades=10,
        taker_buy_base_volume=60.0, taker_buy_quote_volume=60.0,
    )

    context = _market_context_for_symbol(
        FuturesClient(), SpotClient(), "ALTUSDT", [futures_candle], settings,
    )

    assert context["oi_history_status"] == "STALE"
    assert context["oi_change_base_1h_pct"] is None
    assert context["oi_change_usd_1h_pct"] is None
    # The last Spot candle is only 25m old: the target-hour series is
    # incomplete (DATA_GAP), not a stale feed (>70m).
    assert context["spot_status"] == "DATA_GAP"
    assert context["spot_flow_status"] == "DATA_GAP"
    assert context["spot_flow_1h"] is None
    assert context["funding_events"] == [{
        "symbol": "ALTUSDT", "fundingTime": now_ms - 8 * 60 * 60_000,
        "fundingRate": "0.0001", "markPrice": "1.0", "rateType": "Regular",
    }]


def test_global_missing_required_columns_do_not_disable_other_scenarios():
    from types import SimpleNamespace

    from screener.service import _can_send_alerts

    scrape = SimpleNamespace(
        contract_type="PERPETUAL",
        missing_required_columns=["oi_usd", "vol_mktcap_ratio"],
    )
    settings = SimpleNamespace(p1={"universe": {
        "expected_contract_type": "PERPETUAL",
        "allow_unknown_contract_type_for_alerts": False,
    }})

    assert _can_send_alerts(scrape, settings) == (True, "OK")


def test_market_context_populates_futures_and_spot_flow_and_reports_full_coverage():
    from datetime import datetime, timezone
    from types import SimpleNamespace

    from screener.models import Candle
    from screener.service import _market_context_for_symbol, _market_context_quality

    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    five_minute_floor = now_ms // 300_000 * 300_000
    hour_floor = now_ms // 3_600_000 * 3_600_000

    class FuturesClient:
        def fetch_open_interest_history(self, symbol, *, period, limit):
            return [
                {
                    "symbol": symbol,
                    "timestamp": five_minute_floor - (12 - index) * 5 * 60_000,
                    "sumOpenInterest": str(100 + index),
                    "sumOpenInterestValue": str(1000 + 10 * index),
                }
                for index in range(13)
            ]

        def fetch_funding_rate_history(self, symbol, *, limit):
            return [{"symbol": symbol, "fundingRate": "0.0001", "fundingTime": now_ms, "rateType": "Regular"}]

    class SpotClient:
        def resolve_symbol(self, symbol):
            return SimpleNamespace(
                spot_symbol="PUMPUSDT", spot_base_asset="PUMP", futures_base_asset="PUMP",
                quote_asset="USDT", base_multiplier=1.0,
            )

        def fetch_candles(self, symbol, interval, *, limit, start_time_ms=None, end_time_ms=None):
            assert symbol == "PUMPUSDT"
            return [
                Candle(
                    open_time_ms=hour_floor - 3_600_000 + index * 5 * 60_000,
                    close_time_ms=hour_floor - 3_600_000 + index * 5 * 60_000 + 299_999,
                    open=1.0, high=1.1, low=0.9, close=1.0,
                    volume=100.0, quote_volume=100.0, trades=10,
                    taker_buy_base_volume=60.0, taker_buy_quote_volume=60.0,
                )
                for index in range(12)
            ]

    settings = SimpleNamespace(p1={"scanner": {
        "market_context_oi_limit": 500,
        "market_context_funding_limit": 200,
        "market_context_kline_limit": 300,
    }})
    futures_candle = Candle(
        open_time_ms=hour_floor - 3_600_000, close_time_ms=hour_floor - 1,
        open=1.0, high=1.1, low=0.9, close=1.0,
        volume=100.0, quote_volume=100.0, trades=10,
        taker_buy_base_volume=60.0, taker_buy_quote_volume=60.0,
    )

    context = _market_context_for_symbol(
        FuturesClient(), SpotClient(), "PUMPUSDT", [futures_candle], settings,
    )
    quality = _market_context_quality(context)

    assert context["futures_flow_status"] == "AVAILABLE"
    assert abs(context["futures_flow_1h"] - 0.2) < 1e-9
    assert context["spot_status"] == "AVAILABLE"
    assert context["spot_flow_status"] == "AVAILABLE"
    assert abs(context["spot_flow_1h"] - 0.2) < 1e-9
    assert context["oi_change_status"] == "AVAILABLE"
    assert context["funding_regular_status"] == "AVAILABLE"
    assert quality["market_context_status"] == "COMPLETE"
    assert quality["market_context_missing_fields"] == []


def test_market_context_quality_exposes_why_optional_fields_are_missing():
    from screener.service import _market_context_quality

    quality = _market_context_quality({
        "futures_flow_status": "MISSING_TAKER_BUY_QUOTE_VOLUME",
        "spot_flow_status": "SPOT_UNAVAILABLE",
        "oi_change_status": "INSUFFICIENT_HISTORY",
        "funding_regular_status": "NO_REGULAR_RATE",
        "futures_flow_1h": None,
        "spot_flow_1h": None,
        "oi_change_base_1h_pct": None,
        "oi_change_usd_1h_pct": None,
        "funding_latest_regular": None,
    })

    assert quality["market_context_status"] == "PARTIAL"
    assert quality["market_context_missing_count"] == 5
    assert quality["market_context_field_statuses"]["spot_flow_1h"] == "SPOT_UNAVAILABLE"
    assert "funding_latest_regular" in quality["market_context_missing_fields"]


def test_shadow_exit_models_catch_up_each_closed_candle_and_apply_fee_estimates(tmp_path):
    from screener.models import Candle
    from screener.service import _record_signal_progress
    from screener.storage import Store

    store = Store(tmp_path / "shadow-exits")
    entry_close_ms = 1_790_000_000_000
    store.record_notification(
        "ETHUSDT_PERP.A|LONG A|shadow", recipient_key="recipient",
        contract_type="PERPETUAL", event_group="ETHUSDT_PERP.A|LONG A",
        fingerprint="shadow-fp", event_state="ACTIVE", direction="LONG",
        invalidation_level=99.0, pair="ETHUSDT", scenario_code="LONG_A",
        delivery_status="SENT", entry_reference=100.0,
        entry_reference_time_ms=entry_close_ms,
        signal_opened_at_ms=entry_close_ms,
        entry_reference_1h_open_time_ms=entry_close_ms - 3_600_000,
        entry_reference_type="BINANCE_FUTURES_LAST_CLOSED_1H_CLOSE",
        strategy_version="1.1.1-p3-shadow-clean",
        shadow_maker_fee_bps=2.0, shadow_taker_fee_bps=5.0,
        shadow_entry_execution_type="TAKER", shadow_exit_execution_type="TAKER",
        shadow_notional_usd=1_000.0,
    )
    active = store.active_notification_states(recipient_keys=["recipient"], contract_type="PERPETUAL")
    first = Candle(
        open_time_ms=entry_close_ms + 1, close_time_ms=entry_close_ms + 3_600_000,
        open=100.0, high=101.6, low=100.1, close=101.5,
        volume=100.0, quote_volume=10_000.0, trades=10,
        taker_buy_base_volume=60.0, taker_buy_quote_volume=6_000.0,
    )
    second = Candle(
        open_time_ms=first.open_time_ms + 3_600_000,
        close_time_ms=first.close_time_ms + 3_600_000,
        open=101.5, high=101.7, low=99.9, close=100.2,
        volume=100.0, quote_volume=10_000.0, trades=10,
        taker_buy_base_volume=50.0, taker_buy_quote_volume=5_000.0,
    )

    # A single scan must backfill both newly closed bars, not only the latest one.
    assert _record_signal_progress(store, active, {"ETHUSDT": [first, second]}) == 2

    signal_id = store.signal_outcomes()[0]["signal_id"]
    progress = [
        item for item in store.signal_outcomes()
        if item["signal_id"] == signal_id and item["outcome_event"] == "SIGNAL_PROGRESS"
    ]
    assert [item["as_of_1h_open_time_ms"] for item in progress] == [
        first.open_time_ms, second.open_time_ms,
    ]

    tp15 = store.latest_signal_outcome(
        signal_id, outcome_event="SHADOW_EXIT_PROGRESS",
        exit_model_version="FIXED_TP_1_5R_STOP_1R_V1",
    )
    tp2 = store.latest_signal_outcome(
        signal_id, outcome_event="SHADOW_EXIT_PROGRESS",
        exit_model_version="FIXED_TP_2R_STOP_1R_V1",
    )
    partial = store.latest_signal_outcome(
        signal_id, outcome_event="SHADOW_EXIT_PROGRESS",
        exit_model_version="PARTIAL_50_TP_1_5R_BE_V1",
    )

    assert tp15["exit_status"] == "TARGET_HIT"
    assert tp15["gross_r"] == pytest.approx(1.5)
    assert tp15["net_r"] < tp15["gross_r"]
    assert "gross_realized_r" not in tp15 and "fee_adjusted_r" not in tp15
    assert tp15["data_quality"]["slippage_included"] is False
    assert tp15["entry_execution_type"] == "TAKER"
    assert tp15["exit_execution_type"] == "TAKER"
    assert tp15["entry_fee_bps"] == 5.0
    assert tp15["exit_fee_bps"] == 5.0
    assert tp15["entry_notional_usd"] == 1_000.0
    assert tp15["exit_notional_usd"] == pytest.approx(1_015.0)
    assert tp15["entry_fee_usd"] == pytest.approx(0.5)
    assert tp15["exit_fee_usd"] == pytest.approx(0.5075)
    assert tp15["total_fee_usd"] == pytest.approx(1.0075)
    assert tp15["gross_pnl_usd"] == pytest.approx(15.0)
    assert tp15["net_pnl_usd"] == pytest.approx(13.9925)
    assert tp15["gross_r"] == pytest.approx(1.5)
    assert tp15["net_r"] == pytest.approx(1.39925)
    assert tp15["execution_type_status"] == "ASSUMED"
    assert tp15["notional_assumption"] == "ASSUMED_FIXED_NOTIONAL"
    assert tp2["exit_status"] == "OPEN"
    assert tp2["entry_fee_usd"] == pytest.approx(0.5)
    assert tp2["exit_notional_usd"] == 0.0
    assert tp2["total_fee_usd"] == pytest.approx(0.5)
    assert tp2["net_r"] is None  # unrealized PnL is not fabricated
    assert partial["exit_status"] == "BREAKEVEN_STOP_HIT"
    assert partial["gross_r"] == pytest.approx(0.75)
    assert partial["gross_pnl_usd"] == pytest.approx(7.5)
    assert partial["net_pnl_usd"] == pytest.approx(6.49625)
    assert partial["net_r"] < partial["gross_r"]


def test_shadow_exit_models_mark_same_candle_target_stop_conflict_ambiguous(tmp_path):
    from screener.models import Candle
    from screener.service import _record_signal_progress
    from screener.storage import Store

    store = Store(tmp_path / "shadow-ambiguous")
    entry_close_ms = 1_790_000_000_000
    store.record_notification(
        "BTCUSDT_PERP.A|LONG A|ambiguous", recipient_key="recipient",
        contract_type="PERPETUAL", event_group="BTCUSDT_PERP.A|LONG A",
        fingerprint="ambiguous-fp", event_state="ACTIVE", direction="LONG",
        invalidation_level=99.0, pair="BTCUSDT", scenario_code="LONG_A",
        delivery_status="SENT", entry_reference=100.0,
        entry_reference_time_ms=entry_close_ms,
        signal_opened_at_ms=entry_close_ms,
        entry_reference_1h_open_time_ms=entry_close_ms - 3_600_000,
        entry_reference_type="BINANCE_FUTURES_LAST_CLOSED_1H_CLOSE",
        strategy_version="1.1.1-p3-shadow-clean",
        shadow_maker_fee_bps=2.0, shadow_taker_fee_bps=5.0,
        shadow_entry_execution_type="TAKER", shadow_exit_execution_type="TAKER",
        shadow_notional_usd=1_000.0,
    )
    active = store.active_notification_states(recipient_keys=["recipient"], contract_type="PERPETUAL")
    collision = Candle(
        open_time_ms=entry_close_ms + 1, close_time_ms=entry_close_ms + 3_600_000,
        open=100.0, high=102.1, low=98.9, close=100.5,
        volume=100.0, quote_volume=10_000.0, trades=10,
    )
    assert _record_signal_progress(store, active, {"BTCUSDT": [collision]}) == 1

    signal_id = store.signal_outcomes()[0]["signal_id"]
    expected = {
        "FIXED_TP_1_5R_STOP_1R_V1": "AMBIGUOUS_SAME_1H_BAR",
        "FIXED_TP_2R_STOP_1R_V1": "AMBIGUOUS_SAME_1H_BAR",
        "PARTIAL_50_TP_1_5R_BE_V1": "AMBIGUOUS_INITIAL_STOP_AND_TARGET",
    }
    for model, status in expected.items():
        result = store.latest_signal_outcome(
            signal_id, outcome_event="SHADOW_EXIT_PROGRESS", exit_model_version=model,
        )
        assert result["exit_status"] == status
        assert result["terminal"] is True
        assert result["gross_r"] is None
        assert "gross_realized_r" not in result


def test_taker_flow_status_distinguishes_missing_volume_and_hourly_gaps():
    from screener.models import Candle
    from screener.service import _taker_flow_status

    now_ms = 1_790_000_000_000
    base = Candle(
        open_time_ms=now_ms - 3_600_000,
        close_time_ms=now_ms - 3_000_001,
        open=1.0, high=1.1, low=0.9, close=1.0,
        volume=100.0, quote_volume=100.0, trades=10,
        taker_buy_base_volume=50.0, taker_buy_quote_volume=50.0,
    )
    missing = Candle(
        open_time_ms=base.open_time_ms + 300_000,
        close_time_ms=base.close_time_ms + 300_000,
        open=1.0, high=1.1, low=0.9, close=1.0,
        volume=100.0, quote_volume=100.0, trades=10,
    )
    assert _taker_flow_status([missing], now_ms=now_ms, max_age_ms=70 * 60_000) == "MISSING_TAKER_BUY_QUOTE_VOLUME"
    assert _taker_flow_status(
        [base, missing], now_ms=now_ms, max_age_ms=70 * 60_000,
        expected_count=2, interval_ms=300_000,
    ) == "MISSING_TAKER_BUY_QUOTE_VOLUME"
    assert _taker_flow_status(
        [base, base], now_ms=now_ms, max_age_ms=70 * 60_000,
        expected_count=2, interval_ms=300_000,
    ) == "DATA_GAP"


def test_shadow_fee_accounting_uses_actual_entry_and_exit_notionals_for_each_execution_pair():
    from screener.service import _shadow_fee_accounting

    expected = {
        ("MAKER", "MAKER"): (0.20, 0.203, 0.403, 1.4597),
        ("MAKER", "TAKER"): (0.20, 0.5075, 0.7075, 1.42925),
        ("TAKER", "MAKER"): (0.50, 0.203, 0.703, 1.4297),
        ("TAKER", "TAKER"): (0.50, 0.5075, 1.0075, 1.39925),
    }
    for (entry_type, exit_type), (entry_fee, exit_fee, total_fee, net_r) in expected.items():
        result = _shadow_fee_accounting(
            entry=100.0,
            exit_legs=[(1.0, 101.5)],
            risk_abs=1.0,
            direction="LONG",
            notional_usd=1_000.0,
            entry_fee_bps=2.0 if entry_type == "MAKER" else 5.0,
            exit_fee_bps=2.0 if exit_type == "MAKER" else 5.0,
            entry_execution_type=entry_type,
            exit_execution_type=exit_type,
        )
        assert result["entry_fee_usd"] == pytest.approx(entry_fee)
        assert result["exit_notional_usd"] == pytest.approx(1_015.0)
        assert result["exit_fee_usd"] == pytest.approx(exit_fee)
        assert result["total_fee_usd"] == pytest.approx(total_fee)
        assert result["gross_pnl_usd"] == pytest.approx(15.0)
        assert result["net_pnl_usd"] == pytest.approx(15.0 - total_fee)
        assert result["gross_r"] == pytest.approx(1.5)
        assert result["net_r"] == pytest.approx(net_r)
        assert result["execution_type_status"] == "ASSUMED"
        assert result["notional_assumption"] == "ASSUMED_FIXED_NOTIONAL"
        assert result["funding_included"] is False
        assert result["slippage_included"] is False


def test_shadow_fee_accounting_partial_exit_and_ambiguous_exit_are_explicit():
    from screener.service import _shadow_fee_accounting

    partial = _shadow_fee_accounting(
        entry=100.0,
        exit_legs=[(0.5, 101.5)],
        risk_abs=1.0,
        direction="LONG",
        notional_usd=1_000.0,
        entry_fee_bps=5.0,
        exit_fee_bps=5.0,
        entry_execution_type="TAKER",
        exit_execution_type="TAKER",
    )
    assert partial["exit_notional_usd"] == pytest.approx(507.5)
    assert partial["gross_pnl_usd"] == pytest.approx(7.5)
    assert partial["total_fee_usd"] == pytest.approx(0.75375)
    assert partial["net_pnl_usd"] == pytest.approx(6.74625)
    assert partial["gross_r"] == pytest.approx(0.75)
    assert partial["net_r"] == pytest.approx(0.674625)

    ambiguous = _shadow_fee_accounting(
        entry=100.0,
        exit_legs=None,
        risk_abs=1.0,
        direction="LONG",
        notional_usd=1_000.0,
        entry_fee_bps=5.0,
        exit_fee_bps=5.0,
        entry_execution_type="TAKER",
        exit_execution_type="TAKER",
    )
    assert ambiguous["entry_fee_usd"] == pytest.approx(0.5)
    assert ambiguous["exit_notional_usd"] is None
    assert ambiguous["exit_fee_usd"] is None
    assert ambiguous["total_fee_usd"] is None
    assert ambiguous["gross_pnl_usd"] is None
    assert ambiguous["net_pnl_usd"] is None
    assert ambiguous["fee_accounting_status"] == "AMBIGUOUS_EXIT_NOT_PRICED"


def test_shadow_fee_assumptions_are_frozen_when_signal_opens(tmp_path):
    from screener.models import Candle
    from screener.service import _record_signal_progress
    from screener.storage import Store

    store = Store(tmp_path / "frozen-fees")
    entry_close_ms = 1_790_000_000_000
    store.record_notification(
        "SOLUSDT_PERP.A|LONG A|frozen", recipient_key="recipient",
        contract_type="PERPETUAL", event_group="SOLUSDT_PERP.A|LONG A",
        fingerprint="frozen-fp", event_state="ACTIVE", direction="LONG",
        invalidation_level=99.0, pair="SOLUSDT", scenario_code="LONG_A",
        delivery_status="SENT", entry_reference=100.0,
        entry_reference_time_ms=entry_close_ms,
        signal_opened_at_ms=entry_close_ms,
        entry_reference_1h_open_time_ms=entry_close_ms - 3_600_000,
        entry_reference_type="BINANCE_FUTURES_LAST_CLOSED_1H_CLOSE",
        strategy_version="1.1.1-p3-shadow-clean",
        shadow_maker_fee_bps=2.0, shadow_taker_fee_bps=5.0,
        shadow_entry_execution_type="MAKER", shadow_exit_execution_type="MAKER",
        shadow_notional_usd=2_000.0,
    )
    opened = store.signal_outcomes()[0]
    assert opened["shadow_entry_execution_type"] == "MAKER"
    assert opened["shadow_notional_usd"] == 2_000.0
    active = store.active_notification_states(recipient_keys=["recipient"], contract_type="PERPETUAL")
    # A later notification retry may carry different metadata; the first
    # SIGNAL_OPENED marker, not the newest notification row, anchors the model.
    active[0]["shadow_maker_fee_bps"] = 8.0
    active[0]["shadow_taker_fee_bps"] = 9.0
    active[0]["shadow_entry_execution_type"] = "TAKER"
    active[0]["shadow_exit_execution_type"] = "TAKER"
    active[0]["shadow_notional_usd"] = 500.0
    candle = Candle(
        open_time_ms=entry_close_ms + 1, close_time_ms=entry_close_ms + 3_600_000,
        open=100.0, high=101.6, low=100.1, close=101.5,
        volume=100.0, quote_volume=10_000.0, trades=10,
    )

    _record_signal_progress(store, active, {"SOLUSDT": [candle]})

    signal_id = opened["signal_id"]
    tp15 = store.latest_signal_outcome(
        signal_id, outcome_event="SHADOW_EXIT_PROGRESS",
        exit_model_version="FIXED_TP_1_5R_STOP_1R_V1",
    )
    assert tp15["entry_execution_type"] == "MAKER"
    assert tp15["exit_execution_type"] == "MAKER"
    assert tp15["entry_fee_bps"] == 2.0
    assert tp15["exit_fee_bps"] == 2.0
    assert tp15["entry_notional_usd"] == 2_000.0
    assert tp15["entry_fee_usd"] == pytest.approx(0.4)
    assert tp15["exit_notional_usd"] == pytest.approx(2_030.0)
    assert tp15["exit_fee_usd"] == pytest.approx(0.406)
    assert tp15["total_fee_usd"] == pytest.approx(0.806)
    assert tp15["gross_pnl_usd"] == pytest.approx(30.0)
    assert tp15["net_pnl_usd"] == pytest.approx(29.194)
    assert tp15["net_r"] == pytest.approx(1.4597)
    assert tp15["fee_assumption_source"] == "SNAPSHOTTED_AT_SIGNAL_OPEN"


def test_shadow_progress_refuses_signal_without_frozen_execution_snapshot(tmp_path):
    from screener.models import Candle
    from screener.service import _record_signal_progress
    from screener.storage import Store

    store = Store(tmp_path / "missing-fee-snapshot")
    entry_time = 1_790_000_000_000
    store.record_notification(
        "BTCUSDT_PERP.A|LONG A|missing-snapshot", recipient_key="recipient",
        contract_type="PERPETUAL", event_group="BTCUSDT_PERP.A|LONG A",
        fingerprint="missing-snapshot-fp", event_state="ACTIVE", direction="LONG",
        invalidation_level=99.0, pair="BTCUSDT", scenario_code="LONG_A",
        delivery_status="SENT", entry_reference=100.0,
        entry_reference_time_ms=entry_time,
        signal_opened_at_ms=entry_time,
        entry_reference_1h_open_time_ms=entry_time - 3_600_000,
        entry_reference_type="BINANCE_FUTURES_LAST_CLOSED_1H_CLOSE",
        strategy_version="1.1.1-p3-shadow-clean",
    )
    active = store.active_notification_states(recipient_keys=["recipient"], contract_type="PERPETUAL")
    candle = Candle(
        open_time_ms=entry_time + 1, close_time_ms=entry_time + 3_600_000,
        open=100.0, high=101.6, low=100.1, close=101.5,
        volume=100.0, quote_volume=10_000.0, trades=10,
    )

    with pytest.raises(ValueError, match="incomplete execution snapshot"):
        _record_signal_progress(store, active, {"BTCUSDT": [candle]})

    assert not any(item["outcome_event"] == "SIGNAL_PROGRESS" for item in store.signal_outcomes())
    assert not any(item["outcome_event"] == "SHADOW_EXIT_PROGRESS" for item in store.signal_outcomes())


def test_short_signal_progress_uses_linear_entry_denominator_for_mfe_mae(tmp_path):
    from screener.models import Candle
    from screener.service import _record_signal_progress
    from screener.storage import Store

    store = Store(tmp_path / "data")
    store.record_notification(
        "BTCUSDT_PERP.A|SHORT A|1790000000000", recipient_key="recipient",
        contract_type="PERPETUAL", event_group="BTCUSDT_PERP.A|SHORT A",
        fingerprint="short-fp", event_state="ACTIVE", direction="SHORT",
        invalidation_level=101.0, pair="BTCUSDT", scenario_code="SHORT_A",
        delivery_status="SENT", entry_reference=100.0,
        entry_reference_time_ms=1_790_000_000_000,
        signal_opened_at_ms=1_790_000_000_000,
        entry_reference_1h_open_time_ms=1_789_996_400_000,
        entry_reference_type="BINANCE_FUTURES_LAST_CLOSED_1H_CLOSE",
        strategy_version="1.1.0-p0", shadow_maker_fee_bps=2.0,
        shadow_taker_fee_bps=5.0, shadow_entry_execution_type="TAKER",
        shadow_exit_execution_type="TAKER", shadow_notional_usd=1_000.0,
    )
    active = store.active_notification_states(recipient_keys=["recipient"], contract_type="PERPETUAL")
    candle = Candle(
        open_time_ms=1_790_003_600_000, close_time_ms=1_790_007_199_999,
        open=100.0, high=103.0, low=97.0, close=99.0,
        volume=100.0, quote_volume=10_000.0, trades=10,
    )

    assert _record_signal_progress(store, active, {"BTCUSDT": [candle]}) == 1
    progress = store.latest_signal_outcome(
        store.signal_outcomes()[0]["signal_id"], outcome_event="SIGNAL_PROGRESS"
    )
    assert abs(progress["mfe_pct"] - 3.0) < 1e-9
    assert abs(progress["mae_pct"] + 3.0) < 1e-9


def test_event_invalidation_checks_intermediate_closed_hourly_candles(tmp_path):
    from datetime import datetime, timezone
    from screener.models import Candle
    from screener.service import _event_invalidated

    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    latest_open = (now_ms // 3_600_000) * 3_600_000 - 3_600_000
    breach = Candle(
        open_time_ms=latest_open - 3_600_000, close_time_ms=latest_open - 1,
        open=100.0, high=101.0, low=97.0, close=98.0,
        volume=1.0, quote_volume=1.0, trades=1,
    )
    recovered = Candle(
        open_time_ms=latest_open, close_time_ms=latest_open + 3_599_999,
        open=99.0, high=103.0, low=98.5, close=102.0,
        volume=1.0, quote_volume=1.0, trades=1,
    )
    active = {
        "direction": "LONG", "invalidation_level": 99.0,
        "entry_reference_1h_open_time_ms": breach.open_time_ms - 3_600_000,
    }
    last = {
        "open_time_ms": recovered.open_time_ms,
        "close_time_ms": recovered.close_time_ms,
        "close": recovered.close,
    }

    invalidated, level, breach_close = _event_invalidated(last, active, [breach, recovered])

    assert invalidated is True
    assert level == 99.0
    assert breach_close == 98.0


def test_technical_for_symbol_passes_retest_max_age_to_long_and_short(monkeypatch):
    from types import SimpleNamespace
    import screener.service as service
    from screener.models import Candle

    seen = []
    fake_candles = [
        Candle(i * 3_600_000, i * 3_600_000 + 3_599_999, 100, 101, 99, 100, 1, 100, 10)
        for i in range(30)
    ]

    class FakeBinance:
        def resolve_symbol(self, _symbol):
            return "BTCUSDT"

        def fetch_candles(self, _symbol, interval, _limit):
            return fake_candles

    monkeypatch.setattr(service, "_context_4h", lambda *_args, **_kwargs: {"trend": "test"})
    monkeypatch.setattr(service, "higher_low", lambda *_args, **_kwargs: {"confirmed": False})
    monkeypatch.setattr(service, "breakout_and_retest", lambda _candles, side, **kwargs: seen.append((side, kwargs)) or {"confirmed": False})
    monkeypatch.setattr(service, "bearish_structure_break", lambda *_args, **_kwargs: {"confirmed": False})
    monkeypatch.setattr(service, "weak_bounce_rejection", lambda *_args, **_kwargs: {"confirmed": False})
    monkeypatch.setattr(service, "failed_breakout_rejection", lambda *_args, **_kwargs: {"confirmed": False})
    monkeypatch.setattr(service, "rising_1h", lambda *_args, **_kwargs: False)

    settings = SimpleNamespace(
        p1={"structure": {
            "swing_left_bars": 2, "swing_right_bars": 2,
            "pivot_lookback_bars": 60, "retest_lookback_bars": 8,
            "retest_max_age_bars": 3, "retest_atr_tolerance": 0.25,
            "retest_max_extension_atr": 2.0,
            "higher_low_max_age_bars": 24, "higher_low_min_rise_atr": 0.25,
            "higher_low_max_extension_atr": 2.0,
            "weak_rejection_wick_body_ratio": 0.75,
            "weak_rejection_atr_tolerance": 0.5,
            "failed_breakout_max_age_bars": 3,
        }, "scanner": {"fetch_15m_context": False}},
        binance_kline_limit=100,
        binance_fetch_orderbook=False,
        maker_fee_bps=2.0, taker_fee_bps=5.0,
        shadow_entry_execution_type="TAKER", shadow_exit_execution_type="TAKER",
        shadow_notional_usd=1_000.0,
    )

    service._technical_for_symbol(FakeBinance(), "BTCUSDT_PERP.A", settings)

    assert [side for side, _ in seen] == ["LONG", "SHORT"]
    assert all(call["retest_lookback"] == 8 for _, call in seen)
    assert all(call["retest_max_age_bars"] == 3 for _, call in seen)


def test_close_stop_shadow_models_ignore_wick_sweep_and_fill_at_1h_close(tmp_path):
    from screener.models import Candle
    from screener.service import _record_signal_progress
    from screener.storage import Store

    store = Store(tmp_path / "close-stop")
    entry_close_ms = 1_790_000_000_000
    store.record_notification(
        "SOLUSDT_PERP.A|LONG A|closestop", recipient_key="recipient",
        contract_type="PERPETUAL", event_group="SOLUSDT_PERP.A|LONG A",
        fingerprint="cs-fp", event_state="ACTIVE", direction="LONG",
        invalidation_level=99.0, pair="SOLUSDT", scenario_code="LONG A",
        delivery_status="SENT", entry_reference=100.0,
        entry_reference_time_ms=entry_close_ms,
        signal_opened_at_ms=entry_close_ms,
        entry_reference_1h_open_time_ms=entry_close_ms - 3_600_000,
        entry_reference_type="BINANCE_FUTURES_LAST_CLOSED_1H_CLOSE",
        strategy_version="1.1.4",
        shadow_maker_fee_bps=2.0, shadow_taker_fee_bps=5.0,
        shadow_entry_execution_type="TAKER", shadow_exit_execution_type="TAKER",
        shadow_notional_usd=1_000.0,
    )
    active = store.active_notification_states(recipient_keys=["recipient"], contract_type="PERPETUAL")
    # Bar 1 sweeps below 99.0 wick but closes at 99.5 (still valid on 1H close!).
    bar1 = Candle(
        open_time_ms=entry_close_ms + 1, close_time_ms=entry_close_ms + 3_600_000,
        open=100.1, high=100.4, low=98.8, close=99.5,
        volume=100.0, quote_volume=10_000.0, trades=10,
    )
    # Bar 2 rallies to hit 1.5R TP (101.5).
    bar2 = Candle(
        open_time_ms=bar1.open_time_ms + 3_600_000, close_time_ms=bar1.close_time_ms + 3_600_000,
        open=99.5, high=101.7, low=99.4, close=101.4,
        volume=100.0, quote_volume=10_000.0, trades=10,
    )
    assert _record_signal_progress(store, active, {"SOLUSDT": [bar1, bar2]}) == 2

    sid = store.signal_outcomes()[0]["signal_id"]
    wick_15 = store.latest_signal_outcome(sid, outcome_event="SHADOW_EXIT_PROGRESS", exit_model_version="FIXED_TP_1_5R_STOP_1R_V1")
    close_15 = store.latest_signal_outcome(sid, outcome_event="SHADOW_EXIT_PROGRESS", exit_model_version="FIXED_TP_1_5R_CLOSE_STOP_1R_V1")
    assert wick_15["exit_status"] == "STOP_HIT"
    assert wick_15["data_quality"]["stop_trigger_mode"] == "WICK_TOUCH"
    assert close_15["exit_status"] == "TARGET_HIT"
    assert close_15["gross_r"] == pytest.approx(1.5)
    assert close_15["data_quality"]["stop_trigger_mode"] == "CLOSE_BREACH"

    # First SIGNAL_PROGRESS bar captures entry-to-next-open slippage telemetry.
    first_prog = [
        item for item in store.signal_outcomes()
        if item["signal_id"] == sid and item["outcome_event"] == "SIGNAL_PROGRESS"
    ][0]
    assert first_prog["next_bar_open"] == pytest.approx(100.1)
    assert first_prog["entry_to_next_open_slippage_bps"] == pytest.approx(10.0)


def test_close_stop_fills_at_close_price_capturing_overshoot_beyond_1r(tmp_path):
    from screener.models import Candle
    from screener.service import _record_signal_progress
    from screener.storage import Store

    store = Store(tmp_path / "close-overshoot")
    entry_close_ms = 1_790_000_000_000
    store.record_notification(
        "AVAXUSDT_PERP.A|LONG A|overshoot", recipient_key="recipient",
        contract_type="PERPETUAL", event_group="AVAXUSDT_PERP.A|LONG A",
        fingerprint="os-fp", event_state="ACTIVE", direction="LONG",
        invalidation_level=99.0, pair="AVAXUSDT", scenario_code="LONG A",
        delivery_status="SENT", entry_reference=100.0,
        entry_reference_time_ms=entry_close_ms,
        signal_opened_at_ms=entry_close_ms,
        entry_reference_1h_open_time_ms=entry_close_ms - 3_600_000,
        entry_reference_type="BINANCE_FUTURES_LAST_CLOSED_1H_CLOSE",
        strategy_version="1.1.4",
        shadow_maker_fee_bps=2.0, shadow_taker_fee_bps=5.0,
        shadow_entry_execution_type="TAKER", shadow_exit_execution_type="TAKER",
        shadow_notional_usd=1_000.0,
    )
    active = store.active_notification_states(recipient_keys=["recipient"], contract_type="PERPETUAL")
    dump = Candle(
        open_time_ms=entry_close_ms + 1, close_time_ms=entry_close_ms + 3_600_000,
        open=100.0, high=100.1, low=97.0, close=97.5,
        volume=100.0, quote_volume=10_000.0, trades=10,
    )
    _record_signal_progress(store, active, {"AVAXUSDT": [dump]})
    sid = store.signal_outcomes()[0]["signal_id"]
    close_15 = store.latest_signal_outcome(sid, outcome_event="SHADOW_EXIT_PROGRESS", exit_model_version="FIXED_TP_1_5R_CLOSE_STOP_1R_V1")
    assert close_15["exit_status"] == "STOP_HIT"
    assert close_15["gross_r"] == pytest.approx(-2.5)
    assert close_15["net_r"] < -2.5


def test_partial_v2_reaches_terminal_tp2_and_v1_records_conservative_floor_on_ambiguous_tp_be(tmp_path):
    from screener.models import Candle
    from screener.service import _record_signal_progress
    from screener.storage import Store

    store = Store(tmp_path / "partial-v2")
    entry_close_ms = 1_790_000_000_000
    store.record_notification(
        "ETHUSDT_PERP.A|LONG A|pv2", recipient_key="recipient",
        contract_type="PERPETUAL", event_group="ETHUSDT_PERP.A|LONG A",
        fingerprint="pv2-fp", event_state="ACTIVE", direction="LONG",
        invalidation_level=99.0, pair="ETHUSDT", scenario_code="LONG A",
        delivery_status="SENT", entry_reference=100.0,
        entry_reference_time_ms=entry_close_ms,
        signal_opened_at_ms=entry_close_ms,
        entry_reference_1h_open_time_ms=entry_close_ms - 3_600_000,
        entry_reference_type="BINANCE_FUTURES_LAST_CLOSED_1H_CLOSE",
        strategy_version="1.1.4",
        shadow_maker_fee_bps=2.0, shadow_taker_fee_bps=5.0,
        shadow_entry_execution_type="TAKER", shadow_exit_execution_type="TAKER",
        shadow_notional_usd=1_000.0,
    )
    active = store.active_notification_states(recipient_keys=["recipient"], contract_type="PERPETUAL")
    bar1 = Candle(
        open_time_ms=entry_close_ms + 1, close_time_ms=entry_close_ms + 3_600_000,
        open=100.0, high=101.8, low=100.1, close=101.6,
        volume=100.0, quote_volume=10_000.0, trades=10,
    )
    bar2 = Candle(
        open_time_ms=bar1.open_time_ms + 3_600_000, close_time_ms=bar1.close_time_ms + 3_600_000,
        open=101.6, high=103.2, low=101.2, close=103.0,
        volume=100.0, quote_volume=10_000.0, trades=10,
    )
    _record_signal_progress(store, active, {"ETHUSDT": [bar1, bar2]})
    sid = store.signal_outcomes()[0]["signal_id"]
    pv1 = store.latest_signal_outcome(sid, outcome_event="SHADOW_EXIT_PROGRESS", exit_model_version="PARTIAL_50_TP_1_5R_BE_V1")
    pv2 = store.latest_signal_outcome(sid, outcome_event="SHADOW_EXIT_PROGRESS", exit_model_version="PARTIAL_50_TP_1_5R_BE_TP_3R_V2")
    assert pv1["exit_status"] == "PARTIAL_TP1_5R_BE_ACTIVE"
    assert pv1["conservative_floor_net_r"] == pytest.approx(0.649625)
    assert pv2["exit_status"] == "TARGET_2_HIT"
    assert pv2["terminal"] is True
    assert pv2["gross_r"] == pytest.approx(2.25)

    # Separate signal with TP1 and BE on same bar (no initial stop touch).
    store.record_notification(
        "LINKUSDT_PERP.A|LONG A|tpbe", recipient_key="recipient",
        contract_type="PERPETUAL", event_group="LINKUSDT_PERP.A|LONG A",
        fingerprint="tpbe-fp", event_state="ACTIVE", direction="LONG",
        invalidation_level=99.0, pair="LINKUSDT", scenario_code="LONG A",
        delivery_status="SENT", entry_reference=100.0,
        entry_reference_time_ms=entry_close_ms,
        signal_opened_at_ms=entry_close_ms,
        entry_reference_1h_open_time_ms=entry_close_ms - 3_600_000,
        entry_reference_type="BINANCE_FUTURES_LAST_CLOSED_1H_CLOSE",
        strategy_version="1.1.4",
        shadow_maker_fee_bps=2.0, shadow_taker_fee_bps=5.0,
        shadow_entry_execution_type="TAKER", shadow_exit_execution_type="TAKER",
        shadow_notional_usd=1_000.0,
    )
    active2 = [a for a in store.active_notification_states(recipient_keys=["recipient"], contract_type="PERPETUAL") if a["pair"] == "LINKUSDT"]
    tp_be_bar = Candle(
        open_time_ms=entry_close_ms + 1, close_time_ms=entry_close_ms + 3_600_000,
        open=100.0, high=101.6, low=99.9, close=100.2,
        volume=100.0, quote_volume=10_000.0, trades=10,
    )
    _record_signal_progress(store, active2, {"LINKUSDT": [tp_be_bar]})
    sid2 = next(o["signal_id"] for o in store.signal_outcomes() if o.get("symbol") == "LINKUSDT")
    amb = store.latest_signal_outcome(sid2, outcome_event="SHADOW_EXIT_PROGRESS", exit_model_version="PARTIAL_50_TP_1_5R_BE_V1")
    assert amb["exit_status"] == "AMBIGUOUS_TP_AND_BE_SAME_1H_BAR"
    assert amb["net_r"] is None
    assert amb["conservative_floor_net_r"] == pytest.approx(0.649625)


def test_stop_distance_guard_blocks_micro_stop_and_allows_normal_stop():
    from types import SimpleNamespace
    from screener.service import _stop_distance_ok

    settings = SimpleNamespace(
        maker_fee_bps=2.0, taker_fee_bps=5.0,
        shadow_entry_execution_type="TAKER", shadow_exit_execution_type="TAKER",
        p1={"structure": {"min_stop_distance_pct": 0.30, "max_round_trip_fee_r": 0.33}},
    )
    micro = ScenarioResult(
        symbol="XAUT", name="XAUT", scenario="LONG A — Trend Continuation",
        direction="LONG", checks=[], quality_flags=[], status="CONFIRMED_SIGNAL",
        technical={"last_closed_1h": {"close": 100.0}, "trend_retest_long": {"level": 99.94}},
    )
    normal = ScenarioResult(
        symbol="BTC", name="BTC", scenario="LONG A — Trend Continuation",
        direction="LONG", checks=[], quality_flags=[], status="CONFIRMED_SIGNAL",
        technical={"last_closed_1h": {"close": 100.0}, "trend_retest_long": {"level": 98.80}},
    )
    pengu = ScenarioResult(
        symbol="PENGU", name="PENGU", scenario="SHORT A — Trend Continuation",
        direction="SHORT", checks=[], quality_flags=[], status="CONFIRMED_SIGNAL",
        technical={"last_closed_1h": {"close": 1.0}, "trend_retest_short": {"level": 1.002876}},
    )
    ok_pengu, rp_pengu, fee_pengu = _stop_distance_ok(pengu, settings, entry_price=1.0)
    assert ok_pengu is False and rp_pengu == pytest.approx(0.2876) and fee_pengu > 0.33

    ok_micro, rp_micro, fee_micro = _stop_distance_ok(micro, settings)
    ok_norm, rp_norm, fee_norm = _stop_distance_ok(normal, settings)
    assert ok_micro is False and rp_micro == pytest.approx(0.06) and fee_micro > 0.50
    assert ok_norm is True and rp_norm == pytest.approx(1.2) and fee_norm < 0.10

    # The historical MONUSDT 0.3995% stop clears the 0.30% floor and fee-R cap.
    mon = ScenarioResult(
        symbol="MON", name="MON", scenario="LONG A — Trend Continuation",
        direction="LONG", checks=[], quality_flags=[], status="CONFIRMED_SIGNAL",
        technical={"last_closed_1h": {"close": 0.00751}, "trend_retest_long": {"level": 0.00748}},
    )
    ok_mon, rp_mon, fee_mon = _stop_distance_ok(mon, settings)
    assert ok_mon is True and rp_mon == pytest.approx(0.3994673768) and fee_mon < 0.33

    sui = ScenarioResult(
        symbol="SUI", name="SUI", scenario="SHORT A — Trend Continuation",
        direction="SHORT", checks=[], quality_flags=[], status="CONFIRMED_SIGNAL",
        technical={"last_closed_1h": {"close": 100.0}, "trend_retest_short": {"level": 100.6019}},
    )
    ok_sui, rp_sui, fee_sui = _stop_distance_ok(sui, settings, entry_price=100.0)
    assert ok_sui is True and rp_sui == pytest.approx(0.6019) and fee_sui < 0.50


def test_5m_intrabar_disambiguation_resolves_wick_exits_and_caches_complete_hour(tmp_path):
    from screener.models import Candle
    from screener.service import _record_signal_progress
    from screener.storage import Store

    store = Store(tmp_path / "probe-5m")
    entry_close_ms = (1_790_000_000_000 // 3_600_000) * 3_600_000 + 3_599_999
    store.record_notification(
        "NEARUSDT_PERP.A|SHORT A|5mprobe", recipient_key="recipient",
        contract_type="PERPETUAL", event_group="NEARUSDT_PERP.A|SHORT A",
        fingerprint="5m-fp", event_state="ACTIVE", direction="SHORT",
        invalidation_level=101.0, pair="NEARUSDT", scenario_code="SHORT A",
        delivery_status="SENT", entry_reference=100.0,
        entry_reference_time_ms=entry_close_ms,
        signal_opened_at_ms=entry_close_ms,
        entry_reference_1h_open_time_ms=entry_close_ms - 3_600_000,
        entry_reference_type="BINANCE_FUTURES_LAST_CLOSED_1H_CLOSE",
        strategy_version="1.1.4",
        shadow_maker_fee_bps=2.0, shadow_taker_fee_bps=5.0,
        shadow_entry_execution_type="TAKER", shadow_exit_execution_type="TAKER",
        shadow_notional_usd=1_000.0,
    )
    active = store.active_notification_states(recipient_keys=["recipient"], contract_type="PERPETUAL")
    bar_1h = Candle(
        open_time_ms=entry_close_ms + 1, close_time_ms=entry_close_ms + 3_600_000,
        open=100.0, high=101.5, low=97.8, close=100.2,
        volume=100.0, quote_volume=10_000.0, trades=10,
    )
    calls = []

    class FakeBinance:
        def fetch_candles(self, symbol, interval, limit=24, *, start_time_ms=None, end_time_ms=None, min_candles=20, allow_stale=False):
            calls.append((symbol, interval, start_time_ms, end_time_ms, min_candles))
            # The first 5m bar reaches TP without reaching break-even; the
            # second bar subsequently retraces through break-even/stop.
            bars = [
                Candle(start_time_ms, start_time_ms + 299_999, 100.0, 99.9, 97.8, 98.2, 10, 1000, 1),
                Candle(start_time_ms + 300_000, start_time_ms + 599_999, 98.2, 101.5, 98.1, 100.2, 10, 1000, 1),
            ]
            for index in range(2, 12):
                opened = start_time_ms + index * 300_000
                bars.append(Candle(opened, opened + 299_999, 100.0, 100.1, 99.9, 100.0, 10, 1000, 1))
            return bars

    _record_signal_progress(
        store, active, {"NEARUSDT": [bar_1h]},
        binance_client=FakeBinance(), resolve_ambiguous_with_5m=True,
    )
    sid = store.signal_outcomes()[0]["signal_id"]
    r15 = store.latest_signal_outcome(sid, outcome_event="SHADOW_EXIT_PROGRESS", exit_model_version="FIXED_TP_1_5R_STOP_1R_V1")
    pv1 = store.latest_signal_outcome(sid, outcome_event="SHADOW_EXIT_PROGRESS", exit_model_version="PARTIAL_50_TP_1_5R_BE_V1")
    assert r15["exit_status"] == "TARGET_HIT"
    assert r15["intrabar_5m_resolution"] == "TARGET_FIRST"
    assert r15["intrabar_5m_bar_count"] == 12
    assert pv1["exit_status"] == "BREAKEVEN_STOP_HIT"
    assert pv1["intrabar_5m_resolution"] == "BE_AFTER_TP"
    # The twelve 5m bars are fetched once and reused across all exit models.
    assert len(calls) == 1
    assert all(call[1] == "5m" and call[4] == 12 for call in calls)


def test_archive_universe_candles_1h_reuses_cached_and_deduplicates_non_candidates(tmp_path):
    from datetime import datetime, timezone
    from screener.models import Candle
    from screener.service import _archive_universe_candles_1h
    from screener.storage import Store

    store = Store(tmp_path / "uni-candles")
    as_of = datetime(2026, 12, 18, 12, 5, 0, tzinfo=timezone.utc)
    open_ms = int(datetime(2026, 12, 18, 11, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
    close_ms = open_ms + 3_600_000 - 1
    c_btc = Candle(open_ms, close_ms, 47000, 47200, 46900, 47100, 100, 4_700_000, 50, 50, 2_350_000)
    c_eth = Candle(open_ms, close_ms, 2500, 2520, 2490, 2510, 200, 500_000, 50, 100, 250_000)
    enriched, _ = analyze_universe([
        MarketRow(symbol="BTC", name="BTC", oi_usd=1e9, volume24_usd=1e9, market_cap_usd=1e11),
        MarketRow(symbol="ETH", name="ETH", oi_usd=1e7, volume24_usd=1e7, market_cap_usd=1e10),
    ], {"thresholds": {}})
    fetches = []

    class FakeBinance:
        def resolve_symbol(self, sym):
            return sym + "USDT"

        def fetch_candles(self, sym, interval, limit=25, *, min_candles=20):
            fetches.append((sym, interval, limit, min_candles))
            return [c_eth]

    first = _archive_universe_candles_1h(
        store, FakeBinance(), enriched,
        {"BTC": [c_btc]}, {"BTC": {"binance_symbol": "BTCUSDT"}},
        as_of=as_of,
    )
    second = _archive_universe_candles_1h(
        store, FakeBinance(), enriched,
        {"BTC": [c_btc]}, {"BTC": {"binance_symbol": "BTCUSDT"}},
        as_of=as_of,
    )
    assert first == 2
    assert second == 0
    assert fetches == [("ETHUSDT", "1h", 5, 1)]
    stored = store.universe_candles_1h()
    assert [(r["symbol"], r["quality_clean"]) for r in stored] == [
        ("BTCUSDT", True), ("ETHUSDT", False),
    ]


def test_signal_warnings_flags_tight_stop_fee_drag():
    from screener.telegram import _signal_warnings

    market = MarketRow(symbol="XAUTUSDT_PERP", name="XAUT", price=100.0)
    enriched, _ = analyze_universe([market], {"thresholds": {}})
    result = ScenarioResult(
        symbol=market.symbol, name=market.name, scenario="LONG A — Trend Continuation",
        direction="LONG", checks=[Check("P1", True, "pass", "rule")],
        quality_flags=[], status="CONFIRMED_SIGNAL",
    )
    warnings = _signal_warnings(
        result, enriched[0],
        {"last_closed_1h": {"close": 100.0}, "trend_retest_long": {"level": 99.6}},
    )
    assert any("Узкий стоп" in w for w in warnings)


def test_signal_progress_excludes_hourly_candles_opened_before_notification(tmp_path):
    from screener.models import Candle
    from screener.service import _record_signal_progress
    from screener.storage import Store

    store = Store(tmp_path / "post-notification-window")
    entry_close_ms = 1_790_000_000_000
    opened_at_ms = entry_close_ms + 3_600_000 + 30_000
    store.record_notification(
        "BTCUSDT_PERP.A|LONG A|post-send", recipient_key="recipient",
        contract_type="PERPETUAL", event_group="BTCUSDT_PERP.A|LONG A",
        fingerprint="post-send-fp", event_state="ACTIVE", direction="LONG",
        invalidation_level=99.0, pair="BTCUSDT", scenario_code="LONG_A",
        delivery_status="SENT", entry_reference=100.0,
        entry_reference_time_ms=entry_close_ms,
        entry_reference_1h_open_time_ms=entry_close_ms - 3_600_000,
        entry_reference_type="BINANCE_FUTURES_LAST_CLOSED_1H_CLOSE",
        signal_opened_at_ms=opened_at_ms,
        shadow_maker_fee_bps=2.0, shadow_taker_fee_bps=5.0,
        shadow_entry_execution_type="TAKER", shadow_exit_execution_type="TAKER",
        shadow_notional_usd=1_000.0,
    )
    active = store.active_notification_states(recipient_keys=["recipient"], contract_type="PERPETUAL")
    before_send = Candle(
        entry_close_ms + 3_600_000, entry_close_ms + 7_199_999,
        100.0, 110.0, 90.0, 105.0, 100.0, 10_000.0, 10,
    )
    after_send = Candle(
        entry_close_ms + 7_200_000, entry_close_ms + 10_799_999,
        100.0, 103.0, 98.0, 101.0, 100.0, 10_000.0, 10,
    )

    assert _record_signal_progress(store, active, {"BTCUSDT": [before_send, after_send]}) == 1
    signal_id = store.signal_outcomes()[0]["signal_id"]
    progress = store.latest_signal_outcome(signal_id, outcome_event="SIGNAL_PROGRESS")
    assert progress["as_of_1h_open_time_ms"] == after_send.open_time_ms
    assert progress["mfe_pct"] == pytest.approx(3.0)
    assert progress["mae_pct"] == pytest.approx(-2.0)
    assert progress["data_quality"]["pre_signal_1h_bars_excluded"] is True
    assert progress["data_quality"]["measurement_start_at_ms"] == opened_at_ms


def test_confirmed_signal_is_suppressed_when_current_market_price_crossed_invalidation(monkeypatch, tmp_path):
    from datetime import datetime, timezone
    import screener.service as service
    from screener.models import Check, MarketRow, ScenarioResult
    from screener.metrics import analyze_universe
    from screener.storage import Store

    market = MarketRow(symbol="BTCUSDT_PERP.A", name="Bitcoin", price=100.0)
    rows, _ = analyze_universe([market], {"thresholds": {}})
    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    hour_open = (now_ms // 3_600_000) * 3_600_000 - 3_600_000
    result = ScenarioResult(
        symbol=market.symbol, name=market.name, scenario="LONG A — Trend Continuation",
        direction="LONG", checks=[Check(f"P1 {i}", True, "pass", "required") for i in range(6)],
        quality_flags=[], status="CONFIRMED_SIGNAL",
        technical={
            "binance_symbol": "BTCUSDT",
            "trend_retest_long": {"confirmed": True, "level": 99.0, "retest_open_time_ms": hour_open - 3_600_000},
            "last_closed_1h": {
                "open_time_ms": hour_open, "close_time_ms": hour_open + 3_599_999,
                "open": 100.0, "high": 101.0, "low": 98.0, "close": 100.0,
            },
        },
    )

    class NoSendTelegram:
        def __init__(self, *_args):
            self.configured = True
            self.chat_ids = ["chat"]

        def send(self, *_args, **_kwargs):
            raise AssertionError("Signal crossed invalidation and must not be sent")

    monkeypatch.setattr(service, "TelegramClient", NoSendTelegram)
    settings = SimpleNamespace(
        telegram_bot_token="token", telegram_chat_ids=["chat"], maker_fee_bps=2.0,
        taker_fee_bps=5.0, shadow_entry_execution_type="TAKER",
        shadow_exit_execution_type="TAKER", shadow_notional_usd=1_000.0,
    )
    class CrossedBinanceQuote:
        def fetch_book_ticker(self, _symbol):
            return {
                "best_bid": 98.8, "best_ask": 98.9,
                "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
                "event_time_ms": int(datetime.now(timezone.utc).timestamp()*1000),
                "source": "BINANCE_USDM_BOOK_TICKER",
            }

    outcomes = service._collect_notifications(
        [result], rows, settings, Store(tmp_path / "crossed-stop"), True, False,
        binance_client=CrossedBinanceQuote(),
    )
    assert len(outcomes) == 1
    assert outcomes[0]["suppressed"] is True
    assert outcomes[0]["reason"] == "PRE_SEND_PRICE_GUARD"


def test_signal_entry_metadata_prefers_directional_binance_quote_over_stale_hour_close():
    from datetime import datetime, timezone
    from types import SimpleNamespace
    from screener.models import ScenarioResult
    from screener.service import _signal_entry_metadata

    fetched_at = datetime.now(timezone.utc)
    quote_ms = int(fetched_at.timestamp() * 1000)
    result = ScenarioResult(
        symbol="BTCUSDT_PERP.A", name="Bitcoin", scenario="LONG A",
        direction="LONG", checks=[], quality_flags=[], status="CONFIRMED_SIGNAL",
        technical={
            "last_closed_1h": {
                "open_time_ms": quote_ms - 3_600_000,
                "close_time_ms": quote_ms - 1,
                "close": 100.0,
            },
            "pre_send_market_price": 101.2,
            "pre_send_market_price_source": "BINANCE_BEST_ASK",
            "pre_send_market_price_at_ms": quote_ms,
        },
    )
    settings = SimpleNamespace(
        maker_fee_bps=2.0, taker_fee_bps=5.0,
        shadow_entry_execution_type="TAKER", shadow_exit_execution_type="TAKER",
        shadow_notional_usd=1_000.0,
    )

    metadata = _signal_entry_metadata(result, settings, fetched_at=fetched_at)
    assert metadata["entry_reference"] == pytest.approx(101.2)
    assert metadata["entry_reference_time_ms"] == quote_ms
    assert metadata["entry_reference_type"] == "BINANCE_USDM_BEST_ASK_QUOTE_AT_SIGNAL"
    assert metadata["pre_send_market_price_source"] == "BINANCE_BEST_ASK"
    assert metadata["signal_opened_at_ms"] >= quote_ms


def test_5m_resolver_distinguishes_tp2_before_be_from_same_5m_collision():
    from screener.models import Candle
    from screener.service import _resolve_ambiguous_bar_with_5m

    hour_open = (1_790_000_000_000 // 3_600_000) * 3_600_000
    hour = Candle(
        hour_open, hour_open + 3_599_999, 100.0, 103.0, 96.0, 100.0,
        100.0, 10_000.0, 10,
    )

    class FakeBinance:
        def __init__(self, collide: bool):
            self.collide = collide

        def fetch_candles(self, _symbol, _interval, **kwargs):
            start = kwargs["start_time_ms"]
            first_high = 100.1 if self.collide else 99.9
            bars = [Candle(start, start + 299_999, 100.0, first_high, 96.8, 97.0, 10, 1000, 1)]
            for index in range(1, 12):
                opened = start + index * 300_000
                bars.append(Candle(opened, opened + 299_999, 97.0, 97.1, 96.9, 97.0, 10, 1000, 1))
            return bars

    # For SHORT: TP1=98.5 and TP2=97 are reached before the later break-even retrace.
    assert _resolve_ambiguous_bar_with_5m(
        FakeBinance(False), "BTCUSDT", hour, "SHORT",
        target=98.5, target_2=97.0, stop=101.0, be_level=100.0,
    ) == ("TARGET_2_FIRST", 12)
    assert _resolve_ambiguous_bar_with_5m(
        FakeBinance(True), "BTCUSDT", hour, "SHORT",
        target=98.5, target_2=97.0, stop=101.0, be_level=100.0,
    ) == ("STILL_AMBIGUOUS_TP2_BE", 12)


def test_clean_start_progress_rejects_signal_without_notification_open_timestamp(tmp_path):
    from screener.models import Candle
    from screener.service import _record_signal_progress
    from screener.storage import Store

    store = Store(tmp_path / "missing-open-timestamp")
    entry_time = 1_790_000_000_000
    store.record_notification(
        "BTCUSDT_PERP.A|LONG A|missing-open-time", recipient_key="recipient",
        contract_type="PERPETUAL", event_group="BTCUSDT_PERP.A|LONG A",
        fingerprint="missing-open-time-fp", event_state="ACTIVE", direction="LONG",
        invalidation_level=99.0, pair="BTCUSDT", scenario_code="LONG_A",
        delivery_status="SENT", entry_reference=100.0,
        entry_reference_time_ms=entry_time,
        entry_reference_1h_open_time_ms=entry_time - 3_600_000,
        entry_reference_type="BINANCE_FUTURES_LAST_CLOSED_1H_CLOSE",
        shadow_maker_fee_bps=2.0, shadow_taker_fee_bps=5.0,
        shadow_entry_execution_type="TAKER", shadow_exit_execution_type="TAKER",
        shadow_notional_usd=1_000.0,
    )
    active = store.active_notification_states(recipient_keys=["recipient"], contract_type="PERPETUAL")
    candle = Candle(
        open_time_ms=entry_time + 1, close_time_ms=entry_time + 3_600_000,
        open=100.0, high=101.6, low=100.1, close=101.5,
        volume=100.0, quote_volume=10_000.0, trades=10,
    )

    with pytest.raises(ValueError, match="missing signal_opened_at_ms"):
        _record_signal_progress(store, active, {"BTCUSDT": [candle]})

    assert not any(item["outcome_event"] == "SIGNAL_PROGRESS" for item in store.signal_outcomes())
    assert not any(item["outcome_event"] == "SHADOW_EXIT_PROGRESS" for item in store.signal_outcomes())


def test_signal_progress_reconstructs_post_notification_part_of_first_hour(tmp_path):
    """A signal opened mid-hour must include the remaining closed 5m path."""
    from datetime import datetime, timezone
    from screener.models import Candle
    from screener.service import _record_signal_progress
    from screener.storage import Store

    store = Store(tmp_path / "partial-first-hour")
    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    hour_open = (now_ms // 3_600_000 - 2) * 3_600_000
    opened_at = hour_open + 12 * 60_000 + 10_000
    entry_time = hour_open + 10 * 60_000
    store.record_notification(
        "BTCUSDT_PERP.A|LONG A|first-partial-hour", recipient_key="r",
        contract_type="PERPETUAL", event_group="BTCUSDT_PERP.A|LONG A",
        fingerprint="first-hour", event_state="ACTIVE", direction="LONG",
        invalidation_level=99.0, pair="BTCUSDT", scenario_code="LONG A",
        delivery_status="SENT", entry_reference=100.0,
        entry_reference_time_ms=entry_time, signal_opened_at_ms=opened_at,
        entry_reference_1h_open_time_ms=hour_open - 3_600_000,
        entry_reference_type="BINANCE_USDM_BEST_ASK_QUOTE_AT_SIGNAL",
        shadow_maker_fee_bps=2.0, shadow_taker_fee_bps=5.0,
        shadow_entry_execution_type="TAKER", shadow_exit_execution_type="TAKER",
        shadow_notional_usd=1000.0,
    )
    active = store.active_notification_states(recipient_keys=["r"], contract_type="PERPETUAL")
    partial = Candle(hour_open, hour_open + 3_599_999, 100, 106, 98, 104, 100, 10000, 10)

    class FakeBinance:
        def fetch_candles(self, symbol, interval, *, limit, start_time_ms, end_time_ms, min_candles, allow_stale):
            assert symbol == "BTCUSDT" and interval == "5m"
            # The first 5m bar opened before notification and must be excluded.
            bars = []
            for index in range(9):
                opened = hour_open + (15 + index * 5) * 60_000
                high = 102.0 if index == 1 else 101.0
                low = 98.5 if index == 0 else 99.0
                bars.append(Candle(opened, opened + 299_999, 100.0, high, low, 100.5, 1, 1, 1))
            return bars

    written = _record_signal_progress(
        store, active, {"BTCUSDT": [partial]}, binance_client=FakeBinance(),
        resolve_ambiguous_with_5m=True,
    )
    assert written >= 1
    signal_id = store.signal_outcomes()[0]["signal_id"]
    progress = store.latest_signal_outcome(signal_id, outcome_event="SIGNAL_PROGRESS")
    assert progress["as_of_1h_open_time_ms"] == hour_open
    assert progress["mfe_pct"] == pytest.approx(2.0)
    assert progress["mae_pct"] == pytest.approx(-1.5)
    first_post_signal_bar_open = hour_open + 15 * 60_000
    assert progress["first_touch_invalidation_at_ms"] == first_post_signal_bar_open
    assert progress["first_touch_invalidation_time_precision"] == "WITHIN_5M_BAR_UNKNOWN"
    assert progress["data_quality"]["path_resolution"] == "5M_POST_SIGNAL"
    shadow = store.latest_signal_outcome(
        signal_id, outcome_event="SHADOW_EXIT_PROGRESS",
        exit_model_version="FIXED_TP_1_5R_STOP_1R_V1",
    )
    assert shadow["exit_status"] == "STOP_HIT"
    assert shadow["intrabar_5m_resolution"] == "STOP_FIRST"
    assert shadow["data_quality"]["path_resolution"] == "5M_POST_SIGNAL"


def test_taker_flow_allows_zero_volume_subbar_when_hourly_total_is_positive():
    from datetime import datetime, timezone
    from screener.models import Candle
    from screener.service import _taker_flow_imbalance, _taker_flow_status

    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    start = now_ms // 300_000 * 300_000 - 12 * 300_000
    bars = [
        Candle(start + i * 300_000, start + i * 300_000 + 299_999,
               1, 1, 1, 1, 0 if i == 0 else 10, 0 if i == 0 else 100,
               0 if i == 0 else 1, 0, 0 if i == 0 else 50)
        for i in range(12)
    ]
    assert _taker_flow_status(bars, now_ms=now_ms, max_age_ms=70 * 60_000,
                              expected_count=12, interval_ms=300_000) == "AVAILABLE"
    assert _taker_flow_imbalance(bars) == pytest.approx(0.0)


def test_signal_warning_stop_distance_uses_immutable_entry_reference_not_recipient_quote():
    from screener.telegram import _signal_warnings

    market = MarketRow(symbol="XAUTUSDT_PERP", name="XAUT", price=105.0)
    enriched, _ = analyze_universe([market], {"thresholds": {}})
    result = ScenarioResult(
        symbol=market.symbol, name=market.name, scenario="LONG A — Trend Continuation",
        direction="LONG", checks=[Check("P1", True, "pass", "rule")],
        quality_flags=[], status="CONFIRMED_SIGNAL",
    )
    warnings = _signal_warnings(
        result, enriched[0], {
            "last_closed_1h": {"close": 100.0},
            "pre_send_market_price": 100.0,
            "pre_send_delivery_market_price": 105.0,
            "trend_retest_long": {"level": 99.6},
        },
    )
    assert any("Узкий стоп: 0,40%" in warning for warning in warnings)


def test_signal_progress_late_hour_send_records_no_remainder_diagnostic(tmp_path):
    """A :58 send has zero eligible 5m bars in the same hour, not a silent loss."""
    from datetime import datetime, timezone
    from screener.models import Candle
    from screener.service import _record_signal_progress
    from screener.storage import Store

    store = Store(tmp_path / "late-hour-no-remainder")
    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    hour_open = (now_ms // 3_600_000 - 2) * 3_600_000
    # The signal timestamp is exactly the inclusive final millisecond of the
    # 1H candle; it must still be associated with that partial-hour anchor.
    opened_at = hour_open + 3_599_999
    entry_time = hour_open + 55 * 60_000
    store.record_notification(
        "BTCUSDT_PERP.A|LONG A|late-hour", recipient_key="r", contract_type="PERPETUAL",
        event_group="BTCUSDT_PERP.A|LONG A", fingerprint="late-hour", event_state="ACTIVE",
        direction="LONG", invalidation_level=99.0, pair="BTCUSDT", scenario_code="LONG A",
        delivery_status="SENT", entry_reference=100.0, entry_reference_time_ms=entry_time,
        signal_opened_at_ms=opened_at, entry_reference_1h_open_time_ms=hour_open-3_600_000,
        entry_reference_type="BINANCE_USDM_BEST_ASK_QUOTE_AT_SIGNAL", shadow_maker_fee_bps=2.0,
        shadow_taker_fee_bps=5.0, shadow_entry_execution_type="TAKER",
        shadow_exit_execution_type="TAKER", shadow_notional_usd=1000.0,
    )
    active = store.active_notification_states(recipient_keys=["r"], contract_type="PERPETUAL")
    partial = Candle(hour_open, hour_open+3_599_999, 100, 101, 99.5, 100.5, 10, 1000, 1)

    class EmptyBinance:
        def fetch_candles(self, *args, **kwargs):
            assert kwargs["min_candles"] == 1
            return []

    _record_signal_progress(store, active, {"BTCUSDT": [partial]}, binance_client=EmptyBinance())
    outcomes = store.signal_outcomes()
    diagnostic = next(x for x in outcomes if x["outcome_event"] == "SIGNAL_PROGRESS_DIAGNOSTIC")
    assert diagnostic["diagnostic_status"] == "NO_POST_SIGNAL_5M_REMAINDER"
    assert diagnostic["expected_post_signal_5m_bars"] == 0
    assert not any(x["outcome_event"] == "SIGNAL_PROGRESS" for x in outcomes)


def test_signal_progress_partial_hour_gap_is_explicit_data_gap(tmp_path):
    """Missing expected post-send 5m bars must be visible, not silently skipped."""
    from datetime import datetime, timezone
    from screener.models import Candle
    from screener.service import _record_signal_progress
    from screener.storage import Store

    store = Store(tmp_path / "partial-hour-data-gap")
    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    hour_open = (now_ms // 3_600_000 - 2) * 3_600_000
    opened_at = hour_open + 12 * 60_000 + 10_000
    entry_time = hour_open + 10 * 60_000
    store.record_notification(
        "BTCUSDT_PERP.A|LONG A|gap", recipient_key="r", contract_type="PERPETUAL",
        event_group="BTCUSDT_PERP.A|LONG A", fingerprint="gap", event_state="ACTIVE",
        direction="LONG", invalidation_level=99.0, pair="BTCUSDT", scenario_code="LONG A",
        delivery_status="SENT", entry_reference=100.0, entry_reference_time_ms=entry_time,
        signal_opened_at_ms=opened_at, entry_reference_1h_open_time_ms=hour_open-3_600_000,
        entry_reference_type="BINANCE_USDM_BEST_ASK_QUOTE_AT_SIGNAL", shadow_maker_fee_bps=2.0,
        shadow_taker_fee_bps=5.0, shadow_entry_execution_type="TAKER",
        shadow_exit_execution_type="TAKER", shadow_notional_usd=1000.0,
    )
    active = store.active_notification_states(recipient_keys=["r"], contract_type="PERPETUAL")
    partial = Candle(hour_open, hour_open+3_599_999, 100, 101, 99.5, 100.5, 10, 1000, 1)

    class GappedBinance:
        def fetch_candles(self, *args, **kwargs):
            start = (opened_at // 300_000 + 1) * 300_000
            # Only first of the nine required bars is returned.
            return [Candle(start, start+299_999, 100, 101, 99.5, 100.5, 1, 100, 1)]

    _record_signal_progress(store, active, {"BTCUSDT": [partial]}, binance_client=GappedBinance())
    diagnostic = next(x for x in store.signal_outcomes() if x["outcome_event"] == "SIGNAL_PROGRESS_DIAGNOSTIC")
    assert diagnostic["diagnostic_status"] == "DATA_GAP"
    assert diagnostic["expected_post_signal_5m_bars"] == 9
    assert not any(x["outcome_event"] == "SIGNAL_PROGRESS" for x in store.signal_outcomes())


def test_signal_progress_missing_first_hour_anchor_is_explicit_data_gap(tmp_path):
    from datetime import datetime, timezone
    from screener.models import Candle
    from screener.service import _record_signal_progress
    from screener.storage import Store

    store = Store(tmp_path / "missing-first-hour-anchor")
    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    hour_open = (now_ms // 3_600_000 - 2) * 3_600_000
    opened_at = hour_open + 20 * 60_000
    entry_time = hour_open + 10 * 60_000
    store.record_notification(
        "BTCUSDT_PERP.A|LONG A|missing-hour", recipient_key="r", contract_type="PERPETUAL",
        event_group="BTCUSDT_PERP.A|LONG A", fingerprint="missing-hour", event_state="ACTIVE",
        direction="LONG", invalidation_level=99.0, pair="BTCUSDT", scenario_code="LONG A",
        delivery_status="SENT", entry_reference=100.0, entry_reference_time_ms=entry_time,
        signal_opened_at_ms=opened_at, entry_reference_1h_open_time_ms=hour_open-3_600_000,
        entry_reference_type="BINANCE_USDM_BEST_ASK_QUOTE_AT_SIGNAL", shadow_maker_fee_bps=2.0,
        shadow_taker_fee_bps=5.0, shadow_entry_execution_type="TAKER",
        shadow_exit_execution_type="TAKER", shadow_notional_usd=1000.0,
    )
    active = store.active_notification_states(recipient_keys=["r"], contract_type="PERPETUAL")
    # The containing hour is absent; only the next complete 1H bar is present.
    next_hour = Candle(hour_open+3_600_000, hour_open+7_199_999, 100, 101, 99.5, 100.5, 10, 1000, 1)
    _record_signal_progress(store, active, {"BTCUSDT": [next_hour]})
    diagnostic = next(x for x in store.signal_outcomes() if x["outcome_event"] == "SIGNAL_PROGRESS_DIAGNOSTIC")
    assert diagnostic["diagnostic_status"] == "DATA_GAP"
    assert "1H candle containing" in diagnostic["diagnostic_detail"]


def test_signal_open_telemetry_persists_descriptive_entry_and_market_context_only():
    from datetime import datetime, timezone
    from screener.service import _signal_open_telemetry

    sent_at = datetime(2026, 12, 19, 12, 0, tzinfo=timezone.utc)
    anchor_ms = int(datetime(2026, 12, 19, 11, 0, tzinfo=timezone.utc).timestamp() * 1000)
    result = ScenarioResult(
        symbol="BTCUSDT_PERP", name="Bitcoin", scenario="LONG B — Spot Accumulation",
        direction="LONG", checks=[], quality_flags=[], status="CONFIRMED_SIGNAL",
        technical={
            "last_closed_1h": {"close": 100.0, "close_time_ms": anchor_ms + 3_599_999},
            "pre_send_market_price": 101.0,
            "pre_send_market_price_at_ms":anchor_ms+3600000,
            "send_attempt_at_ms":anchor_ms+3600000,
            "pre_send_market_price_source": "BINANCE_BEST_ASK",
            "higher_low": {
                "latest_low": 90.0, "latest_open_time_ms": anchor_ms,
                "confirmation_close_time_ms":anchor_ms+3599999,
                "extension_atr": 1.4, "atr14": 11.0 / 1.4,
            },
            "market_context": {
                "futures_flow_1h": 0.2, "spot_flow_1h": -0.1,
                "spot_flow_window_open_time_ms": anchor_ms,
                "futures_flow_last_closed_1h_open_time_ms": anchor_ms,
                "spot_status": "AVAILABLE", "spot_flow_status": "AVAILABLE",
                "oi_history_status": "AVAILABLE", "oi_latest_usd": "25000000",
                "funding_events": [
                    {"fundingTime": anchor_ms, "fundingRate": "0.0001", "markPrice": "100", "rateType": "Regular"}
                ],
            },
        },
    )
    settings = SimpleNamespace(
        maker_fee_bps=2.0, taker_fee_bps=5.0,
        shadow_entry_execution_type="TAKER", shadow_exit_execution_type="TAKER",
        shadow_notional_usd=1000.0,
    )
    telemetry = _signal_open_telemetry(
        result, settings, fetched_at=sent_at,
        active_sibling_count=2, sibling_scenarios=["LONG A", "LONG D", "LONG A"],
    )
    assert telemetry["extension_atr_at_sent"] == 1.4
    assert telemetry["structure_age_minutes_at_sent"] == pytest.approx(1/60000)
    assert telemetry["structure_age_anchor"] == "confirmation_close"
    assert telemetry["structure_identity_anchor_ms"] == anchor_ms
    assert telemetry["drift_r_at_sent"] == pytest.approx(1.0 / 11.0)
    assert telemetry["spot_vs_futures_flow_conflict_1h"] is True
    assert telemetry["spot_unavailable_at_sent"] is False
    assert telemetry["spot_flow_incomplete_at_sent"] is False
    assert telemetry["drift_r_price_source"] == "BINANCE_BEST_ASK"
    assert telemetry["oi_notional_below_30m_usd_at_sent"] is True
    assert telemetry["funding_events_at_sent"][0]["funding_time_ms"] == anchor_ms
    assert telemetry["active_same_symbol_direction_sibling_count_at_sent"] == 2
    assert telemetry["same_direction_sibling_scenarios_at_sent"] == ["LONG A", "LONG D"]


def test_signal_open_telemetry_omits_drift_when_no_pre_send_price_exists():
    from datetime import datetime, timezone
    from screener.service import _signal_open_telemetry

    result = ScenarioResult(
        symbol="ETHUSDT_PERP", name="Ethereum", scenario="LONG A", direction="LONG",
        checks=[], quality_flags=[], status="CONFIRMED_SIGNAL",
        technical={
            "last_closed_1h": {"close": 100.0},
            "trend_retest_long": {"level": 95.0, "retest_open_time_ms": 1_800_000_000_000, "extension_atr": 0.8},
            "market_context": {"spot_status": "SPOT_UNAVAILABLE", "spot_flow_status": "SPOT_UNAVAILABLE"},
        },
    )
    settings = SimpleNamespace(
        maker_fee_bps=2.0, taker_fee_bps=5.0,
        shadow_entry_execution_type="TAKER", shadow_exit_execution_type="TAKER",
        shadow_notional_usd=1000.0,
    )
    telemetry = _signal_open_telemetry(
        result, settings, fetched_at=datetime(2026, 12, 19, 12, 0, tzinfo=timezone.utc),
    )
    assert "drift_r_at_sent" not in telemetry
    assert telemetry["spot_unavailable_at_sent"] is True
    assert telemetry["spot_flow_incomplete_at_sent"] is True


def test_persisted_signal_entry_metadata_carries_frozen_telemetry_for_recovery():
    from screener.service import _persisted_signal_entry_metadata

    frozen = {"extension_atr_at_sent": 1.2, "funding_events_at_sent": [{"funding_time_ms": 123}]}
    recovered = _persisted_signal_entry_metadata({
        "shadow_taker_fee_bps": 5.0, "signal_telemetry": frozen,
    })
    assert recovered["shadow_taker_fee_bps"] == 5.0
    assert recovered["signal_telemetry"] == frozen


def test_signal_open_telemetry_does_not_label_cross_window_or_stale_oi_as_current_conflict():
    from datetime import datetime, timezone
    from screener.service import _signal_open_telemetry

    result = ScenarioResult(
        symbol="ETHUSDT_PERP", name="Ethereum", scenario="LONG A", direction="LONG",
        checks=[], quality_flags=[], status="CONFIRMED_SIGNAL",
        technical={
            "last_closed_1h": {"close": 100.0},
            "pre_send_market_price": 101.0,
            "trend_retest_long": {"level": 90.0, "atr14": 5.0, "retest_open_time_ms": 1_800_000_000_000},
            "market_context": {
                "futures_flow_1h": 0.2, "spot_flow_1h": -0.1,
                "futures_flow_last_closed_1h_open_time_ms": 1_800_000_000_000,
                "spot_flow_window_open_time_ms": 1_800_003_600_000,
                "spot_status": "AVAILABLE", "spot_flow_status": "AVAILABLE",
                "oi_history_status": "STALE", "oi_latest_usd": "25000000",
            },
        },
    )
    settings = SimpleNamespace(
        maker_fee_bps=2.0, taker_fee_bps=5.0,
        shadow_entry_execution_type="TAKER", shadow_exit_execution_type="TAKER",
        shadow_notional_usd=1000.0,
    )
    telemetry = _signal_open_telemetry(
        result, settings, fetched_at=datetime(2026, 12, 19, 12, 0, tzinfo=timezone.utc),
    )
    assert "spot_vs_futures_flow_conflict_1h" not in telemetry
    assert telemetry["oi_latest_usd_at_sent"] == 25_000_000.0
    assert telemetry["oi_notional_below_30m_usd_at_sent"] is None


def test_market_context_classifies_recent_incomplete_spot_hour_as_data_gap(monkeypatch):
    from datetime import datetime, timezone
    from types import SimpleNamespace
    import screener.service as service
    from screener.models import Candle

    # Simulate the real runner arriving shortly after the hour boundary: the
    # last Spot 5m bar is >7m old but still within the 70m target-hour window.
    now = datetime(2026, 12, 19, 12, 7, tzinfo=timezone.utc)
    now_ms = int(now.timestamp() * 1000)
    class FrozenDateTime:
        @classmethod
        def now(cls, tz=None):
            return now if tz is not None else now.replace(tzinfo=None)
    monkeypatch.setattr(service, "datetime", FrozenDateTime)

    hour_open = (now_ms // 3_600_000 - 1) * 3_600_000
    class FuturesClient:
        def fetch_open_interest_history(self, *args, **kwargs): return []
        def fetch_funding_rate_history(self, *args, **kwargs): return []
    class SpotClient:
        def resolve_symbol(self, symbol):
            return SimpleNamespace(spot_symbol="ALTUSDT", spot_base_asset="ALT",
                                   futures_base_asset="ALT", quote_asset="USDT", base_multiplier=1.0)
        def fetch_candles(self, symbol, interval, *, limit, start_time_ms=None, end_time_ms=None):
            # Eleven bars in the target hour: an actual gap, not an old feed.
            return [Candle(hour_open + i * 300_000, hour_open + i * 300_000 + 299_999,
                           1, 1.1, .9, 1, 10, 100, 1, 6, 60) for i in range(11)]

    futures_hour = Candle(hour_open, hour_open + 3_599_999, 1, 1.1, .9, 1, 10, 100, 1, 6, 60)
    settings = SimpleNamespace(p1={"scanner": {}})
    context = service._market_context_for_symbol(
        FuturesClient(), SpotClient(), "ALTUSDT", [futures_hour], settings,
    )
    assert context["spot_status"] == "DATA_GAP"
    assert context["spot_flow_status"] == "DATA_GAP"


def test_signal_progress_abort_persists_positive_binance_cooldown():
    import inspect
    from screener.binance import BinanceScanAbortError
    from screener.service import _persist_binance_cooldown, run_scan_once

    assert "_persist_binance_cooldown(store, exc, context=\"signal-progress measurement\")" in inspect.getsource(run_scan_once)

    class Store:
        def __init__(self): self.values = []
        def record_binance_cooldown(self, seconds): self.values.append(seconds)

    store = Store()
    assert _persist_binance_cooldown(
        store, BinanceScanAbortError("rate limited", retry_after_seconds=321),
        context="signal-progress measurement",
    ) is True
    assert store.values == [321]
    assert _persist_binance_cooldown(
        store, BinanceScanAbortError("no retry window", retry_after_seconds=0),
        context="signal-progress measurement",
    ) is False
    assert store.values == [321]


def test_pre_send_guard_structure_atr_fallback_for_short_e():
    from screener.models import Candle, ScenarioResult
    from screener.service import _structure_atr14

    candles = [
        Candle(i * 3_600_000, (i + 1) * 3_600_000 - 1,
               100.0, 102.0 + (i % 2), 98.0 - (i % 2), 100.0,
               1.0, 100.0, 1)
        for i in range(20)
    ]
    result = ScenarioResult(
        symbol="BTCUSDT", name="BTC", scenario="SHORT E — Failed Short Squeeze",
        direction="SHORT", checks=[], quality_flags=[], status="CONFIRMED_SIGNAL",
        technical={"failed_breakout_rejection": {"confirmed": True, "failed_level": 101.0}, "_candles_1h": candles},
    )
    assert _structure_atr14(result) is not None
    assert _structure_atr14(result) > 0


def test_pre_send_trigger_lag_uses_confirmation_and_retest_anchors():
    from screener.models import ScenarioResult
    from screener.service import _trigger_to_entry_lag_bars

    hour = 3_600_000
    last_close = 100 * hour - 1
    long_a = ScenarioResult(
        symbol="A", name="A", scenario="LONG A", direction="LONG", checks=[], quality_flags=[], status="CONFIRMED_SIGNAL",
        technical={"trend_retest_long": {"retest_open_time_ms": 98 * hour},
                   "last_closed_1h": {"close_time_ms": last_close}},
    )
    long_b = ScenarioResult(
        symbol="B", name="B", scenario="LONG B", direction="LONG", checks=[], quality_flags=[], status="CONFIRMED_SIGNAL",
        technical={"higher_low": {"confirmation_close_time_ms": 99 * hour - 1},
                   "last_closed_1h": {"close_time_ms": last_close}},
    )
    assert _trigger_to_entry_lag_bars(long_a) == 1
    assert _trigger_to_entry_lag_bars(long_b) == 1


def test_pre_send_guard_rejection_uses_separate_structured_logger_not_notifications(tmp_path, caplog):
    from datetime import datetime, timezone
    from types import SimpleNamespace
    from screener.metrics import analyze_universe
    from screener.models import MarketRow, ScenarioResult
    from screener.service import _pre_send_price_guard
    from screener.storage import Store

    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    hour_open = (now_ms // 3_600_000) * 3_600_000 - 3_600_000
    market = MarketRow(symbol="PENGUUSDT", name="PENGU", price=1.0)
    rows, _ = analyze_universe([market], {"thresholds": {}})
    result = ScenarioResult(
        symbol="PENGUUSDT", name="PENGU", scenario="SHORT A — Trend Continuation",
        direction="SHORT", checks=[], quality_flags=[], status="CONFIRMED_SIGNAL",
        technical={
            "pre_send_market_price": 1.0, "pre_send_market_price_at_ms": hour_open + 3_599_999 + 10 * 60_000,
            "trend_retest_short": {"level": 1.00288, "retest_open_time_ms": hour_open, "atr14": 0.005},
            "last_closed_1h": {"open_time_ms": hour_open, "close_time_ms": hour_open + 3_599_999, "close": 1.0},
        },
    )
    store = Store(tmp_path / "separate-guard-log")
    settings = SimpleNamespace(
        maker_fee_bps=2.0, taker_fee_bps=5.0,
        shadow_entry_execution_type="TAKER", shadow_exit_execution_type="TAKER",
        p1={"structure": {"min_stop_distance_pct": 0.30, "max_round_trip_fee_r": 0.33, "pre_send_min_extension_atr": 0.35}},
    )
    with caplog.at_level("WARNING", logger="screener.pre_send_guard"):
        assert _pre_send_price_guard(result, rows[0], settings, binance_client=None, fetched_at=None) is False
    assert any("STOP_DISTANCE_OR_FEE_DRAG_VIOLATION" in record.message for record in caplog.records)
    assert store.notifications_path.read_text(encoding="utf-8") == ""


@pytest.mark.parametrize(
    "drift,expected",
    [(-0.50, True), (0.40, True), (-0.501, False), (0.401, False)],
)
def test_pre_send_guard_drift_r_boundaries(drift, expected):
    from datetime import datetime, timezone
    from types import SimpleNamespace
    from screener.metrics import analyze_universe
    from screener.models import MarketRow, ScenarioResult
    from screener.service import _pre_send_price_guard

    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    close_ms = now_ms - 10 * 60_000
    hour_open = close_ms - (close_ms % 3_600_000)
    close_ms = hour_open + 3_599_999
    quote_ms = close_ms + 10 * 60_000
    market = MarketRow(symbol="BTCUSDT", name="BTC", price=100.0)
    rows, _ = analyze_universe([market], {"thresholds": {}})
    last_close = 100.0 - drift * 0.5
    result = ScenarioResult(
        symbol="BTCUSDT", name="BTC", scenario="LONG A — Trend Continuation",
        direction="LONG", checks=[], quality_flags=[], status="CONFIRMED_SIGNAL",
        technical={
            "pre_send_market_price": 100.0,
            "pre_send_market_price_at_ms": quote_ms,
            "trend_retest_long": {"level": 99.5, "atr14": 0.5, "retest_open_time_ms": hour_open},
            "last_closed_1h": {"open_time_ms": hour_open, "close_time_ms": close_ms, "close": last_close},
        },
    )
    settings = SimpleNamespace(
        maker_fee_bps=2.0, taker_fee_bps=5.0,
        shadow_entry_execution_type="TAKER", shadow_exit_execution_type="TAKER",
        p1={"structure": {
            "min_stop_distance_pct": 0.30, "max_round_trip_fee_r": 0.33,
            "pre_send_min_extension_atr": 0.35,
            "pre_send_max_extension_atr": 1.25,
            "pre_send_min_drift_r": -0.5, "pre_send_max_drift_r": 0.4,
            "pre_send_max_entry_delay_minutes": 45,
            "pre_send_max_trigger_lag_bars": 1,
        }},
    )
    result.technical["pre_send_market_price_at_ms"] = close_ms + 10 * 60_000
    accepted = _pre_send_price_guard(result, rows[0], settings, binance_client=None, fetched_at=None)
    assert accepted is expected


def test_pre_send_guard_extension_stop_delay_and_lag_boundaries():
    from datetime import datetime, timezone
    from types import SimpleNamespace
    from screener.metrics import analyze_universe
    from screener.models import MarketRow, ScenarioResult
    from screener.service import _pre_send_price_guard

    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    market = MarketRow(symbol="BTCUSDT", name="BTC", price=100.0)
    rows, _ = analyze_universe([market], {"thresholds": {}})
    settings = SimpleNamespace(
        maker_fee_bps=2.0, taker_fee_bps=5.0,
        shadow_entry_execution_type="TAKER", shadow_exit_execution_type="TAKER",
        p1={"structure": {
            "min_stop_distance_pct": 0.30, "max_round_trip_fee_r": 0.33,
            "pre_send_min_extension_atr": 0.35,
            "pre_send_max_extension_atr": 1.25,
            "pre_send_min_drift_r": -0.5, "pre_send_max_drift_r": 0.4,
            "pre_send_max_entry_delay_minutes": 45,
            "pre_send_max_trigger_lag_bars": 1,
        }},
    )

    def make_result(*, stop_pct=0.5, extension=1.25, delay=45, lag=1, atr_value=None):
        close_ms = now_ms - int(delay * 60_000)
        open_ms = close_ms - 3_599_999
        level = 100.0 * (1.0 - stop_pct / 100.0)
        atr_value = (100.0 - level) / extension if atr_value is None else atr_value
        return ScenarioResult(
            symbol="BTCUSDT", name="BTC", scenario="LONG A — Trend Continuation",
            direction="LONG", checks=[], quality_flags=[], status="CONFIRMED_SIGNAL",
            technical={
                "pre_send_market_price": 100.0,
                "pre_send_market_price_at_ms": now_ms,
                "trend_retest_long": {"level": level, "atr14": atr_value, "retest_open_time_ms": open_ms - lag * 3_600_000},
                "last_closed_1h": {"open_time_ms": open_ms, "close_time_ms": close_ms, "close": 100.0},
            },
        )

    assert _pre_send_price_guard(make_result(), rows[0], settings, binance_client=None, fetched_at=None) is True
    assert _pre_send_price_guard(make_result(extension=1.251), rows[0], settings, binance_client=None, fetched_at=None) is False
    assert _pre_send_price_guard(make_result(stop_pct=0.299, extension=1.0), rows[0], settings, binance_client=None, fetched_at=None) is False
    assert _pre_send_price_guard(make_result(delay=45.01), rows[0], settings, binance_client=None, fetched_at=None) is False
    assert _pre_send_price_guard(make_result(lag=2), rows[0], settings, binance_client=None, fetched_at=None) is False


def test_pre_send_guard_fails_closed_when_structure_atr_is_missing():
    from datetime import datetime, timezone
    from types import SimpleNamespace
    from screener.metrics import analyze_universe
    from screener.models import MarketRow, ScenarioResult
    from screener.service import _pre_send_price_guard

    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    hour_open = (now_ms // 3_600_000) * 3_600_000 - 3_600_000
    market = MarketRow(symbol="BTCUSDT", name="BTC", price=100.0)
    rows, _ = analyze_universe([market], {"thresholds": {}})
    result = ScenarioResult(
        symbol="BTCUSDT", name="BTC", scenario="SHORT E — Failed Short Squeeze",
        direction="SHORT", checks=[], quality_flags=[], status="CONFIRMED_SIGNAL",
        technical={
            "pre_send_market_price": 100.0, "pre_send_market_price_at_ms": now_ms,
            "failed_breakout_rejection": {"failed_level": 101.0},
            "last_closed_1h": {"open_time_ms": hour_open, "close_time_ms": hour_open + 3_599_999, "close": 100.0},
        },
    )
    settings = SimpleNamespace(
        maker_fee_bps=2.0, taker_fee_bps=5.0,
        shadow_entry_execution_type="TAKER", shadow_exit_execution_type="TAKER",
        p1={"structure": {}},
    )
    assert _pre_send_price_guard(result, rows[0], settings, binance_client=None, fetched_at=None) is False
    assert result.technical["pre_send_guard_rejection"]["reason"] == "STRUCTURE_ATR_OR_LEVEL_UNAVAILABLE"


def test_pre_send_guard_uses_fresh_binance_quote_for_live_extension():
    from datetime import datetime, timezone
    from types import SimpleNamespace
    from screener.metrics import analyze_universe
    from screener.models import MarketRow, ScenarioResult
    from screener.service import _pre_send_price_guard

    now = datetime.now(timezone.utc)
    now_ms = int(now.timestamp() * 1000)
    hour_open = (now_ms // 3_600_000) * 3_600_000 - 3_600_000
    market = MarketRow(symbol="BTCUSDT", name="BTC", price=100.0)
    rows, _ = analyze_universe([market], {"thresholds": {}})
    result = ScenarioResult(
        symbol="BTCUSDT", name="BTC", scenario="LONG A — Trend Continuation",
        direction="LONG", checks=[], quality_flags=[], status="CONFIRMED_SIGNAL",
        technical={
            "binance_symbol": "BTCUSDT",
            "pre_send_market_price": 100.0,  # stale cached reference is not used for live checks
            "pre_send_market_price_at_ms": now_ms,
            "trend_retest_long": {"level": 99.0, "atr14": 2.0, "retest_open_time_ms": hour_open},
            "last_closed_1h": {
                "open_time_ms": hour_open, "close_time_ms": hour_open + 3_599_999,
                "close": 102.0,
            },
        },
    )

    class FreshQuote:
        def fetch_book_ticker(self, _symbol):
            return {
                "best_bid": 101.9, "best_ask": 102.0,
                "fetched_at_utc": now.isoformat(),
                "event_time_ms": int(now.timestamp()*1000),
            }

    settings = SimpleNamespace(
        maker_fee_bps=2.0, taker_fee_bps=5.0,
        shadow_entry_execution_type="TAKER", shadow_exit_execution_type="TAKER",
        p1={"structure": {
            "min_stop_distance_pct": 0.30, "max_round_trip_fee_r": 0.33,
            "pre_send_min_extension_atr": 0.35,
            "pre_send_max_extension_atr": 1.25,
            "pre_send_min_drift_r": -0.5, "pre_send_max_drift_r": 0.4,
            "pre_send_max_entry_delay_minutes": 45,
            "pre_send_max_trigger_lag_bars": 1,
        }},
    )
    assert _pre_send_price_guard(
        result, rows[0], settings, binance_client=FreshQuote(), fetched_at=now,
    ) is False
    assert result.technical["pre_send_guard_rejection"]["reason"] == "LIVE_EXTENSION_ATR_OUT_OF_RANGE"
    assert result.technical["pre_send_guard_rejection"]["market_price"] == 102.0

@pytest.mark.parametrize("extension,expected", [(0.349, False), (0.350, True)])
def test_pre_send_live_min_extension_boundary(extension, expected):
    from datetime import datetime, timezone
    from types import SimpleNamespace
    from screener.metrics import analyze_universe
    from screener.models import MarketRow, ScenarioResult
    from screener.service import _pre_send_price_guard

    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    close_ms = now_ms - 10 * 60_000
    open_ms = close_ms - 3_599_999
    rows, _ = analyze_universe([MarketRow(symbol="BTCUSDT", name="BTC", price=100.0)], {"thresholds": {}})
    level = 99.5
    result = ScenarioResult(
        symbol="BTCUSDT", name="BTC", scenario="LONG A — Trend Continuation", direction="LONG",
        checks=[], quality_flags=[], status="CONFIRMED_SIGNAL",
        technical={
            "pre_send_market_price": 100.0, "pre_send_market_price_at_ms": close_ms + 10 * 60_000,
            "trend_retest_long": {"level": level, "atr14": (100.0 - level) / extension, "retest_open_time_ms": open_ms},
            "last_closed_1h": {"open_time_ms": open_ms, "close_time_ms": close_ms, "close": 100.0},
        },
    )
    settings = SimpleNamespace(
        maker_fee_bps=2.0, taker_fee_bps=5.0, shadow_entry_execution_type="TAKER", shadow_exit_execution_type="TAKER",
        p1={"structure": {"min_stop_distance_pct": 0.30, "max_round_trip_fee_r": 0.33,
            "pre_send_min_extension_atr": 0.35, "pre_send_max_extension_atr": 1.25,
            "pre_send_max_entry_delay_minutes": 45, "pre_send_max_retest_trigger_lag_bars": 3,
            "pre_send_max_trigger_lag_bars": 1}},
    )
    assert _pre_send_price_guard(result, rows[0], settings, binance_client=None, fetched_at=None) is expected
    if not expected:
        assert result.technical["pre_send_guard_rejection"]["reason"] == "LIVE_EXTENSION_ATR_OUT_OF_RANGE"


@pytest.mark.parametrize("lag,expected", [(3, True), (4, False)])
def test_pre_send_retest_trigger_lag_boundary(lag, expected):
    from datetime import datetime, timezone
    from types import SimpleNamespace
    from screener.metrics import analyze_universe
    from screener.models import MarketRow, ScenarioResult
    from screener.service import _pre_send_price_guard

    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    close_ms = now_ms - 10 * 60_000
    open_ms = close_ms - 3_599_999
    rows, _ = analyze_universe([MarketRow(symbol="BTCUSDT", name="BTC", price=100.0)], {"thresholds": {}})
    result = ScenarioResult(
        symbol="BTCUSDT", name="BTC", scenario="LONG A — Trend Continuation", direction="LONG",
        checks=[], quality_flags=[], status="CONFIRMED_SIGNAL",
        technical={
            "pre_send_market_price": 100.0, "pre_send_market_price_at_ms": close_ms + 10 * 60_000,
            "trend_retest_long": {"level": 99.5, "atr14": 0.5, "retest_open_time_ms": open_ms - lag * 3_600_000},
            "last_closed_1h": {"open_time_ms": open_ms, "close_time_ms": close_ms, "close": 100.0},
        },
    )
    settings = SimpleNamespace(
        maker_fee_bps=2.0, taker_fee_bps=5.0, shadow_entry_execution_type="TAKER", shadow_exit_execution_type="TAKER",
        p1={"structure": {"min_stop_distance_pct": 0.30, "max_round_trip_fee_r": 0.33,
            "pre_send_min_extension_atr": 0.35, "pre_send_max_extension_atr": 1.25,
            "pre_send_max_entry_delay_minutes": 45, "pre_send_max_retest_trigger_lag_bars": 3,
            "pre_send_max_trigger_lag_bars": 1}},
    )
    assert _pre_send_price_guard(result, rows[0], settings, binance_client=None, fetched_at=None) is expected


@pytest.mark.parametrize("lag,expected", [(1, True), (2, False)])
def test_pre_send_higher_low_trigger_lag_boundary(lag, expected):
    from datetime import datetime, timezone
    from types import SimpleNamespace
    from screener.metrics import analyze_universe
    from screener.models import MarketRow, ScenarioResult
    from screener.service import _pre_send_price_guard

    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    close_ms = now_ms - 10 * 60_000
    open_ms = close_ms - 3_599_999
    rows, _ = analyze_universe([MarketRow(symbol="BTCUSDT", name="BTC", price=100.0)], {"thresholds": {}})
    result = ScenarioResult(
        symbol="BTCUSDT", name="BTC", scenario="LONG B — Spot Accumulation", direction="LONG",
        checks=[], quality_flags=[], status="CONFIRMED_SIGNAL",
        technical={
            "pre_send_market_price": 100.0, "pre_send_market_price_at_ms": close_ms + 10 * 60_000,
            "higher_low": {"latest_low": 99.5, "atr14": 0.5, "confirmation_close_time_ms": close_ms - lag * 3_600_000},
            "last_closed_1h": {"open_time_ms": open_ms, "close_time_ms": close_ms, "close": 100.0},
        },
    )
    settings = SimpleNamespace(
        maker_fee_bps=2.0, taker_fee_bps=5.0, shadow_entry_execution_type="TAKER", shadow_exit_execution_type="TAKER",
        p1={"structure": {"min_stop_distance_pct": 0.30, "max_round_trip_fee_r": 0.33,
            "pre_send_min_extension_atr": 0.35, "pre_send_max_extension_atr": 1.25,
            "pre_send_max_entry_delay_minutes": 45, "pre_send_max_hl_trigger_lag_bars": 1,
            "pre_send_max_trigger_lag_bars": 1}},
    )
    assert _pre_send_price_guard(result, rows[0], settings, binance_client=None, fetched_at=None) is expected


def test_pre_send_short_e_uses_atr_from_real_failed_breakout_payload_without_candles():
    from datetime import datetime, timezone
    from types import SimpleNamespace
    from screener.metrics import analyze_universe
    from screener.models import Candle, MarketRow, ScenarioResult
    from screener.structure import failed_breakout_rejection
    from screener.service import _pre_send_price_guard

    candles = [Candle(i * 3_600_000, (i + 1) * 3_600_000 - 1, 99.0, 100.0, 97.0, 98.0, 1, 1, 1) for i in range(20)]
    candles[-2] = Candle(candles[-2].open_time_ms, candles[-2].close_time_ms, 99.0, 103.0, 100.0, 102.0, 1, 1, 1)
    candles[-1] = Candle(candles[-1].open_time_ms, candles[-1].close_time_ms, 103.0, 103.0, 98.0, 99.0, 1, 1, 1)
    import screener.structure as structure
    original = structure.confirmed_pivots
    structure.confirmed_pivots = lambda *_a, **_k: ([(2, 100.0)], [])
    try:
        trigger = failed_breakout_rejection(candles, left=1, right=1, lookback=30)
    finally:
        structure.confirmed_pivots = original
    assert trigger["confirmed"] is True and trigger["atr14"] > 0

    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    close_ms = now_ms - 10 * 60_000
    open_ms = close_ms - 3_599_999
    rows, _ = analyze_universe([MarketRow(symbol="BTCUSDT", name="BTC", price=98.5)], {"thresholds": {}})
    result = ScenarioResult(
        symbol="BTCUSDT", name="BTC", scenario="SHORT E — Failed Short Squeeze", direction="SHORT",
        checks=[], quality_flags=[], status="CONFIRMED_SIGNAL",
        technical={
            "pre_send_market_price": 98.5, "pre_send_market_price_at_ms": close_ms + 10 * 60_000,
            "failed_breakout_rejection": {**trigger, "failure_open_time_ms": open_ms},
            "last_closed_1h": {"open_time_ms": open_ms, "close_time_ms": close_ms, "close": 98.5},
        },
    )
    settings = SimpleNamespace(
        maker_fee_bps=2.0, taker_fee_bps=5.0, shadow_entry_execution_type="TAKER", shadow_exit_execution_type="TAKER",
        p1={"structure": {"min_stop_distance_pct": 0.30, "max_round_trip_fee_r": 0.33,
            "pre_send_min_extension_atr": 0.35, "pre_send_max_extension_atr": 1.25,
            "pre_send_max_entry_delay_minutes": 45, "pre_send_max_trigger_lag_bars": 1}},
    )
    assert _pre_send_price_guard(result, rows[0], settings, binance_client=None, fetched_at=None) is True
    assert "_candles_1h" not in result.technical


def test_pre_send_guard_clears_stale_diagnostics_on_pass_and_reject():
    from datetime import datetime, timezone
    from types import SimpleNamespace
    from screener.metrics import analyze_universe
    from screener.models import MarketRow, ScenarioResult
    from screener.service import _pre_send_price_guard

    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    close_ms = now_ms - 10 * 60_000
    open_ms = close_ms - 3_599_999
    rows, _ = analyze_universe([MarketRow(symbol="BTCUSDT", name="BTC", price=100.0)], {"thresholds": {}})
    settings = SimpleNamespace(
        maker_fee_bps=2.0, taker_fee_bps=5.0, shadow_entry_execution_type="TAKER", shadow_exit_execution_type="TAKER",
        p1={"structure": {"min_stop_distance_pct": 0.30, "max_round_trip_fee_r": 0.33,
            "pre_send_min_extension_atr": 0.35, "pre_send_max_extension_atr": 1.25,
            "pre_send_max_entry_delay_minutes": 45, "pre_send_max_retest_trigger_lag_bars": 3,
            "pre_send_max_trigger_lag_bars": 1}},
    )

    def result(extension):
        return ScenarioResult(
            symbol="BTCUSDT", name="BTC", scenario="LONG A — Trend Continuation", direction="LONG",
            checks=[], quality_flags=[], status="CONFIRMED_SIGNAL",
            technical={
                "pre_send_market_price": 100.0, "pre_send_market_price_at_ms": close_ms + 10 * 60_000,
                "pre_send_guard_rejection": {"reason": "STALE"},
                "pre_send_guard_metrics": {"live_extension_atr": -1},
                "trend_retest_long": {"level": 99.5, "atr14": 0.5 / extension, "retest_open_time_ms": open_ms},
                "last_closed_1h": {"open_time_ms": open_ms, "close_time_ms": close_ms, "close": 100.0},
            },
        )

    passed = result(1.0)
    assert _pre_send_price_guard(passed, rows[0], settings, binance_client=None, fetched_at=None) is True
    assert "pre_send_guard_rejection" not in passed.technical
    rejected = result(0.2)
    assert _pre_send_price_guard(rejected, rows[0], settings, binance_client=None, fetched_at=None) is False
    assert "pre_send_guard_metrics" not in rejected.technical


@pytest.mark.parametrize("lag,expected", [(3, True), (4, False)])
def test_pre_send_short_c_retest_lag_boundary(lag, expected):
    from datetime import datetime, timezone
    from types import SimpleNamespace
    from screener.metrics import analyze_universe
    from screener.models import MarketRow, ScenarioResult
    from screener.service import _pre_send_price_guard

    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    close_ms = now_ms - 10 * 60_000
    open_ms = close_ms - 3_599_999
    rows, _ = analyze_universe([MarketRow(symbol="BTCUSDT", name="BTC", price=100.0)], {"thresholds": {}})
    result = ScenarioResult(
        symbol="BTCUSDT", name="BTC", scenario="SHORT C — Bearish Structure Break", direction="SHORT",
        checks=[], quality_flags=[], status="CONFIRMED_SIGNAL",
        technical={
            "pre_send_market_price": 100.0, "pre_send_market_price_at_ms": close_ms + 10 * 60_000,
            "trend_retest_short": {"retest_open_time_ms": open_ms - lag * 3_600_000, "atr14": 0.5},
            "bearish_structure_break": {"level": 100.5, "atr14": 0.5},
            "last_closed_1h": {"open_time_ms": open_ms, "close_time_ms": close_ms, "close": 100.0},
        },
    )
    settings = SimpleNamespace(
        maker_fee_bps=2.0, taker_fee_bps=5.0, shadow_entry_execution_type="TAKER", shadow_exit_execution_type="TAKER",
        p1={"structure": {
            "min_stop_distance_pct": 0.30, "max_round_trip_fee_r": 0.33,
            "pre_send_min_extension_atr": 0.35, "pre_send_max_extension_atr": 1.25,
            "pre_send_max_entry_delay_minutes": 45, "pre_send_max_retest_trigger_lag_bars": 3,
            "pre_send_max_trigger_lag_bars": 1,
        }},
    )
    assert _pre_send_price_guard(result, rows[0], settings, binance_client=None, fetched_at=None) is expected
    if not expected:
        assert result.technical["pre_send_guard_rejection"]["reason"] == "TRIGGER_LAG_OUT_OF_RANGE"


def test_oi_gate_shadow_has_three_thresholds_and_unknown_is_nonfatal():
    from screener.service import _oi_gate_shadow

    thresholds = {"oi_4h_alt_pct": 1.0, "oi_4h_major_pct": 0.3}
    unknown = _oi_gate_shadow(None, "ALTUSDT", thresholds, 0.4)
    assert unknown["shadow_status"] == "UNKNOWN"
    assert unknown["shadow_pass_at_threshold"] is None
    assert unknown["shadow_pass_0_5_pct"] is None
    assert unknown["shadow_pass_positive"] is None

    unavailable = _oi_gate_shadow({
        "oi_history_status": "STALE", "oi_change_base_4h_status": "AVAILABLE",
        "oi_change_base_4h_pct": 1.5,
    }, "ALTUSDT", thresholds, 0.4)
    assert unavailable["shadow_status"] == "UNKNOWN"

    available = _oi_gate_shadow({
        "oi_history_status": "AVAILABLE", "oi_change_base_4h_status": "AVAILABLE",
        "oi_change_base_4h_pct": 0.7,
    }, "ALTUSDT", thresholds, 0.4)
    assert available["shadow_status"] == "AVAILABLE"
    assert available["shadow_pass_at_threshold"] is False
    assert available["shadow_pass_0_5_pct"] is True
    assert available["shadow_pass_positive"] is True
    assert available["production_pass"] is False
    assert "candidate_observations" in available["coverage_note"]


def test_preliminary_candidates_add_short_d_wait_bounce_only_in_remaining_slots(monkeypatch):
    import screener.service as service
    from screener.models import Check, MarketRow, ScenarioResult

    markets = [
        MarketRow(symbol="MAINUSDT_PERP", name="MAIN", price=1, volume24_usd=100, oi_usd=10),
        MarketRow(symbol="WBHIGHUSDT_PERP", name="WBHIGH", price=1, volume24_usd=300, oi_usd=20),
        MarketRow(symbol="WBLOWUSDT_PERP", name="WBLOW", price=1, volume24_usd=200, oi_usd=30),
        MarketRow(symbol="WBFLAGUSDT_PERP", name="WBFLAG", price=1, volume24_usd=400, oi_usd=40),
    ]
    enriched, stats = analyze_universe(markets, {"thresholds": {}})

    class FakeStore:
        def active_notification_states(self, **_kwargs):
            return [{"event_group": "ACTIVEUSDT_PERP|LONG A|LONG"}]
        def recent_symbol_history(self, *_args, **_kwargs):
            return []
        def symbol_history_is_current(self, *_args, **_kwargs):
            return True
        def spot_sequence_status(self, *_args, **_kwargs):
            return False

    def fake_evaluate(row, *_args, **_kwargs):
        if row.symbol.startswith("MAIN"):
            return [ScenarioResult(
                symbol=row.symbol, name=row.market.name, scenario="LONG A", direction="LONG",
                checks=[Check("table", True, "yes", "yes")], quality_flags=[],
                status="WAITING_FOR_1H_BREAKOUT_RETEST",
            )]
        flags = ["bad quality"] if row.symbol.startswith("WBFLAG") else []
        return [ScenarioResult(
            symbol=row.symbol, name=row.market.name, scenario="SHORT D — Weak Bounce", direction="SHORT",
            checks=[Check("table", True, "yes", "yes")], quality_flags=flags, status="WAIT_BOUNCE",
        )]

    monkeypatch.setattr(service, "evaluate_scenarios", fake_evaluate)
    settings = SimpleNamespace(
        p1={"scenario": {}, "scanner": {"max_chart_candidates": 3, "max_wait_bounce_chart_candidates": 5}},
        telegram_chat_ids=[],
    )
    selected = service._preliminary_candidate_symbols(enriched, stats, settings, FakeStore())
    assert selected == {"ACTIVEUSDT_PERP", "MAINUSDT_PERP", "WBHIGHUSDT_PERP"}


def test_oi_change_4h_uses_nearby_historical_base_and_usd_points():
    from screener.service import _oi_change_4h

    hour = 3_600_000
    records = [
        {"timestamp": 6 * hour, "sumOpenInterest": "100", "sumOpenInterestValue": "10000"},
        {"timestamp": 6 * hour + 5 * 60_000, "sumOpenInterest": "101", "sumOpenInterestValue": "10100"},
        {"timestamp": 10 * hour, "sumOpenInterest": "110", "sumOpenInterestValue": "11000"},
    ]
    assert _oi_change_4h(records, "sumOpenInterest") == pytest.approx(10.0)
    assert _oi_change_4h(records, "sumOpenInterestValue") == pytest.approx(10.0)
    stale_reference = [records[0], records[-1]]
    stale_reference[0] = {**stale_reference[0], "timestamp": 5 * hour}
    assert _oi_change_4h(stale_reference, "sumOpenInterest") is None


@pytest.mark.parametrize(
    "meta,expected_quality,expected_count",
    [
        ({"raw_valid_count": 30, "contiguous_count": 30, "gap_truncated": False,
          "gap_left_open_time_ms": None, "gap_right_open_time_ms": None}, "SHORT_HISTORY", 30),
        ({"raw_valid_count": 80, "contiguous_count": 50, "gap_truncated": True,
          "gap_left_open_time_ms": 10, "gap_right_open_time_ms": 20}, "INSUFFICIENT_AFTER_GAP", 50),
    ],
)
def test_technical_records_contiguous_1h_tail_quality(meta, expected_quality, expected_count):
    from types import SimpleNamespace
    from screener.models import Candle
    from screener.service import _technical_for_symbol

    def candles(count, duration):
        return [
            Candle(i * duration, (i + 1) * duration - 1,
                   100.0, 102.0 + (i % 2), 98.0 - (i % 2), 100.0,
                   1.0, 100.0, 1)
            for i in range(count)
        ]

    class FakeClient:
        last_candle_fetch_meta = {("BTCUSDT", "1h"): meta}
        def resolve_symbol(self, _symbol):
            return "BTCUSDT"
        def fetch_candles(self, _symbol, interval, _limit):
            return candles(60 if interval == "4h" else expected_count,
                           4 * 3_600_000 if interval == "4h" else 3_600_000)

    settings = SimpleNamespace(
        p1={"structure": {}, "scanner": {"fetch_15m_context": False}},
        binance_kline_limit=100, binance_fetch_orderbook=False,
        maker_fee_bps=2.0, taker_fee_bps=5.0,
        shadow_entry_execution_type="TAKER", shadow_exit_execution_type="TAKER", shadow_notional_usd=1000.0,
    )
    technical = _technical_for_symbol(FakeClient(), "BTCUSDT", settings)
    assert technical["candles_1h_count"] == expected_count
    assert technical["candle_quality_1h"] == expected_quality


def test_technical_marks_mock_without_candle_metadata_unknown():
    from types import SimpleNamespace
    from screener.models import Candle
    from screener.service import _technical_for_symbol

    class FakeClient:
        def resolve_symbol(self, _symbol):
            return "BTCUSDT"
        def fetch_candles(self, _symbol, interval, _limit):
            duration = 4 * 3_600_000 if interval == "4h" else 3_600_000
            return [Candle(i * duration, (i + 1) * duration - 1,
                            100.0, 102.0, 98.0, 100.0, 1.0, 100.0, 1) for i in range(60)]

    settings = SimpleNamespace(
        p1={"structure": {}, "scanner": {"fetch_15m_context": False}},
        binance_kline_limit=100, binance_fetch_orderbook=False,
        maker_fee_bps=2.0, taker_fee_bps=5.0,
        shadow_entry_execution_type="TAKER", shadow_exit_execution_type="TAKER", shadow_notional_usd=1000.0,
    )
    technical = _technical_for_symbol(FakeClient(), "BTCUSDT", settings)
    assert technical["candles_1h_count"] == 60
    assert technical["candle_quality_1h"] == "UNKNOWN"


def test_technical_marks_stale_1h_fetch_as_stale_not_contiguous():
    from types import SimpleNamespace
    from screener.models import Candle
    from screener.service import _technical_for_symbol

    class FakeClient:
        def resolve_symbol(self, _symbol):
            return "BTCUSDT"

        def fetch_candles(self, _symbol, interval, _limit):
            if interval == "1h":
                raise RuntimeError("Stale 1h candles for BTCUSDT")
            return [
                Candle(i * 4 * 3_600_000, (i + 1) * 4 * 3_600_000 - 1,
                       100.0, 102.0, 98.0, 100.0, 1.0, 100.0, 1)
                for i in range(60)
            ]

    settings = SimpleNamespace(
        p1={"structure": {}, "scanner": {"fetch_15m_context": False}},
        binance_kline_limit=100, binance_fetch_orderbook=False,
        maker_fee_bps=2.0, taker_fee_bps=5.0,
        shadow_entry_execution_type="TAKER", shadow_exit_execution_type="TAKER", shadow_notional_usd=1000.0,
    )
    technical = _technical_for_symbol(FakeClient(), "BTCUSDT", settings)
    assert technical["candle_quality_1h"] == "STALE"
    assert technical["candles_1h_count"] == 0


def test_reversal_pre_send_guard_rejection_is_persisted_with_reversal_metadata(monkeypatch, tmp_path):
    from datetime import datetime, timezone
    import screener.service as service
    from screener.models import MarketRow, ScenarioResult
    from screener.metrics import analyze_universe
    from screener.storage import Store

    symbol = "BTCUSDT_PERP.A"
    market = MarketRow(symbol=symbol, name="Bitcoin", price=100.0)
    rows, _ = analyze_universe([market], {"thresholds": {}})
    result = ScenarioResult(
        symbol=symbol, name="Bitcoin", scenario="LONG A — Trend Continuation",
        direction="LONG", checks=[], quality_flags=[], status="CONFIRMED_SIGNAL",
        technical={
            "binance_symbol": "BTCUSDT",
            "last_closed_1h": {
                "open_time_ms": 1_800_000_000_000,
                "close_time_ms": 1_800_000_000_000 + 3_600_000 - 1,
                "close": 102.0,
            },
        },
    )

    class FakeTelegram:
        configured = True
        def __init__(self, *_args, **_kwargs):
            pass

    monkeypatch.setattr(service, "TelegramClient", FakeTelegram)
    monkeypatch.setattr(service, "_has_required_confirmation", lambda *_args, **_kwargs: True)
    monkeypatch.setattr(
        service, "_notification_identity",
        lambda _result: (f"{symbol}|LONG A|LONG", "new-event-key", "new-fingerprint", 99.0),
    )
    monkeypatch.setattr(service, "_event_invalidated", lambda *_args, **_kwargs: (True, 101.0, 102.0))

    def reject_guard(candidate, *_args, **_kwargs):
        candidate.technical["pre_send_guard_rejection"] = {
            "rejected_at": datetime.now(timezone.utc).isoformat(),
            "symbol": candidate.symbol, "scenario": candidate.scenario,
            "scenario_code": "LONG A", "direction": "LONG",
            "reason": "TRIGGER_LAG_OUT_OF_RANGE", "market_price": 102.0,
        }
        return False

    monkeypatch.setattr(service, "_pre_send_price_guard", reject_guard)
    settings = SimpleNamespace(
        telegram_bot_token="bot-secret", telegram_storage_hash_key="storage-secret",
        telegram_chat_ids=["123456789"],
    )
    store = Store(tmp_path / "data")
    recipient_key = service._recipient_storage_key("123456789", settings)
    store.record_notification(
        "old-event-key", recipient_key=recipient_key, contract_type="PERPETUAL",
        event_group=f"{symbol}|SHORT A", fingerprint="old-fingerprint",
        event_state="ACTIVE", direction="SHORT", invalidation_level=101.0,
        pair="BTCUSDT", scenario_code="SHORT_A", delivery_status="SENT",
        entry_reference_1h_open_time_ms=1_799_996_400_000,
    )

    outcomes = service._collect_notifications(
        [result], rows, settings, store, True, False, contract_type="PERPETUAL",
    )

    assert outcomes and outcomes[0]["type"] == "reversal"
    assert outcomes[0]["reason"] == "PRE_SEND_PRICE_GUARD"
    records = store.pre_send_rejections()
    assert len(records) == 1
    assert records[0]["event_key"] == "new-event-key"
    assert records[0]["contract_type"] == "PERPETUAL"
    assert records[0]["is_reversal"] is True
    assert records[0]["recipient_key"] == recipient_key
    assert records[0]["last_closed_1h_open_time_ms"] == 1_800_000_000_000
    assert records[0]["recipient_key"] != "123456789"


def test_universe_candle_archive_logs_symbol_and_error_type(tmp_path, caplog):
    from datetime import datetime, timezone
    from screener.models import MarketRow
    from screener.service import _archive_universe_candles_1h
    from screener.storage import Store

    enriched, _ = analyze_universe([MarketRow(symbol="FAILUSDT_PERP", name="FAIL", price=1.0)], {"thresholds": {}})

    class BrokenBinance:
        def resolve_symbol(self, _symbol):
            raise RuntimeError("exchange metadata unavailable")

    with caplog.at_level("WARNING", logger="screener.service"):
        _archive_universe_candles_1h(
            Store(tmp_path / "data"), BrokenBinance(), enriched, {}, {},
            as_of=datetime.now(timezone.utc),
        )
    assert any(
        "coinalyze_symbol=FAILUSDT_PERP" in item.message
        and "error_type=RuntimeError" in item.message
        and "exchange metadata unavailable" in item.message
        for item in caplog.records
    )


def test_collect_notifications_persists_guard_rejection_with_hmac_recipient_only(tmp_path, monkeypatch):
    from datetime import datetime, timezone
    import screener.service as service
    from screener.models import MarketRow, ScenarioResult
    from screener.storage import Store

    market = MarketRow(symbol="BTCUSDT", name="BTC", price=100.0)
    enriched, _ = analyze_universe([market], {"thresholds": {}})
    result = ScenarioResult(
        symbol="BTCUSDT", name="BTC", scenario="SHORT A — Trend Continuation", direction="SHORT",
        checks=[], quality_flags=[], status="CONFIRMED_SIGNAL",
        technical={"last_closed_1h": {"open_time_ms": 123}},
    )

    class FakeTelegram:
        configured = True
        def __init__(self, *_args, **_kwargs):
            pass

    monkeypatch.setattr(service, "TelegramClient", FakeTelegram)
    monkeypatch.setattr(service, "_has_required_confirmation", lambda *_args, **_kwargs: True)
    monkeypatch.setattr(service, "_notification_identity", lambda _result: ("BTC|SHORT A|SHORT", "event-1", "fp", 99.0))
    def reject_guard(candidate, *_args, **_kwargs):
        candidate.technical["pre_send_guard_rejection"] = {
            "rejected_at": datetime.now(timezone.utc).isoformat(),
            "symbol": candidate.symbol, "scenario": candidate.scenario,
            "scenario_code": "SHORT A", "direction": "SHORT",
            "reason": "TRIGGER_LAG_OUT_OF_RANGE", "market_price": 100.0,
        }
        return False
    monkeypatch.setattr(service, "_pre_send_price_guard", reject_guard)

    store = Store(tmp_path / "data")
    settings = SimpleNamespace(
        telegram_bot_token="bot-secret", telegram_storage_hash_key="storage-secret",
        telegram_chat_ids=["123456789"],
    )
    service._collect_notifications([result], enriched, settings, store, True, False)

    records = store.pre_send_rejections()
    assert len(records) == 1
    assert records[0]["event_key"] == "event-1"
    assert records[0]["contract_type"] == "PERPETUAL"
    assert records[0]["is_reversal"] is False
    assert records[0]["recipient_key"].startswith("hmac-sha256:")
    assert records[0]["recipient_key"] != "123456789"
    serialized = (store.pre_send_rejections_dir / f"{datetime.now(timezone.utc):%Y-%m-%d-%H}.jsonl").read_text()
    assert "123456789" not in serialized

@pytest.mark.parametrize(
    "drift,delay,expected",
    [(-0.01, 10, False), (0.0, 15, True), (0.4, 15, True), (0.1, 16, False)],
)
def test_long_a_new_quality_boundaries(drift, delay, expected):
    from datetime import datetime, timezone
    from types import SimpleNamespace
    from screener.metrics import analyze_universe
    from screener.models import MarketRow, ScenarioResult
    from screener.service import _pre_send_price_guard

    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    close_ms = now_ms - 10 * 60_000
    hour_open = close_ms - (close_ms % 3_600_000)
    close_ms = hour_open + 3_599_999
    quote_ms = close_ms + delay * 60_000
    market = MarketRow(symbol="BTCUSDT", name="BTC", price=100.0)
    rows, _ = analyze_universe([market], {"thresholds": {}})
    last_close = 100.0 - drift * 0.5
    result = ScenarioResult(
        symbol="BTCUSDT", name="BTC", scenario="LONG A — Trend Continuation",
        direction="LONG", checks=[], quality_flags=[], status="CONFIRMED_SIGNAL",
        technical={
            "pre_send_market_price": 100.0,
            "pre_send_market_price_at_ms": quote_ms,
            "trend_retest_long": {"level": 99.5, "atr14": 0.5, "retest_open_time_ms": hour_open},
            "last_closed_1h": {"open_time_ms": hour_open, "close_time_ms": close_ms, "close": last_close},
        },
    )
    settings = SimpleNamespace(
        maker_fee_bps=2.0, taker_fee_bps=5.0,
        shadow_entry_execution_type="TAKER", shadow_exit_execution_type="TAKER",
        p1={"structure": {
            "min_stop_distance_pct": 0.30, "max_round_trip_fee_r": 0.33,
            "pre_send_min_extension_atr": 0.35,
            "pre_send_max_extension_atr": 1.25,
            "pre_send_min_drift_r": -0.5, "pre_send_max_drift_r": 0.4,
            "pre_send_max_entry_delay_minutes": 45,
            "long_a_entry_quality_enabled": True,
            "pre_send_max_trigger_lag_bars": 1,
        }},
    )
    result.technical["pre_send_market_price_at_ms"] = close_ms + delay * 60_000
    accepted = _pre_send_price_guard(result, rows[0], settings, binance_client=None, fetched_at=None)
    assert accepted is expected



def test_cached_15m_context_requires_current_closed_candle(tmp_path):
    from datetime import datetime, timezone, timedelta
    from screener.storage import Store
    from screener.service import _cached_15m_context
    store = Store(tmp_path)
    now = datetime(2026,12,27,12,5,tzinfo=timezone.utc)
    close = int(now.timestamp()*1000)//900000*900000-1
    store.record_candidate_observation(dict(fetched_at=now,contract_type='PERPETUAL',row_count=1,symbols=[dict(symbol='X',context_15m={'last_closed_close_time_ms':close},context_15m_collected_at=now.isoformat())]))
    assert 'X' in _cached_15m_context(store,now,'PERPETUAL')
    assert not _cached_15m_context(store,now+timedelta(minutes=15),'PERPETUAL')


def test_telegram_long_or_absurd_retry_after_never_sleeps_or_prepares_next_recipient(monkeypatch):
    import screener.telegram as telegram_module

    class RateLimited:
        status_code = 429
        def json(self):
            return {"parameters":{"retry_after":1e308}}

    posted = []
    prepared = []
    persisted = []
    monkeypatch.setattr(telegram_module.requests,"post",lambda *a,**kw: posted.append(kw["json"]["chat_id"]) or RateLimited())
    def forbidden_sleep(_):
        raise AssertionError("Long Retry-After must not sleep")
    monkeypatch.setattr(telegram_module.time,"sleep",forbidden_sleep)
    client = telegram_module.TelegramClient("synthetic-token",["a","b"],min_interval_per_chat_sec=0,min_interval_global_sec=0)
    client.configure_retry_after(0., persisted.append)
    def prepare(chat, attempt):
        prepared.append((chat,attempt))
        return telegram_module.PreparedTelegramMessage("dummy")
    result = client.send_prepared(prepare)
    assert posted == ["a"] and prepared == [("a",1)]
    assert persisted == [1e308]
    assert all(not row["delivery_unknown"] and not row["sent"] for row in result)
    assert all(row["reason"] == "TELEGRAM_COOLDOWN" for row in result)
    assert result[0]["retry_after_seconds"] == 1e308
    assert result[0]["post_attempts"][0]["outcome"] == "RATE_LIMIT_NOT_DELIVERED"
    assert result[1]["post_attempts"] == []


def test_persisted_long_cooldown_blocks_before_preflight(monkeypatch):
    import screener.telegram as telegram_module
    def forbidden(*a, **kw):
        raise AssertionError("Known cooldown must block before preflight/POST")
    monkeypatch.setattr(telegram_module.requests,"post",forbidden)
    monkeypatch.setattr(telegram_module.time,"sleep",forbidden)
    client = telegram_module.TelegramClient("synthetic-token",["a"],min_interval_per_chat_sec=0,min_interval_global_sec=0)
    client.configure_retry_after(1800.)
    result = client.send_prepared(forbidden)
    assert result[0]["reason"] == "TELEGRAM_COOLDOWN"
    assert not result[0]["delivery_unknown"] and result[0]["post_attempts"] == []


def test_cooldown_persistence_failure_blocks_remaining_recipients(monkeypatch):
    import screener.telegram as telegram_module
    class RateLimited:
        status_code = 429
        def json(self):
            return {"parameters":{"retry_after":1.0}}
    posted = []
    monkeypatch.setattr(telegram_module.requests,"post",lambda *a,**kw: posted.append(kw["json"]["chat_id"]) or RateLimited())
    def persist(_):
        raise OSError("synthetic disk failure")
    client = telegram_module.TelegramClient("synthetic-token",["a","b"],min_interval_per_chat_sec=0,min_interval_global_sec=0)
    client.configure_retry_after(0.,persist)
    result = client.send_prepared(lambda chat,attempt:telegram_module.PreparedTelegramMessage("dummy"))
    assert posted == ["a"]
    assert all(row["reason"]=="TELEGRAM_COOLDOWN_PERSIST_FAILED" for row in result)
    assert result[1]["post_attempts"]==[]


def test_short_persisted_cooldown_defers_entire_scan_without_sleep(monkeypatch):
    import screener.telegram as telegram_module
    def forbidden(*a, **kw):
        raise AssertionError("Persisted cooldown must defer scan without preflight/POST")
    monkeypatch.setattr(telegram_module.requests,"post",forbidden)
    monkeypatch.setattr(telegram_module.time,"sleep",forbidden)
    client = telegram_module.TelegramClient("synthetic-token",["a"],min_interval_per_chat_sec=0,min_interval_global_sec=0)
    client.configure_retry_after(1.0, defer_for_scan=True)
    result = client.send_prepared(forbidden)
    assert result[0]["reason"] == "TELEGRAM_COOLDOWN"
    assert result[0]["post_attempts"] == []


def test_telegram_retry_after_persists_and_new_scan_skips_preflight(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import screener.service as service
    import screener.telegram as telegram_module
    from screener.storage import Store
    from screener.telegram import PreparedTelegramMessage

    class RateLimited:
        status_code=429
        def json(self):
            return {"parameters":{"retry_after":600}}
    posts=[]
    monkeypatch.setattr(telegram_module.requests,"post",lambda *a,**kw:posts.append(kw["json"]["chat_id"]) or RateLimited())
    store=Store(tmp_path/"telegram-retry")
    settings=SimpleNamespace(telegram_bot_token="token",telegram_chat_ids=["a"])
    first=service._telegram_for_scan(settings,store)
    result=first.send_prepared(lambda chat,attempt:PreparedTelegramMessage("dummy"))
    assert posts==["a"] and result[0]["reason"]=="TELEGRAM_COOLDOWN"
    assert Store(store.data_dir).telegram_cooldown_remaining()>590
    second=service._telegram_for_scan(settings,Store(store.data_dir))
    def forbidden(*a):
        raise AssertionError("Future scan cannot reattempt before server Retry-After")
    result2=second.send_prepared(forbidden)
    assert posts==["a"] and result2[0]["reason"]=="TELEGRAM_COOLDOWN"
    assert result2[0]["post_attempts"]==[]
