from screener.binance import BinanceClient


def test_orderbook_diagnostics_calculate_spread_depth_and_estimated_slippage(monkeypatch):
    client = BinanceClient("https://fapi.binance.com", min_interval_sec=0)
    monkeypatch.setattr(client, "resolve_symbol", lambda _: "BTCUSDT")
    monkeypatch.setattr(client, "_get_json", lambda *_args, **_kwargs: {
        "lastUpdateId": 1,
        "bids": [["99", "10"], ["98", "10"]],
        "asks": [["101", "10"], ["102", "10"]],
    })

    result = client.fetch_orderbook_diagnostics("BTCUSDT_PERP.A", limit=20, notional_usd=1000)

    assert result["best_bid"] == 99
    assert result["best_ask"] == 101
    assert round(result["spread_bps"], 2) == 200.0
    assert result["bid_depth_1pct_usd"] == 990.0
    assert result["ask_depth_1pct_usd"] == 1010.0
    assert result["market_buy_estimate"]["unfilled_usd"] == 0
    assert result["market_sell_estimate"]["slippage_bps"] >= 0
    assert result["estimated_only"] is True


def test_orderbook_maps_unsupported_depth_limit_and_uses_correct_sell_slippage(monkeypatch):
    client = BinanceClient("https://fapi.binance.com", min_interval_sec=0)
    captured = {}
    monkeypatch.setattr(client, "resolve_symbol", lambda _: "BTCUSDT")

    def fake_get_json(_path, params):
        captured.update(params)
        return {
            "bids": [["100", "1"], ["90", "10"]],
            "asks": [["101", "10"]],
        }

    monkeypatch.setattr(client, "_get_json", fake_get_json)
    result = client.fetch_orderbook_diagnostics("BTCUSDT", limit=99, notional_usd=500)

    expected_average = 500 / (1 + 400 / 90)
    expected_slippage = (100 - expected_average) / 100 * 10_000
    assert captured["limit"] == 100
    assert abs(result["market_sell_estimate"]["slippage_bps"] - expected_slippage) < 1e-9

    # Mapping rounds upward, so the API response cannot have fewer levels
    # than the caller requested (e.g. 75 -> 100, not 50).
    client.fetch_orderbook_diagnostics("BTCUSDT", limit=75, notional_usd=0)
    assert captured["limit"] == 100


def test_orderbook_rejects_crossed_market(monkeypatch):
    client = BinanceClient("https://fapi.binance.com", min_interval_sec=0)
    monkeypatch.setattr(client, "resolve_symbol", lambda _: "BTCUSDT")
    monkeypatch.setattr(client, "_get_json", lambda *_args, **_kwargs: {
        "bids": [["102", "10"]],
        "asks": [["101", "10"]],
    })

    try:
        client.fetch_orderbook_diagnostics("BTCUSDT", limit=5)
    except Exception as exc:
        assert "Crossed/invalid" in str(exc)
    else:
        raise AssertionError("Expected crossed order book to be rejected")


def test_binance_proxy_is_explicit_and_does_not_inherit_runner_proxy(monkeypatch):
    client = BinanceClient(
        "https://fapi.binance.com",
        min_interval_sec=0,
        http_proxy="http://127.0.0.1:18080",
        vpn_enabled=True,
    )
    assert client.session.trust_env is False
    assert client.session.proxies["http"] == "http://127.0.0.1:18080"
    assert client.session.proxies["https"] == "http://127.0.0.1:18080"


def test_binance_vpn_mode_fails_closed_without_proxy():
    from screener.binance import BinanceDataError

    try:
        BinanceClient("https://fapi.binance.com", vpn_enabled=True)
    except BinanceDataError as exc:
        assert "BINANCE_HTTP_PROXY" in str(exc)
    else:
        raise AssertionError("Expected missing explicit proxy to fail")


def _valid_closed_klines(interval="1h", count=21, *, latest_age_intervals=0):
    from datetime import datetime, timezone

    durations = {"15m": 15 * 60_000, "1h": 60 * 60_000, "4h": 4 * 60 * 60_000}
    duration = durations[interval]
    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    current_boundary = now_ms // duration * duration
    last_open = current_boundary - (latest_age_intervals + 1) * duration
    first_open = last_open - (count - 1) * duration
    return [
        [
            first_open + index * duration, "100", "102", "99", "101", "10",
            first_open + index * duration + duration - 1, "1010", 25, "0", "0", "0",
        ]
        for index in range(count)
    ], duration


def test_binance_candles_reject_non_consecutive_hourly_series(monkeypatch):
    from screener.binance import BinanceDataError

    client = BinanceClient("https://fapi.binance.com", min_interval_sec=0)
    monkeypatch.setattr(client, "resolve_symbol", lambda _: "BTCUSDT")
    rows, _ = _valid_closed_klines("1h")
    rows.pop(7)
    monkeypatch.setattr(client, "_get_json", lambda *_args, **_kwargs: rows)
    try:
        client.fetch_candles("BTCUSDT", "1h")
    except BinanceDataError as exc:
        assert "consecutive valid closed 1h candles" in str(exc)
    else:
        raise AssertionError("Discontinuous candles must not feed ATR/pivot calculations")


def test_binance_candles_keep_recent_contiguous_tail_after_an_old_gap(monkeypatch):
    client = BinanceClient("https://fapi.binance.com", min_interval_sec=0)
    monkeypatch.setattr(client, "resolve_symbol", lambda _: "BTCUSDT")
    rows, _ = _valid_closed_klines("1h", count=100)
    rows.pop(5)
    monkeypatch.setattr(client, "_get_json", lambda *_args, **_kwargs: rows)

    candles = client.fetch_candles("BTCUSDT", "1h")

    assert len(candles) == 94
    assert all(b.open_time_ms - a.open_time_ms == 60 * 60_000 for a, b in zip(candles, candles[1:]))


def test_binance_resolves_unicode_coinalyze_ticker_to_listed_usdt_perpetual(monkeypatch):
    client = BinanceClient("https://fapi.binance.com", min_interval_sec=0)
    monkeypatch.setattr(client, "_load_symbols", lambda: {"牛来USDT", "BTCUSDT"})

    assert client.resolve_symbol("牛来") == "牛来USDT"


def test_binance_resolves_multiplier_contract_alias_only_when_unambiguous(monkeypatch):
    client = BinanceClient("https://fapi.binance.com", min_interval_sec=0)
    monkeypatch.setattr(client, "_load_symbols", lambda: {"1000PEPEUSDT", "BTCUSDT"})
    assert client.resolve_symbol("PEPEUSDT_PERP.A") == "1000PEPEUSDT"
    assert client.resolve_symbol("BTCUSD_PERPETUAL") == "BTCUSDT"

    monkeypatch.setattr(client, "_load_symbols", lambda: {"1000PEPEUSDT", "10000PEPEUSDT"})
    assert client.resolve_symbol("PEPEUSDT_PERP.A") is None


def test_binance_candles_reject_malformed_ohlc_and_stale_series(monkeypatch):
    from screener.binance import BinanceDataError

    client = BinanceClient("https://fapi.binance.com", min_interval_sec=0)
    monkeypatch.setattr(client, "resolve_symbol", lambda _: "BTCUSDT")
    rows, _ = _valid_closed_klines("1h", count=22)
    bad = list(rows[5])
    bad[2] = "NaN"
    rows[5] = bad
    monkeypatch.setattr(client, "_get_json", lambda *_args, **_kwargs: rows)
    try:
        client.fetch_candles("BTCUSDT", "1h")
    except BinanceDataError as exc:
        assert "consecutive valid closed 1h candles" in str(exc)
    else:
        raise AssertionError("A malformed candle must not be silently compressed out of the series")

    stale_rows, _ = _valid_closed_klines("1h", latest_age_intervals=2)
    client.last_candle_fetch_meta[("BTCUSDT", "1h")] = {
        "raw_valid_count": 100, "contiguous_count": 100, "gap_truncated": False,
        "gap_left_open_time_ms": None, "gap_right_open_time_ms": None,
    }
    monkeypatch.setattr(client, "_get_json", lambda *_args, **_kwargs: stale_rows)
    try:
        client.fetch_candles("BTCUSDT", "1h")
    except BinanceDataError as exc:
        assert "Stale 1h candles" in str(exc)
        # The stale response's own metadata may remain, but the prior fetch's
        # sentinel values must not leak into this request.
        assert client.last_candle_fetch_meta[("BTCUSDT", "1h")]["raw_valid_count"] == 21
    else:
        raise AssertionError("Stale chart data must fail closed")


def test_binance_orderbook_ignores_non_finite_levels(monkeypatch):
    from screener.binance import BinanceDataError

    client = BinanceClient("https://fapi.binance.com", min_interval_sec=0)
    monkeypatch.setattr(client, "resolve_symbol", lambda _: "BTCUSDT")
    monkeypatch.setattr(client, "_get_json", lambda *_args, **_kwargs: {
        "bids": [["99", "10"], ["inf", "100"], ["98", "nan"]],
        "asks": [["101", "10"], ["102", "inf"]],
    })
    result = client.fetch_orderbook_diagnostics("BTCUSDT", limit=5, notional_usd=100)
    assert result["best_bid"] == 99.0
    assert result["best_ask"] == 101.0
    assert result["estimated_only"] is True

    try:
        client.fetch_orderbook_diagnostics("BTCUSDT", limit=5, notional_usd=float("inf"))
    except BinanceDataError as exc:
        assert "finite non-negative USD" in str(exc)
    else:
        raise AssertionError("Infinite execution notional must be rejected")


def test_binance_http_418_stops_without_retry(monkeypatch):
    import pytest
    from screener.binance import BinanceDataError

    client = BinanceClient("https://fapi.binance.com", min_interval_sec=0)
    calls = []

    class Response:
        status_code = 418
        headers = {}

    def fake_get(*_args, **_kwargs):
        calls.append(1)
        return Response()

    monkeypatch.setattr(client.session, "get", fake_get)
    with pytest.raises(BinanceDataError, match="HTTP 418"):
        client._get_json("/fapi/v1/klines")
    assert calls == [1]


def test_binance_retry_after_is_honoured_without_thirty_second_cap(monkeypatch):
    import screener.binance as binance_module

    client = BinanceClient("https://fapi.binance.com", min_interval_sec=0)
    responses = []

    class Response:
        def __init__(self, status_code, payload=None, headers=None):
            self.status_code = status_code
            self.payload = payload or {"ok": True}
            self.headers = headers or {}

        def raise_for_status(self):
            if self.status_code >= 400:
                raise binance_module.requests.HTTPError(f"HTTP {self.status_code}")

        def json(self):
            return self.payload

    responses.extend([
        Response(429, {"code": -1003}, {"Retry-After": "120"}),
        Response(200, {"serverTime": 1}),
    ])
    calls = []
    sleeps = []

    def fake_get(*_args, **_kwargs):
        calls.append(1)
        return responses.pop(0)

    monkeypatch.setattr(client.session, "get", fake_get)
    monkeypatch.setattr(binance_module.time, "sleep", lambda delay: sleeps.append(delay))

    assert client._get_json("/fapi/v1/time") == {"serverTime": 1}
    assert len(calls) == 2
    assert sleeps == [120.0]



def test_binance_retry_after_http_date_is_parsed(monkeypatch):
    from datetime import datetime, timedelta, timezone
    from email.utils import format_datetime
    import screener.binance as binance_module

    client = BinanceClient("https://fapi.binance.com", min_interval_sec=0)
    retry_at = datetime.now(timezone.utc) + timedelta(seconds=90)
    header = format_datetime(retry_at, usegmt=True)

    class Response:
        def __init__(self, status_code):
            self.status_code = status_code
            self.headers = {"Retry-After": header} if status_code == 429 else {}

        def json(self):
            return {"serverTime": 1}

        def raise_for_status(self):
            return None

    responses = [Response(429), Response(200)]
    sleeps = []
    monkeypatch.setattr(client.session, "get", lambda *_args, **_kwargs: responses.pop(0))
    monkeypatch.setattr(binance_module.time, "sleep", lambda delay: sleeps.append(delay))

    assert client._get_json("/fapi/v1/time") == {"serverTime": 1}
    assert len(sleeps) == 1
    assert 88 <= sleeps[0] <= 90

def test_binance_http_418_permanently_blocks_client_and_preserves_retry_after(monkeypatch):
    import pytest
    import screener.binance as binance_module
    from screener.binance import BinanceIPBanError

    client = BinanceClient("https://fapi.binance.com", min_interval_sec=0)
    calls = []

    class Response:
        status_code = 418
        headers = {"Retry-After": "300"}

    def fake_get(*_args, **_kwargs):
        calls.append(1)
        return Response()

    monkeypatch.setattr(client.session, "get", fake_get)
    with pytest.raises(BinanceIPBanError, match="Retry-After=300s"):
        client._get_json("/fapi/v1/klines")
    with pytest.raises(BinanceIPBanError, match="refusing all further requests"):
        client._get_json("/fapi/v1/exchangeInfo")
    assert calls == [1]


def test_binance_http_451_aborts_the_entire_scan(monkeypatch):
    import pytest
    from screener.binance import BinanceGeoRestrictionError

    client = BinanceClient("https://fapi.binance.com", min_interval_sec=0)

    class Response:
        status_code = 451
        headers = {}

    calls = []
    monkeypatch.setattr(client.session, "get", lambda *_args, **_kwargs: calls.append(1) or Response())

    with pytest.raises(BinanceGeoRestrictionError, match="HTTP 451"):
        client._get_json("/fapi/v1/klines")

    assert calls == [1]


def test_run_scan_honours_persisted_binance_cooldown_before_fetching_coinalyze(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import pytest
    import screener.service as service_module
    from screener.binance import BinanceCooldownActiveError
    from screener.storage import Store

    data_dir = tmp_path / "data"
    Store(data_dir).record_binance_cooldown(600)
    monkeypatch.setattr(
        service_module, "fetch_table",
        lambda **_kwargs: pytest.fail("Coinalyze fetch must not run while Binance cooldown is active"),
    )

    with pytest.raises(BinanceCooldownActiveError, match="Persisted Binance Retry-After cooldown"):
        service_module.run_scan_once(SimpleNamespace(data_dir=data_dir, dry_run=False), dry_run=False)

    run_records = list(Store(data_dir, create_files=False)._read_jsonl(Store(data_dir, create_files=False).runs_path))
    assert run_records[-1]["status"] == "BINANCE_ABORT"


def test_binance_ip_ban_propagates_out_of_technical_symbol_pipeline():
    import pytest
    from types import SimpleNamespace
    from screener.binance import BinanceIPBanError
    from screener.service import _technical_for_symbol

    class BannedClient:
        def __init__(self):
            self.intervals = []

        def resolve_symbol(self, _symbol):
            return "BTCUSDT"

        def fetch_candles(self, _symbol, interval, _limit):
            self.intervals.append(interval)
            raise BinanceIPBanError("HTTP 418")

    client = BannedClient()
    settings = SimpleNamespace(
        p1={"structure": {}, "scanner": {"fetch_15m_context": False}},
        binance_kline_limit=300,
        binance_fetch_orderbook=False,
    )

    with pytest.raises(BinanceIPBanError, match="HTTP 418"):
        _technical_for_symbol(client, "BTCUSDT_PERP", settings)
    assert client.intervals == ["4h"]


def test_binance_repeated_http_429_stops_future_requests_after_honoured_backoff(monkeypatch):
    import pytest
    import screener.binance as binance_module
    from screener.binance import BinanceRateLimitError

    client = BinanceClient("https://fapi.binance.com", min_interval_sec=0)
    calls = []
    sleeps = []

    class Response:
        status_code = 429
        headers = {"Retry-After": "75"}

    def fake_get(*_args, **_kwargs):
        calls.append(1)
        return Response()

    monkeypatch.setattr(client.session, "get", fake_get)
    monkeypatch.setattr(binance_module.time, "sleep", lambda seconds: sleeps.append(seconds))

    with pytest.raises(BinanceRateLimitError, match="HTTP 429 on all three attempts"):
        client._get_json("/fapi/v1/klines")
    with pytest.raises(BinanceRateLimitError, match="refusing further requests"):
        client._get_json("/fapi/v1/exchangeInfo")

    assert calls == [1, 1, 1]
    assert sleeps == [75.0, 75.0]


def test_binance_http_403_stops_the_current_scan_without_more_requests(monkeypatch):
    import pytest
    from screener.binance import BinanceWAFBlockError

    client = BinanceClient("https://fapi.binance.com", min_interval_sec=0)
    calls = []

    class Response:
        status_code = 403
        headers = {}

    def fake_get(*_args, **_kwargs):
        calls.append(1)
        return Response()

    monkeypatch.setattr(client.session, "get", fake_get)
    with pytest.raises(BinanceWAFBlockError, match="HTTP 403"):
        client._get_json("/fapi/v1/klines")
    with pytest.raises(BinanceWAFBlockError, match="refusing all further requests"):
        client._get_json("/fapi/v1/exchangeInfo")
    assert calls == [1]


def test_all_binance_global_blocks_propagate_out_of_symbol_pipeline():
    import pytest
    from types import SimpleNamespace
    from screener.binance import BinanceRateLimitError, BinanceWAFBlockError
    from screener.service import _technical_for_symbol

    settings = SimpleNamespace(
        p1={"structure": {}, "scanner": {"fetch_15m_context": False}},
        binance_kline_limit=300,
        binance_fetch_orderbook=False,
    )
    for failure in (BinanceWAFBlockError("HTTP 403"), BinanceRateLimitError("HTTP 429")):
        class BlockedClient:
            intervals = []

            def resolve_symbol(self, _symbol):
                return "BTCUSDT"

            def fetch_candles(self, _symbol, interval, _limit):
                self.intervals.append(interval)
                raise failure

        client = BlockedClient()
        with pytest.raises(type(failure)):
            _technical_for_symbol(client, "BTCUSDT_PERP", settings)
        assert client.intervals == ["4h"]


def test_run_scan_aborts_before_later_symbol_after_binance_ip_ban(tmp_path, monkeypatch):
    from datetime import datetime, timezone
    from types import SimpleNamespace

    import pytest
    import screener.service as service_module
    from screener.binance import BinanceIPBanError
    from screener.coinalyze import ScrapeResult
    from screener.config import DEFAULT_P1_CONFIG
    from screener.models import MarketRow
    from screener.storage import Store

    settings = SimpleNamespace(
        data_dir=tmp_path / "data",
        dry_run=False,
        p1={key: value.copy() for key, value in DEFAULT_P1_CONFIG.items()},
        coinalyze_url="https://coinalyze.net/",
        coinalyze_p_sid="",
        coinalyze_chat_sid="",
        coinalyze_max_pages=20,
        coinalyze_headless=True,
        coinalyze_timeout_ms=30_000,
        binance_base_url="https://fapi.binance.com",
        binance_request_interval_sec=0.0,
        binance_http_proxy="",
        binance_vpn_enabled=False,
        binance_kline_limit=300,
        binance_fetch_orderbook=False,
        telegram_bot_token="token",
        telegram_chat_ids=["chat-1"],
    )
    scraped = ScrapeResult(
        rows=[MarketRow(symbol="AAAUSDT_PERP", name="AAA")],
        fetched_at=datetime.now(timezone.utc),
        contract_type="PERPETUAL",
        pages_loaded=1,
        headers_found=[],
        missing_columns=[],
        source_url=settings.coinalyze_url,
    )
    fetch_kwargs = []

    def fake_fetch_table(**kwargs):
        fetch_kwargs.append(kwargs)
        return scraped

    monkeypatch.setattr(service_module, "fetch_table", fake_fetch_table)
    monkeypatch.setattr(
        service_module,
        "_preliminary_candidate_symbols",
        lambda *_args, **_kwargs: {"AAAUSDT_PERP", "ZZZUSDT_PERP"},
    )
    calls = []

    def abort_on_first_symbol(_client, symbol, _settings):
        calls.append(symbol)
        raise BinanceIPBanError("HTTP 418", retry_after_seconds=300)

    monkeypatch.setattr(service_module, "_technical_for_symbol", abort_on_first_symbol)

    with pytest.raises(BinanceIPBanError, match="HTTP 418"):
        service_module.run_scan_once(settings, dry_run=False)

    assert calls == ["AAAUSDT_PERP"]
    assert fetch_kwargs[0]["timeout_ms"] == settings.coinalyze_timeout_ms
    assert len(fetch_kwargs) == 2 and fetch_kwargs[1]["timeout_ms"] == 15_000
    assert fetch_kwargs[1]["page_attempts"] == 1
    assert fetch_kwargs[0]["page_attempts"] == 3
    assert fetch_kwargs[0]["retry_backoff_sec"] == 3.0
    assert Store(settings.data_dir).binance_cooldown_remaining() > 0


def test_binance_candles_preserve_taker_buy_base_and_quote_volume(monkeypatch):
    client = BinanceClient("https://fapi.binance.com", min_interval_sec=0)
    monkeypatch.setattr(client, "resolve_symbol", lambda _: "BTCUSDT")
    rows, _ = _valid_closed_klines("1h", count=21)
    rows[-1][9] = "4.5"
    rows[-1][10] = "454.5"
    monkeypatch.setattr(client, "_get_json", lambda *_args, **_kwargs: rows)

    candles = client.fetch_candles("BTCUSDT", "1h")

    assert candles[-1].taker_buy_base_volume == 4.5
    assert candles[-1].taker_buy_quote_volume == 454.5


def test_binance_open_interest_history_keeps_base_and_usd_separate(monkeypatch):
    client = BinanceClient("https://fapi.binance.com", min_interval_sec=0)
    captured = {}

    def fake_get_json(path, params):
        captured.update(path=path, params=params)
        return [
            {"symbol": "BTCUSDT", "sumOpenInterest": "12.5", "sumOpenInterestValue": "1250000", "timestamp": 2000},
            {"symbol": "BTCUSDT", "sumOpenInterest": "11.0", "sumOpenInterestValue": "1210000", "timestamp": 1000},
        ]

    monkeypatch.setattr(client, "_get_json", fake_get_json)
    rows = client.fetch_open_interest_history("btcusdt", period="5m", limit=900)

    assert captured["path"] == "/futures/data/openInterestHist"
    assert captured["params"]["limit"] == 500
    assert rows[0]["sumOpenInterest"] == "11.0"
    assert rows[0]["sumOpenInterestValue"] == "1210000"
    assert rows[1]["sumOpenInterest"] == "12.5"
    assert rows[1]["sumOpenInterestValue"] == "1250000"


def test_binance_funding_history_preserves_rate_type(monkeypatch):
    client = BinanceClient("https://fapi.binance.com", min_interval_sec=0)
    monkeypatch.setattr(client, "_get_json", lambda *_args, **_kwargs: [
        {"symbol": "BTCUSDT", "fundingTime": 3000, "fundingRate": "0.0001", "markPrice": "100", "rateType": "Special"},
        {"symbol": "BTCUSDT", "fundingTime": 1000, "fundingRate": "0.00001", "markPrice": "99", "rateType": "Regular"},
    ])

    rows = client.fetch_funding_rate_history("BTCUSDT", limit=1200)

    assert rows[0]["rateType"] == "Regular"
    assert rows[1]["rateType"] == "Special"
    assert rows[1]["markPrice"] == "100"


def test_spot_client_uses_direct_session_and_resolves_multiplier_alias(monkeypatch):
    from screener.binance import SpotMarketClient

    client = SpotMarketClient(min_interval_sec=0)
    captured = {}

    def fake_get_json(path, params=None):
        captured.update(path=path, params=params)
        return {"symbols": [
            {"symbol": "PEPEUSDT", "status": "TRADING", "baseAsset": "PEPE", "quoteAsset": "USDT"},
            {"symbol": "OLDUSDT", "status": "BREAK", "baseAsset": "OLD", "quoteAsset": "USDT"},
        ]}

    monkeypatch.setattr(client, "_get_json", fake_get_json)
    resolved = client.resolve_symbol("1000PEPEUSDT")

    assert client.session.trust_env is False
    assert client.session.proxies == {}
    assert captured["path"] == "/api/v3/exchangeInfo"
    assert captured["params"] == {
        "permissions": "SPOT", "symbolStatus": "TRADING", "showPermissionSets": "false",
    }
    assert resolved is not None
    assert resolved.spot_symbol == "PEPEUSDT"
    assert resolved.base_multiplier == 1000.0


def test_spot_resolver_returns_unavailable_for_missing_active_pair(monkeypatch):
    from screener.binance import SpotMarketClient

    client = SpotMarketClient(min_interval_sec=0)
    monkeypatch.setattr(client, "_get_json", lambda *_args, **_kwargs: {"symbols": [
        {"symbol": "OLDUSDT", "status": "BREAK", "baseAsset": "OLD", "quoteAsset": "USDT"},
    ]})

    assert client.resolve_symbol("OLDUSDT") is None


def test_spot_resolver_accepts_exchange_info_with_empty_legacy_permissions_and_spot_enabled(monkeypatch):
    from screener.binance import SpotMarketClient

    client = SpotMarketClient(min_interval_sec=0)
    monkeypatch.setattr(client, "_get_json", lambda *_args, **_kwargs: {"symbols": [
        {
            "symbol": "PUMPUSDT",
            "status": "TRADING",
            "baseAsset": "PUMP",
            "quoteAsset": "USDT",
            "permissions": [],
            "isSpotTradingAllowed": True,
        },
    ]})

    resolved = client.resolve_symbol("PUMPUSDT")

    assert resolved is not None
    assert resolved.spot_symbol == "PUMPUSDT"
    assert resolved.base_multiplier == 1.0


def test_spot_resolver_still_rejects_explicit_non_spot_permission_metadata(monkeypatch):
    from screener.binance import SpotMarketClient

    client = SpotMarketClient(min_interval_sec=0)
    monkeypatch.setattr(client, "_get_json", lambda *_args, **_kwargs: {"symbols": [
        {
            "symbol": "ALTUSDT", "status": "TRADING",
            "baseAsset": "ALT", "quoteAsset": "USDT",
            "permissions": ["MARGIN"], "isSpotTradingAllowed": False,
        },
    ]})

    assert client.resolve_symbol("ALTUSDT") is None


def test_spot_candles_preserve_taker_buy_quote_volume(monkeypatch):
    from screener.binance import SpotMarketClient

    client = SpotMarketClient(min_interval_sec=0)
    open_time = 1_700_000_000_000 // 300_000 * 300_000
    raw = [[
        open_time, "1.0", "1.2", "0.9", "1.1", "100.0",
        open_time + 299_999, "110.0", 42, "55.0", "60.5", "0",
    ]]
    monkeypatch.setattr(client, "_get_json", lambda *_args, **_kwargs: raw)

    candles = client.fetch_candles("ALTUSDT", "5m", limit=12)

    assert len(candles) == 1
    assert candles[0].taker_buy_base_volume == 55.0
    assert candles[0].taker_buy_quote_volume == 60.5


def test_binance_book_ticker_validates_and_returns_best_bid_ask(monkeypatch):
    from screener.binance import BinanceDataError

    client = BinanceClient("https://fapi.binance.com", min_interval_sec=0)
    monkeypatch.setattr(client, "resolve_symbol", lambda _: "BTCUSDT")
    monkeypatch.setattr(client, "_get_json", lambda *_args, **_kwargs: {
        "symbol": "BTCUSDT", "bidPrice": "100.0", "askPrice": "100.1", "time": 1760000000000,
    })
    quote = client.fetch_book_ticker("BTCUSDT")
    assert quote["best_bid"] == 100.0
    assert quote["best_ask"] == 100.1
    assert quote["source"] == "BINANCE_USDM_BOOK_TICKER"
    assert quote["fetched_at_utc"]

    monkeypatch.setattr(client, "_get_json", lambda *_args, **_kwargs: {
        "symbol": "BTCUSDT", "bidPrice": "100.1", "askPrice": "100.0",
    })
    try:
        client.fetch_book_ticker("BTCUSDT")
    except BinanceDataError as exc:
        assert "crossed" in str(exc).lower()
    else:
        raise AssertionError("Crossed book ticker must fail closed")


def test_binance_bounded_historical_candles_can_opt_into_stale_complete_window(monkeypatch):
    from datetime import datetime, timezone
    from screener.binance import BinanceDataError

    client = BinanceClient("https://fapi.binance.com", min_interval_sec=0)
    monkeypatch.setattr(client, "resolve_symbol", lambda _: "BTCUSDT")
    start = int(datetime(2026, 9, 1, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
    rows = []
    for index in range(12):
        opened = start + index * 300_000
        rows.append([
            opened, "100", "101", "99", "100", "10",
            opened + 299_999, "1000", 10, "5", "500", "0",
        ])
    monkeypatch.setattr(client, "_get_json", lambda *_args, **_kwargs: rows)

    try:
        client.fetch_candles(
            "BTCUSDT", "5m", limit=12, start_time_ms=start,
            end_time_ms=start + 3_599_999,
        )
    except BinanceDataError as exc:
        assert "need at least 20" in str(exc)
    else:
        raise AssertionError("The general chart path must retain its 20-candle minimum")

    candles = client.fetch_candles(
        "BTCUSDT", "5m", limit=12, start_time_ms=start,
        end_time_ms=start + 3_599_999, min_candles=12, allow_stale=True,
    )
    assert len(candles) == 12
    assert candles[0].open_time_ms == start
    assert candles[-1].close_time_ms == start + 3_599_999


def test_spot_candles_raise_explicit_data_gap_instead_of_truncating(monkeypatch):
    import pytest
    from screener.binance import SpotDataError, SpotMarketClient

    client = SpotMarketClient(min_interval_sec=0)
    start = 1_700_000_000_000 // 300_000 * 300_000
    raw = []
    for opened in (start, start + 600_000):
        raw.append([
            opened, "1.0", "1.2", "0.9", "1.1", "100.0",
            opened + 299_999, "110.0", 42, "55.0", "60.5", "0",
        ])
    monkeypatch.setattr(client, "_get_json", lambda *_args, **_kwargs: raw)

    with pytest.raises(SpotDataError, match="DATA_GAP"):
        client.fetch_candles("ALTUSDT", "5m", limit=12, start_time_ms=start,
                             end_time_ms=start + 900_000)


def test_binance_candle_fetch_metadata_reports_gap_and_contiguous_tail(monkeypatch):
    client = BinanceClient("https://fapi.binance.com", min_interval_sec=0)
    monkeypatch.setattr(client, "resolve_symbol", lambda _: "BTCUSDT")
    rows, _ = _valid_closed_klines("1h", count=100)
    removed = rows.pop(5)
    monkeypatch.setattr(client, "_get_json", lambda *_args, **_kwargs: rows)

    candles = client.fetch_candles("BTCUSDT", "1h")

    meta = client.last_candle_fetch_meta[("BTCUSDT", "1h")]
    assert len(candles) == meta["contiguous_count"] == 94
    assert meta["raw_valid_count"] == 99
    assert meta["gap_truncated"] is True
    assert meta["gap_left_open_time_ms"] == removed[0] - 3_600_000
    assert meta["gap_right_open_time_ms"] == removed[0] + 3_600_000


def test_binance_candle_fetch_clears_previous_metadata_before_network_error(monkeypatch):
    client = BinanceClient("https://fapi.binance.com", min_interval_sec=0)
    monkeypatch.setattr(client, "resolve_symbol", lambda _symbol: "BTCUSDT")
    client.last_candle_fetch_meta[("BTCUSDT", "1h")] = {
        "raw_valid_count": 100, "contiguous_count": 100, "gap_truncated": False,
        "gap_left_open_time_ms": None, "gap_right_open_time_ms": None,
    }

    def fail_request(*_args, **_kwargs):
        raise RuntimeError("network unavailable")

    monkeypatch.setattr(client, "_get_json", fail_request)
    try:
        client.fetch_candles("BTCUSDT", "1h")
    except RuntimeError as exc:
        assert "network unavailable" in str(exc)
    else:
        raise AssertionError("Network failure should propagate")
    assert ("BTCUSDT", "1h") not in client.last_candle_fetch_meta


def test_book_ticker_requires_exchange_timestamp(monkeypatch):
    import pytest
    from screener.binance import BinanceDataError
    client = BinanceClient('https://fapi.binance.com', min_interval_sec=0)
    monkeypatch.setattr(client,'resolve_symbol',lambda _: 'BTCUSDT')
    for value in (None, True, 0, -1, '123'):
        monkeypatch.setattr(client,'_get_json',lambda *a, **k: {'symbol':'BTCUSDT','bidPrice':'100','askPrice':'101','time':value})
        with pytest.raises(BinanceDataError): client.fetch_book_ticker('BTCUSDT')
