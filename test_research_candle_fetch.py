import pytest

from scripts.fetch_research_candles import exchange_symbol_map, resolve_symbol, utc_ms


def test_research_fetcher_resolves_base_and_multiplier_aliases():
    info = {"symbols": [
        {"symbol": "BTCUSDT", "baseAsset": "BTC", "quoteAsset": "USDT", "contractType": "PERPETUAL", "status": "TRADING"},
        {"symbol": "1000PEPEUSDT", "baseAsset": "1000PEPE", "quoteAsset": "USDT", "contractType": "PERPETUAL", "status": "TRADING"},
        {"symbol": "OLDUSDT", "baseAsset": "OLD", "quoteAsset": "USDT", "contractType": "PERPETUAL", "status": "BREAK"},
    ]}
    direct, aliases = exchange_symbol_map(info)
    assert resolve_symbol("BTC", direct, aliases) == "BTCUSDT"
    assert resolve_symbol("BTCUSDT", direct, aliases) == "BTCUSDT"
    assert resolve_symbol("PEPE", direct, aliases) == "1000PEPEUSDT"
    assert resolve_symbol("PEPEUSDT", direct, aliases) == "1000PEPEUSDT"
    assert resolve_symbol("OLDUSDT", direct, aliases) is None


def test_research_fetcher_date_bounds_are_utc_midnight():
    assert utc_ms("2026-12-06") == 1_796_515_200_000


def test_research_fetcher_bounds_to_closed_bars_and_contract_onboard_time():
    from scripts.fetch_research_candles import effective_series_bounds

    start, end = effective_series_bounds(
        0, 2_000_000, 300_000, now_ms=1_000_000, onboard_ms=420_000,
    )
    assert start == 300_000  # first potentially listed 5m bucket
    assert end == 900_000    # excludes the currently open 5m bucket


def test_research_fetcher_persists_closed_klines_and_quality_checkpoint(tmp_path, monkeypatch):
    import sqlite3
    import scripts.fetch_research_candles as fetcher

    interval = fetcher.INTERVAL_MS["5m"]
    monkeypatch.setattr(fetcher.time, "time", lambda: 10 * interval / 1000)
    start = 0
    end = 9 * interval
    payload = []
    for i in range(9):
        opened = i * interval
        payload.append([opened, "100", "101", "99", "100.5", "10", opened + interval - 1])
    monkeypatch.setattr(fetcher, "fetch_json", lambda *args, **kwargs: payload)
    conn = sqlite3.connect(tmp_path / "stage2.sqlite")
    try:
        fetcher.init_db(conn)
        fetcher.download_series(
            object(), conn, symbol="BTCUSDT", tf="5m", start_ms=start, end_ms=end,
            base_url="https://example.invalid", timeout=1, max_retries=0,
            request_interval=0, resume=True,
        )
        assert conn.execute("SELECT COUNT(*) FROM stage2_bars WHERE source='futures_5m'").fetchone()[0] == 9
        quality = conn.execute("SELECT rows,expected_rows,complete,status FROM stage2_quality").fetchone()
        assert quality == (9, 9, 1, "COMPLETE")
        checkpoint = conn.execute("SELECT next_ms,requested_start_ms FROM stage2_checkpoint").fetchone()
        assert checkpoint == (end, start)
    finally:
        conn.close()


def test_research_fetcher_strips_known_coinalyze_contract_suffixes():
    direct = {"BTCUSDT": "BTCUSDT", "ETHUSDT": "ETHUSDT"}
    aliases = {}
    for raw in ("BTCUSDT.A", "BTCUSDT_PERP", "BTCUSDT_PERPETUAL", "BTCUSDT-SWAP", "BTCUSDT_PERP.A"):
        assert resolve_symbol(raw, direct, aliases) == "BTCUSDT"
    assert resolve_symbol("ETHUSDT_PERPETUAL", {"ETHUSDT": "ETHUSDT"}, {}) == "ETHUSDT"


def test_research_fetcher_loads_technical_binance_symbol_from_signal_evaluations(tmp_path):
    import json
    from scripts.fetch_research_candles import load_jsonl_symbols

    path = tmp_path / "evaluation.jsonl"
    path.write_text(json.dumps({
        "evaluated_at": "2026-12-10T12:00:00+00:00",
        "symbol": "TOKENUSDT_PERP.A",
        "technical": {"binance_symbol": "1000TOKENUSDT"},
    }) + "\n", encoding="utf-8")
    found = set()
    load_jsonl_symbols(path, found, date_start=1_796_515_200_000, date_end=1_797_379_200_000)
    assert "1000TOKENUSDT" in found
    assert "TOKENUSDT_PERP.A" in found


def test_research_fetcher_http_418_aborts_without_retry(monkeypatch):
    from scripts.fetch_research_candles import fetch_json

    class Response:
        status_code = 418
        text = "banned"
        headers = {"Retry-After": "120"}

    class Session:
        calls = 0
        def get(self, *args, **kwargs):
            self.calls += 1
            return Response()

    session = Session()
    sleeps = []
    monkeypatch.setattr("scripts.fetch_research_candles.time.sleep", sleeps.append)
    with pytest.raises(RuntimeError, match="HTTP 418.*aborting immediately"):
        fetch_json(session, "https://example.invalid", params=None, timeout=1,
                   max_retries=8, request_interval=0)
    assert session.calls == 1
    assert sleeps == [0]
