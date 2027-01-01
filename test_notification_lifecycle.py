from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace

from screener.metrics import analyze_universe
from screener.models import Check, MarketRow, ScenarioResult
from screener.service import _collect_notifications
from screener.storage import Store
from screener.telegram import format_cancellation_message, format_reversal_message


def _market(symbol: str = "FILUSDT_PERP.A", name: str = "Filecoin"):
    return MarketRow(
        symbol=symbol, name=name, price=0.765,
        chg24_pct=-1.0, market_cap_usd=1_000_000_000,
        volume24_usd=250_000_000, oi_usd=100_000_000,
        oi_chg24_pct=-2.0, oi_chg24_usd=-2_000_000,
        oi_chg4h_pct=-0.5, oi_chg4h_usd=-500_000,
        oi_vol_ratio=0.4, oi_mktcap_ratio=0.1, vol_mktcap_ratio=0.25,
        fr_avg_pct=0.001, fr_oiw_pct=0.001, pfr_oiw_pct=0.001,
        liq_total24_usd=1_000_000, liq_long24_usd=800_000, liq_short24_usd=200_000,
        ls_ratio_1d=1.4, futures_imbalance_4h=-5, spot_imbalance_4h=-3,
    )


def _settings():
    return SimpleNamespace(
        telegram_bot_token="test-token",
        telegram_chat_ids=["chat-1"],
        maker_fee_bps=2.0,
        taker_fee_bps=5.0,
        shadow_entry_execution_type="TAKER",
        shadow_exit_execution_type="TAKER",
        shadow_notional_usd=1_000.0,
    )


def _recipient_key():
    from screener.service import _recipient_storage_key
    return _recipient_storage_key("chat-1", _settings())


def _confirmed_result(row, direction: str, scenario_code: str, *, level: float, close: float):
    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    close_time_ms = now_ms - 10 * 60_000
    hour_open = close_time_ms - 3_599_999
    four_hour_open = (close_time_ms // 14_400_000) * 14_400_000 - 14_400_000
    is_long = direction == "LONG"
    scenario = (
        "LONG A — Trend Continuation" if scenario_code == "LONG A"
        else "SHORT D — Long Liquidation Cascade" if scenario_code == "SHORT D"
        else f"{scenario_code} — Test"
    )
    trigger_key = "trend_retest_long" if scenario_code == "LONG A" else "weak_bounce_rejection"
    trigger = (
        {"confirmed": True, "level": level, "atr14": 0.02, "retest_open_time_ms": hour_open}
        if scenario_code == "LONG A"
        else {"confirmed": True, "resistance": level, "atr14": 0.02, "rejection_open_time_ms": hour_open - 3_600_000}
    )
    context_4h = {
        "last_close": close,
        "last_close_time_ms": four_hour_open + 14_400_000 - 1,
        "last_confirmed_support": min(close, level) - 0.02,
        "last_confirmed_resistance": max(close, level) + 0.02,
        "ema20": close,
        "ema50": close - 0.01 if is_long else close + 0.01,
    }
    technical = {
        "binance_symbol": "FILUSDT",
        trigger_key: trigger,
        "pre_send_market_price_at_ms": close_time_ms + 10 * 60_000,
        "last_closed_1h": {
            "open_time_ms": hour_open,
            "close_time_ms": close_time_ms,
            "open": close, "high": close + 0.01, "low": close - 0.01, "close": close,
        },
        "context_4h": context_4h,
    }
    checks = [Check(f"P1 condition {index}", True, "pass", "required") for index in range(6)]
    return ScenarioResult(
        symbol=row.symbol, name=row.market.name, scenario=scenario,
        direction=direction, checks=checks, quality_flags=[],
        status="CONFIRMED_SIGNAL", technical=technical,
    )


def _waiting_short(row, *, last_close: float):
    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    hour_open = (now_ms // 3_600_000) * 3_600_000 - 3_600_000
    return ScenarioResult(
        symbol=row.symbol, name=row.market.name,
        scenario="SHORT D — Long Liquidation Cascade", direction="SHORT",
        checks=[Check("cascade", True, "passed", "P1")], quality_flags=[], status="WAIT_BOUNCE",
        technical={
            "binance_symbol": "FILUSDT",
            "last_closed_1h": {
                "open_time_ms": hour_open,
                "close_time_ms": hour_open + 3_600_000 - 1,
                "open": last_close, "high": last_close + 0.002,
                "low": last_close - 0.002, "close": last_close,
            },
        },
    )


class FakeTelegram:
    sent: list[tuple[str, list[str]]] = []

    def __init__(self, token, chat_ids):
        self.chat_ids = list(chat_ids)
        self.configured = bool(token and chat_ids)

    def send(self, message, chat_ids=None):
        recipients = list(self.chat_ids if chat_ids is None else chat_ids)
        self.sent.append((message, recipients))
        return [
            {"chat_id": chat_id, "sent": True, "delivery_unknown": False, "message_id": len(self.sent)}
            for chat_id in recipients
        ]


def _enriched():
    return analyze_universe([_market()], {"thresholds": {}})[0]


def _activate_short(store: Store, row, *, level: float = 0.7659):
    group = f"{row.symbol}|SHORT D — Long Liquidation Cascade"
    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    hour_open = (now_ms // 3_600_000) * 3_600_000 - 3_600_000
    store.record_notification(
        "old-short-event", 11, recipient_key=_recipient_key(), event_group=group,
        fingerprint="old-short-fingerprint", event_state="ACTIVE", direction="SHORT",
        invalidation_level=level, pair="FILUSDT", scenario_code="SHORT D",
        contract_type="PERPETUAL", delivery_status="SENT",
        entry_reference=0.7660, entry_reference_time_ms=hour_open + 3_599_999,
        entry_reference_1h_open_time_ms=hour_open,
        entry_reference_type="BINANCE_FUTURES_LAST_CLOSED_1H_CLOSE",
        strategy_version="1.0.28",
    )
    return group


def test_cancellation_message_has_requested_standalone_text_and_dot_decimal():
    assert format_cancellation_message("FILUSDT", "SHORT", "SHORT D", 0.7659) == (
        "⚪ <b>СЦЕНАРИЙ ОТМЕНЁН</b> — <code>FILUSDT</code>\n"
        "SHORT D: закрытие 1H выше <code>0.76590000</code>."
    )


def test_reversal_message_is_a_standalone_three_line_post():
    assert format_reversal_message("FILUSDT", "SHORT", "SHORT D", "LONG", "LONG A") == (
        "🔄 <b>РАЗВОРОТ</b> — <code>FILUSDT</code> • контроль P1, историческая прибыльность не доказана\n"
        "SHORT D → LONG A\n"
        "Противоположный сценарий подтверждён закрытыми 1H-свечами."
    )


def test_active_short_is_cancelled_once_and_not_repeated(tmp_path, monkeypatch):
    import screener.service as service

    FakeTelegram.sent = []
    monkeypatch.setattr(service, "TelegramClient", FakeTelegram)
    rows = _enriched()
    row = rows[0]
    store = Store(tmp_path / "state")
    _activate_short(store, row)

    cancelled = _waiting_short(row, last_close=0.7660)
    first = _collect_notifications([cancelled], rows, _settings(), store, True, False)
    assert len(FakeTelegram.sent) == 1
    message, chats = FakeTelegram.sent[0]
    assert chats == ["chat-1"]
    assert message == (
        "⚪ <b>СЦЕНАРИЙ ОТМЕНЁН</b> — <code>FILUSDT</code>\n"
        "SHORT D: закрытие 1H выше <code>0.76590000</code>."
    )
    assert first[0]["type"] == "cancellation"
    assert store.active_notification_states(recipient_keys=[_recipient_key()]) == []
    persisted = store.notifications_path.read_text(encoding="utf-8")
    assert '"chat_id"' not in persisted
    assert "chat-1" not in persisted
    assert "hmac-sha256:" in persisted

    # The CANCELLED state is durable across the next GitHub Actions cron run.
    assert _collect_notifications([cancelled], rows, _settings(), store, True, False) == []
    assert len(FakeTelegram.sent) == 1


def test_long_scenario_is_cancelled_only_after_closed_1h_below_saved_support(tmp_path, monkeypatch):
    import screener.service as service

    FakeTelegram.sent = []
    monkeypatch.setattr(service, "TelegramClient", FakeTelegram)
    rows = _enriched()
    row = rows[0]
    store = Store(tmp_path / "long-state")
    group = f"{row.symbol}|LONG A — Trend Continuation"
    store.record_notification(
        "old-long-event", 10, recipient_key=_recipient_key(), event_group=group,
        fingerprint="old-long", event_state="ACTIVE", direction="LONG",
        invalidation_level=0.7500, pair="FILUSDT", scenario_code="LONG A",
        contract_type="PERPETUAL", delivery_status="SENT",
    )
    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    open_ms = (now_ms // 3_600_000) * 3_600_000 - 3_600_000
    waiting = ScenarioResult(
        symbol=row.symbol, name=row.market.name, scenario="LONG A — Trend Continuation",
        direction="LONG", checks=[], quality_flags=[], status="WAITING_FOR_1H_BREAKOUT_RETEST",
        technical={"binance_symbol": "FILUSDT", "last_closed_1h": {
            "open_time_ms": open_ms, "close_time_ms": open_ms + 3_599_999,
            "open": 0.749, "high": 0.751, "low": 0.748, "close": 0.749,
        }},
    )
    result = _collect_notifications([waiting], rows, _settings(), store, True, False)
    assert result[0]["type"] == "cancellation"
    assert FakeTelegram.sent[0][0] == (
        "⚪ <b>СЦЕНАРИЙ ОТМЕНЁН</b> — <code>FILUSDT</code>\n"
        "LONG A: закрытие 1H ниже <code>0.75000000</code>."
    )


def test_confirmed_opposite_scenario_sends_one_reversal_post_not_a_second_signal(tmp_path, monkeypatch):
    import screener.service as service

    FakeTelegram.sent = []
    monkeypatch.setattr(service, "TelegramClient", FakeTelegram)
    rows = _enriched()
    row = rows[0]
    store = Store(tmp_path / "state")
    old_group = _activate_short(store, row)

    # LONG A is fully confirmed and the closed 1H candle reclaimed the old SHORT level.
    new_long = _confirmed_result(row, "LONG", "LONG A", level=0.7500, close=0.7700)
    outcomes = _collect_notifications([new_long], rows, _settings(), store, True, False)

    assert len(FakeTelegram.sent) == 1
    message, chats = FakeTelegram.sent[0]
    assert chats == ["chat-1"]
    assert message.startswith("🔄 <b>РАЗВОРОТ</b> — <code>FILUSDT</code>")
    assert "SHORT D → LONG A" in message
    assert "СЦЕНАРИЙ ОТМЕНЁН" not in message
    assert "CONFIRMED" not in message
    assert outcomes[0]["type"] == "reversal"

    active = store.active_notification_states(recipient_keys=[_recipient_key()])
    assert len(active) == 1
    assert active[0]["event_group"] == f"{row.symbol}|LONG A — Trend Continuation"
    assert active[0]["direction"] == "LONG"
    opened_signal_id = __import__("hashlib").sha256(
        f"PERPETUAL|old-short-event".encode("utf-8")
    ).hexdigest()
    old_signal_outcomes = [
        item for item in store.signal_outcomes() if item["signal_id"] == opened_signal_id
    ]
    assert {item["outcome_event"] for item in old_signal_outcomes} == {
        "SIGNAL_OPENED", "SIGNAL_REVERSED"
    }
    assert next(item for item in old_signal_outcomes if item["outcome_event"] == "SIGNAL_REVERSED")[
        "as_of_1h_open_time_ms"
    ] == new_long.technical["last_closed_1h"]["open_time_ms"]
    assert _collect_notifications([new_long], rows, _settings(), store, True, False) == []
    assert len(FakeTelegram.sent) == 1


def test_opposite_candidate_does_not_cancel_or_reverse_before_old_level_breaks(tmp_path, monkeypatch):
    import screener.service as service

    FakeTelegram.sent = []
    monkeypatch.setattr(service, "TelegramClient", FakeTelegram)
    rows = _enriched()
    row = rows[0]
    store = Store(tmp_path / "state")
    _activate_short(store, row)

    # The LONG A trigger exists, but the previous SHORT resistance has not been reclaimed.
    long_not_yet_reversed = _confirmed_result(row, "LONG", "LONG A", level=0.7400, close=0.7600)
    assert _collect_notifications([long_not_yet_reversed], rows, _settings(), store, True, False) == []
    assert FakeTelegram.sent == []
    assert len(store.active_notification_states(recipient_keys=[_recipient_key()])) == 1


def test_unconfirmed_opposite_candidate_does_not_create_reversal(tmp_path, monkeypatch):
    import screener.service as service

    FakeTelegram.sent = []
    monkeypatch.setattr(service, "TelegramClient", FakeTelegram)
    rows = _enriched()
    row = rows[0]
    store = Store(tmp_path / "state")
    _activate_short(store, row)

    candidate = _confirmed_result(row, "LONG", "LONG A", level=0.7400, close=0.7600)
    candidate.status = "WAITING_FOR_1H_BREAKOUT_RETEST"
    candidate.technical["trend_retest_long"]["confirmed"] = False
    assert _collect_notifications([candidate], rows, _settings(), store, True, False) == []
    assert FakeTelegram.sent == []
    assert len(store.active_notification_states(recipient_keys=[_recipient_key()])) == 1


def test_old_event_is_cancelled_by_its_saved_level_not_a_new_pivot(tmp_path, monkeypatch):
    import screener.service as service

    FakeTelegram.sent = []
    monkeypatch.setattr(service, "TelegramClient", FakeTelegram)
    rows = _enriched()
    row = rows[0]
    store = Store(tmp_path / "state")
    _activate_short(store, row)

    # Price remains below the old SHORT invalidation level; an unrelated new pivot
    # in the current chart must not cancel the previously delivered event.
    still_active = _waiting_short(row, last_close=0.7600)
    still_active.technical["weak_bounce_rejection"] = {"invalidated": True, "resistance": 0.7700}
    assert _collect_notifications([still_active], rows, _settings(), store, True, False) == []
    assert FakeTelegram.sent == []
    assert len(store.active_notification_states(recipient_keys=[_recipient_key()])) == 1



def test_short_d_is_not_sent_as_entry_but_confirmed_long_signal_is_sent(tmp_path, monkeypatch):
    import screener.service as service

    FakeTelegram.sent = []
    monkeypatch.setattr(service, "TelegramClient", FakeTelegram)
    markets = [_market("FILUSDT_PERP.A", "Filecoin"), _market("ONDOUSDT_PERP.A", "Ondo")]
    rows, _ = analyze_universe(markets, {"thresholds": {}})
    by_symbol = {row.symbol: row for row in rows}
    store = Store(tmp_path / "two-separate-messages")

    short_d = _confirmed_result(
        by_symbol["FILUSDT_PERP.A"], "SHORT", "SHORT D", level=0.7800, close=0.7650
    )
    long_a = _confirmed_result(
        by_symbol["ONDOUSDT_PERP.A"], "LONG", "LONG A", level=0.7400, close=0.7650
    )
    # Give each signal its actual exchange contract; the helper defaults to FILUSDT.
    long_a.technical["binance_symbol"] = "ONDOUSDT"

    outcomes = _collect_notifications(
        [short_d, long_a], rows, _settings(), store,
        contract_alerts_allowed=True, dry_run=False,
    )

    # SHORT D is explicitly context-only; only the confirmed LONG A is sent.
    from screener import telegram as telegram_module
    assert not hasattr(telegram_module, "format_alert_batch")
    assert len(FakeTelegram.sent) == 1
    assert len(outcomes) == 1
    assert outcomes[0]["type"] == "confirmed_signal" and outcomes[0]["sent"]
    messages = [message for message, recipients in FakeTelegram.sent]
    assert all(recipients == ["chat-1"] for _, recipients in FakeTelegram.sent)
    assert any("ONDOUSDT" in message and "LONG A" in message for message in messages)
    assert all("НОВЫЕ ПОДТВЕРЖДЁННЫЕ СЦЕНАРИИ" not in message for message in messages)
    assert all("────────────" not in message for message in messages)
    assert all("P1 · НОВЫЕ СЦЕНАРИИ" not in message for message in messages)
    assert len(store.active_notification_states(recipient_keys=[_recipient_key()])) == 1

    # A following cron run must not resend the already-posted LONG A card.
    repeated = _collect_notifications(
        [short_d, long_a], rows, _settings(), store,
        contract_alerts_allowed=True, dry_run=False,
    )
    assert repeated == []
    assert len(FakeTelegram.sent) == 1


def test_active_signal_is_monitored_and_cancelled_when_symbol_disappears_from_coinalyze(tmp_path, monkeypatch):
    import screener.service as service

    FakeTelegram.sent = []
    monkeypatch.setattr(service, "TelegramClient", FakeTelegram)
    row = _enriched()[0]
    store = Store(tmp_path / "missing-symbol")
    _activate_short(store, row)
    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    hour_open = (now_ms // 3_600_000) * 3_600_000 - 3_600_000
    technical = {
        "binance_symbol": "FILUSDT",
        "last_closed_1h": {
            "open_time_ms": hour_open,
            "close_time_ms": hour_open + 3_599_999,
            "open": 0.7660, "high": 0.7670, "low": 0.7655, "close": 0.7660,
        },
    }

    outcomes = _collect_notifications(
        [], [], _settings(), store, True, False,
        technical_by_symbol={row.symbol: technical},
    )

    assert len(outcomes) == 1 and outcomes[0]["type"] == "cancellation"
    assert FakeTelegram.sent[0][1] == ["chat-1"]
    assert store.active_notification_states(recipient_keys=[_recipient_key()]) == []


def test_missing_symbol_without_fresh_binance_candle_is_not_auto_cancelled(tmp_path, monkeypatch):
    import screener.service as service

    FakeTelegram.sent = []
    monkeypatch.setattr(service, "TelegramClient", FakeTelegram)
    row = _enriched()[0]
    store = Store(tmp_path / "missing-symbol-unknown")
    _activate_short(store, row)

    outcomes = _collect_notifications([], [], _settings(), store, True, False)

    assert outcomes == []
    assert FakeTelegram.sent == []
    assert len(store.active_notification_states(recipient_keys=[_recipient_key()])) == 1


def test_active_symbol_absent_from_coinalyze_remains_a_chart_candidate(tmp_path):
    from screener.config import DEFAULT_P1_CONFIG
    from screener.service import _preliminary_candidate_symbols

    row = _enriched()[0]
    store = Store(tmp_path / "active-candidate")
    _activate_short(store, row)
    settings = SimpleNamespace(
        telegram_bot_token="test-token", telegram_chat_ids=["chat-1"],
        telegram_storage_hash_key="",
        p1=DEFAULT_P1_CONFIG,
    )
    candidates = _preliminary_candidate_symbols([], None, settings, store, contract_type="PERPETUAL")

    assert row.symbol in candidates


def test_contract_guard_blocks_new_signals_but_allows_confirmed_existing_cancellation(tmp_path, monkeypatch):
    import screener.service as service

    FakeTelegram.sent = []
    monkeypatch.setattr(service, "TelegramClient", FakeTelegram)
    row = _enriched()[0]
    store = Store(tmp_path / "guarded-cancellation")
    _activate_short(store, row)
    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    hour_open = (now_ms // 3_600_000) * 3_600_000 - 3_600_000
    technical = {
        "binance_symbol": "FILUSDT",
        "last_closed_1h": {
            "open_time_ms": hour_open,
            "close_time_ms": hour_open + 3_599_999,
            "open": 0.7660, "high": 0.7670, "low": 0.7655, "close": 0.7660,
        },
    }

    outcomes = _collect_notifications(
        [], [], _settings(), store, False, False,
        contract_type="ALL_CONTRACTS",
        technical_by_symbol={row.symbol: technical},
    )

    assert len(outcomes) == 1 and outcomes[0]["type"] == "cancellation"
    assert FakeTelegram.sent[0][1] == ["chat-1"]
    records = [
        __import__("json").loads(line)
        for line in store.notifications_path.read_text(encoding="utf-8").splitlines()
    ]
    cancellation = records[-1]
    assert cancellation["event_state"] == "CANCELLED"
    assert cancellation["contract_type"] == "PERPETUAL"
    assert store.active_notification_states(recipient_keys=[_recipient_key()]) == []


def test_permanent_failure_for_new_signal_is_recorded_and_not_retried(tmp_path, monkeypatch):
    import screener.service as service
    from screener.service import _notification_identity

    class PermanentFailureTelegram(FakeTelegram):
        calls = 0

        def send(self, message, chat_ids=None):
            type(self).calls += 1
            return [{
                "chat_id": (chat_ids or self.chat_ids)[0], "sent": False,
                "delivery_unknown": False, "permanent_failure": True,
                "error": "Telegram HTTP 403",
            }]

    monkeypatch.setattr(service, "TelegramClient", PermanentFailureTelegram)
    PermanentFailureTelegram.calls = 0
    rows = _enriched()
    row = rows[0]
    result = _confirmed_result(row, "LONG", "LONG A", level=0.7500, close=0.7700)
    identity = _notification_identity(result)
    assert identity is not None
    store = Store(tmp_path / "terminal-send-failure")

    first = _collect_notifications([result], rows, _settings(), store, True, False, contract_type="PERPETUAL")
    second = _collect_notifications([result], rows, _settings(), store, True, False, contract_type="PERPETUAL")

    assert len(first) == 1 and len(second) == 0
    assert PermanentFailureTelegram.calls == 1
    assert store.notification_exists(identity[1], recipient_key=_recipient_key(), contract_type="PERPETUAL")
    assert store.active_notification_states(recipient_keys=[_recipient_key()], contract_type="PERPETUAL") == []


def test_permanent_cancellation_failure_is_terminal_without_clearing_active_alert(tmp_path, monkeypatch):
    import screener.service as service

    class PermanentFailureTelegram(FakeTelegram):
        calls = 0

        def send(self, message, chat_ids=None):
            type(self).calls += 1
            return [{
                "chat_id": (chat_ids or self.chat_ids)[0], "sent": False,
                "delivery_unknown": False, "permanent_failure": True,
                "error": "Telegram HTTP 403",
            }]

    monkeypatch.setattr(service, "TelegramClient", PermanentFailureTelegram)
    PermanentFailureTelegram.calls = 0
    rows = _enriched()
    row = rows[0]
    store = Store(tmp_path / "terminal-cancel-failure")
    _activate_short(store, row)
    cancelled = _waiting_short(row, last_close=0.7660)

    first = _collect_notifications([cancelled], rows, _settings(), store, True, False, contract_type="PERPETUAL")
    second = _collect_notifications([cancelled], rows, _settings(), store, True, False, contract_type="PERPETUAL")

    assert first == [] and second == []
    assert PermanentFailureTelegram.calls == 1
    active = store.active_notification_states(recipient_keys=[_recipient_key()], contract_type="PERPETUAL")
    assert len(active) == 1
    assert active[0]["event_key"] == "old-short-event"


def test_active_other_contract_does_not_suppress_current_contract_notification(tmp_path, monkeypatch):
    import screener.service as service
    from screener.service import _notification_identity

    FakeTelegram.sent = []
    monkeypatch.setattr(service, "TelegramClient", FakeTelegram)
    rows = _enriched()
    row = rows[0]
    result = _confirmed_result(row, "LONG", "LONG A", level=0.7500, close=0.7700)
    identity = _notification_identity(result)
    assert identity is not None
    group, event_key, fingerprint, level = identity
    store = Store(tmp_path / "contract-isolated-alerts")
    store.record_notification(
        event_key, 11, recipient_key=_recipient_key(), event_group=group,
        fingerprint=fingerprint, event_state="ACTIVE", direction="LONG",
        invalidation_level=level, pair="FILUSDT", scenario_code="LONG A",
        contract_type="INVERSE", delivery_status="SENT",
    )

    outcomes = _collect_notifications(
        [result], rows, _settings(), store, True, False, contract_type="PERPETUAL"
    )

    assert len(FakeTelegram.sent) == 1
    assert len(outcomes) == 1 and outcomes[0]["type"] == "confirmed_signal"
    active = store.active_notification_states(
        recipient_keys=[_recipient_key()], contract_type="PERPETUAL"
    )
    assert len(active) == 1 and active[0]["contract_type"] == "PERPETUAL"


def test_permanent_reversal_failure_is_recorded_without_replacing_old_active_alert(tmp_path, monkeypatch):
    import screener.service as service

    class PermanentFailureTelegram(FakeTelegram):
        calls = 0

        def send(self, message, chat_ids=None):
            type(self).calls += 1
            return [{
                "chat_id": (chat_ids or self.chat_ids)[0], "sent": False,
                "delivery_unknown": False, "permanent_failure": True,
                "error": "Telegram HTTP 403",
            }]

    monkeypatch.setattr(service, "TelegramClient", PermanentFailureTelegram)
    PermanentFailureTelegram.calls = 0
    rows = _enriched()
    row = rows[0]
    store = Store(tmp_path / "terminal-reversal-failure")
    _activate_short(store, row)
    new_long = _confirmed_result(row, "LONG", "LONG A", level=0.7500, close=0.7700)

    first = _collect_notifications(
        [new_long], rows, _settings(), store, True, False, contract_type="PERPETUAL"
    )
    # No current candidate is needed: the durable marker alone must finish
    # the interrupted state transition.
    second = _collect_notifications(
        [], rows, _settings(), store, True, False, contract_type="PERPETUAL"
    )

    assert len(first) == 1 and first[0]["type"] == "reversal" and not first[0]["sent"]
    assert second == []
    assert PermanentFailureTelegram.calls == 1
    records = list(Store._read_jsonl(store.notifications_path))
    assert any(
        str(item.get("event_key", "")).startswith("FAILED|REVERSAL|")
        and item.get("event_state") == "FAILED"
        for item in records
    )
    active = store.active_notification_states(
        recipient_keys=[_recipient_key()], contract_type="PERPETUAL"
    )
    assert len(active) == 1
    assert active[0]["event_key"] == "old-short-event"


def test_persisted_reversal_marker_recovers_partial_state_without_resending(tmp_path, monkeypatch):
    import screener.service as service

    FakeTelegram.sent = []
    monkeypatch.setattr(service, "TelegramClient", FakeTelegram)
    rows = _enriched()
    row = rows[0]
    store = Store(tmp_path / "reversal-recovery")
    old_group = _activate_short(store, row)
    new_long = _confirmed_result(row, "LONG", "LONG A", level=0.7500, close=0.7700)
    from screener.service import _notification_identity
    identity = _notification_identity(new_long)
    assert identity is not None
    new_group, new_event_key, new_fingerprint, _ = identity
    reversal_key = f"REVERSAL|{row.symbol}|SHORT|LONG|{new_event_key}"

    # A CANCELLED setup from an earlier lifecycle in the same scenario group
    # must not mask recovery of this newer reversal event.
    store.record_notification(
        "CANCEL|old-long-event|123", 66, recipient_key=_recipient_key(),
        event_group=new_group, fingerprint="old-long-fingerprint",
        event_state="CANCELLED", direction="LONG", invalidation_level=0.7500,
        pair="FILUSDT", scenario_code="LONG A", contract_type="PERPETUAL",
        delivery_status="SENT",
    )

    # Simulate a crash after the complete clean-schema reversal record was
    # persisted, but before the old/new per-scenario lifecycle rows were appended.
    opened_at_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    last_1h = new_long.technical["last_closed_1h"]
    store.record_notification(
        reversal_key, 77, recipient_key=_recipient_key(),
        event_group=f"REVERSAL|{row.symbol}|SHORT|LONG",
        fingerprint=new_fingerprint, event_state="SENT", direction="LONG",
        invalidation_level=identity[3], pair="FILUSDT", scenario_code="LONG A",
        contract_type="PERPETUAL", delivery_status="SENT",
        entry_reference=0.77, entry_reference_time_ms=opened_at_ms - 1_000,
        entry_reference_1h_open_time_ms=last_1h["open_time_ms"],
        entry_reference_type="BINANCE_USDM_BEST_ASK_QUOTE_AT_SIGNAL",
        signal_opened_at_ms=opened_at_ms, pre_send_market_price=0.77,
        pre_send_market_price_at_ms=opened_at_ms - 1_000,
        pre_send_market_price_source="BINANCE_BEST_ASK",
        strategy_version="clean-start-test", shadow_maker_fee_bps=2.0,
        shadow_taker_fee_bps=5.0, shadow_entry_execution_type="TAKER",
        shadow_exit_execution_type="TAKER", shadow_notional_usd=1_000.0,
    )

    first = _collect_notifications(
        [new_long], rows, _settings(), store, True, False, contract_type="PERPETUAL"
    )
    second = _collect_notifications(
        [new_long], rows, _settings(), store, True, False, contract_type="PERPETUAL"
    )

    assert first == [] and second == []
    assert FakeTelegram.sent == []
    assert store.latest_notification_state(
        old_group, recipient_key=_recipient_key(), contract_type="PERPETUAL"
    )["event_state"] == "REVERSED"
    assert store.latest_notification_state(
        new_group, recipient_key=_recipient_key(), contract_type="PERPETUAL"
    )["event_state"] == "ACTIVE"
    active = store.active_notification_states(
        recipient_keys=[_recipient_key()], contract_type="PERPETUAL"
    )
    assert len(active) == 1 and active[0]["event_group"] == new_group


def test_incomplete_reversal_marker_is_not_rebuilt_from_current_candidate(tmp_path, monkeypatch):
    import screener.service as service

    FakeTelegram.sent = []
    monkeypatch.setattr(service, "TelegramClient", FakeTelegram)
    rows = _enriched()
    row = rows[0]
    store = Store(tmp_path / "incomplete-clean-start-marker")
    new_long = _confirmed_result(row, "LONG", "LONG A", level=0.7500, close=0.7700)
    identity = service._notification_identity(new_long)
    assert identity is not None
    new_group, new_event_key, new_fingerprint, new_level = identity

    # The target group already has a terminal row, while the reversal marker
    # carries a level but omits the immutable entry/fee snapshot required by
    # the clean-start schema. A current candidate must not fill those gaps.
    store.record_notification(
        new_event_key, 66, recipient_key=_recipient_key(),
        event_group=new_group, fingerprint="cancelled-clean-start-fp",
        event_state="CANCELLED", direction="LONG", invalidation_level=new_level,
        pair="FILUSDT", scenario_code="LONG A", contract_type="PERPETUAL",
        delivery_status="SENT",
    )
    store.record_notification(
        f"REVERSAL|{row.symbol}|SHORT|LONG|{new_event_key}", 77,
        recipient_key=_recipient_key(),
        event_group=f"REVERSAL|{row.symbol}|SHORT|LONG",
        fingerprint=new_fingerprint, event_state="SENT", direction="LONG",
        invalidation_level=new_level, pair="FILUSDT", scenario_code="LONG A",
        related_event_keys=["old-short-event"], contract_type="PERPETUAL",
        delivery_status="SENT",
    )

    assert _collect_notifications(
        [new_long], rows, _settings(), store, True, False, contract_type="PERPETUAL"
    ) == []
    assert FakeTelegram.sent == []
    latest = store.latest_notification_state(
        new_group, recipient_key=_recipient_key(), contract_type="PERPETUAL"
    )
    assert latest is not None and latest["event_state"] == "CANCELLED"


def test_retryable_reversal_failure_does_not_fall_through_to_separate_cancellation(tmp_path, monkeypatch):
    import screener.service as service

    class RetryableReversalTelegram(FakeTelegram):
        calls = 0

        def send(self, message, chat_ids=None):
            type(self).calls += 1
            self.sent.append((message, list(chat_ids or self.chat_ids)))
            if type(self).calls == 1:
                return [{
                    "chat_id": (chat_ids or self.chat_ids)[0],
                    "sent": False,
                    "delivery_unknown": False,
                    "permanent_failure": False,
                    "error": "Telegram rate limit",
                }]
            return [{
                "chat_id": (chat_ids or self.chat_ids)[0],
                "sent": True,
                "delivery_unknown": False,
                "message_id": 999,
            }]

    RetryableReversalTelegram.calls = 0
    RetryableReversalTelegram.sent = []
    monkeypatch.setattr(service, "TelegramClient", RetryableReversalTelegram)
    rows = _enriched()
    row = rows[0]
    row.market.price = 0.766  # current market snapshot remains above the new LONG invalidation
    store = Store(tmp_path / "retryable-reversal")
    _activate_short(store, row, level=0.7659)
    opposite = _confirmed_result(row, "LONG", "LONG A", level=0.765, close=0.766)
    opposite.technical["trend_retest_long"]["atr14"] = 0.001

    outcomes = _collect_notifications([opposite], rows, _settings(), store, True, False)

    assert len(RetryableReversalTelegram.sent) == 1
    assert outcomes[0]["type"] == "reversal"
    assert outcomes[0]["delivery"]["error"] == "Telegram rate limit"
    assert service._has_retryable_notification_failures(outcomes) is True
    assert len(store.active_notification_states(recipient_keys=[_recipient_key()])) == 1
    # If the cancellation loop had fallen through, the fake client would have
    # succeeded on its second call and cleared the old ACTIVE state.
    assert RetryableReversalTelegram.calls == 1


def test_retryable_new_signal_delivery_is_not_persisted_as_sent_and_can_retry(tmp_path, monkeypatch):
    import screener.service as service

    class FirstAttemptRateLimitedTelegram(FakeTelegram):
        calls = 0

        def send(self, message, chat_ids=None):
            type(self).calls += 1
            self.sent.append((message, list(chat_ids or self.chat_ids)))
            if type(self).calls == 1:
                return [{
                    "chat_id": (chat_ids or self.chat_ids)[0],
                    "sent": False,
                    "delivery_unknown": False,
                    "permanent_failure": False,
                    "error": "Telegram rate limit",
                }]
            return [{
                "chat_id": (chat_ids or self.chat_ids)[0],
                "sent": True,
                "delivery_unknown": False,
                "message_id": 101,
            }]

    FirstAttemptRateLimitedTelegram.calls = 0
    FirstAttemptRateLimitedTelegram.sent = []
    monkeypatch.setattr(service, "TelegramClient", FirstAttemptRateLimitedTelegram)
    rows = _enriched()
    row = rows[0]
    store = Store(tmp_path / "retry-new-signal")
    result = _confirmed_result(row, "LONG", "LONG A", level=0.760, close=0.766)
    result.technical["trend_retest_long"]["atr14"] = 0.006
    identity = service._notification_identity(result)
    assert identity is not None
    event_key = identity[1]

    first = _collect_notifications([result], rows, _settings(), store, True, False)
    assert first[0]["delivery"]["error"] == "Telegram rate limit"
    assert service._has_retryable_notification_failures(first) is True
    assert store.notification_exists(event_key, recipient_key=_recipient_key(), contract_type="PERPETUAL") is False
    assert store.active_notification_states(recipient_keys=[_recipient_key()]) == []

    second = _collect_notifications([result], rows, _settings(), store, True, False)
    assert second[0]["sent"] is True
    assert FirstAttemptRateLimitedTelegram.calls == 2
    assert store.notification_exists(event_key, recipient_key=_recipient_key(), contract_type="PERPETUAL") is True
    assert len(store.active_notification_states(recipient_keys=[_recipient_key()])) == 1



def test_reversal_recovers_new_active_state_after_crash_between_old_and_new_writes(tmp_path, monkeypatch):
    import pytest
    import screener.service as service

    FakeTelegram.sent = []
    monkeypatch.setattr(service, "TelegramClient", FakeTelegram)
    rows = _enriched()
    row = rows[0]
    store = Store(tmp_path / "reversal-crash-after-old-state")
    _activate_short(store, row)
    new_long = _confirmed_result(row, "LONG", "LONG A", level=0.7500, close=0.7700)

    from types import SimpleNamespace
    class QuoteClient:
        def fetch_book_ticker(self, *args, **kwargs):
            return {"best_bid":.7699,"best_ask":.7700,"event_time_ms":int(datetime.now(timezone.utc).timestamp()*1000)}
    quote_client=QuoteClient()
    original_record = store.record_notification
    crashed = {"done": False}

    def crash_after_old_state(*args, **kwargs):
        original_record(*args, **kwargs)
        if kwargs.get("event_state") == "REVERSED" and not crashed["done"]:
            crashed["done"] = True
            raise RuntimeError("simulated crash after OLD_STATE=REVERSED")

    store.record_notification = crash_after_old_state
    with pytest.raises(RuntimeError, match="OLD_STATE=REVERSED"):
        _collect_notifications(
            [new_long], rows, _settings(), store, True, False, contract_type="PERPETUAL",
            fetched_at=datetime.now(timezone.utc),binance_client=quote_client,
        )

    # The reversal message and old terminal state are durable, but the new ACTIVE
    # record was not written before the simulated process death.
    assert len(FakeTelegram.sent) == 1
    assert store.active_notification_states(
        recipient_keys=[_recipient_key()], contract_type="PERPETUAL"
    ) == []

    store.record_notification = original_record
    second = _collect_notifications(
        [new_long], rows, _settings(), store, True, False, contract_type="PERPETUAL",
        fetched_at=datetime.now(timezone.utc),binance_client=quote_client,
    )

    assert second == []
    assert len(FakeTelegram.sent) == 1
    active = store.active_notification_states(
        recipient_keys=[_recipient_key()], contract_type="PERPETUAL"
    )
    assert len(active) == 1
    assert active[0]["direction"] == "LONG"


def test_telegram_debug_transport_logger_cannot_emit_token_bearing_request_path():
    import logging
    import screener.telegram  # noqa: F401

    assert logging.getLogger("urllib3.connectionpool").level >= logging.WARNING


def test_telegram_non_object_success_payload_is_classified_unknown(monkeypatch):
    import screener.telegram as telegram_module
    from screener.telegram import TelegramClient

    class Response:
        status_code = 200

        @staticmethod
        def json():
            return ["unexpected", "shape"]

        @staticmethod
        def raise_for_status():
            return None

    monkeypatch.setattr(telegram_module.requests, "post", lambda *_args, **_kwargs: Response())
    client = TelegramClient(
        "token", ["12345"], min_interval_per_chat_sec=0, min_interval_global_sec=0
    )

    result = client.send("test")

    assert result[0]["sent"] is False
    assert result[0]["delivery_unknown"] is True
    assert "non-object JSON" in result[0]["error"]


def test_old_reversal_marker_does_not_reverse_a_later_reentry_on_the_old_side(tmp_path, monkeypatch):
    import screener.service as service

    monkeypatch.setattr(service, "TelegramClient", FakeTelegram)
    rows = _enriched()
    row = rows[0]
    symbol = row.symbol
    recipient = _recipient_key()
    store = Store(tmp_path / "old-marker-later-reentry")
    old_group = f"{symbol}|SHORT A — Trend Continuation"
    new_group = f"{symbol}|LONG A — Trend Continuation"
    marker_new_key = f"{new_group}|100"
    store.record_notification(
        "old-short-event", 1, recipient_key=recipient, contract_type="PERPETUAL",
        event_group=old_group, fingerprint="old-fingerprint", event_state="ACTIVE",
        direction="SHORT", invalidation_level=1.2, delivery_status="SENT",
    )
    store.record_notification(
        f"REVERSAL|{symbol}|SHORT|LONG|{marker_new_key}", 2,
        recipient_key=recipient, contract_type="PERPETUAL",
        event_group=f"REVERSAL|{symbol}|SHORT|LONG", fingerprint="new-fingerprint",
        event_state="SENT", direction="LONG", invalidation_level=1.1,
        pair="ALTUSDT", scenario_code="LONG A", related_event_keys=["old-short-event"],
        delivery_status="SENT",
    )
    store.record_notification(
        "later-short-reentry", 3, recipient_key=recipient, contract_type="PERPETUAL",
        event_group=old_group, fingerprint="later-fingerprint", event_state="ACTIVE",
        direction="SHORT", invalidation_level=1.25, delivery_status="SENT",
    )

    service._collect_notifications(
        [], rows, _settings(), store, True, False, contract_type="PERPETUAL"
    )

    active = store.active_notification_states(
        recipient_keys=[recipient], contract_type="PERPETUAL"
    )
    assert len(active) == 1
    assert active[0]["event_key"] == "later-short-reentry"
    assert active[0]["event_state"] == "ACTIVE"


def test_orphan_reversal_marker_recovers_after_old_cancelled_new_group_state(tmp_path, monkeypatch):
    import screener.service as service

    FakeTelegram.sent = []
    monkeypatch.setattr(service, "TelegramClient", FakeTelegram)
    rows = _enriched()
    row = rows[0]
    store = Store(tmp_path / "orphan-reversal-old-cancelled")
    old_group = _activate_short(store, row)
    new_long = _confirmed_result(row, "LONG", "LONG A", level=0.7500, close=0.7700)
    identity = service._notification_identity(new_long)
    assert identity is not None
    new_group, new_event_key, new_fingerprint, new_level = identity
    reversal_key = f"REVERSAL|{row.symbol}|SHORT|LONG|{new_event_key}"

    # The old SHORT has already been transitioned, so only the durable marker
    # remains to reconcile. The LONG group contains a stale cancellation.
    store.record_notification(
        "OLD_STATE|old-short-event|REVERSED", 77, recipient_key=_recipient_key(),
        event_group=old_group, fingerprint="old-short-fingerprint",
        event_state="REVERSED", direction="SHORT", invalidation_level=0.7659,
        pair="FILUSDT", scenario_code="SHORT D", contract_type="PERPETUAL",
        delivery_status="SENT",
    )
    store.record_notification(
        "CANCEL|older-long-event|123", 66, recipient_key=_recipient_key(),
        event_group=new_group, fingerprint="older-long-fingerprint",
        event_state="CANCELLED", direction="LONG", invalidation_level=new_level,
        pair="FILUSDT", scenario_code="LONG A", contract_type="PERPETUAL",
        delivery_status="SENT",
    )
    opened_at_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    last_1h = new_long.technical["last_closed_1h"]
    store.record_notification(
        reversal_key, 88, recipient_key=_recipient_key(),
        event_group=f"REVERSAL|{row.symbol}|SHORT|LONG",
        fingerprint=new_fingerprint, event_state="SENT", direction="LONG",
        invalidation_level=new_level, pair="FILUSDT", scenario_code="LONG A",
        related_event_keys=["old-short-event"], contract_type="PERPETUAL",
        delivery_status="SENT", entry_reference=0.77,
        entry_reference_time_ms=opened_at_ms - 1_000,
        entry_reference_1h_open_time_ms=last_1h["open_time_ms"],
        entry_reference_type="BINANCE_USDM_BEST_ASK_QUOTE_AT_SIGNAL",
        signal_opened_at_ms=opened_at_ms, pre_send_market_price=0.77,
        pre_send_market_price_at_ms=opened_at_ms - 1_000,
        pre_send_market_price_source="BINANCE_BEST_ASK",
        strategy_version="clean-start-test", shadow_maker_fee_bps=2.0,
        shadow_taker_fee_bps=5.0, shadow_entry_execution_type="TAKER",
        shadow_exit_execution_type="TAKER", shadow_notional_usd=1_000.0,
    )

    assert _collect_notifications(
        [], rows, _settings(), store, True, False, contract_type="PERPETUAL"
    ) == []
    assert FakeTelegram.sent == []
    recovered = store.latest_notification_state(
        new_group, recipient_key=_recipient_key(), contract_type="PERPETUAL"
    )
    assert recovered is not None
    assert recovered["event_key"] == new_event_key
    assert recovered["event_state"] == "ACTIVE"


def test_sent_signal_uses_fresh_directional_binance_quote_as_entry_reference(monkeypatch, tmp_path):
    import screener.service as service

    monkeypatch.setattr(service, "TelegramClient", FakeTelegram)
    rows = _enriched()
    row = rows[0]
    result = _confirmed_result(row, "LONG", "LONG A", level=0.75, close=0.766)
    store = Store(tmp_path / "quote-entry")

    class FreshQuote:
        calls = 0

        def fetch_book_ticker(self, symbol):
            type(self).calls += 1
            assert symbol == "FILUSDT"
            return {
                "symbol": symbol, "best_bid": 0.7658, "best_ask": 0.7662,
                "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
                "event_time_ms": int(datetime.now(timezone.utc).timestamp()*1000),
                "source": "BINANCE_USDM_BOOK_TICKER",
            }

    quote_client = FreshQuote()
    settings = _settings()
    settings.telegram_chat_ids = ["chat-1", "chat-2"]
    outcomes = _collect_notifications(
        [result], rows, settings, store, True, False,
        binance_client=quote_client,
    )

    assert len(outcomes) == 2 and all(item["sent"] for item in outcomes)
    assert quote_client.calls == 2
    from screener.service import _recipient_storage_key
    recipient_keys = [_recipient_storage_key(chat, settings) for chat in settings.telegram_chat_ids]
    active = store.active_notification_states(recipient_keys=recipient_keys, contract_type="PERPETUAL")
    assert len(active) == 2
    assert {item["entry_reference"] for item in active} == {0.7662}
    assert {item["entry_reference_type"] for item in active} == {"BINANCE_USDM_BEST_ASK_QUOTE_AT_SIGNAL"}
    assert {item["pre_send_market_price_source"] for item in active} == {"BINANCE_BEST_ASK"}
    assert len({item["signal_opened_at_ms"] for item in active}) == 1
    assert active[0]["signal_opened_at_ms"] >= active[0]["pre_send_market_price_at_ms"]


def test_later_recipient_revalidates_fresh_quote_after_original_snapshot_is_older_than_30s(monkeypatch):
    import screener.service as service

    row = _enriched()[0]
    result = _confirmed_result(row, "LONG", "LONG A", level=0.75, close=0.766)
    result.technical["signal_opened_at_ms"] = int(datetime.now(timezone.utc).timestamp() * 1000) - 60_000
    result.technical["pre_send_market_price"] = 0.766
    result.technical["pre_send_market_price_source"] = "BINANCE_BEST_ASK"
    result.technical["pre_send_market_price_at_ms"] = int(datetime.now(timezone.utc).timestamp() * 1000) - 60_000

    class FreshQuote:
        calls = 0
        def fetch_book_ticker(self, symbol):
            self.calls += 1
            return {
                "best_bid": 0.7658, "best_ask": 0.7662,
                "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
                "event_time_ms": int(datetime.now(timezone.utc).timestamp()*1000),
            }

    quote = FreshQuote()
    assert service._pre_send_price_guard(
        result, row, _settings(), binance_client=quote, fetched_at=datetime.now(timezone.utc),
    ) is True
    assert quote.calls == 1
    # The fresh check must not mutate the immutable entry reference frozen for recipient 1.
    assert result.technical["pre_send_market_price"] == 0.766
    assert result.technical["pre_send_market_price_at_ms"] < int(datetime.now(timezone.utc).timestamp() * 1000) - 30_000


def test_other_exchange_pair_cannot_cancel_active_alert(tmp_path, monkeypatch):
    import screener.service as service
    FakeTelegram.sent = []
    monkeypatch.setattr(service, "TelegramClient", FakeTelegram)
    row = _enriched()[0]
    store = Store(tmp_path / "wrong-pair")
    _activate_short(store, row)
    technical = _waiting_short(row, last_close=100.0).technical
    technical["binance_symbol"] = "DIFFERENTUSDT"
    assert _collect_notifications([], [], _settings(), store, False, False,
                                  technical_by_symbol={row.symbol: technical}) == []
    assert FakeTelegram.sent == []
    assert len(store.active_notification_states(recipient_keys=[_recipient_key()])) == 1


def test_persisted_pair_still_cancels_when_current_alias_changed(tmp_path, monkeypatch):
    import screener.service as service
    FakeTelegram.sent = []
    monkeypatch.setattr(service, "TelegramClient", FakeTelegram)
    row = _enriched()[0]
    store = Store(tmp_path / "exact-pair")
    _activate_short(store, row)
    alias = _waiting_short(row, last_close=100.0).technical
    alias["binance_symbol"] = "DIFFERENTUSDT"
    exact = _waiting_short(row, last_close=0.7700).technical
    outcomes = _collect_notifications([], [], _settings(), store, False, False,
        technical_by_symbol={row.symbol: alias, "FILUSDT": exact})
    assert len(outcomes) == len(FakeTelegram.sent) == 1
    assert outcomes[0]["type"] == "cancellation"
    assert "<code>FILUSDT</code>" in FakeTelegram.sent[0][0]


def test_other_exchange_pair_cannot_reverse_active_alert(tmp_path, monkeypatch):
    import screener.service as service
    FakeTelegram.sent = []
    monkeypatch.setattr(service, "TelegramClient", FakeTelegram)
    rows = _enriched()
    row = rows[0]
    store = Store(tmp_path / "other-reversal")
    _activate_short(store, row)
    candidate = _confirmed_result(row, "LONG", "LONG A", level=.75, close=.77)
    candidate.technical["binance_symbol"] = "DIFFERENTUSDT"
    assert _collect_notifications([candidate], rows, _settings(), store, True, False) == []
    assert FakeTelegram.sent == []
    assert store.active_notification_states(recipient_keys=[_recipient_key()])[0]["direction"] == "SHORT"


def test_source_timeout_reports_partial_when_p1_cancellation_requires_manual_review(tmp_path, monkeypatch):
    from hashlib import sha256
    import screener.service as service
    from screener.coinalyze import CoinalyzeTimeoutError
    from screener.history import ResearchHistory
    from screener.models import Candle

    settings = _settings()
    settings.data_dir = tmp_path / "source-less-manual"
    settings.dry_run = False
    settings.p1 = {"scanner": {}}
    settings.binance_base_url = "https://fapi.binance.com"
    settings.binance_request_interval_sec = 0.0
    settings.binance_http_proxy = None
    settings.binance_vpn_enabled = False
    FakeTelegram.sent = []
    monkeypatch.setattr(service, "TelegramClient", FakeTelegram)
    row = _enriched()[0]
    store = Store(settings.data_dir)
    _activate_short(store, row)
    history = ResearchHistory(settings.data_dir)
    base = sha256(b"PERPETUAL|prior-ambiguous-entry").hexdigest()
    did = history.prepare_delivery(_recipient_key(), row.symbol, "LONG", "P1_ENTRY", base, clock_id=None,
        intent={"event_key_sha256":base,"generation":0,"contract_type":"PERPETUAL",
                "decision_id":"a"*32,"message_sha256":"b"*64,"action":"P1_ENTRY",
                "quote_event_ms":1798859045000,"entry_reference":1.0})
    history.finish_delivery(did, "UNKNOWN", reason="TELEGRAM_DELIVERY_UNKNOWN")
    hour_open = (int(datetime.now(timezone.utc).timestamp()*1000)//3_600_000-1)*3_600_000
    class FakeBinance:
        def __init__(self,*args,**kwargs): pass
        def fetch_candles(self, pair, *args, **kwargs):
            assert pair == "FILUSDT"
            return [Candle(hour_open,hour_open+3_599_999,.765,.78,.76,.77,1,1,1)]
    monkeypatch.setattr(service, "BinanceClient", FakeBinance)
    monkeypatch.setattr(service, "_record_signal_progress", lambda *args, **kwargs: 0)
    monkeypatch.setattr(service, "_fetch_with_flow_recovery",
                        lambda *_: (_ for _ in ()).throw(CoinalyzeTimeoutError("timeout")))
    result = service.run_scan_once(settings, dry_run=False)
    assert result["status"] == "COINALYZE_TIMEOUT_MAINTENANCE_PARTIAL"
    assert result["manual_review_required"] and result["manual_review_count"] == 1
    assert result["maintenance"]["cancellations_checked"] == 1
    assert not result["retryable_delivery_failures"]
    assert not result["poll_state_updated"]
    assert result["notifications"][0]["reason"] == "P1_PRIOR_CLAIM_MANUAL_REVIEW"
    assert result["notifications"][0]["manual_review_required"]
    assert FakeTelegram.sent == []
    assert len(Store(settings.data_dir).active_notification_states(recipient_keys=[_recipient_key()])) == 1
