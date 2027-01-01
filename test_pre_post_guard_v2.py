"""Regression tests for the live pre-POST guard. No real network calls."""
from datetime import datetime, timezone, timedelta
import hashlib
import json

import pytest

import screener.service as service
import screener.telegram as tg
from screener.storage import Store
from test_notification_lifecycle import (
    _activate_short, _confirmed_result, _enriched, _settings,
)


class Response:
    def __init__(self, status, payload):
        self.status_code = status
        self.payload = payload

    def json(self):
        return self.payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise tg.requests.HTTPError(f"HTTP {self.status_code}")


class FakeClock:
    def __init__(self, monkeypatch):
        self.base = datetime.now(timezone.utc)
        self.elapsed = 0.0
        self.sleeps = []
        clock = self

        class ClockDateTime(datetime):
            @classmethod
            def now(cls, tz=None):
                value = clock.base + timedelta(seconds=clock.elapsed)
                return value.astimezone(tz) if tz is not None else value.replace(tzinfo=None)

        monkeypatch.setattr(service, "datetime", ClockDateTime)
        monkeypatch.setattr(tg, "datetime", ClockDateTime)
        monkeypatch.setattr(tg.time, "monotonic", lambda: self.elapsed + 100.0)
        monkeypatch.setattr(tg.time, "sleep", self.sleep)

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.elapsed += seconds

    def now_ms(self):
        return int((self.base + timedelta(seconds=self.elapsed)).timestamp() * 1000)


class Quotes:
    def __init__(self, clock, prices):
        self.clock = clock
        self.prices = iter(prices)
        self.calls = []

    def fetch_book_ticker(self, pair):
        ask = next(self.prices)
        self.calls.append((self.clock.elapsed, ask))
        return {
            "symbol": pair,
            "best_bid": ask - 0.0004,
            "best_ask": ask,
            "event_time_ms": self.clock.now_ms(),
        }


def decisions(store):
    rows = []
    for path in sorted(store.decision_attempts_dir.glob("*.jsonl")):
        rows.extend(json.loads(line) for line in path.read_text().splitlines() if line)
    return rows


def make_entry(monkeypatch, tmp_path, quote_prices, responses, *, chat_ids=("chat-1",),
               global_pace=0.0, reversal=False):
    rows = _enriched()
    result = _confirmed_result(rows[0], "LONG", "LONG A", level=0.75, close=0.766)
    clock = FakeClock(monkeypatch)
    quote = Quotes(clock, quote_prices)
    settings = _settings()
    settings.telegram_chat_ids = list(chat_ids)
    store = Store(tmp_path / "data")
    if reversal:
        _activate_short(store, rows[0], level=0.7659)
    posts = []
    scripted = iter(responses)

    def fake_post(_url, *, json, timeout):
        posts.append((clock.elapsed, dict(json)))
        response = next(scripted)
        if isinstance(response, Exception):
            raise response
        return response

    monkeypatch.setattr(tg.requests, "post", fake_post)
    telegram = tg.TelegramClient(
        settings.telegram_bot_token, settings.telegram_chat_ids,
        min_interval_per_chat_sec=0.0,
        min_interval_global_sec=global_pace,
    )

    def scan():
        return service._collect_notifications(
            [result], rows, settings, store, True, False,
            fetched_at=clock.base, binance_client=quote, telegram_client=telegram,
            technical_by_symbol={rows[0].symbol: result.technical},
        )

    return clock, quote, posts, settings, store, result, scan


def active(store, settings):
    keys = [service._recipient_storage_key(chat, settings) for chat in settings.telegram_chat_ids]
    return store.active_notification_states(recipient_keys=keys, contract_type="PERPETUAL")


def test_429_wait_refreshes_book_guard_text_and_actual_decision(monkeypatch, tmp_path):
    clock, quote, posts, settings, store, result, scan = make_entry(
        monkeypatch, tmp_path, [0.7662, 0.7672],
        [Response(429, {"ok": False, "parameters": {"retry_after": 75}}),
         Response(200, {"ok": True, "result": {"message_id": 88}})],
    )
    outcomes = scan()
    assert len(outcomes) == 1 and outcomes[0]["sent"]
    assert clock.sleeps == [75.0]
    assert quote.calls == [(0.0, 0.7662), (75.0, 0.7672)]
    assert [when for when, _ in posts] == [0.0, 75.0]
    first, second = [p[1]["text"] for p in posts]
    assert "Entry: <code>0,76620000</code>" in first
    assert "Entry: <code>0,76720000</code>" in second
    assert "Current: <code>0,76720000</code>" in second
    rows = decisions(store)
    assert len(rows) == 2
    assert [r["decision_status"] for r in rows] == ["PASS", "PASS"]
    assert [r["market_price"] for r in rows] == [0.7662, 0.7672]
    attempts = outcomes[0]["delivery"]["post_attempts"]
    assert len(attempts) == 2
    assert [x["outcome"] for x in attempts] == ["RATE_LIMIT_NOT_DELIVERED", "SENT"]
    for row, attempt, text in zip(rows, attempts, [first, second]):
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        assert row["transport_message_sha256"] == digest == attempt["payload_sha256"]
        assert row["transport_message_text"] == text
        assert row["decision_id"] == attempt["decision_id"]
    assert rows[1]["quote_event_ms"] - rows[0]["quote_event_ms"] == 75_000
    [signal] = active(store, settings)
    assert signal["entry_reference"] == pytest.approx(0.7672)
    telemetry = signal["signal_telemetry"]
    assert telemetry["delivery_market_price_at_post"] == pytest.approx(0.7672)
    assert telemetry["send_attempt_at_ms"] == attempts[-1]["post_started_at_ms"]
    assert telemetry["delivery_post_attempts"] == attempts
    assert "test-token" not in repr(rows) and "chat-1" not in repr(rows)


def test_429_then_quote_outside_guard_never_posts_stale_retry(monkeypatch, tmp_path):
    clock, quote, posts, settings, store, result, scan = make_entry(
        monkeypatch, tmp_path, [0.7662, 0.7900],
        [Response(429, {"ok": False, "parameters": {"retry_after": 75}})],
    )
    [outcome] = scan()
    assert outcome["suppressed"] and outcome["reason"] == "PRE_SEND_PRICE_GUARD"
    assert not outcome["sent"]
    assert quote.calls == [(0.0, 0.7662), (75.0, 0.7900)]
    assert len(posts) == 1
    assert active(store, settings) == []
    rows = decisions(store)
    assert [r["decision_status"] for r in rows] == ["PASS", "REJECT"]
    assert rows[1]["market_price"] == pytest.approx(0.7900)
    assert len(store.pre_send_rejections()) == 1
    assert not service._has_retryable_notification_failures([outcome])


def test_slow_evidence_write_rejects_quote_that_expires_before_post(monkeypatch, tmp_path):
    clock, quote, posts, settings, store, result, scan = make_entry(
        monkeypatch, tmp_path, [0.7662], [],
    )
    original = store.record_decision_attempt

    def slow_write(record):
        value = original(record)
        if record["decision_status"] == "PASS":
            clock.elapsed += 31.0
        return value

    monkeypatch.setattr(store, "record_decision_attempt", slow_write)
    [outcome] = scan()
    assert outcome["suppressed"] and outcome["reason"] == "PRE_SEND_PRICE_GUARD"
    assert len(posts) == 0 and len(quote.calls) == 1
    rows = decisions(store)
    assert [r["decision_status"] for r in rows] == ["PASS", "REJECT"]
    assert rows[1]["reason"] == "STALE_BINANCE_QUOTE_AT_POST"
    assert rows[1]["parent_decision_id"] == rows[0]["decision_id"]
    assert rows[1]["transport_preflight_status"] == "SUPPRESSED_BEFORE_POST"


def test_live_audit_failure_fails_closed_before_request(monkeypatch, tmp_path):
    clock, quote, posts, settings, store, result, scan = make_entry(
        monkeypatch, tmp_path, [0.7662], [],
    )

    def fail(_record):
        raise OSError("test audit failure")

    monkeypatch.setattr(store, "record_decision_attempt", fail)
    [outcome] = scan()
    assert outcome["reason"] == "DECISION_EVIDENCE_UNAVAILABLE"
    assert outcome["processing_error"]
    assert len(posts) == 0
    assert service._has_retryable_notification_failures([outcome])


def test_pacing_before_second_recipient_keeps_frozen_entry_and_fresh_current(monkeypatch, tmp_path):
    clock, quote, posts, settings, store, result, scan = make_entry(
        monkeypatch, tmp_path, [0.7662, 0.7672],
        [Response(200, {"ok": True, "result": {"message_id": 1}}),
         Response(200, {"ok": True, "result": {"message_id": 2}})],
        chat_ids=("chat-1", "chat-2"), global_pace=75.0,
    )
    outcomes = scan()
    assert all(o["sent"] for o in outcomes) and len(outcomes) == 2
    assert quote.calls == [(0.0, 0.7662), (75.0, 0.7672)]
    assert clock.sleeps == [75.0]
    text = posts[1][1]["text"]
    assert "Entry: <code>0,76620000</code>" in text
    assert "Current: <code>0,76720000</code>" in text
    states = sorted(active(store, settings), key=lambda r: int(r["telegram_message_id"]))
    assert len(states) == 2
    assert [x["entry_reference"] for x in states] == [0.7662, 0.7662]
    assert [x["signal_telemetry"]["delivery_market_price_at_post"] for x in states] == [0.7662, 0.7672]
    assert len({x["signal_opened_at_ms"] for x in states}) == 1


def test_read_timeout_unknown_is_terminal_and_not_retried(monkeypatch, tmp_path):
    clock, quote, posts, settings, store, result, scan = make_entry(
        monkeypatch, tmp_path, [0.7662], [tg.requests.ReadTimeout("response lost")],
    )
    [outcome] = scan()
    assert outcome["delivery"]["delivery_unknown"] is True
    assert not outcome["sent"]
    assert len(posts) == len(quote.calls) == 1
    assert not service._has_retryable_notification_failures([outcome])
    [state] = active(store, settings)
    assert state["delivery_status"] == "UNKNOWN"
    assert scan() == []
    assert len(posts) == 1


def test_after_rate_limited_reversal_and_guard_failure_only_cancellation_can_send(monkeypatch, tmp_path):
    clock, quote, posts, settings, store, result, scan = make_entry(
        monkeypatch, tmp_path, [0.7662, 0.7900],
        [Response(429, {"parameters": {"retry_after": 75}}),
         Response(200, {"ok": True, "result": {"message_id": 3}})],
        reversal=True,
    )
    outcomes = scan()
    assert len(posts) == 2
    assert "РАЗВОРОТ" in posts[0][1]["text"]
    assert "СЦЕНАРИЙ ОТМЕНЁН" in posts[1][1]["text"]
    assert any(o["type"] == "reversal" and o["suppressed"] for o in outcomes)
    assert any(o["type"] == "cancellation" and o["sent"] for o in outcomes)
    assert active(store, settings) == []
    assert len(quote.calls) == 2


def test_prepared_pacing_measures_actual_post_not_callback_start(monkeypatch):
    clock = FakeClock(monkeypatch)
    posts = []

    def post(_url, *, json, timeout):
        posts.append(clock.elapsed)
        return Response(200, {"ok": True, "result": {"message_id": len(posts)}})

    monkeypatch.setattr(tg.requests, "post", post)
    client = tg.TelegramClient("dummy", ["recipient"], min_interval_per_chat_sec=3.0,
                               min_interval_global_sec=0.0)

    def prepare(_chat, _attempt):
        clock.elapsed += 5.0
        return tg.PreparedTelegramMessage("research content")

    assert client.send_prepared(prepare)[0]["sent"]
    assert client.send_prepared(prepare)[0]["sent"]
    assert posts == [5.0, 13.0]
    assert clock.sleeps == [3.0]


def test_success_without_message_identity_is_unknown(monkeypatch):
    monkeypatch.setattr(tg.requests, "post", lambda *_a, **_kw: Response(200, {"ok": True, "result": {}}))
    delivery = tg.TelegramClient("dummy", ["recipient"]).send("text")
    assert delivery[0]["delivery_unknown"] is True
    assert not delivery[0]["sent"]
