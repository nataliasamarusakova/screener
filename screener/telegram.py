from __future__ import annotations

import html
import hashlib
import logging
import math
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable
from urllib.parse import quote

import requests

from .metrics import EnrichedRow
from .models import ScenarioResult
from .structure import scenario_invalidation

log = logging.getLogger(__name__)

# Telegram Bot API embeds the bot token in the URL path. urllib3 DEBUG logs
# request targets verbatim, so keep its transport logger quiet even when the
# application itself runs with LOG_LEVEL=DEBUG.
logging.getLogger("urllib3.connectionpool").setLevel(logging.WARNING)
logging.getLogger("requests.packages.urllib3.connectionpool").setLevel(logging.WARNING)


def _safe_telegram_truncate(message: str, limit: int = 3900) -> str:
    """Compact alerts are not silently truncated; fail closed on oversized content."""
    if not isinstance(message, str) or not message:
        raise ValueError("Telegram message must be a non-empty string")
    if len(message) > limit:
        raise ValueError(f"Telegram message exceeds safe limit ({len(message)} > {limit})")
    return message


def _esc(value: Any) -> str:
    if value is None:
        return "n/a"
    return html.escape(str(value), quote=False)


def _number(value: float | int | None, precision: int = 2, *, signed: bool = False) -> str:
    if value is None:
        return "n/a"
    try:
        numeric = float(value)
        if not math.isfinite(numeric):
            return "n/a"
        raw = f"{numeric:+.{precision}f}" if signed else f"{numeric:.{precision}f}"
    except (TypeError, ValueError, OverflowError):
        return "n/a"
    return raw.replace(".", ",")


def _percent(value: float | None, precision: int = 2, *, signed: bool = True) -> str:
    rendered = _number(value, precision, signed=signed)
    return f"{rendered}%" if rendered != "n/a" else "n/a"


def _money(value: float | None, *, signed: bool = True) -> str:
    if value is None:
        return "n/a"
    try:
        numeric = float(value)
        if not math.isfinite(numeric):
            return "n/a"
    except (TypeError, ValueError, OverflowError):
        return "n/a"
    sign = "-" if numeric < 0 else ("+" if signed else "")
    absolute = abs(numeric)
    if absolute >= 1_000_000_000:
        amount, suffix = absolute / 1_000_000_000, "b"
    elif absolute >= 1_000_000:
        amount, suffix = absolute / 1_000_000, "m"
    elif absolute >= 1_000:
        amount, suffix = absolute / 1_000, "k"
    else:
        amount, suffix = absolute, ""
    return f"{sign}${_number(amount, 1)}{suffix}"


def _base_symbol(symbol: str) -> str:
    value = str(symbol or "").upper().split(".", 1)[0]
    for suffix in ("_PERPETUAL", "-PERPETUAL", "_PERP", "-PERP", "PERPETUAL", "PERP"):
        if value.endswith(suffix):
            value = value[: -len(suffix)]
            break
    for quote in ("USDT", "USDC", "BUSD", "FDUSD", "TUSD", "USD", "BTC", "ETH", "BNB", "EUR"):
        if value.endswith(quote) and len(value) > len(quote):
            value = value[: -len(quote)]
            break
    return value or str(symbol)


def _contract_symbol(symbol: str) -> str:
    """Return the source contract ticker, preserving its quote asset (e.g. INITUSDT)."""
    original = str(symbol or "").strip()
    value = original.upper().split(".", 1)[0]
    for suffix in ("_PERPETUAL", "-PERPETUAL", "_PERP", "-PERP", "PERPETUAL", "PERP", "_SWAP", "-SWAP"):
        if value.endswith(suffix):
            value = value[: -len(suffix)]
            break
    return value or original


def _safe_telegram_error(error: Any, token: str, recipient_id: str | None = None) -> str:
    """Return a bounded diagnostic without the Bot API token or recipient ID."""
    message = str(error)
    secrets = {token, quote(token, safe="")} if token else set()
    if recipient_id and len(str(recipient_id)) >= 4:
        secrets.update({str(recipient_id), quote(str(recipient_id), safe="")})
    for secret in sorted(secrets, key=len, reverse=True):
        if secret:
            message = message.replace(secret, "[REDACTED]")
    return message[:500]


def _scenario_code(scenario: str) -> str:
    return str(scenario or "").split(" — ", 1)[0].strip() or "SCENARIO"


def _confirmation_anchor(result: ScenarioResult) -> int | None:
    technical = result.technical or {}
    code = _scenario_code(result.scenario).upper()
    source_field = {
        "LONG A": ("trend_retest_long", "retest_open_time_ms"),
        "LONG B": ("higher_low", "confirmation_close_time_ms"),
        "LONG D": ("higher_low", "confirmation_close_time_ms"),
        "SHORT A": ("trend_retest_short", "retest_open_time_ms"),
        "SHORT B": ("trend_retest_short", "retest_open_time_ms"),
        "SHORT C": ("trend_retest_short", "retest_open_time_ms"),
        "SHORT D": ("weak_bounce_rejection", "rejection_open_time_ms"),
        "SHORT E": ("failed_breakout_rejection", "failure_open_time_ms"),
    }.get(code)
    if not source_field:
        return None
    value = (technical.get(source_field[0]) or {}).get(source_field[1])
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else None


def _trigger_description(result: ScenarioResult) -> str:
    return {
        "LONG A": "1H: пробой вверх и успешный ретест подтверждены",
        "LONG B": "1H: Higher Low подтверждён; Spot положителен в трёх разнесённых 4H-снимках",
        "LONG D": "1H: Higher Low подтверждён после long flush",
        "SHORT A": "1H: пробой вниз и успешный ретест подтверждены",
        "SHORT B": "1H: пробой вниз и успешный ретест подтверждены",
        "SHORT C": "1H: медвежий пробой структуры и ретест подтверждены",
        "SHORT D": "1H: слабый отскок и отказ от сопротивления подтверждены",
        "SHORT E": "1H: неудавшийся пробой вверх подтверждён; 4H-последовательность выполнена",
    }.get(_scenario_code(result.scenario).upper(), "Обязательное подтверждение структуры получено")


def _signal_warnings(result: ScenarioResult, row: EnrichedRow, technical: dict[str, Any]) -> list[str]:
    m = row.market
    warnings: list[str] = []
    if m.fr_oiw_pct is not None and m.pfr_oiw_pct is not None and m.fr_oiw_pct * m.pfr_oiw_pct < 0:
        warnings.append("PFR OI_W меняет знак относительно FR OI_W")

    context = technical.get("context_4h") or {}
    ema20, ema50 = context.get("ema20"), context.get("ema50")
    direction = result.direction.upper()
    if isinstance(ema20, (int, float)) and isinstance(ema50, (int, float)):
        if direction == "LONG" and ema20 < ema50:
            warnings.append("EMA20 ниже EMA50 на 4H — старший тренд против LONG")
        elif direction == "SHORT" and ema20 > ema50:
            warnings.append("EMA20 выше EMA50 на 4H — старший тренд против SHORT")

    if m.oi_chg4h_usd is not None and abs(m.oi_chg4h_usd) < 2_000_000:
        warnings.append(f"OI 4H мало в USD: {_money(m.oi_chg4h_usd)}")
    if m.chg24_pct is not None and m.oi_chg24_pct is not None:
        if direction == "SHORT" and m.chg24_pct < 0 and m.oi_chg24_pct < 0:
            warnings.append("Цена и OI 24H падают: часть движения может быть закрытием LONG")
        elif direction == "LONG" and m.chg24_pct > 0 and m.oi_chg24_pct < 0:
            warnings.append("Цена растёт при падающем OI 24H: движение может быть закрытием SHORT")
    if m.btc_corr7d is not None and m.btc_corr7d > 0.7 and _base_symbol(result.symbol) != "BTC":
        warnings.append(f"BTC Corr. 7D {_number(m.btc_corr7d, 2, signed=True)} — высокая связь с BTC")
    last_1h = technical.get("last_closed_1h") or {}
    entry_reference = technical.get("pre_send_market_price")
    if not isinstance(entry_reference, (int, float)) or not math.isfinite(float(entry_reference)) or float(entry_reference) <= 0:
        entry_reference = last_1h.get("close")
    inv_level = scenario_invalidation(direction, result.scenario, technical).get("level")
    if (
        isinstance(entry_reference, (int, float)) and math.isfinite(float(entry_reference)) and float(entry_reference) > 0
        and isinstance(inv_level, (int, float)) and math.isfinite(float(inv_level)) and float(inv_level) > 0
    ):
        stop_pct = abs(float(entry_reference) - float(inv_level)) / float(entry_reference) * 100.0
        if stop_pct < 0.75:
            warnings.append(f"Узкий стоп: {_percent(stop_pct, 2, signed=False)} — повышенная доля комиссий в R")
    return list(dict.fromkeys(warnings))


def _trigger_timestamp(result: ScenarioResult) -> str:
    value = _confirmation_anchor(result)
    if value is None:
        return "n/a"
    return datetime.fromtimestamp(value / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def format_alert(
    result: ScenarioResult,
    row: EnrichedRow,
    technical: dict[str, Any] | None = None,
    *,
    fetched_at: datetime | None = None,
    snapshot_delta: dict[str, Any] | None = None,
) -> str:
    """Compact confirmed P1 scenario; all numeric values remain copyable via <code>."""
    m = row.market
    technical = technical or result.technical or {}
    direction = result.direction.upper()
    emoji = "🟢" if direction == "LONG" else "🔴"
    pair = str(technical.get("binance_symbol") or _contract_symbol(m.symbol)).upper()
    if not pair.endswith("USDT"):
        raise ValueError(f"No resolved Binance USDT perpetual for {m.symbol}")
    name = str(m.name or _base_symbol(m.symbol)).strip()
    warnings = _signal_warnings(result, row, technical)
    level = scenario_invalidation(direction, result.scenario, technical).get("level")
    status_parts = ["CONFIRMED", f"P1 {result.passed_count}/{result.total_count}"]
    if result.status == "CONFIRMED_SIGNAL_WITH_WARNING" or warnings:
        status_parts.append("WARNING")
    lines = [
        f"{emoji} <b>{_esc(direction)}</b> · {_esc(name)} (<code>{_esc(pair)}</code>)",
        f"<b>{_esc(_scenario_code(result.scenario))} · {' · '.join(status_parts)}</b>",
        "",
        "<b>MARKET</b>",
        "Entry / current quote: <code>pending</code>",
        f"Price 24H: <code>{_percent(m.chg24_pct, 2)}</code>",
        f"Futures / Spot: <code>{_number(m.futures_imbalance_4h, 4, signed=True)}</code> / <code>{_number(m.spot_imbalance_4h, 4, signed=True)}</code>",
        f"Buy F/S: <code>{_percent(row.futures_buy_share_pct, 2, signed=False)}</code> / <code>{_percent(row.spot_buy_share_pct, 2, signed=False)}</code>",
        f"Flow Gap (S−F): <code>{_number(row.spread, 4, signed=True)}</code>",
        f"OI 4H: <code>{_percent(m.oi_chg4h_pct, 2)}</code> / <code>{_money(m.oi_chg4h_usd)}</code>",
        f"OI 24H: <code>{_percent(m.oi_chg24_pct, 2)}</code> / <code>{_money(m.oi_chg24_usd)}</code>",
        "",
        "<b>DERIVATIVES</b>",
        f"FR / PFR / Δ: <code>{_percent(m.fr_oiw_pct, 4)}</code> / <code>{_percent(m.pfr_oiw_pct, 4)}</code> / <code>{_number(row.delta_funding_oiw_pp, 4, signed=True)} п.п.</code>",
        f"L/S 1D: <code>{_number(m.ls_ratio_1d, 2)}</code>",
        f"Long Liq: <code>{_percent(row.long_liq_share * 100 if row.long_liq_share is not None else None, 2, signed=False)}</code>",
    ]
    if _scenario_code(result.scenario).upper() == "SHORT D" and row.liquidation_coverage_of_oi_drop_pct is not None:
        lines.append(
            "Liqs / USD OI change (diagnostic only): "
            f"<code>{_number(row.liquidation_coverage_of_oi_drop_pct, 2)}%</code>"
        )
    lines.extend([
        "",
        "<b>MARKET CONTEXT</b>",
        f"BTC Corr. 7D: <code>{_number(m.btc_corr7d, 2, signed=True)}</code>" if m.btc_corr7d is not None else "BTC Corr. 7D: <code>n/a</code> — не проверена",
        f"RS vs BTC: <code>{_number(row.rel_strength_vs_btc_pp, 2, signed=True)} п.п.</code>" if row.rel_strength_vs_btc_pp is not None else "RS vs BTC: <code>n/a</code>",
        "",
        "<b>CONFIRMATION</b>",
        _esc(_trigger_description(result)),
        f"Trigger candle: <code>{_trigger_timestamp(result)}</code>",
    ])
    guard = technical.get("pre_send_guard_metrics") or {}
    if guard:
        lines.append(f"Entry delay / Drift R: <code>{_number(guard.get('entry_delay_minutes'), 2)}</code> min / <code>{_number(guard.get('drift_r'), 3, signed=True)}</code> R")
    context = technical.get("context_4h") or {}
    ema20, ema50 = context.get("ema20"), context.get("ema50")
    if isinstance(ema20, (int, float)) and isinstance(ema50, (int, float)):
        relation = "EMA20 выше EMA50" if ema20 > ema50 else "EMA20 ниже EMA50" if ema20 < ema50 else "EMA20 = EMA50"
        opposing = (direction == "LONG" and ema20 < ema50) or (direction == "SHORT" and ema20 > ema50)
        if not opposing:
            lines.append(f"4H context: {_esc(relation)}")
    invalidation = scenario_invalidation(direction, result.scenario, technical)
    level = invalidation.get("level")
    if not isinstance(level, (int, float)) or not math.isfinite(float(level)) or float(level) <= 0:
        raise ValueError(f"No valid 1H invalidation level for {result.scenario}")
    entry_reference = technical.get("pre_send_market_price")
    if not isinstance(entry_reference, (int, float)) or not math.isfinite(float(entry_reference)) or float(entry_reference) <= 0:
        entry_reference = (technical.get("last_closed_1h") or {}).get("close")
    current_quote = technical.get("pre_send_delivery_market_price", technical.get("pre_send_market_price"))
    if not isinstance(current_quote, (int, float)) or not math.isfinite(float(current_quote)) or float(current_quote) <= 0:
        current_quote = m.price
    lines[4] = f"Entry: <code>{_number(entry_reference, 8)}</code> · Current: <code>{_number(current_quote, 8)}</code>"
    stop_distance = (
        abs(float(entry_reference) - float(level)) / float(entry_reference) * 100.0
        if isinstance(entry_reference, (int, float)) and math.isfinite(float(entry_reference)) and float(entry_reference) > 0
        else None
    )
    lines.insert(5, f"Stop distance from entry: <code>{_percent(stop_distance, 2, signed=False)}</code>")
    comparator = "ниже" if direction == "LONG" else "выше"
    lines.append(f"Invalidation: 1H close {comparator} <code>{_number(level, 8)}</code>")
    if warnings:
        lines.append("")
        lines.extend(f"⚠️ {_esc(warning)}" for warning in warnings)
    lines.insert(0, "<b>КОНТРОЛЬНЫЙ СЦЕНАРИЙ P1 • историческая прибыльность не доказана</b>")
    return _safe_telegram_truncate("\n".join(lines), limit=3900)


def format_cancellation_message(
    pair: str, direction: str, scenario_code: str, level: float,
) -> str:
    relation = "ниже" if direction.upper() == "LONG" else "выше"
    level_text = f"{float(level):.8f}" if math.isfinite(float(level)) else "n/a"
    return (
        f"⚪ <b>СЦЕНАРИЙ ОТМЕНЁН</b> — <code>{_esc(pair)}</code>\n"
        f"{_esc(scenario_code)}: закрытие 1H {relation} <code>{level_text}</code>."
    )


def format_reversal_message(
    pair: str, old_direction: str, old_scenario: str,
    new_direction: str, new_scenario: str,
) -> str:
    # Scenario codes already contain their direction (SHORT D / LONG A).
    old_label = old_scenario.upper() if old_scenario.upper().startswith(("LONG", "SHORT")) else f"{old_direction.upper()} {old_scenario.upper()}"
    new_label = new_scenario.upper() if new_scenario.upper().startswith(("LONG", "SHORT")) else f"{new_direction.upper()} {new_scenario.upper()}"
    return (
        f"🔄 <b>РАЗВОРОТ</b> — <code>{_esc(pair)}</code> • контроль P1, историческая прибыльность не доказана\n"
        f"{_esc(old_label)} → {_esc(new_label)}\n"
        f"Противоположный сценарий подтверждён закрытыми 1H-свечами."
    )


@dataclass(frozen=True)
class PreparedTelegramMessage:
    """A message prepared after Telegram pacing, for one particular POST.

    A rejected preflight has text=None. validate may reject a payload
    that became stale during preparation; it is called immediately before
    the transport starts the POST. A definite rejection/429 is safe to
    prepare again; an ambiguous delivery is never blindly retried.
    """

    text: str | None
    reason: str | None = None
    processing_error: bool = False
    validate: Callable[[], str | None] | None = None
    decision_id: str | None = None


class TelegramClient:
    def __init__(
        self, token: str, chat_ids: list[str], timeout_sec: float = 15.0,
        min_interval_per_chat_sec: float = 3.05,
        min_interval_global_sec: float = 0.04,
        max_transport_wait_sec: float = 120.0,
    ) -> None:
        if not math.isfinite(float(min_interval_per_chat_sec)) or min_interval_per_chat_sec < 0:
            raise ValueError("min_interval_per_chat_sec must be finite and non-negative")
        if not math.isfinite(float(min_interval_global_sec)) or min_interval_global_sec < 0:
            raise ValueError("min_interval_global_sec must be finite and non-negative")
        self.token = token
        self.chat_ids = chat_ids
        self.timeout_sec = timeout_sec
        # 3.05s is deliberately conservative: it stays below Telegram's
        # documented 20 messages/minute group limit and below one/second for DMs.
        self.min_interval_per_chat_sec = float(min_interval_per_chat_sec)
        # 40ms caps this client at 25 messages/sec, leaving headroom below the
        # Telegram bot-wide ~30 messages/sec free-broadcast limit.
        self.min_interval_global_sec = float(min_interval_global_sec)
        self._last_chat_request_at: dict[str, float] = {}
        self._last_global_request_at: float | None = None
        self._global_blocked_until = 0.0
        if not math.isfinite(float(max_transport_wait_sec)) or not 0 <= float(max_transport_wait_sec) <= 120.0:
            raise ValueError("max_transport_wait_sec must be finite and in [0, 120]")
        self.max_transport_wait_sec = float(max_transport_wait_sec)
        self._retry_after_callback: Callable[[float], Any] | None = None
        self._retry_persistence_failed = False
        self._persisted_scan_deferred = False
        self.cooldown_state_unknown = False

    @property
    def scan_cooldown_active(self) -> bool:
        return self._persisted_scan_deferred

    def configure_retry_after(self, remaining_seconds: float, persist: Callable[[float], Any] | None = None,
                              *, defer_for_scan: bool = False) -> None:
        """Install persisted bot-wide cooldown before any preflight or POST."""
        if not math.isfinite(float(remaining_seconds)) or remaining_seconds < 0:
            raise ValueError("Invalid persisted Telegram cooldown")
        if persist is not None and not callable(persist):
            raise TypeError("Telegram cooldown persistence must be callable")
        self._global_blocked_until = max(self._global_blocked_until, time.monotonic() + float(remaining_seconds))
        self._retry_after_callback = persist
        self._persisted_scan_deferred = bool(defer_for_scan and remaining_seconds > 0)

    def cooldown_remaining(self) -> float:
        remaining = max(0.0, self._global_blocked_until - time.monotonic())
        if self._retry_persistence_failed:
            return max(remaining, self.max_transport_wait_sec + 1.0)
        if self._persisted_scan_deferred:
            return max(remaining, 0.001)  # fixed scan deferral even if deadline expires
        return remaining

    def _pace_chat(self, chat_id: str, remaining_wait_budget: float) -> tuple[float, float]:
        """Return (blocked seconds, slept seconds); never sleep past budget."""

        now = time.monotonic()
        last_chat = self._last_chat_request_at.get(str(chat_id))
        last_global = self._last_global_request_at
        waits = []
        if last_chat is not None:
            waits.append(self.min_interval_per_chat_sec - (now - last_chat))
        if last_global is not None:
            waits.append(self.min_interval_global_sec - (now - last_global))
        waits.append(self._global_blocked_until - now)
        wait = max(waits, default=0.0)
        if self._persisted_scan_deferred:
            return self.cooldown_remaining(), 0.0
        if self._retry_persistence_failed:
            return max(wait, self.max_transport_wait_sec + 1.0), 0.0
        if wait > remaining_wait_budget:
            return wait, 0.0
        if wait > 0:
            time.sleep(wait)
            return 0.0, wait
        return 0.0, 0.0

    def _mark_request_started(self, chat_id: str) -> None:
        # Stamp the POST, not the beginning of a potentially slow preflight.
        # This preserves actual request pacing even when quote retrieval takes
        # several seconds; a suppressed preflight consumes no request quota.
        sent_at = time.monotonic()
        self._last_chat_request_at[str(chat_id)] = sent_at
        self._last_global_request_at = sent_at

    @property
    def configured(self) -> bool:
        return bool(self.token and self.chat_ids)

    def send(
        self, text: str, chat_ids: list[str] | None = None
    ) -> list[dict[str, Any]]:
        """Send static content (e.g. a confirmed closed-candle cancellation)."""
        return self._send(text, chat_ids=chat_ids, prepare=None)

    def send_prepared(
        self,
        prepare: Callable[[str, int], PreparedTelegramMessage],
        chat_ids: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Refresh mutable content and all entry guards before every POST.

        The callback runs after any per-chat/global pacing and server
        retry_after. It must not be evaluated before entering this method.
        Exceptions raised by the callback propagate without a POST (e.g.
        a Binance scan-level abort).
        """
        if not callable(prepare):
            raise TypeError("prepare must be callable")
        return self._send(None, chat_ids=chat_ids, prepare=prepare)

    def _send(
        self, text: str | None, *, chat_ids: list[str] | None,
        prepare: Callable[[str, int], PreparedTelegramMessage] | None,
    ) -> list[dict[str, Any]]:
        if not self.configured:
            log.warning("Telegram is not configured; notification skipped")
            return []
        recipients = self.chat_ids if chat_ids is None else chat_ids
        url = f"https://api.telegram.org/bot{self.token}/sendMessage"
        results: list[dict[str, Any]] = []
        static_payload = _safe_telegram_truncate(text) if prepare is None else None
        for chat_id in recipients:
            attempts = 0
            post_attempts: list[dict[str, Any]] = []
            post_evidence: dict[str, Any] | None = None
            wait_budget = self.max_transport_wait_sec

            def mark(outcome: str, *, status_code: int | None = None) -> None:
                if post_evidence is not None:
                    post_evidence["outcome"] = outcome
                    if status_code is not None:
                        post_evidence["http_status_code"] = status_code

            def finish(result: dict[str, Any]) -> None:
                # Preserve the static send API and existing callers. The
                # prepared send adds explicit transport evidence, with no URL,
                # credentials or raw recipient beyond the legacy chat_id field.
                if prepare is not None:
                    result["post_attempts"] = list(post_attempts)
                results.append(result)

            while attempts < 3:
                attempts += 1
                post_evidence = None
                blocked_seconds, slept_seconds = self._pace_chat(str(chat_id), wait_budget)
                wait_budget = max(0.0, wait_budget - slept_seconds)
                if blocked_seconds > 0:
                    finish({
                        "chat_id": chat_id, "sent": False, "delivery_unknown": False,
                        "permanent_failure": False, "retry_after_seconds": blocked_seconds,
                        "reason": "TELEGRAM_COOLDOWN_PERSIST_FAILED" if self._retry_persistence_failed else "TELEGRAM_COOLDOWN",
                        "error": "Telegram cooldown active; no POST attempted",
                    })
                    break
                prepared = None
                payload_text = static_payload
                if prepare is not None:
                    prepared = prepare(str(chat_id), attempts)
                    if not isinstance(prepared, PreparedTelegramMessage):
                        raise TypeError("prepare must return PreparedTelegramMessage")
                    if prepared.text is None:
                        finish({
                            "chat_id": chat_id, "sent": False, "delivery_unknown": False,
                            "permanent_failure": False, "suppressed": True,
                            "reason": prepared.reason or "PRE_SEND_REJECTED",
                            "processing_error": prepared.processing_error,
                        })
                        break
                    try:
                        payload_text = _safe_telegram_truncate(prepared.text)
                    except (TypeError, ValueError):
                        finish({
                            "chat_id": chat_id, "sent": False, "delivery_unknown": False,
                            "permanent_failure": False, "suppressed": True,
                            "reason": "INVALID_PREPARED_MESSAGE", "processing_error": True,
                        })
                        break

                # Assemble all immutable request fields before final freshness
                # validation. Nothing which can wait for pacing or retry_after
                # is allowed between this validation and the POST.
                payload = {
                    "chat_id": chat_id,
                    "text": payload_text,
                    "parse_mode": "HTML",
                    "disable_web_page_preview": True,
                }
                if prepared is not None:
                    digest = hashlib.sha256(payload_text.encode("utf-8")).hexdigest()
                    if prepared.validate is not None:
                        reason = prepared.validate()
                        if reason is not None:
                            finish({
                                "chat_id": chat_id, "sent": False, "delivery_unknown": False,
                                "permanent_failure": False, "suppressed": True,
                                "reason": str(reason), "processing_error": False,
                            })
                            break
                    post_evidence = {
                        "attempt": attempts,
                        "post_started_at_ms": int(datetime.now(timezone.utc).timestamp() * 1000),
                        "payload_sha256": digest,
                        "decision_id": prepared.decision_id,
                    }
                    post_attempts.append(post_evidence)
                self._mark_request_started(str(chat_id))
                try:
                    response = requests.post(url, json=payload, timeout=self.timeout_sec)
                except requests.exceptions.ConnectTimeout as exc:
                    # Explicitly safe: TCP connection was not established.
                    mark("CONNECT_TIMEOUT_NOT_DELIVERED")
                    safe_error = _safe_telegram_error(exc, self.token, chat_id)
                    if attempts < 3:
                        log.warning("Telegram connection timed out before POST delivery; retrying recipient")
                        continue
                    finish({
                        "chat_id": chat_id, "sent": False, "delivery_unknown": False,
                        "permanent_failure": False, "error": safe_error,
                    })
                    log.warning("Telegram connection could not be established after retries: %s", safe_error)
                    break
                except requests.RequestException as exc:
                    mark("DELIVERY_UNKNOWN")
                    safe_error = _safe_telegram_error(exc, self.token, chat_id)
                    finish({"chat_id": chat_id, "sent": False, "delivery_unknown": True, "error": safe_error})
                    log.error("Telegram delivery outcome unknown for a configured recipient: %s", safe_error)
                    break

                if response.status_code == 429:
                    mark("RATE_LIMIT_NOT_DELIVERED", status_code=429)
                    try:
                        retry_after = float((response.json().get("parameters") or {}).get("retry_after", 1))
                        if not math.isfinite(retry_after) or retry_after < 0:
                            raise ValueError("invalid retry_after")
                    except (ValueError, TypeError, AttributeError, OverflowError):
                        retry_after = 1.0
                    self._global_blocked_until = max(
                        self._global_blocked_until, time.monotonic() + retry_after
                    )
                    if self._retry_after_callback is not None:
                        try:
                            self._retry_after_callback(retry_after)
                        except Exception:
                            # Transport failure is definite, but the next
                            # ephemeral runner cannot rely on this cooldown.
                            # No further POSTs in this client; log no raw error.
                            self._retry_persistence_failed = True
                            self.cooldown_state_unknown = True
                            log.error("Telegram cooldown persistence failed; all further POSTs blocked")
                    if attempts < 3 and not self._retry_persistence_failed and retry_after <= wait_budget:
                        # Re-enter pacing AND re-run preflight after the wait.
                        continue
                    finish({
                        "chat_id": chat_id, "sent": False, "delivery_unknown": False,
                        "permanent_failure": False, "retry_after_seconds": retry_after,
                        "reason": "TELEGRAM_COOLDOWN_PERSIST_FAILED" if self._retry_persistence_failed else "TELEGRAM_COOLDOWN",
                        "error": f"Telegram rate limit; retry_after={retry_after}s",
                    })
                    break

                if response.status_code >= 500:
                    mark("DELIVERY_UNKNOWN", status_code=response.status_code)
                    finish({
                        "chat_id": chat_id, "sent": False, "delivery_unknown": True,
                        "error": f"Telegram server error {response.status_code}",
                    })
                    break

                try:
                    response.raise_for_status()
                    response_payload = response.json()
                except (requests.RequestException, ValueError) as exc:
                    permanent_failure = (
                        400 <= response.status_code < 500
                        and response.status_code not in {408, 425, 429}
                    )
                    unknown = response.status_code < 400 or response.status_code == 408
                    mark("DELIVERY_UNKNOWN" if unknown else
                         "PERMANENT_REJECTION" if permanent_failure else "DEFINITE_REJECTION",
                         status_code=response.status_code)
                    finish({
                        "chat_id": chat_id, "sent": False,
                        "delivery_unknown": unknown,
                        "permanent_failure": permanent_failure,
                        "error": _safe_telegram_error(exc, self.token, chat_id),
                    })
                    break
                if not isinstance(response_payload, dict):
                    mark("DELIVERY_UNKNOWN", status_code=response.status_code)
                    finish({
                        "chat_id": chat_id, "sent": False, "delivery_unknown": True,
                        "error": "Telegram returned a non-object JSON response",
                    })
                    break
                if response_payload.get("ok") is not True:
                    error_code = response_payload.get("error_code")
                    try:
                        error_status = int(error_code)
                    except (TypeError, ValueError):
                        error_status = None
                    unknown = response_payload.get("ok") is not False or error_status == 408
                    permanent = (
                        not unknown and error_status is not None
                        and 400 <= error_status < 500
                        and error_status not in {408, 425, 429}
                    )
                    result = {
                        "chat_id": chat_id, "sent": False,
                        "delivery_unknown": unknown,
                        "error": _safe_telegram_error(response_payload.get("description", "Telegram API returned ok=false"), self.token, chat_id),
                    }
                    if permanent:
                        result["permanent_failure"] = True
                    mark("DELIVERY_UNKNOWN" if unknown else
                         "PERMANENT_REJECTION" if permanent else "DEFINITE_REJECTION",
                         status_code=response.status_code)
                    finish(result)
                    break
                result_payload = response_payload.get("result")
                if not isinstance(result_payload, dict):
                    mark("DELIVERY_UNKNOWN", status_code=response.status_code)
                    finish({
                        "chat_id": chat_id, "sent": False, "delivery_unknown": True,
                        "error": "Telegram success response omitted the result object",
                    })
                    break
                message_id = result_payload.get("message_id")
                if type(message_id) is not int or message_id <= 0:
                    mark("DELIVERY_UNKNOWN", status_code=response.status_code)
                    finish({
                        "chat_id": chat_id, "sent": False, "delivery_unknown": True,
                        "error": "Telegram success response omitted a valid message ID",
                    })
                    break
                mark("SENT", status_code=response.status_code)
                finish({
                    "chat_id": chat_id, "sent": True, "delivery_unknown": False,
                    "message_id": message_id,
                })
                break
        return results
