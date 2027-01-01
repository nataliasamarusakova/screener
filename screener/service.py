from __future__ import annotations

import hashlib
import hmac
import json
import logging
import math
import statistics
import uuid
from copy import copy
from time import monotonic
from datetime import datetime, timezone, timedelta
from typing import Any, Callable

from . import VERSION
from .binance import (
    BinanceClient, BinanceCooldownActiveError, BinanceScanAbortError,
    BinanceDataError, SpotDataError, SpotMarketClient,
)
from .coinalyze import (
    CoinalyzeError, CoinalyzeTimeoutError, IncompleteUniverseError, ScrapeResult, fetch_table,
)
from .config import Settings
from .dynamics import build_dynamics
from .observation import read_candidate_day
from .metrics import EnrichedRow, analyze_universe
from .models import Candle, ScenarioResult
from .scenarios import evaluate_scenarios, _oi_growth_min
from .storage import Store
from .state_schema import ensure_state_schema
from .structure import (
    atr,
    bearish_structure_break,
    breakout_and_retest,
    failed_breakout_rejection,
    higher_low,
    rising_1h,
    weak_bounce_rejection,
    confirmed_pivots,
    scenario_invalidation,
)
from .telegram import (
    TelegramClient, PreparedTelegramMessage, format_alert,
    format_cancellation_message, format_reversal_message,
)

log = logging.getLogger(__name__)
guard_log = logging.getLogger("screener.pre_send_guard")


def _persist_binance_cooldown(store: Store, exc: BinanceScanAbortError, *, context: str) -> bool:
    """Persist a positive Binance Retry-After even when the guarded work is optional."""
    retry_after = exc.retry_after_seconds
    if retry_after is None or retry_after <= 0:
        return False
    try:
        store.record_binance_cooldown(retry_after)
        return True
    except Exception:
        log.exception("Could not persist Binance cooldown during %s", context)
        return False


def _recipient_storage_key(chat_id: str, settings: Settings) -> str | None:
    """Create the current stable, one-way pseudonym for a Telegram recipient.

    A dedicated secret is preferred so rotating the bot token does not change
    the storage identity; the bot token is the configured fallback.
    """
    secret = str(
        getattr(settings, "telegram_storage_hash_key", "")
        or getattr(settings, "telegram_bot_token", "")
        or ""
    )
    if not secret:
        return None
    digest = hmac.new(secret.encode("utf-8"), str(chat_id).encode("utf-8"), hashlib.sha256).hexdigest()
    return f"hmac-sha256:{digest}"


def _ema(values: list[float], period: int) -> float | None:
    if len(values) < period:
        return None
    alpha = 2.0 / (period + 1.0)
    result = statistics.mean(values[:period])
    for value in values[period:]:
        result = value * alpha + result * (1.0 - alpha)
    return result


def _context_4h(
    candles: list[Candle], left: int = 2, right: int = 2, lookback: int = 60
) -> dict[str, Any]:
    closes = [c.close for c in candles]
    highs, lows = confirmed_pivots(candles, left=left, right=right, lookback=lookback)
    ema20, ema50 = _ema(closes, 20), _ema(closes, 50)
    if ema20 is None or ema50 is None:
        trend = "insufficient candles"
    elif ema20 > ema50:
        trend = "EMA20 > EMA50 (bullish context)"
    elif ema20 < ema50:
        trend = "EMA20 < EMA50 (bearish context)"
    else:
        trend = "EMA20 = EMA50 (neutral context)"
    return {
        "trend": trend,
        "ema20": ema20,
        "ema50": ema50,
        "last_close": closes[-1] if closes else None,
        "last_open_time_ms": candles[-1].open_time_ms if candles else None,
        "last_close_time_ms": candles[-1].close_time_ms if candles else None,
        "last_confirmed_resistance": highs[-1][1] if highs else None,
        "last_confirmed_support": lows[-1][1] if lows else None,
    }


def _technical_for_symbol(
    client: BinanceClient, symbol: str, settings: Settings, *, include_outcome_history: bool = False
) -> dict[str, Any]:
    structure_cfg = settings.p1.get("structure", {})
    left = int(structure_cfg.get("swing_left_bars", 2))
    right = int(structure_cfg.get("swing_right_bars", 2))
    lookback = int(structure_cfg.get("pivot_lookback_bars", 60))
    retest_lookback = int(structure_cfg.get("retest_lookback_bars", 8))
    retest_max_age_bars = int(structure_cfg.get("retest_max_age_bars", 3))
    atr_tolerance = float(structure_cfg.get("retest_atr_tolerance", 0.25))
    retest_max_extension_atr = float(structure_cfg.get("retest_max_extension_atr", 2.0))
    retest_adverse_body_ratio = float(structure_cfg.get("retest_adverse_body_ratio", 0.50))
    retest_adverse_close_position = float(structure_cfg.get("retest_adverse_close_position", 0.33))
    long_pivot_policy = str(structure_cfg.get("long_retest_pivot_policy", "nearest_resistance_room"))

    result: dict[str, Any] = {}
    try:
        result["binance_symbol"] = client.resolve_symbol(symbol)
    except BinanceScanAbortError:
        raise
    except Exception as exc:
        result["binance_symbol"] = None
        result["binance_symbol_error"] = str(exc)
    if not result.get("binance_symbol"):
        result["chart_error"] = result.get("binance_symbol_error", "No active Binance USDT perpetual contract")
        return result
    # Use the exact tradable pair resolved through Binance exchangeInfo for every
    # market-data request; Coinalyze's contract labels are not Binance symbols.
    fetch_symbol = str(result["binance_symbol"]).upper()
    try:
        candles4h = client.fetch_candles(fetch_symbol, "4h", settings.binance_kline_limit)
        result["context_4h"] = _context_4h(candles4h, left=left, right=right, lookback=lookback)
    except BinanceScanAbortError:
        raise
    except Exception as exc:
        result["context_4h"] = {"trend": f"unavailable: {exc}"}
    try:
        candles1h = client.fetch_candles(
            fetch_symbol, "1h", 1000 if include_outcome_history else settings.binance_kline_limit
        )
        # The same closed 1H series feeds both active-signal outcome tracking
        # and the on-demand Futures taker-flow feature. The latter is also
        # required for first-time candidates, not only previously active alerts.
        result["_candles_1h"] = candles1h
        candle_meta_store = getattr(client, "last_candle_fetch_meta", None)
        candle_meta = None
        if isinstance(candle_meta_store, dict):
            candle_meta = candle_meta_store.get((fetch_symbol, "1h"))
        if isinstance(candle_meta, dict):
            result["candles_1h_count"] = int(candle_meta.get("contiguous_count", len(candles1h)))
            gap_truncated = bool(candle_meta.get("gap_truncated"))
            if gap_truncated:
                quality = "GAP_TRUNCATED" if len(candles1h) >= 60 else "INSUFFICIENT_AFTER_GAP"
            else:
                quality = "CONTIGUOUS" if len(candles1h) >= 60 else "SHORT_HISTORY"
            result["candle_quality_1h"] = quality
            result["candle_fetch_meta_1h"] = dict(candle_meta)
            if len(candles1h) < 60:
                log.warning(
                    "Short contiguous 1H candle history for %s: count=%d quality=%s",
                    fetch_symbol, len(candles1h), quality,
                )
        else:
            result["candles_1h_count"] = len(candles1h)
            result["candle_quality_1h"] = "UNKNOWN"
        result["higher_low"] = higher_low(
            candles1h, left, right, lookback,
            max_age_bars=int(structure_cfg.get("higher_low_max_age_bars", 3)),
            min_rise_atr=float(structure_cfg.get("higher_low_min_rise_atr", 0.25)),
            max_extension_atr=float(structure_cfg.get("higher_low_max_extension_atr", 2.0)),
        )
        result["trend_retest_long"] = breakout_and_retest(
            candles1h, "LONG", left=left, right=right, lookback=lookback,
            retest_lookback=retest_lookback, retest_max_age_bars=retest_max_age_bars,
            atr_tolerance=atr_tolerance, max_extension_atr=retest_max_extension_atr,
            adverse_body_ratio=retest_adverse_body_ratio,
            adverse_close_position=retest_adverse_close_position,
            long_pivot_policy=long_pivot_policy,
        )
        result["trend_retest_short"] = breakout_and_retest(
            candles1h, "SHORT", left=left, right=right, lookback=lookback,
            retest_lookback=retest_lookback, retest_max_age_bars=retest_max_age_bars,
            atr_tolerance=atr_tolerance, max_extension_atr=retest_max_extension_atr,
            adverse_body_ratio=retest_adverse_body_ratio,
            adverse_close_position=retest_adverse_close_position,
        )
        short_retest = result["trend_retest_short"]
        short_reference_level = (
            short_retest.get("level") if short_retest.get("confirmed") is True else None
        )
        short_reference_pivot_time = (
            short_retest.get("pivot_open_time_ms") if short_retest.get("confirmed") is True else None
        )
        short_reference_break_time = (
            short_retest.get("breakout_open_time_ms") if short_retest.get("confirmed") is True else None
        )
        result["bearish_structure_break"] = bearish_structure_break(
            candles1h, left, right, lookback,
            reference_level=short_reference_level,
            reference_pivot_open_time_ms=short_reference_pivot_time,
            reference_break_open_time_ms=short_reference_break_time,
        )
        result["weak_bounce_rejection"] = weak_bounce_rejection(
            candles1h,
            left=left,
            right=right,
            lookback=lookback,
            wick_body_ratio=float(structure_cfg.get("weak_rejection_wick_body_ratio", 0.75)),
            atr_tolerance=float(structure_cfg.get("weak_rejection_atr_tolerance", 0.5)),
        )
        result["failed_breakout_rejection"] = failed_breakout_rejection(
            candles1h, left, right, lookback,
            max_age_bars=int(structure_cfg.get("failed_breakout_max_age_bars", 3)),
        )
        result["rising_1h"] = rising_1h(candles1h)
        result["last_closed_1h"] = {
            "open_time_ms": candles1h[-1].open_time_ms,
            "close_time_ms": candles1h[-1].close_time_ms,
            "open": candles1h[-1].open,
            "high": candles1h[-1].high,
            "low": candles1h[-1].low,
            "close": candles1h[-1].close,
        }
        # The Coinalyze table has no 24H low column. Surface the low derived
        # from the last 24 *closed* Binance 1H candles, without inventing a
        # numeric definition of "near the low".
        last_24h = candles1h[-24:]
        if last_24h:
            low_24h = min(candle.low for candle in last_24h)
            high_24h = max(candle.high for candle in last_24h)
            last_close = candles1h[-1].close
            result["range_24h_1h"] = {
                "low": low_24h,
                "high": high_24h,
                "last_closed_close": last_close,
                "distance_from_low_pct": ((last_close / low_24h) - 1.0) * 100.0 if low_24h > 0 else None,
                "distance_from_high_pct": ((high_24h / last_close) - 1.0) * 100.0 if last_close > 0 else None,
                "source": "last 24 closed Binance 1H candles",
            }
    except BinanceScanAbortError:
        raise
    except Exception as exc:
        result["candle_error_1h"] = str(exc)
        candle_meta_store = getattr(client, "last_candle_fetch_meta", None)
        candle_meta = candle_meta_store.get((fetch_symbol, "1h")) if isinstance(candle_meta_store, dict) else None
        if isinstance(candle_meta, dict):
            contiguous_count = int(candle_meta.get("contiguous_count", 0))
            gap_truncated = bool(candle_meta.get("gap_truncated"))
            result["candles_1h_count"] = contiguous_count
            if gap_truncated and contiguous_count < 60:
                quality = "INSUFFICIENT_AFTER_GAP"
            elif "stale" in str(exc).lower():
                quality = "STALE"
            else:
                quality = "FETCH_ERROR"
            result["candle_quality_1h"] = quality
            result["candle_fetch_meta_1h"] = dict(candle_meta)
            if contiguous_count < 60:
                log.warning(
                    "Short contiguous 1H candle history for %s: count=%d quality=%s",
                    fetch_symbol, contiguous_count, quality,
                )
        else:
            result.setdefault("candles_1h_count", 0)
            result["candle_quality_1h"] = (
                "STALE" if "stale" in str(exc).lower() else "FETCH_ERROR"
            )
        result["higher_low"] = {"confirmed": False, "reason": f"1H candle data unavailable: {exc}"}
    if settings.binance_fetch_orderbook:
        try:
            result["orderbook"] = client.fetch_orderbook_diagnostics(
                fetch_symbol,
                limit=settings.binance_orderbook_limit,
                notional_usd=settings.execution_notional_usd,
            )
        except BinanceScanAbortError:
            raise
        except Exception as exc:
            result["orderbook"] = {"error": str(exc)}
    maker_fee_bps = float(settings.maker_fee_bps)
    taker_fee_bps = float(settings.taker_fee_bps)
    result["execution_cost_assumptions"] = {
        "maker_fee_bps_per_side": maker_fee_bps,
        "taker_fee_bps_per_side": taker_fee_bps,
        "entry_execution_type": str(getattr(settings, "shadow_entry_execution_type", "TAKER")),
        "exit_execution_type": str(getattr(settings, "shadow_exit_execution_type", "TAKER")),
        "shadow_notional_usd": float(getattr(settings, "shadow_notional_usd", 1000.0)),
        "execution_type_status": "ASSUMED",
        "notional_status": "ASSUMED_FIXED_NOTIONAL",
        "funding_included": False,
        "slippage_included": False,
    }
    if bool(settings.p1.get("scanner", {}).get("fetch_15m_context", True)):
        result.update(_optional_15m_context(client, fetch_symbol, settings))
    return result


def _cached_15m_context(store, observed_at, contract_type):
    """Reuse only a previously collected, still-current closed 15m candle."""
    expected_close = int(observed_at.timestamp() * 1000) // 900000 * 900000 - 1
    from .dynamics import timestamp
    cache, latest = {}, {}
    observed_at = observed_at.astimezone(timezone.utc)
    for day in (observed_at, observed_at - timedelta(days=1)):
        for record in read_candidate_day(store.candidate_observations_dir, f"{day:%Y-%m-%d}",
                                         earliest=observed_at-timedelta(minutes=30), latest=observed_at):
            fetched = timestamp(record.get("fetched_at"))
            rows = record.get("symbols")
            if (record.get("contract_type") != contract_type or not isinstance(rows, list)
                    or fetched is None or fetched > observed_at):
                continue
            for row in rows:
                if not isinstance(row, dict) or not isinstance(row.get("symbol"), str):
                    continue
                ctx = row.get("context_15m")
                collected = timestamp(row.get("context_15m_collected_at"))
                symbol = row["symbol"].upper()
                if (isinstance(ctx, dict) and ctx.get("last_closed_close_time_ms") == expected_close
                        and collected and collected <= observed_at and collected.timestamp()*1000 > expected_close
                        and (symbol not in latest or collected > latest[symbol])):
                    latest[symbol] = collected
                    cache[symbol] = {"context_15m": ctx, "context_15m_collected_at": collected.isoformat()}
    return cache


def _optional_15m_context(client, fetch_symbol, settings):
    result = {}
    try:
        candles15m = client.fetch_candles(fetch_symbol, "15m", limit=3, min_candles=1) if isinstance(client, BinanceClient) else client.fetch_candles(fetch_symbol, "15m", 3)
        latest = candles15m[-1]
        candle_change = ((latest.close / latest.open) - 1.0) * 100.0 if latest.open else None
        result["context_15m"] = {
            "last_closed_open_time_ms": latest.open_time_ms,
            "last_closed_close_time_ms": latest.close_time_ms,
            "open": latest.open,
            "high": latest.high,
            "low": latest.low,
            "close": latest.close,
            "last_closed_change_pct": candle_change,
            "direction": "BULLISH" if latest.close > latest.open else "BEARISH" if latest.close < latest.open else "DOJI",
            "source": "last closed Binance 15m candle",
            "binance_symbol": fetch_symbol.upper(),
            "use": "entry-timing context only; P1 defines no separate numeric 15m trigger threshold",
        }
    except BinanceScanAbortError:
        raise
    except Exception as exc:
        result["context_15m"] = {"error": str(exc)}
    return result


def _taker_flow_imbalance(candles: list[Candle]) -> float | None:
    """Return quote-volume taker imbalance only for fully covered candles."""
    if not candles:
        return None
    valid = [
        candle for candle in candles
        if candle.quote_volume >= 0
        and candle.taker_buy_quote_volume is not None
        and math.isfinite(candle.taker_buy_quote_volume)
        and 0 <= candle.taker_buy_quote_volume <= candle.quote_volume
    ]
    # Zero-volume sub-bars are legitimate; only the full-hour aggregate must
    # contain positive quote volume. Invalid/missing taker data still fails closed.
    if len(valid) != len(candles):
        return None
    quote_volume = sum(item.quote_volume for item in valid)
    buy_quote = sum(float(item.taker_buy_quote_volume) for item in valid)
    if quote_volume <= 0:
        return None
    return 2.0 * (buy_quote / quote_volume) - 1.0


def _taker_flow_status(
    candles: list[Candle], *, now_ms: int, max_age_ms: int,
    expected_count: int | None = None, interval_ms: int | None = None,
) -> str:
    """Explain why a source candle set can or cannot yield taker flow."""
    if not candles:
        return "NO_CANDLES"
    latest = candles[-1]
    age_ms = int(now_ms) - int(latest.close_time_ms)
    if age_ms < 0:
        return "FUTURE_CANDLE"
    if age_ms > max_age_ms:
        return "STALE"
    if expected_count is not None and len(candles) < expected_count:
        return "INSUFFICIENT_CANDLES"
    if interval_ms is not None and any(
        later.open_time_ms - earlier.open_time_ms != interval_ms
        for earlier, later in zip(candles, candles[1:])
    ):
        return "DATA_GAP"
    for candle in candles:
        if candle.taker_buy_quote_volume is None:
            return "MISSING_TAKER_BUY_QUOTE_VOLUME"
        if not math.isfinite(candle.taker_buy_quote_volume) or not math.isfinite(candle.quote_volume):
            return "INVALID_TAKER_VOLUME"
        if candle.quote_volume < 0:
            return "INVALID_TAKER_VOLUME"
        if not 0 <= candle.taker_buy_quote_volume <= candle.quote_volume:
            return "INVALID_TAKER_BUY_QUOTE_VOLUME"
    return "AVAILABLE"


def _oi_change_1h(records: list[dict[str, Any]], field: str) -> float | None:
    """Compare the newest OI observation to the closest point about one hour earlier."""
    if len(records) < 2:
        return None
    latest = records[-1]
    try:
        latest_time = int(latest["timestamp"])
        latest_value = float(latest[field])
    except (KeyError, TypeError, ValueError, OverflowError):
        return None
    target = latest_time - 60 * 60_000
    candidates: list[tuple[int, float]] = []
    for item in records[:-1]:
        try:
            timestamp = int(item["timestamp"])
            value = float(item[field])
        except (KeyError, TypeError, ValueError, OverflowError):
            continue
        if timestamp <= target and math.isfinite(value) and value > 0:
            candidates.append((timestamp, value))
    if not candidates or latest_value <= 0 or not math.isfinite(latest_value):
        return None
    timestamp, previous_value = max(candidates, key=lambda pair: pair[0])
    # A sparse history is UNKNOWN, not an inferred unchanged OI value.
    if target - timestamp > 15 * 60_000:
        return None
    return (latest_value / previous_value - 1.0) * 100.0


def _oi_change_4h(records: list[dict[str, Any]], field: str) -> float | None:
    """Compare latest OI with a valid observation near the 4h reference point."""
    if len(records) < 2:
        return None
    try:
        latest = records[-1]
        latest_time = int(latest["timestamp"])
        latest_value = float(latest[field])
    except (KeyError, TypeError, ValueError, OverflowError):
        return None
    if latest_value <= 0 or not math.isfinite(latest_value):
        return None
    target = latest_time - 4 * 60 * 60_000
    candidates: list[tuple[int, float]] = []
    for item in records[:-1]:
        try:
            timestamp, value = int(item["timestamp"]), float(item[field])
        except (KeyError, TypeError, ValueError, OverflowError):
            continue
        if timestamp <= target and value > 0 and math.isfinite(value):
            candidates.append((timestamp, value))
    if not candidates:
        return None
    timestamp, previous_value = max(candidates, key=lambda pair: pair[0])
    if target - timestamp > 15 * 60_000:
        return None
    return (latest_value / previous_value - 1.0) * 100.0


def _oi_window_status(rows, now_ms):
    """Two adjacent hours, including both endpoints."""
    if len(rows) < 25:
        return "SHORT_HISTORY"
    window = rows[-25:]
    try:
        times = [int(r["timestamp"]) for r in window]
        values = [float(r["sumOpenInterest"]) for r in window]
    except (KeyError, TypeError, ValueError, OverflowError):
        return "INVALID"
    if not 0 <= now_ms - times[-1] <= 900_000:
        return "STALE_OR_FUTURE"
    if any(b-a != 300_000 for a, b in zip(times, times[1:])):
        return "DATA_GAP"
    if any(not math.isfinite(v) or v <= 0 for v in values):
        return "INVALID"
    return "AVAILABLE"


def _oi_flow(context, change):
    from .dynamics import number
    current = number(context.get("oi_change_base_1h_pct"))
    previous = number(context.get("oi_change_base_previous_1h_pct"))
    if context.get("oi_window_status") != "AVAILABLE" or current is None or previous is None:
        return None, None, "UNKNOWN"
    acceleration = number(current - previous)
    flow = number(change.get("value"))
    quality = change.get("quality_status")
    if acceleration is None or flow is None or quality not in ("CLEAN", "FLAGGED"):
        return acceleration, None, "UNKNOWN"
    return acceleration, acceleration > 0 and flow > 0, quality


def _market_context_for_symbol(
    futures_client: BinanceClient,
    spot_client: SpotMarketClient,
    symbol: str,
    futures_candles_1h: list[Candle],
    settings: Settings,
) -> dict[str, Any]:
    """Collect bounded on-demand Spot/OI/Funding context for one finalist."""
    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    futures_flow_candles = futures_candles_1h[-1:]
    futures_flow_status = _taker_flow_status(
        futures_flow_candles, now_ms=now_ms, max_age_ms=70 * 60_000,
    )
    context: dict[str, Any] = {
        "futures_symbol": symbol.upper(),
        "futures_flow_1h": (
            _taker_flow_imbalance(futures_flow_candles)
            if futures_flow_status == "AVAILABLE" else None
        ),
        "futures_flow_status": futures_flow_status,
        "futures_flow_source": "Binance USDⓈ-M Futures last closed 1H candle",
        "futures_flow_last_closed_1h_open_time_ms": (
            futures_flow_candles[-1].open_time_ms if futures_flow_candles else None
        ),
        "spot_status": "UNKNOWN",
        "spot_flow_status": "NOT_CHECKED",
        "spot_symbol": None,
        "base_multiplier": None,
        "spot_flow_1h": None,
        "oi_history_status": "UNKNOWN",
        "oi_change_status": "UNKNOWN",
        "oi_change_base_1h_pct": None,
        "oi_change_usd_1h_pct": None,
        "oi_change_base_4h_pct": None,
        "oi_change_usd_4h_pct": None,
        "oi_change_base_4h_status": "UNKNOWN",
        "oi_change_usd_4h_status": "UNKNOWN",
        "oi_latest_base": None,
        "oi_latest_usd": None,
        "funding_status": "UNKNOWN",
        "funding_regular_status": "UNKNOWN",
        "funding_latest_regular": None,
        "funding_average_regular": None,
        "funding_latest_special": None,
    }
    oi_limit = int(settings.p1.get("scanner", {}).get("market_context_oi_limit", 500))
    funding_limit = int(settings.p1.get("scanner", {}).get("market_context_funding_limit", 200))
    kline_limit = int(settings.p1.get("scanner", {}).get("market_context_kline_limit", 300))

    try:
        oi_rows = futures_client.fetch_open_interest_history(symbol, period="5m", limit=oi_limit)
        if oi_rows:
            latest_oi_timestamp = int(oi_rows[-1].get("timestamp") or 0)
            oi_is_fresh = 0 <= now_ms - latest_oi_timestamp <= 15 * 60_000
            context.update({
                "oi_window_status": _oi_window_status(oi_rows, now_ms),
                "oi_history_status": "AVAILABLE" if oi_is_fresh else "STALE",
                "oi_change_base_1h_pct": _oi_change_1h(oi_rows, "sumOpenInterest") if oi_is_fresh else None,
                "oi_change_base_previous_1h_pct": _oi_change_1h([r for r in oi_rows if int(r["timestamp"]) <= latest_oi_timestamp - 3600000], "sumOpenInterest") if oi_is_fresh else None,
                "oi_change_usd_1h_pct": _oi_change_1h(oi_rows, "sumOpenInterestValue") if oi_is_fresh else None,
                "oi_change_base_4h_pct": _oi_change_4h(oi_rows, "sumOpenInterest") if oi_is_fresh else None,
                "oi_change_usd_4h_pct": _oi_change_4h(oi_rows, "sumOpenInterestValue") if oi_is_fresh else None,
                # Preserve raw last values for diagnostics, but consumers must
                # respect oi_history_status before treating them as current.
                "oi_latest_base": oi_rows[-1].get("sumOpenInterest"),
                "oi_latest_usd": oi_rows[-1].get("sumOpenInterestValue"),
                "oi_latest_timestamp_ms": latest_oi_timestamp,
                "oi_observation_count": len(oi_rows),
            })
            context["oi_change_status"] = (
                "STALE" if not oi_is_fresh else
                "AVAILABLE" if context["oi_change_base_1h_pct"] is not None
                and context["oi_change_usd_1h_pct"] is not None else
                "INSUFFICIENT_HISTORY"
            )
            context["oi_change_base_4h_status"] = (
                "STALE" if not oi_is_fresh else
                "AVAILABLE" if context["oi_change_base_4h_pct"] is not None else
                "INSUFFICIENT_HISTORY"
            )
            context["oi_change_usd_4h_status"] = (
                "STALE" if not oi_is_fresh else
                "AVAILABLE" if context["oi_change_usd_4h_pct"] is not None else
                "INSUFFICIENT_HISTORY"
            )
        else:
            context["oi_history_status"] = "NO_DATA"
            context["oi_change_status"] = "NO_DATA"
            context["oi_change_base_4h_status"] = "NO_DATA"
            context["oi_change_usd_4h_status"] = "NO_DATA"
    except BinanceScanAbortError:
        raise
    except BinanceDataError as exc:
        context["oi_history_status"] = "ERROR"
        context["oi_change_status"] = "ERROR"
        context["oi_change_base_4h_status"] = "ERROR"
        context["oi_change_usd_4h_status"] = "ERROR"
        context["oi_error"] = str(exc)[:300]

    try:
        funding_rows = futures_client.fetch_funding_rate_history(symbol, limit=funding_limit)
        regular = [item for item in funding_rows if item.get("rateType") == "Regular"]
        special = [item for item in funding_rows if item.get("rateType") == "Special"]
        if funding_rows:
            context["funding_status"] = "AVAILABLE"
            context["funding_latest_regular"] = regular[-1] if regular else None
            context["funding_regular_status"] = "AVAILABLE" if regular else "NO_REGULAR_RATE"
            context["funding_average_regular"] = (
                sum(float(item["fundingRate"]) for item in regular[-3:]) / len(regular[-3:])
                if regular else None
            )
            context["funding_latest_special"] = special[-1] if special else None
            context["funding_unknown_rate_type_count"] = sum(
                item.get("rateType") not in {"Regular", "Special"} for item in funding_rows
            )
            context["funding_observation_count"] = len(funding_rows)
            context["funding_events"] = [dict(item) for item in funding_rows[-6:]]
        else:
            context["funding_status"] = "NO_DATA"
            context["funding_regular_status"] = "NO_DATA"
    except BinanceScanAbortError:
        raise
    except BinanceDataError as exc:
        context["funding_status"] = "ERROR"
        context["funding_regular_status"] = "ERROR"
        context["funding_error"] = str(exc)[:300]

    try:
        resolution = spot_client.resolve_symbol(symbol)
    except SpotDataError as exc:
        context["spot_status"] = "ERROR"
        context["spot_flow_status"] = "ERROR"
        context["spot_error"] = str(exc)[:300]
        return context
    if resolution is None:
        context["spot_status"] = "SPOT_UNAVAILABLE"
        context["spot_flow_status"] = "SPOT_UNAVAILABLE"
        return context
    context.update({
        "spot_status": "AVAILABLE",
        "spot_symbol": resolution.spot_symbol,
        "spot_base_asset": resolution.spot_base_asset,
        "futures_base_asset": resolution.futures_base_asset,
        "base_multiplier": resolution.base_multiplier,
    })
    try:
        target_hour = futures_flow_candles[-1] if futures_flow_candles else None
        if target_hour is not None:
            spot_candles = spot_client.fetch_candles(
                resolution.spot_symbol, "5m", limit=12,
                start_time_ms=target_hour.open_time_ms,
                end_time_ms=target_hour.close_time_ms,
            )
            expected_spot_opens = [target_hour.open_time_ms + i * 300_000 for i in range(12)]
            spot_by_open = {item.open_time_ms: item for item in spot_candles}
            last_hour = [spot_by_open[timestamp] for timestamp in expected_spot_opens if timestamp in spot_by_open]
        else:
            spot_candles = []
            last_hour = []
        if len(last_hour) == 12:
            age_ms = now_ms - spot_candles[-1].close_time_ms
            context["spot_last_closed_5m_open_time_ms"] = spot_candles[-1].open_time_ms
            context["spot_observation_count"] = len(spot_candles)
            context["spot_latest_candle_age_ms"] = age_ms
            context["spot_flow_status"] = _taker_flow_status(
                last_hour, now_ms=now_ms, max_age_ms=70 * 60_000,
                expected_count=12, interval_ms=5 * 60_000,
            )
            context["spot_flow_window_open_time_ms"] = target_hour.open_time_ms
            context["spot_flow_window_close_time_ms"] = target_hour.close_time_ms
            if context["spot_flow_status"] == "AVAILABLE":
                context["spot_status"] = "AVAILABLE"
                context["spot_flow_1h"] = _taker_flow_imbalance(last_hour)
                if context["spot_flow_1h"] is None:
                    context["spot_flow_status"] = "INVALID_AGGREGATE"
            elif context["spot_flow_status"] == "STALE":
                context["spot_status"] = "STALE"
            elif context["spot_flow_status"] == "DATA_GAP":
                context["spot_status"] = "DATA_GAP"
            else:
                # Pair exists; data coverage is the problem, not symbol mapping.
                context["spot_status"] = "AVAILABLE"
        else:
            # If the bounded target-hour query is empty, make one cheap latest-bar
            # probe to distinguish a stale market feed from a current coverage gap.
            if not spot_candles:
                spot_candles = spot_client.fetch_candles(resolution.spot_symbol, "5m", limit=1)
            latest_spot_age = now_ms - spot_candles[-1].close_time_ms if spot_candles else None
            stale_latest = latest_spot_age is not None and latest_spot_age > 70 * 60_000
            context["spot_status"] = ("STALE" if stale_latest else
                                      "DATA_GAP" if target_hour is not None and spot_candles else "NO_DATA")
            context["spot_flow_status"] = ("STALE" if stale_latest else
                                           "DATA_GAP" if target_hour is not None and spot_candles else "INSUFFICIENT_CANDLES")
    except SpotDataError as exc:
        # Preserve the distinction between a missing market and a real candle gap.
        message = str(exc)
        context["spot_status"] = (
            "SPOT_UNAVAILABLE" if "-1121" in message else
            "DATA_GAP" if "DATA_GAP" in message else "ERROR"
        )
        context["spot_flow_status"] = context["spot_status"]
        context["spot_error"] = message[:300]
    return context


def _oi_gate_shadow(
    context: dict[str, Any] | None, symbol: str, thresholds: dict[str, Any],
    production_oi_change_4h_pct: float | None = None,
) -> dict[str, Any]:
    """Build diagnostic Base-OI alternatives without affecting production checks."""
    oi_min = _oi_growth_min(symbol, thresholds)
    context_available = (
        isinstance(context, dict)
        and context.get("oi_history_status") == "AVAILABLE"
        and context.get("oi_change_base_4h_status") == "AVAILABLE"
    )
    base_value = context.get("oi_change_base_4h_pct") if isinstance(context, dict) else None
    valid = (
        context_available and isinstance(base_value, (int, float))
        and not isinstance(base_value, bool) and math.isfinite(float(base_value))
    )
    production_valid = (
        isinstance(production_oi_change_4h_pct, (int, float))
        and not isinstance(production_oi_change_4h_pct, bool)
        and math.isfinite(float(production_oi_change_4h_pct))
    )
    return {
        "shadow_status": "AVAILABLE" if valid else "UNKNOWN",
        "source": "BINANCE_SUM_OPEN_INTEREST",
        "oi_min_pct": oi_min,
        "production_source": "COINALYZE_USD_OI_4H",
        "production_oi_change_4h_pct": float(production_oi_change_4h_pct) if production_valid else None,
        "production_pass": bool(production_oi_change_4h_pct >= oi_min) if production_valid else None,
        "oi_change_base_4h_pct": float(base_value) if valid else None,
        "shadow_pass_at_threshold": bool(base_value >= oi_min) if valid else None,
        "shadow_pass_0_5_pct": bool(base_value >= 0.5) if valid else None,
        "shadow_pass_0_5_pct_threshold_pct": 0.5,  # Fixed >= 0.5%; stricter than the 0.3% major-asset production threshold.
        "shadow_pass_positive": bool(base_value > 0.0) if valid else None,
        # With zero extra requests, this journal only covers symbols whose 1H
        # candles and market_context were already loaded; it is not the complete
        # candidate_observations population of USD-OI 4H failures.
        "coverage_note": (
            "Only symbols with loaded 1H candles and market_context are represented; "
            "not the full set of OI 4H failures from candidate_observations."
        ),
    }


def _market_context_quality(context: dict[str, Any] | None) -> dict[str, Any]:
    """Separate strategy-check completeness from optional market-data coverage."""
    if not isinstance(context, dict):
        missing = [
            "futures_flow_1h", "spot_flow_1h", "oi_change_base_1h_pct",
            "oi_change_usd_1h_pct", "funding_latest_regular",
        ]
        return {
            "market_context_status": "NOT_COLLECTED",
            "market_context_missing_fields": missing,
            "market_context_missing_count": len(missing),
            "market_context_completeness_pct": 0.0,
            "market_context_field_statuses": {},
        }

    field_statuses = {
        "futures_flow_1h": context.get("futures_flow_status", "UNKNOWN"),
        "spot_flow_1h": context.get("spot_flow_status", "UNKNOWN"),
        "oi_change_base_1h_pct": context.get("oi_change_status", "UNKNOWN"),
        "oi_change_usd_1h_pct": context.get("oi_change_status", "UNKNOWN"),
        "funding_latest_regular": context.get("funding_regular_status", "UNKNOWN"),
    }
    missing = [
        field for field, status in field_statuses.items()
        if status != "AVAILABLE" or context.get(field) is None
    ]
    total = len(field_statuses)
    complete = total - len(missing)
    return {
        "market_context_status": "COMPLETE" if not missing else "PARTIAL",
        "market_context_missing_fields": missing,
        "market_context_missing_count": len(missing),
        "market_context_completeness_pct": round(100.0 * complete / total, 1),
        "market_context_field_statuses": field_statuses,
    }


def _fee_bps_for_execution(
    execution_type: str,
    *,
    maker_fee_bps: float,
    taker_fee_bps: float,
) -> float:
    normalized = str(execution_type or "").upper()
    if normalized == "MAKER":
        return float(maker_fee_bps)
    if normalized == "TAKER":
        return float(taker_fee_bps)
    raise ValueError("Execution type must be MAKER or TAKER")


def _shadow_fee_accounting(
    *,
    entry: float,
    exit_legs: list[tuple[float, float]] | None,
    risk_abs: float,
    direction: str,
    notional_usd: float,
    entry_fee_bps: float,
    exit_fee_bps: float,
    entry_execution_type: str,
    exit_execution_type: str,
) -> dict[str, Any]:
    """Calculate assumed fees and realized PnL from traded notional.

    ``exit_legs`` contains (fraction of original quantity, execution price).
    An empty list means no exit yet; ``None`` means an ambiguous/unresolved
    intrabar path, so no exit fee or PnL is imputed.
    """
    values = (entry, risk_abs, notional_usd, entry_fee_bps, exit_fee_bps)
    if not all(math.isfinite(float(value)) for value in values):
        raise ValueError("Shadow fee inputs must be finite")
    if entry <= 0 or risk_abs <= 0 or notional_usd <= 0:
        raise ValueError("Entry, initial risk and fixed notional must be positive")
    if entry_fee_bps < 0 or exit_fee_bps < 0:
        raise ValueError("Fee rates cannot be negative")
    if direction not in {"LONG", "SHORT"}:
        raise ValueError("Direction must be LONG or SHORT")

    quantity = notional_usd / entry
    initial_risk_usd = quantity * risk_abs
    entry_fee_usd = notional_usd * entry_fee_bps / 10_000.0
    base: dict[str, Any] = {
        "entry_execution_type": entry_execution_type,
        "exit_execution_type": exit_execution_type,
        "entry_execution_type_status": "ASSUMED",
        "exit_execution_type_status": "ASSUMED",
        "execution_type_status": "ASSUMED",
        "entry_fee_bps": entry_fee_bps,
        "exit_fee_bps": exit_fee_bps,
        "entry_notional_usd": notional_usd,
        "exit_notional_usd": None,
        "entry_fee_usd": entry_fee_usd,
        "exit_fee_usd": None,
        "total_fee_usd": None,
        "gross_pnl_usd": None,
        "net_pnl_usd": None,
        "initial_risk_usd": initial_risk_usd,
        "position_quantity_assumed": quantity,
        "gross_r": None,
        "net_r": None,
        "notional_assumption": "ASSUMED_FIXED_NOTIONAL",
        "pnl_basis": "REALIZED_ONLY_EXCLUDES_UNREALIZED_PNL",
        "funding_included": False,
        "slippage_included": False,
    }
    if exit_legs is None:
        base["fee_accounting_status"] = "AMBIGUOUS_EXIT_NOT_PRICED"
        return base

    normalized_legs: list[tuple[float, float]] = []
    for fraction, price in exit_legs:
        fraction = float(fraction)
        price = float(price)
        if not math.isfinite(fraction) or not math.isfinite(price):
            raise ValueError("Exit leg values must be finite")
        if fraction < 0 or fraction > 1 or price <= 0:
            raise ValueError("Exit fraction must be in [0, 1] and price positive")
        normalized_legs.append((fraction, price))

    exit_notional_usd = sum(quantity * fraction * price for fraction, price in normalized_legs)
    exit_fee_usd = exit_notional_usd * exit_fee_bps / 10_000.0
    total_fee_usd = entry_fee_usd + exit_fee_usd
    base.update({
        "exit_notional_usd": exit_notional_usd,
        "exit_fee_usd": exit_fee_usd,
        "total_fee_usd": total_fee_usd,
    })
    if not normalized_legs:
        base["fee_accounting_status"] = "ENTRY_FEE_KNOWN_EXIT_PENDING"
        return base

    direction_sign = 1.0 if direction == "LONG" else -1.0
    gross_pnl_usd = sum(
        direction_sign * (price - entry) * quantity * fraction
        for fraction, price in normalized_legs
    )
    net_pnl_usd = gross_pnl_usd - total_fee_usd
    base.update({
        "gross_pnl_usd": gross_pnl_usd,
        "net_pnl_usd": net_pnl_usd,
        "gross_r": gross_pnl_usd / initial_risk_usd,
        "net_r": net_pnl_usd / initial_risk_usd,
        "fee_accounting_status": "REALIZED_TO_DATE",
    })
    return base


def _resolve_shadow_fee_inputs(
    *,
    maker_fee_bps: float,
    taker_fee_bps: float,
    entry_execution_type: str,
    exit_execution_type: str,
) -> tuple[float, float, str, str]:
    """Resolve the configured Maker/Taker rates for each side of a shadow fill."""
    maker = float(maker_fee_bps)
    taker = float(taker_fee_bps)
    if not math.isfinite(maker) or maker < 0 or not math.isfinite(taker) or taker < 0:
        raise ValueError("Maker/Taker fee rates must be finite and non-negative")
    entry_type = str(entry_execution_type).upper()
    exit_type = str(exit_execution_type).upper()
    entry_bps = _fee_bps_for_execution(
        entry_type, maker_fee_bps=maker, taker_fee_bps=taker,
    )
    exit_bps = _fee_bps_for_execution(
        exit_type, maker_fee_bps=maker, taker_fee_bps=taker,
    )
    return entry_bps, exit_bps, entry_type, exit_type


def _resolve_ambiguous_bar_with_5m(
    binance_client: BinanceClient | None,
    symbol: str,
    candle: Candle,
    direction: str,
    *,
    target: float,
    stop: float,
    be_level: float | None = None,
    target_2: float | None = None,
    bars_5m: list[Candle] | None = None,
    expected_open_times: list[int] | None = None,
) -> tuple[str, int]:
    """Best-effort 5m intrabar ordering probe for one ambiguous 1H bar."""
    if binance_client is None or not symbol:
        return "NOT_REQUESTED", 0
    try:
        # A closed 1H candle contains exactly twelve 5m candles. Request and
        # require the complete aligned hour; the general chart loader's default
        # minimum of twenty bars is intentionally not suitable for this bounded query.
        if bars_5m is None:
            bars_5m = binance_client.fetch_candles(
                symbol, "5m", limit=12,
                start_time_ms=candle.open_time_ms,
                end_time_ms=candle.close_time_ms,
                min_candles=12,
                allow_stale=True,
            )
    except BinanceScanAbortError:
        raise
    except Exception:
        return "UNAVAILABLE", 0
    scoped = [
        bar for bar in bars_5m
        if candle.open_time_ms <= bar.open_time_ms and bar.close_time_ms <= candle.close_time_ms
    ]
    expected = expected_open_times or [candle.open_time_ms + index * 300_000 for index in range(12)]
    if not expected or len(scoped) != len(expected) or [bar.open_time_ms for bar in sorted(scoped, key=lambda item: item.open_time_ms)] != expected:
        return "UNAVAILABLE", len(scoped)
    if any(bar.close_time_ms != bar.open_time_ms + 299_999 for bar in scoped):
        return "UNAVAILABLE", len(scoped)
    is_long = direction == "LONG"
    ordered_bars = sorted(scoped, key=lambda item: item.open_time_ms)
    if be_level is not None and target_2 is not None:
        tp1_hit = False
        for bar in ordered_bars:
            hit_tp1 = bar.high >= target if is_long else bar.low <= target
            hit_tp2 = bar.high >= target_2 if is_long else bar.low <= target_2
            hit_stop = bar.low <= stop if is_long else bar.high >= stop
            hit_be = bar.low <= be_level if is_long else bar.high >= be_level
            if not tp1_hit:
                if hit_stop and (hit_tp1 or hit_tp2):
                    return "STILL_AMBIGUOUS", len(scoped)
                if hit_stop:
                    return "STOP_FIRST", len(scoped)
                if hit_tp2 and hit_be:
                    return "STILL_AMBIGUOUS_TP2_BE", len(scoped)
                if hit_tp2:
                    return "TARGET_2_FIRST", len(scoped)
                if hit_tp1 and hit_be:
                    return "STILL_AMBIGUOUS_TP_BE", len(scoped)
                if hit_tp1:
                    tp1_hit = True
            else:
                if hit_tp2 and hit_be:
                    return "STILL_AMBIGUOUS_TP2_BE", len(scoped)
                if hit_tp2:
                    return "TARGET_2_FIRST", len(scoped)
                if hit_be:
                    return "BE_AFTER_TP", len(scoped)
        return ("TP_NO_BE_RETRACE" if tp1_hit else "UNRESOLVED"), len(scoped)

    tp1_hit = False
    for bar in ordered_bars:
        hit_target = bar.high >= target if is_long else bar.low <= target
        hit_stop = bar.low <= stop if is_long else bar.high >= stop
        if be_level is None:
            if hit_target and hit_stop:
                return "STILL_AMBIGUOUS", len(scoped)
            if hit_target:
                return "TARGET_FIRST", len(scoped)
            if hit_stop:
                return "STOP_FIRST", len(scoped)
        else:
            hit_be = bar.low <= be_level if is_long else bar.high >= be_level
            if not tp1_hit:
                if hit_stop and hit_target:
                    return "STILL_AMBIGUOUS", len(scoped)
                if hit_stop:
                    return "STOP_FIRST", len(scoped)
                if hit_target and hit_be:
                    return "STILL_AMBIGUOUS_TP_BE", len(scoped)
                if hit_target:
                    tp1_hit = True
            elif hit_be:
                return "BE_AFTER_TP", len(scoped)
    return ("TP_NO_BE_RETRACE" if (be_level is not None and tp1_hit) else "UNRESOLVED"), len(scoped)


def _record_shadow_exit_outcomes(
    store: Store,
    *,
    signal_id: str,
    active: dict[str, Any],
    candle: Candle,
    entry: float,
    invalidation: float,
    direction: str,
    risk_abs: float,
    maker_fee_bps: float,
    taker_fee_bps: float,
    entry_execution_type: str,
    exit_execution_type: str,
    notional_usd: float,
    binance_client: BinanceClient | None = None,
    resolve_ambiguous_with_5m: bool = False,
    probe_bars_override: list[Candle] | None = None,
    probe_expected_open_times: list[int] | None = None,
) -> int:
    """Append shadow exits from closed 1H bars or a post-signal partial-hour 5m path.

    Same-candle TP/SL conflicts remain AMBIGUOUS. All execution types and the
    fixed notional are assumptions; funding and slippage remain separate.
    """
    entry_bps, exit_bps, entry_type, exit_type = _resolve_shadow_fee_inputs(
        maker_fee_bps=maker_fee_bps,
        taker_fee_bps=taker_fee_bps,
        entry_execution_type=entry_execution_type,
        exit_execution_type=exit_execution_type,
    )
    is_long = direction == "LONG"
    wick_stop_hit = candle.low <= invalidation if is_long else candle.high >= invalidation
    close_stop_hit = candle.close < invalidation if is_long else candle.close > invalidation
    rt_fee_r = ((entry_bps + exit_bps) / 10_000.0) / (risk_abs / entry)
    event_at = datetime.fromtimestamp(candle.close_time_ms / 1000.0, tz=timezone.utc).isoformat()
    symbol = str(active.get("pair") or "").upper()
    common = {
        "signal_id": signal_id,
        "outcome_event": "SHADOW_EXIT_PROGRESS",
        "evaluation_horizon": "LIVE",
        "as_of_1h_open_time_ms": candle.open_time_ms,
        "event_at": event_at,
        "symbol": symbol,
        "scenario": active.get("scenario_code"),
        "contract_type": str(active.get("contract_type") or "").upper(),
        "direction": direction,
        "entry_reference": entry,
        "invalidation_level": invalidation,
        "risk_abs": risk_abs,
        "risk_pct": risk_abs / entry * 100.0,
        "candle_high": candle.high,
        "candle_low": candle.low,
        "candle_close": candle.close,
        "data_quality": {
            "path_resolution": "5M_POST_SIGNAL" if probe_bars_override is not None else "1H_OHLC",
            "intrabar_order": "5M_ORDERED" if probe_bars_override is not None else "UNKNOWN_WHEN_LEVELS_SHARE_BAR",
            "slippage_included": False,
            "funding_included": False,
            "fee_model": "SIDE_SPECIFIC_MAKER_TAKER",
            "execution_type_status": "ASSUMED",
            "notional_status": "ASSUMED_FIXED_NOTIONAL",
            "fee_assumption_source": "SNAPSHOTTED_AT_SIGNAL_OPEN",
        },
        "fee_assumption_source": "SNAPSHOTTED_AT_SIGNAL_OPEN",
        "strategy_version": active.get("strategy_version"),
    }

    quote_origin = str(active.get("entry_reference_type") or "").startswith("BINANCE_USDM_BEST_")
    opened_at = active.get("signal_opened_at_ms")
    unobserved_ms = (300000 - opened_at % 300000) if quote_origin and isinstance(opened_at,int) else None
    gap_stop = (candle.open <= invalidation if is_long else candle.open >= invalidation)
    common["data_quality"].update({
        "initial_unobserved_ms": unobserved_ms,
        "path_validation_status": "CENSORED_INITIAL_INTERVAL" if unobserved_ms else "MODEL_ONLY",
        "gap_at_stop_open": gap_stop,
        "execution_fill_verified": False,
    })
    def write_model(record):
        for key in ("gross_r","net_r","gross_pnl_usd","net_pnl_usd"):
            record["conditional_"+key] = record.get(key)
        record["validation_net_r"] = None
        record["eligible_for_profit_validation"] = False
        if unobserved_ms:
            for key in ("gross_r","net_r","gross_pnl_usd","net_pnl_usd"):
                record[key] = None
        return store.record_signal_outcome(record)

    def accounting(exit_legs: list[tuple[float, float]] | None) -> dict[str, Any]:
        return _shadow_fee_accounting(
            entry=entry, exit_legs=exit_legs, risk_abs=risk_abs,
            direction=direction, notional_usd=notional_usd,
            entry_fee_bps=entry_bps, exit_fee_bps=exit_bps,
            entry_execution_type=entry_type, exit_execution_type=exit_type,
        )

    probe_cache: dict[tuple[float, float, float | None, float | None], dict[str, Any]] = {}
    probe_bars_cache: dict[tuple[str, int], list[Candle]] = {}

    def probe_5m(
        target_price: float, stop_price: float,
        be_price: float | None = None, target_2_price: float | None = None,
    ) -> dict[str, Any]:
        if not resolve_ambiguous_with_5m or binance_client is None:
            return {}
        cache_key = (target_price, stop_price, be_price, target_2_price)
        if cache_key in probe_cache:
            return dict(probe_cache[cache_key])
        try:
            cache_key_1h = (symbol.upper(), candle.open_time_ms)
            if cache_key_1h not in probe_bars_cache:
                if probe_bars_override is not None:
                    probe_bars_cache[cache_key_1h] = list(probe_bars_override)
                else:
                    probe_bars_cache[cache_key_1h] = binance_client.fetch_candles(
                        symbol, "5m", limit=12, start_time_ms=candle.open_time_ms,
                        end_time_ms=candle.close_time_ms, min_candles=12, allow_stale=True,
                    )
            resolution, count = _resolve_ambiguous_bar_with_5m(
                binance_client, symbol, candle, direction,
                target=target_price, stop=stop_price, be_level=be_price,
                target_2=target_2_price, bars_5m=probe_bars_cache[cache_key_1h],
                expected_open_times=probe_expected_open_times,
            )
        except BinanceScanAbortError:
            # Retry later from the same analytical cursor; a transport guard
            # is not evidence that the historical price path is ambiguous.
            # The outer service persists Retry-After and halts other futures IO.
            raise
        payload = {"intrabar_5m_resolution": resolution, "intrabar_5m_bar_count": count}
        probe_cache[cache_key] = payload
        return dict(payload)

    written = 0
    for model, target_r in (
        ("FIXED_TP_1_5R_STOP_1R_V1", 1.5),
        ("FIXED_TP_2R_STOP_1R_V1", 2.0),
    ):
        previous = store.latest_signal_outcome(
            signal_id, outcome_event="SHADOW_EXIT_PROGRESS", exit_model_version=model,
        )
        if previous and (bool(previous.get("terminal")) or int(previous.get("as_of_1h_open_time_ms") or 0) >= candle.open_time_ms):
            continue
        target = entry + target_r * risk_abs if is_long else entry - target_r * risk_abs
        target_hit = candle.high >= target if is_long else candle.low <= target
        extra: dict[str, Any] = {}
        if target_hit and wick_stop_hit:
            extra.update(probe_5m(target, invalidation))
            resolution = extra.get("intrabar_5m_resolution")
            if resolution == "TARGET_FIRST":
                status, terminal, exit_legs = "TARGET_HIT", True, [(1.0, target)]
            elif resolution == "STOP_FIRST":
                status, terminal, exit_legs = "STOP_HIT", True, [(1.0, candle.open if gap_stop else invalidation)]
            else:
                status, terminal, exit_legs = "AMBIGUOUS_SAME_1H_BAR", True, None
        elif target_hit:
            status, terminal, exit_legs = "TARGET_HIT", True, [(1.0, target)]
        elif wick_stop_hit:
            status, terminal, exit_legs = "STOP_HIT", True, [(1.0, candle.open if gap_stop else invalidation)]
        else:
            status, terminal, exit_legs = "OPEN", False, []
        costs = accounting(exit_legs)
        record = {
            **common,
            "data_quality": {
                **common["data_quality"],
                "stop_trigger_mode": "WICK_TOUCH",
                "stop_fill_price_basis": "ADVERSE_OPEN_IF_GAPPED_ELSE_ASSUMED_LEVEL",
            },
            "exit_model_version": model,
            "target_r": target_r,
            "target_price": target,
            "stop_price": invalidation,
            "exit_status": status,
            "terminal": terminal,
            "same_bar_target_stop_conflict": bool(target_hit and wick_stop_hit),
            **extra,
            **costs,
        }
        written += int(write_model(record))

    # Parallel CLOSE-stop models matching the alert's stated 1H-close invalidation rule.
    # A close-breach stop fills at the bar's close price (capturing overshoot > 1R).
    for model, target_r in (
        ("FIXED_TP_1_5R_CLOSE_STOP_1R_V1", 1.5),
        ("FIXED_TP_2R_CLOSE_STOP_1R_V1", 2.0),
    ):
        previous = store.latest_signal_outcome(
            signal_id, outcome_event="SHADOW_EXIT_PROGRESS", exit_model_version=model,
        )
        if previous and (bool(previous.get("terminal")) or int(previous.get("as_of_1h_open_time_ms") or 0) >= candle.open_time_ms):
            continue
        target = entry + target_r * risk_abs if is_long else entry - target_r * risk_abs
        target_hit = candle.high >= target if is_long else candle.low <= target
        # A CLOSE_BREACH stop is triggered only at the 1H close. If the bar's
        # high/low also touched the target, that target touch necessarily
        # occurred before the closing print; these events are not ambiguous.
        if target_hit:
            status, terminal, exit_legs = "TARGET_HIT", True, [(1.0, target)]
        elif close_stop_hit:
            status, terminal, exit_legs = "STOP_HIT", True, [(1.0, candle.close)]
        else:
            status, terminal, exit_legs = "OPEN", False, []
        costs = accounting(exit_legs)
        record = {
            **common,
            "data_quality": {
                **common["data_quality"],
                "stop_trigger_mode": "CLOSE_BREACH",
                "stop_fill_price_basis": "1H_CLOSE",
            },
            "exit_model_version": model,
            "target_r": target_r,
            "target_price": target,
            "stop_price": invalidation,
            "exit_status": status,
            "terminal": terminal,
            "same_bar_target_stop_conflict": bool(target_hit and close_stop_hit),
            **costs,
        }
        written += int(write_model(record))

    partial_model = "PARTIAL_50_TP_1_5R_BE_V1"
    previous_partial = store.latest_signal_outcome(
        signal_id, outcome_event="SHADOW_EXIT_PROGRESS", exit_model_version=partial_model,
    )
    if not (previous_partial and (bool(previous_partial.get("terminal")) or int(previous_partial.get("as_of_1h_open_time_ms") or 0) >= candle.open_time_ms)):
        target_r = 1.5
        target = entry + target_r * risk_abs if is_long else entry - target_r * risk_abs
        target_hit = candle.high >= target if is_long else candle.low <= target
        be_hit = candle.low <= entry if is_long else candle.high >= entry
        prior_status = str((previous_partial or {}).get("exit_status") or "OPEN")
        extra_partial: dict[str, Any] = {}
        if prior_status == "PARTIAL_TP1_5R_BE_ACTIVE":
            if be_hit:
                status, terminal = "BREAKEVEN_STOP_HIT", True
                exit_legs = [(0.5, target), (0.5, entry)]
            else:
                status, terminal = "PARTIAL_TP1_5R_BE_ACTIVE", False
                exit_legs = [(0.5, target)]
                extra_partial["realized_leg_count"] = 1
                extra_partial["remaining_fraction"] = 0.5
                extra_partial["conservative_floor_net_r"] = accounting([(0.5, target), (0.5, entry)])["net_r"]
                extra_partial["accounting_note"] = "LEG1_REALIZED_LEG2_NO_FINAL_TP"
        elif wick_stop_hit:
            if target_hit:
                extra_partial.update(probe_5m(target, invalidation, be_price=entry))
                resolution = extra_partial.get("intrabar_5m_resolution")
                if resolution == "STOP_FIRST":
                    status, terminal, exit_legs = "STOP_HIT", True, [(1.0, candle.open if gap_stop else invalidation)]
                elif resolution == "BE_AFTER_TP":
                    status, terminal, exit_legs = "BREAKEVEN_STOP_HIT", True, [(0.5, target), (0.5, entry)]
                elif resolution == "TP_NO_BE_RETRACE":
                    status, terminal, exit_legs = "PARTIAL_TP1_5R_BE_ACTIVE", False, [(0.5, target)]
                    extra_partial["realized_leg_count"] = 1
                    extra_partial["remaining_fraction"] = 0.5
                    extra_partial["conservative_floor_net_r"] = accounting([(0.5, target), (0.5, entry)])["net_r"]
                    extra_partial["accounting_note"] = "LEG1_REALIZED_LEG2_NO_FINAL_TP"
                else:
                    status, terminal, exit_legs = "AMBIGUOUS_INITIAL_STOP_AND_TARGET", True, None
            else:
                status, terminal, exit_legs = "STOP_HIT", True, [(1.0, candle.open if gap_stop else invalidation)]
        elif target_hit and be_hit:
            extra_partial.update(probe_5m(target, invalidation, be_price=entry))
            resolution = extra_partial.get("intrabar_5m_resolution")
            if resolution == "BE_AFTER_TP":
                status, terminal, exit_legs = "BREAKEVEN_STOP_HIT", True, [(0.5, target), (0.5, entry)]
            elif resolution == "TP_NO_BE_RETRACE":
                status, terminal, exit_legs = "PARTIAL_TP1_5R_BE_ACTIVE", False, [(0.5, target)]
                extra_partial["realized_leg_count"] = 1
                extra_partial["remaining_fraction"] = 0.5
                extra_partial["conservative_floor_net_r"] = accounting([(0.5, target), (0.5, entry)])["net_r"]
                extra_partial["accounting_note"] = "LEG1_REALIZED_LEG2_NO_FINAL_TP"
            else:
                status, terminal, exit_legs = "AMBIGUOUS_TP_AND_BE_SAME_1H_BAR", True, None
                extra_partial["conservative_floor_net_r"] = accounting([(0.5, target), (0.5, entry)])["net_r"]
                extra_partial["accounting_note"] = "TP1_REACHED_WORST_CASE_BE_EXIT_NOT_A_STOP_LOSS"
        elif target_hit:
            status, terminal = "PARTIAL_TP1_5R_BE_ACTIVE", False
            exit_legs = [(0.5, target)]
            extra_partial["realized_leg_count"] = 1
            extra_partial["remaining_fraction"] = 0.5
            extra_partial["conservative_floor_net_r"] = accounting([(0.5, target), (0.5, entry)])["net_r"]
            extra_partial["accounting_note"] = "LEG1_REALIZED_LEG2_NO_FINAL_TP"
        else:
            status, terminal, exit_legs = "OPEN", False, []

        costs = accounting(exit_legs)
        record = {
            **common,
            "data_quality": {
                **common["data_quality"],
                "stop_trigger_mode": "WICK_TOUCH",
                "stop_fill_price_basis": "ADVERSE_OPEN_IF_GAPPED_ELSE_ASSUMED_LEVEL",
            },
            "exit_model_version": partial_model,
            "target_r": target_r,
            "target_price": target,
            "initial_stop_price": invalidation,
            "break_even_stop_price": entry,
            "partial_fraction": 0.5,
            "exit_status": status,
            "terminal": terminal,
            "same_bar_target_be_conflict": bool(target_hit and be_hit),
            **extra_partial,
            **costs,
        }
        written += int(write_model(record))

    # Complete partial-exit model with a terminal TP2 = 3.0R for the remaining 50% leg.
    partial_v2_model = "PARTIAL_50_TP_1_5R_BE_TP_3R_V2"
    previous_v2 = store.latest_signal_outcome(
        signal_id, outcome_event="SHADOW_EXIT_PROGRESS", exit_model_version=partial_v2_model,
    )
    if not (previous_v2 and (bool(previous_v2.get("terminal")) or int(previous_v2.get("as_of_1h_open_time_ms") or 0) >= candle.open_time_ms)):
        tp1_r, tp2_r = 1.5, 3.0
        tp1 = entry + tp1_r * risk_abs if is_long else entry - tp1_r * risk_abs
        tp2 = entry + tp2_r * risk_abs if is_long else entry - tp2_r * risk_abs
        tp1_hit = candle.high >= tp1 if is_long else candle.low <= tp1
        tp2_hit = candle.high >= tp2 if is_long else candle.low <= tp2
        be_hit = candle.low <= entry if is_long else candle.high >= entry
        prior_status = str((previous_v2 or {}).get("exit_status") or "OPEN")
        extra_v2: dict[str, Any] = {}
        if prior_status == "PARTIAL_TP1_5R_BE_ACTIVE":
            if tp2_hit and be_hit:
                extra_v2.update(probe_5m(tp2, entry))
                resolution = extra_v2.get("intrabar_5m_resolution")
                if resolution == "TARGET_FIRST":
                    status, terminal, exit_legs = "TARGET_2_HIT", True, [(0.5, tp1), (0.5, tp2)]
                elif resolution == "STOP_FIRST":
                    status, terminal, exit_legs = "BREAKEVEN_STOP_HIT", True, [(0.5, tp1), (0.5, entry)]
                else:
                    status, terminal, exit_legs = "AMBIGUOUS_TP2_AND_BE_SAME_1H_BAR", True, None
                    extra_v2["conservative_floor_net_r"] = accounting([(0.5, tp1), (0.5, entry)])["net_r"]
            elif tp2_hit:
                status, terminal = "TARGET_2_HIT", True
                exit_legs = [(0.5, tp1), (0.5, tp2)]
            elif be_hit:
                status, terminal = "BREAKEVEN_STOP_HIT", True
                exit_legs = [(0.5, tp1), (0.5, entry)]
            else:
                status, terminal = "PARTIAL_TP1_5R_BE_ACTIVE", False
                exit_legs = [(0.5, tp1)]
                extra_v2["conservative_floor_net_r"] = accounting([(0.5, tp1), (0.5, entry)])["net_r"]
        elif wick_stop_hit:
            if tp1_hit:
                extra_v2.update(probe_5m(tp1, invalidation, be_price=entry, target_2_price=tp2))
                resolution = extra_v2.get("intrabar_5m_resolution")
                if resolution == "STOP_FIRST":
                    status, terminal, exit_legs = "STOP_HIT", True, [(1.0, candle.open if gap_stop else invalidation)]
                elif resolution == "BE_AFTER_TP":
                    status, terminal, exit_legs = "BREAKEVEN_STOP_HIT", True, [(0.5, tp1), (0.5, entry)]
                elif resolution == "TARGET_2_FIRST":
                    status, terminal, exit_legs = "TARGET_2_HIT", True, [(0.5, tp1), (0.5, tp2)]
                elif resolution == "TP_NO_BE_RETRACE":
                    status, terminal, exit_legs = "PARTIAL_TP1_5R_BE_ACTIVE", False, [(0.5, tp1)]
                    extra_v2["conservative_floor_net_r"] = accounting([(0.5, tp1), (0.5, entry)])["net_r"]
                else:
                    status, terminal, exit_legs = "AMBIGUOUS_INITIAL_STOP_AND_TARGET", True, None
            else:
                status, terminal, exit_legs = "STOP_HIT", True, [(1.0, candle.open if gap_stop else invalidation)]
        elif tp1_hit and be_hit:
            extra_v2.update(probe_5m(tp1, invalidation, be_price=entry, target_2_price=tp2))
            resolution = extra_v2.get("intrabar_5m_resolution")
            if resolution == "BE_AFTER_TP":
                status, terminal, exit_legs = "BREAKEVEN_STOP_HIT", True, [(0.5, tp1), (0.5, entry)]
            elif resolution == "TARGET_2_FIRST":
                status, terminal, exit_legs = "TARGET_2_HIT", True, [(0.5, tp1), (0.5, tp2)]
            elif resolution == "TP_NO_BE_RETRACE":
                status, terminal, exit_legs = "PARTIAL_TP1_5R_BE_ACTIVE", False, [(0.5, tp1)]
                extra_v2["conservative_floor_net_r"] = accounting([(0.5, tp1), (0.5, entry)])["net_r"]
            else:
                status, terminal, exit_legs = "AMBIGUOUS_TP_AND_BE_SAME_1H_BAR", True, None
                extra_v2["conservative_floor_net_r"] = accounting([(0.5, tp1), (0.5, entry)])["net_r"]
        elif tp2_hit:
            status, terminal = "TARGET_2_HIT", True
            exit_legs = [(0.5, tp1), (0.5, tp2)]
        elif tp1_hit:
            status, terminal = "PARTIAL_TP1_5R_BE_ACTIVE", False
            exit_legs = [(0.5, tp1)]
            extra_v2["conservative_floor_net_r"] = accounting([(0.5, tp1), (0.5, entry)])["net_r"]
        else:
            status, terminal, exit_legs = "OPEN", False, []
        costs = accounting(exit_legs)
        record = {
            **common,
            "data_quality": {
                **common["data_quality"],
                "stop_trigger_mode": "WICK_TOUCH",
                "stop_fill_price_basis": "ADVERSE_OPEN_IF_GAPPED_ELSE_ASSUMED_LEVEL",
            },
            "exit_model_version": partial_v2_model,
            "target_r": tp1_r,
            "target_2_r": tp2_r,
            "target_price": tp1,
            "target_2_price": tp2,
            "initial_stop_price": invalidation,
            "break_even_stop_price": entry,
            "partial_fraction": 0.5,
            "exit_status": status,
            "terminal": terminal,
            "same_bar_target_be_conflict": bool(tp1_hit and be_hit),
            **extra_v2,
            **costs,
        }
        written += int(write_model(record))

    return written


def _record_signal_progress(
    store: Store,
    active_states: list[dict[str, Any]],
    candles_by_symbol: dict[str, list[Candle]],
    *,
    binance_client: BinanceClient | None = None,
    resolve_ambiguous_with_5m: bool = False,
) -> int:
    """Append cumulative signal and shadow-exit observations for each new closed 1H bar."""
    written = 0
    seen_signals: set[str] = set()
    for active in active_states:
        event_key = str(active.get("event_key") or "")
        contract_type = str(active.get("contract_type") or "").upper()
        if not event_key or not contract_type:
            continue
        signal_id = hashlib.sha256(f"{contract_type}|{event_key}".encode("utf-8")).hexdigest()
        if signal_id in seen_signals:
            continue
        seen_signals.add(signal_id)
        symbol = str(active.get("pair") or "").upper()
        cutoff=active.get("progress_terminal_as_of_1h_open_time_ms")
        candles = sorted((c for c in candles_by_symbol.get(symbol, []) if type(cutoff) is not int or c.open_time_ms<=cutoff),key=lambda item:item.open_time_ms)
        if not candles:
            continue
        try:
            entry = float(active["entry_reference"])
            level = float(active["invalidation_level"])
            entry_close_ms = int(active["entry_reference_time_ms"])
        except (KeyError, TypeError, ValueError, OverflowError):
            continue
        direction = str(active.get("direction") or "").upper()
        if direction not in {"LONG", "SHORT"} or not all(math.isfinite(x) and x > 0 for x in (entry, level)):
            continue
        risk_pct = (entry - level) / entry * 100.0 if direction == "LONG" else (level - entry) / entry * 100.0
        risk_abs = abs(entry - level)
        if not math.isfinite(risk_pct) or risk_pct <= 0 or not math.isfinite(risk_abs) or risk_abs <= 0:
            continue

        previous = store.latest_signal_outcome(signal_id, outcome_event="SIGNAL_PROGRESS")
        previous_as_of = int(previous.get("as_of_1h_open_time_ms") or 0) if previous else 0
        previous_mfe = float(previous.get("mfe_pct", 0.0)) if previous else 0.0
        previous_mae = float(previous.get("mae_pct", 0.0)) if previous else 0.0
        first_touch = (previous or {}).get("first_touch_invalidation_at_ms")
        first_breach = (previous or {}).get("first_1h_close_breach_at_ms")

        try:
            signal_opened_at_ms = int(active["signal_opened_at_ms"])
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError(
                f"Signal {signal_id} is missing signal_opened_at_ms; only clean-start signal records are supported"
            ) from exc
        if signal_opened_at_ms <= 0:
            raise ValueError(f"Signal {signal_id} has an invalid signal_opened_at_ms")
        # The notification may arrive part-way through an hourly candle. Do
        # not discard the remainder of that hour: reconstruct its post-signal
        # path from closed 5m bars whose OPEN is strictly after notification.
        # Subsequent observations remain full, closed 1H candles.
        measurement_start_ms = max(entry_close_ms, signal_opened_at_ms)
        new_candles: list[Candle] = []
        partial_hour_bars: list[Candle] | None = None
        partial_expected_open_times: list[int] | None = None
        signal_hour_open_ms = (signal_opened_at_ms // 3_600_000) * 3_600_000
        partial_hour = next((item for item in candles
                             if item.open_time_ms <= signal_opened_at_ms <= item.close_time_ms), None)
        now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
        quote_origin = str(active.get("entry_reference_type") or "").startswith("BINANCE_USDM_BEST_")
        first_post_open = (signal_opened_at_ms // 300_000 + 1) * 300_000
        post_signal_remainder_expected = first_post_open < signal_hour_open_ms + 3_600_000
        if (partial_hour is None and signal_hour_open_ms > previous_as_of
                and signal_hour_open_ms + 3_600_000 <= now_ms):
            prior_diag = store.latest_signal_outcome(
                signal_id, outcome_event="SIGNAL_PROGRESS_DIAGNOSTIC",
                exit_model_version="POST_SIGNAL_5M_V1",
            )
            if prior_diag is None or int(prior_diag.get("as_of_1h_open_time_ms") or 0) < signal_hour_open_ms:
                store.record_signal_outcome({
                    "signal_id": signal_id,
                    "outcome_event": "SIGNAL_PROGRESS_DIAGNOSTIC",
                    "evaluation_horizon": "LIVE",
                    "exit_model_version": "POST_SIGNAL_5M_V1",
                    "as_of_1h_open_time_ms": signal_hour_open_ms,
                    "event_at": datetime.fromtimestamp((signal_hour_open_ms + 3_600_000) / 1000.0, tz=timezone.utc).isoformat(),
                    "symbol": symbol,
                    "scenario": active.get("scenario_code"),
                    "direction": direction,
                    "signal_opened_at_ms": signal_opened_at_ms,
                    "diagnostic_status": "DATA_GAP" if post_signal_remainder_expected else "NO_POST_SIGNAL_5M_REMAINDER",
                    "diagnostic_detail": ("The 1H candle containing signal_opened_at_ms is absent from the closed-candle series; first-hour path cannot be reconstructed."
                        if post_signal_remainder_expected else "Signal opened in the final 5m bucket; no later 5m bar exists in its hour."),
                    "expected_post_signal_5m_bars": max(0, (signal_hour_open_ms + 3_600_000 - first_post_open) // 300_000),
                })
        if (partial_hour is not None and partial_hour.open_time_ms > previous_as_of
                and partial_hour.close_time_ms <= int(datetime.now(timezone.utc).timestamp() * 1000)):
            first_post_open = (signal_opened_at_ms // 300_000 + 1) * 300_000
            expected_post_opens = list(range(
                first_post_open, partial_hour.close_time_ms + 1, 300_000,
            ))
            diagnostic_status: str | None = None
            diagnostic_detail: str | None = None
            if not expected_post_opens:
                # A :55-:59 send has no later 5m bar in the same hour. This is
                # not a data gap: explicitly record that there was no partial
                # interval, then begin normal 1H measurement next hour.
                diagnostic_status = "NO_POST_SIGNAL_5M_REMAINDER"
                diagnostic_detail = "Signal opened after the final 5m bar of the hour; next full 1H candle is the first measurable bar."
            elif binance_client is None:
                diagnostic_status = "DATA_GAP"
                diagnostic_detail = "No Binance client available for post-signal 5m reconstruction."
            else:
                try:
                    bars = binance_client.fetch_candles(
                        str(active.get("pair") or symbol), "5m", limit=12,
                        start_time_ms=partial_hour.open_time_ms,
                        end_time_ms=partial_hour.close_time_ms,
                        min_candles=1, allow_stale=True,
                    )
                    post_signal = [bar for bar in bars
                                   if bar.open_time_ms > signal_opened_at_ms
                                   and bar.close_time_ms <= partial_hour.close_time_ms]
                    post_signal.sort(key=lambda item: item.open_time_ms)
                    valid_path = (
                        [bar.open_time_ms for bar in post_signal] == expected_post_opens
                        and all(bar.close_time_ms == bar.open_time_ms + 299_999 for bar in post_signal)
                    )
                    if valid_path:
                        partial_hour_bars = post_signal
                        partial_expected_open_times = expected_post_opens
                        new_candles.append(Candle(
                            open_time_ms=partial_hour.open_time_ms,
                            close_time_ms=partial_hour.close_time_ms,
                            open=post_signal[0].open,
                            high=max(item.high for item in post_signal),
                            low=min(item.low for item in post_signal),
                            close=post_signal[-1].close,
                            volume=sum(item.volume for item in post_signal),
                            quote_volume=sum(item.quote_volume for item in post_signal),
                            trades=sum(item.trades for item in post_signal),
                            taker_buy_base_volume=None,
                            taker_buy_quote_volume=None,
                        ))
                    else:
                        got = [bar.open_time_ms for bar in post_signal]
                        missing = sorted(set(expected_post_opens) - set(got))
                        diagnostic_status = "DATA_GAP"
                        diagnostic_detail = f"Incomplete post-signal 5m path; expected={len(expected_post_opens)}, received={len(post_signal)}, missing_open_times_ms={missing[:12]}"
                except BinanceScanAbortError:
                    raise
                except Exception as exc:
                    diagnostic_status = "DATA_GAP"
                    diagnostic_detail = f"Post-signal 5m reconstruction failed: {type(exc).__name__}: {exc}"
                    log.warning("Could not reconstruct post-notification 5m path for %s: %s", symbol, exc)
            if diagnostic_status:
                prior_diag = store.latest_signal_outcome(
                    signal_id, outcome_event="SIGNAL_PROGRESS_DIAGNOSTIC",
                    exit_model_version="POST_SIGNAL_5M_V1",
                )
                if prior_diag is None or int(prior_diag.get("as_of_1h_open_time_ms") or 0) < partial_hour.open_time_ms:
                    store.record_signal_outcome({
                        "signal_id": signal_id,
                        "outcome_event": "SIGNAL_PROGRESS_DIAGNOSTIC",
                        "evaluation_horizon": "LIVE",
                        "exit_model_version": "POST_SIGNAL_5M_V1",
                        "as_of_1h_open_time_ms": partial_hour.open_time_ms,
                        "event_at": datetime.fromtimestamp(partial_hour.close_time_ms / 1000.0, tz=timezone.utc).isoformat(),
                        "symbol": symbol,
                        "scenario": active.get("scenario_code"),
                        "direction": direction,
                        "signal_opened_at_ms": signal_opened_at_ms,
                        "diagnostic_status": diagnostic_status,
                        "diagnostic_detail": diagnostic_detail,
                        "expected_post_signal_5m_bars": len(expected_post_opens),
                    })
        new_candles.extend(
            candle for candle in candles
            if candle.open_time_ms > measurement_start_ms
            and candle.open_time_ms > previous_as_of
            and candle is not partial_hour
        )
        new_candles.sort(key=lambda item: item.open_time_ms)
        # A first-hour data gap in a quote-origin observation cannot be
        # bypassed: doing so could convert a real stop into a later target.
        if (quote_origin and previous_as_of < signal_hour_open_ms
                and post_signal_remainder_expected and partial_hour_bars is None):
            continue
        if not new_candles:
            continue
        # Advance only through consecutive closed hours. If a middle hour
        # is absent, retain the cursor and retry when the source fills the gap.
        # The previous OPEN records remain valid; no later model terminal or
        # cumulative MFE/MAE may be imputed from an incomplete path.
        expected = (previous_as_of + 3_600_000 if previous else
                    signal_hour_open_ms if partial_hour_bars is not None else
                    signal_hour_open_ms + 3_600_000 if quote_origin else
                    new_candles[0].open_time_ms)
        prefix = []
        for candle in new_candles:
            if candle.open_time_ms < expected:
                continue
            if candle.open_time_ms != expected:
                store.record_signal_outcome({
                    "signal_id":signal_id, "outcome_event":"SIGNAL_PROGRESS_DIAGNOSTIC",
                    "evaluation_horizon":"LIVE", "exit_model_version":"HOURLY_CONTINUITY_V2",
                    "as_of_1h_open_time_ms":expected,
                    "event_at":datetime.fromtimestamp((expected + 3_600_000)/1000,tz=timezone.utc).isoformat(),
                    "symbol":symbol, "scenario":active.get("scenario_code"), "direction":direction,
                    "diagnostic_status":"DATA_GAP", "diagnostic_detail":"Missing 1H candle; later outcomes deferred pending backfill.",
                    "next_observed_1h_open_time_ms":candle.open_time_ms,
                })
                break
            prefix.append(candle)
            expected += 3_600_000
        new_candles = prefix
        if not new_candles:
            continue

        # A clean signal must carry immutable execution assumptions from its
        # SIGNAL_OPENED marker. Validate before writing progress so a bad state
        # cannot leave a partially advanced outcome stream.
        opened_record = store.latest_signal_outcome(
            signal_id, outcome_event="SIGNAL_OPENED",
        )
        if opened_record is None:
            raise ValueError(
                f"Signal {signal_id} has no SIGNAL_OPENED snapshot; reset persisted data before starting this clean build"
            )
        snapshot_fields = (
            "shadow_maker_fee_bps", "shadow_taker_fee_bps",
            "shadow_entry_execution_type", "shadow_exit_execution_type", "shadow_notional_usd",
        )
        missing_fields = [field for field in snapshot_fields if opened_record.get(field) is None]
        if missing_fields:
            raise ValueError(
                f"Signal {signal_id} has an incomplete execution snapshot: {', '.join(missing_fields)}; "
                "reset persisted data before starting this clean build"
            )
        opened_at_snapshot = opened_record.get("signal_opened_at_ms")
        if not isinstance(opened_at_snapshot, int) or opened_at_snapshot <= 0:
            raise ValueError(f"Signal {signal_id} SIGNAL_OPENED snapshot is missing a valid signal_opened_at_ms")
        if opened_at_snapshot != signal_opened_at_ms:
            raise ValueError(f"Signal {signal_id} notification and SIGNAL_OPENED timestamps do not match")
        active_maker_fee = float(opened_record["shadow_maker_fee_bps"])
        active_taker_fee = float(opened_record["shadow_taker_fee_bps"])
        active_entry_type = str(opened_record["shadow_entry_execution_type"])
        active_exit_type = str(opened_record["shadow_exit_execution_type"])
        active_notional = float(opened_record["shadow_notional_usd"])
        # Validate the frozen assumptions even if this candle only advances MFE/MAE.
        _resolve_shadow_fee_inputs(
            maker_fee_bps=active_maker_fee,
            taker_fee_bps=active_taker_fee,
            entry_execution_type=active_entry_type,
            exit_execution_type=active_exit_type,
        )
        if not math.isfinite(active_notional) or active_notional <= 0:
            raise ValueError(f"Signal {signal_id} has an invalid frozen shadow notional")

        for idx_bar, candle in enumerate(new_candles):
            if direction == "LONG":
                current_mfe_pct = (candle.high / entry - 1.0) * 100.0
                current_mae_pct = (candle.low / entry - 1.0) * 100.0
                touched = candle.low <= level
                breached = candle.close < level
            else:
                current_mfe_pct = ((entry - candle.low) / entry) * 100.0 if candle.low > 0 else 0.0
                current_mae_pct = ((entry - candle.high) / entry) * 100.0 if candle.high > 0 else 0.0
                touched = candle.high >= level
                breached = candle.close > level
            mfe_pct = max(previous_mfe, current_mfe_pct)
            mae_pct = min(previous_mae, current_mae_pct)
            is_partial_hour = (
                partial_hour is not None
                and candle.open_time_ms == partial_hour.open_time_ms
                and partial_hour.open_time_ms <= signal_opened_at_ms < partial_hour.close_time_ms
            )
            touch_bar_open_ms = candle.open_time_ms
            if is_partial_hour and partial_hour_bars is not None:
                for post_bar in partial_hour_bars:
                    post_touched = post_bar.low <= level if direction == "LONG" else post_bar.high >= level
                    if post_touched:
                        touch_bar_open_ms = post_bar.open_time_ms
                        break
            if first_touch is None and touched:
                first_touch = touch_bar_open_ms
            if first_breach is None and breached:
                first_breach = candle.close_time_ms
            risk_fraction = risk_pct / 100.0
            mfe_r = (mfe_pct / 100.0) / risk_fraction if risk_fraction > 0 else None
            mae_r = (mae_pct / 100.0) / risk_fraction if risk_fraction > 0 else None
            event_at = datetime.fromtimestamp(candle.close_time_ms / 1000.0, tz=timezone.utc).isoformat()
            first_bar_telemetry: dict[str, Any] = {}
            if previous is None and idx_bar == 0 and candle.open > 0:
                adverse_gap_bps = (
                    (candle.open / entry - 1.0) * 10_000.0
                    if direction == "LONG"
                    else (1.0 - candle.open / entry) * 10_000.0
                )
                first_bar_telemetry = {
                    "next_bar_open": candle.open,
                    "entry_to_next_open_slippage_bps": adverse_gap_bps,
                }
            record = {
                "signal_id": signal_id,
                "outcome_event": "SIGNAL_PROGRESS",
                "evaluation_horizon": "LIVE",
                "exit_model_version": "STRUCTURAL_1H_V1",
                "as_of_1h_open_time_ms": candle.open_time_ms,
                "event_at": event_at,
                "symbol": symbol,
                "scenario": active.get("scenario_code"),
                "contract_type": contract_type,
                "direction": direction,
                "entry_reference": entry,
                "entry_reference_time_ms": entry_close_ms,
                "invalidation_level": level,
                "risk_pct": risk_pct,
                "mfe_pct": mfe_pct,
                "mae_pct": mae_pct,
                "mfe_r": mfe_r,
                "mae_r": mae_r,
                "first_touch_invalidation_at_ms": first_touch,
                "first_touch_invalidation_bar_open_time_ms": first_touch,
                "first_touch_invalidation_time_precision": (
                    "WITHIN_5M_BAR_UNKNOWN" if is_partial_hour else "WITHIN_1H_BAR_UNKNOWN"
                ),
                "first_1h_close_breach_at_ms": first_breach,
                **first_bar_telemetry,
                "data_quality": {
                    "path_resolution": (
                        "5M_POST_SIGNAL" if partial_hour is not None
                        and candle.open_time_ms == partial_hour.open_time_ms
                        and partial_hour.open_time_ms <= signal_opened_at_ms < partial_hour.close_time_ms
                        else "1H_OHLC"
                    ),
                    "intrabar_order": "UNKNOWN",
                    "first_touch_time_is_bar_open_not_exact_execution_time": True,
                    "pre_signal_1h_bars_excluded": bool(signal_opened_at_ms),
                    "measurement_start_at_ms": measurement_start_ms,
                    "entry_reference_is_executable_fill": False,
                    "path_validation_status":"CENSORED_INITIAL_INTERVAL" if str(active.get("entry_reference_type") or "").startswith("BINANCE_USDM_BEST_") else "MODEL_ONLY",
                    "initial_unobserved_ms":300000-signal_opened_at_ms%300000 if str(active.get("entry_reference_type") or "").startswith("BINANCE_USDM_BEST_") else None,
                    "eligible_for_profit_validation":False,
                },
                "strategy_version": active.get("strategy_version"),
            }
            _record_shadow_exit_outcomes(
                store, signal_id=signal_id, active=active, candle=candle,
                entry=entry, invalidation=level, direction=direction,
                risk_abs=risk_abs, maker_fee_bps=active_maker_fee,
                taker_fee_bps=active_taker_fee,
                entry_execution_type=active_entry_type,
                exit_execution_type=active_exit_type, notional_usd=active_notional,
                binance_client=binance_client,
                resolve_ambiguous_with_5m=resolve_ambiguous_with_5m,
                probe_bars_override=partial_hour_bars if is_partial_hour else None,
                probe_expected_open_times=partial_expected_open_times if is_partial_hour else None,
            )
            if store.record_signal_outcome(record):
                written += 1
            previous_mfe, previous_mae = mfe_pct, mae_pct
    return written

def _preliminary_candidate_symbols(
    enriched: list[EnrichedRow], stats: Any, settings: Settings, store: Store,
    *, contract_type: str | None = None, as_of: datetime | None = None,
    current_observations: dict[str, dict[str, Any]] | None = None,
    selection_diagnostics: dict[str, Any] | None = None,
) -> set[str]:
    symbols: set[str] = set()
    # Continue monitoring 1H invalidation for every previously delivered active
    # setup, even after its Coinalyze table filters stop passing.
    recipient_keys = [
        key for chat_id in settings.telegram_chat_ids
        if (key := _recipient_storage_key(str(chat_id), settings)) is not None
    ]
    active_symbols = {
        str(item.get("event_group") or "").split("|", 1)[0]
        for item in store.active_notification_states(recipient_keys=recipient_keys)
        if str(item.get("event_group") or "").split("|", 1)[0]
    }
    # Active alerts remain chart candidates even when a coin disappears from
    # the current Coinalyze universe. Absence from that table is not cancellation.
    symbols.update(active_symbols)
    # Priority 1: fetch charts only when every non-chart P1 condition has
    # passed and a specific 1H confirmation can still change the outcome.
    # SHORT D WAIT_BOUNCE is admitted separately below as capped Priority 2.
    chart_wait_statuses = {
        "WAITING_FOR_1H_BREAKOUT_RETEST",
        "WAITING_FOR_HIGHER_LOW",
        "WAITING_FOR_HISTORY_OR_HIGHER_LOW",
        "WAITING_FOR_1H_BREAKDOWN_RETEST",
        "WAITING_FOR_1H_STRUCTURE_BREAK",
        "WAITING_FOR_1H_FAILED_BREAKOUT",
    }
    candidate_priority: dict[str, tuple[float, float]] = {}
    wait_bounce_priority: dict[str, tuple[float, float]] = {}
    for row in enriched:
        history = store.recent_symbol_history(row.symbol, limit=100, contract_type=contract_type)
        if contract_type and not store.symbol_history_is_current(row.symbol, contract_type=contract_type):
            history = []
        spot_sequence = store.spot_sequence_status(
            row.symbol,
            required=int(settings.p1.get("scenario", {}).get("spot_accumulation_required_snapshots", 3)),
            interval_hours=float(settings.p1.get("scenario", {}).get("snapshot_interval_hours", 4.0)),
            tolerance_minutes=int(settings.p1.get("scenario", {}).get("spot_accumulation_snapshot_tolerance_minutes", 30)),
            as_of=as_of,
            contract_type=contract_type,
            current_observation=(current_observations or {}).get(row.symbol),
        )
        draft = evaluate_scenarios(
            row, stats, settings.p1,
            technical={"spot_sequence_ok": spot_sequence},
            history=history,
            as_of=as_of,
        )
        qualifying = [
            result for result in draft
            if not result.quality_flags
            and (result.status in chart_wait_statuses or (
                _scenario_code(result.scenario) == "LONG A"
                and bool(settings.p1.get("structure", {}).get("long_retest_require_bullish_4h", False))
                and bool(result.checks)
                and all(check.passed is True or (
                    check.name == "4H EMA20/EMA50 bullish context" and check.passed is None
                ) for check in result.checks)
                and any(check.name == "4H EMA20/EMA50 bullish context" and check.passed is None
                        for check in result.checks)
            ))
            and (
                result.status != "WAITING_FOR_HISTORY_OR_HIGHER_LOW"
                or result.technical.get("spot_sequence_ok") is True
            )
        ]
        wait_bounce = [
            result for result in draft
            if not result.quality_flags
            and result.status == "WAIT_BOUNCE"
            and _scenario_code(result.scenario) == "SHORT D"
        ]
        if wait_bounce:
            wait_bounce_priority[row.symbol] = (
                float(row.market.volume24_usd or 0.0), float(row.market.oi_usd or 0.0),
            )
        if qualifying:
            symbols.add(row.symbol)
            # All admitted states have already passed their non-chart checks.
            # Prefer directly observable 24H turnover, then OI; do not rank by
            # check-count because every admitted state has only chart work left.
            liquidity_rank = (
                float(row.market.volume24_usd or 0.0),
                float(row.market.oi_usd or 0.0),
            )
            candidate_priority[row.symbol] = max(
                candidate_priority.get(row.symbol, (0.0, 0.0)),
                liquidity_rank,
            )
    max_candidates = int(settings.p1.get("scanner", {}).get("max_chart_candidates", 40))
    if len(symbols) > max_candidates:
        # Active positions/events must stay monitored; only draft candidates are
        # subject to the cap.
        active_present = symbols & active_symbols
        remaining = symbols - active_present
        room = max(0, max_candidates - len(active_present))
        selected = set(sorted(
            remaining,
            key=lambda symbol: (candidate_priority.get(symbol, (0.0, 0.0)),symbol),
            reverse=True,
        )[:room])
        symbols = active_present | selected
        log.warning("Chart candidates capped: %d -> %d (active setups prioritized)", len(active_present | remaining), len(symbols))
    max_wait_bounce = max(0, int(settings.p1.get("scanner", {}).get("max_wait_bounce_chart_candidates", 5)))
    remaining_slots = max(0, max_candidates - len(symbols))
    wait_bounce_slots = min(remaining_slots, max_wait_bounce)
    if wait_bounce_slots:
        wait_symbols = [
            symbol for symbol in sorted(
                wait_bounce_priority,
                key=lambda item: (wait_bounce_priority[item], item), reverse=True,
            )
            if symbol not in symbols
        ][:wait_bounce_slots]
        symbols.update(wait_symbols)
    if selection_diagnostics is not None:
        for symbol in active_symbols | set(candidate_priority) | set(wait_bounce_priority):
            selection_diagnostics[symbol] = {
                "status": "CHART_SELECTED" if symbol in symbols else "CHART_CAP_EXCLUDED",
                "active": symbol in active_symbols,
                "liquidity_priority": candidate_priority.get(symbol) or wait_bounce_priority.get(symbol),
                "max_chart_candidates": max_candidates,
                "max_wait_bounce_chart_candidates":max_wait_bounce,
            }
    return symbols


def _flow_source_diagnostics(scrape: ScrapeResult) -> dict[str, Any]:
    """Distinguish source-column/cell failures without recording raw HTML or secrets."""
    fields = ("futures_imbalance_4h", "spot_imbalance_4h")
    rows = scrape.rows
    counts = {field: sum(isinstance(getattr(row, field), (int, float))
                         and math.isfinite(getattr(row, field)) for row in rows)
              for field in fields}
    reasons = {}
    for field in fields:
        reasons[field] = {}
        for row in rows:
            reason = row.raw.get("flow_cells", {}).get(field)
            if reason not in {"AVAILABLE", "MISSING_COLUMN", "MISSING_CELL",
                              "EMPTY_OR_NA", "UNPARSEABLE", "OUT_OF_RANGE"}:
                reason = "AVAILABLE" if getattr(row, field) is not None else "UNKNOWN"
            reasons[field][reason] = reasons[field].get(reason, 0) + 1
    # Header labels only; never raw HTML, cookie values, URLs or browser storage.
    import re
    headers = [re.sub(r"[^a-zA-Z0-9 %/_.()+&-]", " ", str(h))[:100]
               for h in scrape.headers_found[:100]]
    return {"contract_type": scrape.contract_type, "rows": len(rows),
            "flow_counts": counts, "flow_cell_status_counts": reasons,
            "headers": headers,
            "missing_flow_columns": [field for field in fields if field in scrape.missing_required_columns],
            "degraded": not rows or any(count == 0 for count in counts.values())}


def _fetch_with_flow_recovery(settings: Settings) -> tuple[ScrapeResult, dict[str, Any]]:
    kwargs = dict(
        url=settings.coinalyze_url, p_sid=settings.coinalyze_p_sid,
        chat_sid=settings.coinalyze_chat_sid, max_pages=settings.coinalyze_max_pages,
        headless=settings.coinalyze_headless, timeout_ms=settings.coinalyze_timeout_ms,
        page_attempts=getattr(settings, "coinalyze_page_attempts", 3),
        retry_backoff_sec=getattr(settings, "coinalyze_retry_backoff_sec", 3.0),
    )
    scrape = fetch_table(**kwargs)
    first = _flow_source_diagnostics(scrape)
    health = {"status": "OK", "attempts": [first]}
    if not first["degraded"]:
        return scrape, health
    health["status"] = "DEGRADED_FLOW"
    log.warning("Coinalyze systemic F/S outage, performing one bounded full-table reload: %s", first)
    try:
        # A fresh browser/context, complete pagination, never stitch rows or
        # metrics from the first and second scrapes. Bound per-page retry time.
        retry = fetch_table(**{**kwargs, "timeout_ms": min(kwargs["timeout_ms"], 15000),
                              "page_attempts": 1})
    except CoinalyzeError as exc:
        # Preserve the first complete universe's valid non-flow measurements.
        # Only class name: an exception string can contain URLs/session details.
        health["retry_error_type"] = type(exc).__name__
        return scrape, health
    second = _flow_source_diagnostics(retry)
    health["attempts"].append(second)
    if retry.contract_type != scrape.contract_type:
        health["retry_error_type"] = "CONTRACT_TYPE_CHANGED"
        return scrape, health
    if not second["degraded"]:
        health["status"] = "RECOVERED_FLOW"
        log.warning("Coinalyze F/S source recovered on full-table reload: %s", second)
        return retry, health
    # A complete retry can remain degraded. Prefer the newer complete sample,
    # retaining both diagnostics to investigate without inventing F/S.
    return retry, health


def _can_send_alerts(scrape: ScrapeResult, settings: Settings) -> tuple[bool, str]:
    expected = str(settings.p1.get("universe", {}).get("expected_contract_type", "PERPETUAL")).upper()
    if scrape.contract_type == "ALL_CONTRACTS":
        return False, "Coinalyze page is All Contracts, P1 requires Perpetual contracts"
    if scrape.contract_type == "UNKNOWN" and not bool(settings.p1.get("universe", {}).get("allow_unknown_contract_type_for_alerts", False)):
        return False, "Could not verify Perpetual contracts view; notifications blocked"
    if scrape.contract_type != expected and scrape.contract_type != "UNKNOWN":
        return False, f"Contract type {scrape.contract_type} does not match expected {expected}"
    # Missing metrics are evaluated per scenario as UNKNOWN by its own checks.
    # A global Coinalyze column gate would block unrelated scenarios.
    return True, "OK"


def _snapshot_deltas(
    store: Store, rows: list[EnrichedRow], fetched_at: datetime, unchanged: bool = False
) -> dict[str, dict[str, Any]]:
    deltas: dict[str, dict[str, Any]] = {}
    for enriched in rows:
        history = store.recent_symbol_history(enriched.symbol, limit=2)
        if not history:
            continue
        if unchanged:
            previous = history[-1]
            current = enriched.market.to_dict()
            current["snapshot_at"] = fetched_at.isoformat()
        else:
            if len(history) < 2:
                continue
            previous, current = history[-2], history[-1]
        try:
            previous_at = datetime.fromisoformat(previous["snapshot_at"])
            current_at = datetime.fromisoformat(current["snapshot_at"])
            gap_hours = (current_at - previous_at).total_seconds() / 3600.0
        except (KeyError, TypeError, ValueError):
            continue

        def difference(key: str) -> float | None:
            old, new = previous.get(key), current.get(key)
            return float(new) - float(old) if old is not None and new is not None else None

        price_delta = None
        old_price, new_price = previous.get("price"), current.get("price")
        if old_price is not None and new_price is not None and float(old_price) != 0:
            price_delta = (float(new_price) / float(old_price) - 1.0) * 100.0
        oi_delta_usd = difference("oi_usd")
        oi_delta_pct = None
        old_oi, new_oi = previous.get("oi_usd"), current.get("oi_usd")
        if old_oi is not None and new_oi is not None and float(old_oi) != 0:
            oi_delta_pct = (float(new_oi) / float(old_oi) - 1.0) * 100.0
        if unchanged:
            note = "значения таблицы полностью совпадают с предыдущим снимком: новых данных Coinalyze нет"
        elif gap_hours < 4.0:
            note = "окна 4H перекрываются; только предварительное наблюдение, не независимые наблюдения"
        elif gap_hours > 4.0:
            note = "интервал >4h; окна уже несопоставимы как одно последовательное 4H наблюдение"
        else:
            note = "интервал ровно 4h; приблизительно сопоставимые последовательные окна"

        price_x_oi = "unknown"
        if unchanged:
            price_x_oi = "no_new_table_data"
        elif price_delta is not None and oi_delta_pct is not None:
            if price_delta > 0 and oi_delta_pct > 0:
                price_x_oi = "price_up_oi_up"
            elif price_delta < 0 and oi_delta_pct > 0:
                price_x_oi = "price_down_oi_up"
            elif price_delta > 0 and oi_delta_pct < 0:
                price_x_oi = "price_up_oi_down_possible_short_closing"
            elif price_delta < 0 and oi_delta_pct < 0:
                price_x_oi = "price_down_oi_down_possible_long_closing"
            else:
                price_x_oi = "mixed_or_flat"
            if gap_hours < 4.0:
                price_x_oi = "preliminary_overlapping_windows:" + price_x_oi
            elif gap_hours > 4.0:
                price_x_oi = "not_comparable_gap_over_4h:" + price_x_oi
            else:
                price_x_oi = "comparable_4h_interval:" + price_x_oi
        deltas[enriched.symbol] = {
            "interval_hours": round(gap_hours, 3),
            "window_note": note,
            "price_change_pct": round(price_delta, 6) if price_delta is not None else None,
            "oi_change_usd": round(oi_delta_usd, 2) if oi_delta_usd is not None else None,
            "oi_change_pct": round(oi_delta_pct, 6) if oi_delta_pct is not None else None,
            "price_x_oi_classification": price_x_oi,
            "futures_imbalance_delta": round(difference("futures_imbalance_4h"), 6) if difference("futures_imbalance_4h") is not None else None,
            "spot_imbalance_delta": round(difference("spot_imbalance_4h"), 6) if difference("spot_imbalance_4h") is not None else None,
            "funding_oiw_delta_pp": round(difference("fr_oiw_pct"), 6) if difference("fr_oiw_pct") is not None else None,
        }
    return deltas


def _scenario_code(scenario: str) -> str:
    return str(scenario or "").split(" — ", 1)[0].strip().upper()


def _confirmation_anchor(result: ScenarioResult) -> int | None:
    technical = result.technical or {}
    code = _scenario_code(result.scenario)
    fields = {
        "LONG A": ("trend_retest_long", "retest_open_time_ms"),
        "LONG B": ("higher_low", "confirmation_close_time_ms"),
        "LONG D": ("higher_low", "confirmation_close_time_ms"),
        "SHORT A": ("trend_retest_short", "retest_open_time_ms"),
        "SHORT B": ("trend_retest_short", "retest_open_time_ms"),
        "SHORT C": ("trend_retest_short", "retest_open_time_ms"),
        "SHORT D": ("weak_bounce_rejection", "rejection_open_time_ms"),
        "SHORT E": ("failed_breakout_rejection", "failure_open_time_ms"),
    }.get(code)
    if fields is None:
        return None
    value = (technical.get(fields[0]) or {}).get(fields[1])
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else None


def _reversal_new_state_needs_recovery(
    latest_state: dict[str, Any] | None,
    new_event_key: str,
    marker_sent_at: str,
) -> bool:
    """Recover a reversal's new ACTIVE row only when its group state predates the marker.

    A missing row means the process may have crashed between persisting the
    Telegram reversal marker and the per-scenario lifecycle state. An older
    row in the same group belongs to an earlier setup and must not mask that
    partial write. A matching event key or a state at/after the marker is a
    later lifecycle and must never be resurrected.
    """
    if latest_state is None:
        return True
    if str(latest_state.get("event_key") or "") == str(new_event_key):
        return False
    try:
        previous_at = datetime.fromisoformat(str(latest_state["sent_at"]))
        marker_at = datetime.fromisoformat(str(marker_sent_at))
    except (KeyError, TypeError, ValueError):
        return False
    if previous_at.tzinfo is None:
        previous_at = previous_at.replace(tzinfo=timezone.utc)
    if marker_at.tzinfo is None:
        marker_at = marker_at.replace(tzinfo=timezone.utc)
    return previous_at < marker_at


def _confirmation_time(result: ScenarioResult) -> int | None:
    """Return when the scenario became confirmable, not merely its pivot identity."""
    technical = result.technical or {}
    if _scenario_code(result.scenario) in {"LONG B", "LONG D"}:
        value = (technical.get("higher_low") or {}).get("confirmation_close_time_ms")
        if isinstance(value, int) and not isinstance(value, bool) and value > 0:
            return value
    anchor = _confirmation_anchor(result)
    return anchor + 3_599_999 if isinstance(anchor,int) else None


def _latest_opposite_candidate(candidates: list[tuple[ScenarioResult, EnrichedRow, tuple[str, str, str, float]]]):
    """Choose the candidate with the newest confirmed trigger candle.

    Candidate identity contains an event-key string, not a sortable timestamp;
    lexicographical event-key ordering must never decide a reversal. For a
    higher-low setup, both ordering and notification identity use the first
    closed bar that made the pivot confirmable. The pivot candle time remains
    available separately for structural diagnostics.
    """
    if not candidates:
        raise ValueError("Cannot choose a reversal from an empty candidate list")
    return max(candidates, key=lambda item: _confirmation_time(item[0]) or 0)


def _stop_distance_ok(
    result: ScenarioResult,
    settings: Settings | None,
    *,
    entry_price: float | None = None,
) -> tuple[bool, float | None, float | None]:
    """Guard against micro-stops where fees dominate R and 1H OHLC ambiguity spikes."""
    technical = result.technical or {}
    last = technical.get("last_closed_1h") or {}
    close = entry_price if entry_price is not None else last.get("close")
    invalidation = scenario_invalidation(result.direction, result.scenario, technical)
    level = invalidation.get("level")
    if (
        not isinstance(close, (int, float)) or isinstance(close, bool)
        or not math.isfinite(float(close)) or float(close) <= 0
        or not isinstance(level, (int, float)) or isinstance(level, bool)
        or not math.isfinite(float(level)) or float(level) <= 0
    ):
        return False, None, None
    risk_pct = abs(float(close) - float(level)) / float(close) * 100.0
    fee_r: float | None = None
    if settings is None:
        return True, risk_pct, fee_r
    entry_bps, exit_bps, _, _ = _resolve_shadow_fee_inputs(
        maker_fee_bps=float(settings.maker_fee_bps),
        taker_fee_bps=float(settings.taker_fee_bps),
        entry_execution_type=str(settings.shadow_entry_execution_type),
        exit_execution_type=str(settings.shadow_exit_execution_type),
    )
    if risk_pct > 0:
        fee_r = ((entry_bps + exit_bps) / 10_000.0) / (risk_pct / 100.0)
    structure_cfg = (getattr(settings, "p1", None) or {}).get("structure", {})
    min_stop_pct = max(0.0, float(structure_cfg.get("min_stop_distance_pct", 0.0)))
    max_fee_r = max(0.0, float(structure_cfg.get("max_round_trip_fee_r", 0.0)))
    if min_stop_pct > 0 and risk_pct < min_stop_pct:
        return False, risk_pct, fee_r
    if max_fee_r > 0 and (fee_r is None or fee_r > max_fee_r):
        return False, risk_pct, fee_r
    return True, risk_pct, fee_r


def _structure_atr14(result: ScenarioResult) -> float | None:
    """Return the ATR belonging to the active scenario's 1H structure.

    Structure detectors carry their own ATR in the trigger payload so it
    remains available after the temporary candle series is removed.
    """
    technical = result.technical or {}
    code = _scenario_code(result.scenario)
    source_key = {
        "LONG A": "trend_retest_long", "SHORT A": "trend_retest_short",
        "SHORT B": "trend_retest_short", "SHORT C": "trend_retest_short",
        "LONG B": "higher_low", "LONG D": "higher_low",
        "SHORT D": "weak_bounce_rejection", "SHORT E": "failed_breakout_rejection",
    }.get(code)
    source = technical.get(source_key) if source_key else None
    value = source.get("atr14") if isinstance(source, dict) else None
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value)) and float(value) > 0:
        return float(value)
    candles = technical.get("_candles_1h")
    if isinstance(candles, list) and candles:
        value = atr(candles)
        if isinstance(value, (int, float)) and math.isfinite(float(value)) and value > 0:
            return float(value)
    return None


def _structure_level_for_entry(result: ScenarioResult) -> float | None:
    technical = result.technical or {}
    code = _scenario_code(result.scenario)
    source_key = {
        "LONG A": "trend_retest_long", "SHORT A": "trend_retest_short",
        "SHORT B": "trend_retest_short", "SHORT C": "bearish_structure_break",
        "LONG B": "higher_low", "LONG D": "higher_low",
        "SHORT D": "weak_bounce_rejection", "SHORT E": "failed_breakout_rejection",
    }.get(code)
    source = technical.get(source_key) if source_key else None
    if not isinstance(source, dict):
        return None
    value = source.get("level")
    if value is None:
        value = source.get("latest_low") if result.direction.upper() == "LONG" else (
            source.get("resistance") or source.get("failed_level")
        )
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value)) and value > 0:
        return float(value)
    return None


def _trigger_to_entry_lag_bars(result: ScenarioResult) -> int | None:
    technical = result.technical or {}
    last = technical.get("last_closed_1h") or {}
    close_time = last.get("close_time_ms")
    anchor = _confirmation_anchor(result)
    if not isinstance(close_time, int) or isinstance(close_time, bool) or not isinstance(anchor, int):
        return None
    code = _scenario_code(result.scenario)
    if code in {"LONG B", "LONG D"}:
        delta = close_time - anchor
    else:
        delta = close_time - (anchor + 3_600_000 - 1)
    if delta < -5_000:
        return None
    return max(0, int(delta // 3_600_000))


def _pre_send_price_guard(
    result: ScenarioResult,
    row: EnrichedRow,
    settings: Settings,
    *,
    binance_client: BinanceClient | None,
    fetched_at: datetime | None,
) -> bool:
    """Evaluate every independently measurable gate against one quote.

    A real scan supplies a Binance client and source observation timestamp.
    A no-client/no-source call is deterministic offline evaluation only.
    All failed/unknown gates survive as diagnostic evidence; no fallback quote
    is accepted in a live scan.
    """
    technical = result.technical or {}
    result.technical = dict(technical)
    for field in ("pre_send_delivery_market_price", "pre_send_delivery_market_price_at_ms",
                  "pre_send_delivery_market_price_source", "pre_send_delivery_spread_bps"):
        result.technical.pop(field, None)
    attempt_at = datetime.now(timezone.utc)
    attempt_ms = int(attempt_at.timestamp() * 1000)
    checks = []
    metrics = {}
    def check(name, passed, reason, **evidence):
        checks.append({"name": name, "status": "PASS" if passed is True else "FAIL" if passed is False else "UNKNOWN",
                       "reason": reason, **evidence})
    def positive(value):
        return type(value) in (int, float) and math.isfinite(value) and value > 0
    structure_cfg = (getattr(settings, "p1", None) or {}).get("structure", {})
    direction = result.direction.upper()
    sign = 1 if direction == "LONG" else -1
    execution_type = str(getattr(settings, "shadow_entry_execution_type", "TAKER")).upper()
    current_price = None
    price_observed_at_ms = None
    bid = ask = exit_quote = None
    quote = None
    price_source = "UNAVAILABLE"
    pair = str(technical.get("binance_symbol") or "").upper()
    if binance_client is not None:
        if not pair:
            check("live_quote", False, "BINANCE_SYMBOL_MISSING")
        elif execution_type not in {"MAKER", "TAKER"}:
            check("live_quote", False, "UNSUPPORTED_ENTRY_EXECUTION_TYPE", execution_type=execution_type)
        else:
            try:
                quote = binance_client.fetch_book_ticker(pair)
                bid, ask = quote.get("best_bid"), quote.get("best_ask")
                use_ask = (direction == "LONG" and execution_type == "TAKER") or (direction == "SHORT" and execution_type == "MAKER")
                price_source = "BINANCE_BEST_ASK" if use_ask else "BINANCE_BEST_BID"
                current_price = ask if use_ask else bid
                exit_quote = bid if direction == "LONG" else ask
                time_ms = quote.get("event_time_ms")
                if type(time_ms) is int and time_ms > 0:
                    price_observed_at_ms = time_ms
                valid_book = positive(bid) and positive(ask) and ask > bid
                check("live_quote", valid_book, "INVALID_OR_CROSSED_BOOK",
                      best_bid=bid, best_ask=ask)
                now_ms = int(datetime.now(timezone.utc).timestamp()*1000)
                check("quote_timestamp", (None if price_observed_at_ms is None else
                                           -5000 <= now_ms-price_observed_at_ms <= 30000),
                      "BINANCE_QUOTE_TIMESTAMP_INVALID" if price_observed_at_ms is None else "STALE_BINANCE_QUOTE",
                      quote_event_ms=price_observed_at_ms)
            except BinanceScanAbortError:
                raise
            except Exception as exc:
                log.warning("Suppressing %s %s: fresh Binance quote unavailable (%s)", result.symbol, result.scenario, type(exc).__name__)
                check("live_quote", None, "FRESH_BINANCE_QUOTE_UNAVAILABLE", error_type=type(exc).__name__)
    elif fetched_at is not None:
        check("live_quote", None, "FRESH_BINANCE_QUOTE_UNAVAILABLE")
    else:
        # Pure offline calculation path used for mathematical boundary tests,
        # never a substitute for a live scan's source and book ticker.
        current_price = technical.get("pre_send_market_price", row.market.price)
        cached_time = technical.get("pre_send_market_price_at_ms")
        price_observed_at_ms = cached_time if type(cached_time) is int else None
        price_source = str(technical.get("pre_send_market_price_source") or "OFFLINE_REFERENCE")
    if fetched_at is not None:
        source_ms = technical.get("coinalyze_sample_started_at_ms")
        if type(source_ms) is not int:
            source_ms = int(fetched_at.timestamp()*1000)
        reference_ms = price_observed_at_ms if price_observed_at_ms is not None else attempt_ms
        age = (reference_ms-source_ms)/1000.0
        max_age = float(structure_cfg.get("max_source_observation_age_seconds", 300.0))
        metrics["source_observation_age_seconds"] = age
        check("source_observation_freshness", -5 <= age <= max_age, "STALE_COINALYZE_OBSERVATION",
              source_sample_started_at_ms=source_ms, age_seconds=age, max_age_seconds=max_age)
    check("entry_price", positive(current_price), "CURRENT_MARKET_PRICE_INVALID")
    invalidation = scenario_invalidation(direction, result.scenario, result.technical).get("level")
    check("invalidation_level", positive(invalidation), "INVALIDATION_LEVEL_UNAVAILABLE", invalidation_level=invalidation)
    if positive(current_price) and positive(invalidation):
        crossed = current_price <= invalidation if direction == "LONG" else current_price >= invalidation
        check("entry_side_invalidation", not crossed, "INVALIDATION_ALREADY_CROSSED", invalidation_level=invalidation)
        risk_distance = abs(float(current_price)-float(invalidation))
        if positive(exit_quote):
            exit_crossed = exit_quote <= invalidation if direction == "LONG" else exit_quote >= invalidation
            check("exit_side_invalidation", not exit_crossed, "EXECUTABLE_EXIT_QUOTE_INVALIDATION_CROSSED",
                  executable_exit_quote=exit_quote, invalidation_level=invalidation)
    else:
        risk_distance = None
    structure_level = _structure_level_for_entry(result)
    structure_atr = _structure_atr14(result)
    structure_ok = positive(structure_level) and positive(structure_atr)
    check("structure", structure_ok, "STRUCTURE_ATR_OR_LEVEL_UNAVAILABLE",
          structure_level=structure_level, structure_atr14=structure_atr)
    live_extension_atr = sign*(current_price-structure_level)/structure_atr if structure_ok and positive(current_price) else None
    min_extension = float(structure_cfg.get("pre_send_min_extension_atr", 0.35))
    max_extension = float(structure_cfg.get("pre_send_max_extension_atr", 1.25))
    check("live_extension_atr", None if live_extension_atr is None else
          math.isfinite(live_extension_atr) and min_extension-1e-9 <= live_extension_atr <= max_extension+1e-9,
          "LIVE_EXTENSION_ATR_OUT_OF_RANGE", live_extension_atr=live_extension_atr,
          min_extension_atr=min_extension,max_extension_atr=max_extension,
          structure_level=structure_level,atr14=structure_atr)
    last = result.technical.get("last_closed_1h") or {}
    last_close = last.get("close")
    close_time_ms = last.get("close_time_ms")
    check("last_closed_price", positive(last_close), "LAST_CLOSED_1H_CLOSE_UNAVAILABLE")
    check("last_closed_timestamp", type(close_time_ms) is int, "LAST_CLOSED_1H_TIMESTAMP_UNAVAILABLE")
    drift_r = sign*(current_price-last_close)/risk_distance if positive(current_price) and positive(last_close) and positive(risk_distance) else None
    min_drift = float(structure_cfg.get("pre_send_min_drift_r", -0.50))
    max_drift = float(structure_cfg.get("pre_send_max_drift_r", 0.40))
    long_a_quality = _scenario_code(result.scenario) == "LONG A" and structure_cfg.get("long_a_entry_quality_enabled", False)
    if long_a_quality:
        min_drift = float(structure_cfg.get("long_a_min_drift_r", 0.0))
    drift_reason = "DRIFT_UNAVAILABLE" if drift_r is None else "DRIFT_TOO_NEGATIVE" if drift_r < min_drift else "DRIFT_TOO_POSITIVE"
    check("drift_r", None if drift_r is None else math.isfinite(drift_r) and min_drift-1e-9 <= drift_r <= max_drift+1e-9,
          drift_reason,drift_r=drift_r,min_drift_r=min_drift,max_drift_r=max_drift)
    entry_delay_minutes = (price_observed_at_ms-close_time_ms)/60000.0 if type(price_observed_at_ms) is int and type(close_time_ms) is int else None
    max_delay = float(structure_cfg.get("long_a_max_entry_delay_minutes",15.0) if long_a_quality
                      else structure_cfg.get("pre_send_max_entry_delay_minutes",45.0))
    check("last_closed_bar_to_quote", None if entry_delay_minutes is None else -0.5 <= entry_delay_minutes <= max_delay,
          "ENTRY_DELAY_TIMESTAMP_UNAVAILABLE" if entry_delay_minutes is None else "ENTRY_DELAY_OUT_OF_RANGE",
          entry_delay_minutes=entry_delay_minutes,max_entry_delay_minutes=max_delay)
    trigger_lag = _trigger_to_entry_lag_bars(result)
    scenario_code = _scenario_code(result.scenario)
    fallback_lag = int(structure_cfg.get("pre_send_max_trigger_lag_bars", 1))
    if scenario_code in {"LONG B","LONG D"}:
        max_lag = int(structure_cfg.get("pre_send_max_hl_trigger_lag_bars",fallback_lag))
    elif scenario_code in {"LONG A","SHORT A","SHORT B","SHORT C"}:
        max_lag = int(structure_cfg.get("pre_send_max_retest_trigger_lag_bars",fallback_lag))
    else:
        max_lag = fallback_lag
    check("trigger_lag", None if trigger_lag is None else trigger_lag <= max_lag,
          "TRIGGER_LAG_OUT_OF_RANGE",trigger_to_entry_lag_bars=trigger_lag,max_trigger_lag_bars=max_lag)
    stop_ok, risk_pct, fee_r = _stop_distance_ok(result, settings, entry_price=current_price) if positive(current_price) else (False,None,None)
    check("stop_distance_and_fees", stop_ok if risk_pct is not None else None,
          "STOP_DISTANCE_OR_FEE_DRAG_VIOLATION",invalidation_distance_pct=risk_pct,
          round_trip_fee_r=fee_r,min_stop_distance_pct=float(structure_cfg.get("min_stop_distance_pct",0.0)))
    spread_bps = (ask-bid)/((ask+bid)/2)*10000 if positive(bid) and positive(ask) and ask>=bid else None
    # A same-market immediate entry/exit would pay the quoted spread once
    # when taker, plus assumed fees. This is a risk-budget diagnostic/gate,
    # not an extra spread subtraction from already executable bid/ask fills.
    spread_r = (ask-bid)/risk_distance if positive(risk_distance) and positive(bid) and positive(ask) else None
    combined_cost_r = fee_r + spread_r if fee_r is not None and spread_r is not None else None
    cost_cap = max(0.0,float(structure_cfg.get("max_round_trip_fee_r",0.0)))
    if quote is not None and cost_cap > 0:
        check("round_trip_cost_r", None if combined_cost_r is None else combined_cost_r <= cost_cap+1e-9,
              "ROUND_TRIP_COST_R_OUT_OF_RANGE",round_trip_cost_r=combined_cost_r,
              quoted_spread_r=spread_r,round_trip_fee_r=fee_r,max_round_trip_cost_r=cost_cap)
    confirmation_ms = _confirmation_time(result)
    trigger_delay = (price_observed_at_ms-confirmation_ms)/60000.0 if type(confirmation_ms) is int and type(price_observed_at_ms) is int and price_observed_at_ms>=confirmation_ms else None
    metrics.update(live_extension_atr=live_extension_atr,drift_r=drift_r,entry_delay_minutes=entry_delay_minutes,
                   trigger_confirmation_close_ms=confirmation_ms,trigger_close_to_quote_minutes=trigger_delay,
                   trigger_to_entry_lag_bars=trigger_lag,invalidation_distance_pct=risk_pct,
                   round_trip_fee_r=fee_r,quoted_spread_r=spread_r,round_trip_cost_r=combined_cost_r,
                   stop_distance_atr=risk_distance/structure_atr if positive(risk_distance) and structure_ok else None,
                   entry_momentum_valid=None if drift_r is None or entry_delay_minutes is None else
                     min_drift-1e-9<=drift_r<=max_drift+1e-9 and -0.5<=entry_delay_minutes<=max_delay,
                   entry_momentum_research_15m=None if drift_r is None or entry_delay_minutes is None else
                     0<=drift_r<=0.40 and 0<=entry_delay_minutes<=15)
    failures = [item for item in checks if item["status"]!="PASS"]
    primary = failures[0] if failures else {}
    market = row.market.to_dict()
    market.pop("raw",None)
    decision = {"decision_id":uuid.uuid4().hex,"attempted_at":attempt_at.isoformat(),
                "decision_status":"REJECT" if failures else "PASS",
                "symbol":result.symbol,"scenario":result.scenario,"scenario_code":scenario_code,"direction":direction,
                "strategy_version":VERSION,"config_hash":hashlib.sha256(json.dumps(getattr(settings,"p1",{}),sort_keys=True,default=str).encode()).hexdigest(),
                "source_poll_at":fetched_at.isoformat() if fetched_at is not None else None,
                "source_market":technical.get("source_row_at_decision") or market,
                "evaluated_market":market,"source_poll_hash":technical.get("source_poll_hash"),
                "flow_rank_certainty":row.flow_rank_certainty,
                "scenario_checks":[{"name":c.name,"passed":c.passed,"actual":c.actual,"rule":c.rule} for c in result.checks],
                "quality_flags":list(result.quality_flags),"binance_symbol":pair,
                "quote_event_ms":price_observed_at_ms,"best_bid":bid,"best_ask":ask,"executable_exit_quote":exit_quote,
                "price_source":price_source,"market_price":current_price,"spread_bps":spread_bps,
                "structure_level":structure_level,"structure_atr14":structure_atr,
                "invalidation_level":invalidation,"last_closed_1h":last,
                "guard_checks":checks,"guard_metrics":metrics}
    result.technical["pre_send_decision"]=Store._json_safe(decision)
    if failures:
        # Preserve the primary reason used by existing lifecycle/research
        # consumers, and every independently evaluated guard in this attempt.
        evidence={k:v for k,v in primary.items() if k not in {"name","status","reason"}}
        record={**decision,"rejected_at":attempt_at.isoformat(),"reason":primary["reason"],
                "market_price_at_ms":price_observed_at_ms,**evidence}
        result.technical.pop("pre_send_guard_metrics",None)
        result.technical["pre_send_guard_rejection"]=Store._json_safe(record)
        guard_log.warning("PRE_SEND_GUARD_REJECTED %s",json.dumps(Store._json_safe(record),ensure_ascii=False,sort_keys=True))
        return False

    # Fresh per-recipient check does not rewrite first accepted entry snapshot.
    snapshot_already_opened = isinstance(technical.get("signal_opened_at_ms"),int)
    result.technical["pre_send_delivery_market_price"]=float(current_price)
    result.technical["pre_send_delivery_market_price_at_ms"]=price_observed_at_ms
    result.technical["pre_send_delivery_market_price_source"]=price_source
    result.technical["pre_send_delivery_spread_bps"]=spread_bps
    if not snapshot_already_opened:
        result.technical["pre_send_market_price"]=float(current_price)
        result.technical["pre_send_market_price_source"]=price_source
        result.technical["pre_send_market_price_at_ms"]=price_observed_at_ms
        result.technical["pre_send_spread_bps"]=spread_bps
    result.technical.pop("pre_send_guard_rejection",None)
    result.technical["pre_send_guard_metrics"]=metrics
    return True


def _persist_decision_attempt(store, result, event_key, recipient_key, contract_type, *, reversal):
    decision=(result.technical or {}).get("pre_send_decision")
    if not isinstance(decision,dict):
        result.technical["decision_evidence_status"]="MISSING"
        return
    try:
        stored=store.record_decision_attempt({**decision,"event_key":event_key,
                    "recipient_key":recipient_key,"contract_type":str(contract_type).upper(),"is_reversal":reversal})
        result.technical["decision_evidence_status"]="PERSISTED" if stored else "DUPLICATE"
    except Exception:
        result.technical["decision_evidence_status"]="MISSING"
        log.exception("Decision audit write unavailable")


def _has_required_confirmation(result: ScenarioResult, row: EnrichedRow) -> bool:
    """Fail closed: P1 checks, a specific chart trigger and an invalidation level are mandatory."""
    if result.status not in {"CONFIRMED_SIGNAL", "CONFIRMED_SIGNAL_WITH_WARNING"}:
        return False
    if not result.complete or result.quality_flags:
        return False
    technical = result.technical or {}
    pair = str(technical.get("binance_symbol") or "").upper()
    if not pair.endswith("USDT") or not pair[:-4].isalnum():
        return False
    last = technical.get("last_closed_1h") or {}
    close = last.get("close")
    open_ms = last.get("open_time_ms")
    close_ms = last.get("close_time_ms")
    if not isinstance(close, (int, float)) or not math.isfinite(float(close)):
        return False
    if not isinstance(open_ms, int) or not isinstance(close_ms, int) or close_ms < open_ms:
        return False
    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    if close_ms > now_ms + 5_000 or now_ms - close_ms > 75 * 60_000:
        return False
    if close_ms - open_ms != 60 * 60_000 - 1:
        return False

    code = _scenario_code(result.scenario)
    gates = {
        "LONG A": ("trend_retest_long", "confirmed"),
        "LONG B": ("higher_low", "confirmed"),
        "LONG D": ("higher_low", "confirmed"),
        "SHORT A": ("trend_retest_short", "confirmed"),
        "SHORT B": ("trend_retest_short", "confirmed"),
        "SHORT C": ("bearish_structure_break", "confirmed"),
        "SHORT E": ("failed_breakout_rejection", "confirmed"),
    }
    gate = gates.get(code)
    if gate is None:  # LONG C has an undefined "significant short liquidation" threshold in P1.
        return False
    state = technical.get(gate[0]) or {}
    if state.get(gate[1]) is not True:
        return False
    if _confirmation_anchor(result) is None:
        return False
    if code == "LONG B" and technical.get("spot_sequence_ok") is not True:
        return False
    if code == "SHORT C" and (technical.get("trend_retest_short") or {}).get("confirmed") is not True:
        return False
    invalidation = scenario_invalidation(result.direction, result.scenario, technical)
    level = invalidation.get("level")
    if not isinstance(level, (int, float)) or isinstance(level, bool) or not math.isfinite(float(level)) or level <= 0:
        return False
    breached = close < level if result.direction.upper() == "LONG" else close > level
    if breached:
        return False

    # 4H context is descriptive only; requiring a 4H pivot here creates an
    # undocumented delivery veto on scenarios already confirmed on closed 1H data.
    return True


def _signal_entry_metadata(
    result: ScenarioResult, settings: Settings, *, fetched_at: datetime | None = None,
) -> dict[str, Any]:
    """Persist the signal's entry reference and frozen shadow fee assumptions."""
    technical = result.technical or {}
    last = technical.get("last_closed_1h") or {}
    close = last.get("close")
    close_time = last.get("close_time_ms")
    open_time = last.get("open_time_ms")
    opened_at_ms = technical.get("signal_opened_at_ms")
    if not isinstance(opened_at_ms, int) or isinstance(opened_at_ms, bool) or opened_at_ms <= 0:
        opened_at_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
        result.technical = dict(technical)
        result.technical["signal_opened_at_ms"] = opened_at_ms
    if fetched_at is not None and fetched_at.tzinfo is None:
        fetched_at = fetched_at.replace(tzinfo=timezone.utc)
    observed_price = technical.get("pre_send_market_price")
    observed_source = str(technical.get("pre_send_market_price_source") or "")
    use_binance_quote = (
        observed_source in {"BINANCE_BEST_ASK", "BINANCE_BEST_BID"}
        and isinstance(observed_price, (int, float))
        and not isinstance(observed_price, bool)
        and math.isfinite(float(observed_price)) and float(observed_price) > 0
    )
    entry_reference = float(observed_price) if use_binance_quote else (
        float(close) if isinstance(close, (int, float)) and math.isfinite(float(close)) and close > 0 else None
    )
    quote_time_ms = technical.get("pre_send_market_price_at_ms")
    entry_reference_time_ms = int(quote_time_ms) if use_binance_quote and isinstance(quote_time_ms, int) else (
        int(close_time) if isinstance(close_time, int) else None
    )
    entry_reference_type = (
        f"BINANCE_USDM_{'BEST_ASK' if observed_source == 'BINANCE_BEST_ASK' else 'BEST_BID'}_QUOTE_AT_SIGNAL"
        if use_binance_quote else "BINANCE_FUTURES_LAST_CLOSED_1H_CLOSE"
    )
    metadata: dict[str, Any] = {
        "entry_reference": entry_reference,
        "entry_reference_time_ms": entry_reference_time_ms,
        "entry_reference_type": entry_reference_type,
        "signal_opened_at_ms": int(opened_at_ms),
        "pre_send_market_price": float(observed_price) if isinstance(observed_price, (int, float)) and math.isfinite(float(observed_price)) and observed_price > 0 else None,
        "pre_send_market_price_at_ms": (
            int(technical["pre_send_market_price_at_ms"])
            if isinstance(technical.get("pre_send_market_price_at_ms"), int)
            else int(fetched_at.timestamp() * 1000) if fetched_at is not None else None
        ),
        "pre_send_market_price_source": str(technical.get("pre_send_market_price_source") or "COINALYZE_SCRAPE_SNAPSHOT") if observed_price is not None else None,
        "pre_send_spread_bps": technical.get("pre_send_spread_bps"),
        "entry_reference_1h_open_time_ms": int(open_time) if isinstance(open_time, int) else None,
        "strategy_version": VERSION,
    }
    metadata.update({
        "shadow_maker_fee_bps": float(settings.maker_fee_bps),
        "shadow_taker_fee_bps": float(settings.taker_fee_bps),
        "shadow_entry_execution_type": str(settings.shadow_entry_execution_type).upper(),
        "shadow_exit_execution_type": str(settings.shadow_exit_execution_type).upper(),
        "shadow_notional_usd": float(settings.shadow_notional_usd),
    })
    return metadata


def _signal_open_telemetry(
    result: ScenarioResult, settings: Settings, *, fetched_at: datetime | None = None,
    active_sibling_count: int | None = None, sibling_scenarios: list[str] | None = None,
    same_scan_sibling_candidate_count: int | None = None,
) -> dict[str, Any]:
    """Compute non-breaking execution telemetry persisted only on SIGNAL_OPENED."""
    technical = result.technical or {}
    last = technical.get("last_closed_1h") or {}
    close = last.get("close")
    entry_reference = technical.get("pre_send_market_price")
    if not isinstance(entry_reference, (int, float)) or not math.isfinite(float(entry_reference)) or float(entry_reference) <= 0:
        entry_reference = close
    close_time = last.get("close_time_ms")
    invalidation = scenario_invalidation(result.direction, result.scenario, technical)
    level = invalidation.get("level")
    entry_bps, exit_bps, _, _ = _resolve_shadow_fee_inputs(
        maker_fee_bps=float(settings.maker_fee_bps),
        taker_fee_bps=float(settings.taker_fee_bps),
        entry_execution_type=str(settings.shadow_entry_execution_type),
        exit_execution_type=str(settings.shadow_exit_execution_type),
    )
    rt_fee_bps = entry_bps + exit_bps
    telemetry: dict[str, Any] = {
        "round_trip_fee_bps_assumed": rt_fee_bps,
        "market_dynamics": technical.get("market_dynamics"),
    }
    if (
        isinstance(entry_reference, (int, float)) and math.isfinite(float(entry_reference)) and float(entry_reference) > 0
        and isinstance(level, (int, float)) and math.isfinite(float(level)) and float(level) > 0
    ):
        risk_pct = abs(float(entry_reference) - float(level)) / float(entry_reference) * 100.0
        telemetry["invalidation_distance_pct"] = risk_pct
        if risk_pct > 0:
            telemetry["round_trip_fee_r_assumed"] = (rt_fee_bps / 10_000.0) / (risk_pct / 100.0)
    # The following values freeze the same structure/execution measurements
    # already enforced by the pre-send guard; they are retained for outcome audit.
    code = _scenario_code(result.scenario)
    structure_keys = {
        "LONG A": ("trend_retest_long", "retest_open_time_ms", "pivot_open_time_ms"),
        "SHORT A": ("trend_retest_short", "retest_open_time_ms", "pivot_open_time_ms"),
        "SHORT B": ("trend_retest_short", "retest_open_time_ms", "pivot_open_time_ms"),
        "SHORT C": ("trend_retest_short", "retest_open_time_ms", "pivot_open_time_ms"),
        "LONG B": ("higher_low", "latest_open_time_ms", "latest_open_time_ms"),
        "LONG D": ("higher_low", "latest_open_time_ms", "latest_open_time_ms"),
        "SHORT D": ("weak_bounce_rejection", "rejection_open_time_ms", "rejection_open_time_ms"),
        "SHORT E": ("failed_breakout_rejection", "failure_open_time_ms", "failure_open_time_ms"),
    }
    structure_key = structure_keys.get(code)
    structure = (technical.get(structure_key[0]) or {}) if structure_key else {}
    structure_atr = _structure_atr14(result)
    structure_level = _structure_level_for_entry(result)
    pre_send_structure_price = technical.get("pre_send_market_price")
    if (
        isinstance(structure_atr, (int, float)) and not isinstance(structure_atr, bool)
        and math.isfinite(float(structure_atr)) and float(structure_atr) > 0
        and isinstance(structure_level, (int, float)) and not isinstance(structure_level, bool)
        and math.isfinite(float(structure_level)) and float(structure_level) > 0
        and isinstance(pre_send_structure_price, (int, float)) and not isinstance(pre_send_structure_price, bool)
        and math.isfinite(float(pre_send_structure_price)) and float(pre_send_structure_price) > 0
    ):
        extension_distance = (float(pre_send_structure_price) - float(structure_level))
        if str(result.direction).upper() == "SHORT":
            extension_distance = -extension_distance
        telemetry["extension_atr_at_sent"] = extension_distance / float(structure_atr)
    anchor_field = structure_key[1] if structure_key else None
    structure_anchor_ms = structure.get(anchor_field) if anchor_field else None
    confirm_ms = _confirmation_time(result)
    quote_ms=technical.get("pre_send_market_price_at_ms")
    sent_ms=technical.get("send_attempt_at_ms")
    if type(confirm_ms) is int:
        telemetry["structure_confirmation_close_ms"]=confirm_ms
        if type(quote_ms) is int and quote_ms>=confirm_ms:
            telemetry["structure_age_minutes_at_quote"]=(quote_ms-confirm_ms)/60000.0
        if type(sent_ms) is int and sent_ms>=confirm_ms:
            telemetry["structure_age_minutes_at_sent"]=(sent_ms-confirm_ms)/60000.0
        telemetry["structure_age_anchor"]="confirmation_close"
    if type(structure_anchor_ms) is int:
        telemetry["structure_identity_anchor_ms"]=structure_anchor_ms
    telemetry["send_attempt_at_ms"]=sent_ms
    decision=technical.get("pre_send_decision") or {}
    telemetry["decision_id"]=decision.get("decision_id")
    telemetry["decision_evidence_status"]=technical.get("decision_evidence_status","MISSING")
    telemetry["source_poll_hash"]=decision.get("source_poll_hash")
    telemetry["source_poll_at"]=decision.get("source_poll_at")
    # The original entry reference is intentionally immutable across recipients.
    # Record the actual delivery quote and exact payload independently so that
    # a later recipient/retry cannot be misreported as using the original book.
    for source_key, output_key in (
        ("pre_send_delivery_market_price", "delivery_market_price_at_post"),
        ("pre_send_delivery_market_price_at_ms", "delivery_quote_event_ms"),
        ("pre_send_delivery_market_price_source", "delivery_quote_source"),
        ("pre_send_delivery_spread_bps", "delivery_spread_bps"),
    ):
        if source_key in technical:
            telemetry[output_key] = technical[source_key]
    for key in ("best_bid", "best_ask", "executable_exit_quote", "transport_message_sha256"):
        if key in decision:
            telemetry[f"delivery_{key}"] = decision[key]
    if isinstance(technical.get("delivery_post_attempts"), list):
        telemetry["delivery_post_attempts"] = list(technical["delivery_post_attempts"])

    # Signed movement from the last closed 1H close to the executable pre-send
    # quote, normalized by the current invalidation distance. Positive means
    # movement in the signal direction. This is not a fill-price estimate.
    pre_send_quote = technical.get("pre_send_market_price")
    if (
        isinstance(close, (int, float)) and not isinstance(close, bool) and math.isfinite(float(close)) and float(close) > 0
        and isinstance(pre_send_quote, (int, float)) and not isinstance(pre_send_quote, bool) and math.isfinite(float(pre_send_quote)) and float(pre_send_quote) > 0
        and isinstance(level, (int, float)) and not isinstance(level, bool) and math.isfinite(float(level)) and float(level) > 0
    ):
        risk_distance = abs(float(pre_send_quote) - float(level))
        if risk_distance > 0:
            direction_sign = 1.0 if str(result.direction).upper() == "LONG" else -1.0
            telemetry["drift_r_at_sent"] = direction_sign * (float(pre_send_quote) - float(close)) / risk_distance
            telemetry["drift_r_reference"] = "pre_send_market_price_vs_last_closed_1h_close_over_invalidation_distance"
            telemetry["drift_r_price_source"] = technical.get("pre_send_market_price_source") or "UNSPECIFIED"

    market = technical.get("market_context") if isinstance(technical.get("market_context"), dict) else {}
    futures_flow = market.get("futures_flow_1h")
    spot_flow = market.get("spot_flow_1h")
    futures_window = market.get("futures_flow_last_closed_1h_open_time_ms")
    spot_window = market.get("spot_flow_window_open_time_ms")
    if (
        isinstance(futures_flow, (int, float)) and not isinstance(futures_flow, bool)
        and isinstance(spot_flow, (int, float)) and not isinstance(spot_flow, bool)
        and math.isfinite(float(futures_flow)) and math.isfinite(float(spot_flow))
        and isinstance(futures_window, int) and futures_window == spot_window
    ):
        telemetry["spot_vs_futures_flow_conflict_1h"] = bool(float(futures_flow) * float(spot_flow) < 0)
        telemetry["spot_vs_futures_flow_conflict_window_open_time_ms"] = market.get("spot_flow_window_open_time_ms")
    spot_status = str(market.get("spot_status") or "UNKNOWN").upper()
    spot_flow_status = str(market.get("spot_flow_status") or "UNKNOWN").upper()
    telemetry["spot_unavailable_at_sent"] = (
        None if spot_status == "UNKNOWN" else spot_status in {"SPOT_UNAVAILABLE", "NO_DATA", "ERROR"}
    )
    telemetry["spot_flow_incomplete_at_sent"] = (
        None if spot_flow_status in {"UNKNOWN", "NOT_CHECKED"} else spot_flow_status != "AVAILABLE"
    )
    oi_latest_usd = market.get("oi_latest_usd")
    try:
        oi_latest_usd_value = float(oi_latest_usd) if oi_latest_usd is not None else math.nan
    except (TypeError, ValueError, OverflowError):
        oi_latest_usd_value = math.nan
    if not isinstance(oi_latest_usd, bool) and math.isfinite(oi_latest_usd_value):
        telemetry["oi_latest_usd_at_sent"] = oi_latest_usd_value
        telemetry["oi_notional_below_30m_usd_at_sent"] = (
            oi_latest_usd_value < 30_000_000.0
            if str(market.get("oi_history_status") or "UNKNOWN").upper() == "AVAILABLE" else None
        )
    telemetry["oi_history_status_at_sent"] = market.get("oi_history_status")
    telemetry["spot_status_at_sent"] = market.get("spot_status")
    telemetry["spot_flow_status_at_sent"] = market.get("spot_flow_status")
    telemetry["futures_flow_status_at_sent"] = market.get("futures_flow_status")

    telemetry["funding_status_at_sent"] = market.get("funding_status")
    telemetry["funding_observation_count_at_sent"] = market.get("funding_observation_count")
    funding_rows = market.get("funding_events")
    if isinstance(funding_rows, list):
        # Preserve raw settlement observations; do not infer a payment unless
        # a separately modeled position is known to have been open at settlement.
        telemetry["funding_events_at_sent"] = [
            {
                "funding_time_ms": item.get("fundingTime"),
                "funding_rate": item.get("fundingRate"),
                "mark_price": item.get("markPrice"),
                "rate_type": item.get("rateType"),
            }
            for item in funding_rows[-6:] if isinstance(item, dict)
        ]

    if active_sibling_count is not None:
        telemetry["active_same_symbol_direction_sibling_count_at_sent"] = max(0, int(active_sibling_count))
    if sibling_scenarios is not None:
        telemetry["same_direction_sibling_scenarios_at_sent"] = sorted({str(x) for x in sibling_scenarios if str(x)})
    if same_scan_sibling_candidate_count is not None:
        telemetry["same_scan_sibling_candidate_count_at_sent"] = max(0, int(same_scan_sibling_candidate_count))

    anchor = _confirmation_anchor(result)
    if anchor is not None:
        telemetry["trigger_anchor_ms"] = anchor
        lag_bars = _trigger_to_entry_lag_bars(result)
        if lag_bars is not None:
            telemetry["trigger_to_entry_lag_bars"] = lag_bars
    quote_time_ms = technical.get("pre_send_market_price_at_ms")
    if isinstance(quote_time_ms, int) and not isinstance(quote_time_ms, bool) and isinstance(close_time, int):
        telemetry["entry_delay_minutes"] = (quote_time_ms - close_time) / 60_000.0
    elif fetched_at is not None and isinstance(close_time, int):
        ref = fetched_at if fetched_at.tzinfo else fetched_at.replace(tzinfo=timezone.utc)
        telemetry["entry_delay_minutes"] = (ref.astimezone(timezone.utc).timestamp() * 1000.0 - close_time) / 60_000.0
    guard_metrics = technical.get("pre_send_guard_metrics")
    if isinstance(guard_metrics, dict):
        telemetry["pre_send_guard_metrics_at_sent"] = dict(guard_metrics)
    spread = technical.get("pre_send_spread_bps")
    if isinstance(spread, (int, float)) and math.isfinite(float(spread)):
        telemetry["pre_send_spread_bps"] = float(spread)
    orderbook = technical.get("orderbook")
    if isinstance(orderbook, dict) and not orderbook.get("error"):
        for src_key, dst_key in (
            ("spread_bps", "spread_bps_at_open"),
            ("best_bid", "best_bid_at_open"),
            ("best_ask", "best_ask_at_open"),
        ):
            val = orderbook.get(src_key)
            if isinstance(val, (int, float)) and math.isfinite(float(val)):
                telemetry[dst_key] = float(val)
    return telemetry


def _persisted_signal_entry_metadata(record: dict[str, Any]) -> dict[str, Any]:
    """Copy the original signal snapshot during lifecycle recovery; never recompute fees."""
    fields = (
        "shadow_maker_fee_bps", "shadow_taker_fee_bps",
        "shadow_entry_execution_type", "shadow_exit_execution_type", "shadow_notional_usd",
        "signal_opened_at_ms", "pre_send_market_price", "pre_send_market_price_at_ms",
        "pre_send_market_price_source",
    )
    persisted = {field: record[field] for field in fields if record.get(field) is not None}
    telemetry = record.get("signal_telemetry")
    if isinstance(telemetry, dict):
        persisted["signal_telemetry"] = dict(telemetry)
    return persisted


def _notification_group(result: ScenarioResult) -> str:
    return f"{result.symbol}|{result.scenario}"


def _notification_identity(result: ScenarioResult) -> tuple[str, str, str, float] | None:
    technical = result.technical or {}
    pair = str(technical.get("binance_symbol") or "").upper()
    anchor = _confirmation_anchor(result)
    if not pair.endswith("USDT") or anchor is None:
        return None
    invalidation = scenario_invalidation(result.direction, result.scenario, technical)
    level = invalidation.get("level")
    if not isinstance(level, (int, float)) or not math.isfinite(float(level)) or float(level) <= 0:
        return None
    group = _notification_group(result)
    event_key = f"{group}|{anchor}"
    fingerprint = hashlib.sha256(event_key.encode("utf-8")).hexdigest()[:20]
    return group, event_key, fingerprint, float(level)


def _event_group_parts(event_group: str) -> tuple[str, str, str]:
    parts = str(event_group or "").split("|", 1)
    symbol = parts[0] if parts else ""
    scenario = parts[1] if len(parts) > 1 else ""
    code = _scenario_code(scenario)
    direction = "LONG" if code.startswith("LONG") else "SHORT" if code.startswith("SHORT") else ""
    return symbol, scenario, direction


def _usable_hour(last):
    if not isinstance(last, dict):
        return False
    start, end, price = last.get("open_time_ms"), last.get("close_time_ms"), last.get("close")
    now = int(datetime.now(timezone.utc).timestamp() * 1000)
    return (type(start) is int and type(end) is int and end-start == 3_599_999
            and -5000 <= now-end <= 75 * 60_000
            and type(price) in (int, float) and math.isfinite(price) and price > 0)


def _first_invalidation_open(
    last_closed_1h: dict[str, Any], active: dict[str, Any],
    candles_1h: list[Candle] | None = None,
) -> int | None:
    """Find the earliest verified post-signal 1H close crossing the level."""
    level = active.get("invalidation_level")
    direction = str(active.get("direction") or "").upper()
    if (type(level) not in (int, float) or not math.isfinite(level)
            or level <= 0 or direction not in {"LONG", "SHORT"}
            or not _usable_hour(last_closed_1h)):
        return None
    opened = active.get("signal_opened_at_ms")
    anchor = active.get("entry_reference_1h_open_time_ms")
    last_open = last_closed_1h["open_time_ms"]
    last_close_ms = last_closed_1h["close_time_ms"]
    if isinstance(opened, int) and last_close_ms <= opened:
        return None
    def crossed(close):
        return close < level if direction == "LONG" else close > level

    if isinstance(anchor, int) and candles_1h:
        for candle in sorted(candles_1h, key=lambda x: x.open_time_ms):
            if isinstance(opened, int) and candle.close_time_ms <= opened:
                continue
            if candle.close_time_ms > last_close_ms or candle.open_time_ms <= anchor:
                continue
            if candle.close_time_ms - candle.open_time_ms != 3_599_999:
                continue
            if type(candle.close) not in (int, float) or not math.isfinite(candle.close) or candle.close <= 0:
                continue
            if crossed(candle.close):
                return candle.open_time_ms
    return last_open if crossed(last_closed_1h["close"]) else None


def _event_invalidated(
    last_closed_1h: dict[str, Any], active: dict[str, Any],
    candles_1h: list[Candle] | None = None,
) -> tuple[bool, float | None, float | None]:
    level = active.get("invalidation_level")
    direction = str(active.get("direction") or "").upper()
    close = last_closed_1h.get("close")
    if type(level) not in (int, float) or not math.isfinite(level) or level <= 0:
        return False, None, float(close) if type(close) in (int,float) else None
    if direction not in {"LONG", "SHORT"} or not _usable_hour(last_closed_1h):
        return False, float(level), None
    breach_open = _first_invalidation_open(last_closed_1h, active, candles_1h)
    if breach_open is not None:
        breach = next((c for c in (candles_1h or []) if c.open_time_ms == breach_open), None)
        return True, float(level), float(breach.close if breach is not None else close)
    return False, float(level), float(close)



def _send_one(
    telegram: TelegramClient, message: str | None, chat_id: str,
    *, prepare: Callable[[str, int], PreparedTelegramMessage] | None = None,
) -> dict[str, Any]:
    if prepare is None:
        delivery = telegram.send(message, chat_ids=[chat_id])
    else:
        prepared_sender = getattr(telegram, "send_prepared", None)
        if callable(prepared_sender):
            delivery = prepared_sender(prepare, chat_ids=[chat_id])
        else:
            # Backward compatibility for single-send offline/test doubles.
            # The concrete production TelegramClient always has send_prepared
            # and owns pacing/retry. Never use a pre-rendered entry message.
            prepared = prepare(str(chat_id), 1)
            reason = prepared.reason if prepared.text is None else (
                prepared.validate() if prepared.validate is not None else None
            )
            if prepared.text is None or reason is not None:
                return {
                    "chat_id": chat_id, "sent": False, "delivery_unknown": False,
                    "permanent_failure": False, "suppressed": True,
                    "reason": reason or "PRE_SEND_PRICE_GUARD",
                    "processing_error": prepared.processing_error, "post_attempts": [],
                }
            post_started = int(datetime.now(timezone.utc).timestamp() * 1000)
            delivery = telegram.send(prepared.text, chat_ids=[chat_id])
            if delivery:
                delivery[0] = {
                    **delivery[0],
                    "post_attempts": [{
                        "attempt": 1, "post_started_at_ms": post_started,
                        "payload_sha256": hashlib.sha256(prepared.text.encode("utf-8")).hexdigest(),
                        "decision_id": prepared.decision_id,
                        "outcome": (
                            "SENT" if delivery[0].get("sent") else
                            "DELIVERY_UNKNOWN" if delivery[0].get("delivery_unknown") else "REJECTED"
                        ),
                    }],
                }
    return delivery[0] if delivery else {
        "chat_id": chat_id, "sent": False, "delivery_unknown": True,
        "error": "No delivery response; POST outcome unknown",
    }


def _record_guard_rejection(
    store: Store, result: ScenarioResult, event_key: str, recipient_key: str,
    contract_type: str, *, reversal: bool,
) -> None:
    rejection = (result.technical or {}).get("pre_send_guard_rejection") or {}
    last_closed = (result.technical or {}).get("last_closed_1h") or {}
    try:
        store.record_pre_send_rejection({
            **dict(rejection),
            "contract_type": str(contract_type).upper(),
            "event_key": event_key,
            "recipient_key": recipient_key,
            "is_reversal": reversal,
            "decision_evidence_status": result.technical.get("decision_evidence_status"),
            "last_closed_1h_open_time_ms": last_closed.get("open_time_ms"),
        })
    except Exception as exc:
        log.warning("Could not persist pre-send rejection for %s: %s", result.symbol, exc)


def _p1_unresolved_pair(history, store, recipient, symbol, contract):
    """Block other fingerprints while a previous potentially delivered claim lacks lifecycle evidence."""
    recipient_hash = recipient.removeprefix("hmac-sha256:")
    local = set()
    for row in store._current_notification_records():
        if row.get("recipient_key") != recipient or str(row.get("contract_type") or "").upper() != contract:
            continue
        if row.get("delivery_status") not in {"SENT", "UNKNOWN"}:
            continue
        keys = [str(row.get("event_key") or "")]
        if row.get("event_state") == "CANCELLED":
            keys += [f"CANCEL|{key}" for key in row.get("related_event_keys") or []]
        local.update(hashlib.sha256(f"{contract}|{key}".encode()).hexdigest() for key in keys if key)
    claims = {}
    terminals = {}
    for row in history.iter_deliveries():
        if row.get("status") == "PREPARED":
            intent = row.get("intent") or {}
            if (row.get("recipient_hash") == recipient_hash and row.get("symbol") == str(symbol).upper()
                    and str(row.get("state") or "").startswith("P1_") and intent.get("contract_type") == contract):
                claims[row["delivery_id"]] = intent.get("event_key_sha256")
        else:
            terminals[row["delivery_id"]] = row.get("status")
    return [did for did,base in claims.items() if terminals.get(did) != "REJECT" and base not in local]


class _P1Intent:
    """Durable claim for one P1 recipient/event; no execution is inferred."""

    def __init__(self, store, settings, recipient_key, symbol, direction, state, contract_type, event_key):
        from .history import ResearchHistory
        self.history = ResearchHistory(store.data_dir)
        self.store = store
        self.settings = settings
        self.recipient = recipient_key
        self.symbol = symbol
        self.direction = str(direction).upper()
        self.state = state
        self.contract = str(contract_type).upper()
        self.base = hashlib.sha256(f"{self.contract}|{event_key}".encode()).hexdigest()
        self.claimed = None
        self.remote_ready = False

    def claim(self, message, decision):
        if self.claimed is not None:
            return None if self.remote_ready else "P1_PREPARE_UNCONFIRMED"
        from .history import delivery_identity
        try:
            unresolved = _p1_unresolved_pair(self.history,self.store,self.recipient,self.symbol,self.contract)
        except Exception:
            log.exception("P1 pair claims unavailable; refusing POST")
            return "P1_PREPARE_UNCONFIRMED"
        if unresolved:
            log.warning("P1_PRIOR_CLAIM_MANUAL_REVIEW symbol=%s contract=%s action=%s claims=%s", self.symbol,self.contract,self.state,",".join(unresolved))
            return "P1_PRIOR_CLAIM_MANUAL_REVIEW"
        for generation in range(3):
            episode = self.base if generation == 0 else hashlib.sha256(f"{self.base}|{generation}".encode()).hexdigest()
            did = delivery_identity(self.recipient, self.symbol, self.direction, self.state, episode)
            prior = self.history.delivery_record(did)
            if prior is not None:
                if prior.get("status") == "REJECT" and prior.get("reason") == "P1_RETRYABLE_NOT_DELIVERED":
                    continue
                log.warning("P1_PRIOR_CLAIM_MANUAL_REVIEW symbol=%s contract=%s action=%s claim=%s status=%s", self.symbol,self.contract,self.state,did,prior.get("status"))
                return "P1_PRIOR_CLAIM_MANUAL_REVIEW"
            intent = {"event_key_sha256":self.base, "contract_type":self.contract,
                      "generation": generation, "action":self.state, "decision_id":decision["decision_id"],
                      "message_sha256":hashlib.sha256(message.encode("utf-8")).hexdigest()}
            poll_hash = decision.get("source_poll_hash")
            if isinstance(poll_hash,str) and len(poll_hash)==64 and all(c in "0123456789abcdef" for c in poll_hash):
                intent["source_poll_hash"] = poll_hash
            if self.state != "P1_CANCEL":
                intent["quote_event_ms"] = decision.get("quote_event_ms")
                intent["entry_reference"] = decision.get("market_price")
            try:
                self.claimed = self.history.prepare_delivery(self.recipient,self.symbol,self.direction,self.state,episode,
                    prepared_at=datetime.now(timezone.utc),clock_id=None,intent=intent)
            except Exception:
                log.exception("P1 local reservation failed; refusing POST")
                return "P1_PREPARE_UNCONFIRMED"
            if self.claimed is None:
                return "P1_PRIOR_CLAIM_MANUAL_REVIEW"
            if getattr(self.settings,"research_git_durability",False):
                from .research_git import persist_prepared
                try:
                    self.remote_ready = bool(persist_prepared(self.history,self.claimed))
                except Exception:
                    log.exception("P1 remote reservation failed; refusing POST")
                if not self.remote_ready:
                    return "P1_PREPARE_UNCONFIRMED"
            else:
                self.remote_ready = True
            return None
        return "P1_RETRY_GENERATIONS_EXHAUSTED"

    def finish(self, delivery):
        if self.claimed is None or not self.remote_ready:
            return
        posts = delivery.get("post_attempts") or []
        safe_posts = [{k:v for k,v in row.items() if k != "decision_id"} for row in posts if isinstance(row,dict)]
        if delivery.get("sent") is True:
            status, reason = "SENT", "TELEGRAM_ACCEPTED"
        elif delivery.get("delivery_unknown"):
            status, reason = "UNKNOWN", "TELEGRAM_DELIVERY_UNKNOWN"
        else:
            status = "REJECT"
            # Only explicit transport rejections certify non-delivery.
            safe = all(row.get("outcome") in {"RATE_LIMIT_NOT_DELIVERED","CONNECT_TIMEOUT_NOT_DELIVERED"} for row in posts)
            reason = "P1_RETRYABLE_NOT_DELIVERED" if safe and not delivery.get("permanent_failure") else "P1_REJECTED_NO_RETRY"
        try:
            self.history.finish_delivery(self.claimed,status,completed_at=datetime.now(timezone.utc),reason=reason,
                evidence={"post_attempts":safe_posts})
        except Exception:
            log.exception("P1 terminal reservation record failed; manual review required: %s", self.claimed)


def _p1_claim_rejection(reason):
    return PreparedTelegramMessage(None,reason=reason,processing_error=False)


def _p1_manual_review_reason(reason: Any) -> bool:
    return isinstance(reason, str) and reason in {
        "P1_PRIOR_CLAIM_MANUAL_REVIEW", "P1_PREPARE_UNCONFIRMED",
        "P1_RETRY_GENERATIONS_EXHAUSTED",
    }


def _manual_review_notification_count(outcomes: list[dict[str, Any]]) -> int:
    return sum(
        1 for outcome in outcomes
        if outcome.get("manual_review_required") is True
        or _p1_manual_review_reason(outcome.get("reason"))
    )


def _guarded_cancellation(telegram,chat_id,message,settings,store,active,recipient_key,contract_type,*,live):
    if not live:
        return _send_one(telegram,message,chat_id)
    symbol = str(active.get("event_group") or "").split("|",1)[0]
    intent = _P1Intent(store,settings,recipient_key,symbol,str(active["direction"]),"P1_CANCEL",contract_type,
                       f"CANCEL|{active['event_key']}")
    decision = {"decision_id":uuid.uuid4().hex}
    def prepare(_chat,_attempt):
        reason = intent.claim(message,decision)
        if reason:
            return _p1_claim_rejection(reason)
        return PreparedTelegramMessage(message,decision_id=decision["decision_id"])
    delivery = _send_one(telegram,None,chat_id,prepare=prepare)
    intent.finish(delivery)
    return delivery


def _guarded_delivery(
    telegram: TelegramClient, chat_id: str, result: ScenarioResult, row: EnrichedRow,
    settings: Settings, store: Store, event_key: str, recipient_key: str,
    contract_type: str, *, reversal: bool,
    binance_client: BinanceClient | None, fetched_at: datetime | None,
    message_builder: Callable[[], str], intent_event_key: str | None = None,
) -> dict[str, Any]:
    """Run quote and full entry guard *after* Telegram pacing, for each POST."""

    live = binance_client is not None or fetched_at is not None
    intent = _P1Intent(store,settings,recipient_key,result.symbol,result.direction,
        "P1_REVERSAL" if reversal else "P1_ENTRY",contract_type,intent_event_key or event_key) if live else None

    def prepare(_chat_id: str, attempt: int) -> PreparedTelegramMessage:
        guard_passed = _pre_send_price_guard(
            result, row, settings, binance_client=binance_client, fetched_at=fetched_at,
        )
        decision = (result.technical or {}).get("pre_send_decision")
        if isinstance(decision, dict):
            decision["transport_attempt_number"] = attempt
            decision["transport_preflight_status"] = "PASSED" if guard_passed else "REJECTED"
        if not guard_passed:
            _persist_decision_attempt(store, result, event_key, recipient_key, contract_type, reversal=reversal)
            _record_guard_rejection(store, result, event_key, recipient_key, contract_type, reversal=reversal)
            return PreparedTelegramMessage(None, reason="PRE_SEND_PRICE_GUARD")

        try:
            message = message_builder()
        except (TypeError, ValueError):
            if isinstance(decision, dict):
                decision["transport_preflight_status"] = "FORMAT_REJECTED"
            _persist_decision_attempt(store, result, event_key, recipient_key, contract_type, reversal=reversal)
            log.exception("Cannot format confirmed signal %s %s", result.symbol, result.scenario)
            return PreparedTelegramMessage(None, reason="MESSAGE_FORMAT_ERROR", processing_error=True)

        if isinstance(decision, dict):
            decision["transport_message_sha256"] = hashlib.sha256(message.encode("utf-8")).hexdigest()
            decision["transport_message_text"] = message
            decision["transport_prepared_at_ms"] = int(datetime.now(timezone.utc).timestamp() * 1000)
        _persist_decision_attempt(store, result, event_key, recipient_key, contract_type, reversal=reversal)
        if live and result.technical.get("decision_evidence_status") != "PERSISTED":
            # Never initiate a live request without an auditable quote and
            # exact prepared body. Offline fixtures may omit audit storage.
            return PreparedTelegramMessage(None, reason="DECISION_EVIDENCE_UNAVAILABLE", processing_error=True)
        if intent is not None:
            reason = intent.claim(message,decision)
            if reason:
                return _p1_claim_rejection(reason)

        def validate() -> str | None:
            if not live:
                return None
            now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
            technical = result.technical or {}
            quote_ms = technical.get("pre_send_delivery_market_price_at_ms")
            reason = None
            if type(quote_ms) is not int or not (-5000 <= now_ms - quote_ms <= 30000):
                reason = "STALE_BINANCE_QUOTE_AT_POST"
            cfg = (getattr(settings, "p1", None) or {}).get("structure", {})
            if reason is None and fetched_at is not None:
                source_ms = technical.get("coinalyze_sample_started_at_ms")
                if type(source_ms) is not int:
                    source_ms = int(fetched_at.timestamp() * 1000)
                max_age = float(cfg.get("max_source_observation_age_seconds", 300.0))
                if not (-5 <= (now_ms - source_ms) / 1000.0 <= max_age):
                    reason = "STALE_COINALYZE_OBSERVATION_AT_POST"
            if reason is None:
                last_close_ms = (technical.get("last_closed_1h") or {}).get("close_time_ms")
                long_a_quality = _scenario_code(result.scenario) == "LONG A" and cfg.get(
                    "long_a_entry_quality_enabled", False
                )
                max_delay = float(cfg.get("long_a_max_entry_delay_minutes", 15.0) if long_a_quality
                                  else cfg.get("pre_send_max_entry_delay_minutes", 45.0))
                if type(last_close_ms) is not int or not (
                    -0.5 <= (now_ms - last_close_ms) / 60_000.0 <= max_delay
                ):
                    reason = "ENTRY_DELAY_OUT_OF_RANGE_AT_POST"
            if reason is None:
                return None

            # Disk I/O/payload formatting may have consumed the freshness
            # budget after the guard. Record a distinct failed final check;
            # never mutate the immutable evidence of an earlier POST.
            rejected_at = datetime.now(timezone.utc).isoformat()
            original = (technical.get("pre_send_decision") or {})
            rejection = {
                **original, "decision_id": uuid.uuid4().hex,
                "parent_decision_id": original.get("decision_id"),
                "attempted_at": rejected_at, "rejected_at": rejected_at,
                "decision_status": "REJECT", "reason": reason,
                "market_price_at_ms": quote_ms,
                "transport_preflight_status": "SUPPRESSED_BEFORE_POST",
                "guard_checks": list(original.get("guard_checks") or []) + [{
                    "name": "final_post_freshness", "status": "FAIL", "reason": reason,
                    "checked_at_ms": now_ms, "quote_event_ms": quote_ms,
                }],
            }
            result.technical["pre_send_decision"] = Store._json_safe(rejection)
            result.technical["pre_send_guard_rejection"] = Store._json_safe(rejection)
            result.technical.pop("pre_send_guard_metrics", None)
            guard_log.warning("PRE_SEND_GUARD_REJECTED %s", json.dumps(
                Store._json_safe(rejection), ensure_ascii=False, sort_keys=True
            ))
            _persist_decision_attempt(store, result, event_key, recipient_key, contract_type, reversal=reversal)
            _record_guard_rejection(store, result, event_key, recipient_key, contract_type, reversal=reversal)
            return "PRE_SEND_PRICE_GUARD"

        return PreparedTelegramMessage(
            message, validate=validate,
            decision_id=decision.get("decision_id") if isinstance(decision, dict) else None,
        )

    delivery = _send_one(telegram, None, chat_id, prepare=prepare)
    if intent is not None:
        intent.finish(delivery)
    posts = delivery.get("post_attempts")
    result.technical["delivery_post_attempts"] = list(posts) if isinstance(posts, list) else []
    if posts:
        result.technical["send_attempt_at_ms"] = posts[-1]["post_started_at_ms"]
    else:
        result.technical.pop("send_attempt_at_ms", None)
    return delivery


def _record_permanent_delivery_failure(
    store: Store, event_key: str, recipient_key: str, contract_type: str, delivery: dict[str, Any],
) -> None:
    """Persist a definite Telegram rejection without altering an active lifecycle group."""
    store.record_notification(
        event_key, None, recipient_key=recipient_key,
        event_state="FAILED", contract_type=contract_type,
        delivery_status="FAILED", error=str(delivery.get("error") or "Permanent Telegram rejection"),
    )


def _has_retryable_notification_failures(outcomes: list[dict[str, Any]]) -> bool:
    """Keep the poll uncommitted when a notification can safely be retried.

    SENT, UNKNOWN and permanent FAILED outcomes are terminal for idempotency.
    A definite transient failure (for example exhausted Telegram 429 retries)
    is not recorded in notification history and must be retried on a later scan.
    """
    for outcome in outcomes:
        if outcome.get("processing_error"):
            return True
        delivery = outcome.get("delivery")
        if not isinstance(delivery, dict):
            continue
        if not delivery.get("sent") and not delivery.get("delivery_unknown") and not delivery.get("permanent_failure"):
            return True
    return False


def _persisted_exchange_pair(active: dict[str, Any]) -> str | None:
    """Only the exact persisted Binance perpetual pair can invalidate an alert."""
    value = active.get("pair")
    if not isinstance(value, str):
        return None
    pair = value.upper()
    if not pair.endswith("USDT") or not pair[:-4].isalnum():
        return None
    return pair


def _exact_active_pair_context(active, symbol, technical_by_symbol, candles_by_symbol, candidate_technical=None):
    """Return closed-candle evidence bound to the active alert's immutable pair.

    A logical Coinalyze symbol may resolve to another Binance instrument later.
    Only fallback to a logical-symbol candle cache when its explicit technical
    pair matches the recorded exchange pair. Never infer a pair from a ticker.
    """
    pair = _persisted_exchange_pair(active)
    if pair is None:
        return {}, []
    pair_technical = technical_by_symbol.get(pair) or {}
    logical_technical = technical_by_symbol.get(symbol) or technical_by_symbol.get(str(symbol).upper()) or {}
    for technical in (pair_technical, logical_technical, candidate_technical or {}):
        if str(technical.get("binance_symbol") or "").upper() != pair or not technical.get("last_closed_1h"):
            continue
        candles = candles_by_symbol.get(pair)
        # Exact pair keys are authoritative. Logical-keyed candles may only
        # be associated with an explicitly matching logical technical record.
        if candles is None and str(logical_technical.get("binance_symbol") or "").upper() == pair:
            candles = candles_by_symbol.get(str(symbol).upper()) or candles_by_symbol.get(symbol)
        if candles is None and not logical_technical and technical is candidate_technical:
            # Candidate technical came from the same logical-keyed chart fetch.
            candles = candles_by_symbol.get(str(symbol).upper()) or candles_by_symbol.get(symbol)
        return technical, candles or []
    return {}, []


def _telegram_for_scan(settings, store):
    """One bot-wide transport with cross-run Retry-After state.

    Injected offline doubles may omit the persistence API; production Store
    and TelegramClient always expose it. Corrupt/unreadable cooldown blocks
    transport rather than guessing that the server permits delivery.
    """
    telegram = TelegramClient(settings.telegram_bot_token, settings.telegram_chat_ids)
    configure = getattr(telegram, "configure_retry_after", None)
    if callable(configure):
        read = getattr(store, "telegram_cooldown_remaining", None)
        persist = getattr(store, "record_telegram_cooldown", None)
        if callable(read) and callable(persist):
            try:
                remaining = read()
                configure(remaining, persist, defer_for_scan=remaining > 0)
            except Exception:
                log.error("Telegram persisted cooldown unavailable; refusing POST")
                configure(1e12, None, defer_for_scan=True)
                telegram.cooldown_state_unknown = True
    return telegram


def _telegram_deferred_fields(delivery):
    if delivery.get("reason") in {"TELEGRAM_COOLDOWN", "TELEGRAM_COOLDOWN_PERSIST_FAILED"}:
        return {"deferred": True, "reason": delivery["reason"],
                "retry_after_seconds": delivery.get("retry_after_seconds")}
    return {}


def _collect_notifications(
    results: list[ScenarioResult],
    rows: list[EnrichedRow],
    settings: Settings,
    store: Store,
    contract_alerts_allowed: bool,
    dry_run: bool,
    *,
    fetched_at: datetime | None = None,
    contract_type: str = "PERPETUAL",
    technical_by_symbol: dict[str, dict[str, Any]] | None = None,
    candles_1h_by_symbol: dict[str, list[Candle]] | None = None,
    binance_client: BinanceClient | None = None,
    telegram_client: TelegramClient | None = None,
) -> list[dict[str, Any]]:
    """Deliver new confirmations in a batch; cancellations/reversals as standalone messages."""
    by_symbol = {row.symbol: row for row in rows}
    technical_by_symbol = technical_by_symbol or {}
    candles_1h_by_symbol = candles_1h_by_symbol or {}
    telegram = telegram_client if telegram_client is not None else _telegram_for_scan(settings, store)
    actual_recipients = list(dict.fromkeys(str(item) for item in settings.telegram_chat_ids))
    recipient_to_chat = {
        key: chat_id
        for chat_id in actual_recipients
        if (key := _recipient_storage_key(chat_id, settings)) is not None
    }
    recipients = list(recipient_to_chat)
    if not contract_alerts_allowed:
        log.warning(
            "New confirmations and reversals blocked by contract/schema guard; "
            "existing alerts will still be checked for confirmed 1H invalidation"
        )
    if not recipients or dry_run or not telegram.configured:
        reason = "dry-run" if dry_run else "telegram not configured"
        log.info("Telegram lifecycle notifications skipped: %s", reason)
        return []

    results_by_group = {_notification_group(item): item for item in results}
    confirmed: dict[str, list[tuple[ScenarioResult, EnrichedRow, tuple[str, str, str, float]]]] = {}
    confirmed_opposite: dict[str, list[tuple[ScenarioResult, EnrichedRow, tuple[str, str, str, float]]]] = {}
    for result in results if contract_alerts_allowed else []:
        row = by_symbol.get(result.symbol)
        if row is None or not _has_required_confirmation(result, row):
            continue
        identity = _notification_identity(result)
        if identity is None:
            continue
        confirmed.setdefault(result.symbol, []).append((result, row, identity))
        confirmed_opposite.setdefault(result.symbol, []).append((result, row, identity))

    active_states = store.active_notification_states(recipient_keys=recipients)
    normalized_active = active_states

    current_contract = str(contract_type).upper()
    contract_active_states = [
        item for item in normalized_active
        if str(item["contract_type"]).upper() == current_contract
    ]

    # A confirmed opposite setup is a reversal. Aggregate all previously active
    # same-side scenarios for the pair into one standalone reversal notification.
    reversed_groups: set[tuple[str, str]] = set()
    pending_reversal_groups: set[tuple[str, str]] = set()
    outcomes: list[dict[str, Any]] = []
    active_by_pair_recipient: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for active in contract_active_states:
        group = str(active["event_group"])
        symbol, _, _ = _event_group_parts(group)
        recipient_key = str(active["recipient_key"])
        if symbol and recipient_key:
            active_by_pair_recipient.setdefault((symbol, recipient_key), []).append(active)

    for (symbol, recipient_key), pair_actives in active_by_pair_recipient.items():
        opposite_new = []
        for candidate in confirmed_opposite.get(symbol, []):
            new_direction = candidate[0].direction.upper()
            old_side_actives = [
                active for active in pair_actives
                if str(active["direction"]).upper() != new_direction
            ]
            if not old_side_actives:
                continue
            last_closed = (candidate[0].technical or {}).get("last_closed_1h") or {}
            # A true reversal requires both: a fully confirmed opposite setup
            # and the old setup's own persisted 1H invalidation level to be broken.
            # This prevents contradictory LONG/SHORT alerts while the old setup
            # is still structurally valid.
            candidate_pair = str((candidate[0].technical or {}).get("binance_symbol") or "").upper()
            if not candidate_pair or any(_persisted_exchange_pair(active) != candidate_pair for active in old_side_actives):
                continue
            # Reversal's new trigger and persisted old invalidation must
            # belong to exactly the same exchange perpetual instrument.
            if all(
                _event_invalidated(
                    (exact[0].get("last_closed_1h") or {}),
                    active, exact[1],
                )[0]
                for active in old_side_actives
                for exact in (_exact_active_pair_context(
                    active, symbol, technical_by_symbol, candles_1h_by_symbol,
                    candidate[0].technical,
                ),)
            ):
                opposite_new.append(candidate)
        if not opposite_new:
            continue
        # If the newest structurally confirmed opposite setup fails its
        # executable-quote guard, test the next independent eligible setup.
        # Stop after any delivery attempt or already-durable reversal marker.
        for candidate in sorted(opposite_new,key=lambda item:(_confirmation_time(item[0]) or 0,item[2][1]),reverse=True):
            new_result, new_row, new_identity = candidate
            new_group, new_event_key, new_fingerprint, new_level = new_identity
            new_direction = new_result.direction.upper()
            old_actives = [
                item for item in pair_actives
                if str(item["direction"]).upper() != new_direction
            ]
            old_codes = sorted({_scenario_code(_event_group_parts(str(item.get("event_group") or ""))[1]) for item in old_actives})
            old_direction = old_actives[0]["direction"]
            reversal_key = f"REVERSAL|{symbol}|{old_direction}|{new_direction}|{new_event_key}"
            reversal_failure_key = f"FAILED|{reversal_key}"
            if store.notification_exists(
                reversal_failure_key, recipient_key=recipient_key, contract_type=contract_type
            ):
                break
            if store.notification_exists(reversal_key, recipient_key=recipient_key, contract_type=contract_type):
                marker_group = f"REVERSAL|{symbol}|{old_direction}|{new_direction}"
                marker = store.latest_notification_state(
                    marker_group, recipient_key=recipient_key, contract_type=contract_type
                ) or {}
                related_event_keys = set(marker.get("related_event_keys") or [])
                marker_sent_at = str(marker.get("sent_at") or "")
                for old in old_actives:
                    if related_event_keys:
                        if str(old.get("event_key") or "") not in related_event_keys:
                            continue
                    elif marker_sent_at and str(old.get("sent_at") or "") > marker_sent_at:
                        continue
                    old_group = str(old.get("event_group") or "")
                    latest_old = store.latest_notification_state(
                        old_group, recipient_key=recipient_key, contract_type=contract_type
                    ) or old
                    if str(latest_old["event_state"]).upper() == "ACTIVE":
                        store.record_notification(
                            f"{reversal_key}|RECOVER_OLD_STATE|{old_group}",
                            latest_old.get("telegram_message_id"),
                            recipient_key=recipient_key, event_group=old_group,
                            fingerprint=str(latest_old["fingerprint"]),
                            event_state="REVERSED",
                            direction=str(latest_old["direction"]),
                            invalidation_level=float(latest_old["invalidation_level"]),
                            pair=str(latest_old.get("pair") or symbol),
                            scenario_code=_scenario_code(_event_group_parts(old_group)[1]),
                            contract_type=contract_type,
                            delivery_status=str(latest_old["delivery_status"]),
                            related_event_keys=[str(latest_old.get("event_key") or "")],
                            outcome_as_of_1h_open_time_ms=(
                                marker.get("entry_reference_1h_open_time_ms")
                                if isinstance(marker.get("entry_reference_1h_open_time_ms"), int) else None
                            ),
                            **_persisted_signal_entry_metadata(latest_old),
                        )
                    reversed_groups.add((old_group, recipient_key))
                latest_new = store.latest_notification_state(
                    new_group, recipient_key=recipient_key, contract_type=contract_type
                )
                # A missing row or an older lifecycle from a previous setup is a
                # partial-write recovery case. Never resurrect a state at/after marker.
                if _reversal_new_state_needs_recovery(latest_new, new_event_key, marker_sent_at):
                    marker_status = str((marker or {}).get("delivery_status") or "UNKNOWN").upper()
                    if marker_status not in {"SENT", "UNKNOWN"}:
                        marker_status = "UNKNOWN"
                    store.record_notification(
                        new_event_key, (marker or {}).get("telegram_message_id"),
                        recipient_key=recipient_key, event_group=new_group,
                        fingerprint=new_fingerprint, event_state="ACTIVE", direction=new_direction,
                        invalidation_level=new_level,
                        pair=str((new_result.technical or {}).get("binance_symbol") or symbol),
                        scenario_code=_scenario_code(new_result.scenario), contract_type=contract_type,
                        delivery_status=marker_status,
                        entry_reference=(marker or {}).get("entry_reference"),
                        entry_reference_time_ms=(marker or {}).get("entry_reference_time_ms"),
                        entry_reference_1h_open_time_ms=(marker or {}).get("entry_reference_1h_open_time_ms"),
                        entry_reference_type=(marker or {}).get("entry_reference_type"),
                        strategy_version=(marker or {}).get("strategy_version"),
                        **_persisted_signal_entry_metadata(marker or {}),
                    )
                break
            if len(old_codes) > 1:
                old_scenario_label = ", ".join(old_codes)
            else:
                old_scenario_label = old_codes[0] if old_codes else "предыдущий сценарий"
            pair = str((new_result.technical or {}).get("binance_symbol") or old_actives[0].get("pair") or symbol)
            delivery = _guarded_delivery(
                telegram, recipient_to_chat[recipient_key], new_result, new_row,
                settings, store, new_event_key, recipient_key, contract_type,
                reversal=True, binance_client=binance_client, fetched_at=fetched_at, intent_event_key=reversal_key,
                message_builder=lambda: format_reversal_message(
                    pair, str(old_direction), old_scenario_label, new_direction, _scenario_code(new_result.scenario)
                ),
            )
            if delivery.get("suppressed"):
                outcome = {
                    "type": "reversal", "symbol": symbol, "scenario": new_result.scenario,
                    "sent": False, "suppressed": True, "reason": delivery.get("reason"),
                }
                if _p1_manual_review_reason(delivery.get("reason")):
                    outcome["manual_review_required"] = True
                if delivery.get("processing_error") or str(delivery.get("reason", "")).startswith("P1_"):
                    if delivery.get("processing_error"):
                        outcome["processing_error"] = True
                    pending_reversal_groups.update(
                        (str(old.get("event_group") or ""), recipient_key) for old in old_actives
                    )
                outcomes.append(outcome)
                if delivery.get("post_attempts") or delivery.get("processing_error") or str(delivery.get("reason", "")).startswith("P1_"):
                    # Any previous POST in this case was explicitly rejected
                    # (429/connect timeout); ambiguous delivery already exits.
                    # Do not try another reversal after an actual attempt.
                    break
                continue
            if delivery.get("permanent_failure"):
                _record_permanent_delivery_failure(
                    store, reversal_failure_key, recipient_key, contract_type, delivery
                )
                outcomes.append({"type": "reversal", "symbol": symbol, "sent": False, "delivery": delivery})
                break
            if delivery.get("sent") or delivery.get("delivery_unknown"):
                delivery_status = "SENT" if delivery.get("sent") else "UNKNOWN"
                store.record_notification(
                    reversal_key, delivery.get("message_id"), recipient_key=recipient_key,
                    event_group=f"REVERSAL|{symbol}|{old_direction}|{new_direction}",
                    fingerprint=new_fingerprint, event_state="SENT", direction=new_direction,
                    invalidation_level=new_level, pair=pair,
                    scenario_code=_scenario_code(new_result.scenario),
                    related_event_keys=[str(old["event_key"]) for old in old_actives],
                    contract_type=contract_type, delivery_status=delivery_status,
                    error=str(delivery.get("error") or "") or None,
                    **_signal_entry_metadata(new_result, settings),
                    signal_telemetry=_signal_open_telemetry(new_result,settings,fetched_at=fetched_at),
                )
                reversal_close_open_ms = (new_result.technical or {}).get("last_closed_1h", {}).get("open_time_ms")
                for old in old_actives:
                    exact_technical, symbol_candles = _exact_active_pair_context(
                        old, symbol, technical_by_symbol, candles_1h_by_symbol, new_result.technical,
                    )
                    old_group = str(old.get("event_group") or "")
                    store.record_notification(
                        f"{reversal_key}|OLD_STATE|{old_group}", delivery.get("message_id"), recipient_key=recipient_key,
                        event_group=old_group, fingerprint=str(old["fingerprint"]),
                        event_state="REVERSED", direction=str(old_direction),
                        invalidation_level=float(old["invalidation_level"]),
                        pair=str(old.get("pair") or pair), scenario_code=_event_group_parts(old_group)[1].split(" — ", 1)[0],
                        contract_type=contract_type, delivery_status=delivery_status,
                        related_event_keys=[str(old.get("event_key") or "")],
                        outcome_as_of_1h_open_time_ms=(
                            _first_invalidation_open(exact_technical.get("last_closed_1h") or {}, old, symbol_candles)
                            or (int(reversal_close_open_ms) if isinstance(reversal_close_open_ms, int) else None)
                        ),
                    )
                    reversed_groups.add((old_group, recipient_key))
                store.record_notification(
                    new_event_key, delivery.get("message_id"), recipient_key=recipient_key,
                    event_group=new_group, fingerprint=new_fingerprint, event_state="ACTIVE",
                    direction=new_direction, invalidation_level=new_level, pair=pair,
                    scenario_code=_scenario_code(new_result.scenario), contract_type=contract_type,
                    delivery_status=delivery_status,
                    **_signal_entry_metadata(new_result, settings, fetched_at=fetched_at),
                    signal_telemetry=_signal_open_telemetry(new_result, settings, fetched_at=fetched_at),
                )
            elif not delivery.get("permanent_failure"):
                # Do not send a separate cancellation for the same old setup in this
                # run after its combined reversal message hit a retryable failure.
                pending_reversal_groups.update(
                    (str(old.get("event_group") or ""), recipient_key) for old in old_actives
                )
            outcomes.append({"type": "reversal", "symbol": symbol, "sent": bool(delivery.get("sent")), "delivery": delivery,
                             **_telegram_deferred_fields(delivery)})
            break

    # Reconcile durable reversal markers independently of the current candidate
    # list. A process may die after Telegram accepted the reversal and after all
    # old states were marked REVERSED, but before the new ACTIVE record was saved.
    # The marker stores enough identity/level data to finish that transaction on
    # a later run even if the 1H trigger is no longer fresh.
    for marker in store.reversal_markers(recipient_keys=recipients):
        parts = str(marker.get("event_key") or "").split("|", 4)
        if len(parts) != 5 or parts[0] != "REVERSAL":
            continue
        _, symbol, old_direction, new_direction, new_event_key = parts
        if old_direction not in {"LONG", "SHORT"} or new_direction not in {"LONG", "SHORT"}:
            continue
        if old_direction == new_direction or not new_event_key:
            continue
        recipient_key = str(marker.get("recipient_key") or "")
        marker_contract = str(marker.get("contract_type") or "").upper()
        new_group = new_event_key.rsplit("|", 1)[0]
        marker_status = str(marker.get("delivery_status") or "UNKNOWN").upper()
        if marker_status not in {"SENT", "UNKNOWN"}:
            marker_status = "UNKNOWN"
        marker_level = marker.get("invalidation_level")
        try:
            marker_level = float(marker_level)
        except (TypeError, ValueError):
            marker_level = None
        if marker_level is not None and (not math.isfinite(marker_level) or marker_level <= 0):
            marker_level = None
        # A reversal marker must have a complete immutable entry reference.
        # Never reconstruct it from subsequent market data.
        if marker_level is None:
            log.error("Ignoring incomplete reversal marker %s: invalidation level is missing", marker.get("event_key"))
            continue

        required_marker_fields = (
            "entry_reference", "entry_reference_time_ms", "entry_reference_1h_open_time_ms",
            "entry_reference_type", "signal_opened_at_ms", "pre_send_market_price",
            "pre_send_market_price_at_ms", "pre_send_market_price_source",
            "shadow_maker_fee_bps", "shadow_taker_fee_bps",
            "shadow_entry_execution_type", "shadow_exit_execution_type", "shadow_notional_usd",
        )
        missing_marker_fields = [field for field in required_marker_fields if marker.get(field) is None]
        if missing_marker_fields:
            log.error(
                "Ignoring incompatible reversal marker %s: missing clean-start fields %s",
                marker.get("event_key"), ", ".join(missing_marker_fields),
            )
            continue

        latest_new = store.latest_notification_state(
            new_group, recipient_key=recipient_key, contract_type=marker_contract
        )
        marker_sent_at = str(marker.get("sent_at") or "")
        related_event_keys = set(marker.get("related_event_keys") or [])
        newer_opposite_active = any(
            item.get("recipient_key") == recipient_key
            and str(item.get("contract_type") or "").upper() == marker_contract
            and str(item.get("direction") or "").upper() == old_direction
            and str(item.get("event_group") or "").startswith(f"{symbol}|")
            and str(item.get("event_key") or "") not in related_event_keys
            and str(item.get("sent_at") or "") > marker_sent_at
            for item in normalized_active
        )
        if newer_opposite_active:
            # A later setup on the old side supersedes this marker. Do not
            # resurrect an older opposite event alongside that newer ACTIVE.
            continue
        can_finish_new_state = latest_new is not None or marker_level is not None
        if can_finish_new_state and related_event_keys:
            for old_active in normalized_active:
                old_group = str(old_active.get("event_group") or "")
                if (
                    old_active.get("recipient_key") != recipient_key
                    or str(old_active.get("contract_type") or "").upper() != marker_contract
                    or str(old_active.get("direction") or "").upper() != old_direction
                    or (
                        str(old_active.get("event_key") or "") not in related_event_keys
                        if related_event_keys
                        else not marker_sent_at or str(old_active.get("sent_at") or "") > marker_sent_at
                    )
                    or not old_group.startswith(f"{symbol}|")
                ):
                    continue
                latest_old = store.latest_notification_state(
                    old_group, recipient_key=recipient_key, contract_type=marker_contract
                )
                reversed_groups.add((old_group, recipient_key))
                if latest_old is None or str(latest_old.get("event_state") or "").upper() != "ACTIVE":
                    continue
                old_level = latest_old.get("invalidation_level")
                if not isinstance(old_level, (int, float)) or isinstance(old_level, bool):
                    continue
                store.record_notification(
                    f"OLD_STATE|{latest_old['event_key']}|REVERSED|{new_event_key}",
                    marker.get("telegram_message_id"), recipient_key=recipient_key,
                    event_group=old_group, fingerprint=str(latest_old["fingerprint"]),
                    event_state="REVERSED", direction=old_direction,
                    invalidation_level=float(old_level),
                    pair=str(latest_old.get("pair") or symbol),
                    scenario_code=str(latest_old.get("scenario_code") or "UNKNOWN"),
                    contract_type=marker_contract, delivery_status=marker_status,
                    related_event_keys=[str(latest_old.get("event_key") or "")],
                    outcome_as_of_1h_open_time_ms=(
                        marker.get("entry_reference_1h_open_time_ms")
                        if isinstance(marker.get("entry_reference_1h_open_time_ms"), int) else None
                    ),
                )

        if (
            _reversal_new_state_needs_recovery(latest_new, new_event_key, marker_sent_at)
            and marker_level is not None
        ):
            store.record_notification(
                new_event_key, marker.get("telegram_message_id"),
                recipient_key=recipient_key, event_group=new_group,
                fingerprint=str(marker.get("fingerprint") or ""),
                event_state="ACTIVE", direction=new_direction,
                invalidation_level=marker_level,
                pair=str(marker.get("pair") or symbol),
                scenario_code=str(marker.get("scenario_code") or "UNKNOWN"),
                contract_type=marker_contract, delivery_status=marker_status,
                entry_reference=marker.get("entry_reference"),
                entry_reference_time_ms=marker.get("entry_reference_time_ms"),
                entry_reference_1h_open_time_ms=marker.get("entry_reference_1h_open_time_ms"),
                entry_reference_type=marker.get("entry_reference_type"),
                strategy_version=marker.get("strategy_version"),
                **_persisted_signal_entry_metadata(marker),
            )

    # Invalidate remaining ACTIVE scenarios by the exact 1H level saved when
    # their original message was sent. Each cancellation is its own Telegram post.
    for active in normalized_active:
        group = str(active.get("event_group") or "")
        symbol, scenario, direction = _event_group_parts(group)
        recipient_key = str(active["recipient_key"])
        if (group, recipient_key) in reversed_groups or (group, recipient_key) in pending_reversal_groups:
            continue
        current_result = results_by_group.get(group)
        technical, symbol_candles = _exact_active_pair_context(
            active, symbol, technical_by_symbol, candles_1h_by_symbol,
            (current_result.technical or {}) if current_result is not None else None,
        )
        last = technical.get("last_closed_1h") or {}
        if not last:
            # No exact-pair candle is proof of nothing; never substitute a
            # current alias that resolves to a different Binance contract.
            continue
        close_time = last.get("close_time_ms")
        close_time = close_time if isinstance(close_time, int) else "unknown"
        invalidated, level, _ = _event_invalidated(last, active, symbol_candles)
        if not invalidated or level is None:
            continue
        cancel_key = f"CANCEL|{active.get('event_key')}|{close_time}"
        active_contract_type = str(active["contract_type"]).upper()
        cancel_failure_key = f"FAILED|CANCEL|{active.get('event_key')}"
        if store.notification_exists(
            cancel_failure_key, recipient_key=recipient_key, contract_type=active_contract_type
        ) or store.notification_exists(
            cancel_key, recipient_key=recipient_key, contract_type=active_contract_type
        ):
            continue
        pair = _persisted_exchange_pair(active)
        if pair is None:
            continue
        message = format_cancellation_message(pair, direction, _scenario_code(scenario), level)
        delivery = _guarded_cancellation(telegram,recipient_to_chat[recipient_key],message,settings,store,active,recipient_key,active_contract_type,
            live=binance_client is not None or fetched_at is not None)
        if delivery.get("suppressed"):
            outcomes.append({"type":"cancellation","symbol":symbol,"sent":False,"suppressed":True,"reason":delivery.get("reason"),
                **({"manual_review_required":True} if _p1_manual_review_reason(delivery.get("reason")) else {}),
                **({"processing_error":True} if delivery.get("processing_error") else {})})
            continue
        if delivery.get("permanent_failure"):
            _record_permanent_delivery_failure(
                store, cancel_failure_key, recipient_key, active_contract_type, delivery
            )
        elif delivery.get("sent") or delivery.get("delivery_unknown"):
            store.record_notification(
                cancel_key, delivery.get("message_id"), recipient_key=recipient_key,
                event_group=group, fingerprint=str(active["fingerprint"]),
                event_state="CANCELLED", direction=direction, invalidation_level=level,
                pair=pair, scenario_code=_scenario_code(scenario), contract_type=active_contract_type,
                delivery_status="SENT" if delivery.get("sent") else "UNKNOWN",
                error=str(delivery.get("error") or "") or None,
                related_event_keys=[str(active.get("event_key") or "")],
                outcome_as_of_1h_open_time_ms=(
                    _first_invalidation_open(last, active, symbol_candles)
                ),
            )
        if not delivery.get("permanent_failure"):
            outcomes.append({"type": "cancellation", "symbol": symbol, "sent": bool(delivery.get("sent")), "delivery": delivery,
                             **_telegram_deferred_fields(delivery)})

    # New confirmations are sent as separate Telegram posts, one signal per
    # message and recipient. An already ACTIVE group is never repeated because
    # its trigger timestamp/metrics changed.
    active_groups_by_recipient = {
        (str(item["event_group"]), str(item["recipient_key"]))
        for item in contract_active_states
    }
    normal_by_recipient: dict[str, list[tuple[ScenarioResult, EnrichedRow, tuple[str, str, str, float]]]] = {
        recipient: [] for recipient in recipients
    }
    for symbol, items in confirmed.items():
        for result, row, identity in items:
            group, event_key, fingerprint, level = identity
            for recipient_key in recipients:
                if store.notification_exists(
                    event_key, recipient_key=recipient_key, contract_type=contract_type
                ):
                    continue
                last_cancelled_close = store.latest_cancelled_close_time_ms(
                    symbol, result.direction, recipient_key=recipient_key, contract_type=contract_type
                )
                confirmation_anchor = _confirmation_anchor(result)
                if (
                    last_cancelled_close is not None
                    and confirmation_anchor is not None
                    and confirmation_anchor <= last_cancelled_close
                ):
                    log.info(
                        "Suppressing %s %s re-entry: trigger confirmation %s is not newer than cancelled 1H close %s",
                        symbol, result.direction, confirmation_anchor, last_cancelled_close,
                    )
                    continue
                if (group, recipient_key) in active_groups_by_recipient or (group, recipient_key) in reversed_groups:
                    continue
                has_opposite_active = any(
                    _event_group_parts(active_group)[0] == symbol
                    and _event_group_parts(active_group)[2] != result.direction.upper()
                    and active_recipient == recipient_key
                    for active_group, active_recipient in active_groups_by_recipient
                )
                if has_opposite_active:
                    continue
                normal_by_recipient[recipient_key].append((result, row, identity))

    for recipient_key, items in normal_by_recipient.items():
        for result, row, identity in items:
            group, event_key, fingerprint, level = identity
            # One request per signal and recipient, with a new book quote and
            # rebuilt text inside transport preflight on every actual attempt.
            delivery = _guarded_delivery(
                telegram, recipient_to_chat[recipient_key], result, row,
                settings, store, event_key, recipient_key, contract_type,
                reversal=False, binance_client=binance_client, fetched_at=fetched_at,
                message_builder=lambda: format_alert(result, row, result.technical, fetched_at=fetched_at),
            )
            if delivery.get("suppressed"):
                outcome = {
                    "type": "confirmed_signal", "sent": False, "symbol": result.symbol,
                    "scenario": result.scenario, "suppressed": True, "reason": delivery.get("reason"),
                }
                if delivery.get("processing_error"):
                    outcome["processing_error"] = True
                if _p1_manual_review_reason(delivery.get("reason")):
                    outcome["manual_review_required"] = True
                outcomes.append(outcome)
                continue
            if delivery.get("permanent_failure"):
                _record_permanent_delivery_failure(
                    store, event_key, recipient_key, contract_type, delivery
                )
            elif delivery.get("sent") or delivery.get("delivery_unknown"):
                same_side_active = [
                    item for item in contract_active_states
                    if str(item.get("recipient_key") or "") == recipient_key
                    and str(item.get("event_group") or "").split("|", 1)[0].upper() == result.symbol.upper()
                    and str(item.get("direction") or "").upper() == result.direction.upper()
                ]
                sibling_candidates = [
                    other for other, _other_row, _other_identity in normal_by_recipient.get(recipient_key, [])
                    if other.symbol.upper() == result.symbol.upper()
                    and other.direction.upper() == result.direction.upper()
                    and _notification_group(other) != group
                ]
                sibling_names = [str(item.get("scenario_code") or _event_group_parts(str(item.get("event_group") or ""))[1]) for item in same_side_active]
                sibling_names.extend(_scenario_code(item.scenario) for item in sibling_candidates)
                store.record_notification(
                    event_key, delivery.get("message_id"), recipient_key=recipient_key,
                    event_group=group, fingerprint=fingerprint, event_state="ACTIVE",
                    direction=result.direction, invalidation_level=level,
                    pair=str((result.technical or {}).get("binance_symbol") or row.symbol),
                    scenario_code=_scenario_code(result.scenario), contract_type=contract_type,
                    delivery_status="SENT" if delivery.get("sent") else "UNKNOWN",
                    error=str(delivery.get("error") or "") or None,
                    **_signal_entry_metadata(result, settings, fetched_at=fetched_at),
                    signal_telemetry=_signal_open_telemetry(
                        result, settings, fetched_at=fetched_at,
                        active_sibling_count=len({str(item.get("event_group") or "") for item in same_side_active}),
                        sibling_scenarios=sibling_names,
                        same_scan_sibling_candidate_count=len({_notification_group(item) for item in sibling_candidates}),
                    ),
                )
            outcomes.append({
                "type": "confirmed_signal",
                "sent": bool(delivery.get("sent")),
                "symbol": result.symbol,
                "scenario": result.scenario,
                "delivery": delivery,
                **_telegram_deferred_fields(delivery),
            })
    return outcomes

def _archive_universe_candles_1h(
    store: Store,
    binance: BinanceClient,
    enriched: list[EnrichedRow],
    candles_1h_by_symbol: dict[str, list[Candle]],
    technical_by_symbol: dict[str, dict[str, Any]],
    *,
    as_of: datetime,
    deadline: float | None = None,
) -> int:
    """Persist the latest closed 1H candle per universe symbol for future replay.

    Reuses already-fetched candidate candles and queries non-candidates at most
    once per UTC hour. Errors on individual symbols never block live signals.
    """
    ref = as_of if as_of.tzinfo else as_of.replace(tzinfo=timezone.utc)
    expected_open_ms = (int(ref.astimezone(timezone.utc).timestamp() * 1000) // 3_600_000 - 1) * 3_600_000
    written = 0
    seen_pairs: set[str] = set()
    for row in enriched:
        if deadline is not None and monotonic() >= deadline:
            break
        coinalyze_sym = row.symbol.upper()
        cached_candles = candles_1h_by_symbol.get(coinalyze_sym) or []
        pair = str((technical_by_symbol.get(coinalyze_sym) or {}).get("binance_symbol") or "").upper()
        latest_candle: Candle | None = next((c for c in cached_candles
            if c.open_time_ms == expected_open_ms and c.close_time_ms == expected_open_ms + 3_599_999), None)
        if latest_candle is None:
            try:
                pair = pair or str(binance.resolve_symbol(coinalyze_sym) or "").upper()
                if not pair or pair in seen_pairs:
                    continue
                if store.has_universe_candle_1h(pair, expected_open_ms):
                    seen_pairs.add(pair)
                    continue
                fetched = binance.fetch_candles(pair, "1h", limit=5, min_candles=1)
                latest_candle = next((c for c in fetched
                    if c.open_time_ms == expected_open_ms and c.close_time_ms == expected_open_ms + 3_599_999), None)
            except BinanceScanAbortError:
                # The orchestrator owns cooldown persistence and marks the
                # remainder of the optional Binance diagnostics aborted.
                raise
            except Exception as exc:
                log.warning(
                    "Universe 1H candle archive failed: coinalyze_symbol=%s binance_symbol=%s error_type=%s error=%s",
                    coinalyze_sym, pair or None, type(exc).__name__, str(exc)[:300],
                )
                continue
        if not pair or latest_candle is None or pair in seen_pairs:
            continue
        seen_pairs.add(pair)
        record = {
            "symbol": pair,
            "coinalyze_symbol": coinalyze_sym,
            "open_time_ms": latest_candle.open_time_ms,
            "close_time_ms": latest_candle.close_time_ms,
            "open": latest_candle.open,
            "high": latest_candle.high,
            "low": latest_candle.low,
            "close": latest_candle.close,
            "volume": latest_candle.volume,
            "quote_volume": latest_candle.quote_volume,
            "taker_buy_quote_volume": latest_candle.taker_buy_quote_volume,
            "quality_clean": not row.quality_flags,
        }
        try:
            written += int(store.record_universe_candle_1h(record))
        except Exception:
            log.debug("Failed to persist universe 1H candle for %s", pair)
    return written


def _optional_terminal_progress(store, **kwargs):
    try:
        method=getattr(store,"pending_terminal_progress",None)
        return method(**kwargs) if method is not None else []
    except Exception:
        log.exception("Terminal progress lookup unavailable; notifications remain independent")
        return []



def _fetch_active_pair_history(binance, pair: str) -> tuple[dict[str, Any], list[Candle]]:
    """One exact persisted USD-M contract, 1H history only, no entry features."""
    # BinanceClient.resolve_symbol has a multiplier fallback for new universe
    # candidates. That fallback must never reinterpret the price/invalidation
    # level of a contract recorded in an existing notification.
    resolve = getattr(binance, "resolve_symbol", None)
    if callable(resolve) and str(resolve(pair) or "").upper() != pair:
        raise BinanceDataError("Persisted Binance contract no longer resolves exactly")
    candles = binance.fetch_candles(pair, "1h", 1000)
    last = candles[-1] if candles else None
    return {"binance_symbol":pair, "last_closed_1h": ({
        "open_time_ms":last.open_time_ms, "close_time_ms":last.close_time_ms,
        "open":last.open, "high":last.high, "low":last.low, "close":last.close,
    } if last is not None else None)}, candles


def _active_chart_usable(active, technical_by_symbol) -> bool:
    symbol = str(active.get("event_group") or "").split("|",1)[0].upper()
    pair = str(active.get("pair") or "").upper()
    technical = technical_by_symbol.get(pair) or technical_by_symbol.get(symbol) or {}
    return (not pair or technical.get("binance_symbol") == pair) and _usable_hour(technical.get("last_closed_1h"))


def _maintain_active_positions_after_coinalyze_timeout(
    settings: Settings, store: Store, *, dry_run: bool = False, deadline: float | None = None,
    telegram_client=None,
) -> dict[str, Any]:
    """Use Binance closed 1H candles only to monitor already ACTIVE alerts during a Coinalyze timeout."""
    if dry_run:
        return {"active_positions": 0, "cancellations_checked": 0, "signal_progress_records": 0, "notifications": []}

    recipient_keys = [
        key for chat_id in settings.telegram_chat_ids
        if (key := _recipient_storage_key(str(chat_id), settings)) is not None
    ]
    active_states = store.active_notification_states(recipient_keys=recipient_keys)
    pending = _optional_terminal_progress(store,recipient_keys=recipient_keys)
    maintenance_states=active_states+pending
    if not maintenance_states:
        log.info("COINALYZE_TIMEOUT_MAINTENANCE_OK: no ACTIVE positions to monitor")
        return {"active_positions": 0, "cancellations_checked": 0, "signal_progress_records": 0, "notifications": []}

    binance = BinanceClient(
        settings.binance_base_url,
        settings.binance_request_interval_sec,
        http_proxy=settings.binance_http_proxy,
        vpn_enabled=settings.binance_vpn_enabled,
    )
    technical_by_symbol: dict[str, dict[str, Any]] = {}
    candles_by_symbol: dict[str, list[Candle]] = {}
    pairs_by_symbol: dict[str, set[str]] = {}
    for item in maintenance_states:
        symbol = str(item.get("event_group") or "").split("|",1)[0].upper()
        if symbol:
            pairs_by_symbol.setdefault(symbol,set()).add(str(item.get("pair") or symbol).upper())
    persisted_pair_keys={pair for pairs in pairs_by_symbol.values() for pair in pairs}
    budget = min(deadline, monotonic()+60.0) if deadline is not None else monotonic()+60.0
    binance.optional_deadline = budget
    try:
        for symbol,pairs in sorted(pairs_by_symbol.items()):
            for pair in sorted(pairs):
                if monotonic() >= budget:
                    break
                if pair in technical_by_symbol:
                    technical,candles=technical_by_symbol[pair],candles_by_symbol[pair]
                else:
                    try:
                        technical,candles=_fetch_active_pair_history(binance,pair)
                    except BinanceScanAbortError:
                        raise
                    except Exception as exc:
                        log.warning("Coinalyze-timeout maintenance: Binance 1H fetch failed for %s (%s); continuing",
                                    pair,type(exc).__name__)
                        continue
                    technical_by_symbol[pair]=technical
                    candles_by_symbol[pair]=candles
                if len(pairs)==1 and (symbol==pair or symbol not in persisted_pair_keys):
                    technical_by_symbol[symbol]=technical
                    candles_by_symbol[symbol]=candles
    except BinanceScanAbortError:
        # Preserve already verified cancellations even after a later pair
        # aborts; no new Binance call from the incomplete pass.
        if technical_by_symbol:
            try:
                _collect_notifications([],[],settings,store,False,False,
                    technical_by_symbol=technical_by_symbol,candles_1h_by_symbol=candles_by_symbol,binance_client=binance,
                    **({"telegram_client":telegram_client} if telegram_client is not None else {}))
            except Exception as exc:
                log.error("TIMEOUT_MAINTENANCE_INCOMPLETE_AFTER_BINANCE_ABORT: %s",type(exc).__name__)
        raise

    # Empty results/rows prohibit new entries and reversals. _collect_notifications
    # still evaluates persisted ACTIVE states for their own 1H invalidation levels.
    notifications = _collect_notifications(
        [], [], settings, store, False, False,
        technical_by_symbol=technical_by_symbol,
        candles_1h_by_symbol=candles_by_symbol,
        binance_client=binance,
        **({"telegram_client":telegram_client} if telegram_client is not None else {}),
    )
    cancellations_checked = sum(_active_chart_usable(item,technical_by_symbol) for item in active_states)
    scanner_cfg = settings.p1.get("scanner", {})
    progress_failed = False
    try:
        progress_records = _record_signal_progress(
            store, (store.active_notification_states(recipient_keys=recipient_keys) + _optional_terminal_progress(store,recipient_keys=recipient_keys)) if hasattr(store,"pending_terminal_progress") else active_states, candles_by_symbol,
            binance_client=binance,
            resolve_ambiguous_with_5m=bool(scanner_cfg.get("resolve_ambiguous_with_5m", True)),
        )
    except BinanceScanAbortError:
        raise
    except Exception:
        log.exception("Maintenance analytics unavailable after cancellation checks")
        progress_records = 0
        progress_failed = True
    log.info(
        "Coinalyze timeout maintenance: active_positions=%d cancellations_checked=%d signal_progress_records=%d",
        len(active_states), cancellations_checked, progress_records,
    )
    return {
        "active_positions": len(active_states),
        "cancellations_checked": cancellations_checked,
        "signal_progress_records": int(progress_records),
        "notifications": notifications or [],
        **({"progress_failed": True} if progress_failed else {}),
    }



def _scan_telegram_status(telegram, notifications, research_notifications=(), *, dry_run=False):
    """Expose delivery deferral separately from the market scan's health."""
    if dry_run:
        return {"telegram_status":"DRY_RUN","telegram_retry_after_seconds":None,
                "telegram_next_eligible_at":None,"telegram_delivery_deferred":False}
    if telegram is None:
        return {"telegram_status":"NOT_CONFIGURED","telegram_retry_after_seconds":None,
                "telegram_next_eligible_at":None,"telegram_delivery_deferred":False}
    reasons={"TELEGRAM_COOLDOWN","TELEGRAM_COOLDOWN_PERSIST_FAILED"}
    deferred=any(isinstance(item,dict) and (
        item.get("deferred") or item.get("reason") in reasons
        or (isinstance(item.get("delivery"),dict) and item["delivery"].get("reason") in reasons)
    ) for item in [*notifications,*research_notifications])
    read=getattr(telegram,"cooldown_remaining",None)
    remaining=read() if callable(read) else 0.0
    active=bool(deferred or getattr(telegram,"scan_cooldown_active",False) or remaining>0)
    unknown=bool(getattr(telegram,"cooldown_state_unknown",False) or getattr(telegram,"_retry_persistence_failed",False))
    next_at=None
    if active and not unknown and remaining>0:
        try:
            next_at=(datetime.now(timezone.utc)+timedelta(seconds=remaining)).isoformat()
        except OverflowError:
            unknown=True
    return {"telegram_status":"COOLDOWN_ACTIVE" if active else "READY",
            "telegram_retry_after_seconds":remaining if active and not unknown else None,
            "telegram_next_eligible_at":next_at,"telegram_delivery_deferred":deferred}

def run_scan_once(settings: Settings, *, dry_run: bool | None = None) -> dict[str, Any]:
    scan_started = monotonic()
    use_dry_run = settings.dry_run if dry_run is None else dry_run
    ensure_state_schema(settings.data_dir, create=not use_dry_run)
    store = Store(settings.data_dir, create_files=not use_dry_run)
    run_id = None
    if not use_dry_run:
        pruned = store.prune(
            isolate_analytics=True,
            snapshot_retention_days=30, run_retention_days=90, notification_retention_days=180,
            candidate_observation_retention_days=int(
                getattr(settings, "p1", {}).get("scanner", {}).get("candidate_observation_retention_days", 90)
            ),
            universe_candles_retention_days=int(
                getattr(settings, "p1", {}).get("scanner", {}).get("universe_candles_retention_days", 90)
            ),
        )
        if any(pruned.values()):
            log.info("Persistent state pruned: %s", pruned)
        run_id = store.start_run()
    try:
        cooldown_remaining = store.binance_cooldown_remaining()
        if cooldown_remaining > 0:
            raise BinanceCooldownActiveError(
                f"Persisted Binance Retry-After cooldown is active for another {cooldown_remaining:.1f}s; "
                "skipping the scan to avoid extending an IP ban.",
                retry_after_seconds=cooldown_remaining,
            )
        telegram_shared = (_telegram_for_scan(settings,store)
                           if not use_dry_run and getattr(settings,"telegram_bot_token",None)
                           and getattr(settings,"telegram_chat_ids",None) else None)
        try:
            scrape, source_health = _fetch_with_flow_recovery(settings)
        except CoinalyzeError as exc:
            failure = ("COINALYZE_TIMEOUT" if isinstance(exc, CoinalyzeTimeoutError)
                       else "COINALYZE_INCOMPLETE_UNIVERSE" if isinstance(exc, IncompleteUniverseError)
                       else "COINALYZE_SOURCE_ERROR")
            maintenance = _maintain_active_positions_after_coinalyze_timeout(
                settings, store, dry_run=use_dry_run, deadline=scan_started+225.0, telegram_client=telegram_shared,
            )
            delivery_retry = _has_retryable_notification_failures(maintenance.get("notifications", []))
            manual_review_count = _manual_review_notification_count(maintenance.get("notifications", []))
            maintenance["manual_review_required"] = manual_review_count > 0
            maintenance["manual_review_count"] = manual_review_count
            incomplete = (maintenance["cancellations_checked"] < maintenance["active_positions"]
                          or maintenance.get("progress_failed") or delivery_retry or manual_review_count > 0)
            status = f"{failure}_MAINTENANCE_PARTIAL" if incomplete else f"{failure}_MAINTENANCE_OK"
            if incomplete:
                log.warning("%s: checked %s/%s active alerts", status,
                            maintenance["cancellations_checked"], maintenance["active_positions"])
            if run_id is not None:
                store.finish_run(run_id, 0, maintenance["cancellations_checked"], status, str(exc))
            return {
                "status": status,
                "retryable_delivery_failures": delivery_retry,
                "manual_review_required": manual_review_count > 0,
                "manual_review_count": manual_review_count,
                "rows": 0,
                "contract_type": "UNKNOWN",
                "results": [],
                "notifications": maintenance.get("notifications", []),
                "alert_guard": f"{failure}_MAINTENANCE_ONLY",
                "maintenance": maintenance,
                "poll_state_updated": False,
                **_scan_telegram_status(telegram_shared,maintenance.get("notifications",[]),dry_run=use_dry_run),
                "diagnostics_status":"PARTIAL" if incomplete else "COMPLETE",
                "native_outcomes_status":"NOT_ELIGIBLE",
            }
        source_degraded = source_health["status"] == "DEGRADED_FLOW"
        if source_degraded:
            log.warning("COINALYZE_FLOW_DEGRADED: new entries/reversals blocked; "
                        "existing alert checks continue; valid non-flow fields retained: %s", source_health)
        # Compare with prior persisted observation without reading an unrelated
        # account or exposing credentials. The ordinary poll marker remains
        # untouched during a degraded run.
        try:
            if not source_degraded and source_health["status"] == "OK":
                for day in (scrape.fetched_at, scrape.fetched_at - timedelta(days=1)):
                    prior = [r for r in read_candidate_day(store.candidate_observations_dir, day.strftime("%Y-%m-%d"),
                                                              earliest=scrape.fetched_at-timedelta(hours=2), latest=scrape.fetched_at,
                                                              deadline=monotonic()+2.0)
                             if r.get("contract_type") == scrape.contract_type
                             and str(r.get("fetched_at", "")) < scrape.fetched_at.isoformat()]
                    if prior:
                        previous = prior[-1]
                        previous_stats = previous.get("stats") or {}
                        if ((previous.get("source_health") or {}).get("status") == "DEGRADED_FLOW"
                                or (previous_stats.get("row_count", 0) > 0
                                    and (previous_stats.get("f_count") == 0 or previous_stats.get("s_count") == 0))):
                            source_health["status"] = "RECOVERED_FLOW"
                            log.warning("COINALYZE_FLOW_RECOVERED: complete F/S availability restored")
                        break
        except Exception:
            # Optional historical source-health diagnostics must never prevent
            # active lifecycle checks or new entries from a good live table.
            log.exception("Previous flow health diagnostic unavailable")
        # Dry runs use the 4H duplicate-snapshot comparison but never mutate
        # the last-successful-live-poll marker.
        unchanged = (
            store.snapshot_unchanged(scrape.contract_type, scrape.rows)
            if use_dry_run
            else store.poll_unchanged(scrape.contract_type, scrape.rows)
        )
        # Capture the entire observed roster before any optional Binance chart
        # requests; research failure must not stop P1 lifecycle maintenance.
        research_run = None
        research_status = "DISABLED"
        if getattr(settings, "research_enabled", True):
            try:
                from .research_runtime import observe as observe_research
                research_run = observe_research(settings, scrape, source_health,
                    store._canonical_snapshot(scrape.contract_type, scrape.rows), dry_run=use_dry_run, unchanged=unchanged)
                research_status = research_run.evaluation.get("status", "UNKNOWN") if research_run else "UNAVAILABLE"
            except Exception:
                research_status = "OBSERVATION_ERROR"
                log.exception("Research observation failed; research alerts blocked")
        snapshot_cfg = settings.p1.get("scenario", {})
        snapshot_interval_hours = float(snapshot_cfg.get("snapshot_interval_hours", 4.0))
        snapshot_tolerance_minutes = int(snapshot_cfg.get("snapshot_interval_tolerance_minutes", 10))
        snapshot_saved = False
        snapshot_pending = (
            not use_dry_run
            and not source_degraded
            and not unchanged
            and store.snapshot_due(
                scrape.fetched_at,
                interval_hours=snapshot_interval_hours,
                tolerance_minutes=snapshot_tolerance_minutes,
                contract_type=scrape.contract_type,
            )
        )
        # Keep the current due observation separate until all scenario decisions
        # have consumed the preceding committed history. This is required by
        # SHORT E: the live F/S turn-down must not replace the last non-bearish
        # historical row before its historical predicates are checked.
        current_observations: dict[str, dict[str, Any]] = {}
        if snapshot_pending:
            current_observations = {
                row.symbol: {
                    **row.to_dict(),
                    "snapshot_at": scrape.fetched_at.isoformat(),
                    "contract_type": scrape.contract_type,
                }
                for row in scrape.rows
            }
        enriched, stats = analyze_universe(scrape.rows, settings.p1)
        if unchanged:
            stats.warnings.append("No new Coinalyze table data: parsed values fully match the previous saved snapshot")
            log.info("Coinalyze values unchanged vs the previous saved snapshot")
        elif not snapshot_pending:
            stats.warnings.append(
                f"Market values changed, but durable history is sampled every ~{snapshot_interval_hours:g}h; "
                "this poll is not counted as an independent P1 snapshot"
            )
        if scrape.missing_columns:
            stats.warnings.append("Missing recognized optional/required columns: " + ", ".join(scrape.missing_columns))
        if scrape.missing_required_columns:
            stats.warnings.append(
                "Some P1 diagnostic fields are missing; affected scenario checks remain UNKNOWN: "
                + ", ".join(scrape.missing_required_columns)
            )
        if scrape.contract_type == "UNKNOWN":
            stats.warnings.append("Perpetual vs All Contracts could not be verified")
        if source_degraded:
            stats.warnings.append("COINALYZE_FLOW_DEGRADED: no new entries/reversals or independent 4H snapshot")
        elif source_health["status"] == "RECOVERED_FLOW":
            stats.warnings.append("COINALYZE_FLOW_RECOVERED: F/S coverage returned")
        chart_selection = {}
        p1_enabled = getattr(settings, "p1_control_alerts_enabled", True)
        # Disabling new P1 notifications must also remove their optional
        # chart fetches from the research critical path. Non-chart evaluation
        # continues below to preserve the control's diagnostic gate evidence.
        candidate_symbols = (_preliminary_candidate_symbols(
            enriched, stats, settings, store, contract_type=scrape.contract_type,
            as_of=scrape.fetched_at, current_observations=current_observations,
            selection_diagnostics=chart_selection,
        ) if p1_enabled else set())
        binance = BinanceClient(
            settings.binance_base_url,
            settings.binance_request_interval_sec,
            http_proxy=settings.binance_http_proxy,
            vpn_enabled=settings.binance_vpn_enabled,
        )
        recipient_keys = [
            key for chat_id in settings.telegram_chat_ids
            if (key := _recipient_storage_key(str(chat_id), settings)) is not None
        ]
        active_states_before_scan = store.active_notification_states(
            recipient_keys=recipient_keys
        )
        terminal_pending=_optional_terminal_progress(store,recipient_keys=recipient_keys)
        # Active notification event groups use Coinalyze symbols, while
        # their ``pair`` field stores the resolved Binance USD-M symbol.
        active_coinalyze_symbols = {
            str(item.get("event_group") or "").split("|", 1)[0].upper()
            for item in active_states_before_scan + terminal_pending
            if str(item.get("event_group") or "").split("|", 1)[0]
        }
        terminal_symbols={str(item.get("event_group") or "").split("|",1)[0].upper() for item in terminal_pending}
        entry_candidate_symbols=set(candidate_symbols)
        active_pairs_by_symbol: dict[str,set[str]]={}
        for item in active_states_before_scan + terminal_pending:
            symbol=str(item.get("event_group") or "").split("|",1)[0].upper()
            pair=str(item.get("pair") or "").upper()
            if symbol and pair:
                active_pairs_by_symbol.setdefault(symbol,set()).add(pair)
        persisted_pair_keys={pair for pairs in active_pairs_by_symbol.values() for pair in pairs}
        candidate_symbols.update(active_coinalyze_symbols)
        for symbol in active_coinalyze_symbols - terminal_symbols:
            chart_selection.setdefault(symbol, {"status": "ACTIVE_MAINTENANCE"})
        for symbol in terminal_symbols:
            chart_selection[symbol]={"status":"TERMINAL_PROGRESS_PENDING"}
        chart_started = monotonic()
        # Operational deadlines, not signal thresholds: keep time for journal
        # persistence and fresh quotes after the P1 chart pass. Honor both the
        # scan's wall budget and the source-age budget; these do not replace
        # the final post freshness check.
        source_age = max(0.0, (datetime.now(timezone.utc) -
            (scrape.sample_started_at or scrape.fetched_at)).total_seconds())
        source_max_age = min(300.0, float(settings.p1.get("structure", {}).get(
            "max_source_observation_age_seconds", 300.0)))
        source_remaining = max(0.0, source_max_age - source_age)
        chart_deadline = min(scan_started + 180.0, chart_started + max(0.0, source_remaining - 45.0))
        binance.optional_deadline = chart_deadline
        chart_budget_incomplete = False
        chart_settings = copy(settings)
        chart_settings.p1 = {**settings.p1, "scanner": {**settings.p1.get("scanner", {}), "fetch_15m_context": False}}
        technical_by_symbol: dict[str, dict[str, Any]] = {}
        candles_1h_by_symbol: dict[str, list[Candle]] = {}
        # Active/terminal maintenance does not consume source-age-limited
        # new-entry budget. Fetch the exact recorded contracts first under the
        # scan's absolute operational cap; only then evaluate fresh candidates.
        legacy_active_without_pair=active_coinalyze_symbols-set(active_pairs_by_symbol)
        ordered_candidates = sorted(entry_candidate_symbols | legacy_active_without_pair,
                                    key=lambda x:(x.upper() not in active_coinalyze_symbols,x))
        try:
            active_deadline=min(scan_started+225.0,chart_started+60.0)
            binance.optional_deadline=active_deadline
            for symbol,pairs in sorted(active_pairs_by_symbol.items()):
                for pair in sorted(pairs):
                    if monotonic() >= active_deadline:
                        chart_selection.setdefault(symbol,{})["active_status"]="ACTIVE_CHART_BUDGET_EXHAUSTED"
                        continue
                    if pair in technical_by_symbol:
                        technical,outcome_candles=technical_by_symbol[pair],candles_1h_by_symbol[pair]
                    else:
                        try:
                            technical,outcome_candles=_fetch_active_pair_history(binance,pair)
                        except BinanceScanAbortError:
                            raise
                        except Exception as exc:
                            chart_selection.setdefault(symbol,{})["active_status"]="ACTIVE_PAIR_HISTORY_UNAVAILABLE"
                            log.warning("Persisted active pair history unavailable for %s (%s)",pair,type(exc).__name__)
                            continue
                        technical_by_symbol[pair]=technical
                        candles_1h_by_symbol[pair]=outcome_candles
                    if len(pairs)==1 and symbol not in entry_candidate_symbols and (symbol==pair or symbol not in persisted_pair_keys):
                        technical_by_symbol[symbol]=technical
                        candles_1h_by_symbol[symbol]=outcome_candles
            binance.optional_deadline=chart_deadline
            for index, symbol in enumerate(ordered_candidates, start=1):
                if monotonic() >= chart_deadline:
                    chart_budget_incomplete = True
                    for omitted in ordered_candidates[index-1:]:
                        chart_selection.setdefault(omitted,{})["status"]="CHART_BUDGET_EXHAUSTED"
                    break
                log.info("Fetching candles for chart candidate %d/%d: %s", index, len(candidate_symbols), symbol)
                if symbol.upper() in active_coinalyze_symbols:
                    technical = _technical_for_symbol(
                        binance, symbol, chart_settings, include_outcome_history=True
                    )
                else:
                    # Keep the established call shape for the common path and
                    # existing integrations that wrap this function.
                    technical = _technical_for_symbol(binance, symbol, chart_settings)
                outcome_candles = technical.pop("_candles_1h", [])
                resolved_pair = str(technical.get("binance_symbol") or "").upper()
                active_pair_key_conflict = symbol.upper() != resolved_pair and symbol.upper() in persisted_pair_keys
                if not active_pair_key_conflict:
                    candles_1h_by_symbol[symbol.upper()] = outcome_candles
                if resolved_pair and symbol.upper() in active_coinalyze_symbols:
                    # Keep verified exact active series if a failed/empty
                    # candidate re-fetch returns no candles.
                    if outcome_candles or resolved_pair not in candles_1h_by_symbol:
                        candles_1h_by_symbol[resolved_pair] = outcome_candles
                    if outcome_candles or resolved_pair not in technical_by_symbol:
                        technical_by_symbol[resolved_pair] = technical
                # A logical symbol can coincide with a persisted pair; avoid
                # overwriting that exact history with another instrument.
                if not active_pair_key_conflict:
                    technical_by_symbol[symbol] = technical
                else:
                    chart_selection.setdefault(symbol,{})["status"]="CHART_PAIR_CONFLICT"
                if monotonic() >= chart_deadline:
                    chart_budget_incomplete = True
                    chart_selection.setdefault(symbol,{})["status"]="CHART_BUDGET_EXHAUSTED"
                    for omitted in ordered_candidates[index:]:
                        chart_selection.setdefault(omitted,{})["status"]="CHART_BUDGET_EXHAUSTED"
                    break
        except BinanceScanAbortError:
            if active_states_before_scan and technical_by_symbol and not use_dry_run:
                # Earlier active-chart results remain usable; no new entries are
                # permitted from an incomplete chart pass.
                try:
                    _collect_notifications([], [], settings, store, False, False,
                        technical_by_symbol=technical_by_symbol,
                        candles_1h_by_symbol=candles_1h_by_symbol, binance_client=binance,
                        **({"telegram_client":telegram_shared} if telegram_shared is not None else {}))
                except Exception as exc:
                    log.error("PARTIAL_MAINTENANCE_INCOMPLETE_AFTER_BINANCE_ABORT: %s", type(exc).__name__)
            raise
        # Preserve a separate bounded window for guarded Telegram quote
        # preparation. Never use a fresh deadline as proof data is fresh.
        binance.optional_deadline = min(scan_started + 225.0, chart_started + source_remaining)
        if chart_budget_incomplete:
            stats.warnings.append("P1 chart request budget exhausted; new P1 alerts suppressed, active checks and research continue independently")
            log.warning("P1_CHART_BUDGET_EXHAUSTED: processed=%d/%d",len(technical_by_symbol),len(candidate_symbols))
        chart_ready = sum(
            isinstance(item.get("last_closed_1h"), dict)
            and isinstance((context := item.get("context_4h")), dict)
            and isinstance(context.get("ema20"), (int, float))
            and isinstance(context.get("ema50"), (int, float))
            for item in (technical_by_symbol.get(symbol,{}) for symbol in ordered_candidates)
        )
        if chart_ready < len(ordered_candidates):
            stats.warnings.append(
                f"Incomplete Binance chart coverage: {chart_ready}/{len(ordered_candidates)} candidates "
                "have both 1H and 4H context; candidates without a fresh closed 1H candle cannot trigger entry alerts"
            )

        results: list[ScenarioResult] = []
        source_rows_by_symbol = {r.symbol: Store._row_payload(r) for r in scrape.rows}
        source_poll_hash = store._canonical_snapshot(scrape.contract_type,scrape.rows)
        source_start_ms = int((scrape.sample_started_at or scrape.fetched_at).timestamp()*1000)
        for row in enriched:
            # Use only durable observations for multi-snapshot patterns. An
            # unchanged Coinalyze poll is deliberately not a new independent sample.
            history = store.recent_symbol_history(row.symbol, limit=100, contract_type=scrape.contract_type)
            if not store.symbol_history_is_current(row.symbol, contract_type=scrape.contract_type):
                history = []
            spot_sequence = store.spot_sequence_status(
                row.symbol,
                required=int(settings.p1.get("scenario", {}).get("spot_accumulation_required_snapshots", 3)),
                interval_hours=float(settings.p1.get("scenario", {}).get("snapshot_interval_hours", 4.0)),
                tolerance_minutes=int(settings.p1.get("scenario", {}).get("spot_accumulation_snapshot_tolerance_minutes", 30)),
                as_of=scrape.fetched_at,
                contract_type=scrape.contract_type,
                current_observation=current_observations.get(row.symbol),
            )
            technical = {"spot_sequence_ok": spot_sequence, **technical_by_symbol.get(row.symbol, {})}
            scenario_results = evaluate_scenarios(
                row, stats, settings.p1, technical=technical, history=history, as_of=scrape.fetched_at
            )
            for scenario_result in scenario_results:
                # Preserve both global diagnostics (order book/context) and scenario-specific predicates.
                scenario_result.technical = {**technical, **scenario_result.technical,
                    "coinalyze_sample_started_at_ms":source_start_ms,
                    "source_poll_hash":source_poll_hash,
                    "source_row_at_decision":source_rows_by_symbol.get(row.symbol)}
            results.extend(scenario_results)

        if snapshot_pending:
            quality_assessments = {
                item.market.symbol: {
                    "quality_clean": not item.quality_flags,
                    "quality_flags": list(item.quality_flags),
                    "oi_vol_ratio": item.market.oi_vol_ratio,
                    "vol_mktcap_ratio": item.market.vol_mktcap_ratio,
                    "oi_mktcap_ratio": item.market.oi_mktcap_ratio,
                    "diagnostic_notes": list(item.diagnostic_notes),
                }
                for item in enriched
            }
            store.add_snapshot(
                scrape.fetched_at, scrape.contract_type, scrape.rows,
                quality_assessments=quality_assessments,
            )
            snapshot_saved = True

        scanner_cfg = settings.p1.get("scanner", {})

        allowed, guard_reason = _can_send_alerts(scrape, settings)
        if source_degraded:
            allowed, guard_reason = False, "COINALYZE_FLOW_DEGRADED"
        # A fresh closed Binance 1H candle can confirm a new trigger even when
        # Coinalyze ratios are unchanged. Event identity and active lifecycle
        # state provide idempotency; unchanged polls still do not create 4H
        # history snapshots or advance the last-successful-poll marker.
        entry_allowed = allowed
        if unchanged:
            stats.warnings.append("Coinalyze values unchanged; fresh 1H Binance confirmations remain eligible, event deduplication is active")
        if not entry_allowed:
            log.warning("New position-entry notifications blocked: %s", guard_reason)
        # Only a successfully journalled research decision may be delivered.
        research_notifications = []
        research_delivery_allowed = False
        if research_run is not None:
            try:
                from .research_runtime import persist_decisions as persist_research_decisions
                persist_research_decisions(research_run, results, dry_run=use_dry_run)
                research_delivery_allowed = bool(entry_allowed and not use_dry_run and not source_degraded
                    and research_run.candidates and getattr(settings, "research_telegram_enabled", True))
            except Exception:
                research_status = "DECISION_PERSIST_ERROR"
                log.exception("Research decision persistence failed; research alerts blocked")
        notifications = _collect_notifications(
            results,
            enriched,
            settings,
            store,
            entry_allowed and p1_enabled and not chart_budget_incomplete,
            use_dry_run,
            fetched_at=scrape.fetched_at,
            contract_type=scrape.contract_type,
            technical_by_symbol=technical_by_symbol,
            candles_1h_by_symbol=candles_1h_by_symbol,
            binance_client=binance,
            **({"telegram_client":telegram_shared} if telegram_shared is not None else {}),
        )
        optional_binance_aborted = False
        if research_delivery_allowed and telegram_shared is not None:
            try:
                from .research_runtime import deliver as deliver_research
                research_notifications = deliver_research(research_run, settings, telegram_shared, binance,
                    dry_run=use_dry_run, allowed=entry_allowed)
                if research_notifications and all(row.get("status")=="DEFERRED" for row in research_notifications):
                    research_status="TELEGRAM_COOLDOWN"
            except BinanceScanAbortError as exc:
                research_status = "QUOTE_ABORT"
                optional_binance_aborted = True
                _persist_binance_cooldown(store, exc, context="research quote")
                log.warning("Research quote guard stopped; P1 alerts already processed")
            except Exception:
                research_status = "DELIVERY_ERROR"
                log.exception("Research delivery failed; P1 alerts already processed")
        decision_completed_at = datetime.now(timezone.utc).isoformat()
        def observation_record(phase, dynamics_by_symbol, market_context_by_symbol):
            # Full universe market telemetry; detailed scenario checks remain
            # limited to near candidates. Separate from independent 4H history.
            max_failed_checks_for_watch = 2
            scenario_gate_summary: dict[str, dict[str, Any]] = {}
            watch_scenarios_by_symbol: dict[str, list[dict[str, Any]]] = {}
            for item in results:
                code = _scenario_code(item.scenario)
                summary = scenario_gate_summary.setdefault(code, {
                    "status_counts": {}, "checks": {},
                })
                status_counts = summary["status_counts"]
                status_counts[item.status] = status_counts.get(item.status, 0) + 1
                for check in item.checks:
                    check_summary = summary["checks"].setdefault(check.name, {
                        "passed": 0, "failed": 0, "unknown": 0,
                    })
                    outcome = "unknown" if check.passed is None else ("passed" if check.passed else "failed")
                    check_summary[outcome] += 1
    
                if item.total_count <= 0 or item.passed_count < item.total_count - max_failed_checks_for_watch:
                    continue
                watch_scenarios_by_symbol.setdefault(item.symbol.upper(), []).append({
                    "scenario": code,
                    "direction": item.direction,
                    "status": item.status,
                    "reason_code": item.reason_code,
                    "diagnostic_status": item.diagnostic_status,
                    "passed": item.passed_count,
                    "total": item.total_count,
                    "unknown": item.unknown_count,
                    "near_candidate": item.near_candidate,
                    "failed_checks": [
                        [check.get("name"), check.get("actual"), check.get("rule")]
                        for check in item.failed_checks
                    ],
                    "unknown_checks": [
                        [check.get("name"), check.get("actual"), check.get("rule")]
                        for check in item.unknown_checks
                    ],
                    "reason": str(item.reason or "")[:400],
                })
    
            observation_symbols: list[dict[str, Any]] = []
            for item in enriched:
                watch_scenarios = watch_scenarios_by_symbol.get(item.market.symbol.upper())
                if not watch_scenarios:
                    watch_scenarios = []
                market_record = item.market.to_dict()
                market_record.pop("raw", None)
                observation_symbols.append({
                    "symbol": item.market.symbol,
                    "chart_selection": chart_selection.get(item.market.symbol,{"status":"NOT_SELECTED"}),
                    "market": market_record,
                    "derived": {
                        "f_adj": item.f_adj, "s_adj": item.s_adj,
                        "f_rank_desc": item.f_rank_desc, "s_rank_desc": item.s_rank_desc,
                        "f_strong_buy": item.f_strong_buy, "f_strong_sell": item.f_strong_sell,
                        "s_strong_buy": item.s_strong_buy, "s_strong_sell": item.s_strong_sell,
                        "flow_rank_certainty": item.flow_rank_certainty,
                        "quality_flags": list(item.quality_flags),
                        "diagnostic_notes": list(item.diagnostic_notes),
                    },
                    "scenarios": watch_scenarios,
                    "market_dynamics": dynamics_by_symbol.get(item.market.symbol.upper()),
                    "market_context": market_context_by_symbol.get(item.market.symbol.upper()),
                    "context_15m": technical_by_symbol.get(item.market.symbol.upper(), {}).get("context_15m"),
                    "context_15m_collected_at": technical_by_symbol.get(item.market.symbol.upper(), {}).get("context_15m_collected_at"),
                })
            return {
                "fetched_at": scrape.fetched_at,
                "diagnostics_collected_at": datetime.now(timezone.utc).isoformat(),
                "diagnostics_phase": phase,
                "decision_completed_at": decision_completed_at,
                "available_at": datetime.now(timezone.utc).isoformat(),
                "contract_type": scrape.contract_type,
                "row_count": len(scrape.rows),
                "watch_symbol_count": len(observation_symbols),
                "universe_coverage": "FULL",
                "source_health": source_health,
                "source_poll_hash":source_poll_hash,
                "coinalyze_sample_started_at_ms":source_start_ms,
                "watch_threshold_max_failed_checks": max_failed_checks_for_watch,
                "coinalyze_unchanged_vs_last_poll": bool(unchanged),
                "independent_4h_snapshot_due": bool(snapshot_pending),
                "snapshot_interval_hours": snapshot_interval_hours,
                "stats": stats.to_dict(),
                "scenario_gate_summary": scenario_gate_summary,
                "symbols": observation_symbols,
            }
    
        if not use_dry_run:
            try:
                store.record_candidate_observation(observation_record("BASE", {}, {}))
            except Exception:
                log.exception("Base observation persistence failed")
        # Outcome measurement is also optional telemetry. Run it only after
        # cancellations/reversals/new alerts have been delivered; its 5m probes
        # must never hold up the live notification path.
        diagnostics_deadline = min(scan_started + 240.0, monotonic() + 60.0)
        binance.optional_deadline = diagnostics_deadline
        active_progress_failed = False
        optional_diagnostics_error=False
        if not use_dry_run and not optional_binance_aborted and (active_states_before_scan or terminal_pending):
            try:
                progress_states=(store.active_notification_states(recipient_keys=recipient_keys)
                    +_optional_terminal_progress(store,recipient_keys=recipient_keys)) if hasattr(store,"pending_terminal_progress") else active_states_before_scan
                _record_signal_progress(
                    store, progress_states, candles_1h_by_symbol,
                    binance_client=binance,
                    resolve_ambiguous_with_5m=bool(scanner_cfg.get("resolve_ambiguous_with_5m", True)),
                )
            except BinanceScanAbortError as exc:
                active_progress_failed = True
                optional_binance_aborted = True
                _persist_binance_cooldown(store, exc, context="signal-progress measurement")
                log.warning("Optional signal-progress measurement stopped after Binance guard: %s", exc)
            except Exception:
                active_progress_failed = True
                log.exception("Optional signal-progress measurement failed; notifications already processed")

        # Native outcome evidence is collected only after all notifications;
        # bounded rotating batches do not enter the signal calculation.
        native_outcomes_status="DISABLED" if use_dry_run or not getattr(settings,"research_native_enabled",True) else (
            "NOT_ELIGIBLE" if research_run is None or research_run.snapshot.get("contract_type")!="PERPETUAL"
            else "DEFERRED")
        if native_outcomes_status=="DEFERRED" and not optional_binance_aborted and monotonic()<diagnostics_deadline:
            try:
                from .research_native import archive_native
                archived=archive_native(research_run,binance,deadline=min(diagnostics_deadline,monotonic()+12.0))
                native_outcomes_status=archived.get("status","PARTIAL") if archived is not None else "NOT_ELIGIBLE"
            except BinanceScanAbortError as exc:
                native_outcomes_status="BINANCE_GUARD"
                optional_binance_aborted = True
                _persist_binance_cooldown(store, exc, context="research native outcomes")
                log.warning("Research native outcome collection suspended by Binance guard")
            except Exception:
                native_outcomes_status="ERROR"
                optional_diagnostics_error=True
                log.exception("Research native outcome evidence incomplete; alerts already processed")
        # Historical universe archiving is deliberately outside the live
        # notification critical path: a slow/ratelimited archive must not delay
        # confirmed alerts, cancellations or reversals.
        if not use_dry_run and not optional_binance_aborted and monotonic() < diagnostics_deadline and bool(scanner_cfg.get("record_universe_candles_1h", True)):
            try:
                _archive_universe_candles_1h(
                    store, binance, enriched, candles_1h_by_symbol, technical_by_symbol,
                    as_of=scrape.fetched_at, deadline=min(diagnostics_deadline, monotonic() + 15.0),
                )
            except BinanceScanAbortError as exc:
                optional_binance_aborted = True
                _persist_binance_cooldown(store, exc, context="universe candle archive")
                log.warning("Optional universe candle archive stopped after Binance guard: %s", exc)
            except Exception:
                optional_diagnostics_error=True
                log.exception("Optional universe candle archive failed; notifications already processed")
        try:
            log.info("Chart through notification duration: %.3fs", monotonic() - chart_started)
            diagnostics_started = monotonic()
            if not use_dry_run and not optional_binance_aborted and monotonic() < diagnostics_deadline and scanner_cfg.get("fetch_15m_context", True):
                cached_15m = _cached_15m_context(store, datetime.now(timezone.utc), scrape.contract_type)
                for symbol, technical in technical_by_symbol.items():
                    if monotonic() >= diagnostics_deadline:
                        break
                    pair = technical.get("binance_symbol")
                    if not pair or not technical.get("last_closed_1h"):
                        continue
                    try:
                        context15 = cached_15m.get(symbol.upper())
                        expected_close = int(datetime.now(timezone.utc).timestamp() * 1000) // 900000 * 900000 - 1
                        if not context15 or context15["context_15m"].get("binance_symbol") != pair.upper() or context15["context_15m"].get("last_closed_close_time_ms") != expected_close:
                            context15 = _optional_15m_context(binance, pair, settings)
                            context15["context_15m_collected_at"] = datetime.now(timezone.utc).isoformat()
                        technical.update(context15)
                        for item in results:
                            if item.symbol.upper() == symbol.upper():
                                item.technical.update(context15)
                    except BinanceScanAbortError as exc:
                        optional_binance_aborted = True
                        _persist_binance_cooldown(store, exc, context="post-notification 15m context")
                        break
            dynamics_by_symbol = {}
            try:
                if monotonic() < diagnostics_deadline:
                    dynamics_by_symbol = build_dynamics(
                    store.candidate_observations_dir, scrape.fetched_at, scrape.contract_type,
                    [{**item.market.to_dict(), "quality_flags": list(item.quality_flags)} for item in enriched],
                    {item.symbol.upper() for item in results if item.near_candidate or item.status.startswith("CONFIRMED_SIGNAL")},
                    min_rank_rows=int(settings.p1.get("thresholds", {}).get("strong_flow_min_rows", 20)), deadline=diagnostics_deadline,
                )
            except Exception:
                optional_diagnostics_error=True
                log.exception("Optional dynamics diagnostics unavailable")
            for item in results:
                if item.symbol.upper() in dynamics_by_symbol:
                    item.technical["market_dynamics"] = dynamics_by_symbol[item.symbol.upper()]

            # Persist only pre-screened/near-confirmation candidates. The evaluation
            # key includes strategy/status/last closed 1H candle, so an unchanged
            # NOT_MET universe never creates 97 x 9 records every five minutes.
            rows_by_symbol = {item.market.symbol: item for item in enriched}
            evaluation_results = [
                item for item in results
                if (
                    item.near_candidate
                    or item.status in {"CONFIRMED_SIGNAL", "CONFIRMED_SIGNAL_WITH_WARNING"}
                    or (item.status == "WAIT_BOUNCE" and _scenario_code(item.scenario) == "SHORT D")
                )
            ]
            evaluation_symbols: list[str] = []
            evaluation_symbol_priority: dict[str, tuple[float, float]] = {}
            max_context = max(0, int(settings.p1.get("scanner", {}).get("market_context_max_candidates", 20)))
            if not use_dry_run:
                for item in evaluation_results:
                    if monotonic() >= diagnostics_deadline:
                        break
                    symbol = item.symbol.upper()
                    row = rows_by_symbol.get(symbol)
                    if row is None:
                        continue
                    last = (technical_by_symbol.get(symbol, {}).get("last_closed_1h") or {})
                    last_open = last.get("open_time_ms") if isinstance(last.get("open_time_ms"), int) else None
                    if last_open is None:
                        # No closed 1H candle means no stable evaluation identity.
                        continue
                    if store.has_signal_evaluation(
                        contract_type=scrape.contract_type,
                        symbol=symbol,
                        scenario=_scenario_code(item.scenario),
                        strategy_version=VERSION,
                        status=item.status,
                        last_closed_1h_open_time_ms=last_open,
                    ):
                        continue
                    evaluation_symbol_priority[symbol] = max(
                        evaluation_symbol_priority.get(symbol, (0.0, 0.0)),
                        (float(row.market.volume24_usd or 0.0), float(row.market.oi_usd or 0.0)),
                    )
                max_context = max(0, int(settings.p1.get("scanner", {}).get("market_context_max_candidates", 20)))
                evaluation_results_by_symbol: dict[str, list[ScenarioResult]] = {}
                for evaluation_item in evaluation_results:
                    evaluation_results_by_symbol.setdefault(evaluation_item.symbol.upper(), []).append(evaluation_item)
                wait_bounce_only = {
                    symbol for symbol, symbol_results in evaluation_results_by_symbol.items()
                    if symbol_results and all(
                        item.status == "WAIT_BOUNCE" and _scenario_code(item.scenario) == "SHORT D"
                        for item in symbol_results
                    )
                }
                evaluation_symbols = sorted(
                    evaluation_symbol_priority,
                    key=lambda symbol: (symbol not in wait_bounce_only, evaluation_symbol_priority[symbol], symbol),
                    reverse=True,
                )[:max_context]

            confirmed_context_symbols = {
                item.symbol.upper() for item in results
                if str(item.status).upper() in {"CONFIRMED_SIGNAL", "CONFIRMED_SIGNAL_WITH_WARNING"}
            }
            if not use_dry_run and confirmed_context_symbols and max_context > 0:
                def _confirmed_context_priority(symbol: str) -> tuple[float, float]:
                    known = evaluation_symbol_priority.get(symbol)
                    if known is not None:
                        return known
                    row = rows_by_symbol.get(symbol)
                    if row is None:
                        return (0.0, 0.0)
                    return (float(row.market.volume24_usd or 0.0), float(row.market.oi_usd or 0.0))

                confirmed_priority = sorted(
                    confirmed_context_symbols,
                    key=lambda symbol: (_confirmed_context_priority(symbol), symbol),
                    reverse=True,
                )
                evaluation_symbols = list(dict.fromkeys([*confirmed_priority, *evaluation_symbols]))[:max_context]

            market_context_by_symbol: dict[str, dict[str, Any]] = {}
            if evaluation_symbols and not optional_binance_aborted:
                spot_client = SpotMarketClient(min_interval_sec=settings.binance_request_interval_sec)
                spot_client.optional_deadline = diagnostics_deadline
                spot_client.rate_limited = store.binance_cooldown_remaining(spot=True) > 0
                for symbol in evaluation_symbols:
                    if monotonic() >= diagnostics_deadline:
                        break
                    futures_symbol = str(technical_by_symbol.get(symbol, {}).get("binance_symbol") or "")
                    if not futures_symbol:
                        market_context_by_symbol[symbol] = {"status": "FUTURES_SYMBOL_UNAVAILABLE"}
                        continue
                    try:
                        market_context_by_symbol[symbol] = _market_context_for_symbol(
                            binance, spot_client, futures_symbol,
                            candles_1h_by_symbol.get(symbol, []), settings,
                        )
                        market_context_by_symbol[symbol]["collected_at"] = datetime.now(timezone.utc).isoformat()
                        if spot_client.retry_after_seconds > 0:
                            store.record_binance_cooldown(spot_client.retry_after_seconds, spot=True)
                            spot_client.retry_after_seconds = 0.0
                    except BinanceScanAbortError as exc:
                        optional_binance_aborted = True
                        market_context_by_symbol[symbol] = {
                            "status": "BINANCE_CONTEXT_ABORT",
                            "futures_symbol": futures_symbol,
                            "error": str(exc)[:300],
                        }
                        if exc.retry_after_seconds is not None and exc.retry_after_seconds > 0:
                            try:
                                store.record_binance_cooldown(exc.retry_after_seconds)
                            except Exception:
                                log.exception("Could not persist Binance cooldown after optional context request")
                        log.error("Optional market-context collection stopped after Binance guard: %s", exc)
                        break
                    except BinanceDataError as exc:
                        market_context_by_symbol[symbol] = {
                            "status": "PARTIAL", "futures_symbol": futures_symbol,
                            "error": str(exc)[:300],
                        }
                    except Exception as exc:
                        market_context_by_symbol[symbol] = {
                            "status": "PARTIAL", "futures_symbol": futures_symbol,
                            "error": str(exc)[:300],
                        }

            for symbol, dynamics in dynamics_by_symbol.items():
                context = market_context_by_symbol.get(symbol) or {}
                a = context.get("oi_change_base_1h_pct")
                b = context.get("oi_change_base_previous_1h_pct")
                acceleration, hypothesis, quality = _oi_flow(
                    context, dynamics["changes"].get("futures_imbalance_4h:30m", {})
                )
                dynamics["oi_base_acceleration_1h_pp"] = acceleration
                dynamics["oi_base_timestamp_ms"] = context.get("oi_latest_timestamp_ms")
                dynamics["oi_context_collected_at"] = context.get("collected_at")
                dynamics["computed_at"] = datetime.now(timezone.utc).isoformat()
                dynamics["oi_acceleration_evidence"] = {"window_status": context.get("oi_window_status"), "current_1h_pct": a, "previous_1h_pct": b, "flow_change": dynamics["changes"].get("futures_imbalance_4h:30m")}
                dynamics["long_hypotheses"]["OI_FLOW_ACCELERATION"] = hypothesis
                dynamics.setdefault("hypothesis_quality", {})["OI_FLOW_ACCELERATION"] = quality
                dynamics.setdefault("formula_variants", {})["OI_FLOW_ACCELERATION"] = "experimental_adjacent_binance_hourly_oi"

            if not use_dry_run:
                for item in evaluation_results:
                    if monotonic() >= diagnostics_deadline:
                        break
                    symbol = item.symbol.upper()
                    row = rows_by_symbol.get(symbol)
                    if row is None:
                        continue
                    last = technical_by_symbol.get(symbol, {}).get("last_closed_1h") or {}
                    if not isinstance(last.get("open_time_ms"), int):
                        continue
                    market_record = row.market.to_dict()
                    market_record.pop("raw", None)
                    scenario_code = _scenario_code(item.scenario)
                    oi_gate_shadow = None
                    if scenario_code in {"SHORT A", "LONG A"}:
                        oi_gate_shadow = _oi_gate_shadow(
                            market_context_by_symbol.get(symbol), symbol,
                            settings.p1.get("thresholds", {}), row.market.oi_chg4h_pct,
                        )
                    try:
                        store.record_signal_evaluation({
                            "contract_type": scrape.contract_type,
                            "symbol": symbol,
                            "scenario": _scenario_code(item.scenario),
                            "strategy_version": VERSION,
                            "status": item.status,
                            "last_closed_1h_open_time_ms": last.get("open_time_ms"),
                            "market_observed_at": scrape.fetched_at.isoformat(),
                            "evaluated_at": datetime.now(timezone.utc).isoformat(),
                            "decision_completed_at": decision_completed_at,
                            "available_at": datetime.now(timezone.utc).isoformat(),
                            "diagnostics_collected_at": datetime.now(timezone.utc).isoformat(),
                            "diagnostics_phase": "POST_NOTIFICATION",
                            "direction": item.direction,
                            "reason": item.reason,
                            "reason_code": item.reason_code,
                            "diagnostic_status": item.diagnostic_status,
                            "failed_checks": list(item.failed_checks),
                            "unknown_checks": list(item.unknown_checks),
                            "summary": item.summary,
                            "checks": [
                                {"name": check.name, "passed": check.passed, "actual": check.actual, "rule": check.rule}
                                for check in item.checks
                            ],
                            "features": market_record,
                            "technical": item.technical,
                            "market_context": market_context_by_symbol.get(symbol),
                            "oi_gate_shadow": oi_gate_shadow,
                            "data_quality": {
                                # Scenario rule UNKNOWNs are deliberately not conflated
                                # with missing optional market-context measurements.
                                "unknown_checks": item.unknown_count,
                                "quality_flags": list(item.quality_flags),
                                **_market_context_quality(market_context_by_symbol.get(symbol)),
                            },
                        })
                    except Exception:
                        log.exception("Signal evaluation persistence failed for %s", symbol)

            if not use_dry_run:
                record = observation_record("POST_NOTIFICATION", dynamics_by_symbol, market_context_by_symbol)
                record["diagnostics_completeness"] = "PARTIAL" if monotonic() >= diagnostics_deadline or optional_binance_aborted else "NOT_EXHAUSTED"
                store.record_candidate_observation(record)

            log.info("Post-notification diagnostics duration: %.3fs", monotonic() - diagnostics_started)
        except Exception:
            optional_diagnostics_error=True
            log.exception("Post-notification diagnostics failed; notifications already processed")
        diagnostics_status=("DISABLED" if use_dry_run else "BINANCE_GUARD" if optional_binance_aborted else
            "PARTIAL" if active_progress_failed or optional_diagnostics_error else
            "DEFERRED" if monotonic()>=diagnostics_deadline else "COMPLETE")
        telegram_summary=_scan_telegram_status(telegram_shared,notifications,research_notifications,dry_run=use_dry_run)
        visible_results = [r for r in results if r.near_candidate or r.status in {"PREPARATION", "WAIT_BOUNCE", "OBSERVATION_AFTER_BOUNCE"}]
        status = "COINALYZE_FLOW_DEGRADED" if source_degraded else "OK"
        if run_id is not None:
            store.finish_run(run_id, len(scrape.rows), len(visible_results), status)
        retryable_delivery_failures = (_has_retryable_notification_failures(notifications)
                                       or telegram_summary["telegram_delivery_deferred"])
        manual_review_count = _manual_review_notification_count(notifications)
        checked_active = sum(_active_chart_usable(active,technical_by_symbol) for active in active_states_before_scan)
        active_maintenance = {
            "active_positions": len(active_states_before_scan),
            "cancellations_checked": checked_active,
            "progress_failed": active_progress_failed,
            "manual_review_required": manual_review_count > 0,
            "manual_review_count": manual_review_count,
            "status": ("PARTIAL" if checked_active < len(active_states_before_scan)
                       or active_progress_failed or retryable_delivery_failures or manual_review_count > 0 else "OK"),
        }
        if retryable_delivery_failures:
            log.warning(
                "Last-poll marker not advanced: at least one notification has a retryable delivery failure"
            )
        poll_state_updated = False
        if (
            not use_dry_run
            and allowed
            and not unchanged
            and not retryable_delivery_failures
            and settings.telegram_bot_token
            and settings.telegram_chat_ids
        ):
            store.record_poll(scrape.contract_type, scrape.rows, polled_at=scrape.fetched_at)
            poll_state_updated = True
        log.info("Scan complete: rows=%d near-scenarios=%d contract=%s", len(scrape.rows), len(visible_results), scrape.contract_type)
        return {
            "status": status,
            "diagnostics_status":diagnostics_status,
            "native_outcomes_status":native_outcomes_status,
            **telegram_summary,
            "source_health": source_health,
            "active_maintenance": active_maintenance,
            "rows": len(scrape.rows),
            "contract_type": scrape.contract_type,
            "missing_columns": scrape.missing_columns,
            "missing_required_columns": scrape.missing_required_columns,
            "no_new_coinalyze_data": unchanged,
            "snapshot_saved": snapshot_saved,
            "stats": stats,
            "results": visible_results,
            "notifications": notifications,
            "research_notifications": research_notifications,
            "research_status": research_status,
            "research_candidates": len(research_run.candidates) if research_run is not None else 0,
            "p1_alert_guard": ("CHART_BUDGET_EXHAUSTED" if chart_budget_incomplete else
                "P1_CONTROL_DISABLED" if not p1_enabled else guard_reason),
            "chart_budget_incomplete": chart_budget_incomplete,
            "retryable_delivery_failures": retryable_delivery_failures,
            "manual_review_required": manual_review_count > 0,
            "manual_review_count": manual_review_count,
            "poll_state_updated": poll_state_updated,
            "alert_guard": guard_reason,
        }
    except BinanceScanAbortError as exc:
        # Cooldown is critical safety state; diagnostic journal failure cannot
        # bypass it or replace the original BinanceScanAbortError.
        if (
            not isinstance(exc, BinanceCooldownActiveError)
            and exc.retry_after_seconds is not None
            and exc.retry_after_seconds > 0
        ):
            try:
                until = store.record_binance_cooldown(exc.retry_after_seconds)
                if until is not None:
                    log.error("Persisted Binance cooldown until %s", until.isoformat())
            except Exception:
                log.exception("Could not persist Binance cooldown; manual review is required")
        if run_id is not None:
            try:
                store.finish_run(run_id, 0, 0, "BINANCE_ABORT", str(exc))
            except Exception as journal_exc:
                log.error("RUN_JOURNAL_INCOMPLETE_AFTER_BINANCE_ABORT: %s", type(journal_exc).__name__)
        log.error("Binance scan aborted: %s", exc)
        raise
    except Exception as exc:
        if run_id is not None:
            store.finish_run(run_id, 0, 0, "FAILED", str(exc))
        log.exception("P1 scan failed")
        raise
