"""Bounded rotating archive of observed USDT-perpetual native market data.

Post-notification collection only.  These are backfill evidence windows, not
features available at the snapshot or executable fills.  Empty/gapped/failed
responses never imply zero returns or zero funding payments.
"""
from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
import math
import logging
import time

from .binance import BinanceScanAbortError

log = logging.getLogger(__name__)

BAR_MS = 300_000
BARS = 48
FUNDING_LOOKBACK_MS = 24 * 60 * 60_000
BUCKETS = 12
MAX_ATTEMPTS = 12
# Legacy 2.0.0 source clients silently collapsed conflicting raw timestamps.
# Only this producer contract attests strict duplicate/identity/window checks.
SOURCE_INTEGRITY_POLICY = "STRICT_RAW_UNIQUENESS_BOUNDS_V1"
BAR_FIELDS = ("open_time_ms", "close_time_ms", "open", "high", "low", "close",
              "volume", "quote_volume", "trades", "taker_buy_base_volume",
              "taker_buy_quote_volume")


def _now():
    return datetime.now(timezone.utc)


def _number(value):
    try:
        return type(value) in (str, int, float) and math.isfinite(float(value))
    except (ValueError, OverflowError):
        return False


def _bar_values(bar, start, end):
    d = asdict(bar)
    a, b = d["open_time_ms"], d["close_time_ms"]
    if (type(a) is not int or type(b) is not int or a % BAR_MS
            or b != a + BAR_MS - 1 or a < start or b > end):
        return None
    if not all(_number(d[k]) and float(d[k]) > 0 for k in ("open", "high", "low", "close")):
        return None
    if (d["high"] < max(d["open"], d["close"], d["low"])
            or d["low"] > min(d["open"], d["close"], d["high"])):
        return None
    if not all(_number(d[k]) and float(d[k]) >= 0 for k in ("volume", "quote_volume")):
        return None
    if type(d["trades"]) is not int or d["trades"] < 0:
        return None
    for buy, total in (("taker_buy_base_volume", "volume"), ("taker_buy_quote_volume", "quote_volume")):
        if d[buy] is not None and (not _number(d[buy]) or not 0 <= d[buy] <= d[total]):
            return None
    return [d[k] for k in BAR_FIELDS]


def _bars(rows, start, end, pair, binance):
    seen = {}
    rejected = 0
    duplicates = []
    for row in rows:
        try:
            values = _bar_values(row, start, end)
        except (KeyError, TypeError, ValueError, OverflowError):
            values = None
        if values is None:
            rejected += 1
        elif values[0] in seen:
            duplicates.append(values[0])
        else:
            seen[values[0]] = values
    for stamp in duplicates:
        # Never choose arbitrarily between two conflicting observations.
        seen.pop(stamp, None)
    opens = sorted(seen)
    missing = [ts for ts in range(start, end + 1, BAR_MS) if ts not in seen]
    meta = getattr(binance, "last_candle_fetch_meta", {}).get((pair, "5m"), {})
    # The public client's indicator-oriented loader drops the prefix before a
    # gap.  Preserve this fact; a later overlapping fetch can repair coverage.
    status = "COMPLETE" if not (missing or rejected or duplicates or meta.get("gap_truncated")
                                or meta.get("raw_valid_count", len(opens)) != len(opens)) else "PARTIAL"
    if not opens:
        status = "UNKNOWN"
    return {"status": status, "available_at": _now().isoformat(),
            "observed_count": len(opens), "missing_open_times_ms": missing,
            "rejected": rejected, "duplicate_open_times_ms": sorted(set(duplicates)),
            "fetch_meta": meta, "bars": [seen[ts] for ts in opens]}


def _funding(rows, start, end, pair):
    seen = {}
    rejected = 0
    duplicates = []
    unknown_mark = []
    for row in rows:
        if not isinstance(row, dict):
            rejected += 1
            continue
        stamp = row.get("fundingTime")
        rate = row.get("fundingRate")
        mark = row.get("markPrice")
        if (row.get("symbol") != pair or type(stamp) is not int or not start <= stamp <= end
                or not _number(rate)):
            rejected += 1
            continue
        if stamp in seen:
            duplicates.append(stamp)
            continue
        if not _number(mark) or float(mark) <= 0:
            unknown_mark.append(stamp)
        # Exact rate and markPrice strings from the exchange client; in
        # particular, do not use Coinalyze displayed funding or an assumed 8h schedule.
        seen[stamp] = {"symbol": pair, "fundingTime": stamp, "fundingRate": rate,
                       "markPrice": mark if _number(mark) and float(mark)>0 else None, "rateType": row.get("rateType")}
    for stamp in duplicates:
        seen.pop(stamp, None)
    status = "RETURNED" if seen else "EMPTY_RETURNED"
    if rejected or duplicates or unknown_mark:
        status = "PARTIAL" if seen else "UNKNOWN"
    return {"status": status, "available_at": _now().isoformat(),
            "observed_count": len(seen), "rejected": rejected,
            "duplicate_funding_times_ms": sorted(set(duplicates)),
            "unknown_mark_price_times_ms": sorted(unknown_mark),
            "coverage_verified": False,  # API response ≠ independently verified settlement schedule.
            "settlements": [seen[ts] for ts in sorted(seen)]}


def _unknown(reason, *, at=None, **extra):
    return {"status": "UNKNOWN", "reason": reason, "available_at": at, **extra}


def archive_native(run, binance, *, deadline):
    """Archive one deterministic bucket; return saved stage or None for ineligible scope.

    The caller invokes this after notifications.  Both the caller's monotonic
    deadline and the existing Binance optional request deadline are respected.
    An abort is persisted as partial evidence before re-raising to the caller.
    """
    if (run is None or not run.clock_id or run.snapshot.get("contract_type") != "PERPETUAL"
            or run.snapshot.get("universe_coverage") != "FULL"):
        return None
    previous = next(run.history.iter_decisions(clock_id=run.clock_id, stage="native_outcomes"), None)
    if previous is not None:
        return previous["decisions"]
    sample = run.sample_started_at
    if sample.tzinfo is None or sample.utcoffset() is None:
        raise ValueError("Native archive requires timezone-aware sample_started_at")
    # Anchor to the sampled clock, not the later wall time after notification.
    cutoff = min(int(sample.timestamp() * 1000), int(_now().timestamp() * 1000)) // BAR_MS * BAR_MS
    start, end = cutoff - BARS * BAR_MS, cutoff - 1
    funding_start = cutoff - FUNDING_LOOKBACK_MS
    bucket = cutoff // BAR_MS % BUCKETS
    roster = sorted({str(item["symbol"]).strip().upper() for item in run.snapshot["symbols"]
                     if isinstance(item, dict) and isinstance(item.get("symbol"), str) and item["symbol"].strip()})
    selected = [symbol for idx, symbol in enumerate(roster) if idx % BUCKETS == bucket]
    started = _now().isoformat()
    result = {"schema_version": 1, "source": "BINANCE_USDM_USDT_PERPETUAL_PUBLIC",
              "scope": "ROTATING_BUCKET_OF_FULL_OBSERVED_ROSTER",
              "source_integrity_policy": SOURCE_INTEGRITY_POLICY,
              "use": "OUTCOME_BACKFILL_ONLY_NOT_SIGNAL_INPUT",
              "sample_started_at": sample.isoformat(), "cutoff_ms": cutoff,
              "started_at": started, "rotation_buckets": BUCKETS,
              "rotation_bucket": bucket, "roster_size": len(roster), "selected_count": len(selected),
              "max_symbol_attempts": MAX_ATTEMPTS, "attempted_count": 0,
              "bar_fields": list(BAR_FIELDS), "bars_expected_per_symbol": BARS,
              "bars_start_ms": start, "bars_end_ms_inclusive": end,
              "funding_start_ms": funding_start, "funding_end_ms_inclusive": end,
              "symbols": [], "status": "COMPLETED"}
    last_deadline = getattr(binance, "optional_deadline", None)
    effective_deadline = min(deadline, last_deadline) if last_deadline is not None else deadline
    binance.optional_deadline = effective_deadline
    abort = None
    try:
        for idx, symbol in enumerate(selected):
            item = {"symbol": symbol, "pair": None, "attempted": False,
                    "candles": _unknown("NOT_REQUESTED"), "funding": _unknown("NOT_REQUESTED")}
            result["symbols"].append(item)
            reason = ("BINANCE_ABORT" if abort is not None else "ATTEMPT_CAP" if idx >= MAX_ATTEMPTS
                      else "DEADLINE" if time.monotonic() >= effective_deadline else None)
            if reason:
                item["candles"] = _unknown(reason)
                item["funding"] = _unknown(reason)
                continue
            item["attempted"] = True
            result["attempted_count"] += 1
            try:
                pair = binance.resolve_symbol(symbol)
                item["pair"] = pair
            except BinanceScanAbortError as exc:
                abort = exc
                pair = None
                reason = "BINANCE_ABORT"
            except Exception:
                pair = None
                reason = "RESOLUTION_ERROR"
            if not pair:
                item["candles"] = _unknown(reason or "NO_ACTIVE_USDT_PERPETUAL", at=_now().isoformat())
                item["funding"] = _unknown(reason or "NO_ACTIVE_USDT_PERPETUAL", at=_now().isoformat())
                continue
            if time.monotonic() >= effective_deadline:
                item["candles"] = _unknown("DEADLINE")
                item["funding"] = _unknown("DEADLINE")
                continue
            try:
                candles = binance.fetch_candles(pair, "5m", limit=BARS, start_time_ms=start,
                                               end_time_ms=end, min_candles=1, allow_stale=True)
                item["candles"] = _bars(candles, start, end, pair, binance)
            except BinanceScanAbortError as exc:
                abort = exc
                item["candles"] = _unknown("BINANCE_ABORT", at=_now().isoformat())
            except Exception:
                item["candles"] = _unknown("CANDLE_FETCH_ERROR", at=_now().isoformat())
            if abort is not None or time.monotonic() >= effective_deadline:
                item["funding"] = _unknown("BINANCE_ABORT" if abort is not None else "DEADLINE")
                continue
            try:
                funding = binance.fetch_funding_rate_history(pair, limit=200, start_time_ms=funding_start,
                                                             end_time_ms=end)
                item["funding"] = _funding(funding, funding_start, end, pair)
            except BinanceScanAbortError as exc:
                abort = exc
                item["funding"] = _unknown("BINANCE_ABORT", at=_now().isoformat())
            except Exception:
                item["funding"] = _unknown("FUNDING_FETCH_ERROR", at=_now().isoformat())
    finally:
        binance.optional_deadline = last_deadline
        result["finished_at"] = _now().isoformat()
        result["status"] = ("ABORTED" if abort is not None else "PARTIAL" if any(
            x["candles"]["status"] != "COMPLETE" or x["funding"]["status"] != "RETURNED"
            for x in result["symbols"]) else "COMPLETED")
        # Save even if no selected request fits the budget or Binance aborted.
        try:
            run.history.record_decisions(run.clock_id, result, decided_at=_now(), stage="native_outcomes")
        except Exception as exc:
            if abort is None:
                raise
            # A local disk/merge failure cannot erase the exchange's cooldown
            # signal or allow further requests. The partial archive may be
            # missing; the orchestrator must still receive the original abort.
            log.error("NATIVE_OUTCOMES_JOURNAL_INCOMPLETE_AFTER_BINANCE_ABORT: %s", type(exc).__name__)
    if abort is not None:
        raise abort
    return result
