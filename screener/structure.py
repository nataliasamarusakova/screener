from __future__ import annotations

import math
from typing import Any

from .models import Candle


def atr(candles: list[Candle], period: int = 14) -> float | None:
    if len(candles) < period + 1:
        return None
    true_ranges: list[float] = []
    for i in range(1, len(candles)):
        current = candles[i]
        previous_close = candles[i - 1].close
        true_ranges.append(max(current.high - current.low, abs(current.high - previous_close), abs(current.low - previous_close)))
    sample = true_ranges[-period:]
    return sum(sample) / len(sample) if sample else None


def _close_position(candle: Candle) -> float | None:
    candle_range = candle.high - candle.low
    if not math.isfinite(candle_range) or candle_range <= 0:
        return None
    return (candle.close - candle.low) / candle_range


def _has_unbroken_higher_pivot(
    candles: list[Candle], pivots: list[tuple[int, float]], pivot_idx: int, level: float
) -> bool:
    """Return True when a newer, higher swing high still caps the market."""
    for later_idx, later_level in pivots:
        if later_idx <= pivot_idx or later_level <= level:
            continue
        if not any(candle.close > later_level for candle in candles[later_idx + 1:]):
            return True
    return False


def confirmed_pivots(
    candles: list[Candle], left: int = 2, right: int = 2, lookback: int = 60
) -> tuple[list[tuple[int, float]], list[tuple[int, float]]]:
    """Return confirmed (index, price) swing highs/lows; right-side bars confirm a pivot."""
    if left < 1 or right < 1:
        raise ValueError("left and right pivot windows must both be >= 1")
    if len(candles) < left + right + 3:
        return [], []
    start = max(left, len(candles) - lookback)
    highs: list[tuple[int, float]] = []
    lows: list[tuple[int, float]] = []
    last_confirmable = len(candles) - right
    for i in range(start, last_confirmable):
        left_slice = candles[i - left:i]
        right_slice = candles[i + 1:i + right + 1]
        if len(left_slice) != left or len(right_slice) != right:
            continue
        current = candles[i]
        if current.high > max(c.high for c in left_slice) and current.high >= max(c.high for c in right_slice):
            highs.append((i, current.high))
        if current.low < min(c.low for c in left_slice) and current.low <= min(c.low for c in right_slice):
            lows.append((i, current.low))
    return highs, lows


def higher_low(
    candles: list[Candle], left: int = 2, right: int = 2, lookback: int = 60,
    *, max_age_bars: int = 24, min_rise_atr: float = 0.25,
    max_extension_atr: float = 2.0,
) -> dict[str, Any]:
    """Confirm a higher low only while its latest pivot remains recent and unbroken.

    ``max_age_bars`` is measured from the pivot candle to the latest closed 1H
    candle. The default 24 bars prevents a pre-existing swing from validating a
    fresh setup a day or more after that structure formed.
    """
    if isinstance(max_age_bars, bool) or not isinstance(max_age_bars, int) or max_age_bars < 1:
        raise ValueError("max_age_bars must be a positive integer")
    if not math.isfinite(float(min_rise_atr)) or min_rise_atr < 0:
        raise ValueError("min_rise_atr must be a finite non-negative number")
    if not math.isfinite(float(max_extension_atr)) or max_extension_atr <= 0:
        raise ValueError("max_extension_atr must be a finite positive number")
    _, lows = confirmed_pivots(candles, left, right, lookback)
    if len(lows) < 2:
        return {"confirmed": False, "reason": "Need at least two confirmed 1H swing lows", "pivot_lows": [x[1] for x in lows]}
    previous, latest = lows[-2], lows[-1]
    later_candles = candles[latest[0] + 1:]
    invalidated = any(candle.low < latest[1] for candle in later_candles)
    age_bars = len(candles) - 1 - latest[0]
    stale = age_bars > max_age_bars
    if invalidated:
        return {
            "confirmed": False,
            "reason": "Latest confirmed swing low was invalidated by a later 1H wick below the pivot",
            "previous_low": previous[1],
            "latest_low": latest[1],
            "age_bars": age_bars,
            "max_age_bars": max_age_bars,
        }
    if stale:
        return {
            "confirmed": False,
            "reason": f"Latest confirmed swing low is stale ({age_bars} bars; maximum {max_age_bars})",
            "previous_low": previous[1],
            "latest_low": latest[1],
            "age_bars": age_bars,
            "max_age_bars": max_age_bars,
        }
    volatility = atr(candles)
    if volatility is None or not math.isfinite(volatility) or volatility <= 0:
        return {
            "confirmed": False,
            "reason": "Insufficient/invalid candles to assess higher-low size and extension",
            "previous_low": previous[1],
            "latest_low": latest[1],
            "age_bars": age_bars,
            "max_age_bars": max_age_bars,
        }
    rise = latest[1] - previous[1]
    minimum_rise = volatility * min_rise_atr
    extension = candles[-1].close - latest[1]
    extension_atr = extension / volatility
    close_position = _close_position(candles[-1])
    current_reaction = (
        candles[-1].close > candles[-1].open
        or (close_position is not None and close_position >= 0.5)
    )
    materially_higher = rise >= minimum_rise
    not_extended = 0 <= extension_atr <= max_extension_atr
    confirmed = materially_higher and not_extended and current_reaction
    if not materially_higher:
        reason = f"Higher low is too small ({rise:.6g}; minimum {minimum_rise:.6g}, {min_rise_atr:g} ATR)"
    elif not not_extended:
        reason = f"Price is too extended from the higher-low invalidation ({extension_atr:.2f} ATR; maximum {max_extension_atr:g})"
    elif not current_reaction:
        reason = "Latest closed 1H candle has not shown a bullish reaction from the higher low"
    elif confirmed:
        reason = "Latest confirmed swing low is materially higher, recent, wick-unbroken and not overextended"
    else:
        reason = "Latest confirmed swing low is not higher"
    return {
        "confirmed": confirmed,
        "reason": reason,
        "previous_low": previous[1],
        "latest_low": latest[1],
        "previous_open_time_ms": candles[previous[0]].open_time_ms,
        "latest_open_time_ms": candles[latest[0]].open_time_ms,
        # Keep the pivot's open time for structure diagnostics. The setup is not
        # knowable until the right-side confirmation candle closes, so the close
        # timestamp is the event anchor used for identity and re-entry cooldown.
        "confirmation_open_time_ms": candles[latest[0] + right].open_time_ms,
        "confirmation_close_time_ms": candles[latest[0] + right].close_time_ms,
        "age_bars": age_bars,
        "max_age_bars": max_age_bars,
        "rise": rise,
        "minimum_rise": minimum_rise,
        "atr14": volatility,
        "extension_atr": extension_atr,
        "max_extension_atr": max_extension_atr,
        "current_reaction": current_reaction,
    }


def breakout_and_retest(
    candles: list[Candle],
    side: str,
    *,
    left: int = 2,
    right: int = 2,
    lookback: int = 60,
    retest_lookback: int = 8,
    retest_max_age_bars: int = 3,
    atr_tolerance: float = 0.25,
    max_extension_atr: float = 2.0,
    adverse_body_ratio: float = 0.50,
    adverse_close_position: float = 0.33,
    long_pivot_policy: str = "nearest_resistance_room",
) -> dict[str, Any]:
    """Confirm a recent breakout, then a retest that has not been invalidated.

    The state machine is important: after a valid retest, any later 1H close
    back through the level invalidates that setup. A subsequent re-break must
    produce a *new* retest; the old retest cannot become valid again merely
    because price later returns to the breakout side.
    """
    side = side.upper()
    if side not in {"LONG", "SHORT"}:
        return {"confirmed": False, "reason": f"Unsupported breakout side: {side}"}
    highs, lows = confirmed_pivots(candles, left, right, lookback)
    pivots = highs if side == "LONG" else lows
    if not pivots:
        return {"confirmed": False, "reason": f"No confirmed 1H swing {'high' if side == 'LONG' else 'low'}"}
    volatility = atr(candles)
    if volatility is None or not math.isfinite(volatility) or volatility <= 0:
        return {
            "confirmed": False,
            "reason": "Insufficient/invalid candles to calculate ATR",
            "level": pivots[-1][1],
            "level_open_time_ms": candles[pivots[-1][0]].open_time_ms,
            "invalidation_rule": "LONG: 1H close below level" if side == "LONG" else "SHORT: 1H close above level",
        }

    if isinstance(retest_max_age_bars, bool) or not isinstance(retest_max_age_bars, int) or retest_max_age_bars < 0:
        return {"confirmed": False, "reason": "Invalid retest_max_age_bars setting; expected a non-negative integer"}
    if not math.isfinite(float(max_extension_atr)) or max_extension_atr <= 0:
        return {"confirmed": False, "reason": "Invalid maximum retest extension ATR setting"}
    if long_pivot_policy not in {"pre_breakout_only", "nearest_resistance_room", "disabled"}:
        return {"confirmed": False, "reason": "Invalid LONG pivot policy"}
    if not 0 < float(adverse_body_ratio) <= 1 or not 0 < float(adverse_close_position) < 0.5:
        return {"confirmed": False, "reason": "Invalid adverse retest candle thresholds"}
    tolerance_factor = max(0.0, float(atr_tolerance))
    last_index = len(candles) - 1
    safe_retest_lookback = max(1, int(retest_lookback))
    earliest_retest = max(0, last_index - safe_retest_lookback + 1)
    stale_retest_result: dict[str, Any] | None = None
    # A historical retest cannot be made valid (or invalid) by volatility
    # observed on later candles.  ATR(candles) is still appropriate for the
    # *current* extension/entry checks, but the touch must use ATR as of its
    # own close.  ATR14 uses 14 true ranges plus the preceding close, so the
    # last 15 candles at that index are equivalent to its entire prefix.
    # Cache by index because several candidate pivots can inspect that bar.
    retest_atrs: dict[int, float | None] = {last_index: volatility}

    def retest_atr_at(index: int) -> float | None:
        if index not in retest_atrs:
            retest_atrs[index] = atr(candles[max(0, index - 14):index + 1])
        return retest_atrs[index]

    def is_breakout_close(close: float, level: float) -> bool:
        return close > level if side == "LONG" else close < level

    def is_invalidation_close(close: float, level: float) -> bool:
        return close < level if side == "LONG" else close > level

    def retest_holds(index: int, level: float) -> bool:
        candle = candles[index]
        close_position = _close_position(candle)
        if close_position is None:
            return False
        retest_atr = retest_atr_at(index)
        if retest_atr is None or not math.isfinite(retest_atr) or retest_atr <= 0:
            return False
        tolerance = retest_atr * tolerance_factor
        if side == "LONG":
            touched = candle.low <= level + tolerance and candle.low >= level - 2 * tolerance
            reaction = candle.close > candle.open or close_position >= 0.5
            return touched and candle.close > level and reaction
        touched = candle.high >= level - tolerance and candle.high <= level + 2 * tolerance
        reaction = candle.close < candle.open or close_position <= 0.5
        return touched and candle.close < level and reaction

    for pivot_idx, level in reversed(pivots):
        # Note: SHORT breakdown-retests intentionally allow a newer unbroken
        # lower swing low created by the breakdown impulse prior to the retest
        # of the broken support level.
        state = "WAIT_BREAKOUT"
        breakout_idx: int | None = None
        retest_idx: int | None = None

        for index in range(pivot_idx + 1, len(candles)):
            candle = candles[index]
            close = candle.close
            if state == "WAIT_BREAKOUT":
                if is_breakout_close(close, level):
                    state = "WAIT_RETEST"
                    breakout_idx = index
                    retest_idx = None
                continue

            if state == "WAIT_RETEST":
                if breakout_idx is not None and index - breakout_idx > safe_retest_lookback:
                    # An old breakout cannot wait indefinitely for a retest.
                    # Re-arm only after price closes back through the level;
                    # otherwise a sustained move beyond the level would be
                    # misread as a fresh breakout on every later candle.
                    state = "WAIT_BREAKOUT" if is_invalidation_close(close, level) else "WAIT_REARM"
                    breakout_idx = None
                    retest_idx = None
                    continue
                if is_invalidation_close(close, level):
                    # The breakout failed before a retest. A later close back
                    # through the level starts a new breakout attempt.
                    state = "WAIT_BREAKOUT"
                    breakout_idx = None
                    retest_idx = None
                    continue
                if index > (breakout_idx if breakout_idx is not None else index) and retest_holds(index, level):
                    state = "VALID_RETEST"
                    retest_idx = index
                continue

            if state == "WAIT_REARM":
                if is_invalidation_close(close, level):
                    state = "WAIT_BREAKOUT"
                continue

            # A valid retest remains valid only while every later closed 1H
            # candle stays on the breakout side. A fresh touch can renew the
            # retest anchor, but a close beyond the level resets the sequence.
            if is_invalidation_close(close, level):
                state = "WAIT_BREAKOUT"
                breakout_idx = None
                retest_idx = None
            elif (retest_holds(index, level) and breakout_idx is not None
                  and index - breakout_idx <= safe_retest_lookback):
                retest_idx = index

        if state == "VALID_RETEST" and retest_idx is not None and retest_idx >= earliest_retest:
            assert breakout_idx is not None
            if side == "LONG" and long_pivot_policy != "disabled":
                pre_breakout_caps = [
                    (idx, price) for idx, price in highs
                    if idx > pivot_idx and idx < breakout_idx and idx + right <= breakout_idx
                    and price > level
                    and not any(c.close > price for c in candles[idx + 1:])
                ]
                if pre_breakout_caps:
                    if long_pivot_policy == "pre_breakout_only":
                        continue
                    nearest_resistance = min(price for _, price in pre_breakout_caps)
                    if (
                        (nearest_resistance - level) / volatility < 0.5
                        or (nearest_resistance - candles[-1].close) / volatility < 0.5
                    ):
                        continue
            extension_atr = (
                (candles[-1].close - level) / volatility
                if side == "LONG" else (level - candles[-1].close) / volatility
            )
            if extension_atr < 0 or extension_atr > max_extension_atr:
                continue
            retest_age = max(0, last_index - retest_idx)
            retest_atr = retest_atr_at(retest_idx)
            # VALID_RETEST can be reached only through retest_holds().
            assert retest_atr is not None and math.isfinite(retest_atr) and retest_atr > 0
            retest_tolerance = retest_atr * tolerance_factor
            result_details = {
                "side": side,
                "level": level,
                "pivot_open_time_ms": candles[pivot_idx].open_time_ms,
                "atr14": volatility,
                "retest_atr14": retest_atr,
                "tolerance": retest_tolerance,
                "retest_tolerance": retest_tolerance,
                "breakout_open_time_ms": candles[breakout_idx].open_time_ms,
                "retest_open_time_ms": candles[retest_idx].open_time_ms,
                "retest_close_time_ms": candles[retest_idx].close_time_ms,
                "retest_age_bars": retest_age,
                "retest_max_age_bars": retest_max_age_bars,
                "last_close": candles[-1].close,
                "extension_atr": extension_atr,
                "max_extension_atr": max_extension_atr,
            }
            if retest_age > 0:
                latest = candles[-1]
                latest_range = latest.high - latest.low
                latest_body_ratio = abs(latest.close - latest.open) / latest_range if latest_range > 0 else 0.0
                latest_close_position = _close_position(latest)
                adverse_reversal = False
                if latest_close_position is not None and side == "LONG":
                    adverse_reversal = (
                        latest.close < latest.open
                        and latest_body_ratio >= adverse_body_ratio
                        and latest_close_position <= adverse_close_position
                    )
                elif latest_close_position is not None and side == "SHORT":
                    adverse_reversal = (
                        latest.close > latest.open
                        and latest_body_ratio >= adverse_body_ratio
                        and latest_close_position >= 1.0 - adverse_close_position
                    )
                if adverse_reversal:
                    continue
                result_details["latest_candle_body_ratio"] = latest_body_ratio
                result_details["latest_candle_close_position"] = latest_close_position
            if retest_age > retest_max_age_bars:
                # Continue looking at older pivots: one of them may have a more
                # recent valid retest. Keep the best stale candidate for diagnostics.
                if stale_retest_result is None:
                    stale_retest_result = {
                        "confirmed": False,
                        "reason": (
                            f"Retest too old: {retest_age} closed 1H bars; "
                            f"maximum is {retest_max_age_bars}"
                        ),
                        **result_details,
                    }
                continue
            return {
                "confirmed": True,
                "reason": "Closed 1H breakout and directionally valid retest remain within the configured age and ATR extension limits",
                **result_details,
            }

    if stale_retest_result is not None:
        return stale_retest_result

    return {
        "confirmed": False,
        "reason": "No recent breakout with a subsequent retest that remained valid through the latest closed 1H candle",
        "level": pivots[-1][1],
        "level_open_time_ms": candles[pivots[-1][0]].open_time_ms,
        "atr14": volatility,
        "invalidation_rule": "LONG: 1H close below level" if side == "LONG" else "SHORT: 1H close above level",
    }


def bearish_structure_break(
    candles: list[Candle],
    left: int = 2,
    right: int = 2,
    lookback: int = 60,
    *,
    reference_level: float | None = None,
    reference_pivot_open_time_ms: int | None = None,
    reference_break_open_time_ms: int | None = None,
) -> dict[str, Any]:
    """Confirm a close below a selected confirmed swing low.

    When ``reference_level`` is supplied by a confirmed short retest, use that
    exact pivot rather than independently selecting the newest swing low. This
    keeps breakout, retest, invalidation and structure confirmation aligned.
    """
    volatility = atr(candles)
    _, lows = confirmed_pivots(candles, left, right, lookback)
    if not lows:
        return {"confirmed": False, "reason": "No confirmed 1H swing low", "atr14": volatility}

    if reference_pivot_open_time_ms is not None:
        matching_by_time = [
            (idx, price) for idx, price in lows
            if candles[idx].open_time_ms == reference_pivot_open_time_ms
        ]
        if not matching_by_time:
            return {
                "atr14": volatility,
                "confirmed": False,
                "reason": "Short-retest reference pivot is not a confirmed swing low",
                "level": reference_level,
                "pivot_open_time_ms": reference_pivot_open_time_ms,
            }
        pivot_idx, level = matching_by_time[-1]
        if reference_level is not None and not math.isclose(
            float(reference_level), level, rel_tol=1e-9, abs_tol=1e-12
        ):
            return {
                "atr14": volatility,
                "confirmed": False,
                "reason": "Short-retest pivot time and level do not match",
                "level": level,
                "pivot_open_time_ms": reference_pivot_open_time_ms,
            }
    elif reference_level is None:
        pivot_idx, level = lows[-1]
    else:
        try:
            level = float(reference_level)
        except (TypeError, ValueError):
            return {"confirmed": False, "reason": "Invalid short-retest reference level", "atr14": volatility}
        if not math.isfinite(level):
            return {"confirmed": False, "reason": "Invalid short-retest reference level", "atr14": volatility}
        matching = [(idx, price) for idx, price in lows if math.isclose(price, level, rel_tol=1e-9, abs_tol=1e-12)]
        if not matching:
            return {
                "atr14": volatility,
                "confirmed": False,
                "reason": "Short-retest reference level is not a confirmed swing low",
                "level": level,
            }
        pivot_idx, level = matching[-1]

    if len(candles) <= pivot_idx + 1:
        return {
            "atr14": volatility,
            "confirmed": False,
            "reason": "No closed candle after the reference swing low",
            "level": level,
            "last_close": candles[-1].close if candles else None,
        }

    break_indices = [idx for idx in range(pivot_idx + 1, len(candles)) if candles[idx].close < level]
    if reference_break_open_time_ms is not None:
        matching_breaks = [
            idx for idx in break_indices
            if candles[idx].open_time_ms == reference_break_open_time_ms
        ]
        selected_break_idx = matching_breaks[0] if matching_breaks else None
    else:
        selected_break_idx = break_indices[-1] if break_indices else None
    latest_holds_break = candles[-1].close < level
    confirmed = selected_break_idx is not None and latest_holds_break
    return {
        "atr14": volatility,
        "confirmed": confirmed,
        "reason": (
            "A closed 1H candle broke the selected swing low and the latest close remains below it"
            if confirmed
            else "Selected swing low has not been broken and held by the latest 1H close"
        ),
        "level": level,
        "pivot_open_time_ms": candles[pivot_idx].open_time_ms,
        "last_close": candles[-1].close,
        "break_open_time_ms": candles[selected_break_idx].open_time_ms if confirmed and selected_break_idx is not None else None,
    }


def weak_bounce_rejection(
    candles: list[Candle],
    *,
    left: int = 2,
    right: int = 2,
    lookback: int = 60,
    wick_body_ratio: float = 0.75,
    atr_tolerance: float = 0.5,
) -> dict[str, Any]:
    volatility = atr(candles)
    if len(candles) < 24:
        return {"confirmed": False, "reason": "Need 24 closed 1H candles to rule out a fresh 24H low", "atr14": volatility}
    latest_low_24h = min(candle.low for candle in candles[-24:])
    prior_low_24h = min(candle.low for candle in candles[-24:-1])
    if candles[-1].low < prior_low_24h:
        return {
            "atr14": volatility,
            "confirmed": False,
            "reason": "Latest closed 1H candle is making a new 24H low; do not short the low",
            "latest_low_24h": latest_low_24h,
            "prior_low_24h": prior_low_24h,
        }
    highs, _ = confirmed_pivots(candles, left, right, lookback)
    if len(highs) < 2:
        return {"confirmed": False, "reason": "Need two confirmed swing highs to identify a lower high", "candidate_resistance": highs[-1][1] if highs else None, "atr14": volatility}
    previous, latest = highs[-2], highs[-1]
    if latest[1] >= previous[1]:
        return {"confirmed": False, "reason": "Bounce high is not lower than the previous swing high", "candidate_resistance": latest[1], "atr14": volatility}
    if volatility is None:
        return {"confirmed": False, "reason": "Insufficient candles to calculate ATR", "candidate_resistance": latest[1], "atr14": volatility}
    tolerance = volatility * atr_tolerance
    pivot_idx, resistance = latest
    # A swing high stops being valid resistance after any later candle closes
    # above it. A fresh wick rejection cannot resurrect an already-broken level.
    if any(candle.close > resistance for candle in candles[pivot_idx + 1:-1]):
        return {
            "atr14": volatility,
            "confirmed": False,
            "reason": "Selected lower-high resistance was invalidated by an intervening close above it",
            "candidate_resistance": resistance,
            "previous_swing_high": previous[1],
            "latest_swing_high": resistance,
        }
    # Only the latest closed candle can confirm a fresh entry. A rejection
    # from candles[-3] must not survive two subsequent candles that have
    # already moved price materially away from resistance.
    candle = candles[-1]
    body = abs(candle.close - candle.open)
    upper_wick = candle.high - max(candle.open, candle.close)
    wick_ok = upper_wick >= max(body * wick_body_ratio, volatility * 0.05)
    near_resistance = candle.high >= resistance - tolerance and candle.high <= resistance + 2 * tolerance
    candle_range = candle.high - candle.low
    bearish_close = (
        candle.close < candle.open
        and candle.close < resistance
        and candle_range > 0
        and candle.close <= candle.low + candle_range * 0.45
    )
    if wick_ok and near_resistance and bearish_close:
        return {
            "atr14": volatility,
            "confirmed": True,
            "reason": "Latest closed 1H candle rejected the lower-high resistance",
            "resistance": resistance,
            "previous_swing_high": previous[1],
            "latest_swing_high": latest[1],
            "rejection_open_time_ms": candle.open_time_ms,
        }
    return {"confirmed": False, "reason": "Latest closed 1H candle did not reject the lower-high resistance", "atr14": volatility}


def rising_1h(candles: list[Candle]) -> bool | None:
    if len(candles) < 2:
        return None
    return candles[-1].close > candles[-2].close


def failed_breakout_rejection(
    candles: list[Candle], left: int = 2, right: int = 2, lookback: int = 60,
    max_age_bars: int = 3,
) -> dict[str, Any]:
    """Detect a fresh break above a confirmed 1H swing high followed by rejection.

    A level that price accepted for many candles is no longer a fresh failed
    breakout. Require a recent transition from a close at/below the level to a
    wick above it, then require the latest candle to reject that same level.
    Intermediate closes must remain above the level until the rejection.
    """
    volatility = atr(candles)
    highs, _ = confirmed_pivots(candles, left, right, lookback)
    if not highs or len(candles) < 2:
        return {"confirmed": False, "reason": "No confirmed 1H swing high or insufficient candles", "atr14": volatility}
    last = candles[-1]
    max_age_bars = max(1, int(max_age_bars))
    first_recent_index = max(1, len(candles) - 1 - max_age_bars)
    for pivot_idx, level in reversed(highs):
        if _has_unbroken_higher_pivot(candles, highs, pivot_idx, level):
            continue
        breakout_indices = [
            index for index in range(first_recent_index, len(candles) - 1)
            if candles[index - 1].close <= level
            and candles[index].high > level
            and candles[index].close > level
        ]
        if not breakout_indices:
            continue
        breakout_idx = breakout_indices[-1]
        accepted_above_until_rejection = all(
            candle.close >= level for candle in candles[breakout_idx:-1]
        )
        close_position = _close_position(last)
        body = abs(last.close - last.open)
        upper_wick = last.high - max(last.open, last.close)
        rejection_shape = (
            last.close < last.open
            and close_position is not None
            and (close_position <= 0.5 or upper_wick >= 0.5 * body)
        )
        if (
            breakout_idx < len(candles) - 1
            and last.high > level
            and last.close < level
            and accepted_above_until_rejection
            and rejection_shape
        ):
            return {
                "atr14": volatility,
                "confirmed": True,
                "reason": "Fresh 1H break above a prior swing high was rejected back below it",
                "failed_level": level,
                "last_close": last.close,
                "breakout_open_time_ms": candles[breakout_idx].open_time_ms,
                "failure_open_time_ms": last.open_time_ms,
            }
    return {"confirmed": False, "reason": "No fresh swing-high break followed by a latest-candle rejection", "atr14": volatility}


def scenario_invalidation(direction: str, scenario: str, technical: dict[str, Any]) -> dict[str, Any]:
    """Select a scenario-specific 1H invalidation level from confirmed closed candles."""
    direction = direction.upper()
    scenario = scenario.upper()
    if direction == "LONG":
        if scenario.startswith(("LONG B", "LONG D")):
            source = technical.get("higher_low") or {}
            level = source.get("latest_low")
            source_name = "latest confirmed 1H higher-low pivot"
        else:
            source = technical.get("trend_retest_long") or technical.get("1h_retest") or {}
            level = source.get("level")
            source_name = "1H breakout/retest level"
        rule = "1H close below level invalidates the LONG structure"
    else:
        if scenario.startswith("SHORT D"):
            source = technical.get("weak_bounce_rejection") or {}
            level = source.get("resistance") or source.get("candidate_resistance")
            source_name = "1H weak-bounce resistance"
        elif scenario.startswith("SHORT E"):
            source = technical.get("failed_breakout_rejection") or {}
            level = source.get("failed_level")
            source_name = "failed 1H breakout level"
        elif scenario.startswith("SHORT C"):
            source = technical.get("bearish_structure_break") or {}
            level = source.get("level")
            source_name = "1H bearish structure level"
        elif scenario.startswith("SHORT B"):
            source = technical.get("trend_retest_short") or technical.get("bearish_structure_break") or {}
            level = source.get("level")
            source_name = "1H breakdown/retest level"
        else:
            source = technical.get("trend_retest_short") or technical.get("1h_retest") or {}
            level = source.get("level")
            source_name = "1H breakdown/retest level"
        rule = "1H close above level invalidates the SHORT structure"
    return {
        "level": float(level) if isinstance(level, (int, float)) else None,
        "rule": rule if isinstance(level, (int, float)) else "not determined from available closed candles",
        "source": source_name if isinstance(level, (int, float)) else None,
    }
