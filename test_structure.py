from screener.models import Candle
from screener.structure import confirmed_pivots, failed_breakout_rejection, higher_low, weak_bounce_rejection


def candle(i: int, high: float, low: float, close: float | None = None) -> Candle:
    close = close if close is not None else (high + low) / 2
    return Candle(i * 60_000, i * 60_000 + 59_999, close, high, low, close, 1, 1, 10)


def test_higher_low_uses_only_confirmed_swings(monkeypatch):
    values = [
        candle(0, 11, 9), candle(1, 12, 8), candle(2, 11, 9), candle(3, 10, 7),
        candle(4, 11, 8), candle(5, 13, 10), candle(6, 12, 9), candle(7, 11, 8),
        candle(8, 12, 9), candle(9, 14, 11), candle(10, 13, 10), candle(11, 12, 9),
    ]
    import screener.structure as structure
    highs, lows = confirmed_pivots(values, left=1, right=1, lookback=30)
    assert len(lows) >= 2
    monkeypatch.setattr(structure, "atr", lambda *_args, **_kwargs: 2.0)
    result = higher_low(values, left=1, right=1, lookback=30)
    assert result["confirmed"] is True
    latest = lows[-1]
    confirmation = values[latest[0] + 1]
    assert result["confirmation_open_time_ms"] == confirmation.open_time_ms
    assert result["confirmation_close_time_ms"] == confirmation.close_time_ms
    assert result["confirmation_open_time_ms"] != values[-1].open_time_ms


def test_higher_low_is_invalidated_by_any_later_wick_below_latest_pivot(monkeypatch):
    import screener.structure as structure

    values = [
        candle(0, 91, 89, 90), candle(1, 94, 91, 92), candle(2, 96, 95, 95.5),
        candle(3, 86, 84, 85), candle(4, 98, 95, 96),
    ]
    monkeypatch.setattr(structure, "confirmed_pivots", lambda *_args, **_kwargs: ([], [(0, 90.0), (2, 95.0)]))

    result = higher_low(values, left=1, right=1)

    assert result["confirmed"] is False
    assert "invalidated" in result["reason"].lower()


def test_weak_bounce_rejection_requires_the_latest_closed_candle(monkeypatch):
    import screener.structure as structure

    values = [
        candle(0, 115, 110, 112),
        candle(1, 108, 104, 104.5),  # old pin/rejection at resistance
        candle(2, 96, 92, 93),       # price moves away from resistance
        candle(3, 85, 80, 81),       # later close reaches a fresh low
    ]
    monkeypatch.setattr(structure, "confirmed_pivots", lambda *_args, **_kwargs: ([(0, 115.0), (1, 108.0)], []))
    monkeypatch.setattr(structure, "atr", lambda *_args, **_kwargs: 2.0)

    result = weak_bounce_rejection(values, left=1, right=1)

    assert result["confirmed"] is False


def test_weak_bounce_rejection_accepts_fresh_bearish_sweep_below_resistance(monkeypatch):
    import screener.structure as structure

    values = [candle(i, 115, 100, 107) for i in range(24)]
    values[-1] = Candle(
        open_time_ms=23 * 60_000, close_time_ms=23 * 60_000 + 59_999,
        open=108.5, high=110.0, low=105.0, close=107.0,
        volume=1, quote_volume=1, trades=10,
    )
    monkeypatch.setattr(structure, "confirmed_pivots", lambda *_args, **_kwargs: ([(0, 115.0), (10, 108.0)], []))
    monkeypatch.setattr(structure, "atr", lambda *_args, **_kwargs: 2.0)

    result = weak_bounce_rejection(values, left=1, right=1)

    assert result["confirmed"] is True
    assert result["rejection_open_time_ms"] == values[-1].open_time_ms


def test_weak_bounce_rejection_requires_close_below_resistance(monkeypatch):
    import screener.structure as structure

    values = [candle(i, 115, 110, 112) for i in range(20)]
    # Bearish candle with an upper wick, but its close remains above resistance.
    values[-1] = Candle(
        open_time_ms=19 * 60_000, close_time_ms=19 * 60_000 + 59_999,
        open=109.0, high=110.0, low=107.0, close=108.1,
        volume=1, quote_volume=1, trades=10,
    )
    monkeypatch.setattr(structure, "confirmed_pivots", lambda *_args, **_kwargs: ([(0, 115.0), (10, 108.0)], []))
    monkeypatch.setattr(structure, "atr", lambda *_args, **_kwargs: 2.0)

    result = weak_bounce_rejection(values, left=1, right=1)

    assert result["confirmed"] is False


def test_confirmed_pivots_rejects_zero_sided_windows():
    values = [candle(i, 11 + i, 9 + i, 10 + i) for i in range(6)]
    for left, right in ((0, 1), (1, 0), (0, 0)):
        try:
            confirmed_pivots(values, left=left, right=right)
        except ValueError as exc:
            assert "must both be >= 1" in str(exc)
        else:
            raise AssertionError("Zero-width pivot windows must be rejected explicitly")


def test_scenario_specific_invalidation_uses_the_correct_structure_level():
    from screener.structure import scenario_invalidation

    long_d = scenario_invalidation("LONG", "LONG D — Post-Long-Flush Reversal", {
        "higher_low": {"latest_low": 98.5},
        "trend_retest_long": {"level": 105.0},
    })
    assert long_d["level"] == 98.5
    assert "below" in long_d["rule"]

    short_d = scenario_invalidation("SHORT", "SHORT D — Long Liquidation Cascade", {
        "weak_bounce_rejection": {"confirmed": True, "resistance": 112.0},
    })
    assert short_d["level"] == 112.0
    assert "above" in short_d["rule"]

    absent = scenario_invalidation("LONG", "LONG A — Trend Continuation", {})
    assert absent["level"] is None



def test_failed_breakout_rejection_returns_the_confirmation_candle_anchor(monkeypatch):
    import screener.structure as structure

    values = [candle(i, 99, 97, 98) for i in range(12)]
    values[-2] = Candle(
        open_time_ms=10 * 60_000, close_time_ms=10 * 60_000 + 59_999,
        open=99.0, high=101.0, low=98.5, close=100.5,
        volume=1, quote_volume=1, trades=10,
    )
    values[-1] = Candle(
        open_time_ms=11 * 60_000, close_time_ms=11 * 60_000 + 59_999,
        open=100.5, high=101.0, low=98.0, close=99.0,
        volume=1, quote_volume=1, trades=10,
    )
    monkeypatch.setattr(structure, "confirmed_pivots", lambda *_args, **_kwargs: ([(2, 100.0)], []))

    result = failed_breakout_rejection(values, left=1, right=1, lookback=30)

    assert result["confirmed"] is True
    assert result["breakout_open_time_ms"] == values[-2].open_time_ms
    assert result["failure_open_time_ms"] == values[-1].open_time_ms


def test_failed_breakout_rejection_does_not_survive_after_price_moves_away(monkeypatch):
    import screener.structure as structure

    values = [candle(i, 98, 96, 97) for i in range(12)]
    values[7] = candle(7, 105, 99, 99.5)  # old sweep above resistance 100
    values[-1] = candle(11, 99, 95, 96)   # latest candle no longer tests resistance
    monkeypatch.setattr(structure, "confirmed_pivots", lambda *_args, **_kwargs: ([(2, 100.0)], []))

    result = failed_breakout_rejection(values, left=1, right=1, lookback=30)

    assert result["confirmed"] is False


def test_failed_breakout_rejection_rejects_level_accepted_for_many_bars(monkeypatch):
    import screener.structure as structure

    values = [candle(i, 103, 101, 102) for i in range(40)]
    values[4] = candle(4, 105, 100, 103)  # first break above resistance 100
    values[-1] = candle(39, 102, 98, 99)   # rejection after 35 closes above it
    monkeypatch.setattr(structure, "confirmed_pivots", lambda *_args, **_kwargs: ([(2, 100.0)], []))

    result = failed_breakout_rejection(values, left=1, right=1, lookback=60, max_age_bars=3)

    assert result["confirmed"] is False


def test_failed_breakout_rejection_accepts_fresh_break_then_rejection(monkeypatch):
    import screener.structure as structure

    values = [candle(i, 99, 97, 98) for i in range(12)]
    values[-2] = Candle(
        open_time_ms=10 * 60_000, close_time_ms=10 * 60_000 + 59_999,
        open=99.0, high=103.0, low=100.0, close=102.0,
        volume=1, quote_volume=1, trades=10,
    )  # fresh break and close above 100
    values[-1] = Candle(
        open_time_ms=11 * 60_000, close_time_ms=11 * 60_000 + 59_999,
        open=103.0, high=103.0, low=98.0, close=99.0,
        volume=1, quote_volume=1, trades=10,
    )  # bearish rejection back below 100
    monkeypatch.setattr(structure, "confirmed_pivots", lambda *_args, **_kwargs: ([(2, 100.0)], []))

    result = failed_breakout_rejection(values, left=1, right=1, lookback=30, max_age_bars=3)

    assert result["confirmed"] is True
    assert result["breakout_open_time_ms"] == values[-2].open_time_ms
    assert result["failure_open_time_ms"] == values[-1].open_time_ms


def test_breakout_retest_expires_when_first_retest_is_too_late(monkeypatch):
    import screener.structure as structure

    values = [candle(i, 106, 104, 105) for i in range(14)]
    values[2] = candle(2, 100, 98, 99)
    values[3] = candle(3, 107, 101, 106)  # breakout above 100
    values[12] = candle(12, 101, 99.5, 100.5)  # first retest, nine bars later
    values[13] = candle(13, 102, 100, 101)
    monkeypatch.setattr(structure, "confirmed_pivots", lambda *_args, **_kwargs: ([(2, 100.0)], []))
    monkeypatch.setattr(structure, "atr", lambda *_args, **_kwargs: 2.0)

    result = structure.breakout_and_retest(values, "LONG", left=1, right=1, lookback=30, retest_lookback=8)

    assert result["confirmed"] is False


def test_old_breakout_level_cannot_confirm_long_after_late_deep_pullback(monkeypatch):
    import screener.structure as structure

    values = [candle(i, 106, 104, 105) for i in range(59)]
    values[10] = candle(10, 100, 98, 99)
    values[11] = candle(11, 107, 101, 106)  # old H1=100 breakout
    values[35] = candle(35, 130, 124, 125)  # newer H2=130, never broken
    values[-1] = candle(58, 101, 99.8, 100.5)  # deep pullback to H1
    monkeypatch.setattr(structure, "confirmed_pivots", lambda *_args, **_kwargs: ([(10, 100.0), (35, 130.0)], []))
    monkeypatch.setattr(structure, "atr", lambda *_args, **_kwargs: 2.0)

    result = structure.breakout_and_retest(values, "LONG", left=1, right=1, lookback=60, retest_lookback=8)

    assert result["confirmed"] is False


def test_short_breakdown_retest_uses_same_old_level_as_structure_break(monkeypatch):
    import screener.structure as structure

    values = [
        candle(0, 105, 103, 104),
        candle(1, 103, 101, 102),
        candle(2, 102, 100, 101),  # old confirmed support at 100
        candle(3, 99, 94, 95),     # close breaks 100
        candle(4, 97, 92, 94),
        candle(5, 95, 90, 91),     # later lower swing low
        candle(6, 96, 92, 94),
        candle(7, 99, 95, 97),
        candle(8, 98, 96, 97),     # newer pivot low at 96
        candle(9, 101, 97, 99),    # retest of old 100 level
        candle(10, 99, 96, 98),    # latest close remains below old level
    ]
    monkeypatch.setattr(structure, "confirmed_pivots", lambda *_args, **_kwargs: ([], [(2, 100.0), (5, 90.0), (8, 96.0)]))
    monkeypatch.setattr(structure, "atr", lambda *_args, **_kwargs: 2.0)

    retest = structure.breakout_and_retest(values, "SHORT", left=1, right=1, lookback=30, retest_lookback=8)
    paired_break = structure.bearish_structure_break(
        values, left=1, right=1, lookback=30, reference_level=retest.get("level")
    )
    invalidation = structure.scenario_invalidation("SHORT", "SHORT C — Long Squeeze", {
        "trend_retest_short": retest,
        "bearish_structure_break": paired_break,
    })

    assert retest["confirmed"] is True
    assert retest["level"] == 100.0
    assert retest["pivot_open_time_ms"] == values[2].open_time_ms
    assert paired_break["confirmed"] is True
    assert paired_break["level"] == 100.0
    assert paired_break["pivot_open_time_ms"] == retest["pivot_open_time_ms"]
    assert invalidation["level"] == 100.0


def test_breakout_retest_is_not_confirmed_if_latest_close_loses_the_level(monkeypatch):
    import screener.structure as structure

    values = [
        candle(0, 105, 103, 104),
        candle(1, 103, 101, 102),
        candle(2, 102, 100, 101),
        candle(3, 99, 94, 95),
        candle(4, 97, 92, 94),
        candle(5, 101, 97, 99),  # retest initially holds below 100
        candle(6, 102, 98, 101), # a later close reclaims the broken level
    ]
    monkeypatch.setattr(structure, "confirmed_pivots", lambda *_args, **_kwargs: ([], [(2, 100.0)]))
    monkeypatch.setattr(structure, "atr", lambda *_args, **_kwargs: 2.0)

    result = structure.breakout_and_retest(values, "SHORT", left=1, right=1, lookback=30, retest_lookback=8)

    assert result["confirmed"] is False


def test_higher_low_rejects_an_unbroken_but_stale_pivot(monkeypatch):
    import screener.structure as structure

    values = [candle(i, 110, 100, 105) for i in range(60)]
    monkeypatch.setattr(
        structure, "confirmed_pivots",
        lambda *_args, **_kwargs: ([], [(5, 90.0), (30, 95.0)]),
    )

    result = higher_low(values, left=2, right=2, lookback=60, max_age_bars=24)

    assert result["confirmed"] is False
    assert result["age_bars"] == 29
    assert "stale" in result["reason"].lower()


def test_higher_low_accepts_a_recent_unbroken_pivot(monkeypatch):
    import screener.structure as structure

    values = [candle(i, 110, 100, 105) for i in range(60)]
    monkeypatch.setattr(
        structure, "confirmed_pivots",
        lambda *_args, **_kwargs: ([], [(30, 90.0), (50, 95.0)]),
    )

    result = higher_low(values, left=2, right=2, lookback=60, max_age_bars=24)

    assert result["confirmed"] is True
    assert result["age_bars"] == 9


def test_higher_low_rejects_invalid_max_age_configuration():
    values = [candle(i, 110, 100, 105) for i in range(10)]
    for invalid in (0, -1, True, 1.5):
        try:
            higher_low(values, max_age_bars=invalid)
        except ValueError as exc:
            assert "positive integer" in str(exc)
        else:
            raise AssertionError(f"Invalid max_age_bars={invalid!r} must be rejected")


def test_weak_bounce_rejection_is_blocked_on_a_new_24h_low(monkeypatch):
    import screener.structure as structure

    values = [candle(i, 115, 100, 112) for i in range(24)]
    values[-1] = Candle(
        open_time_ms=23 * 60_000, close_time_ms=23 * 60_000 + 59_999,
        open=108.5, high=110.0, low=99.0, close=100.0,
        volume=1, quote_volume=1, trades=10,
    )
    monkeypatch.setattr(structure, "confirmed_pivots", lambda *_args, **_kwargs: ([(0, 115.0), (10, 108.0)], []))
    monkeypatch.setattr(structure, "atr", lambda *_args, **_kwargs: 2.0)

    result = weak_bounce_rejection(values, left=1, right=1)

    assert result["confirmed"] is False
    assert "new 24H low" in result["reason"]



def test_weak_bounce_rejection_rejects_resistance_broken_by_intervening_close(monkeypatch):
    import screener.structure as structure

    values = [candle(i, 115, 100, 107) for i in range(24)]
    values[15] = candle(15, 116, 107, 109)  # Closed above the selected 108 resistance.
    values[-1] = Candle(
        open_time_ms=23 * 60_000, close_time_ms=23 * 60_000 + 59_999,
        open=108.5, high=110.0, low=105.0, close=107.0,
        volume=1, quote_volume=1, trades=10,
    )
    monkeypatch.setattr(structure, "confirmed_pivots", lambda *_args, **_kwargs: ([(0, 115.0), (10, 108.0)], []))
    monkeypatch.setattr(structure, "atr", lambda *_args, **_kwargs: 2.0)

    result = weak_bounce_rejection(values, left=1, right=1)

    assert result["confirmed"] is False
    assert "invalidated" in result["reason"].lower()



def test_breakout_retest_rejects_a_red_dump_that_only_closes_a_tick_above_level(monkeypatch):
    import screener.structure as structure

    values = [candle(i, 99, 98, 98.5) for i in range(6)]
    values[1] = candle(1, 100, 98, 99)
    values[3] = Candle(
        open_time_ms=3 * 60_000, close_time_ms=3 * 60_000 + 59_999,
        open=99.0, high=102.0, low=98.5, close=101.5,
        volume=1, quote_volume=1, trades=10,
    )
    values[4] = Candle(
        open_time_ms=4 * 60_000, close_time_ms=4 * 60_000 + 59_999,
        open=107.0, high=108.0, low=99.9, close=100.1,
        volume=1, quote_volume=1, trades=10,
    )
    values[5] = candle(5, 102, 100.5, 101)
    monkeypatch.setattr(structure, "confirmed_pivots", lambda *_args, **_kwargs: ([(1, 100.0)], []))
    monkeypatch.setattr(structure, "atr", lambda *_args, **_kwargs: 1.0)

    result = structure.breakout_and_retest(values, "LONG", left=1, right=1, lookback=30)

    assert result["confirmed"] is False


def test_breakout_retest_rejects_entry_more_than_two_atr_from_level(monkeypatch):
    import screener.structure as structure

    values = [candle(i, 99, 98, 98.5) for i in range(6)]
    values[1] = candle(1, 100, 98, 99)
    values[3] = Candle(
        open_time_ms=3 * 60_000, close_time_ms=3 * 60_000 + 59_999,
        open=99.0, high=102.0, low=98.5, close=101.5,
        volume=1, quote_volume=1, trades=10,
    )
    values[4] = Candle(
        open_time_ms=4 * 60_000, close_time_ms=4 * 60_000 + 59_999,
        open=100.0, high=101.0, low=99.9, close=100.5,
        volume=1, quote_volume=1, trades=10,
    )
    values[5] = candle(5, 104, 102.5, 103)
    monkeypatch.setattr(structure, "confirmed_pivots", lambda *_args, **_kwargs: ([(1, 100.0)], []))
    monkeypatch.setattr(structure, "atr", lambda *_args, **_kwargs: 1.0)

    result = structure.breakout_and_retest(values, "LONG", left=1, right=1, lookback=30)

    assert result["confirmed"] is False


def test_higher_low_rejects_a_minimum_that_is_not_materially_higher(monkeypatch):
    import screener.structure as structure

    values = [candle(i, 110, 100, 105) for i in range(20)]
    monkeypatch.setattr(structure, "confirmed_pivots", lambda *_args, **_kwargs: ([], [(5, 95.0), (10, 95.1)]))
    monkeypatch.setattr(structure, "atr", lambda *_args, **_kwargs: 2.0)

    result = higher_low(values, left=1, right=1, min_rise_atr=0.25)

    assert result["confirmed"] is False
    assert "too small" in result["reason"].lower()


def test_higher_low_rejects_a_price_already_extended_from_invalidation(monkeypatch):
    import screener.structure as structure

    values = [candle(i, 110, 100, 105) for i in range(20)]
    values[-1] = Candle(
        open_time_ms=19 * 60_000, close_time_ms=19 * 60_000 + 59_999,
        open=108.0, high=110.0, low=106.0, close=109.0,
        volume=1, quote_volume=1, trades=10,
    )
    monkeypatch.setattr(structure, "confirmed_pivots", lambda *_args, **_kwargs: ([], [(5, 90.0), (10, 95.0)]))
    monkeypatch.setattr(structure, "atr", lambda *_args, **_kwargs: 2.0)

    result = higher_low(values, left=1, right=1, max_extension_atr=2.0)

    assert result["confirmed"] is False
    assert "extended" in result["reason"].lower()


def test_failed_breakout_rejection_never_accepts_a_green_candle(monkeypatch):
    import screener.structure as structure

    values = [candle(i, 99, 97, 98) for i in range(12)]
    values[-2] = Candle(
        open_time_ms=10 * 60_000, close_time_ms=10 * 60_000 + 59_999,
        open=96.0, high=101.0, low=95.5, close=100.5,
        volume=1, quote_volume=1, trades=10,
    )
    values[-1] = Candle(
        open_time_ms=11 * 60_000, close_time_ms=11 * 60_000 + 59_999,
        open=95.0, high=100.1, low=95.0, close=99.9,
        volume=1, quote_volume=1, trades=10,
    )
    monkeypatch.setattr(structure, "confirmed_pivots", lambda *_args, **_kwargs: ([(2, 100.0)], []))

    result = failed_breakout_rejection(values, left=1, right=1, lookback=30)

    assert result["confirmed"] is False


def test_failed_breakout_rejection_does_not_use_an_old_pivot_below_unbroken_higher_high(monkeypatch):
    import screener.structure as structure

    values = [candle(i, 99, 97, 98) for i in range(12)]
    values[-2] = Candle(
        open_time_ms=10 * 60_000, close_time_ms=10 * 60_000 + 59_999,
        open=99.0, high=101.0, low=98.5, close=100.5,
        volume=1, quote_volume=1, trades=10,
    )
    values[-1] = Candle(
        open_time_ms=11 * 60_000, close_time_ms=11 * 60_000 + 59_999,
        open=101.0, high=101.5, low=98.0, close=99.0,
        volume=1, quote_volume=1, trades=10,
    )
    monkeypatch.setattr(structure, "confirmed_pivots", lambda *_args, **_kwargs: ([(2, 100.0), (7, 120.0)], []))

    result = failed_breakout_rejection(values, left=1, right=1, lookback=30)

    assert result["confirmed"] is False



def test_short_breakdown_retest_rejects_a_strong_green_reclaim_candle(monkeypatch):
    import screener.structure as structure

    values = [candle(i, 102, 101, 101.5) for i in range(6)]
    values[1] = candle(1, 102, 100, 101)
    values[3] = Candle(
        open_time_ms=3 * 60_000, close_time_ms=3 * 60_000 + 59_999,
        open=101.0, high=102.0, low=97.0, close=98.0,
        volume=1, quote_volume=1, trades=10,
    )
    values[4] = Candle(
        open_time_ms=4 * 60_000, close_time_ms=4 * 60_000 + 59_999,
        open=95.0, high=100.1, low=94.5, close=99.9,
        volume=1, quote_volume=1, trades=10,
    )
    values[5] = candle(5, 99.5, 98.5, 99.0)
    monkeypatch.setattr(structure, "confirmed_pivots", lambda *_args, **_kwargs: ([], [(1, 100.0)]))
    monkeypatch.setattr(structure, "atr", lambda *_args, **_kwargs: 1.0)

    result = structure.breakout_and_retest(values, "SHORT", left=1, right=1, lookback=30)

    assert result["confirmed"] is False


def test_failed_breakout_cannot_use_the_latest_candle_as_both_break_and_rejection(monkeypatch):
    import screener.structure as structure

    values = [candle(i, 99, 97, 98) for i in range(8)]
    values[-1] = Candle(
        open_time_ms=7 * 60_000, close_time_ms=7 * 60_000 + 59_999,
        open=99.0, high=101.0, low=98.0, close=99.0,
        volume=1, quote_volume=1, trades=10,
    )
    monkeypatch.setattr(structure, "confirmed_pivots", lambda *_args, **_kwargs: ([(2, 100.0)], []))

    result = failed_breakout_rejection(values, left=1, right=1, lookback=30)

    assert result["confirmed"] is False


def test_breakout_retest_accepts_a_fresh_bullish_reaction_within_extension_limit(monkeypatch):
    import screener.structure as structure

    values = [candle(i, 99, 98, 98.5) for i in range(6)]
    values[1] = candle(1, 100, 98, 99)
    values[3] = Candle(
        open_time_ms=3 * 60_000, close_time_ms=3 * 60_000 + 59_999,
        open=99.0, high=102.0, low=98.5, close=101.5,
        volume=1, quote_volume=1, trades=10,
    )
    values[4] = Candle(
        open_time_ms=4 * 60_000, close_time_ms=4 * 60_000 + 59_999,
        open=100.0, high=101.0, low=99.9, close=100.5,
        volume=1, quote_volume=1, trades=10,
    )
    values[5] = candle(5, 102, 100.5, 101)
    monkeypatch.setattr(structure, "confirmed_pivots", lambda *_args, **_kwargs: ([(1, 100.0)], []))
    monkeypatch.setattr(structure, "atr", lambda *_args, **_kwargs: 1.0)

    result = structure.breakout_and_retest(values, "LONG", left=1, right=1, lookback=30)

    assert result["confirmed"] is True
    assert result["retest_open_time_ms"] == values[4].open_time_ms
    assert result["retest_close_time_ms"] == values[4].close_time_ms
    assert result["retest_age_bars"] == len(values) - 1 - 4
    assert result["extension_atr"] == 1.0


def test_breakout_retest_is_rejected_after_four_bars_even_when_lookback_is_eight(monkeypatch):
    import screener.structure as structure

    values = [candle(i, 104, 101, 103) for i in range(10)]
    values[2] = candle(2, 100, 98, 99)       # confirmed pivot level 100 (mocked)
    values[3] = candle(3, 103, 100.8, 102)   # breakout
    values[4] = candle(4, 104, 102, 103)     # no retest
    values[5] = candle(5, 101, 99.5, 100.5) # valid retest, close above level
    for i in range(6, 10):
        values[i] = candle(i, 104, 101, 103) # stays above level, no renewed touch

    monkeypatch.setattr(structure, "confirmed_pivots", lambda *_args, **_kwargs: ([(2, 100.0)], []))
    monkeypatch.setattr(structure, "atr", lambda *_args, **_kwargs: 2.0)

    result = structure.breakout_and_retest(
        values, "LONG", left=1, right=1, lookback=30,
        retest_lookback=8, retest_max_age_bars=3, max_extension_atr=2.0,
    )

    assert result["confirmed"] is False
    assert result["retest_age_bars"] == 4
    assert result["retest_max_age_bars"] == 3
    assert "too old" in result["reason"].lower()


def test_breakout_retest_age_three_is_still_valid(monkeypatch):
    import screener.structure as structure

    values = [candle(i, 104, 101, 103) for i in range(9)]
    values[2] = candle(2, 100, 98, 99)
    values[3] = candle(3, 103, 100.8, 102)
    values[4] = candle(4, 104, 102, 103)
    values[5] = candle(5, 101, 99.5, 100.5)
    for i in range(6, 9):
        values[i] = candle(i, 104, 101, 103)

    monkeypatch.setattr(structure, "confirmed_pivots", lambda *_args, **_kwargs: ([(2, 100.0)], []))
    monkeypatch.setattr(structure, "atr", lambda *_args, **_kwargs: 2.0)

    result = structure.breakout_and_retest(
        values, "LONG", left=1, right=1, lookback=30,
        retest_lookback=8, retest_max_age_bars=3, max_extension_atr=2.0,
    )

    assert result["confirmed"] is True
    assert result["retest_age_bars"] == 3
    assert result["retest_max_age_bars"] == 3


def test_breakout_retest_rejects_invalid_max_age_parameter(monkeypatch):
    import screener.structure as structure

    values = [candle(i, 104, 101, 103) for i in range(10)]
    monkeypatch.setattr(structure, "confirmed_pivots", lambda *_args, **_kwargs: ([(2, 100.0)], []))
    monkeypatch.setattr(structure, "atr", lambda *_args, **_kwargs: 2.0)

    result = structure.breakout_and_retest(values, "LONG", retest_max_age_bars=True)

    assert result["confirmed"] is False
    assert "non-negative integer" in result["reason"]


def test_short_breakout_retest_is_rejected_after_four_bars(monkeypatch):
    import screener.structure as structure

    values = [candle(i, 99, 96, 97) for i in range(10)]
    values[2] = candle(2, 102, 100, 101)     # support pivot at 100 (mocked)
    values[3] = candle(3, 99, 97, 98)        # breakdown
    values[4] = candle(4, 98, 96, 97)        # no retest
    values[5] = candle(5, 100.5, 98.5, 99.5) # valid short retest
    for i in range(6, 10):
        values[i] = candle(i, 99, 96, 97)    # remains below level, no renewed touch

    monkeypatch.setattr(structure, "confirmed_pivots", lambda *_args, **_kwargs: ([], [(2, 100.0)]))
    monkeypatch.setattr(structure, "atr", lambda *_args, **_kwargs: 2.0)

    result = structure.breakout_and_retest(
        values, "SHORT", left=1, right=1, lookback=30,
        retest_lookback=8, retest_max_age_bars=3, max_extension_atr=2.0,
    )

    assert result["confirmed"] is False
    assert result["retest_age_bars"] == 4
    assert "too old" in result["reason"].lower()


def test_long_retest_ignores_higher_pivot_created_after_breakout(monkeypatch):
    import screener.structure as structure

    values = [
        candle(0, 99, 97, 98), candle(1, 99, 97, 98),
        candle(2, 100, 98, 99),       # broken level pivot H1=100
        candle(3, 106, 101, 104),     # breakout close above H1; later impulse high H2
        candle(4, 105, 102, 103),
        candle(5, 106, 102, 104),     # H2=106 forms after breakout
        candle(6, 102, 99.8, 101.5),  # first retest of H1
        candle(7, 103, 101.0, 102),   # one bar after retest, not a second touch
    ]
    monkeypatch.setattr(structure, "confirmed_pivots", lambda *_args, **_kwargs: ([(2, 100.0), (5, 106.0)], []))
    monkeypatch.setattr(structure, "atr", lambda *_args, **_kwargs: 2.0)

    result = structure.breakout_and_retest(values, "LONG", left=1, right=2, max_extension_atr=2.0)

    assert result["confirmed"] is True
    assert result["breakout_open_time_ms"] == values[3].open_time_ms
    assert result["retest_open_time_ms"] == values[6].open_time_ms


def test_long_retest_remains_blocked_by_unbroken_pivot_formed_before_breakout(monkeypatch):
    import screener.structure as structure

    values = [
        candle(0, 99, 97, 98), candle(1, 99, 97, 98),
        candle(2, 100, 98, 99),
        candle(3, 106, 98, 99.5),  # wick forms higher pivot without breaking H1 on close
        candle(4, 105, 98, 99),
        candle(5, 104, 101, 102),  # right=2 confirms the higher pivot at breakout close
        candle(6, 103, 100.8, 102),  # breakout after the higher pivot is known
        candle(7, 102, 99.8, 101.5),
        candle(8, 103, 101.0, 102),
    ]
    monkeypatch.setattr(structure, "confirmed_pivots", lambda *_args, **_kwargs: ([(2, 100.0), (3, 106.0)], []))
    monkeypatch.setattr(structure, "atr", lambda *_args, **_kwargs: 2.0)

    blocked = structure.breakout_and_retest(
        values, "LONG", left=1, right=2, max_extension_atr=2.0,
        long_pivot_policy="pre_breakout_only",
    )
    room_variant = structure.breakout_and_retest(values, "LONG", left=1, right=2, max_extension_atr=2.0)

    assert blocked["confirmed"] is False
    # 6 points of room / 2 ATR = 3 ATR, so the default nearest-room policy permits it.
    assert room_variant["confirmed"] is True


def test_retest_age_one_rejects_strong_opposite_closing_candle(monkeypatch):
    import screener.structure as structure

    values = [
        candle(0, 99, 97, 98), candle(1, 99, 97, 98),
        candle(2, 100, 98, 99), candle(3, 103, 100.8, 102),
        candle(4, 104, 102, 103), candle(5, 101, 99.5, 100.5),
        candle(6, 103, 98.5, 99.0),  # bearish body, close in bottom 11%
    ]
    monkeypatch.setattr(structure, "confirmed_pivots", lambda *_args, **_kwargs: ([(2, 100.0)], []))
    monkeypatch.setattr(structure, "atr", lambda *_args, **_kwargs: 2.0)

    result = structure.breakout_and_retest(values, "LONG", left=1, right=1, max_extension_atr=2.0)

    assert result["confirmed"] is False


def test_higher_low_age_three_and_extension_cap_are_explicit(monkeypatch):
    import screener.structure as structure

    values = [candle(i, 110 + (i % 3), 90 + (i % 3), 100 + (i % 3)) for i in range(12)]
    for i in range(9, 12):
        values[i] = Candle(values[i].open_time_ms, values[i].close_time_ms, 96.0, 98.0, 96.0, 97.0, 1, 1, 1)
    monkeypatch.setattr(structure, "confirmed_pivots", lambda *_args, **_kwargs: ([], [(1, 90.0), (8, 95.0)]))
    monkeypatch.setattr(structure, "atr", lambda *_args, **_kwargs: 2.0)
    values[-1] = Candle(values[-1].open_time_ms, values[-1].close_time_ms, 96.0, 97.0, 95.5, 96.5, 1, 1, 1)

    fresh = structure.higher_low(values, left=1, right=2, max_age_bars=3, max_extension_atr=1.25)
    stale = structure.higher_low(values, left=1, right=2, max_age_bars=2, max_extension_atr=1.25)

    assert fresh["age_bars"] == 3 and fresh["confirmed"] is True
    assert stale["confirmed"] is False and "stale" in stale["reason"].lower()


def test_nearest_resistance_room_blocks_when_headroom_is_below_half_atr(monkeypatch):
    import screener.structure as structure

    values = [
        candle(0, 99, 97, 98), candle(1, 99, 97, 98),
        candle(2, 100, 98, 99), candle(3, 100.8, 98, 99.5),
        candle(4, 100.7, 98, 99), candle(5, 100.6, 98, 99),
        candle(6, 103, 99.5, 100.5), candle(7, 101, 99.8, 100.4),
        candle(8, 100.6, 100.1, 100.3),
    ]
    monkeypatch.setattr(structure, "confirmed_pivots", lambda *_args, **_kwargs: ([(2, 100.0), (3, 100.8)], []))
    monkeypatch.setattr(structure, "atr", lambda *_args, **_kwargs: 2.0)

    result = structure.breakout_and_retest(values, "LONG", left=1, right=2, max_extension_atr=2.0)

    assert result["confirmed"] is False


def test_nearest_resistance_room_checks_headroom_from_latest_close(monkeypatch):
    import screener.structure as structure

    values = [
        candle(0, 99, 97, 98), candle(1, 99, 97, 98),
        candle(2, 100, 98, 99),
        candle(3, 101.5, 99.0, 99.5),
        candle(4, 102.0, 99.0, 99.6),  # pre-breakout resistance at 102
        candle(5, 101.5, 99.0, 99.7),
        candle(6, 103.0, 100.5, 101.2),  # breakout
        candle(7, 101.5, 99.8, 101.0),  # retest
        candle(8, 102.0, 100.5, 101.9),  # only 0.05 ATR below resistance
    ]
    monkeypatch.setattr(structure, "confirmed_pivots", lambda *_args, **_kwargs: ([(2, 100.0), (4, 102.0)], []))
    monkeypatch.setattr(structure, "atr", lambda *_args, **_kwargs: 2.0)

    result = structure.breakout_and_retest(values, "LONG", left=1, right=1, max_extension_atr=2.0)
    assert result["confirmed"] is False


def test_nearest_resistance_room_ignores_resistance_broken_on_last_candle(monkeypatch):
    import screener.structure as structure

    values = [
        candle(0, 99, 97, 98), candle(1, 99, 97, 98),
        candle(2, 100, 98, 99),
        candle(3, 101.5, 99.0, 99.5),
        candle(4, 102.0, 99.0, 99.6),
        candle(5, 101.5, 99.0, 99.7),
        candle(6, 103.0, 100.5, 101.2),
        candle(7, 101.5, 99.8, 101.0),
        candle(8, 103.0, 101.0, 102.1),  # closes through resistance
    ]
    monkeypatch.setattr(structure, "confirmed_pivots", lambda *_args, **_kwargs: ([(2, 100.0), (4, 102.0)], []))
    monkeypatch.setattr(structure, "atr", lambda *_args, **_kwargs: 2.0)

    result = structure.breakout_and_retest(values, "LONG", left=1, right=1, max_extension_atr=2.0)
    assert result["confirmed"] is True


def test_all_short_structure_detectors_return_atr14_when_history_is_sufficient():
    from screener.structure import atr, bearish_structure_break, failed_breakout_rejection, weak_bounce_rejection

    values = [candle(i, 99.0, 97.0, 98.0) for i in range(30)]
    expected = atr(values)
    assert expected is not None and expected > 0
    assert abs(bearish_structure_break(values)["atr14"] - expected) < 1e-12
    assert abs(weak_bounce_rejection(values)["atr14"] - expected) < 1e-12
    assert abs(failed_breakout_rejection(values)["atr14"] - expected) < 1e-12
