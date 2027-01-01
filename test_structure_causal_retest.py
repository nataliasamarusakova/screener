"""Regression fixtures for the ATR-at-retest-close invariant.

The first fixture is the exact contiguous 29 closed ZEC candles from
2026-12-28..29's preserved data, OHLC only (volumes do not affect ATR).
The other checks use standard-library patching to isolate geometry,
so the file can also be executed without pytest or third-party APIs.
"""
import math
from unittest.mock import patch

from screener.models import Candle
from screener.structure import atr, breakout_and_retest

H = 3_600_000
ZEC_OHLC = (
    (1798466400000, 789.09, 790.34, 781.19, 786.55),
    (1798470000000, 786.55, 797.0, 784.71, 788.51),
    (1798473600000, 788.51, 796.39, 784.7, 795.32),
    (1798477200000, 795.31, 797.48, 790.22, 790.9),
    (1798480800000, 790.89, 799.96, 788.33, 793.48),
    (1798484400000, 793.48, 797.48, 791.32, 797.03),
    (1798488000000, 796.98, 819.74, 796.57, 811.69),
    (1798491600000, 811.69, 816.95, 802.43, 802.59),
    (1798495200000, 802.6, 809.38, 797.94, 804.98),
    (1798498800000, 804.99, 824.98, 802.19, 817.72),
    (1798502400000, 817.73, 821.08, 811.12, 813.26),
    (1798506000000, 813.25, 819.28, 811.07, 815.85),
    (1798509600000, 815.85, 821.95, 811.37, 819.35),
    (1798513200000, 819.34, 829.5, 819.19, 827.96),
    (1798516800000, 827.95, 832.54, 825.14, 825.62),
    (1798520400000, 825.62, 829.97, 822.5, 825.22),
    (1798524000000, 825.22, 828.37, 821.3, 822.52),
    (1798527600000, 822.51, 822.78, 811.0, 813.01),
    (1798531200000, 813.01, 821.81, 808.26, 819.07),
    (1798534800000, 819.06, 820.0, 814.35, 817.8),
    (1798538400000, 817.8, 819.15, 811.57, 814.56),
    (1798542000000, 814.55, 817.28, 810.11, 813.16),
    (1798545600000, 813.15, 823.56, 811.9, 821.12),
    (1798549200000, 821.13, 824.69, 816.72, 820.57),
    (1798552800000, 820.57, 854.4, 819.39, 839.03),
    (1798556400000, 839.04, 850.3, 823.87, 849.36),
    (1798560000000, 849.36, 894.77, 841.54, 863.15),
    (1798563600000, 863.14, 879.58, 855.52, 861.75),
    (1798567200000, 861.7, 864.83, 838.29, 853.98),
)


def _mirror(candles, offset):
    """Price reflection preserves absolute true ranges and swaps LONG/SHORT."""
    return [
        Candle(
            c.open_time_ms, c.close_time_ms, offset - c.open,
            offset - c.low, offset - c.high, offset - c.close,
            c.volume, c.quote_volume, c.trades,
        ) for c in candles
    ]


def _bar(i, open_, high, low, close):
    return Candle(i * H, (i + 1) * H - 1, open_, high, low, close, 1, 1, 1)


def test_zec_retest_touch_cannot_be_accepted_using_later_atr():
    candles = [
        Candle(t, t + H - 1, o, h, l, c, 1, 1, 1)
        for t, o, h, l, c in ZEC_OHLC
    ]
    anchor = 1798556400000
    prefix = candles[:-3]
    assert prefix[-1].open_time_ms == anchor
    causal_atr = atr(prefix)
    later_atr = atr(candles)
    assert math.isclose(causal_atr, 12.116428571428555)
    assert math.isclose(later_atr, 17.512142857142855)
    # This failed touch was inside the later tolerance, but not inside the
    # tolerance actually knowable when the retest candle closed.
    depth = 832.54 - prefix[-1].low
    assert causal_atr * 0.5 < depth < later_atr * 0.5
    for side, values, forbidden in (
        ("LONG", candles, 832.54),
        ("SHORT", _mirror(candles, 2000), 1167.46),
    ):
        for end in range(len(prefix), len(values) + 1):
            result = breakout_and_retest(values[:end], side)
            assert not (
                result.get("confirmed") and math.isclose(result.get("level", 0), forbidden)
                and result.get("retest_open_time_ms") == anchor
            ), (side, end, result)
            # Other levels remain eligible; no blanket change to the strategy.
            if result.get("confirmed"):
                ix = next(i for i, c in enumerate(values) if c.open_time_ms == result["retest_open_time_ms"])
                assert math.isclose(result["retest_atr14"], atr(values[:ix + 1]))
                assert math.isclose(result["retest_tolerance"], 0.25 * result["retest_atr14"])
                assert result["tolerance"] == result["retest_tolerance"]


def test_valid_retest_does_not_disappear_when_later_atr_contracts():
    base = [_bar(i, 96, 98, 94, 96) for i in range(15)]
    base.extend([
        _bar(15, 96, 100, 95, 97),       # pivot
        _bar(16, 97, 99.5, 96.5, 99),    # still below
        _bar(17, 99, 102, 99, 101.5),    # breakout
        _bar(18, 100.2, 102, 98.4, 101.1),  # retest holds with ATR=4, not ATR=2
        _bar(19, 101.1, 102.3, 100.8, 101.5),  # no new retest
    ])
    for side, candles in (("LONG", base), ("SHORT", _mirror(base, 200))):
        pivots = ([(15, 100.0)], []) if side == "LONG" else ([], [(15, 100.0)])
        def fake_atr(values, period=14):
            return 4.0 if values[-1].open_time_ms <= 18 * H else 2.0
        with patch("screener.structure.confirmed_pivots", return_value=pivots),              patch("screener.structure.atr", side_effect=fake_atr):
            before = breakout_and_retest(candles[:-1], side)
            after = breakout_and_retest(candles, side)
        assert before["confirmed"] and after["confirmed"]
        assert before["retest_open_time_ms"] == after["retest_open_time_ms"] == 18 * H
        assert after["retest_atr14"] == 4.0
        assert after["retest_tolerance"] == after["tolerance"] == 1.0
        # The entry/extension guard remains based on current ATR.
        assert after["atr14"] == 2.0
        assert math.isclose(after["extension_atr"], 0.75)


def test_retest_before_atr_warmup_does_not_become_valid_after_warmup():
    base = [
        _bar(0, 98, 99, 97, 98),
        _bar(1, 98, 99, 97, 98),
        _bar(2, 98, 100, 97, 99),       # pivot
        _bar(3, 99, 101.5, 99, 101),    # breakout
        _bar(4, 100.2, 101.2, 99.8, 100.9),  # apparent touch before ATR14 exists
    ]
    base.extend(_bar(i, 100.9, 101.2, 100.6, 100.9) for i in range(5, 19))
    assert atr(base[:5]) is None
    assert atr(base) is not None
    for side, candles in (("LONG", base), ("SHORT", _mirror(base, 200))):
        pivots = ([(2, 100.0)], []) if side == "LONG" else ([], [(2, 100.0)])
        with patch("screener.structure.confirmed_pivots", return_value=pivots):
            result = breakout_and_retest(
                candles, side, retest_lookback=20, retest_max_age_bars=20
            )
        assert not result["confirmed"], (side, result)


def test_retest_atr_window_matches_full_closed_prefix():
    candles = [
        Candle(t, t + H - 1, o, h, l, c, 1, 1, 1)
        for t, o, h, l, c in ZEC_OHLC
    ]
    for ix in range(len(candles)):
        assert atr(candles[max(0, ix - 14):ix + 1]) == atr(candles[:ix + 1])


def test_service_chart_analysis_keeps_retest_atr_separate_from_live_guard_atr():
    from copy import deepcopy
    from types import SimpleNamespace

    from screener.config import DEFAULT_P1_CONFIG
    from screener.models import ScenarioResult
    from screener.service import _structure_atr14, _technical_for_symbol

    candles = [
        Candle(t, t + H - 1, o, h, l, c, 1, 1, 1)
        for t, o, h, l, c in ZEC_OHLC
    ]

    class OfflineBinance:
        def resolve_symbol(self, symbol):
            assert symbol == "ZEC"
            return "ZECUSDT"

        def fetch_candles(self, symbol, interval, limit):
            assert symbol == "ZECUSDT"
            # Only the closed 1H fixture is needed; no real chart request.
            if interval == "4h":
                return []
            assert interval == "1h"
            return candles

    p1 = deepcopy(DEFAULT_P1_CONFIG)
    p1["scanner"]["fetch_15m_context"] = False
    settings = SimpleNamespace(
        p1=p1, binance_kline_limit=300, binance_fetch_orderbook=False,
        maker_fee_bps=2, taker_fee_bps=5,
    )
    technical = _technical_for_symbol(OfflineBinance(), "ZEC", settings)
    assert "candle_error_1h" not in technical
    retest = technical["trend_retest_long"]
    # The archived invalid 832.54 touch is rejected. A separate, truly valid
    # retest at an older pivot may remain available under existing rules.
    assert retest["confirmed"] and retest["level"] == 824.98
    assert math.isclose(retest["retest_atr14"], atr(candles[:-3]))
    assert math.isclose(retest["atr14"], atr(candles))
    result = ScenarioResult(
        symbol="ZEC", name="ZEC", scenario="LONG A — Trend Continuation",
        direction="LONG", checks=[], quality_flags=[], status="CONFIRMED_SIGNAL",
        technical=technical,
    )
    # Entry guards and risk distances still reference the latest closed ATR.
    assert math.isclose(_structure_atr14(result), atr(candles))


if __name__ == "__main__":
    test_zec_retest_touch_cannot_be_accepted_using_later_atr()
    test_valid_retest_does_not_disappear_when_later_atr_contracts()
    test_retest_before_atr_warmup_does_not_become_valid_after_warmup()
    test_retest_atr_window_matches_full_closed_prefix()
    print("PASS: 4 causal retest regression tests (both LONG and SHORT).")
