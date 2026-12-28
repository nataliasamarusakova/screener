from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any

from .metrics import EnrichedRow
from .models import Check, MarketStats, ScenarioResult


def _check(name: str, condition: bool | None, actual: str, rule: str) -> Check:
    return Check(name=name, passed=condition, actual=actual, rule=rule)


def _between(value: float | None, low: float, high: float) -> bool | None:
    return None if value is None else low <= value <= high


def _ge(value: float | None, threshold: float) -> bool | None:
    return None if value is None else value >= threshold


def _le(value: float | None, threshold: float) -> bool | None:
    return None if value is None else value <= threshold


def _gt(value: float | None, threshold: float = 0.0) -> bool | None:
    return None if value is None else value > threshold


def _lt(value: float | None, threshold: float = 0.0) -> bool | None:
    return None if value is None else value < threshold


def _no_flags(flags: list[str]) -> bool:
    return not flags


def _symbol_base(symbol: str) -> str:
    value = str(symbol or "").upper().strip().split(".", 1)[0]
    for suffix in ("_PERPETUAL", "-PERPETUAL", "_PERP", "-PERP", "PERPETUAL", "PERP", "_SWAP", "-SWAP"):
        if value.endswith(suffix):
            value = value[:-len(suffix)]
            break
    for quote in ("USDT", "USDC", "BUSD", "FDUSD", "TUSD", "USD", "BTC", "ETH", "BNB", "EUR"):
        if value.endswith(quote) and len(value) > len(quote):
            value = value[:-len(quote)]
            break
    return value


def _oi_growth_min(symbol: str, thresholds: dict[str, Any]) -> float:
    # P1's lower major-asset threshold applies to BTC and ETH only. Prefix
    # matching incorrectly classified ETHFI/ETHW/BTCDOM as majors.
    base_asset = _symbol_base(symbol)
    is_major = base_asset in {"BTC", "ETH"}
    key = "oi_4h_major_pct" if is_major else "oi_4h_alt_pct"
    default = 0.3 if is_major else 1.0
    return float(thresholds.get(key, default))


def _result(row: EnrichedRow, scenario: str, direction: str, checks: list[Check], status: str = "NOT_MET", reason: str = "", technical: dict[str, Any] | None = None) -> ScenarioResult:
    # A small set of P1 scenarios explicitly allows opposed F/S and OI signs.
    # Preserve the general observation-only guard everywhere else.
    oi_4h = row.market.oi_chg4h_pct
    futures_flow = row.market.futures_imbalance_4h
    spot_flow = row.market.spot_imbalance_4h
    scenario_code = str(scenario or "").split(" — ", 1)[0].strip().upper()
    if scenario_code == "LONG C" and status in {"TRIGGER", "CONFIRMED_SIGNAL", "CONFIRMED_SIGNAL_WITH_WARNING"}:
        status = "OBSERVATION"
        warning = (
            "LONG C has no defined structural entry anchor or notification gate in P1; "
            "keep it observation only until those rules are specified and validated."
        )
        reason = f"{reason}; {warning}" if reason else warning
    opposed_flow_oi = (
        oi_4h is not None
        and futures_flow is not None
        and spot_flow is not None
        and (
            (oi_4h > 0 and futures_flow < 0 and spot_flow < 0)
            or (oi_4h < 0 and futures_flow > 0 and spot_flow > 0)
        )
    )
    native_opposed_allowed = (
        (
            scenario_code in {"SHORT A", "SHORT B", "SHORT C", "SHORT E"}
            and oi_4h is not None and oi_4h > 0
            and futures_flow is not None and futures_flow < 0
            and spot_flow is not None and spot_flow < 0
        )
        or (
            scenario_code in {"LONG B", "LONG D"}
            and oi_4h is not None and oi_4h < 0
            and futures_flow is not None and futures_flow > 0
            and spot_flow is not None and spot_flow > 0
        )
    )
    flow_oi_observation_only = opposed_flow_oi and not native_opposed_allowed
    if flow_oi_observation_only and status not in {"NOT_MET", "BLOCKED_QUALITY", "BLOCKED_CAUSALITY", "OBSERVATION"}:
        status = "OBSERVATION"
        warning = "Opposed F/S flow and OI 4H direction: observation only; signal delivery is blocked."
        reason = f"{reason}; {warning}" if reason else warning

    # A PFR OI_W sign reversal is qualitative in P1: retain it as a warning
    # only after the scenario's numeric and chart confirmation are complete.
    market = row.market
    funding_sign_reversal = (
        market.fr_oiw_pct is not None
        and market.pfr_oiw_pct is not None
        and market.fr_oiw_pct * market.pfr_oiw_pct < 0
    )
    if status == "CONFIRMED_SIGNAL" and funding_sign_reversal:
        status = "CONFIRMED_SIGNAL_WITH_WARNING"
        warning = "PFR OI_W changes sign versus current FR OI_W; qualitative warning only (P1 has no numeric cutoff)."
        reason = f"{reason}; {warning}" if reason else warning

    return ScenarioResult(
        symbol=row.market.symbol,
        name=row.market.name,
        scenario=scenario,
        direction=direction,
        checks=checks,
        quality_flags=list(row.quality_flags),
        status=status,
        reason=reason,
        technical=technical or {},
    )


def _liquidation_side_is_material(
    side_liquidations_usd: float | None,
    oi_usd: float | None,
    thresholds: dict[str, Any] | None = None,
) -> bool | None:
    """Require a liquidation side to matter in USD terms or relative to OI."""
    thresholds = thresholds or {}
    min_usd = max(0.0, float(thresholds.get("liquidation_min_side_usd", 500_000.0)))
    min_oi_ratio = max(0.0, float(thresholds.get("liquidation_min_side_oi_ratio", 0.005)))
    if side_liquidations_usd is None:
        return None
    try:
        amount = float(side_liquidations_usd)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(amount) or amount < 0:
        return None
    if amount >= min_usd:
        return True
    if oi_usd is None:
        return None
    try:
        open_interest = float(oi_usd)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(open_interest) or open_interest <= 0:
        return None
    return amount / open_interest >= min_oi_ratio


def _is_cascade(row: EnrichedRow, thresholds: dict[str, Any] | None = None) -> bool | None:
    """Conservative SHORT prohibition for a possible long-liquidation flush.

    The global P1 prohibition is broader than the explicit SHORT D signature:
    a high long-liquidation share plus falling OI on both reported horizons is
    enough to block fresh SHORT candidates. F/S negativity remains a separate
    required condition for the SHORT D scenario itself. The prompt does not
    quantify "near the 24H low", so this guard intentionally errs on the side
    of blocking shorts until a 1H bounce/rejection is established.
    """
    m = row.market
    known_liquidations = m.liq_long24_usd is not None and m.liq_short24_usd is not None
    if known_liquidations:
        long_liqs = float(m.liq_long24_usd)
        short_liqs = float(m.liq_short24_usd)
        if all(map(lambda value: value >= 0, (long_liqs, short_liqs))) and long_liqs + short_liqs == 0:
            return False
    # Apply known predicates before propagating missing values. A known
    # non-negative OI change, or a known long-liquidation share below 80%,
    # already disproves the cascade regardless of other missing fields.
    known_predicates = (
        (row.long_liq_share, lambda value: value >= 0.80),
        (_liquidation_side_is_material(m.liq_long24_usd, m.oi_usd, thresholds), lambda value: value >= 1.0),
        (m.oi_chg24_pct, lambda value: value < 0),
        (m.oi_chg4h_pct, lambda value: value < 0),
    )
    normalized_values: list[float | None] = []
    for value, predicate in known_predicates:
        if value is None:
            normalized_values.append(None)
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            normalized_values.append(None)
            continue
        if not math.isfinite(number):
            normalized_values.append(None)
            continue
        normalized_values.append(number)
        if not predicate(number):
            return False
    if any(value is None for value in normalized_values):
        return None
    return True


def _strong_flow_confirmation(row: EnrichedRow, stats: MarketStats, sign: int) -> bool | None:
    f, s = row.market.futures_imbalance_4h, row.market.spot_imbalance_4h
    if (f is not None and sign*f <= 0) or (s is not None and sign*s <= 0):
        return False
    if f is None or s is None:
        return None
    key = "buy" if sign > 0 else "sell"
    f_cert = row.flow_rank_certainty.get("F", {}).get(key)
    s_cert = row.flow_rank_certainty.get("S", {}).get(key)
    if f_cert is True or s_cert is True:
        return True
    if f_cert is None or s_cert is None:
        return None
    return False


def _strong_spot_confirmation(row: EnrichedRow, stats: MarketStats, sign: int) -> bool | None:
    s = row.market.spot_imbalance_4h
    if s is None:
        return None
    if sign*s <= 0:
        return False
    return row.flow_rank_certainty.get("S", {}).get("buy" if sign > 0 else "sell")


def evaluate_scenarios(
    row: EnrichedRow,
    stats: MarketStats,
    p1: dict[str, Any],
    *,
    technical: dict[str, Any] | None = None,
    history: list[dict[str, Any]] | None = None,
    as_of: datetime | None = None,
) -> list[ScenarioResult]:
    m = row.market
    t = p1.get("thresholds", {})
    s = p1.get("scenario", {})
    structure_cfg = p1.get("structure", {})
    technical = technical or {}
    history = history or []
    no_flags = _no_flags(row.quality_flags)
    oi_min = _oi_growth_min(m.symbol, t)
    out: list[ScenarioResult] = []

    # LONG A — Trend Continuation
    flow_ok = _strong_flow_confirmation(row, stats, 1)
    checks = [
        _check("F/S positive; at least one strong", flow_ok, f"F={m.futures_imbalance_4h}; S={m.spot_imbalance_4h}; strong_F={row.f_strong_buy}; strong_S={row.s_strong_buy}", "F>0 and S>0 and (F or S in top 15%)"),
        _check("OI 4H growth", _ge(m.oi_chg4h_pct, oi_min), f"{m.oi_chg4h_pct}% (threshold +{oi_min}%)", f">={oi_min}%"),
        _check("Price change 24H", _between(m.chg24_pct, 1.0, 12.0), f"{m.chg24_pct}%", "+1%..+12%"),
        _check("Funding OI_W", _lt(m.fr_oiw_pct, float(t.get("funding_hot_pct", 0.03))), f"{m.fr_oiw_pct}%", "< +0.03%"),
        _check("L/S 1D", _lt(m.ls_ratio_1d, float(t.get("ls_long_extreme", 2.5))), str(m.ls_ratio_1d), "< 2.5"),
        _check("Quality flags", no_flags, ", ".join(row.quality_flags) or "none", "none"),
    ]
    if bool(structure_cfg.get("long_retest_require_bullish_4h", False)):
        context_4h = technical.get("context_4h") if isinstance(technical.get("context_4h"), dict) else {}
        ema20, ema50 = context_4h.get("ema20"), context_4h.get("ema50")
        bullish_4h = (
            bool(ema20 > ema50)
            if isinstance(ema20, (int, float)) and not isinstance(ema20, bool)
            and isinstance(ema50, (int, float)) and not isinstance(ema50, bool)
            else None
        )
        checks.append(_check(
            "4H EMA20/EMA50 bullish context", bullish_4h,
            f"EMA20={ema20}; EMA50={ema50}", "EMA20 > EMA50; missing 4H history is UNKNOWN",
        ))
    status, reason = "NOT_MET", ""
    if all(c.passed is True for c in checks):
        retest = technical.get("trend_retest_long", {})
        if retest.get("confirmed") is True:
            status, reason = "CONFIRMED_SIGNAL", "All P1 table conditions and the closed 1H breakout/retest are confirmed"
        else:
            status, reason = "WAITING_FOR_1H_BREAKOUT_RETEST", "P1 table conditions pass, but the closed 1H breakout/retest is not confirmed"
    out.append(_result(row, "LONG A — Trend Continuation", "LONG", checks, status, reason, {"trend_retest_long": technical.get("trend_retest_long")}))

    # LONG B — Spot Accumulation
    spot_seq = technical.get("spot_sequence_ok")
    higher_low = technical.get("higher_low", {})
    checks = [
        _check("Strong positive Spot", _strong_spot_confirmation(row, stats, 1), f"S={m.spot_imbalance_4h}; rank={row.s_rank_desc}", "S>0 and top 15%"),
        _check("F range", _between(m.futures_imbalance_4h, -10.0, 2.0), f"{m.futures_imbalance_4h}", "-10..+2"),
        _check("OI 4H range", _between(m.oi_chg4h_pct, -2.0, 1.0), f"{m.oi_chg4h_pct}%", "-2%..+1%"),
        _check("Price change 24H", _between(m.chg24_pct, -4.0, 6.0), f"{m.chg24_pct}%", "-4%..+6%"),
        _check("Funding OI_W", _le(m.fr_oiw_pct, 0.01), f"{m.fr_oiw_pct}%", "<= +0.01%"),
        _check("L/S 1D", _lt(m.ls_ratio_1d, 1.8), str(m.ls_ratio_1d), "< 1.8"),
        _check("Quality flags", no_flags, ", ".join(row.quality_flags) or "none", "none"),
    ]
    if all(c.passed is True for c in checks):
        if spot_seq is True and higher_low.get("confirmed") is True and no_flags:
            status, reason = "CONFIRMED_SIGNAL", "Three separate positive Spot snapshots and the 1H higher low are confirmed"
        else:
            status, reason = "WAITING_FOR_HISTORY_OR_HIGHER_LOW", "Table conditions met; still need 3 positive Spot snapshots spaced about 4h apart and a 1H higher low"
    else:
        status, reason = "NOT_MET", ""
    out.append(_result(row, "LONG B — Spot Accumulation", "LONG", checks, status, reason, {"spot_sequence_ok": spot_seq, "higher_low": higher_low}))

    # LONG C — Short Squeeze, two-stage rule. The phrase 'significant short liquidations' is not quantified in P1.
    short_liq_min = float(s.get("short_squeeze_min_short_liqs_usd", 0.0))
    prep_checks = [
        _check("Funding preparation", _le(m.fr_oiw_pct, float(t.get("funding_negative_pct", -0.005))), f"{m.fr_oiw_pct}%", "<= -0.005%"),
        _check("L/S preparation", _le(m.ls_ratio_1d, float(t.get("ls_short_extreme", 0.9))), str(m.ls_ratio_1d), "<= 0.9"),
    ]
    trigger_checks = prep_checks + [
        _check("F positive", _gt(m.futures_imbalance_4h), str(m.futures_imbalance_4h), "> 0"),
        _check("1H price rising", technical.get("rising_1h"), str(technical.get("rising_1h")), "Latest closed 1H close > previous closed 1H close"),
        _check("OI 4H cap", _le(m.oi_chg4h_pct, 0.5), f"{m.oi_chg4h_pct}%", "<= +0.5%"),
        _check("Short liquidations significant", _ge(m.liq_short24_usd, short_liq_min) if short_liq_min > 0 else None, f"${m.liq_short24_usd:,.0f}" if m.liq_short24_usd is not None else "n/a", f">= ${short_liq_min:,.0f}" if short_liq_min > 0 else "UNDEFINED: configure a USD threshold"),
        _check("Spot not below -3", _ge(m.spot_imbalance_4h, -3.0), str(m.spot_imbalance_4h), ">= -3"),
        _check("No vertical pump", False if ((m.chg24_pct is not None and m.chg24_pct > 12.0) or (m.vol_mktcap_ratio is not None and m.vol_mktcap_ratio > 2.0)) else (None if m.chg24_pct is None or m.vol_mktcap_ratio is None else True), f"price24={m.chg24_pct}%; VOL24H/MktCap={m.vol_mktcap_ratio}", "price24 <= +12% and VOL24H/MktCap <= 2"),
        _check("Quality flags", no_flags, ", ".join(row.quality_flags) or "none", "none"),
    ]
    if all(c.passed is True for c in trigger_checks):
        status, reason = "TRIGGER", "Both LONG C stages passed; chart still required for entry"
        visible_checks = trigger_checks
    elif all(c.passed is True for c in prep_checks):
        quality_check = _check("Quality flags", no_flags, ", ".join(row.quality_flags) or "none", "none")
        if no_flags:
            status, reason = "PREPARATION", "Preparation stage passed (2/2); squeeze trigger is not confirmed"
            visible_checks = prep_checks
        else:
            status, reason = "BLOCKED_QUALITY", "Preparation conditions pass, but market-quality flags prevent even a preparation candidate"
            visible_checks = prep_checks + [quality_check]
    else:
        status, reason = "NOT_MET", ""
        visible_checks = trigger_checks
    trigger_details = [
        {"name": check.name, "passed": check.passed, "actual": check.actual, "rule": check.rule}
        for check in trigger_checks[len(prep_checks):]
    ]
    out.append(_result(row, "LONG C — Short Squeeze", "LONG", visible_checks, status, reason, {
        "preparation_checks": [c.passed for c in prep_checks],
        "trigger_checks": trigger_details,
    }))

    # LONG D — Post-Long-Flush Reversal
    checks = [
        _check("Long liquidation share", _ge(row.long_liq_share, 0.80), f"{row.long_liq_share:.2%}" if row.long_liq_share is not None else "n/a", ">= 80%"),
        _check("OI 24H", _le(m.oi_chg24_pct, -5.0), f"{m.oi_chg24_pct}%", "<= -5%"),
        _check("Price 24H", _le(m.chg24_pct, -4.0), f"{m.chg24_pct}%", "<= -4%"),
        _check("Spot positive", _gt(m.spot_imbalance_4h), str(m.spot_imbalance_4h), "> 0"),
        _check("F not below universe median", None if m.futures_imbalance_4h is None or stats.median_f_lower is None or stats.median_f_upper is None else True if m.futures_imbalance_4h >= stats.median_f_upper else False if m.futures_imbalance_4h < stats.median_f_lower else None, f"{m.futures_imbalance_4h} vs median bounds [{stats.median_f_lower}, {stats.median_f_upper}]", "F >= full-population median F"),
        _check(
            "Long liquidations material",
            _liquidation_side_is_material(m.liq_long24_usd, m.oi_usd, t),
            f"${m.liq_long24_usd:,.0f}" if m.liq_long24_usd is not None else "n/a",
            f">= ${float(t.get('liquidation_min_side_usd', 500_000.0)):,.0f} or >= {float(t.get('liquidation_min_side_oi_ratio', 0.005)):.3%} of OI",
        ),
    ]
    if all(c.passed is True for c in checks):
        if not no_flags:
            status, reason = "BLOCKED_QUALITY", "Data pattern matches but market-quality flags exclude this market"
        elif higher_low.get("confirmed") is True:
            status, reason = "CONFIRMED_SIGNAL", "All P1 table conditions and the 1H higher low are confirmed"
        else:
            status, reason = "WAITING_FOR_HIGHER_LOW", "P1 table conditions pass, but LONG D is not confirmed until a 1H higher low forms"
    else:
        status, reason = "NOT_MET", ""
    out.append(_result(row, "LONG D — Post-Long-Flush Reversal", "LONG", checks, status, reason, {"higher_low": higher_low, "liq_coverage_of_oi_drop_pct": row.liquidation_coverage_of_oi_drop_pct}))

    # SHORT A — Trend Continuation
    flow_ok = _strong_flow_confirmation(row, stats, -1)
    cascade = _is_cascade(row, t)
    checks = [
        _check("F/S negative; at least one strong", flow_ok, f"F={m.futures_imbalance_4h}; S={m.spot_imbalance_4h}; strong_F={row.f_strong_sell}; strong_S={row.s_strong_sell}", "F<0 and S<0 and (F or S in bottom 15%)"),
        _check("OI 4H growth", _ge(m.oi_chg4h_pct, oi_min), f"{m.oi_chg4h_pct}% (threshold +{oi_min}%)", f">={oi_min}%"),
        _check("Price change 24H", _between(m.chg24_pct, -12.0, -1.0), f"{m.chg24_pct}%", "-12%..-1%"),
        _check("Funding OI_W", _ge(m.fr_oiw_pct, float(t.get("funding_negative_pct", -0.005))), f"{m.fr_oiw_pct}%", ">= -0.005%"),
        _check("L/S 1D", _ge(m.ls_ratio_1d, float(t.get("ls_short_extreme", 0.9))), str(m.ls_ratio_1d), ">= 0.9"),
        _check("No cascade", None if cascade is None else not cascade, str(cascade), "SHORT D cascade signs must not all be present"),
        _check("Quality flags", no_flags, ", ".join(row.quality_flags) or "none", "none"),
    ]
    if all(c.passed is True for c in checks):
        retest = technical.get("trend_retest_short", {})
        if retest.get("confirmed") is True:
            status, reason = "CONFIRMED_SIGNAL", "All P1 table conditions and the closed 1H breakdown/retest are confirmed"
        else:
            status, reason = "WAITING_FOR_1H_BREAKDOWN_RETEST", "P1 table conditions pass, but the closed 1H breakdown/retest is not confirmed"
    else:
        status, reason = "NOT_MET", ""
    out.append(_result(row, "SHORT A — Trend Continuation", "SHORT", checks, status, reason, {"trend_retest_short": technical.get("trend_retest_short"), "cascade": cascade}))

    # SHORT B — Spot Distribution
    checks = [
        _check("Strong negative Spot", _strong_spot_confirmation(row, stats, -1), f"S={m.spot_imbalance_4h}; rank={row.s_rank_desc}", "S<0 and bottom 15%"),
        _check("F range", _between(m.futures_imbalance_4h, -2.0, 10.0), str(m.futures_imbalance_4h), "-2..+10"),
        _check("OI 4H range", _between(m.oi_chg4h_pct, -1.0, 1.5), f"{m.oi_chg4h_pct}%", "-1%..+1.5%"),
        _check("Price change 24H", _ge(m.chg24_pct, 2.0), f"{m.chg24_pct}%", ">= +2%"),
        _check("Funding OI_W", _ge(m.fr_oiw_pct, 0.01), f"{m.fr_oiw_pct}%", ">= +0.01%"),
        _check("L/S 1D", _ge(m.ls_ratio_1d, 1.3), str(m.ls_ratio_1d), ">= 1.3"),
        _check("No liquidation-cascade prohibition", None if cascade is None else not cascade, str(cascade), "SHORT forbidden during active long-liquidation cascade"),
        _check("Quality flags", no_flags, ", ".join(row.quality_flags) or "none", "none"),
    ]
    if all(c.passed is True for c in checks):
        retest = technical.get("trend_retest_short", {})
        if retest.get("confirmed") is True:
            status, reason = "CONFIRMED_SIGNAL", "SHORT B table conditions and the closed 1H breakdown/retest are confirmed"
        else:
            status, reason = "WAITING_FOR_1H_BREAKDOWN_RETEST", "SHORT B table conditions pass, but the closed 1H breakdown/retest is not confirmed"
    else:
        status, reason = "NOT_MET", ""
    out.append(_result(row, "SHORT B — Spot Distribution", "SHORT", checks, status, reason, {"trend_retest_short": technical.get("trend_retest_short")}))

    # SHORT C — Long Squeeze / Reversal
    checks = [
        _check("Funding hot", _ge(m.fr_oiw_pct, float(t.get("funding_hot_pct", 0.03))), f"{m.fr_oiw_pct}%", ">= +0.03%"),
        _check("L/S 1D crowded long", _ge(m.ls_ratio_1d, float(t.get("ls_long_extreme", 2.5))), str(m.ls_ratio_1d), ">= 2.5"),
        _check("Price change 24H", _ge(m.chg24_pct, 8.0), f"{m.chg24_pct}%", ">= +8%"),
        _check("OI change 24H", _ge(m.oi_chg24_pct, 10.0), f"{m.oi_chg24_pct}%", ">= +10%"),
        _check("F reversed down", _le(m.futures_imbalance_4h, -2.0), str(m.futures_imbalance_4h), "<= -2"),
        _check("S not positive excess", _le(m.spot_imbalance_4h, 2.0), str(m.spot_imbalance_4h), "<= +2"),
        _check("OI 4H cap", _le(m.oi_chg4h_pct, 0.5), f"{m.oi_chg4h_pct}%", "<= +0.5%"),
        _check("No liquidation-cascade prohibition", None if cascade is None else not cascade, str(cascade), "SHORT forbidden during active long-liquidation cascade"),
        _check("Quality flags", no_flags, ", ".join(row.quality_flags) or "none", "none"),
    ]
    if all(c.passed is True for c in checks):
        structure = technical.get("bearish_structure_break", {})
        retest = technical.get("trend_retest_short", {})
        if structure.get("confirmed") is True and retest.get("confirmed") is True and no_flags:
            status, reason = "CONFIRMED_SIGNAL", "SHORT C table conditions, bearish 1H break and successful breakdown retest are confirmed"
        else:
            status, reason = "WAITING_FOR_1H_STRUCTURE_BREAK", "SHORT C table conditions pass, but 1H break and successful retest are not both confirmed"
    else:
        status, reason = "NOT_MET", ""
    out.append(_result(row, "SHORT C — Long Squeeze / Reversal", "SHORT", checks, status, reason, {
        "bearish_structure_break": technical.get("bearish_structure_break"),
        "trend_retest_short": technical.get("trend_retest_short"),
    }))

    # SHORT D — Long liquidation pressure is context-only in P1. USD OI change
    # is price-sensitive and cannot prove that liquidations caused the decline.
    coverage = row.liquidation_coverage_of_oi_drop_pct
    min_oi_drop_usd = max(0.0, float(t.get("oi_24h_min_drop_usd_for_liq_coverage", 1_000_000.0)))
    min_oi_drop_pct = float(t.get("oi_24h_min_drop_pct_for_short_d", -1.0))
    oi_usd_material = None if m.oi_chg24_usd is None else m.oi_chg24_usd <= -min_oi_drop_usd
    oi_pct_material = None if m.oi_chg24_pct is None else m.oi_chg24_pct <= min_oi_drop_pct
    material_oi_decline = (True if True in (oi_usd_material,oi_pct_material)
                           else None if None in (oi_usd_material,oi_pct_material) else False)
    checks = [
        _check("Long liquidation share", _ge(row.long_liq_share, 0.80), f"{row.long_liq_share:.2%}" if row.long_liq_share is not None else "n/a", ">= 80%"),
        _check("OI 24H negative", _lt(m.oi_chg24_pct), f"{m.oi_chg24_pct}%", "< 0%"),
        _check("OI 4H negative", _lt(m.oi_chg4h_pct), f"{m.oi_chg4h_pct}%", "< 0%"),
        _check("F negative", _lt(m.futures_imbalance_4h), str(m.futures_imbalance_4h), "< 0"),
        _check("S negative", _lt(m.spot_imbalance_4h), str(m.spot_imbalance_4h), "< 0"),
        _check("OI 24H decline material", material_oi_decline, f"{m.oi_chg24_pct}% / {m.oi_chg24_usd} USD", f"<= {min_oi_drop_pct:g}% or <= -${min_oi_drop_usd:,.0f}"),
        _check(
            "Long liquidations material",
            _liquidation_side_is_material(m.liq_long24_usd, m.oi_usd, t),
            f"${m.liq_long24_usd:,.0f}" if m.liq_long24_usd is not None else "n/a",
            f">= ${float(t.get('liquidation_min_side_usd', 500_000.0)):,.0f} or >= {float(t.get('liquidation_min_side_oi_ratio', 0.005)):.3%} of OI",
        ),
        _check("Quality flags", no_flags, ", ".join(row.quality_flags) or "none", "none"),
    ]
    core_pattern = all(c.passed is True for c in checks[:5])
    core_pressure = core_pattern and checks[5].passed is True and checks[6].passed is True
    if core_pattern and (checks[5].passed is not True or checks[6].passed is not True):
        status, reason = "BLOCKED_CAUSALITY", "OI 24H decline or long-liquidation amount is below its configured materiality floor"
    elif core_pressure and not no_flags:
        status, reason = "BLOCKED_QUALITY", "Cascade pattern present but quality flags exclude this market"
    elif all(c.passed is True for c in checks):
        rejection = technical.get("weak_bounce_rejection", {})
        if rejection.get("confirmed") is True:
            status, reason = "OBSERVATION", "Long-liquidation pressure and a 1H rejection are present; P1 treats SHORT D as context only, not an entry signal"
        else:
            status, reason = "WAIT_BOUNCE", "Long-liquidation pressure context is present; SHORT is prohibited at the low. Wait for a weak bounce and rejection at resistance."
    else:
        status, reason = "NOT_MET", ""
    out.append(_result(row, "SHORT D — Long Liquidation Pressure", "SHORT", checks, status, reason, {
        "weak_bounce_rejection": technical.get("weak_bounce_rejection"),
        "liq_to_usd_oi_change_ratio_pct_diagnostic_only": coverage,
        "entry_alert_enabled": False,
    }))

    # SHORT E — Failed Short Squeeze. Three distinct, recent committed table
    # observations are required. The current live poll is evaluated separately;
    # service.py deliberately commits a due snapshot only after this evaluation.
    latest_three = history[-3:] if len(history) >= 3 else []
    interval_hours = max(0.0, float(s.get("snapshot_interval_hours", 4.0)))
    tolerance_seconds = max(0, int(s.get("snapshot_interval_tolerance_minutes", 10))) * 60.0
    history_times = []
    if len(latest_three) == 3:
        for item in latest_three:
            try:
                stamp = datetime.fromisoformat(str(item["snapshot_at"]))
            except (KeyError, TypeError, ValueError):
                history_times = []
                break
            if stamp.tzinfo is None:
                stamp = stamp.replace(tzinfo=timezone.utc)
            history_times.append(stamp.astimezone(timezone.utc))
    expected_seconds = interval_hours * 3600.0
    spacing_ok = len(history_times) == 3 and all(
        expected_seconds <= (later - earlier).total_seconds() <= expected_seconds + tolerance_seconds
        for earlier, later in zip(history_times, history_times[1:])
    )
    reference_time = as_of or datetime.now(timezone.utc)
    if reference_time.tzinfo is None:
        reference_time = reference_time.replace(tzinfo=timezone.utc)
    fresh_latest = False
    if history_times:
        latest_age = (reference_time.astimezone(timezone.utc) - history_times[-1]).total_seconds()
        fresh_latest = -300.0 <= latest_age <= expected_seconds + tolerance_seconds
    history_ready = bool(spacing_ok and fresh_latest)
    initial = latest_three[0] if history_ready else None
    previous = latest_three[1] if history_ready else None
    initial_short_dominant = None
    initial_oi_falling = None
    prior_flow_not_down = None
    latest_saved_flow_not_down = None
    initial_short_liqs_material = None
    short_liqs_value: float | None = None
    if initial:
        long_liqs = initial.get("liq_long24_usd")
        short_liqs = initial.get("liq_short24_usd")
        try:
            long_liqs_value = float(long_liqs) if long_liqs is not None else None
            short_liqs_value = float(short_liqs) if short_liqs is not None else None
            if (
                long_liqs_value is not None and short_liqs_value is not None
                and math.isfinite(long_liqs_value) and math.isfinite(short_liqs_value)
                and long_liqs_value >= 0 and short_liqs_value >= 0
            ):
                initial_short_dominant = short_liqs_value > long_liqs_value
        except (TypeError, ValueError):
            initial_short_dominant = None
        initial_short_liqs_material = _liquidation_side_is_material(
            short_liqs_value,
            initial.get("oi_usd"),
            t,
        )
        oi24 = initial.get("oi_chg24_pct")
        initial_oi_falling = oi24 < 0 if oi24 is not None else None
    def saved_flow_not_down(item: dict[str, Any] | None) -> bool | None:
        if item is None or item.get("futures_imbalance_4h") is None or item.get("spot_imbalance_4h") is None:
            return None
        try:
            futures = float(item["futures_imbalance_4h"])
            spot = float(item["spot_imbalance_4h"])
        except (TypeError, ValueError):
            return None
        if not math.isfinite(futures) or not math.isfinite(spot):
            return None
        return futures >= 0 and spot >= 0

    if previous:
        prior_flow_not_down = saved_flow_not_down(previous)
    if history_ready:
        latest_saved_flow_not_down = saved_flow_not_down(latest_three[2])
    failed_breakout = technical.get("failed_breakout_rejection", {}).get("confirmed")
    live_flow_down = (
        None if m.futures_imbalance_4h is None or m.spot_imbalance_4h is None
        else (m.futures_imbalance_4h < 0 and m.spot_imbalance_4h < 0)
    )
    # The historical snapshots establish that flow was not already bearish.
    # The live Coinalyze poll confirms the turn. A due live poll must not first
    # overwrite the latest historical observation before this evaluation.
    checks = [
        _check("Three fresh comparable 4H snapshots available", history_ready, f"latest 3 spacing valid={spacing_ok}; latest fresh={fresh_latest}", "three consecutive observations spaced 4h..4h + late-poll tolerance; latest age <= interval + tolerance"),
        _check("Earlier short liquidations dominated", initial_short_dominant, str(initial_short_dominant), "Snapshot t−2: Short Liqs > Long Liqs"),
        _check(
            "Earlier short liquidations material",
            initial_short_liqs_material,
            f"${short_liqs_value:,.0f}" if short_liqs_value is not None else "n/a",
            f">= ${float(t.get('liquidation_min_side_usd', 500_000.0)):,.0f} or >= {float(t.get('liquidation_min_side_oi_ratio', 0.005)):.3%} of OI",
        ),
        _check("Earlier OI was falling", initial_oi_falling, str(initial_oi_falling), "Snapshot t−2: OI Chg 24H < 0"),
        _check("Earlier saved F/S were not bearish", prior_flow_not_down, str(prior_flow_not_down), "Snapshot t−1: F>=0 and S>=0"),
        _check("Latest saved F/S were not bearish", latest_saved_flow_not_down, str(latest_saved_flow_not_down), "Latest saved snapshot t0: F>=0 and S>=0"),
        _check("Live F/S turned bearish", live_flow_down, f"current F={m.futures_imbalance_4h}; S={m.spot_imbalance_4h}", "Current live Coinalyze poll: F<0 and S<0"),
        _check("Breakout failed on 1H", failed_breakout, str(failed_breakout), "Recent high above swing high; latest 1H close back below"),
        _check("No liquidation-cascade prohibition", None if cascade is None else not cascade, str(cascade), "SHORT forbidden during active long-liquidation cascade"),
        _check("Quality flags", no_flags, ", ".join(row.quality_flags) or "none", "none"),
    ]
    non_chart_checks_pass = all(
        check.passed is True for check in checks if check.name not in {"Breakout failed on 1H","Quality flags"}
    )
    if non_chart_checks_pass and failed_breakout is True and no_flags:
        status, reason = "CONFIRMED_SIGNAL", "Three distinct snapshots, material short liquidations, non-bearish saved flow and 1H failed-breakout structure align"
    elif non_chart_checks_pass and not no_flags:
        status, reason = "BLOCKED_QUALITY", "Short-squeeze history aligns, but quality flags block the setup"
    elif non_chart_checks_pass:
        status, reason = "WAITING_FOR_1H_FAILED_BREAKOUT", "History and live-flow predicates pass; a fresh 1H failed-breakout confirmation is still required"
    else:
        status, reason = "NOT_MET", "Requires three distinct snapshots, material short liquidations, earlier non-bearish flow, a live F/S turn-down and 1H failed-breakout structure"
    out.append(_result(row, "SHORT E — Failed Short Squeeze", "SHORT", checks, status, reason, {"failed_breakout_rejection": technical.get("failed_breakout_rejection")}))

    return out
