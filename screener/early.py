"""Pure point-in-time ESS research states. No orders, alerts, or autonomous tuning.

The states WATCH/EARLY/CONFIRMED are experimental observations, not trade
decisions. A frozen calibration is required for EARLY/CONFIRMED. In particular
this module does not interpret OI-weighted funding as whale positions.
"""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median
from typing import Any, Iterable, Mapping


METHOD_ID = "ESS_RAW_PREREG_4H_ANCHORS_2027_01_01"
BLOCK_NAMES = ("forecast", "fact", "spot", "crowd", "accel", "turn")
REQUIRED_FIELDS = (
    "market_cap_usd", "volume24_usd", "oi_usd", "oi_vol_ratio",
    "oi_mktcap_ratio", "chg24_pct", "spot_imbalance_4h", "fr_avg_pct",
    "pfr_oiw_pct", "fr_oiw_pct", "ls_ratio_1d", "oi_chg4h_pct", "oi_chg24_pct",
)
DYNAMIC_FIELDS = (
    "price", "spot_imbalance_4h", "futures_imbalance_4h", "oi_usd",
    "oi_chg4h_pct", "oi_chg24_pct", "oi_chg4h_usd", "oi_chg24_usd",
    "fr_avg_pct", "fr_oiw_pct", "pfr_avg_pct", "pfr_oiw_pct",
    "ls_ratio_1h", "ls_ratio_1d", "long_accounts_1h_pct",
    "long_accounts_1d_pct", "short_accounts_1h_pct", "short_accounts_1d_pct",
    "liq_total24_usd", "liq_long24_usd", "liq_short24_usd",
    "volume24_usd", "market_cap_usd", "oi_mktcap_ratio", "vol_mktcap_ratio",
    "oi_vol_ratio", "chg24_pct", "btc_corr7d",
)
DYNAMIC_HORIZONS = (5, 15, 30, 60, 240)
# An as-of measurement may be at most one nominal scan interval stale.
# This is a data-quality bound, not a trading threshold; never interpolate.
DYNAMIC_MAX_STALENESS = timedelta(minutes=5)
SIZES = ("small", "mid", "large")
REGIMES = ("risk_on", "risk_off", "chop")
SIDES = ("LONG", "SHORT")
MAX_HISTORY = 20
MIN_HISTORY = 5
MAX_HISTORY_AGE = timedelta(days=14)
CONSERVATIVE_LAG = timedelta(minutes=5)
MIN_FIELD_ROWS = 20
MIN_FIELD_COVERAGE = 0.70
MIN_ECDF_ROWS = 30
MIN_CALIBRATION_ROWS = 20
DEFAULT_CALIBRATION_PATH = Path(__file__).with_name("early_calibration.json")
DEFAULT_CALIBRATION_SHA256 = "ba65e9f33f907603af500a4686064087453c43756e0041bd536b2ece87a1ffe2"
_DEFAULT = object()


def number(value: Any) -> float | None:
    if type(value) not in (int, float):
        return None
    try:
        v = float(value)
        return v if math.isfinite(v) else None
    except (ValueError, OverflowError):
        return None


def stamp(value: Any) -> datetime | None:
    try:
        dt = value if isinstance(value, datetime) else datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        return dt.astimezone(timezone.utc) if dt.tzinfo is not None else None
    except (ValueError, TypeError, OverflowError):
        return None


def _ms(dt: datetime) -> datetime:
    # Preserve the same millisecond clock convention used in the research replay.
    return dt.replace(microsecond=dt.microsecond // 1000 * 1000)


def _quantile(values: Iterable[float], q: float) -> float | None:
    a = sorted(v for v in values if number(v) is not None)
    if not a:
        return None
    i = (len(a) - 1) * q
    lo = int(i)
    hi = min(lo + 1, len(a) - 1)
    return a[lo] + (a[hi] - a[lo]) * (i - lo)


def _values(rows: Iterable[Mapping[str, Any]], field: str, *, positive: bool = False) -> list[float]:
    vals = [number(row.get(field)) for row in rows]
    if field == "spot_imbalance_4h":
        vals = [v for v in vals if v is not None and -100 <= v <= 100]
    elif field == "chg24_pct":
        vals = [v for v in vals if v is not None and v > -100]
    return [v for v in vals if v is not None and (not positive or v > 0)]


def _enough(vals: list[float], roster: int) -> bool:
    return roster > 0 and len(vals) >= MIN_FIELD_ROWS and len(vals) / roster >= MIN_FIELD_COVERAGE


def _canonical(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


@dataclass(frozen=True, slots=True)
class CalibrationCell:
    side: str
    size: str
    regime: str
    source: str
    calibration_n: int
    q70: float
    q85: float
    q95: float


@dataclass(frozen=True, slots=True)
class FrozenCalibration:
    """Immutable cutoffs; no automatic fitting from current observations."""
    cells: tuple[CalibrationCell, ...]
    checksum: str = ""
    provenance: str = ""
    trained_until: datetime | None = None

    def __post_init__(self) -> None:
        # Validate even programmatically constructed fixtures/overrides.
        object.__setattr__(self, "cells", tuple(self.cells))
        if self.trained_until is not None:
            normalized = stamp(self.trained_until)
            if normalized is None:
                raise ValueError("Invalid calibration training cutoff")
            object.__setattr__(self, "trained_until", normalized)
        expected = {(side, size, regime) for side in SIDES for size in SIZES for regime in REGIMES}
        keys = set()
        for cell in self.cells:
            key = (cell.side, cell.size, cell.regime)
            if key not in expected or key in keys:
                raise ValueError(f"Invalid or duplicate ESS calibration key: {key}")
            keys.add(key)
            if cell.source not in ("size_regime", "size", "global_side"):
                raise ValueError("Unrecognized ESS cutoff fallback")
            if type(cell.calibration_n) is not int or cell.calibration_n < MIN_CALIBRATION_ROWS:
                raise ValueError("Insufficient frozen calibration sample")
            if any(number(v) is None for v in (cell.q70, cell.q85, cell.q95)):
                raise ValueError("Non-finite frozen ESS cutoff")
            if not 0 <= cell.q70 <= cell.q85 <= cell.q95 <= 1:
                raise ValueError("Frozen ESS cutoffs out of bounds")
        if keys != expected:
            raise ValueError("Incomplete ESS calibration table")

    def get(self, side: str, size: str, regime: str) -> CalibrationCell | None:
        return next((c for c in self.cells if (c.side, c.size, c.regime) == (side, size, regime)), None)


def load_frozen_calibration(path: str | Path = DEFAULT_CALIBRATION_PATH) -> FrozenCalibration:
    """Load exact versioned table and verify content hash, fail closed."""
    def unique_keys(pairs):
        result = {}
        for k, v in pairs:
            if k in result:
                raise ValueError("Duplicate key in ESS calibration")
            result[k] = v
        return result
    with Path(path).open("r", encoding="utf-8") as file:
        envelope = json.load(file, object_pairs_hook=unique_keys)
    if not isinstance(envelope, dict) or envelope.get("method_id") != METHOD_ID or envelope.get("research_only") is not True:
        raise ValueError("Unsupported frozen ESS calibration method")
    expected = envelope.get("sha256")
    body = {k: v for k, v in envelope.items() if k != "sha256"}
    if not isinstance(expected, str) or sha256(_canonical(body)).hexdigest() != expected:
        raise ValueError("ESS calibration checksum mismatch")
    if Path(path).resolve() == DEFAULT_CALIBRATION_PATH.resolve() and expected != DEFAULT_CALIBRATION_SHA256:
        raise ValueError("Default frozen calibration differs from release lock")
    rows = body.get("cells")
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise ValueError("Malformed frozen ESS calibration rows")
    meta = body.get("metadata")
    if not isinstance(meta, dict):
        raise ValueError("Calibration metadata unavailable")
    lo, hi = stamp(meta.get("start_utc")), stamp(meta.get("end_exclusive_utc"))
    if lo is None or hi is None or hi <= lo:
        raise ValueError("Invalid calibration training cutoff")
    return FrozenCalibration(tuple(CalibrationCell(**row) for row in rows), expected,
                             str(body.get("provenance", "")), hi)


@dataclass(slots=True)
class _Frame:
    fetched: datetime
    available: datetime
    actual_available: datetime
    rows: dict[str, dict[str, Any]]
    regime: str | None = None
    breadth: float | None = None
    breadth_short: float | None = None
    sizes: dict[str, str] | None = None
    cap_terciles: tuple[float, float] | None = None
    unchanged: bool = False
    source_hash: str | None = None
    anchor_valid: bool | None = None
    quality_flags: dict[str, list[str] | None] | None = None
    verified_anchor: bool = False
    recent_raw: bool = False


def _normalize_snapshot(snapshot: Mapping[str, Any]) -> tuple[_Frame | None, str | None]:
    if not isinstance(snapshot, Mapping):
        return None, "INVALID_SNAPSHOT"
    if str(snapshot.get("contract_type", "")).upper() != "PERPETUAL":
        return None, "NOT_PERPETUAL"
    ft = stamp(snapshot.get("fetched_at"))
    av = stamp(snapshot.get("available_at"))
    if ft is None or av is None or av < ft:
        return None, "INVALID_SNAPSHOT_TIMESTAMPS"
    if snapshot.get("universe_coverage") != "FULL":
        return None, "PARTIAL_UNIVERSE"
    items = snapshot.get("symbols")
    count = snapshot.get("row_count")
    if not isinstance(items, list) or type(count) is not int or count < MIN_FIELD_ROWS or len(items) != count:
        return None, "INVALID_FULL_ROSTER"
    health = snapshot.get("source_health")
    if isinstance(health, Mapping) and health.get("status") is not None and str(health["status"]).upper() not in ("OK", "RECOVERED_FLOW"):
        return None, "DEGRADED_SOURCE"
    rows: dict[str, dict[str, Any]] = {}
    quality: dict[str, list[str] | None] = {}
    for item in items:
        if not isinstance(item, Mapping):
            return None, "INVALID_ROSTER_ROW"
        raw = item.get("market")
        if not isinstance(raw, Mapping):
            return None, "INVALID_ROSTER_MARKET"
        symbol = item.get("symbol")
        if not isinstance(symbol, str) or not symbol.strip():
            return None, "INVALID_SYMBOL"
        symbol = symbol.strip().upper()
        inner_symbol = raw.get("symbol")
        if inner_symbol is not None and (not isinstance(inner_symbol, str) or inner_symbol.strip().upper() != symbol):
            return None, "SYMBOL_MISMATCH"
        if symbol in rows:
            return None, "DUPLICATE_SYMBOL"
        # Only actual raw numeric fields; do not rank imputed/diagnostic data.
        rr = {name: number(raw.get(name)) for name in set(REQUIRED_FIELDS) | set(DYNAMIC_FIELDS)}
        rows[symbol] = rr
        derived = item.get("derived")
        flags = derived.get("quality_flags") if isinstance(derived, Mapping) else None
        quality[symbol] = list(flags) if isinstance(flags, list) and all(isinstance(x, str) for x in flags) else None
    # The calibration used prior raw market availability, conservatively no
    # earlier than fetch+5 minutes. An actual later timestamp always wins.
    return _Frame(ft, max(ft + CONSERVATIVE_LAG, av), av, rows,
                  unchanged=snapshot.get("coinalyze_unchanged_vs_last_poll") is True,
                  source_hash=snapshot.get("source_poll_hash") if isinstance(snapshot.get("source_poll_hash"), str) else None,
                  quality_flags=quality,
                  verified_anchor=snapshot.get("_ess_anchor_verified") is True,
                  recent_raw=snapshot.get("_ess_recent_raw") is True), None


def _distinct_history(history: Iterable[Mapping[str, Any]], current_fetch: datetime | None = None,
                      available_cutoff: datetime | None = None, *,
                      bounded_history: bool = False) -> tuple[list[_Frame], int]:
    by_clock: dict[datetime, _Frame] = {}
    conflicts: set[datetime] = set()
    invalid = 0
    for item in history:
        frame, reason = _normalize_snapshot(item)
        if frame is None:
            invalid += 1
            continue
        if current_fetch is not None and frame.fetched >= current_fetch:
            continue
        if available_cutoff is not None and frame.actual_available > available_cutoff:
            continue
        if frame.fetched in conflicts:
            continue
        old = by_clock.get(frame.fetched)
        if old is not None:
            if old.rows != frame.rows:
                # A conflicting clock cannot be historical reference evidence.
                conflicts.add(frame.fetched)
                by_clock.pop(frame.fetched, None)
                invalid += 1
                continue
            # Repeated BASE/POST versions count only once, conservatively using
            # the later availability.
            if (frame.available, frame.actual_available) > (old.available, old.actual_available):
                by_clock[frame.fetched] = frame
        else:
            by_clock[frame.fetched] = frame
    ordered = []
    previous = None
    for frame in sorted(by_clock.values(), key=lambda frame: frame.fetched):
        # A provider-confirmed unchanged payload is not new reference evidence.
        # Also deduplicate identical content with the same stable poll hash.
        inferred_duplicate = (previous is not None and frame.source_hash
                              and frame.source_hash == previous.source_hash
                              and frame.rows == previous.rows
                              and (not bounded_history or (frame.recent_raw and previous.recent_raw)))
        # In a bounded live history the sparse anchor iterator already checked
        # actual intervening clocks. A -> B -> A can legitimately select A in
        # two different buckets; do not infer unchanged from sparse anchors.
        if frame.unchanged or (inferred_duplicate and not (bounded_history and frame.verified_anchor)):
            invalid += 1
            continue
        ordered.append(frame)
        if not bounded_history or frame.recent_raw:
            previous = frame
    return ordered, invalid


def _bucket4h(dt: datetime) -> datetime:
    return dt.replace(hour=(dt.hour // 4) * 4, minute=0, second=0, microsecond=0)


def _valid_anchor_frame(frame: _Frame) -> bool:
    if frame.anchor_valid is not None:
        return frame.anchor_valid
    rows = list(frame.rows.values())
    frame.anchor_valid = not frame.unchanged and all(_enough(v, len(rows)) for v in (
        _values(rows, "spot_imbalance_4h"),
        _values(rows, "chg24_pct"),
        _values(rows, "market_cap_usd", positive=True),
    ))
    return frame.anchor_valid


def valid_anchor_snapshot(snapshot: Mapping[str, Any]) -> bool:
    """Shared eligibility for a 4-hour historical reference anchor.

    Require structural FULL validity and >=20 / >=70% known physically valid
    spot, 24h price change and market cap. Other per-asset fields remain
    missing if absent; not forcing futures data for ESS avoids changing the
    calibrated feature population.
    """
    frame, _ = _normalize_snapshot(snapshot)
    return frame is not None and _valid_anchor_frame(frame)


def _prior(frame: _Frame, history: list[_Frame], *, bounded_history: bool = False) -> list[_Frame]:
    # Old calibration tables were roughly four-hourly. Taking the latest 20
    # five-minute live polls would compress historical normalization to 100m.
    # Preserve a deterministic comparable cadence: earliest valid FULL in
    # each completed UTC 4h bucket, strictly available before current fetch.
    current_bucket = _bucket4h(frame.fetched)
    by_bucket: dict[datetime, _Frame] = {}
    for p in history:
        if p.fetched >= current_bucket:
            break
        if p.available >= frame.fetched or frame.fetched - p.fetched > MAX_HISTORY_AGE:
            continue
        if (bounded_history and not p.verified_anchor) or not _valid_anchor_frame(p):
            continue
        bucket = _bucket4h(p.fetched)
        by_bucket.setdefault(bucket, p)
    return [by_bucket[k] for k in sorted(by_bucket)][-MAX_HISTORY:]


def _decorate(frame: _Frame, previous: list[_Frame]) -> None:
    rows = list(frame.rows.values())
    s = _values(rows, "spot_imbalance_4h")
    p = _values(rows, "chg24_pct")
    if _enough(s, len(rows)):
        frame.breadth = sum(v > 0 for v in s) / len(s)
        frame.breadth_short = sum(v < 0 for v in s) / len(s)
    if _enough(s, len(rows)) and _enough(p, len(rows)):
        med_s, med_p = median(s), median(p)
        frame.regime = "risk_on" if med_s > 0 and med_p > 0 else "risk_off" if med_s < 0 and med_p < 0 else "chop"
    frame.sizes = {}
    if previous:
        cap = _values(previous[-1].rows.values(), "market_cap_usd", positive=True)
        if _enough(cap, len(previous[-1].rows)):
            q1, q2 = _quantile(cap, 1 / 3), _quantile(cap, 2 / 3)
            assert q1 is not None and q2 is not None
            frame.cap_terciles = (q1, q2)
            for sym, row in frame.rows.items():
                c = number(row.get("market_cap_usd"))
                if c is not None and c > 0:
                    frame.sizes[sym] = "small" if c <= q1 else "mid" if c <= q2 else "large"


def _blocks(row: Mapping[str, Any], side: str) -> dict[str, float | None]:
    sign = 1 if side == "LONG" else -1
    fr = number(row.get("fr_avg_pct"))
    fow = number(row.get("fr_oiw_pct"))
    pow_ = number(row.get("pfr_oiw_pct"))
    s = number(row.get("spot_imbalance_4h"))
    if s is not None and abs(s) > 100:
        s = None
    ls = number(row.get("ls_ratio_1d"))
    q4, q24 = number(row.get("oi_chg4h_pct")), number(row.get("oi_chg24_pct"))
    cap, vol = number(row.get("market_cap_usd")), number(row.get("volume24_usd"))
    # Preserve the prereg formula without fabricating overflow/underflow.
    turn = None
    if cap is not None and cap > 0 and vol is not None and vol > 0:
        ratio = vol / cap
        if math.isfinite(ratio) and ratio > 0:
            turn = math.log(ratio)
    return {
        "forecast": number(sign * (pow_ - fr)) if pow_ is not None and fr is not None else None,
        "fact": number(sign * (fow - fr)) if fow is not None and fr is not None else None,
        "spot": sign * s if s is not None else None,
        "crowd": -sign * math.log(ls) if ls is not None and ls > 0 else None,
        "accel": math.log1p(q4 / 100) - math.log1p(q24 / 100) / 6
        if q4 is not None and q24 is not None and q4 / 100 > -1 and q24 / 100 > -1 else None,
        "turn": turn,
    }


def _ecdf(sorted_values: list[float], value: float | None) -> float | None:
    if value is None or len(sorted_values) < MIN_ECDF_ROWS:
        return None
    return (bisect_left(sorted_values, value) + bisect_right(sorted_values, value)) / (2 * len(sorted_values))


def _reference(previous: list[_Frame], size: str, regime: str | None, side: str) -> tuple[dict[str, list[float]], dict[str, str], list[Mapping[str, Any]]]:
    pool: list[Mapping[str, Any]] = []
    grouped: list[Mapping[str, Any]] = []
    for frame in previous:
        for sym, row in frame.rows.items():
            if (frame.sizes or {}).get(sym) != size:
                continue
            pool.append(row)
            if frame.regime == regime:
                grouped.append(row)
    bb = [_blocks(r, side) for r in pool]
    rr = [_blocks(r, side) for r in grouped]
    refs, fallbacks = {}, {}
    for c in BLOCK_NAMES:
        valid = sorted(b[c] for b in rr if b[c] is not None)
        mode = "size_regime"
        if len(valid) < MIN_ECDF_ROWS:
            valid = sorted(b[c] for b in bb if b[c] is not None)
            mode = "size"
        if len(valid) < MIN_ECDF_ROWS:
            mode = "unavailable"
        refs[c] = valid
        fallbacks[c] = mode
    return refs, fallbacks, pool


def _magnitude(row: Mapping[str, Any], pool: list[Mapping[str, Any]]) -> dict[str, Any]:
    """Descriptive risk metrics, not a directional gate or validated sizing rule."""
    c = number(row.get("market_cap_usd"))
    v = number(row.get("volume24_usd"))
    oi = number(row.get("oi_usd"))
    t = number(v / c) if c is not None and c > 0 and v is not None and v >= 0 else None
    lev = number(oi / c) if c is not None and c > 0 and oi is not None and oi >= 0 else None
    turns, ois = [], []
    for p in pool:
        cap = number(p.get("market_cap_usd"))
        vv, oo = number(p.get("volume24_usd")), number(p.get("oi_usd"))
        if cap is not None and cap > 0:
            if vv is not None and vv >= 0:
                x = number(vv / cap)
                if x is not None:
                    turns.append(x)
            if oo is not None and oo >= 0:
                x = number(oo / cap)
                if x is not None:
                    ois.append(x)
    return {
        "turnover_cap": t,
        "oi_cap": lev,
        "turnover_cap_percentile": _ecdf(sorted(turns), t),
        "oi_cap_percentile": _ecdf(sorted(ois), lev),
        "reference": "prior_same_size",
        "turnover_reference_n": len(turns),
        "oi_reference_n": len(ois),
        "diagnostic_only": True,
    }


def _score_frame(frame: _Frame, prior: list[_Frame], calibration: FrozenCalibration | None, *, available_now: bool = True) -> dict[str, dict[str, Any]]:
    references: dict[tuple[str, str], tuple] = {}
    liquidity: dict[str, tuple[float | None, float | None]] = {}
    out = {}
    for sym in sorted(frame.rows):
        row = frame.rows[sym]
        size = (frame.sizes or {}).get(sym)
        pool: list[Mapping[str, Any]] = []
        side_results: dict[str, Any] = {}
        for side in SIDES:
            reasons = []
            if not available_now:
                reasons.append("NOT_YET_AVAILABLE")
            if len(prior) < MIN_HISTORY:
                reasons.append("INSUFFICIENT_FULL_HISTORY")
            if frame.regime is None:
                reasons.append("UNKNOWN_REGIME")
            if size is None:
                reasons.append("UNKNOWN_SIZE_BUCKET")
            raw = _blocks(row, side)
            missing = sorted(f for f in REQUIRED_FIELDS if number(row.get(f)) is None)
            invalid_blocks = [c for c, v in raw.items() if v is None]
            # Physical domain checks, not optimization cutoffs.
            invalid_fields = []
            for f in ("market_cap_usd", "volume24_usd", "oi_usd", "ls_ratio_1d"):
                if row.get(f) is not None and row[f] <= 0:
                    invalid_fields.append(f)
            for f in ("oi_vol_ratio", "oi_mktcap_ratio"):
                if row.get(f) is not None and row[f] < 0:
                    invalid_fields.append(f)
            for f in ("oi_chg4h_pct", "oi_chg24_pct", "chg24_pct"):
                if row.get(f) is not None and row[f] <= -100:
                    invalid_fields.append(f)
            if row.get("spot_imbalance_4h") is not None and abs(row["spot_imbalance_4h"]) > 100:
                invalid_fields.append("spot_imbalance_4h")
            if missing or invalid_blocks or invalid_fields:
                reasons.append("PARTIAL_DATA")
            if frame.unchanged:
                reasons.append("UNCHANGED_SOURCE_SNAPSHOT")
            refs, modes = {}, {}
            if size is not None and frame.regime is not None and len(prior) >= MIN_HISTORY:
                key = (size, side)
                if key not in references:
                    references[key] = _reference(prior, size, frame.regime, side)
                refs, modes, pool = references[key]
                if size not in liquidity:
                    liquidity_rows = [p for p in pool
                                      if all(number(p.get(k)) is not None and p[k] >= 0 for k in ("oi_vol_ratio", "oi_mktcap_ratio"))
                                      and all(number(p.get(k)) is not None and p[k] > 0 for k in ("oi_usd", "volume24_usd", "market_cap_usd"))]
                    liquidity[size] = (
                        _quantile([p["oi_vol_ratio"] for p in liquidity_rows], .10),
                        _quantile([p["oi_mktcap_ratio"] for p in liquidity_rows], .95),
                    ) if len(liquidity_rows) >= MIN_ECDF_ROWS else (None, None)
            q10, q95 = liquidity.get(size or "", (None, None))
            l0, l1 = number(row.get("oi_vol_ratio")), number(row.get("oi_mktcap_ratio"))
            liq = l0 is not None and l1 is not None and q10 is not None and q95 is not None and l0 >= q10 and l1 <= q95
            if q10 is None or q95 is None or l0 is None or l1 is None:
                reasons.append("UNKNOWN_LIQUIDITY_REFERENCE")
            elif not liq:
                reasons.append("LIQUIDITY_GUARD")
            fr, fow, s = (number(row.get(k)) for k in ("fr_avg_pct", "fr_oiw_pct", "spot_imbalance_4h"))
            cp = (((fr > 0 and fow < 0) or (fr < 0 and fow > 0))
                  and (s >= 0 if fow < 0 else s <= 0)) if fr is not None and fow is not None and s is not None else None
            if cp:
                reasons.append("POSITIONING_CONFLICT")
            elif cp is None:
                reasons.append("UNKNOWN_POSITIONING_CONFLICT")
            pct = {c: _ecdf(refs.get(c, []), raw[c]) for c in BLOCK_NAMES}
            score = sum(pct.values()) / 6 if all(v is not None for v in pct.values()) else None
            if score is None:
                reasons.append("INSUFFICIENT_ECDF_REFERENCE")
            signs: dict[str, bool | None] = {c: (raw[c] > 0 if raw[c] is not None else None) for c in BLOCK_NAMES[:4]}
            q4, q24 = number(row.get("oi_chg4h_pct")), number(row.get("oi_chg24_pct"))
            signs["accel"] = (q4 > 0 and q24 > 0 and raw["accel"] > 0) if q4 is not None and q24 is not None and raw["accel"] is not None else None
            sign_count = sum(v is True for v in signs.values())
            cell = calibration.get(side, size, frame.regime) if calibration is not None and size is not None and frame.regime is not None else None
            if cell is None:
                reasons.append("CALIBRATION_UNAVAILABLE")
            # Calibration row eligibility is data-only (not a PnL-derived
            # selector); gate classification is performed only after it.
            eligible = not any(r in reasons for r in (
                "NOT_YET_AVAILABLE", "INSUFFICIENT_FULL_HISTORY", "UNKNOWN_REGIME",
                "UNKNOWN_SIZE_BUCKET", "PARTIAL_DATA", "UNKNOWN_LIQUIDITY_REFERENCE",
                "LIQUIDITY_GUARD", "POSITIONING_CONFLICT", "UNKNOWN_POSITIONING_CONFLICT",
                "INSUFFICIENT_ECDF_REFERENCE", "UNCHANGED_SOURCE_SNAPSHOT",
            ))
            state = "WATCH"
            if eligible and cell is not None:
                assert score is not None
                if score >= cell.q85 and sign_count == 5:
                    state = "CONFIRMED"
                elif score >= cell.q70 and sign_count >= 3 and signs["spot"] is True and signs["accel"] is True:
                    state = "EARLY"
                else:
                    if score < cell.q70:
                        reasons.append("BELOW_EARLY_SCORE")
                    if sign_count < 3 or signs["spot"] is not True or signs["accel"] is not True:
                        reasons.append("INSUFFICIENT_CONFIRMATIONS")
            side_results[side] = {
                "state": state,
                "score": score,
                "data_eligible": eligible,
                "missing_fields": missing,
                "invalid_blocks": invalid_blocks,
                "invalid_fields": invalid_fields,
                "signs": signs,
                "sign_count": sign_count,
                "reasons": list(dict.fromkeys(reasons)),
                "blocks": {c: {"raw": raw[c], "ecdf": pct[c], "reference": modes.get(c, "unavailable"),
                               "reference_n": len(refs.get(c, []))} for c in BLOCK_NAMES},
                "liquidity": {"passed": liq, "oi_vol_q10": q10, "oi_cap_q95": q95,
                              "oi_vol_ratio": l0, "oi_mktcap_ratio": l1},
                "positioning_conflict": cp,
                "thresholds": {"q70": cell.q70, "q85": cell.q85, "q95": cell.q95,
                               "source": cell.source, "calibration_n": cell.calibration_n} if cell else None,
                "research_only": True,
                "trade_eligible": False,
            }
        flags = (frame.quality_flags or {}).get(sym)
        out[sym] = {**side_results, "size": size, "magnitude": _magnitude(row, pool),
                    "source_quality_flags": flags,
                    "source_quality_status": "UNKNOWN" if flags is None else "FLAGGED" if flags else "CLEAN"}
    return out


def _relative_pct(new: float | None, old: float | None) -> float | None:
    if new is None or old is None or old <= 0 or new < 0:
        return None
    return number((new / old - 1) * 100)


def _ratio(row: Mapping[str, Any], numerator: str, denominator: str) -> float | None:
    n, d = number(row.get(numerator)), number(row.get(denominator))
    return number(n / d) if n is not None and n >= 0 and d is not None and d > 0 else None


def _snapshot_deltas(frame: _Frame, history: list[_Frame], now: datetime) -> dict[str, dict[str, Any]]:
    """One causal FULL anchor per horizon; no interpolation/field-specific peeking.

    Values of rolling 4h/24h attributes are differences of displayed rolling
    windows, not reconstructed tape volumes. USD OI/price is only a quantity
    proxy; percent change of that proxy is explicitly named.
    """
    anchors = {}
    for minute in DYNAMIC_HORIZONS:
        target = frame.fetched - timedelta(minutes=minute)
        anchors[minute] = next((p for p in reversed(history)
                                if p.fetched <= target and target - p.fetched <= DYNAMIC_MAX_STALENESS
                                and p.actual_available <= now), None)
    out = {}
    for symbol, row in frame.rows.items():
        changes = {}
        for minute, prior in anchors.items():
            anchor_row = prior.rows.get(symbol) if prior is not None else None
            reason = "MISSING_CAUSAL_ANCHOR" if prior is None else "SYMBOL_ABSENT_AT_ANCHOR" if anchor_row is None else None
            fields = {}
            for f in DYNAMIC_FIELDS:
                n, o = number(row.get(f)), number(anchor_row.get(f)) if anchor_row is not None else None
                v = number(n - o) if n is not None and o is not None else None
                unit = ("percentage_points" if f.endswith("_pct") or f.endswith("_imbalance_4h")
                        else "usd" if f.endswith("_usd") else "quote_price" if f == "price"
                        else "ratio")
                fields[f] = {"from_value": o, "to_value": n, "delta": v, "unit": unit,
                             "status": "AVAILABLE" if v is not None else "UNAVAILABLE"}
            prev = anchor_row or {}
            price_pct = _relative_pct(number(row.get("price")), number(prev.get("price")))
            oi_pct = _relative_pct(number(row.get("oi_usd")), number(prev.get("oi_usd")))
            oi_quantity_proxy_pct = _relative_pct(_ratio(row, "oi_usd", "price"), _ratio(prev, "oi_usd", "price"))
            vol_pct = _relative_pct(number(row.get("volume24_usd")), number(prev.get("volume24_usd")))
            def diff(a: float | None, b: float | None) -> float | None:
                return number(a-b) if a is not None and b is not None else None
            f, s = number(row.get("futures_imbalance_4h")), number(row.get("spot_imbalance_4h"))
            old_f, old_s = number(prev.get("futures_imbalance_4h")), number(prev.get("spot_imbalance_4h"))
            changes[str(minute)] = {
                "status": "AVAILABLE" if reason is None else "UNAVAILABLE",
                "reason": reason,
                "target_fetched_at": (frame.fetched - timedelta(minutes=minute)).isoformat(),
                "anchor_fetched_at": prior.fetched.isoformat() if prior else None,
                "anchor_available_at": prior.actual_available.isoformat() if prior else None,
                "anchor_paper_eligible_not_before": prior.available.isoformat() if prior else None,
                "actual_minutes": (frame.fetched - prior.fetched).total_seconds() / 60 if prior else None,
                "fields": fields,
                "price_return_pct": price_pct,
                "oi_usd_change_pct": oi_pct,
                "oi_quantity_proxy_change_pct": oi_quantity_proxy_pct,
                "volume24_change_pct": vol_pct,
                "spot_minus_futures_delta": diff(diff(s, f), diff(old_s, old_f)),
                "turnover_cap_delta": diff(_ratio(row, "volume24_usd", "market_cap_usd"), _ratio(prev, "volume24_usd", "market_cap_usd")),
                "oi_cap_delta": diff(_ratio(row, "oi_usd", "market_cap_usd"), _ratio(prev, "oi_usd", "market_cap_usd")),
                "spot_positive_breadth_delta": diff(frame.breadth, prior.breadth) if prior else None,
                "spot_negative_breadth_delta": diff(frame.breadth_short, prior.breadth_short) if prior else None,
            }
        out[symbol] = {"diagnostic_only": True, "changes_by_minutes": changes}
    return out


def _invalid_states(snapshot: Mapping[str, Any], reason: str) -> dict[str, dict[str, Any]]:
    states = {}
    items = snapshot.get("symbols") if isinstance(snapshot, Mapping) else None
    for item in items if isinstance(items, list) else ():
        if isinstance(item, Mapping) and isinstance(item.get("symbol"), str) and item["symbol"].strip():
            states[item["symbol"].strip().upper()] = {
                side: {"state": "WATCH", "score": None, "data_eligible": False, "reasons": [reason],
                       "research_only": True, "trade_eligible": False}
                for side in SIDES
            }
    return states


def evaluate_early(
    snapshot: Mapping[str, Any],
    history: Iterable[Mapping[str, Any]],
    calibration: FrozenCalibration | None | object = _DEFAULT,
    *,
    evaluated_at: datetime | None = None,
) -> dict[str, Any]:
    """Return research-only states from an immutable point-in-time snapshot.

    Omit calibration to load the included verified freeze. Explicit None
    represents cold start. If evaluated_at is supplied, all states remain
    WATCH until the raw actual availability timestamp. The separate
    paper_eligible_not_before timestamp remains conservative fetch+5min or
    actual availability, whichever is later. State is never an order.
    Omitting evaluated_at uses current UTC; replay callers supply an explicit
    as-of time. Supply at least 21 previous valid completed 4h anchors where available
    so the first of the 20 reference clocks can itself be sized causally.
    Recent real 5-minute snapshots may be supplied alongside for dynamics.
    """
    frame, error = _normalize_snapshot(snapshot)
    if calibration is _DEFAULT:
        try:
            calibration = load_frozen_calibration()
            calibration_status = "FROZEN"
        except (OSError, ValueError, TypeError, OverflowError):
            calibration = None
            calibration_status = "UNAVAILABLE_OR_INVALID"
    elif isinstance(calibration, FrozenCalibration):
        calibration_status = "FROZEN"
    else:
        calibration = None
        calibration_status = "UNAVAILABLE"
    if frame is None:
        return {"method_id": METHOD_ID, "status": error, "research_only": True,
                "trade_eligible": False, "calibration_status": calibration_status,
                "states": _invalid_states(snapshot, error or "INVALID_SNAPSHOT")}
    now = stamp(evaluated_at) if evaluated_at is not None else datetime.now(timezone.utc)
    available_now = now is not None and now >= frame.actual_available
    supplied_history = list(history)
    # Only the internal live adapter sets this transient marker. The generic
    # full-history evaluator and frozen calibration continue to deduplicate
    # real adjacent raw clocks themselves.
    bounded_history = any(isinstance(p, Mapping) and p.get("_ess_bounded_history") is True
                          for p in supplied_history)
    historical, omitted = _distinct_history(supplied_history, frame.fetched, now or frame.fetched,
                                           bounded_history=bounded_history)
    if calibration is not None:
        trained = stamp(calibration.trained_until)
        if trained is None:
            calibration = None
            calibration_status = "CALIBRATION_CUTOFF_UNAVAILABLE"
        elif frame.fetched < trained:
            calibration = None
            calibration_status = "CALIBRATION_NOT_YET_KNOWN"
    previous_content = historical[-1] if historical else None
    if bounded_history:
        # A sparse old 4H anchor is not the previous raw source observation.
        # Compare with the most recent actual clock only, including explicit
        # unchanged raw clocks, and never a future-unavailable observation.
        recent_frames = []
        for raw in supplied_history:
            if isinstance(raw, Mapping) and raw.get("_ess_recent_raw") is True:
                p, _ = _normalize_snapshot(raw)
                if p is not None and p.fetched < frame.fetched and p.actual_available <= (now or frame.fetched):
                    recent_frames.append(p)
        previous_content = max(recent_frames, key=lambda p:p.fetched, default=None)
    if (previous_content is not None and frame.source_hash
            and frame.source_hash == previous_content.source_hash and frame.rows == previous_content.rows):
        frame.unchanged = True
    decorated = []
    for p in historical:
        _decorate(p, _prior(p, decorated, bounded_history=bounded_history))
        decorated.append(p)
    prior = _prior(frame, decorated, bounded_history=bounded_history)
    _decorate(frame, prior)
    states = _score_frame(frame, prior, calibration if isinstance(calibration, FrozenCalibration) else None, available_now=available_now)
    if available_now and not frame.unchanged:
        dynamic = _snapshot_deltas(frame, decorated, now)
        for symbol in states:
            states[symbol]["dynamic"] = dynamic.get(symbol, {})
    else:
        for symbol in states:
            states[symbol]["dynamic"] = {"status": "NOT_YET_AVAILABLE" if not available_now else "UNCHANGED_SOURCE_SNAPSHOT", "diagnostic_only": True}
    prior_breadths = [p.breadth for p in prior if p.breadth is not None]
    enough_breadths = len(prior_breadths) >= MIN_HISTORY
    return {
        "method_id": METHOD_ID,
        "status": "AVAILABLE" if available_now else "NOT_YET_AVAILABLE",
        "fetched_at": frame.fetched.isoformat(),
        "available_at": frame.actual_available.isoformat(),
        "paper_eligible_not_before": frame.available.isoformat(),
        "paper_time_reached": bool(now is not None and now >= frame.available),
        "research_only": True,
        "trade_eligible": False,
        "calibration_status": calibration_status,
        "calibration_sha256": calibration.checksum if isinstance(calibration, FrozenCalibration) else None,
        "history_clocks": len(prior),
        "unchanged_source": frame.unchanged,
        "reference_cadence": "first_valid_full_per_completed_utc_4h_bucket",
        "reference_clock_times": [p.fetched.isoformat() for p in prior],
        "history_omitted_invalid_or_conflicting": omitted,
        "regime": frame.regime,
        "breadth": {
            "spot_positive_fraction": frame.breadth,
            "spot_negative_fraction": frame.breadth_short,
            "valid_spot_count": len(_values(frame.rows.values(), "spot_imbalance_4h")),
            "roster": len(frame.rows),
            "prior_clocks": len(prior_breadths),
            "rolling_q25": _quantile(prior_breadths, .25) if enough_breadths else None,
            "rolling_q50": _quantile(prior_breadths, .50) if enough_breadths else None,
            "rolling_q75": _quantile(prior_breadths, .75) if enough_breadths else None,
            "diagnostic_only": True,
        },
        "size_terciles": list(frame.cap_terciles) if frame.cap_terciles else None,
        "states": states,
    }


def calibrate_frozen(
    snapshots: Iterable[Mapping[str, Any]], start: datetime, end: datetime,
    *, provenance: str, metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Offline calibration-only helper. Never called by online evaluation.

    Calibrates quantiles from raw feature scores, not price outcomes.
    Callers must explicitly choose and freeze the historical interval before
    prospective use. This reproduces the documented new deterministic draft,
    not undisclosed historical cutoffs from the old ESS research.
    """
    lo, hi = stamp(start), stamp(end)
    if lo is None or hi is None or hi <= lo:
        raise ValueError("Invalid ESS calibration interval")
    history, omitted = _distinct_history(snapshots, hi, hi - timedelta(microseconds=1))
    previous: list[_Frame] = []
    samples = []
    clocks: set[datetime] = set()
    score_rows = 0
    for f in history:
        prior = _prior(f, previous)
        _decorate(f, prior)
        if lo <= f.fetched and f.available < hi:
            scores = _score_frame(f, prior, None)
            for sym, sr in scores.items():
                for side in SIDES:
                    x = sr[side]
                    if x["score"] is not None:
                        score_rows += 1
                    if x["data_eligible"] and x["score"] is not None and sr["size"] and f.regime:
                        samples.append((side, sr["size"], f.regime, x["score"]))
                        clocks.add(f.fetched)
        previous.append(f)
    cells = []
    for side in SIDES:
        side_rows = [r for r in samples if r[0] == side]
        for size in SIZES:
            size_rows = [r for r in side_rows if r[1] == size]
            for regime in REGIMES:
                selected = [r[3] for r in size_rows if r[2] == regime]
                source = "size_regime"
                if len(selected) < MIN_CALIBRATION_ROWS:
                    selected = [r[3] for r in size_rows]
                    source = "size"
                if len(selected) < MIN_CALIBRATION_ROWS:
                    selected = [r[3] for r in side_rows]
                    source = "global_side"
                if len(selected) < MIN_CALIBRATION_ROWS:
                    raise ValueError(f"Insufficient calibration rows: {side}/{size}/{regime}")
                cells.append({"side": side, "size": size, "regime": regime, "source": source, "calibration_n": len(selected),
                              "q70": _quantile(selected, .70), "q85": _quantile(selected, .85), "q95": _quantile(selected, .95)})
    body = {"method_id": METHOD_ID, "research_only": True, "provenance": provenance,
            "metadata": {**dict(metadata or {}), "start_utc": lo.isoformat(), "end_exclusive_utc": hi.isoformat(),
                         "raw_clocks": len(history), "omitted_invalid_or_conflicting": omitted,
                         "interval_scored_rows": score_rows, "calibration_side_rows": len(samples),
                         "calibration_clocks": len(clocks)}, "cells": cells}
    body["sha256"] = sha256(_canonical(body)).hexdigest()
    FrozenCalibration(tuple(CalibrationCell(**c) for c in cells), body["sha256"], provenance, hi)
    return body
