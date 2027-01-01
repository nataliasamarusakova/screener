"""Read-only report over sealed, prospectively archived Screener 2.0 observations.

Run: python scripts/research_report.py --data-dir data --format json
No prices, funding or fills are fetched or inferred from missing data.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
import json
import math
from pathlib import Path
import sys
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from screener import VERSION
from screener.early import METHOD_ID, load_frozen_calibration
from screener.history import ResearchHistory, history_paths, read_history_partition
from screener.research_native import SOURCE_INTEGRITY_POLICY

BAR_MS = 300_000
HOLD_BARS = 48
HOLD_MS = HOLD_BARS * BAR_MS
COOLDOWN_MS = HOLD_MS + 3_600_000
COST_BP = (20, 35, 50)
EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
FORWARD_START = datetime(2027, 1, 2, tzinfo=timezone.utc)
SIDES = ("LONG", "SHORT")
LABELS = ("EARLY", "CONFIRMED")
NATIVE_SOURCE = "BINANCE_USDM_USDT_PERPETUAL_PUBLIC"
NATIVE_USE = "OUTCOME_BACKFILL_ONLY_NOT_SIGNAL_INPUT"
OHLC_FIELDS = ("open_time_ms", "close_time_ms", "open", "high", "low", "close")


def stamp(value: Any) -> datetime | None:
    try:
        t = value if isinstance(value, datetime) else datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        return t.astimezone(timezone.utc) if t.tzinfo is not None and t.utcoffset() is not None else None
    except (TypeError, ValueError, OverflowError):
        return None


def us(t: datetime) -> int:
    delta = t - EPOCH
    return (delta.days * 86_400 + delta.seconds) * 1_000_000 + delta.microseconds


def iso_ms(value: int) -> str:
    return (EPOCH + timedelta(milliseconds=value)).isoformat()


def at_or_before(value: Any, cutoff: datetime) -> bool:
    t = stamp(value)
    return t is not None and t <= cutoff


def number(value: Any) -> float | None:
    if type(value) not in (int, float):
        return None
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (ValueError, OverflowError):
        return None


def decimal(value: Any) -> Decimal | None:
    if type(value) not in (int, float, str):
        return None
    try:
        result = Decimal(str(value))
        # Bound absurd strings before doing arithmetic; never output nonfinite JSON.
        return result if result.is_finite() and number(float(result)) is not None else None
    except (InvalidOperation, ValueError, OverflowError):
        return None


def pair_name(value: Any) -> str | None:
    if (isinstance(value, str) and value == value.upper() and value.endswith("USDT")
            and len(value) > 4 and value[:-4].isalnum()):
        return value
    return None


def valid_interval(start: Any, end: Any) -> bool:
    return type(start) is int and type(end) is int and 0 < start <= end


def spans(intervals: list[tuple[int, int]], lo: int, hi: int) -> bool:
    """Inclusive millisecond coverage; no assumption about settlement cadence."""
    next_ms = lo
    for start, end in sorted(intervals):
        if end < next_ms:
            continue
        if start > next_ms:
            return False
        next_ms = end + 1
        if next_ms > hi:
            return True
    return next_ms > hi


def overlaps(start: int, end: int, lo: int, hi: int) -> bool:
    return max(start, lo) <= min(end, hi)


class NativeEvidence:
    def __init__(self) -> None:
        self.bars: dict[str, dict[int, tuple[float, float, float, float]]] = defaultdict(dict)
        self.bar_conflicts: dict[str, set[int]] = defaultdict(set)
        self.mapping: dict[str, list[tuple[int, int, str]]] = defaultdict(list)
        self.legacy_windows: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self.legacy_funding_windows: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self.funding: dict[str, dict[int, tuple[set[Decimal], set[Decimal]]]] = defaultdict(dict)
        self.windows: dict[str, list[tuple[int, int, bool, set[int]]]] = defaultdict(list)
        self.stats: Counter = Counter()

    def ingest(self, record: dict, as_of: datetime) -> None:
        """Merge overlapping, independently observed native bars by pair and time."""
        if not at_or_before(record.get("decided_at"), as_of):
            return
        d = record.get("decisions")
        if (not isinstance(d, dict) or d.get("schema_version") != 1
                or d.get("source") != NATIVE_SOURCE or d.get("use") != NATIVE_USE
                or not isinstance(d.get("symbols"), list)):
            self.stats["invalid_native_stage"] += 1
            return
        start, end = d.get("bars_start_ms"), d.get("bars_end_ms_inclusive")
        fstart, fend = d.get("funding_start_ms"), d.get("funding_end_ms_inclusive")
        fields = d.get("bar_fields")
        if (not valid_interval(start, end) or start % BAR_MS or (end+1) % BAR_MS
                or end + 1 - start != HOLD_MS
                or not isinstance(fields, list) or not all(isinstance(k, str) for k in fields)
                or len(fields) != len(set(fields)) or not set(OHLC_FIELDS).issubset(fields)):
            self.stats["invalid_native_stage"] += 1
            return
        decided = stamp(record["decided_at"])
        sampled, started, finished = (stamp(d.get(k)) for k in ("sample_started_at", "started_at", "finished_at"))
        if (sampled is None or started is None or finished is None or
                not sampled <= started <= finished <= decided or
                d.get("cutoff_ms") != end + 1 or (end+1)*1000 > us(sampled)):
            self.stats["invalid_native_chronology"] += 1
            return
        if not valid_interval(fstart, fend) or fend != end:
            self.stats["invalid_funding_window"] += 1
            fstart = fend = None
        if d.get("source_integrity_policy") != SOURCE_INTEGRITY_POLICY:
            # Do not silently use older sanitized batches: an ambiguous raw
            # funding record may have been collapsed without any metadata.
            # Preserve the input partition; require later strict observations.
            self.stats["legacy_unverified_native_stage"] += 1
            for item in d["symbols"]:
                symbol = item.get("symbol") if isinstance(item, dict) else None
                if isinstance(symbol, str) and symbol:
                    self.legacy_windows[symbol.upper()].append((start, end))
                    if fstart is not None:
                        self.legacy_funding_windows[symbol.upper()].append((fstart, fend))
            return
        self.stats["native_stages"] += 1
        for item in d["symbols"]:
            if not isinstance(item, dict):
                self.stats["invalid_native_item"] += 1
                continue
            symbol, pair = item.get("symbol"), pair_name(item.get("pair"))
            if not isinstance(symbol, str) or not symbol or pair is None:
                self.stats["unresolved_native_symbol"] += 1
                continue
            self.mapping[symbol.upper()].append((start, end, pair))
            self._ingest_bars(pair, item.get("candles"), fields, start, end, started, finished)
            if fstart is not None:
                self._ingest_funding(pair, item.get("funding"), fstart, fend, started, finished)

    def _ingest_bars(self, pair: str, d: Any, fields: list[str], start: int,
                     end: int, started: datetime, finished: datetime) -> None:
        observed = stamp(d.get("available_at")) if isinstance(d, dict) else None
        if (not isinstance(d, dict) or d.get("status") not in {"COMPLETE", "PARTIAL"}
                or observed is None or not started <= observed <= finished
                or not isinstance(d.get("bars"), list)):
            self.stats["unavailable_candle_batch"] += 1
            return
        # Even a tagged stage must not claim unambiguous bars if its own
        # metadata signals undisclosed deduplication. Gap-truncated suffixes
        # are allowed because each retained timestamp is raw-unique.
        meta = d.get("fetch_meta") or {}
        if (not isinstance(meta, dict) or d.get("duplicate_open_times_ms")
                or ("observed_count" in d and d["observed_count"] != len(d["bars"]))
                or ("raw_valid_count" in meta and not meta.get("gap_truncated")
                    and meta["raw_valid_count"] != len(d["bars"]))):
            self.stats["ambiguous_candle_batch_rejected"] += 1
            return
        stamps = [v[fields.index("open_time_ms")] for v in d["bars"]
                  if isinstance(v, list) and len(v) == len(fields)
                  and type(v[fields.index("open_time_ms")]) is int]
        if len(set(stamps)) != len(stamps):
            self.stats["ambiguous_candle_batch_rejected"] += 1
            return
        seen: dict[int, tuple[float, float, float, float]] = {}
        for v in d["bars"]:
            if not isinstance(v, list) or len(v) != len(fields):
                self.stats["invalid_native_bar"] += 1
                continue
            x = dict(zip(fields, v))
            t, e = x["open_time_ms"], x["close_time_ms"]
            prices = tuple(number(x[f]) for f in OHLC_FIELDS[2:])
            if (type(t) is not int or type(e) is not int or t % BAR_MS
                    or e != t + BAR_MS - 1 or t < start or e > end
                    or e * 1000 > us(observed)
                    or any(p is None or p <= 0 for p in prices)):
                self.stats["invalid_native_bar"] += 1
                continue
            o, h, l, c = prices
            if h < max(o, c, l) or l > min(o, c, h):
                self.stats["invalid_native_bar"] += 1
                continue
            if t in seen and seen[t] != prices:
                self.bar_conflicts[pair].add(t)
            seen[t] = prices
        for t, prices in seen.items():
            previous = self.bars[pair].get(t)
            if previous is not None and previous != prices:
                self.bar_conflicts[pair].add(t)
            else:
                self.bars[pair][t] = prices

    def _ingest_funding(self, pair: str, d: Any, start: int, end: int,
                        started: datetime, finished: datetime) -> None:
        observed_at = stamp(d.get("available_at")) if isinstance(d, dict) else None
        if (not isinstance(d, dict) or d.get("status") not in {"RETURNED", "EMPTY_RETURNED", "PARTIAL"}
                or observed_at is None or not started <= observed_at <= finished
                or not isinstance(d.get("settlements"), list)):
            self.stats["unavailable_funding_batch"] += 1
            return
        times = [v.get("fundingTime") for v in d["settlements"]
                 if isinstance(v, dict) and type(v.get("fundingTime")) is int]
        if d.get("duplicate_funding_times_ms") or len(set(times)) != len(times):
            self.stats["ambiguous_funding_batch_rejected"] += 1
            return
        seen = set()
        dirty = bool(d.get("rejected") or d.get("duplicate_funding_times_ms")
                     or d.get("unknown_mark_price_times_ms"))
        for v in d["settlements"]:
            if not isinstance(v, dict):
                dirty = True
                self.stats["invalid_funding_row"] += 1
                continue
            t, rate, mark = v.get("fundingTime"), decimal(v.get("fundingRate")), decimal(v.get("markPrice"))
            if (v.get("symbol") != pair or type(t) is not int or not start <= t <= end
                    or t * 1000 > us(observed_at) or rate is None):
                dirty = True
                self.stats["invalid_funding_row"] += 1
                continue
            if t in seen:
                dirty = True
            seen.add(t)
            rates, marks = self.funding[pair].setdefault(t, (set(), set()))
            rates.add(rate)
            if mark is not None and mark > 0:
                marks.add(mark)
            else:
                dirty = True
        status = d.get("status")
        if (not dirty and status in {"RETURNED", "EMPTY_RETURNED"}
                and type(d.get("observed_count")) is int
                and d["observed_count"] == len(seen)
                and (bool(seen) == (status == "RETURNED"))):
            self.windows[pair].append((start, end, d.get("coverage_verified") is True, seen))
        else:
            self.stats["partial_funding_batch"] += 1

    def pair_for(self, symbol: str, entry: int, exit: int, quotes: set[str]) -> tuple[str | None, str]:
        mapped = {pair for start, end, pair in self.mapping.get(symbol, [])
                  if overlaps(start, end, entry, exit)}
        if len(quotes) > 1 or len(mapped) > 1 or (quotes and mapped and quotes != mapped):
            return None, "CONFLICTING_INSTRUMENT_MAPPING"
        if quotes:
            return next(iter(quotes)), "DELIVERY_QUOTE_MAPPING"
        if mapped:
            return next(iter(mapped)), "NATIVE_BACKFILL_MAPPING"
        return None, "UNRESOLVED_NATIVE_INSTRUMENT"

    def path(self, pair: str, entry: int) -> tuple[list[tuple[float, float, float, float]] | None, str, int]:
        times = range(entry, entry + HOLD_MS, BAR_MS)
        bars = self.bars.get(pair, {})
        conflicted = self.bar_conflicts.get(pair, set())
        if any(t in conflicted for t in times):
            return None, "CONFLICTING_NATIVE_BAR", sum(t in bars and t not in conflicted for t in times)
        exact = [bars[t] for t in times if t in bars]
        if len(exact) != HOLD_BARS:
            return None, "MISSING_NATIVE_BAR_PATH", len(exact)
        return exact, "PRICE_KNOWN", len(exact)

    def funding_for(self, pair: str, entry: int, exit: int, price: float, side: str) -> dict:
        values = {t: v for t, v in self.funding.get(pair, {}).items() if entry < t <= exit}
        windows = [w for w in self.windows.get(pair, []) if overlaps(w[0], w[1], entry+1, exit)]
        observed_coverage = spans([(w[0], w[1]) for w in windows], entry+1, exit)
        verified_coverage = spans([(w[0], w[1]) for w in windows if w[2]], entry+1, exit)
        inconsistent = any(any(w[0] <= t <= w[1] and t not in w[3] for t in values) for w in windows)
        cash = Decimal(0)
        known, unknown = 0, 0
        events = []
        sign = Decimal(-1 if side == "LONG" else 1)
        for t, (rates, marks) in sorted(values.items()):
            rate = next(iter(rates)) if len(rates) == 1 else None
            mark = next(iter(marks)) if len(marks) == 1 else None
            f = None
            if rate is not None and mark is not None:
                value = sign * rate * mark / Decimal(str(price)) * Decimal(10_000)
                f = number(float(value))
                if f is not None:
                    cash += value
            if f is None:
                unknown += 1
            else:
                known += 1
            events.append({"funding_time_ms": t, "rate": str(rate) if rate is not None else None,
                           "mark": str(mark) if mark is not None else None, "cash_bp": f})
        observed = number(float(cash)) if known or (observed_coverage and not values) else None
        conditional = observed if observed_coverage and not inconsistent and not unknown else None
        verified = conditional if verified_coverage else None
        if inconsistent:
            status = "INCONSISTENT_RETURNED_SETTLEMENTS"
        elif unknown:
            status = "UNKNOWN_MARK_OR_CONFLICTING_SETTLEMENT"
        elif not observed_coverage:
            status = "PARTIAL_REQUEST_COVERAGE"
        elif verified is not None:
            status = "DECLARED_VERIFIED_COVERAGE"
        else:
            status = "API_RETURNED_NOT_INDEPENDENTLY_VERIFIED"
        return {"funding_status": status, "funding_observed_bp": observed,
                "funding_conditional_bp": conditional, "funding_verified_bp": verified,
                "funding_known_settlements": known, "funding_unknown_settlements": unknown,
                "funding_request_coverage": observed_coverage,
                "funding_independently_verified": verified is not None, "funding_events": events}


def valid_context(clock: dict, context: dict, calibration) -> str | None:
    if (clock.get("contract_type") != "PERPETUAL" or clock.get("universe_coverage") != "FULL"
            or clock.get("observed_count", 0) < 20):
        return "WRONG_OR_PARTIAL_UNIVERSE"
    health = clock.get("source_health")
    if isinstance(health, dict) and health.get("status") is not None and str(health["status"]).upper() not in ("OK", "RECOVERED_FLOW"):
        return "DEGRADED_SOURCE"
    metadata = clock.get("metadata") or {}
    # Pre-fix runtime clocks used the P1's last successful poll marker.
    # Neither a stale P1 marker nor a changed-back raw table proves an
    # unchanged source. New clocks record raw adjacency explicitly; old
    # computed context also independently reports whether it suppressed one.
    raw_unchanged = metadata.get("research_raw_unchanged")
    if raw_unchanged is None and metadata.get("source_scope") != "FILTERED_COINALYZE_TABLE":
        raw_unchanged = metadata.get("coinalyze_unchanged_vs_last_poll")
    if raw_unchanged is True or (isinstance(context,dict) and context.get("unchanged_source") is True):
        return "UNCHANGED_SOURCE_SNAPSHOT"
    if (not isinstance(context, dict) or context.get("status") != "AVAILABLE"
            or context.get("research_only") is not True or context.get("trade_eligible") is not False):
        return "RESEARCH_CONTEXT_UNAVAILABLE"
    if (context.get("method_id") != METHOD_ID or context.get("calibration_status") != "FROZEN"
            or context.get("calibration_sha256") != calibration.checksum):
        return "OTHER_OR_UNVERIFIED_CALIBRATION"
    if (type(context.get("history_clocks")) is not int or context["history_clocks"] < 5
            or context.get("reference_cadence") != "first_valid_full_per_completed_utc_4h_bucket"):
        return "INSUFFICIENT_FROZEN_REFERENCES"
    fetch, available = stamp(clock.get("fetched_at")), stamp(clock.get("available_at"))
    if fetch is not None and fetch < FORWARD_START:
        return "PRE_FORWARD_CLOCK"
    if fetch is None or available is None or fetch < calibration.trained_until:
        return "CALIBRATION_NOT_KNOWN_AT_CLOCK"
    if stamp(context.get("fetched_at")) != fetch or stamp(context.get("available_at")) != available:
        return "CONTEXT_CLOCK_MISMATCH"
    paper = stamp(context.get("paper_eligible_not_before"))
    if paper is None or paper < max(fetch + timedelta(minutes=5), available):
        return "INVALID_PAPER_AVAILABILITY"
    return None


def label_error(state: dict, side: str, size: Any, regime: Any, calibration) -> str | None:
    if (state.get("data_eligible") is not True or state.get("research_only") is not True
            or state.get("trade_eligible") is not False or state.get("positioning_conflict") is not False):
        return "INELIGIBLE_OR_NONRESEARCH_LABEL"
    score = number(state.get("score"))
    signs, sign_count = state.get("signs"), state.get("sign_count")
    cell = calibration.get(side, size, regime)
    thresholds = state.get("thresholds")
    if (score is None or not 0 <= score <= 1 or not isinstance(signs, dict)
            or type(sign_count) is not int or cell is None or not isinstance(thresholds, dict)):
        return "INCOMPLETE_FROZEN_LABEL"
    expected_signs = ("forecast", "fact", "spot", "crowd", "accel")
    if any(type(signs.get(k)) is not bool for k in expected_signs) or sign_count != sum(signs[k] for k in expected_signs):
        return "INCONSISTENT_FROZEN_SIGNS"
    if (any(number(thresholds.get(k)) != getattr(cell, k) for k in ("q70", "q85", "q95"))
            or thresholds.get("source") != cell.source or thresholds.get("calibration_n") != cell.calibration_n):
        return "FROZEN_THRESHOLD_MISMATCH"
    expected = ("CONFIRMED" if score >= cell.q85 and sign_count == 5 else
                "EARLY" if score >= cell.q70 and sign_count >= 3 and signs["spot"] and signs["accel"] else "WATCH")
    return None if state.get("state") == expected else "FROZEN_LABEL_MISMATCH"


def collect(history: ResearchHistory, as_of: datetime, calibration) -> tuple[list[dict], NativeEvidence, Counter]:
    events, stats = [], Counter()
    native = NativeEvidence()
    for path in history_paths(history.directory):
        records = read_history_partition(path)  # sealed/clock-consistent or fail closed
        clocks, stages = {}, defaultdict(dict)
        for r in records:
            if r["record_type"] == "market_clock" and at_or_before(r["available_at"], as_of):
                clocks[r["clock_id"]] = r
            elif r["record_type"] == "market_decisions" and at_or_before(r["decided_at"], as_of):
                stages[r["clock_id"]][r["stage"]] = r
                if r["stage"] == "native_outcomes":
                    native.ingest(r, as_of)
        for cid, clock in clocks.items():
            stats["market_clocks"] += 1
            r = stages[cid].get("research")
            c = stages[cid].get("research_context")
            if r is None or c is None:
                stats["missing_research_clock"] += 1
                continue
            if not isinstance(r["decisions"], list) or not isinstance(c["decisions"], dict):
                stats["invalid_research_stage"] += 1
                continue
            context = c["decisions"]
            reason = valid_context(clock, context, calibration)
            if reason:
                stats[reason] += 1
                continue
            stats["valid_research_clocks"] += 1
            # Include persisted decision and context availability, not merely
            # a nominal scheduled source clock. Preserve sub-ms causality.
            available = max(stamp(clock["fetched_at"]) + timedelta(minutes=5),
                            stamp(clock["available_at"]), stamp(r["decided_at"]),
                            stamp(c["decided_at"]), stamp(context["paper_eligible_not_before"]))
            micros = us(available)
            entry = (micros + BAR_MS * 1000 - 1) // (BAR_MS * 1000) * BAR_MS
            symbol_counts = Counter(item.get("symbol") for item in r["decisions"]
                                    if isinstance(item.get("symbol"), str))
            for item in r["decisions"]:
                symbol, state = item.get("symbol"), item.get("research")
                if not isinstance(symbol, str) or not isinstance(state, dict) or symbol_counts[symbol] != 1:
                    # Reject BOTH copies of any ambiguous per-clock duplicate.
                    stats["invalid_or_duplicate_research_row"] += 1
                    continue
                candidates = [(side, state[side]) for side in SIDES
                              if isinstance(state.get(side), dict)
                              and state[side].get("state") in LABELS]
                stats["raw_directional_labels"] += len(candidates)
                if not candidates:
                    continue
                if (state.get("dynamic") or {}).get("status") == "UNCHANGED_SOURCE_SNAPSHOT":
                    stats["UNCHANGED_DIRECTIONAL_LABEL"] += len(candidates)
                    continue
                if len(candidates) != 1:
                    stats["OPPOSING_DIRECTIONAL_LABELS"] += len(candidates)
                    continue
                side, label = candidates[0]
                error = label_error(label, side, state.get("size"), context.get("regime"), calibration)
                if error:
                    stats[error] += 1
                    continue
                notification = item.get("notification_candidate")
                selected = (isinstance(notification, dict) and notification.get("state") == label["state"]
                            and notification.get("side") == side and notification.get("symbol") == symbol
                            and number(notification.get("score")) == number(label.get("score")))
                events.append({
                    "clock_id": cid, "symbol": symbol, "side": side, "state": label["state"],
                    "strategy_version":(clock.get("metadata") or {}).get("strategy_version") or "UNKNOWN",
                    "score": label["score"], "regime": context.get("regime"), "size": state.get("size"),
                    "source_fetched_at": clock["fetched_at"], "decision_available_at": available.isoformat(),
                    "entry_time_ms": entry, "exit_time_ms": entry + HOLD_MS - 1,
                    "entry_day_utc": iso_ms(entry)[:10],
                    "selected_for_notification": selected,
                })
    # Deduplicate before looking at native prices/funding or delivery successes.
    events.sort(key=lambda e: (e["entry_time_ms"], e["decision_available_at"], e["symbol"], e["side"], e["clock_id"]))
    next_allowed: dict[tuple[str, str], int] = {}
    for e in events:
        key = (e["symbol"], e["side"])
        if e["entry_time_ms"] < next_allowed.get(key, 0):
            e["episode_status"] = "DUPLICATE_WITHIN_5H"
        else:
            e["episode_status"] = "ACCEPTED_RESEARCH_EPISODE"
            next_allowed[key] = e["entry_time_ms"] + COOLDOWN_MS
    return events, native, stats


def delivery_index(history: ResearchHistory, as_of: datetime) -> dict:
    preparations, terminal = {}, {}
    for r in history.iter_deliveries():
        if r["status"] == "PREPARED":
            if at_or_before(r.get("prepared_at"), as_of):
                preparations[r["delivery_id"]] = r
        elif at_or_before(r.get("completed_at"), as_of):
            terminal[r["delivery_id"]] = r
    result = defaultdict(list)
    for did, r in preparations.items():
        key = (r.get("clock_id"), r["symbol"], r["side"], r["state"])
        result[key].append((r, terminal.get(did)))
    return result


def summarize_delivery(e: dict, deliveries: list, as_of: datetime) -> tuple[dict, set[str]]:
    counts, reasons = Counter(), Counter()
    quotes, pairs = [], set()
    posts = []
    for _, terminal in deliveries:
        if terminal is None:
            counts["PREPARED_WITHOUT_TERMINAL"] += 1
            continue
        counts[terminal["status"]] += 1
        if isinstance(terminal.get("reason"), str):
            reasons[terminal["reason"]] += 1
        evidence = terminal.get("evidence") or {}
        for post in evidence.get("post_attempts") or []:
            if (isinstance(post, dict) and type(post.get("post_started_at_ms")) is int
                    and post["post_started_at_ms"] * 1000 <= us(as_of)):
                posts.append({"attempt": post.get("attempt"), "post_started_at_ms": post["post_started_at_ms"],
                              "outcome": post.get("outcome"), "payload_sha256": post.get("payload_sha256")})
        for q in evidence.get("quotes") or []:
            if not isinstance(q, dict) or q.get("status") != "OBSERVED":
                continue
            pair = pair_name(q.get("pair"))
            bid, ask = number(q.get("bid")), number(q.get("ask"))
            qt = q.get("event_time_ms")
            if (pair is None or bid is None or ask is None or not 0 < bid < ask
                    or type(qt) is not int or qt * 1000 > us(as_of)):
                continue
            pairs.add(pair)
            quotes.append({"pair": pair, "event_time_ms": qt, "bid": bid, "ask": ask,
                           "spread_bp": (ask-bid) / ((ask+bid)*.5)*10_000,
                           "quoted_cost_estimate_bp": number(q.get("quoted_cost_estimate_bp"))})
    if counts["SENT"]:
        status = "AT_LEAST_ONE_SENT"
    elif counts["UNKNOWN"] or counts["PREPARED_WITHOUT_TERMINAL"]:
        status = "DELIVERY_UNCERTAIN"
    elif counts["REJECT"]:
        status = "DEFINITE_DELIVERY_REJECT"
    elif not e["selected_for_notification"]:
        status = "NOT_SELECTED_FOR_NOTIFICATION"
    else:
        status = "NO_DURABLE_DELIVERY_MARKER"
    post_times = [p["post_started_at_ms"] for p in posts]
    return {"delivery_status": status, "delivery_counts": dict(counts),
            "delivery_terminal_reasons": dict(reasons), "delivery_quotes": quotes,
            "delivery_post_attempts": posts, "first_post_started_at_ms": min(post_times) if post_times else None}, pairs


def returns(e: dict, native: NativeEvidence, quotes: set[str], as_of: datetime) -> None:
    if e["episode_status"] != "ACCEPTED_RESEARCH_EPISODE":
        e["price_status"] = "NOT_EVALUATED_DUPLICATE"
        return
    entry, exit = e["entry_time_ms"], e["exit_time_ms"]
    if exit * 1000 > us(as_of):
        e["price_status"] = "OUTCOME_WINDOW_NOT_YET_PAST"
        return
    legacy_overlap = any(overlaps(lo, hi, entry, exit)
                         for lo, hi in native.legacy_windows.get(e["symbol"], []))
    legacy_funding_overlap = any(overlaps(lo, hi, entry+1, exit)
                                 for lo, hi in native.legacy_funding_windows.get(e["symbol"], []))
    e["legacy_native_evidence_excluded"] = legacy_overlap or legacy_funding_overlap
    e["legacy_price_evidence_excluded"] = legacy_overlap
    e["legacy_funding_evidence_excluded"] = legacy_funding_overlap
    pair, mapping_status = native.pair_for(e["symbol"], entry, exit, quotes)
    e["native_pair"], e["mapping_status"] = pair, mapping_status
    if pair is None:
        e["price_status"] = ("LEGACY_UNVERIFIED_NATIVE_EVIDENCE" if legacy_overlap
                             and mapping_status == "UNRESOLVED_NATIVE_INSTRUMENT" else mapping_status)
        return
    bars, status, count = native.path(pair, entry)
    e["price_status"], e["native_bars_known"] = status, count
    if bars is None:
        if legacy_overlap and status == "MISSING_NATIVE_BAR_PATH":
            e["price_status"] = "LEGACY_UNVERIFIED_NATIVE_EVIDENCE"
        return
    o, c = bars[0][0], bars[-1][3]
    ratio = c / o
    hi, lo = max(b[1] for b in bars), min(b[2] for b in bars)
    side = e["side"]
    sign = 1 if side == "LONG" else -1
    gross_bp = sign * (ratio - 1) * 10_000
    if side == "LONG":
        mfe, mae = (hi/o-1)*10_000, (lo/o-1)*10_000
    else:
        mfe, mae = (1-lo/o)*10_000, (1-hi/o)*10_000
    if not all(math.isfinite(x) for x in (ratio, gross_bp, mfe, mae)):
        e["price_status"] = "NONFINITE_RETURN"
        return
    e.update({"entry_open": o, "exit_close": c, "gross_bp": gross_bp,
              "mfe_bp": max(0.0, mfe), "mae_bp": min(0.0, mae)})
    f = native.funding_for(pair, entry, exit, o, side)
    e.update(f)
    # Exact assumed round-trip costs: half on entry notional and half on
    # actual exit notional. Funding signed by the literal mark and rate.
    e["net_fees_only_bp"] = {str(fee): gross_bp - fee * (1+ratio)/2 for fee in COST_BP}
    e["net_conditional_funding_bp"] = (
        {k: v + f["funding_conditional_bp"] for k, v in e["net_fees_only_bp"].items()}
        if f["funding_conditional_bp"] is not None else None
    )
    e["net_verified_funding_bp"] = (
        {k: v + f["funding_verified_bp"] for k, v in e["net_fees_only_bp"].items()}
        if f["funding_verified_bp"] is not None else None
    )


def metrics(events: list[dict]) -> dict:
    accepted = [e for e in events if e["episode_status"] == "ACCEPTED_RESEARCH_EPISODE"]
    known = [e for e in accepted if e.get("price_status") == "PRICE_KNOWN"]
    funding_conditional = [e for e in known if e.get("net_conditional_funding_bp") is not None]
    funding_verified = [e for e in known if e.get("net_verified_funding_bp") is not None]

    def by_fee(rows: list[dict], field: str) -> dict:
        out = {}
        for fee in COST_BP:
            vals = [e[field][str(fee)] for e in rows]
            out[str(fee)] = {"n": len(vals), "mean_bp": sum(vals)/len(vals) if vals else None,
                             "sum_bp": sum(vals) if vals else None,
                             "positive": sum(v > 0 for v in vals)}
        return out

    return {
        "labels": len(events),
        "episodes": len(accepted),
        "duplicate_within_5h": len(events)-len(accepted),
        "known_price": len(known),
        "unknown_price": len(accepted)-len(known),
        "price_reasons": dict(Counter(e.get("price_status", "UNKNOWN") for e in accepted)),
        "delivery_episode_counts": dict(Counter(e["delivery_status"] for e in accepted)),
        "notification_candidates": sum(e["selected_for_notification"] for e in accepted),
        "funding_conditional_n": len(funding_conditional),
        "funding_verified_n": len(funding_verified),
        "funding_reasons": dict(Counter(e.get("funding_status", "NO_PRICE") for e in accepted)),
        "gross_mean_bp": sum(e["gross_bp"] for e in known)/len(known) if known else None,
        "mean_mfe_bp": sum(e["mfe_bp"] for e in known)/len(known) if known else None,
        "mean_mae_bp": sum(e["mae_bp"] for e in known)/len(known) if known else None,
        "fees_only": by_fee(known, "net_fees_only_bp"),
        "conditional_returned_funding": by_fee(funding_conditional, "net_conditional_funding_bp"),
        "verified_funding": by_fee(funding_verified, "net_verified_funding_bp"),
    }


def build_report(data_dir: Path, *, as_of: datetime | None = None) -> dict:
    cutoff = as_of or datetime.now(timezone.utc)
    if cutoff.tzinfo is None or cutoff.utcoffset() is None:
        raise ValueError("as_of must be timezone aware")
    cutoff = cutoff.astimezone(timezone.utc)
    calibration = load_frozen_calibration()
    history = ResearchHistory(data_dir)
    events, native, stats = collect(history, cutoff, calibration)
    deliveries = delivery_index(history, cutoff)
    for e in events:
        key = (e["clock_id"], e["symbol"], e["side"], e["state"])
        delivery_summary, quote_pairs = summarize_delivery(e, deliveries.get(key, []), cutoff)
        e.update(delivery_summary)
        returns(e, native, quote_pairs, cutoff)
    daily = defaultdict(list)
    for e in events:
        daily[e["entry_day_utc"]].append(e)
    groups = {f"{side}_{state}": metrics([e for e in events if e["side"] == side and e["state"] == state])
              for side in SIDES for state in LABELS}
    sides = {side: metrics([e for e in events if e["side"] == side]) for side in SIDES}
    states = {state: metrics([e for e in events if e["state"] == state]) for state in LABELS}
    return {
        "schema_version": 1, "report_version": VERSION,
        "status": "OBSERVATION_ONLY" if events else "NO_ELIGIBLE_RESEARCH_LABELS",
        "as_of_utc": cutoff.isoformat(), "forward_start_utc": FORWARD_START.isoformat(),
        "method_id": METHOD_ID, "calibration_sha256": calibration.checksum,
        "native_integrity_policy": SOURCE_INTEGRITY_POLICY,
        "notice_ru": (
            "Исследовательская реконструкция, не биржевые сделки и не доказательство прибыльности. "
            "48 непрерывных 5-минутных свечей: вход по open первой, выход по close последней; "
            "временной порог — максимум fetch+5m, фактической доступности и записанных решений. "
            "Неизвестный исход не равен нулю. Funding с возвращённым API интервалом является условным; "
            "подтверждённое полное покрытие требует независимой проверки. Старые native-партии без строгой политики целостности исключены, сырые записи не изменены. Издержки — сценарии, не исполненные комиссии."
        ),
        "hold_bars": HOLD_BARS, "cooldown_hours": 5, "roundtrip_cost_bp": list(COST_BP),
        "source_counts": dict(stats),
        "native_counts": {**dict(native.stats),
                          "unique_bar_times": sum(len(x) for x in native.bars.values()),
                          "conflicting_bar_times": sum(len(x) for x in native.bar_conflicts.values()),
                          "observed_funding_times": sum(len(x) for x in native.funding.values())},
        "overall": metrics(events), "by_side": sides, "by_label": states, "by_side_and_label": groups,
        "by_utc_entry_day": [
            {"date": day, "overall": metrics(rows),
             "by_side": {side: metrics([e for e in rows if e["side"] == side]) for side in SIDES}}
            for day, rows in sorted(daily.items())],
        "events": events,
    }


def print_summary(report: dict) -> None:
    print(f"{VERSION} — отчёт исследовательских наблюдений, UTC")
    print(report["notice_ru"])
    print("На:", report["as_of_utc"])
    print("Калибровка SHA256:", report["calibration_sha256"])
    print("Статус:", report["status"])

    def section(name: str, m: dict) -> None:
        print(f"{name}: меток={m['labels']}, эпизодов={m['episodes']}, "
              f"дубликатов={m['duplicate_within_5h']}, цена известна={m['known_price']}, "
              f"цена неизвестна={m['unknown_price']}")
        print("  Доставка:", json.dumps(m["delivery_episode_counts"], ensure_ascii=False))
        print("  Покрытие цены:", json.dumps(m["price_reasons"], ensure_ascii=False))
        print("  Покрытие funding:", json.dumps(m["funding_reasons"], ensure_ascii=False))
        for cost in COST_BP:
            f = m["fees_only"][str(cost)]
            q = m["conditional_returned_funding"][str(cost)]
            v = m["verified_funding"][str(cost)]
            format_bp = lambda x: f"{x:+.2f}" if x is not None else "н/д"
            print(f"  {cost} б.п.: комиссии N={f['n']}, среднее={format_bp(f['mean_bp'])} б.п.; "
                  f"условный funding N={q['n']}, среднее={format_bp(q['mean_bp'])}; "
                  f"проверенный funding N={v['n']}, среднее={format_bp(v['mean_bp'])}")

    section("Всего", report["overall"])
    for side, m in report["by_side"].items():
        section(side, m)
    for label, m in report["by_label"].items():
        section(label, m)
    print("Данные по дням UTC:")
    for row in report["by_utc_entry_day"]:
        print(row["date"], "эпизодов", row["overall"]["episodes"],
              "цена известна", row["overall"]["known_price"],
              "LONG", row["by_side"]["LONG"]["episodes"],
              "SHORT", row["by_side"]["SHORT"]["episodes"])
    print("Для всех отдельных эпизодов и причин запустите --format json.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=f"Сводка сохранённых исследовательских наблюдений {VERSION} (без сети/изменения данных).")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--as-of", help="Граница доступности данных в ISO 8601 UTC, например 2027-01-02T18:00:00Z")
    parser.add_argument("--format", choices=("summary", "json"), default="summary")
    parser.add_argument("--json", action="store_true", help="Синоним --format json")
    args = parser.parse_args(argv)
    cutoff = stamp(args.as_of) if args.as_of else None
    if args.as_of and cutoff is None:
        parser.error("--as-of требуется с явной временной зоной")
    try:
        report = build_report(args.data_dir, as_of=cutoff)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        # Sealed partition corruption must not yield a plausible partial result.
        print(f"Отчёт не построен: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    if args.json or args.format == "json":
        print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    else:
        print_summary(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
