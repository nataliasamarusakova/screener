"""Research observation orchestration, independent of P1 entry/lifecycle state.

A research label never opens a position, constructs an entry/stop/target,
or upgrades a P1 scenario. Durable observations precede optional chart calls.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import hashlib
import hmac
import html
import logging
import math
from typing import Any

from . import VERSION
from .early import evaluate_early
from .history import ResearchHistory

log = logging.getLogger(__name__)
MAX_SOURCE_AGE_SECONDS = 300
MAX_RESEARCH_ALERTS_PER_SCAN = 3
EPISODE_SECONDS = 5 * 3600
RANK_MIN_ROWS = 20
RANK_MIN_COVERAGE = .70

def _now() -> datetime:
    return datetime.now(timezone.utc)

def _num(value: Any) -> float | None:
    if type(value) not in (int, float):
        return None
    try:
        return float(value) if math.isfinite(value) else None
    except (OverflowError, ValueError):
        return None

def _display(value: Any, decimals: int = 2) -> str:
    n = _num(value)
    return "н/д" if n is None else f"{n:.{decimals}f}"

def _recip_key(settings, recipient: str) -> str | None:
    secret = settings.telegram_storage_hash_key or settings.telegram_bot_token
    if not secret:
        return None
    return hmac.new(secret.encode(), str(recipient).encode(), hashlib.sha256).hexdigest()

def _source_fresh(sample_started_at: datetime, now: datetime) -> bool:
    age = (now - sample_started_at).total_seconds()
    return -5 <= age <= MAX_SOURCE_AGE_SECONDS

@dataclass
class ResearchRun:
    history: ResearchHistory
    clock_id: str | None
    snapshot: dict[str, Any]
    sample_started_at: datetime
    evaluation: dict[str, Any]
    candidates: list[dict[str, Any]]

def _candidate_selection(observation: dict, evaluation: dict) -> list[dict]:
    # The upper quartile of turnover/cap is a descriptive WATCH, not a directional rule.
    # No guessed missing ratios; independently enforce coverage, and prefer ESS labels.
    if evaluation.get("status") != "AVAILABLE" or observation.get("coinalyze_unchanged_vs_last_poll") or evaluation.get("unchanged_source") is True:
        return []
    items = observation["symbols"]
    market = {str(item["symbol"]).upper(): item["market"] for item in items}
    ratios = {}
    for symbol, row in market.items():
        v, c = _num(row.get("volume24_usd")), _num(row.get("market_cap_usd"))
        if v is not None and c is not None and v >= 0 and c > 0:
            try:
                ratio = _num(v / c)
            except OverflowError:
                ratio = None
            if ratio is not None:
                ratios[symbol] = ratio
    valid = len(ratios) >= RANK_MIN_ROWS and len(ratios) >= RANK_MIN_COVERAGE * len(market)
    values = sorted(ratios.values())
    candidates = []
    for symbol, state in evaluation.get("states", {}).items():
        if symbol not in market:
            continue
        row = market[symbol]
        if (state.get("dynamic") or {}).get("status") == "UNCHANGED_SOURCE_SNAPSHOT":
            continue
        ranked = [dict(side=side, **state[side]) for side in ("LONG", "SHORT")
                  if isinstance(state.get(side), dict)
                  and state[side].get("state") in {"EARLY", "CONFIRMED"}
                  and state[side].get("data_eligible") is True
                  and state[side].get("research_only") is True
                  and state[side].get("trade_eligible") is False
                  and _num(state[side].get("score")) is not None]
        if len(ranked) == 1: # never arbitrarily resolve conflicting opposing labels
            item = ranked[0]
            candidates.append({"symbol": symbol, "state": item["state"], "side": item["side"],
                               "score": item["score"], "thresholds": item.get("thresholds"),
                               "sign_count": item.get("sign_count"), "market": row,
                               "magnitude": state.get("magnitude") or {}, "dynamics": state.get("dynamic") or {}})
        elif not ranked and valid and symbol in ratios:
            ratio = ratios[symbol]
            rank = (sum(x < ratio for x in values) + .5 * sum(x == ratio for x in values)) / len(values)
            if rank >= .75:
                candidates.append({"symbol": symbol, "state": "WATCH", "side": "NONE",
                                   "score": rank, "market": row, "magnitude": {"turnover_cap": ratio,
                                   "turnover_cap_percentile": rank}, "dynamics": state.get("dynamic") or {}})
    priority = {"CONFIRMED": 3, "EARLY": 2, "WATCH": 1}
    return sorted(candidates, key=lambda x: (-priority[x["state"]], -x["score"], x["symbol"]))

def _observed_row(row) -> dict:
    allowed = {"AVAILABLE", "MISSING_COLUMN", "MISSING_CELL", "EMPTY_OR_NA",
               "UNPARSEABLE", "OUT_OF_RANGE"}
    market = {**{k:v for k,v in row.to_dict().items() if k != "raw"}, "symbol":row.symbol.upper()}
    source = (row.raw or {}).get("flow_cells", {})
    reasons = {}
    for field in ("futures_imbalance_4h", "spot_imbalance_4h"):
        value = source.get(field) if isinstance(source, dict) else None
        reasons[field] = value if isinstance(value,str) and value in allowed else ("AVAILABLE" if market.get(field) is not None else "UNKNOWN")
    return {"symbol":row.symbol.upper(), "market":market, "source_flow_status":reasons}

def merge_live_history(anchors: list[dict], recent: list[dict]) -> list[dict]:
    # Preserve the verified sparse-anchor marker when the same clock is also
    # present in the recent raw stream. Never persist these transient hints.
    merged = {r["clock_id"]: {**r, "_ess_bounded_history":True, "_ess_recent_raw":True}
              for r in recent}
    for r in anchors:
        merged[r["clock_id"]] = {**r, **merged.get(r["clock_id"], {}),
                                 "_ess_bounded_history":True,
                                 "_ess_anchor_verified": r.get("_ess_anchor_verified") is True}
    return list(merged.values())


def observe(settings, scrape, source_health, source_poll_hash, *, dry_run: bool, unchanged: bool=False) -> ResearchRun | None:
    if not getattr(settings, "research_enabled", True):
        return None
    history = ResearchHistory(settings.data_dir)
    now = _now()
    symbols = [_observed_row(row) for row in scrape.rows]
    # The P1 marker is the last successfully completed live poll, not the
    # last raw source observation. If a failed notification leaves it at A,
    # an actually observed A -> B -> A transition must not suppress research.
    recent_error = None
    raw_unchanged = None
    try:
        recent = list(history.iter_observations(contract_type=scrape.contract_type,
                          since=scrape.fetched_at-timedelta(hours=12), source_since=scrape.fetched_at-timedelta(hours=12),
                          before=scrape.fetched_at, limit=120))
        previous = recent[-1] if recent else next(history.iter_observations(
                          contract_type=scrape.contract_type,before=scrape.fetched_at,limit=1),None)
        raw_unchanged = False
        if isinstance(previous,dict) and isinstance(source_poll_hash,str) and source_poll_hash:
            prev_symbols = previous.get("symbols")
            raw_unchanged = (previous.get("source_poll_hash") == source_poll_hash
                and isinstance(prev_symbols,list) and len(prev_symbols)==len(symbols)
                and {r["symbol"]:r["market"] for r in prev_symbols}
                    == {r["symbol"]:r["market"] for r in symbols})
    except Exception as exc:
        # A previous history read failure must not discard this new raw
        # observation. Persist it with unknown adjacency, then fail closed
        # before scoring or sending any research notification.
        recent_error = exc
        recent = []
    snapshot = {"contract_type": scrape.contract_type,
                "fetched_at": scrape.fetched_at.isoformat(), "available_at": now.isoformat(),
                "universe_coverage": "FULL", "row_count": len(scrape.rows),
                "source_health": source_health, "source_poll_hash":source_poll_hash,
                "coinalyze_unchanged_vs_last_poll":raw_unchanged,
                "symbols": symbols}
    clock_id = None
    if not dry_run:
        clock_id = history.record_clock(scrape.contract_type, scrape.fetched_at, now, snapshot["symbols"],
                    row_count=len(scrape.rows), source_health=source_health,
                    source_poll_hash=source_poll_hash,
                    metadata={"universe_coverage":"FULL", "source_scope":"FILTERED_COINALYZE_TABLE", "strategy_version":VERSION,
                    "missing_columns":list(scrape.missing_columns), "missing_required_columns":list(scrape.missing_required_columns),
                    "coinalyze_unchanged_vs_last_poll":raw_unchanged,
                    "research_raw_unchanged":raw_unchanged,
                    "p1_unchanged_vs_last_successful_poll":bool(unchanged),
                    "sample_started_at":(scrape.sample_started_at or scrape.fetched_at).isoformat()})
    if recent_error is not None:
        raise recent_error
    # Read no later snapshots and no P1 outcome data. A bounded set of prior clocks
    # covers the frozen 20-reference history and the 240m dynamic diagnostics.
    # ESS's historical calibration used independent ~4H observations. Keep
    # one anchor per completed 4H bucket, never 20 adjacent five-minute polls.
    anchors = list(history.iter_anchor_observations(contract_type=scrape.contract_type,
                      since=scrape.fetched_at-timedelta(days=14), before=scrape.fetched_at, limit=40))
    historical = merge_live_history(anchors,recent)
    evaluation = evaluate_early(snapshot, historical, evaluated_at=now)
    candidates = _candidate_selection(snapshot, evaluation)
    return ResearchRun(history, clock_id, snapshot, scrape.sample_started_at or scrape.fetched_at,
                       evaluation, candidates)

def _baseline_reasons(results) -> list[dict]:
    return [{"symbol":result.symbol, "scenario":result.scenario, "direction":result.direction,
             "status":result.status, "reason_code":result.reason_code,
             "checks":[{"name":check.name,"passed":check.passed,"actual":check.actual,"rule":check.rule}
                       for check in result.checks], "quality_flags":list(result.quality_flags)}
            for result in results]

def _compact_research(state: dict) -> dict:
    """Raw values are already in the immutable market clock; retain exact
    deltas and anchor IDs without repeating from/to fields for every horizon."""
    out = {k:v for k,v in state.items() if k != "dynamic"}
    dynamic = state.get("dynamic") or {}
    compact = {k:v for k,v in dynamic.items() if k != "changes_by_minutes"}
    if "changes_by_minutes" in dynamic:
        compact["changes_by_minutes"] = {
            horizon: {**{k:v for k,v in change.items() if k != "fields"},
                "deltas": {field: item.get("delta") for field,item in change.get("fields", {}).items()}}
            for horizon,change in dynamic["changes_by_minutes"].items()
        }
    out["dynamic"] = compact
    return out

def persist_decisions(run: ResearchRun, results, *, dry_run: bool) -> None:
    if dry_run or run.clock_id is None:
        return
    states = run.evaluation.get("states", {})
    candidates = {c["symbol"]: c for c in run.candidates}
    decisions = [{"symbol":symbol, "research":_compact_research(state),
                  "notification_candidate": {k:v for k,v in candidates[symbol].items() if k not in {"market","dynamics"}}
                  if symbol in candidates else None}
                 for symbol, state in sorted(states.items())]
    # Separate stages are immutable; no result/return labels influence research scores.
    run.history.record_decisions(run.clock_id, decisions, decided_at=_now(), stage="research")
    run.history.record_decisions(run.clock_id, {**{k:v for k,v in run.evaluation.items() if k != "states"}, "strategy_version":VERSION},
                                 decided_at=_now(), stage="research_context")
    run.history.record_decisions(run.clock_id, _baseline_reasons(results), decided_at=_now(), stage="p1")

def _quote(binance, symbol: str, taker_fee_bps: float) -> dict:
    try:
        q = binance.fetch_book_ticker(symbol)
        bid, ask = _num(q.get("best_bid")), _num(q.get("best_ask"))
        stamp = q.get("event_time_ms")
        if bid is None or ask is None or bid <= 0 or ask <= bid or type(stamp) is not int:
            return {"status":"UNKNOWN"}
        age = int(_now().timestamp()*1000) - stamp
        if not -5000 <= age <= 30000:
            return {"status":"STALE"}
        spread = ((ask-bid)/ask) * (2/(1+bid/ask)) * 10000
        # Quoted spread + two configured taker fees, not a measured total execution cost.
        return {"status":"OBSERVED", "pair":str(q.get("symbol") or ""), "bid":bid, "ask":ask,
                "event_time_ms":stamp, "spread_bp":spread,
                "quoted_cost_estimate_bp":spread+2*taker_fee_bps}
    except Exception as exc:
        # A Binance rate-limit abort must be propagated to the caller, which persists cooldown.
        from .binance import BinanceScanAbortError
        if isinstance(exc, BinanceScanAbortError):
            raise
        return {"status":"UNKNOWN"}

def render(candidate: dict, run: ResearchRun, quote: dict) -> str:
    state = candidate["state"]
    labels = {"WATCH":"WATCH • возможная амплитуда (без направления)",
              "EARLY":"EARLY • раннее наблюдение",
              "CONFIRMED":"CONFIRMED • признаки совпали"}
    row = candidate["market"]
    esc = lambda s: html.escape(str(s), quote=False)
    if candidate.get("watch_group"):
        lines = [f"<b>{VERSION} | {labels[state]}</b>",
                 "Потенциал диапазона, не прогноз направления и не рекомендация к сделке.",
                 f"Снимок UTC: {esc(run.snapshot['fetched_at'])}"]
        for item in candidate["watch_group"]:
            lines.append(f"<b>{esc(item['symbol'])}</b> • оборот/капитализация {_display(item['magnitude']['turnover_cap'],3)}")
        return "\n".join(lines)
    lines = [f"<b>{VERSION} | {labels[state]}</b>", f"<b>{esc(candidate['symbol'])}</b>",
             "Исследовательское наблюдение. Прибыльность не подтверждена; не сигнал к открытию позиции.",
             f"Снимок UTC: {esc(run.snapshot['fetched_at'])}",
             f"Режим: {esc(run.evaluation.get('regime') or 'н/д')}"]
    if state != "WATCH":
        direction = "вверх" if candidate["side"] == "LONG" else "вниз"
        lines += [f"Гипотеза направления: {direction} | ESS {_display(candidate['score'],3)}",
                  f"Совпавшие признаки: {candidate.get('sign_count',0)}/5"]
    magnitude = candidate.get("magnitude") or {}
    lines += [f"Оборот/капитализация: {_display(magnitude.get('turnover_cap'),3)}",
              f"Futures 4H: {_display(row.get('futures_imbalance_4h'))}% | Spot 4H: {_display(row.get('spot_imbalance_4h'))}%",
              f"OI 4H: {_display(row.get('oi_chg4h_pct'))}% | OI 24H: {_display(row.get('oi_chg24_pct'))}%"]
    if quote.get("status") == "OBSERVED":
        lines.append(f"Наблюдаемый спред: {_display(quote['spread_bp'])} б.п.; спред + комиссии: ~{_display(quote['quoted_cost_estimate_bp'])} б.п.")
    else:
        lines.append("Исполнимая котировка/спред: н/д.")
    if state != "WATCH":
        t=run.evaluation.get("paper_eligible_not_before") or run.evaluation.get("available_at")
        lines.append(f"Учёт демо-результата не ранее: {esc(t or 'н/д')}")
    return "\n".join(lines)

def deliver(run: ResearchRun, settings, telegram, binance, *, dry_run: bool, allowed: bool) -> list[dict]:
    # No new research POST without a durable full-table record.
    if (dry_run or not allowed or not run.clock_id or not getattr(settings, "research_telegram_enabled", True)
        or not settings.telegram_bot_token or not settings.telegram_chat_ids
        or not _source_fresh(run.sample_started_at, _now())):
        return []
    from .telegram import PreparedTelegramMessage
    from .binance import BinanceScanAbortError
    output = []
    episode = str(int(datetime.fromisoformat(run.snapshot["fetched_at"]).timestamp())//EPISODE_SECONDS)
    for recipient in dict.fromkeys(settings.telegram_chat_ids):
        key = _recip_key(settings, recipient)
        if key is None:
            continue
        sent_candidates = 0
        directions = [c for c in run.candidates if c["state"] != "WATCH"]
        watches = [c for c in run.candidates if c["state"] == "WATCH"]
        # WATCH is one compact digest per recipient/episode, not one message
        # per high-turnover coin. Directional observations remain individual.
        candidates = list(directions)  # dedup prior claims before applying the per-scan attempt budget
        if watches:
            candidates += [{**watches[0], "symbol":"WATCH_UNIVERSE", "watch_group":watches[:3]}]
        for candidate in candidates:
            if sent_candidates >= MAX_RESEARCH_ALERTS_PER_SCAN or not _source_fresh(run.sample_started_at, _now()):
                break
            # Known bot-wide cooldown is definite non-delivery. Do not
            # consume a research episode's immutable PREPARED reservation.
            cooldown = getattr(telegram,"cooldown_remaining",None)
            if getattr(telegram,"scan_cooldown_active",False) or (callable(cooldown) and cooldown()>0):
                output.append({"symbol":candidate["symbol"],"side":candidate["side"],"state":candidate["state"],
                               "status":"DEFERRED","reason":"TELEGRAM_COOLDOWN","research_only":True,
                               "deferred":True})
                break
            delivery_id = run.history.prepare_delivery(key, candidate["symbol"], candidate["side"],
                              candidate["state"], episode, prepared_at=_now(), clock_id=run.clock_id)
            if not delivery_id:
                continue
            sent_candidates += 1
            if getattr(settings, "research_git_durability", False):
                from .research_git import persist_prepared
                try:
                    durable = persist_prepared(run.history, delivery_id)
                except Exception:
                    durable = False
                if not durable:
                    # Remote outcome ambiguous or competing claim: retain local PREPARED and do not send.
                    output.append({"symbol":candidate["symbol"], "side":candidate["side"], "state":candidate["state"], "status":"PREPARE_UNCONFIRMED", "research_only":True})
                    continue
            observed_quotes = []
            quote_abort = None
            def prepare(chat_id, attempt):
                nonlocal quote_abort
                if not _source_fresh(run.sample_started_at, _now()):
                    return PreparedTelegramMessage(None, reason="STALE_RESEARCH_SOURCE")
                try:
                    q = _quote(binance, candidate["symbol"], settings.taker_fee_bps) if candidate["state"] != "WATCH" else {"status":"NOT_REQUESTED"}
                except BinanceScanAbortError as exc:
                    # Return a preflight rejection so TelegramClient retains
                    # previous POST attempt evidence (429/connect failures).
                    # Then rethrow the original exchange abort after journaling.
                    quote_abort=exc
                    return PreparedTelegramMessage(None, reason="QUOTE_GUARD_ABORT_BEFORE_POST")
                observed_quotes.append(q)
                def validate():
                    if not _source_fresh(run.sample_started_at, _now()):
                        return "STALE_RESEARCH_SOURCE"
                    if q.get("status") == "OBSERVED" and not -5000 <= int(_now().timestamp()*1000)-q["event_time_ms"] <= 30000:
                        return "STALE_RESEARCH_QUOTE"
                    return None
                return PreparedTelegramMessage(render(candidate, run, q), validate=validate, decision_id=delivery_id)
            try:
                receipts = telegram.send_prepared(prepare, chat_ids=[recipient])
                receipt = receipts[0] if receipts and isinstance(receipts[0], dict) else {"delivery_unknown":True}
            except BinanceScanAbortError:
                try:
                    run.history.finish_delivery(delivery_id, "UNKNOWN", completed_at=_now(), reason="QUOTE_GUARD_ABORT")
                except Exception as exc:
                    # PREPARED remains the conservative claim. Do not mask
                    # the original Binance abort/Retry-After with disk failure.
                    log.error("RESEARCH_DELIVERY_JOURNAL_INCOMPLETE_AFTER_BINANCE_ABORT: %s", type(exc).__name__)
                raise
            except Exception:
                receipt = {"delivery_unknown":True}
            status = "SENT" if receipt.get("sent") is True else "UNKNOWN" if receipt.get("delivery_unknown") else "REJECT"
            evidence = {"quotes":observed_quotes, "post_attempts":receipt.get("post_attempts", [])}
            known_reason = receipt.get("reason")
            if quote_abort is not None:
                posts = receipt.get("post_attempts")
                definitely_unsent = (isinstance(posts,list)
                    and all(isinstance(p,dict) and p.get("outcome") in {"RATE_LIMIT_NOT_DELIVERED","CONNECT_TIMEOUT_NOT_DELIVERED"} for p in posts)
                    and not receipt.get("sent") and not receipt.get("delivery_unknown"))
                status = "REJECT" if definitely_unsent else "UNKNOWN"
                try:
                    run.history.finish_delivery(delivery_id,status,completed_at=_now(),
                        reason="QUOTE_GUARD_ABORT_BEFORE_POST" if definitely_unsent else "QUOTE_GUARD_ABORT",evidence=evidence)
                except Exception as exc:
                    log.error("RESEARCH_DELIVERY_JOURNAL_INCOMPLETE_AFTER_BINANCE_ABORT: %s",type(exc).__name__)
                raise quote_abort
            if known_reason not in ("STALE_RESEARCH_SOURCE","STALE_RESEARCH_QUOTE","TELEGRAM_COOLDOWN","TELEGRAM_COOLDOWN_PERSIST_FAILED"):
                known_reason = {"SENT":"TELEGRAM_ACCEPTED", "UNKNOWN":"TELEGRAM_DELIVERY_UNKNOWN",
                                "REJECT":"TELEGRAM_REJECT_OR_UNSENT"}[status]
            run.history.finish_delivery(delivery_id, status, completed_at=_now(), reason=known_reason, evidence=evidence)
            output.append({"symbol":candidate["symbol"], "side":candidate["side"], "state":candidate["state"],
                           "watch_symbols":[c["symbol"] for c in candidate.get("watch_group",[])],
                           "status":status, "reason":known_reason, "research_only":True})
    return output
