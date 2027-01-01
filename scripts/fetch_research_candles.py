#!/usr/bin/env python3
"""One-off downloader for Binance USD-M Futures research candles.

Reads symbols from data/notifications.jsonl, data/signal_evaluations/*.jsonl and
 data/candidate_observations/*.jsonl, resolves current USDT perpetual contracts
through /fapi/v1/exchangeInfo, then stores closed klines in research_cache/stage2.sqlite.

Default: 5m + 1h, UTC 2026-12-06 through 2026-12-19 (end date inclusive).
No API key is required. This is a research-data downloader, not an order client.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import math
import re
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any, Iterable

import requests

LOG = logging.getLogger("fetch_research_candles")
BASE_URL = "https://fapi.binance.com"
INTERVAL_MS = {"1m": 60_000, "5m": 300_000, "1h": 3_600_000}
ALIASES = ("1000000", "100000", "10000", "1000", "1M")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--db", type=Path, default=Path("research_cache/stage2.sqlite"))
    p.add_argument("--start-date", default="2026-12-06", help="UTC inclusive YYYY-MM-DD")
    p.add_argument("--end-date", default="2026-12-19", help="UTC inclusive YYYY-MM-DD")
    p.add_argument("--timeframes", default="5m,1h", help="Comma-separated: 1m,5m,1h")
    p.add_argument("--include-1m", action="store_true", help="Convenience flag to add 1m")
    p.add_argument("--base-url", default=BASE_URL)
    p.add_argument("--request-interval", type=float, default=0.35)
    p.add_argument("--timeout", type=float, default=20.0)
    p.add_argument("--max-retries", type=int, default=8)
    p.add_argument("--no-resume", action="store_true", help="Ignore checkpoints and refetch full range")
    p.add_argument("--dry-run", action="store_true", help="Resolve symbols and print plan only")
    return p.parse_args()


def utc_ms(date_text: str) -> int:
    value = dt.datetime.strptime(date_text, "%Y-%m-%d").replace(tzinfo=dt.timezone.utc)
    return int(value.timestamp() * 1000)


def load_jsonl_symbols(path: Path, symbol_set: set[str], *, date_start: int, date_end: int) -> None:
    if not path.exists():
        return
    with path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                LOG.warning("Skipping malformed JSON %s:%d: %s", path, line_no, exc)
                continue
            stamp = row.get("sent_at") or row.get("evaluated_at") or row.get("fetched_at")
            if stamp:
                try:
                    ms = int(dt.datetime.fromisoformat(str(stamp).replace("Z", "+00:00")).timestamp() * 1000)
                    if not date_start <= ms < date_end:
                        continue
                except (TypeError, ValueError, OverflowError):
                    pass
            for key in ("pair", "symbol"):
                raw = row.get(key)
                if isinstance(raw, str) and raw.strip():
                    symbol_set.add(raw.strip().upper())
            # Scenario evaluations may carry the exchange-native ticker only
            # inside technical metadata; retain it as an explicit fetch target.
            technical = row.get("technical")
            if isinstance(technical, dict):
                raw = technical.get("binance_symbol")
                if isinstance(raw, str) and raw.strip():
                    symbol_set.add(raw.strip().upper())
            # Candidate snapshots store symbols in a nested list.
            for item in row.get("symbols", []) if isinstance(row.get("symbols"), list) else []:
                raw = item.get("symbol") if isinstance(item, dict) else None
                if isinstance(raw, str) and raw.strip():
                    symbol_set.add(raw.strip().upper())


def discover_symbols(data_dir: Path, start_ms: int, end_ms: int) -> list[str]:
    found: set[str] = set()
    load_jsonl_symbols(data_dir / "notifications.jsonl", found, date_start=start_ms, date_end=end_ms)
    for subdir in ("signal_evaluations", "candidate_observations"):
        folder = data_dir / subdir
        if folder.exists():
            for path in sorted(folder.glob("*.jsonl")):
                load_jsonl_symbols(path, found, date_start=start_ms, date_end=end_ms)
    # Normalize base-only symbols and contract symbols to a canonical base key.
    return sorted(found)


def fetch_json(session: requests.Session, url: str, *, params: dict[str, Any] | None,
               timeout: float, max_retries: int, request_interval: float) -> Any:
    for attempt in range(max_retries + 1):
        time.sleep(max(0.0, request_interval))
        try:
            response = session.get(url, params=params, timeout=timeout)
        except requests.RequestException as exc:
            if attempt >= max_retries:
                raise RuntimeError(f"Request failed after retries: {url}: {exc}") from exc
            delay = min(60.0, 1.5 ** attempt)
            LOG.warning("Network error; retry in %.1fs: %s", delay, exc)
            time.sleep(delay)
            continue
        if response.status_code == 418:
            # Binance IP bans are not transient request-level throttles. Stop
            # immediately; retrying only extends the ban and wastes the window.
            raise RuntimeError(f"Binance HTTP 418 (IP ban); aborting immediately: {response.text[:300]}")
        if response.status_code == 429:
            if attempt >= max_retries:
                raise RuntimeError(f"Binance rate limit {response.status_code}: {response.text[:300]}")
            retry = response.headers.get("Retry-After")
            try:
                delay = max(1.0, float(retry)) if retry else min(120.0, 2.0 ** (attempt + 1))
            except ValueError:
                delay = min(120.0, 2.0 ** (attempt + 1))
            LOG.warning("Binance HTTP %s; honoring %.1fs backoff", response.status_code, delay)
            time.sleep(delay)
            continue
        if response.status_code >= 500:
            if attempt >= max_retries:
                response.raise_for_status()
            time.sleep(min(60.0, 1.5 ** attempt))
            continue
        response.raise_for_status()
        return response.json()
    raise RuntimeError(f"Retry loop exhausted: {url}")


def exchange_symbol_map(exchange_info: dict[str, Any]) -> tuple[dict[str, str], dict[str, str]]:
    direct: dict[str, str] = {}
    aliases: dict[str, str] = {}
    for item in exchange_info.get("symbols", []):
        if (item.get("status") != "TRADING" or item.get("contractType") != "PERPETUAL"
                or item.get("quoteAsset") != "USDT"):
            continue
        symbol = str(item.get("symbol", "")).upper()
        base = str(item.get("baseAsset", "")).upper()
        if not symbol or not base:
            continue
        direct[symbol] = symbol
        direct[base] = symbol
        # Map a non-multiplied base alias only when it is unique.
        stripped = base
        for prefix in ALIASES:
            if stripped.startswith(prefix) and len(stripped) > len(prefix):
                stripped = stripped[len(prefix):]
                break
        if stripped and stripped != base:
            if stripped not in aliases:
                aliases[stripped] = symbol
            elif aliases[stripped] != symbol:
                aliases[stripped] = "AMBIGUOUS"
    return direct, aliases


def effective_series_bounds(start_ms: int, end_ms: int, interval_ms: int, *,
                            now_ms: int, onboard_ms: int = 0) -> tuple[int, int]:
    """Clamp to closed candles and avoid expecting bars before contract listing."""
    closed_end = min(end_ms, (now_ms // interval_ms) * interval_ms)
    effective_start = start_ms
    if onboard_ms > 0:
        effective_start = max(effective_start, (onboard_ms // interval_ms) * interval_ms)
    return effective_start, closed_end


def exchange_onboard_dates(exchange_info: dict[str, Any]) -> dict[str, int]:
    result: dict[str, int] = {}
    for item in exchange_info.get("symbols", []):
        symbol = str(item.get("symbol", "")).upper()
        if not symbol:
            continue
        try:
            result[symbol] = max(0, int(item.get("onboardDate") or 0))
        except (TypeError, ValueError, OverflowError):
            result[symbol] = 0
    return result

def resolve_symbol(raw: str, direct: dict[str, str], aliases: dict[str, str]) -> str | None:
    key = raw.upper().strip()
    # Coinalyze's contract suffixes are metadata, not part of Binance's
    # exchangeInfo symbol. Strip only known terminal suffixes (including
    # combinations such as BTCUSDT_PERP.A), never arbitrary punctuation.
    suffixes = (".A", "_PERPETUAL", "_PERP", "-SWAP")
    changed = True
    while changed:
        changed = False
        for suffix in suffixes:
            if key.endswith(suffix):
                key = key[:-len(suffix)].strip()
                changed = True
                break
    if key in direct:
        return direct[key]
    if key.endswith("USDT") and key[:-4] in direct:
        return direct[key[:-4]]
    if key.endswith("USDT") and key[:-4] in aliases and aliases[key[:-4]] != "AMBIGUOUS":
        return aliases[key[:-4]]
    if key in aliases and aliases[key] != "AMBIGUOUS":
        return aliases[key]
    return None


def init_db(conn: sqlite3.Connection) -> None:
    conn.executescript("""
    CREATE TABLE IF NOT EXISTS stage2_bars(
      source TEXT NOT NULL, symbol TEXT NOT NULL, tf TEXT NOT NULL,
      open_ms INTEGER NOT NULL, close_ms INTEGER NOT NULL,
      open REAL NOT NULL, high REAL NOT NULL, low REAL NOT NULL, close REAL NOT NULL,
      volume REAL NOT NULL, raw TEXT NOT NULL,
      PRIMARY KEY(source,symbol,tf,open_ms));
    CREATE TABLE IF NOT EXISTS stage2_checkpoint(
      series TEXT PRIMARY KEY, next_ms INTEGER NOT NULL,
      requested_start_ms INTEGER NOT NULL, updated_utc TEXT NOT NULL);
    CREATE TABLE IF NOT EXISTS stage2_pages(
      id INTEGER PRIMARY KEY, series TEXT, start_ms INTEGER, end_ms INTEGER,
      rows INTEGER, status TEXT, detail TEXT, created_utc TEXT);
    CREATE TABLE IF NOT EXISTS stage2_quality(
      series TEXT PRIMARY KEY, requested_start_ms INTEGER, requested_end_ms INTEGER,
      actual_start_ms INTEGER, actual_end_ms INTEGER, rows INTEGER,
      expected_rows INTEGER, complete INTEGER, status TEXT, detail TEXT);
    CREATE TABLE IF NOT EXISTS stage2_invalid_bars(
      source TEXT NOT NULL, symbol TEXT NOT NULL, tf TEXT NOT NULL,
      open_ms INTEGER NOT NULL, close_ms INTEGER NOT NULL,
      open REAL NOT NULL, high REAL NOT NULL, low REAL NOT NULL, close REAL NOT NULL,
      volume REAL NOT NULL, raw TEXT NOT NULL, reason TEXT NOT NULL,
      PRIMARY KEY(source,symbol,tf,open_ms));
    CREATE INDEX IF NOT EXISTS idx_stage2_bars_lookup
      ON stage2_bars(source,symbol,tf,open_ms);
    """)
    conn.commit()


def download_series(session: requests.Session, conn: sqlite3.Connection, *, symbol: str, tf: str,
                    start_ms: int, end_ms: int, base_url: str, timeout: float,
                    max_retries: int, request_interval: float, resume: bool,
                    onboard_ms: int = 0) -> None:
    interval = INTERVAL_MS[tf]
    source = f"futures_{tf}"
    series = f"{source}|{symbol}"
    series_start_ms, series_end_ms = effective_series_bounds(
        start_ms, end_ms, interval, now_ms=int(time.time() * 1000), onboard_ms=onboard_ms,
    )
    if series_end_ms <= series_start_ms:
        stamp = dt.datetime.now(dt.timezone.utc).isoformat()
        conn.execute("INSERT INTO stage2_quality VALUES(?,?,?,?,?,?,?,?,?,?) ON CONFLICT(series) DO UPDATE SET "
                     "requested_start_ms=excluded.requested_start_ms,requested_end_ms=excluded.requested_end_ms,actual_start_ms=excluded.actual_start_ms,actual_end_ms=excluded.actual_end_ms,rows=excluded.rows,expected_rows=excluded.expected_rows,complete=excluded.complete,status=excluded.status,detail=excluded.detail",
                     (series,series_start_ms,series_end_ms,None,None,0,0,1,"NO_CLOSED_BARS_IN_RANGE","Contract not yet listed or no closed bars in requested interval"))
        conn.commit()
        return
    if series_start_ms % interval or series_end_ms % interval:
        raise ValueError("Research candle bounds must align to the requested interval")
    # Verify existing cache rows before trusting a checkpoint from an older
    # run. Preserve invalid source evidence outside the canonical bars table.
    def valid_bar(opened, closed, op, hi, lo, cl, volume):
        return (type(opened) is int and type(closed) is int
                and series_start_ms <= opened < series_end_ms
                and opened % interval == 0 and closed == opened + interval - 1
                and all(type(x) in (int,float) and math.isfinite(x) for x in (op,hi,lo,cl,volume))
                and min(op,hi,lo,cl) > 0 and volume >= 0
                and hi >= max(op,lo,cl) and lo <= min(op,hi,cl))

    existing = conn.execute(
        "SELECT * FROM stage2_bars WHERE source=? AND symbol=? AND tf=? AND open_ms>=? AND open_ms<? ORDER BY open_ms",
        (source,symbol,tf,series_start_ms,series_end_ms)).fetchall()
    known = set()
    for r in existing:
        if valid_bar(*r[3:10]):
            known.add(r[3])
        else:
            conn.execute("INSERT OR REPLACE INTO stage2_invalid_bars VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                         (*r,"Invalid cached candle geometry/grid/volume"))
            conn.execute("DELETE FROM stage2_bars WHERE source=? AND symbol=? AND tf=? AND open_ms=?",
                         (source,symbol,tf,r[3]))
    conn.commit()

    def first_gap(start):
        while start < series_end_ms and start in known:
            start += interval
        return start

    cursor = first_gap(series_start_ms) if resume else series_start_ms
    pages = 0
    while cursor < series_end_ms:
        payload = fetch_json(
            session, f"{base_url.rstrip('/')}/fapi/v1/klines",
            params={"symbol": symbol, "interval": tf, "startTime": cursor,
                    "endTime": series_end_ms - 1, "limit": 1500},
            timeout=timeout, max_retries=max_retries, request_interval=request_interval,
        )
        if not isinstance(payload,list):
            raise RuntimeError(f"Unexpected kline response for {series}")
        now_ms = int(time.time() * 1000)
        by_open = {}
        duplicate = set()
        rejected = 0
        for r in payload:
            if not isinstance(r,list) or len(r)<7:
                rejected += 1
                continue
            try:
                opened,closed = int(r[0]),int(r[6])
                if isinstance(r[0],bool) or isinstance(r[6],bool) or float(r[0]) != opened or float(r[6]) != closed:
                    raise ValueError("Non-integer candle timestamp")
                op, hi, lo, cl, vol = map(float,(r[1],r[2],r[3],r[4],r[5]))
                if opened < cursor or closed >= now_ms or not valid_bar(opened,closed,op,hi,lo,cl,vol):
                    raise ValueError("Invalid closed candle")
                if opened in by_open or opened in duplicate:
                    by_open.pop(opened,None)
                    duplicate.add(opened)
                    rejected += 1
                    continue
                by_open[opened]=(source,symbol,tf,opened,closed,op,hi,lo,cl,vol,json.dumps(r,separators=(",",":")))
            except (TypeError,ValueError,OverflowError):
                rejected += 1
        rows = [by_open[t] for t in sorted(by_open)]
        conn.executemany("INSERT OR REPLACE INTO stage2_bars VALUES(?,?,?,?,?,?,?,?,?,?,?)", rows)
        known.update(by_open)
        # Ordinary resume always starts at the first missing grid slot,
        # never after the newest observed timestamp. Stop this call when
        # the source returns a hole rather than spin indefinitely.
        if resume:
            next_cursor = first_gap(cursor)
        else:
            # --no-resume still refetches complete cached pages, rather than
            # jumping directly to the end based on pre-existing cache rows.
            page_cursor = cursor
            while page_cursor in by_open:
                page_cursor += interval
            next_cursor = page_cursor
        checkpoint = first_gap(series_start_ms)
        stamp = dt.datetime.now(dt.timezone.utc).isoformat()
        conn.execute("INSERT INTO stage2_checkpoint(series,next_ms,requested_start_ms,updated_utc) VALUES(?,?,?,?) "
                     "ON CONFLICT(series) DO UPDATE SET next_ms=excluded.next_ms,requested_start_ms=excluded.requested_start_ms,updated_utc=excluded.updated_utc",
                     (series,checkpoint,series_start_ms,stamp))
        # A hole inside the returned page requires a later retry; contiguous
        # short pages may continue while progress is possible.
        last = max(by_open,default=cursor-interval)
        gap_detected = next_cursor <= last or next_cursor <= cursor
        status = "EMPTY" if not payload else "INCOMPLETE" if gap_detected or rejected else "OK"
        conn.execute("INSERT INTO stage2_pages(series,start_ms,end_ms,rows,status,detail,created_utc) VALUES(?,?,?,?,?,?,?)",
                     (series,cursor,min(series_end_ms,max(cursor,last+interval)),len(rows),status,
                      f"rejected={rejected}; first_missing={checkpoint}" if status!="OK" else "",stamp))
        conn.commit()
        pages += 1
        if gap_detected:
            break
        cursor = next_cursor
    # Recompute rather than trust the latest network page; all expected
    # aligned open timestamps must exist and have exact closing timestamps.
    count = len(known)
    first, last = (min(known),max(known)) if known else (None,None)
    expected = (series_end_ms-series_start_ms)//interval
    complete = int(count==expected and first_gap(series_start_ms)==series_end_ms)
    detail = "" if complete else f"expected={expected}; stored={count}; missing_or_unlisted={expected-count}; first_missing={first_gap(series_start_ms)}"
    conn.execute("INSERT INTO stage2_quality VALUES(?,?,?,?,?,?,?,?,?,?) ON CONFLICT(series) DO UPDATE SET "
                 "requested_start_ms=excluded.requested_start_ms,requested_end_ms=excluded.requested_end_ms,actual_start_ms=excluded.actual_start_ms,actual_end_ms=excluded.actual_end_ms,rows=excluded.rows,expected_rows=excluded.expected_rows,complete=excluded.complete,status=excluded.status,detail=excluded.detail",
                 (series,series_start_ms,series_end_ms,first,last,count,expected,complete,"COMPLETE" if complete else "INCOMPLETE",detail))
    conn.commit()
    LOG.info("%s: %d rows (%d expected), pages=%d", series, count, expected, pages)


def main() -> int:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    start_ms = utc_ms(args.start_date)
    end_ms = utc_ms(args.end_date) + 86_400_000
    if end_ms <= start_ms:
        raise SystemExit("end-date must not precede start-date")
    timeframes = [x.strip() for x in args.timeframes.split(",") if x.strip()]
    if args.include_1m and "1m" not in timeframes:
        timeframes.append("1m")
    if not timeframes or any(x not in INTERVAL_MS for x in timeframes):
        raise SystemExit(f"Unsupported timeframes: {timeframes}")
    raw_symbols = discover_symbols(args.data_dir, start_ms, end_ms)
    if not raw_symbols:
        raise SystemExit(f"No symbols found in {args.data_dir}")
    session = requests.Session()
    session.headers.update({"User-Agent":"research-candle-fetch/1.0","Accept":"application/json"})
    exchange = fetch_json(session, f"{args.base_url.rstrip('/')}/fapi/v1/exchangeInfo", params=None,
                          timeout=args.timeout,max_retries=args.max_retries,request_interval=args.request_interval)
    direct, aliases = exchange_symbol_map(exchange)
    onboard_dates = exchange_onboard_dates(exchange)
    resolved: dict[str,str] = {}
    unresolved=[]
    for raw in raw_symbols:
        sym=resolve_symbol(raw,direct,aliases)
        if sym: resolved[raw]=sym
        else: unresolved.append(raw)
    unique_symbols=sorted(set(resolved.values()))
    LOG.info("Discovered %d raw symbols -> %d current USDT perpetuals; unresolved=%d",len(raw_symbols),len(unique_symbols),len(unresolved))
    if unresolved: LOG.warning("Unresolved symbols (possibly delisted/non-USDT): %s",", ".join(unresolved))
    for raw,sym in resolved.items():
        if raw != sym: LOG.info("Alias %s -> %s",raw,sym)
    if args.dry_run:
        print(json.dumps({"raw_symbols":raw_symbols,"resolved":resolved,"unresolved":unresolved,"timeframes":timeframes,
                          "start_ms":start_ms,"end_ms_exclusive":end_ms},indent=2))
        return 0
    args.db.parent.mkdir(parents=True,exist_ok=True)
    conn=sqlite3.connect(args.db)
    try:
        init_db(conn)
        for symbol in unique_symbols:
            for tf in timeframes:
                download_series(session,conn,symbol=symbol,tf=tf,start_ms=start_ms,end_ms=end_ms,
                                base_url=args.base_url,timeout=args.timeout,max_retries=args.max_retries,
                                request_interval=args.request_interval,resume=not args.no_resume,
                                onboard_ms=onboard_dates.get(symbol, 0))
        summary=conn.execute("SELECT status,COUNT(*) FROM stage2_quality GROUP BY status").fetchall()
        print("Quality summary:",summary)
        incomplete=conn.execute("SELECT series,detail FROM stage2_quality WHERE status!='COMPLETE'").fetchall()
        if incomplete:
            print("INCOMPLETE SERIES:")
            for row in incomplete: print(row[0],row[1])
            return 2
    finally:
        conn.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
