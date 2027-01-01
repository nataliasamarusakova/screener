from __future__ import annotations

import logging
import math
import re
import time
import random
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable
from urllib.parse import parse_qs, urlencode, urljoin, urlparse, urlunparse

from bs4 import BeautifulSoup

from .models import MarketRow

log = logging.getLogger(__name__)


class CoinalyzeError(RuntimeError):
    pass


class IncompleteUniverseError(CoinalyzeError):
    """A page/pagination failure means the universe is incomplete; do not analyze it."""


class RetryableCoinalyzeError(CoinalyzeError):
    """A temporary navigation/table-readiness failure that may succeed on retry."""


class CoinalyzeTimeoutError(CoinalyzeError):
    """The table navigation timed out after bounded retries."""


@dataclass(slots=True)
class ScrapeResult:
    rows: list[MarketRow]
    fetched_at: datetime
    contract_type: str
    pages_loaded: int
    headers_found: list[str]
    missing_columns: list[str]
    source_url: str
    missing_required_columns: list[str] = field(default_factory=list)
    sample_started_at: datetime | None = None


def parse_number(value: Any) -> float | None:
    """Parse compact numeric values with conservative decimal/thousands handling."""
    if value is None:
        return None
    text = str(value).strip().replace("\u2212", "-").replace("−", "-")
    if not text or text.lower() in {"n/a", "na", "nan", "none", "null", "-", "—", "–", "−"}:
        return None
    text = text.replace("$", "").replace("€", "").replace("£", "").replace("%", "")
    text = re.sub(r"(?i)\s*(?:USD|USDT|USDC)\s*$", "", text)
    text = re.sub(r"\s+", "", text)

    # Extract the compact suffix before interpreting punctuation. Otherwise
    # values such as 1,234M are mistaken for decimal 1.234M (a 1,000x error).
    multiplier = 1.0
    suffix = text[-1:].upper()
    if suffix in {"K", "M", "B", "T"}:
        multiplier = {"K": 1e3, "M": 1e6, "B": 1e9, "T": 1e12}[suffix]
        text = text[:-1]
    if not text:
        return None

    # Infer decimal punctuation only when separators provide enough evidence.
    if "." in text and "," in text:
        if text.rfind(",") > text.rfind("."):
            text = text.replace(".", "").replace(",", ".")
        else:
            text = text.replace(",", "")
    elif "," in text:
        # A comma followed by exactly three digits is conventionally a thousands
        # separator; other group lengths are treated as a decimal separator.
        if not re.fullmatch(r"[+-]?\d{1,3}(?:,\d{3})+", text):
            text = text.replace(",", ".")
        else:
            text = text.replace(",", "")

    try:
        number = float(text) * multiplier
    except ValueError:
        return None
    return number if math.isfinite(number) else None


def normalize_header(value: str) -> str:
    value = str(value or "").strip().lower().replace("\xa0", " ").replace("&", "and")
    value = value.replace("\u2212", "-")
    value = re.sub(r"[^a-z0-9%/]+", " ", value)
    return re.sub(r"\s+", " ", value).strip()


def _header_text(th: Any) -> str:
    for selector in ("span[title]", "[title]"):
        elem = th.select_one(selector)
        if elem and elem.get("title"):
            return str(elem.get("title")).strip()
    for attr in ("aria-label", "data-title", "data-label"):
        if th.get(attr):
            return str(th.get(attr)).strip()
    return th.get_text(" ", strip=True)


ALIASES: dict[str, set[str]] = {
    "coin": {"coin", "asset"},
    "price": {"price"},
    "chg24_pct": {"chg 24h", "price change % 24h", "price change 24h", "change 24h"},
    "market_cap_usd": {"mkt cap", "market cap", "market capitalization", "market capitalisation"},
    "fdv_usd": {"fdv", "fully diluted valuation"},
    "volume24_usd": {"vol 24h", "volume 24h", "24h volume"},
    "oi_usd": {"open interest", "oi"},
    "oi_chg24_pct": {"oi chg 24h %", "oi change 24h %", "open interest change % 24h", "open interest change 24h %"},
    "oi_chg24_usd": {"oi chg 24h usd", "oi change 24h usd", "open interest change 24h usd"},
    "oi_chg4h_pct": {"oi chg 4h %", "oi change 4h %", "open interest change % 4h", "open interest change 4h %"},
    "oi_chg4h_usd": {"oi chg 4h usd", "oi change 4h usd", "open interest change 4h usd"},
    "oi_share_pct": {"oi share", "open interest share"},
    "oi_vol_ratio": {"oi / vol24h", "oi / volume 24h", "open interest / volume 24h", "open interest / volume24h"},
    "oi_mktcap_ratio": {"oi / mktcap", "oi / market cap", "open interest / market capitalization", "open interest / market capitalisation"},
    "vol_mktcap_ratio": {
        "vol24h / mktcap", "volume 24h / market cap", "volume 24h / market capitalization",
        "volume 24h / market capitalisation", "vol 24h / mktcap",
    },
    "fr_avg_pct": {"fr avg", "funding rate average"},
    "pfr_avg_pct": {"pfr avg", "predicted funding rate average"},
    "fr_oiw_pct": {"fr avg oi w", "fr avg oi weighted", "funding rate average oi weighted", "funding rate average oi w"},
    "pfr_oiw_pct": {"pfr avg oi w", "pfr avg oi weighted", "predicted funding rate average oi weighted", "predicted funding rate average oi w"},
    "liq_total24_usd": {"liqs 24h", "liquidations 24h", "liq 24h"},
    "liq_short24_usd": {"short liqs 24h", "short liquidations 24h", "short liqs"},
    "liq_long24_usd": {"long liqs 24h", "long liquidations 24h", "long liqs"},
    "liq_vol_ratio": {"liqs 24h / vol 24h", "liquidations 24h / volume 24h", "liqs / volume 24h"},
    "liq_oi_ratio": {"liqs 24h / oi", "liquidations 24h / open interest", "liqs / oi"},
    "ls_ratio_1h": {"l/s ratio 1h", "long short ratio 1h", "long/short accounts ratio 1h"},
    "long_accounts_1h_pct": {"long 1h", "long accounts 1h", "long accounts % 1h"},
    "short_accounts_1h_pct": {"short 1h", "short accounts 1h", "short accounts % 1h"},
    "ls_ratio_1d": {"l/s ratio 1d", "long short ratio 1d", "long/short accounts ratio 1d"},
    "long_accounts_1d_pct": {"long 1d", "long accounts 1d", "long accounts % 1d"},
    "short_accounts_1d_pct": {"short 1d", "short accounts 1d", "short accounts % 1d"},
    "futures_imbalance_4h": {"futures imbalance 4h", "future imbalance 4h", "futures imbalance"},
    "spot_imbalance_4h": {"spot imbalance 4h", "spot imbalance"},
    "btc_corr7d": {"btc correlation 7 days", "btc corr 7d", "btc correlation 7d"},
}

REQUIRED_FOR_P1 = {
    "price", "chg24_pct", "market_cap_usd", "volume24_usd", "oi_usd",
    "oi_chg24_pct", "oi_chg24_usd", "oi_chg4h_pct", "oi_chg4h_usd",
    "oi_vol_ratio", "oi_mktcap_ratio", "vol_mktcap_ratio",
    "fr_avg_pct", "fr_oiw_pct", "pfr_oiw_pct", "liq_total24_usd",
    "liq_long24_usd", "liq_short24_usd", "ls_ratio_1d",
    "futures_imbalance_4h", "spot_imbalance_4h",
}


def _find_market_table(soup: BeautifulSoup) -> Any:
    """Select the table that owns market rows instead of mixing page-wide tables."""
    for table in soup.find_all("table"):
        if table.select_one("tbody tr[data-coin], tbody tr[data-symbol]") and table.select("thead tr th"):
            return table
    raise CoinalyzeError("Не найдена таблица Coinalyze с data-coin/data-symbol и заголовками.")


def _build_header_map(table: Any) -> tuple[dict[str, int], list[str], list[int], list[int]]:
    header_rows = table.select("thead tr")
    if not header_rows:
        raise CoinalyzeError("Не найдена строка заголовков thead/th.")
    # Grouped headers may add one or more short rows. Map the row with the
    # greatest number of direct header cells (the actual column-label row).
    header_row = max(header_rows, key=lambda row: len(row.find_all("th", recursive=False)))
    ths = header_row.find_all("th", recursive=False)
    if not ths:
        raise CoinalyzeError("Не найдена строка заголовков thead/th.")
    if any(str(th.get("colspan", "1")) != "1" or str(th.get("rowspan", "1")) != "1" for th in ths):
        raise CoinalyzeError("Ambiguous Coinalyze label-row spans; refusing positional parsing")
    headers = [_header_text(th) for th in ths]
    normalized = [normalize_header(x) for x in headers]
    index: dict[str, int] = {}

    for field, aliases in ALIASES.items():
        norm_aliases = {normalize_header(a) for a in aliases}
        hits = [i for i, header in enumerate(normalized) if header in norm_aliases]
        if len(hits) == 1:
            index[field] = hits[0]
        elif len(hits) > 1:
            log.warning("Duplicate Coinalyze column for %s at %s; row-level disambiguation used", field, hits)

    # Coinalyze sometimes renders the same visible label twice (OI Chg 24H),
    # with the unit only visible in the cell. Keep both positions and inspect each row.
    oi24_ambiguous = [i for i, h in enumerate(normalized) if h in {"oi chg 24h", "open interest change 24h"}]
    oi4h_ambiguous = [i for i, h in enumerate(normalized) if h in {"oi chg 4h", "open interest change 4h"}]
    if len(oi24_ambiguous) >= 2:
        index.pop("oi_chg24_pct", None)
        index.pop("oi_chg24_usd", None)
    if len(oi4h_ambiguous) >= 2:
        index.pop("oi_chg4h_pct", None)
        index.pop("oi_chg4h_usd", None)

    available = set(index)
    if len(oi24_ambiguous) >= 2:
        available.update({"oi_chg24_pct", "oi_chg24_usd"})
    if len(oi4h_ambiguous) >= 2:
        available.update({"oi_chg4h_pct", "oi_chg4h_usd"})
    return index, headers, oi24_ambiguous, oi4h_ambiguous


def _cell_text(cells: list[Any], idx: int | None) -> str | None:
    if idx is None or idx < 0 or idx >= len(cells):
        return None
    return cells[idx].get_text(" ", strip=True)


def _value(cells: list[Any], index: dict[str, int], field: str) -> float | None:
    return parse_number(_cell_text(cells, index.get(field)))


def _validated_market_value(
    cells: list[Any], index: dict[str, int], field: str,
    *, minimum: float | None = None, maximum: float | None = None,
    invalid_fields: list[str], symbol: str,
) -> float | None:
    """Return a market value only when it is inside its domain-specific range."""
    value = _value(cells, index, field)
    if value is None:
        return None
    if (minimum is not None and value < minimum) or (maximum is not None and value > maximum):
        invalid_fields.append(field)
        log.warning(
            "%s: ignoring out-of-range Coinalyze field %s=%s (expected %s..%s)",
            symbol, field, value,
            minimum if minimum is not None else "-inf",
            maximum if maximum is not None else "+inf",
        )
        return None
    return value


def _oi_value_unit(raw: str) -> str | None:
    if "%" in raw:
        return "pct"
    if "$" in raw or re.search(r"[KMBT]\s*$", raw, re.IGNORECASE) or re.search(r"\bUSD\b", raw, re.IGNORECASE):
        return "usd"
    return None


def _is_safe_coinalyze_symbol(symbol: str) -> bool:
    """Accept Unicode asset tickers while protecting delimiter-based event keys.

    Coinalyze can expose non-Latin coin identifiers (for example 牛来).
    Symbols remain restricted to letters/numbers plus the separators already
    supported by the parser; whitespace, control characters and `|` are rejected.
    """
    return (
        bool(symbol)
        and len(symbol) <= 64
        and symbol[0].isalnum()
        and all(char.isalnum() or char in "._/-" for char in symbol)
    )


def _disambiguate_oi(
    cells: list[Any], indices: list[int], *, ambiguous_units: set[str] | None = None,
) -> tuple[float | None, float | None]:
    # The duplicate visible headers do not establish which cell has which unit.
    # Require exactly one independently identifiable cell per unit; never
    # resolve two percent (or two USD) columns by position or last value.
    values: dict[str, list[float | None]] = {"pct": [], "usd": []}
    for idx in indices:
        raw = _cell_text(cells, idx) or ""
        parsed = parse_number(raw)
        unit = _oi_value_unit(raw)
        if unit is not None:
            values[unit].append(parsed)
        elif parsed is not None:
            log.warning("Ambiguous Coinalyze OI change value %r: missing %%, currency, or compact USD suffix", raw)
    for unit, found in values.items():
        if len(found) > 1:
            if ambiguous_units is not None:
                ambiguous_units.add(unit)
            log.warning("Duplicate same-unit Coinalyze OI change cells (%s); keeping value unknown", unit)
    return (values["pct"][0] if len(values["pct"]) == 1 else None,
            values["usd"][0] if len(values["usd"]) == 1 else None)


def parse_table(html: str) -> tuple[list[MarketRow], list[str], list[str], list[str]]:
    soup = BeautifulSoup(html, "lxml")
    table = _find_market_table(soup)
    trs = table.select("tbody > tr")
    if not trs:
        raise CoinalyzeError("Таблица Coinalyze не содержит tbody/tr.")
    index, headers, oi24_ambiguous, oi4h_ambiguous = _build_header_map(table)
    available = set(index)
    # Duplicate generic labels contain both units. A single generic label can
    # identify at most one field, and only when its cell values carry a unit.
    for indices, pct_field, usd_field in (
        (oi24_ambiguous, "oi_chg24_pct", "oi_chg24_usd"),
        (oi4h_ambiguous, "oi_chg4h_pct", "oi_chg4h_usd"),
    ):
        if len(indices) >= 2:
            # This is header/schema presence, not numeric cell availability.
            # A whole page of missing USD values must not look like a changed
            # schema; per-row disambiguation below keeps those values unknown.
            available.update({pct_field, usd_field})
        elif len(indices) == 1:
            units = {
                unit
                for tr in trs
                if (cells := tr.find_all(["th", "td"], recursive=False))
                and (raw := (_cell_text(cells, indices[0]) or ""))
                and (unit := _oi_value_unit(raw)) is not None
            }
            if len(units) == 1:
                available.add(pct_field if next(iter(units)) == "pct" else usd_field)
    missing_columns = sorted(set(ALIASES) - available)
    missing_required = sorted(REQUIRED_FOR_P1 - available)

    out: list[MarketRow] = []
    seen_symbols: set[str] = set()
    for row_idx, tr in enumerate(trs, start=1):
        symbol = str(tr.get("data-coin") or tr.get("data-symbol") or "").strip().upper()
        # Row headers are legitimate table cells. Dropping a leading <th
        # scope="row"> shifts every subsequent value against the header map.
        # Preserve DOM column order and parse both cell types consistently.
        cells = tr.find_all(["th", "td"], recursive=False)
        if not symbol or not cells:
            raise CoinalyzeError(f"Invalid Coinalyze row {row_idx}: missing symbol or cells; refusing partial universe")
        if len(cells) != len(headers) or any(
            str(cell.get("colspan", "1")) != "1" or str(cell.get("rowspan", "1")) != "1" for cell in cells
        ):
            raise CoinalyzeError(f"Ambiguous Coinalyze row {row_idx}: {len(cells)} cells for {len(headers)} headers; refusing shifted values")
        if not _is_safe_coinalyze_symbol(symbol):
            raise CoinalyzeError(
                f"Invalid Coinalyze symbol {symbol!r} on row {row_idx}; refusing unsafe event identity"
            )
        if symbol in seen_symbols:
            raise CoinalyzeError(f"Duplicate Coinalyze symbol {symbol} on the same page; refusing ambiguous universe")
        seen_symbols.add(symbol)
        name = symbol
        coin_cell_index = index.get("coin")
        if coin_cell_index is not None and coin_cell_index < len(cells):
            coin_cell = cells[coin_cell_index]
            spans = coin_cell.find_all("span")
            name = spans[0].get_text(strip=True) if spans else (coin_cell.get_text(" ", strip=True) or symbol)
        oi24_conflicts: set[str] = set()
        oi4h_conflicts: set[str] = set()
        oi24_pct, oi24_usd = _disambiguate_oi(cells, oi24_ambiguous, ambiguous_units=oi24_conflicts)
        oi4h_pct, oi4h_usd = _disambiguate_oi(cells, oi4h_ambiguous, ambiguous_units=oi4h_conflicts)

        def resolve_unit(value, field, unit, conflicts):
            explicit = _value(cells, index, field)
            if unit in conflicts:
                return None
            if value is not None and explicit is not None:
                if value != explicit:
                    conflicts.add(unit)
                    log.warning("Conflicting generic and explicit Coinalyze %s cells; keeping value unknown", field)
                    return None
                return value
            return value if value is not None else explicit

        oi24_pct = resolve_unit(oi24_pct, "oi_chg24_pct", "pct", oi24_conflicts)
        oi24_usd = resolve_unit(oi24_usd, "oi_chg24_usd", "usd", oi24_conflicts)
        oi4h_pct = resolve_unit(oi4h_pct, "oi_chg4h_pct", "pct", oi4h_conflicts)
        oi4h_usd = resolve_unit(oi4h_usd, "oi_chg4h_usd", "usd", oi4h_conflicts)

        price_raw = _cell_text(cells, index.get("price"))
        parsed_price = _value(cells, index, "price")
        price_unavailable = parsed_price is not None and parsed_price <= 0
        invalid_market_fields: list[str] = [
            f"oi_chg{horizon}_{unit}" for horizon, conflicts in (("24", oi24_conflicts), ("4h", oi4h_conflicts))
            for unit in sorted(conflicts)
        ]
        row = MarketRow(
            symbol=symbol,
            source_symbol=symbol,
            name=name,
            price=None if price_unavailable else parsed_price,
            chg24_pct=_value(cells, index, "chg24_pct"),
            market_cap_usd=_validated_market_value(
                cells, index, "market_cap_usd", minimum=0.0,
                invalid_fields=invalid_market_fields, symbol=symbol,
            ),
            fdv_usd=_validated_market_value(
                cells, index, "fdv_usd", minimum=0.0,
                invalid_fields=invalid_market_fields, symbol=symbol,
            ),
            volume24_usd=_validated_market_value(
                cells, index, "volume24_usd", minimum=0.0,
                invalid_fields=invalid_market_fields, symbol=symbol,
            ),
            oi_usd=_value(cells, index, "oi_usd"),
            oi_chg24_pct=oi24_pct,
            oi_chg24_usd=oi24_usd,
            oi_chg4h_pct=oi4h_pct,
            oi_chg4h_usd=oi4h_usd,
            oi_share_pct=_validated_market_value(cells, index, "oi_share_pct", minimum=0.0, invalid_fields=invalid_market_fields, symbol=symbol),
            oi_vol_ratio=_validated_market_value(cells, index, "oi_vol_ratio", minimum=0.0, invalid_fields=invalid_market_fields, symbol=symbol),
            oi_mktcap_ratio=_validated_market_value(cells, index, "oi_mktcap_ratio", minimum=0.0, invalid_fields=invalid_market_fields, symbol=symbol),
            vol_mktcap_ratio=_validated_market_value(cells, index, "vol_mktcap_ratio", minimum=0.0, invalid_fields=invalid_market_fields, symbol=symbol),
            fr_avg_pct=_value(cells, index, "fr_avg_pct"),
            pfr_avg_pct=_value(cells, index, "pfr_avg_pct"),
            fr_oiw_pct=_value(cells, index, "fr_oiw_pct"),
            pfr_oiw_pct=_value(cells, index, "pfr_oiw_pct"),
            liq_total24_usd=_validated_market_value(
                cells, index, "liq_total24_usd", minimum=0.0,
                invalid_fields=invalid_market_fields, symbol=symbol,
            ),
            liq_short24_usd=_validated_market_value(
                cells, index, "liq_short24_usd", minimum=0.0,
                invalid_fields=invalid_market_fields, symbol=symbol,
            ),
            liq_long24_usd=_validated_market_value(
                cells, index, "liq_long24_usd", minimum=0.0,
                invalid_fields=invalid_market_fields, symbol=symbol,
            ),
            liq_vol_ratio=_validated_market_value(cells, index, "liq_vol_ratio", minimum=0.0, invalid_fields=invalid_market_fields, symbol=symbol),
            liq_oi_ratio=_validated_market_value(cells, index, "liq_oi_ratio", minimum=0.0, invalid_fields=invalid_market_fields, symbol=symbol),
            ls_ratio_1h=_validated_market_value(
                cells, index, "ls_ratio_1h", minimum=0.0,
                invalid_fields=invalid_market_fields, symbol=symbol,
            ),
            long_accounts_1h_pct=_validated_market_value(cells, index, "long_accounts_1h_pct", minimum=0.0, maximum=100.0, invalid_fields=invalid_market_fields, symbol=symbol),
            short_accounts_1h_pct=_validated_market_value(cells, index, "short_accounts_1h_pct", minimum=0.0, maximum=100.0, invalid_fields=invalid_market_fields, symbol=symbol),
            ls_ratio_1d=_validated_market_value(
                cells, index, "ls_ratio_1d", minimum=0.0,
                invalid_fields=invalid_market_fields, symbol=symbol,
            ),
            long_accounts_1d_pct=_validated_market_value(cells, index, "long_accounts_1d_pct", minimum=0.0, maximum=100.0, invalid_fields=invalid_market_fields, symbol=symbol),
            short_accounts_1d_pct=_validated_market_value(cells, index, "short_accounts_1d_pct", minimum=0.0, maximum=100.0, invalid_fields=invalid_market_fields, symbol=symbol),
            futures_imbalance_4h=_validated_market_value(
                cells, index, "futures_imbalance_4h", minimum=-100.0, maximum=100.0,
                invalid_fields=invalid_market_fields, symbol=symbol,
            ),
            spot_imbalance_4h=_validated_market_value(
                cells, index, "spot_imbalance_4h", minimum=-100.0, maximum=100.0,
                invalid_fields=invalid_market_fields, symbol=symbol,
            ),
            btc_corr7d=_validated_market_value(
                cells, index, "btc_corr7d", minimum=-1.0, maximum=1.0,
                invalid_fields=invalid_market_fields, symbol=symbol,
            ),
            raw={
                "row_number": row_idx,
                "price_raw": price_raw,
                "price_rounded_or_invalid_zero": price_unavailable,
                "invalid_market_fields": invalid_market_fields,
                "flow_cells": {
                    field: ("MISSING_COLUMN" if field not in index else
                            "MISSING_CELL" if index[field] >= len(cells) else
                            "EMPTY_OR_NA" if not (_cell_text(cells, index[field]) or "").strip()
                             or (_cell_text(cells, index[field]) or "").strip().lower() in
                                 {"n/a", "na", "nan", "none", "null", "-", "—", "–", "−"}
                            else "UNPARSEABLE" if _value(cells, index, field) is None
                            else "OUT_OF_RANGE" if field in invalid_market_fields
                            else "AVAILABLE")
                    for field in ("futures_imbalance_4h", "spot_imbalance_4h")
                },
            },
        )
        for field in ("chg24_pct", "oi_chg24_pct", "oi_chg4h_pct"):
            value = getattr(row, field)
            if value is not None and value < -100:
                invalid_market_fields.append(field)
                setattr(row, field, None)
        # Hard data integrity checks: malformed values do not silently enter ranks.
        if price_unavailable:
            log.warning("%s: displayed price is non-positive/rounded; keep row with unknown numeric price", symbol)
        if row.oi_usd is not None and row.oi_usd < 0:
            raise CoinalyzeError(f"Invalid negative OI for {symbol}; refusing partial universe")
        out.append(row)
    if not out:
        raise CoinalyzeError("В Coinalyze не удалось разобрать ни одной валидной строки.")
    return out, headers, missing_columns, missing_required


def detect_contract_type(html: str, url: str) -> str:
    """Identify the selected contract tab, preferring an explicit URL query value."""
    soup = BeautifulSoup(html, "lxml")
    heading_text = " ".join(
        elem.get_text(" ", strip=True).lower() for elem in soup.select("h1, h2, h3")
    )
    body_text = soup.get_text(" ", strip=True).lower()

    def contract_from_text(text):
        all_contracts = "all contracts" in text
        perpetual = "perpetual contracts" in text
        if all_contracts == perpetual:
            return None
        return "ALL_CONTRACTS" if all_contracts else "PERPETUAL"

    # Explicit selected controls and an exclusive page heading are independent
    # evidence. Contradictory DOM cannot be repaired by the requested URL.
    selected_controls = {
        label for elem in soup.select(".active, .selected, [aria-selected='true'], [aria-pressed='true']")
        if (label := contract_from_text(elem.get_text(" ", strip=True).lower())) is not None
    }
    active_contract = next(iter(selected_controls)) if len(selected_controls) == 1 else None
    heading_contract = contract_from_text(heading_text)
    if len(selected_controls) > 1 or (active_contract and heading_contract and active_contract != heading_contract):
        raise IncompleteUniverseError("Coinalyze contract selection conflicts with the rendered heading; refusing mixed contract view")
    if active_contract or heading_contract:
        return active_contract or heading_contract

    selected_type = parse_qs(urlparse(url).query).get("contract_type", [""])[0].strip().lower()
    if selected_type in {"perpetual", "perpetuals", "perp"}:
        return "PERPETUAL"
    if selected_type in {"all", "all_contracts", "all-contracts"}:
        return "ALL_CONTRACTS"
    if "all contracts" not in body_text and "perpetual contracts" in body_text:
        return "PERPETUAL"
    if "perpetual contracts" not in body_text and "all contracts" in body_text:
        return "ALL_CONTRACTS"
    return "UNKNOWN"


def build_session_cookies(p_sid: str, chat_sid: str) -> list[dict[str, Any]]:
    """Build the exact cookie set used by divergence-main without exposing values."""
    if not p_sid or not chat_sid:
        raise CoinalyzeError(
            "Обе cookies Coinalyze обязательны: задайте GitHub Secrets "
            "COINALYZE_P_SID и COINALYZE_CHAT_SID."
        )
    return [
        {"name": "p_sid", "value": p_sid, "domain": "coinalyze.net", "path": "/", "secure": True},
        {"name": "chat_sid", "value": chat_sid, "domain": "coinalyze.net", "path": "/", "secure": True},
        {"name": "cookies_accepted", "value": "1", "domain": "coinalyze.net", "path": "/", "secure": True},
    ]


def _apply_stealth(context: Any) -> None:
    try:
        from playwright_stealth import Stealth
    except ImportError as exc:
        raise CoinalyzeError(
            "playwright-stealth не установлен. Проверь шаг установки зависимостей в GitHub Actions."
        ) from exc
    try:
        Stealth().apply_stealth_sync(context)
    except AttributeError as exc:
        raise CoinalyzeError(
            "Неподдерживаемый API playwright-stealth: требуется версия 2.x "
            "с apply_stealth_sync(BrowserContext)."
        ) from exc


def _is_retryable_browser_exception(exc: Exception) -> bool:
    """Only retry timeout/navigation failures emitted by the browser boundary."""
    return isinstance(exc, TimeoutError) or type(exc).__module__.startswith("playwright.")


def _is_timeout_exception(exc: Exception) -> bool:
    """Recognize direct or wrapped built-in/Playwright timeout exceptions."""
    current: BaseException | None = exc
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, TimeoutError) or type(current).__name__ == "TimeoutError":
            return True
        current = current.__cause__ or current.__context__
    return False


def _probe_coinalyze_root(*, timeout_seconds: float = 10.0) -> dict[str, Any]:
    """Make one credential-free root probe; return only safe status/type/timing metadata."""
    started = time.monotonic()
    status_code: int | None = None
    error_type: str | None = None
    request = urllib.request.Request(
        "https://coinalyze.net/",
        headers={"User-Agent": "Mozilla/5.0"},
        method="GET",
    )
    try:
        # A fresh default opener has no CookieJar/CookieProcessor, so this
        # diagnostic request cannot inherit the scraper's authenticated session.
        opener = urllib.request.build_opener()
        with opener.open(request, timeout=timeout_seconds) as response:
            raw_status = getattr(response, "status", None)
            if raw_status is None:
                raw_status = response.getcode()
            status_code = int(raw_status)
            # Do not read the body; this is only a reachability probe.
    except urllib.error.HTTPError as exc:
        status_code = int(exc.code)
        try:
            exc.close()
        except Exception:
            pass
    except Exception as exc:
        error_type = type(exc).__name__
    elapsed_ms = int((time.monotonic() - started) * 1000)
    result = {"status_code": status_code, "error_type": error_type, "elapsed_ms": elapsed_ms}
    log.warning(
        "Coinalyze root diagnostic probe status_code=%s error_type=%s elapsed_ms=%d",
        status_code if status_code is not None else "none",
        error_type or "none", elapsed_ms,
    )
    return result


def _safe_document_title(value: Any, *, max_length: int = 120) -> str:
    """Sanitize and bound a page title before writing it to diagnostic logs."""
    text = re.sub(r"[\r\n\t]+", " ", str(value or "")).strip()
    text = re.sub(r"https?://\S+", "[url]", text, flags=re.IGNORECASE)
    text = re.sub(
        r"(?i)\b(cookie|token|secret|authorization|session)\b(\s*[:=]\s*)[^\s]+",
        r"\1\2[redacted]",
        text,
    )
    return text[:max_length] or "<empty>"


def _page_content(page: Any, url: str, timeout_ms: int) -> str:
    # Waiting for DOMContentLoaded can time out on pages with slow third-party
    # resources even after the document and table response have been committed.
    # Wait for the navigation commit, then for the actual data-bearing selector.
    try:
        response = page.goto(url, wait_until="commit", timeout=timeout_ms)
    except Exception as exc:
        if _is_retryable_browser_exception(exc):
            try:
                body = page.locator("body").inner_text(timeout=1500).lower()
            except Exception:
                body = ""
            if any(marker in body for marker in ("sign in", "log in", "login", "access denied")):
                raise CoinalyzeError(
                    "Coinalyze navigation reached an unauthenticated page; refresh "
                    "COINALYZE_P_SID and COINALYZE_CHAT_SID in GitHub Secrets."
                ) from exc
        raise
    response_status = getattr(response, "status", None)
    if response_status == 403:
        try:
            document_title = _safe_document_title(page.title())
        except Exception:
            document_title = "<unavailable>"
        log.warning("Coinalyze document returned HTTP 403; document_title=%r", document_title)

        title_lower = document_title.lower()
        hard_waf_markers = ("attention required", "sorry, you have been blocked")
        # A "Just a moment" title is a JS challenge, not the hard-block page.
        is_js_challenge = "just a moment" in title_lower
        try:
            document_html = page.content().lower() if not is_js_challenge else ""
        except Exception:
            document_html = ""
        hard_waf_in_document = any(
            marker in title_lower or marker in document_html for marker in hard_waf_markers
        ) and not is_js_challenge
        if hard_waf_in_document:
            # A brief grace period permits a legitimate client-side redirect, but
            # never spend the full table timeout on a confirmed WAF block page.
            page.wait_for_timeout(2_000)
            try:
                page.wait_for_selector("tbody tr", timeout=3_000)
            except Exception:
                try:
                    refreshed_title = _safe_document_title(page.title())
                    refreshed_html = page.content().lower()
                except Exception:
                    refreshed_title = document_title
                    refreshed_html = document_html
                refreshed_lower = refreshed_title.lower()
                still_hard_blocked = any(
                    marker in refreshed_lower or marker in refreshed_html
                    for marker in hard_waf_markers
                ) and "just a moment" not in refreshed_lower
                if still_hard_blocked:
                    raise CoinalyzeError(
                        "Coinalyze доступ заблокирован Cloudflare/WAF (HTTP 403; "
                        f"document_title={refreshed_title!r}). Это не ошибка ожидания таблицы."
                    )
                # The page changed during the grace period (for example, a JS
                # challenge redirect); fall through to the normal readiness wait.
        elif is_js_challenge:
            log.warning("Coinalyze returned a JavaScript challenge page (HTTP 403)")
    try:
        page.wait_for_selector("tbody tr", timeout=timeout_ms)
    except Exception as exc:
        if not _is_retryable_browser_exception(exc):
            raise
        try:
            body = page.locator("body").inner_text(timeout=3000).lower()
        except Exception:
            body = ""
        if any(marker in body for marker in ("sign in", "log in", "login", "access denied")):
            raise CoinalyzeError(
                "Coinalyze не показал таблицу: сессия не авторизована или cookies истекли. "
                "Обнови COINALYZE_P_SID и COINALYZE_CHAT_SID в GitHub Secrets."
            ) from exc
        raise RetryableCoinalyzeError(
            "Coinalyze navigation completed, but tbody tr was not ready before the timeout."
        ) from exc
    # Let client-side row decoration and pagination controls settle after the
    # first row appears; the selector above, not DOMContentLoaded, is readiness.
    page.wait_for_timeout(1500)
    previous = page.locator("tbody tr").count()
    pagination_detected = False
    settled = False
    for attempt in range(15):
        page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
        page.wait_for_timeout(700)
        current = page.locator("tbody tr").count()
        if page.locator(".pagination").count() > 0:
            pagination_detected = True
            log.info(
                "Coinalyze pagination detected after scroll %d; rows=%d",
                attempt + 1, current,
            )
            break
        if current != previous:
            log.info("Coinalyze scroll %d: rows %d -> %d", attempt + 1, previous, current)
        if current == previous and attempt >= 3:
            settled = True
            break
        previous = current
    if not pagination_detected and not settled:
        raise IncompleteUniverseError("Coinalyze row count did not stabilize before the scroll cap; refusing partial universe")
    page.evaluate("window.scrollTo(0, 0)")
    page.wait_for_timeout(500)
    final_count = page.locator("tbody tr").count()
    if not pagination_detected and final_count != current:
        raise IncompleteUniverseError("Coinalyze row count changed after settling; refusing partial universe")
    log.info(
        "Coinalyze page rows=%d (pagination=%s)",
        final_count, pagination_detected,
    )
    return page.content()


def _safe_header_value(value: Any, *, max_length: int = 160) -> str | None:
    """Return a bounded, single-line diagnostic header value."""
    if value is None:
        return None
    text = re.sub(r"[\r\n\t]+", " ", str(value)).strip()
    return text[:max_length] or None


def _attach_navigation_diagnostics(page: Any, attempt: int) -> None:
    """Log only main-document metadata; never log request URLs or credentials."""
    def on_response(response: Any) -> None:
        try:
            request = response.request
            if getattr(request, "resource_type", None) != "document":
                return
            headers = response.headers or {}
            selected = {
                key: _safe_header_value(headers.get(key))
                for key in ("server", "cf-ray", "cf-mitigated")
                if headers.get(key) is not None
            }
            log.info(
                "Coinalyze document response attempt=%d status=%s headers=%s",
                attempt, getattr(response, "status", "unknown"), selected,
            )
        except Exception:
            log.debug("Coinalyze document response diagnostics unavailable (attempt=%d)", attempt)

    def on_request(request: Any) -> None:
        try:
            if getattr(request, "resource_type", None) != "document":
                return
            raw_headers = getattr(request, "headers", {}) or {}
            allowed = (
                "accept", "accept-language", "user-agent",
                "sec-fetch-dest", "sec-fetch-mode", "sec-fetch-site",
                "sec-ch-ua", "sec-ch-ua-mobile", "sec-ch-ua-platform",
                "upgrade-insecure-requests",
            )
            selected = {
                key: _safe_header_value(raw_headers.get(key))
                for key in allowed
                if raw_headers.get(key) is not None
            }
            log.info(
                "Coinalyze document request headers attempt=%d headers=%s",
                attempt, selected,
            )
        except Exception:
            log.debug("Coinalyze document request-header diagnostics unavailable (attempt=%d)", attempt)

    def on_request_failed(request: Any) -> None:
        try:
            if getattr(request, "resource_type", None) != "document":
                return
            raw_failure = str(getattr(request, "failure", None) or "")
            # Playwright's failure is normally a net::ERR_* token. Do not emit
            # arbitrary text because custom implementations may include URLs.
            match = re.search(r"net::ERR_[A-Z0-9_]+", raw_failure)
            failure = match.group(0) if match else ("request_failed" if raw_failure else "unknown")
            log.warning(
                "Coinalyze document request failed attempt=%d failure=%s",
                attempt, failure,
            )
        except Exception:
            log.debug("Coinalyze request-failure diagnostics unavailable (attempt=%d)", attempt)

    try:
        page.on("request", on_request)
        page.on("response", on_response)
        page.on("requestfailed", on_request_failed)
    except AttributeError:
        # Lightweight test doubles may not implement Playwright event emitters.
        return


def _close_browser_session(session_ref: dict[str, Any] | None) -> None:
    if not session_ref:
        return
    page = session_ref.get("page")
    context = session_ref.get("context")
    for resource in (page, context):
        if resource is None:
            continue
        try:
            resource.close()
        except Exception:
            pass


def _page_content_with_retry(
    page: Any,
    url: str,
    timeout_ms: int,
    attempts: int = 3,
    retry_backoff_sec: float = 5.0,
    *,
    page_factory: Callable[[int], tuple[Any, Any]] | None = None,
    browser_restart_factory: Callable[[int], tuple[Any, Any, Any]] | None = None,
    session_ref: dict[str, Any] | None = None,
    jitter_sec: float = 1.0,
    sleep: Callable[[float], None] | None = None,
    random_uniform: Callable[[float, float], float] | None = None,
) -> str:
    """Retry transient browser failures in a fresh context/page when a factory is supplied."""
    attempts = max(1, min(5, int(attempts)))
    sleep = sleep or time.sleep
    random_uniform = random_uniform or random.uniform
    retry_backoff_sec = max(0.0, min(30.0, float(retry_backoff_sec)))
    jitter_sec = max(0.0, min(5.0, float(jitter_sec)))
    last_error: Exception | None = None
    current_page = page
    for attempt in range(1, attempts + 1):
        attempt_timeout_ms = timeout_ms if attempt == 1 else max(timeout_ms, 60_000)
        try:
            return _page_content(current_page, url, attempt_timeout_ms)
        except CoinalyzeError as exc:
            # Authentication/configuration failures are permanent until secrets change.
            if not isinstance(exc, RetryableCoinalyzeError):
                raise
            last_error = exc
        except Exception as exc:
            if not _is_retryable_browser_exception(exc):
                raise
            last_error = exc

        if attempt >= attempts:
            break
        _close_browser_session(session_ref)
        if _is_timeout_exception(last_error) and browser_restart_factory is not None:
            try:
                new_browser, new_context, new_page = browser_restart_factory(attempt + 1)
            except Exception as exc:
                raise CoinalyzeError(
                    "Не удалось перезапустить Chromium Coinalyze после таймаута навигации."
                ) from exc
            current_page = new_page
            if session_ref is not None:
                session_ref.update(browser=new_browser, context=new_context, page=new_page)
        elif page_factory is not None:
            try:
                new_context, new_page = page_factory(attempt + 1)
            except Exception as exc:
                raise CoinalyzeError(
                    "Не удалось пересоздать браузерную сессию Coinalyze после временного сбоя."
                ) from exc
            current_page = new_page
            if session_ref is not None:
                session_ref["context"] = new_context
                session_ref["page"] = new_page
        # Default schedule for the two gaps in a three-attempt sequence: 5s, 15s.
        # A custom non-default base remains supported for deterministic legacy callers.
        # The production schedule is deliberately conservative; the legacy
        # setting remains accepted for API compatibility but cannot reduce it.
        base_delay = min(
            30.0,
            max((5.0, 15.0, 30.0)[min(attempt - 1, 2)], retry_backoff_sec * attempt),
        )
        jitter = random_uniform(0.0, jitter_sec) if jitter_sec else 0.0
        delay = base_delay + jitter
        log.warning(
            "Coinalyze page load attempt %d/%d failed (%s); retrying in %.1fs with %s",
            attempt, attempts, type(last_error).__name__, delay,
            (
                "a fresh Chromium process"
                if _is_timeout_exception(last_error) and browser_restart_factory is not None
                else "a fresh browser context"
            ),
        )
        if delay:
            sleep(delay)
    # A single credential-free root request distinguishes a site-wide/network
    # outage from a table-route stall. Never include the requested URL or exception text.
    if last_error is not None and _is_timeout_exception(last_error):
        _probe_coinalyze_root(timeout_seconds=10.0)
        raise CoinalyzeTimeoutError(
            f"Не удалось загрузить таблицу Coinalyze после {attempts} попыток "
            f"(initial_timeout={timeout_ms}ms; retry_timeout={max(timeout_ms, 60_000)}ms): TimeoutError"
        ) from last_error
    raise CoinalyzeError(
        f"Не удалось загрузить таблицу Coinalyze после {attempts} попыток "
        f"(initial_timeout={timeout_ms}ms; retry_timeout={max(timeout_ms, 60_000)}ms): "
        f"{type(last_error).__name__ if last_error else 'unknown error'}"
    ) from last_error


def _canonical_page_url(url: str) -> str:
    """Canonicalize pagination identity; an omitted page and page=1 are equal."""
    parsed = urlparse(url)
    query = parse_qs(parsed.query, keep_blank_values=True)
    if query.get("page", ["1"])[0] in {"", "1"}:
        query.pop("page", None)
    host = (parsed.hostname or "").lower().removeprefix("www.")
    port = parsed.port
    netloc = host if port is None else f"{host}:{port}"
    return urlunparse(parsed._replace(netloc=netloc, query=urlencode(query, doseq=True), fragment=""))


def _complete_pagination_url(href: str, base_url: str) -> str | None:
    base_parsed = urlparse(base_url)
    target = urlparse(urljoin(base_url, href))
    base_host = (base_parsed.hostname or "").lower().removeprefix("www.")
    target_host = (target.hostname or "").lower().removeprefix("www.")
    base_port = base_parsed.port or (443 if base_parsed.scheme == "https" else 80)
    target_port = target.port or (443 if target.scheme == "https" else 80)
    if target.scheme != base_parsed.scheme or target.scheme != "https" or target_host != base_host or target_port != base_port:
        return None
    target_query = parse_qs(target.query, keep_blank_values=True)
    for key, value in parse_qs(base_parsed.query, keep_blank_values=True).items():
        if key in {"columns", "filter", "contract_type"} and key in target_query and target_query[key] != value:
            raise IncompleteUniverseError(f"Coinalyze pagination changed selected {key}")
        target_query.setdefault(key, value)
    return urlunparse(target._replace(query=urlencode(target_query, doseq=True), fragment=""))


def _pagination_urls(html: str, base_url: str) -> list[str]:
    """Return visible page links, excluding aliases of the current page."""
    soup = BeautifulSoup(html, "lxml")
    pagination = soup.select_one(".pagination")
    if not pagination:
        return [base_url]

    urls = [base_url]
    seen = {_canonical_page_url(base_url)}
    for anchor in pagination.select("a[href]"):
        href = str(anchor.get("href") or "").strip()
        if not href or href.startswith("#"):
            continue
        full = _complete_pagination_url(href, base_url)
        if full is None:
            continue
        canonical = _canonical_page_url(full)
        if canonical not in seen:
            urls.append(full)
            seen.add(canonical)
    return urls


def _pagination_current_page_number(html: str, current_url: str) -> int:
    """Read the active page number, falling back to the page query parameter."""
    soup = BeautifulSoup(html, "lxml")
    pagination = soup.select_one(".pagination")
    active_page = pagination.select_one("li.active, .page-item.active") if pagination else None
    active_label = active_page.get_text(" ", strip=True) if active_page else ""
    query = parse_qs(urlparse(current_url).query, keep_blank_values=True)
    try:
        return int(active_label) if active_label.isdigit() else int(query.get("page", ["1"])[0] or "1")
    except (TypeError, ValueError) as exc:
        raise IncompleteUniverseError(
            f"Invalid current Coinalyze page number in URL: {current_url}"
        ) from exc


def _verify_loaded_page(html: str, actual_url: str, base_url: str, expected_page: int, *, js: bool = False) -> None:
    """Verify provider identity and page ordinal, not merely a changed roster.

    URL navigation must really arrive at the requested page. JS pagination
    may keep the same URL, so the active numeric page control is then needed
    to prove which page the returned roster belongs to.
    """
    actual = urlparse(actual_url)
    base = urlparse(base_url)
    if (actual.scheme != "https" or (actual.hostname or "").lower().removeprefix("www.") !=
            (base.hostname or "").lower().removeprefix("www.") or (actual.port or 443) != (base.port or 443)):
        raise IncompleteUniverseError("Coinalyze loaded an unexpected page origin")
    aq = parse_qs(actual.query, keep_blank_values=True)
    bq = parse_qs(base.query, keep_blank_values=True)
    for key in ("columns", "filter", "contract_type"):
        if key in bq and aq.get(key) != bq[key]:
            raise IncompleteUniverseError(f"Coinalyze loaded a changed or missing {key} selection")
    if not js and aq.get("page", ["1"]) != [str(expected_page)]:
        raise IncompleteUniverseError("Coinalyze navigation did not load the expected page ordinal")
    if _pagination_current_page_number(html, actual_url) != expected_page:
        raise IncompleteUniverseError("Coinalyze active page did not confirm the expected page ordinal")


def _pagination_next_url(html: str, current_url: str) -> str | None:
    """Find exactly the next page, never jumping over Bootstrap ellipsis pages."""
    soup = BeautifulSoup(html, "lxml")
    pagination = soup.select_one(".pagination")
    if pagination is None:
        return None

    next_anchor = pagination.select_one(
        'a[rel~="next"], a[aria-label*="next" i], li.next a, a.next'
    )
    if next_anchor is not None:
        parent = next_anchor.find_parent("li")
        disabled = (
            "disabled" in (parent.get("class") or []) if parent else False
        ) or (next_anchor.get("aria-disabled") or "").lower() == "true"
        if not disabled:
            href = str(next_anchor.get("href") or "").strip()
            if not href or href.startswith("#"):
                # JavaScript-driven Next control: let fetch_table click it instead
                # of interpreting a distant numeric link as the immediate page.
                return None
            target = _complete_pagination_url(href, current_url)
            if target is None:
                raise IncompleteUniverseError(
                    "Coinalyze Next link points outside the selected table host"
                )
            # A usable Next link can itself skip a page. A changed first row
            # is insufficient: this would silently remove assets from ranks.
            page_values = parse_qs(urlparse(target).query, keep_blank_values=True).get("page", [])
            current_page = _pagination_current_page_number(html, current_url)
            if page_values != [str(current_page + 1)]:
                raise IncompleteUniverseError("Coinalyze Next link skips or does not identify the immediate next page")
            return target

    current_page = _pagination_current_page_number(html, current_url)
    numeric_links: dict[int, str] = {}
    for anchor in pagination.select("a[href]"):
        label = anchor.get_text(" ", strip=True)
        if not label.isdigit():
            continue
        target = _complete_pagination_url(str(anchor.get("href") or ""), current_url)
        if target is None:
            continue
        target_query = parse_qs(urlparse(target).query, keep_blank_values=True)
        try:
            page_number = int(target_query.get("page", ["1"])[0] or "1")
        except (TypeError, ValueError):
            continue
        if page_number > current_page:
            numeric_links[page_number] = target

    immediate = numeric_links.get(current_page + 1)
    if immediate is not None:
        return immediate
    # A numbered JavaScript control has no usable page URL. Defer it to the
    # browser click path before treating a following ellipsis as unreachable.
    immediate_label = str(current_page + 1)
    for control in pagination.select("a, button"):
        if control.get_text(" ", strip=True) != immediate_label:
            continue
        href = str(control.get("href") or "").strip()
        parent = control.find_parent("li")
        disabled = (
            control.has_attr("disabled")
            or (control.get("aria-disabled") or "").lower() == "true"
            or (parent is not None and "disabled" in (parent.get("class") or []))
        )
        if not disabled and (control.name == "button" or not href or href.startswith("#")):
            return None

    if numeric_links:
        raise IncompleteUniverseError(
            "Coinalyze pagination exposes a later page but not the immediate next page; "
            "refusing to skip hidden pages"
        )

    # An ellipsis after the current page means there are hidden forward pages.
    # An ellipsis before it is normal on the final Bootstrap page and is safe.
    descendants = list(pagination.descendants)
    current_nodes = []
    for node in pagination.select("a[href], li.active, .page-item.active"):
        if node.name == "a":
            target = _complete_pagination_url(str(node.get("href") or ""), current_url)
            if target is None:
                continue
            target_query = parse_qs(urlparse(target).query, keep_blank_values=True)
            try:
                node_page = int(target_query.get("page", ["1"])[0] or "1")
            except (TypeError, ValueError):
                continue
            if node_page == current_page:
                current_nodes.append(node)
        elif "active" in (node.get("class") or []):
            current_nodes.append(node)
    ellipsis_nodes = [
        node for node in descendants
        if getattr(node, "name", None)
        and ("ellipsis" in (node.get("class") or []) or node.get_text(" ", strip=True) in {"...", "…"})
    ]
    if current_nodes and ellipsis_nodes:
        current_position = max(descendants.index(node) for node in current_nodes if node in descendants)
        if any(descendants.index(node) > current_position for node in ellipsis_nodes if node in descendants):
            raise IncompleteUniverseError(
                "Coinalyze pagination contains hidden forward pages without a usable Next link"
            )
    return None


def _sequential_pagination_urls(html: str, base_url: str) -> list[str]:
    """Return all initially visible page URLs only when they form a safe sequence.

    Coinalyze often exposes every page link in the first response. Loading those
    URLs directly avoids depending on the pagination widget's active-page state.
    A visible gap (typically caused by an ellipsis) is deliberately not treated
    as a complete page list; the normal next-page walker handles that case and
    fails closed if hidden pages cannot be reached safely.
    """
    urls = _pagination_urls(html, base_url)
    if len(urls) <= 1:
        return []

    base_query = parse_qs(urlparse(base_url).query, keep_blank_values=True)
    try:
        base_page = int(base_query.get("page", ["1"])[0] or "1")
    except (TypeError, ValueError):
        return []
    if base_page < 1:
        return []

    page_urls: dict[int, str] = {}
    for target_url in urls[1:]:
        target_query = parse_qs(urlparse(target_url).query, keep_blank_values=True)
        page_values = target_query.get("page")
        # Only query-based page numbers are supported by this direct-load path.
        # Other URL shapes remain available to the ordinary next-link walker.
        if not page_values or len(page_values) != 1:
            return []
        try:
            page_number = int(page_values[0])
        except (TypeError, ValueError):
            return []
        if page_number <= base_page:
            continue
        existing = page_urls.get(page_number)
        if existing is not None and _canonical_page_url(existing) != _canonical_page_url(target_url):
            raise IncompleteUniverseError(
                f"Coinalyze pagination contains conflicting URLs for page {page_number}"
            )
        page_urls[page_number] = target_url

    if not page_urls:
        return []
    expected = list(range(base_page + 1, max(page_urls) + 1))
    if sorted(page_urls) != expected:
        return []
    return [page_urls[number] for number in expected]


def _find_js_pagination_next_button(page: Any, html: str, current_url: str) -> Any | None:
    """Find a usable Next control or the exact numeric button for current_page + 1."""
    pagination = page.locator(".pagination")
    if pagination.count() == 0:
        return None

    next_button = pagination.locator(
        "a[rel~='next'], button[aria-label*='next' i], a[aria-label*='next' i], .next"
    ).first
    if next_button.count() > 0 and not _pagination_next_is_disabled(next_button):
        return next_button

    # Some Coinalyze views render numbered page buttons without hrefs or a
    # dedicated Next element. Click only the immediate next number; never use
    # the distant final-page button to jump over hidden pages.
    next_page_number = _pagination_current_page_number(html, current_url) + 1
    try:
        candidates = page.query_selector_all(".pagination a, .pagination button")
    except Exception:
        return None
    for candidate in candidates:
        try:
            label = (candidate.inner_text() or "").strip()
        except Exception:
            continue
        if label == str(next_page_number) and not _pagination_next_is_disabled(candidate):
            return candidate
    return None


def _wait_for_table_transition(
    page: Any,
    previous_symbol: str | None,
    *,
    attempts: int = 10,
    interval_ms: int = 500,
) -> bool:
    """Wait for the first market row to change after a JavaScript page click."""
    for _ in range(max(1, attempts)):
        page.wait_for_timeout(max(1, interval_ms))
        first_row = page.locator("tbody tr").first
        current_symbol = (
            first_row.get_attribute("data-coin")
            or first_row.get_attribute("data-symbol")
        )
        if current_symbol and current_symbol != previous_symbol:
            return True
    return False


def _click_js_pagination_next_with_retry(
    page: Any,
    html: str,
    current_url: str,
    previous_symbol: str | None,
    *,
    attempts: int = 3,
    retry_backoff_sec: float = 1.0,
) -> bool:
    """Advance JS pagination safely, verifying that the market table actually changed.

    Coinalyze sometimes places a pagination overlay over the clickable control.
    A normal Playwright click then times out even though the control remains
    attached and enabled. In that case use the DOM click fallback, but accept it
    only when the first market row changes. Never return a possibly stale page.
    """
    attempts = max(1, min(5, int(attempts)))
    retry_backoff_sec = max(0.0, min(10.0, float(retry_backoff_sec)))
    last_error: Exception | None = None

    for attempt in range(1, attempts + 1):
        button = _find_js_pagination_next_button(page, html, current_url)
        if button is None:
            if _wait_for_table_transition(page, previous_symbol, attempts=1, interval_ms=100):
                return True
            raise IncompleteUniverseError(
                "Coinalyze next-page control disappeared before a table transition was confirmed."
            )

        try:
            button.click(timeout=5_000)
        except Exception as exc:
            if not _is_retryable_browser_exception(exc):
                raise
            last_error = exc
            # A click can time out after the page handler has already fired. Check
            # for a completed transition before attempting a second click, which
            # could otherwise skip a page.
            if _wait_for_table_transition(page, previous_symbol, attempts=1, interval_ms=100):
                return True
            log.warning(
                "Coinalyze JS pagination click attempt %d/%d failed (%s); "
                "trying guarded DOM click",
                attempt, attempts, type(exc).__name__,
            )
            try:
                # DOM click bypasses an overlapping decorative/container layer.
                # The subsequent table-transition check is the safety condition.
                button.evaluate("node => { if (!node.isConnected) throw new Error('detached pagination control'); node.click(); }")
            except Exception as fallback_exc:
                if not _is_retryable_browser_exception(fallback_exc) and not isinstance(fallback_exc, RuntimeError):
                    raise
                last_error = fallback_exc

        if _wait_for_table_transition(page, previous_symbol, attempts=10, interval_ms=500):
            return True

        last_error = last_error or TimeoutError(
            "Coinalyze pagination control did not change the first market row"
        )
        if attempt < attempts and retry_backoff_sec:
            delay = retry_backoff_sec * attempt
            log.warning(
                "Coinalyze JS pagination did not advance on attempt %d/%d; retrying in %.1fs",
                attempt, attempts, delay,
            )
            time.sleep(delay)

    raise IncompleteUniverseError(
        "Не удалось подтвердить переход Coinalyze на следующую страницу "
        f"после {attempts} попыток: {last_error}"
    ) from last_error


def _pagination_next_is_disabled(next_button: Any) -> bool:
    """Treat hidden/disabled Bootstrap parent controls as an unavailable Next link."""
    try:
        if not next_button.is_visible():
            return True
    except Exception:
        pass
    try:
        return bool(next_button.evaluate("""(node) => {
            const parent = node.closest('li.disabled, .page-item.disabled, [aria-disabled="true"]');
            return Boolean(
                node.disabled ||
                node.hasAttribute('disabled') ||
                node.getAttribute('aria-disabled') === 'true' ||
                (parent && (
                    parent.classList.contains('disabled') ||
                    parent.getAttribute('aria-disabled') === 'true'
                ))
            );
        }"""))
    except Exception:
        disabled = next_button.get_attribute("disabled") is not None
        aria_disabled = (next_button.get_attribute("aria-disabled") or "").lower() == "true"
        return disabled or aria_disabled


def fetch_table(
    *,
    url: str,
    p_sid: str = "",
    chat_sid: str = "",
    max_pages: int = 20,
    headless: bool = True,
    timeout_ms: int = 45_000,
    page_attempts: int = 3,
    retry_backoff_sec: float = 5.0,
) -> ScrapeResult:
    """Fetch the paginated Perpetual table using the saved URL and GitHub Secrets cookies."""
    sample_started_at = datetime.now(timezone.utc)
    parsed_url = urlparse(url)
    query = parse_qs(parsed_url.query)
    if parsed_url.scheme != "https" or parsed_url.netloc.lower() not in {"coinalyze.net", "www.coinalyze.net"}:
        raise CoinalyzeError("COINALYZE_URL must be the saved HTTPS Coinalyze table URL.")
    if query.get("contract_type", [""])[0].lower() not in {"perpetual", "perpetuals", "perp"}:
        raise CoinalyzeError("COINALYZE_URL must explicitly select contract_type=perpetual.")
    if query.get("page", ["1"]) != ["1"]:
        raise IncompleteUniverseError("Saved Coinalyze URL must start at page 1; refusing partial universe")
    session_cookies = build_session_cookies(p_sid, chat_sid)
    try:
        from playwright.sync_api import sync_playwright
    except ImportError as exc:
        raise CoinalyzeError("Playwright is not installed. Run: playwright install chromium") from exc

    rows: list[MarketRow] = []
    seen: set[str] = set()
    headers: list[str] = []
    missing_columns: list[str] = []
    missing_required: list[str] = []
    pages_loaded = 0
    contract_type = "UNKNOWN"

    with sync_playwright() as playwright:
        browser_ref: dict[str, Any] = {
            "browser": playwright.chromium.launch(
                headless=headless, args=["--no-sandbox", "--disable-dev-shm-usage"]
            )
        }

        def create_browser_session(attempt_number: int) -> tuple[Any, Any]:
            # Keep request headers browser-native. Playwright's locale option
            # sets navigator.language and the Accept-Language request header;
            # Chromium generates Accept, Sec-Fetch-*, Sec-CH-UA and User-Agent
            # per resource. Do not hard-code these values: doing so can make
            # document and subresource headers inconsistent with the browser.
            context = browser_ref["browser"].new_context(
                locale="en-US",
                timezone_id="Europe/Berlin",
                viewport={"width": 1920, "height": 1080},
                screen={"width": 1920, "height": 1080},
                device_scale_factor=1,
                color_scheme="light",
            )
            # Apply stealth before page creation on every replacement context.
            _apply_stealth(context)
            context.add_cookies(session_cookies)
            page = context.new_page()
            _attach_navigation_diagnostics(page, attempt_number)
            return context, page

        def restart_browser_session(attempt_number: int) -> tuple[Any, Any, Any]:
            old_browser = browser_ref.get("browser")
            if old_browser is not None:
                try:
                    old_browser.close()
                except Exception:
                    pass
            new_browser = playwright.chromium.launch(
                headless=headless, args=["--no-sandbox", "--disable-dev-shm-usage"]
            )
            browser_ref["browser"] = new_browser
            new_context, new_page = create_browser_session(attempt_number)
            return new_browser, new_context, new_page

        context, page = create_browser_session(1)
        session_ref: dict[str, Any] = {"browser": browser_ref["browser"], "context": context, "page": page}
        try:
            first_html = _page_content_with_retry(
                page, url, timeout_ms, attempts=page_attempts,
                retry_backoff_sec=retry_backoff_sec,
                page_factory=create_browser_session,
                browser_restart_factory=restart_browser_session,
                session_ref=session_ref,
            )
            page = session_ref["page"]
            context = session_ref["context"]
            # Browser actual address and rendered tab, not merely requested URL.
            actual_first_url = str(getattr(page, "url", "") or "")
            _verify_loaded_page(first_html, actual_first_url, url, 1)
            contract_type = detect_contract_type(first_html, actual_first_url)
            html_pages: list[str] = [first_html]
            actual_page_urls = [actual_first_url]
            current_html = first_html
            current_url = url
            visited_pages = {_canonical_page_url(url)}

            # Prefer the complete URL list when the first page exposes a
            # consecutive range (as in Coinalyze's numbered pagination). This
            # is only an optimization: hidden/gapped ranges fall back to the
            # guarded next-page walker below.
            discovered_urls = _sequential_pagination_urls(first_html, url)
            if discovered_urls:
                log.info(
                    "Coinalyze pagination: %d consecutive page URLs discovered (cap=%d)",
                    len(discovered_urls) + 1, max_pages,
                )
                if len(discovered_urls) + 1 > max_pages:
                    raise IncompleteUniverseError(
                        f"Доступно не менее {len(discovered_urls) + 1} страниц Coinalyze, "
                        f"что превышает лимит ({max_pages}); полнота не подтверждена."
                    )
                base_page = int(parse_qs(urlparse(url).query).get("page", ["1"])[0] or "1")
                for page_number, next_url in enumerate(discovered_urls, start=base_page + 1):
                    canonical_next = _canonical_page_url(next_url)
                    if canonical_next in visited_pages:
                        raise IncompleteUniverseError(
                            f"Coinalyze pagination loop detected at {next_url}"
                        )
                    try:
                        current_html = _page_content_with_retry(
                            page, next_url, timeout_ms,
                            attempts=page_attempts,
                            retry_backoff_sec=5.0,
                            page_factory=create_browser_session,
                            browser_restart_factory=restart_browser_session,
                            session_ref=session_ref,
                        )
                        page = session_ref["page"]
                    except Exception as exc:
                        raise IncompleteUniverseError(
                            f"Не удалось загрузить страницу {page_number}: {exc}"
                        ) from exc
                    actual_url = str(getattr(page, "url", "") or "")
                    _verify_loaded_page(current_html, actual_url, url, page_number)
                    current_url = next_url
                    visited_pages.add(canonical_next)
                    html_pages.append(current_html)
                    actual_page_urls.append(actual_url)
                    log.info("Coinalyze page %d URL loaded", page_number)

            while len(html_pages) < max_pages:
                next_url = _pagination_next_url(current_html, current_url)
                if next_url is not None:
                    canonical_next = _canonical_page_url(next_url)
                    if canonical_next in visited_pages:
                        raise IncompleteUniverseError(
                            f"Coinalyze pagination loop detected at {next_url}"
                        )
                    try:
                        current_html = _page_content_with_retry(
                            page, next_url, timeout_ms,
                            attempts=page_attempts,
                            retry_backoff_sec=5.0,
                            page_factory=create_browser_session,
                            browser_restart_factory=restart_browser_session,
                            session_ref=session_ref,
                        )
                        page = session_ref["page"]
                    except Exception as exc:
                        raise IncompleteUniverseError(
                            f"Не удалось загрузить страницу {len(html_pages) + 1}: {exc}"
                        ) from exc
                    actual_url = str(getattr(page, "url", "") or "")
                    _verify_loaded_page(current_html, actual_url, url, len(html_pages)+1)
                    current_url = next_url
                    visited_pages.add(canonical_next)
                    html_pages.append(current_html)
                    actual_page_urls.append(actual_url)
                    continue

                # Fallback for JavaScript pagination without a usable href.
                next_button = _find_js_pagination_next_button(page, current_html, current_url)
                if next_button is None:
                    break
                first_row = page.locator("tbody tr").first
                before = first_row.get_attribute("data-coin") or first_row.get_attribute("data-symbol")
                _click_js_pagination_next_with_retry(
                    page, current_html, current_url, before,
                    attempts=page_attempts, retry_backoff_sec=retry_backoff_sec,
                )
                current_html = page.content()
                current_url = str(getattr(page, "url", "") or "")
                _verify_loaded_page(current_html, current_url, url, len(html_pages)+1, js=True)
                html_pages.append(current_html)
                actual_page_urls.append(current_url)

            if len(html_pages) == max_pages:
                next_url = _pagination_next_url(current_html, current_url)
                has_enabled_js_next = _find_js_pagination_next_button(
                    page, current_html, current_url
                ) is not None
                if next_url is not None or has_enabled_js_next:
                    raise IncompleteUniverseError(
                        f"Достигнут лимит страниц Coinalyze ({max_pages}); полнота не подтверждена."
                    )

            for page_no, html in enumerate(html_pages, start=1):
                page_contract = detect_contract_type(html, actual_page_urls[page_no-1])
                if page_contract != contract_type:
                    raise IncompleteUniverseError(f"Coinalyze contract view differs on page {page_no}; refusing mixed universe")
                page_rows, page_headers, page_missing, page_missing_required = parse_table(html)
                if headers and page_headers != headers:
                    raise IncompleteUniverseError(f"Coinalyze table schema changed between pages (page {page_no}); refusing mixed-schema universe")
                if page_no > 1 and page_missing != missing_columns:
                    raise IncompleteUniverseError(f"Coinalyze columns differ on page {page_no}; refusing mixed-schema universe")
                if page_no > 1 and page_missing_required != missing_required:
                    raise IncompleteUniverseError(f"Coinalyze required columns differ on page {page_no}; refusing mixed-schema universe")
                pages_loaded += 1
                headers = page_headers
                missing_columns = page_missing
                missing_required = page_missing_required
                added = 0
                for row in page_rows:
                    if row.symbol in seen:
                        raise IncompleteUniverseError(
                            f"Duplicate Coinalyze symbol {row.symbol} across pages; refusing an ambiguous universe."
                        )
                    rows.append(row)
                    seen.add(row.symbol)
                    added += 1
                if page_no > 1 and added == 0:
                    raise IncompleteUniverseError(
                        f"Страница Coinalyze {page_no} не добавила новых монет; пагинация могла повторить первую страницу."
                    )
                log.info("Coinalyze page %d: parsed=%d added=%d unique_total=%d", page_no, len(page_rows), added, len(rows))
        finally:
            _close_browser_session(session_ref)
            current_browser = browser_ref.get("browser")
            if current_browser is not None:
                try:
                    current_browser.close()
                except Exception:
                    pass

    if contract_type == "ALL_CONTRACTS":
        log.warning("Coinalyze view is All Contracts; P1 expects Perpetual contracts")
    if contract_type == "UNKNOWN":
        log.warning("Could not identify Perpetual vs All Contracts from page text")
    if missing_columns:
        log.warning("Missing recognized Coinalyze columns: %s", ", ".join(missing_columns))
    if missing_required:
        log.error("Missing REQUIRED P1 Coinalyze columns: %s", ", ".join(missing_required))
    if not rows:
        raise CoinalyzeError("Пустая выборка Coinalyze.")
    return ScrapeResult(
        rows=rows,
        fetched_at=datetime.now(timezone.utc),
        contract_type=contract_type,
        pages_loaded=pages_loaded,
        headers_found=headers,
        missing_columns=missing_columns,
        source_url=url,
        missing_required_columns=missing_required,
        sample_started_at=sample_started_at,
    )
