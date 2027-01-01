"""Lossless compact observed-market history and critical research delivery claims.

Market observations and subsequent decisions are separate immutable records. A
clock is identified by its UTC source timestamp and contract scope, not by a
content hash that could let conflicting versions of the same observation coexist.
An hourly gzip partition is rewritten atomically (normally ~12 polls/hour).
Historical observations are not expired by the operational Store retention.

Delivery claims are intentionally conservative: PREPARED is already a claim.
An interrupted/ambiguous delivery, even before a terminal marker, suppresses the
same episode. The caller must persist the claim in its durable state backend
before posting if the local filesystem itself is ephemeral.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import math
import os
import re
import tempfile
import zlib
from collections.abc import Iterable, Mapping
from contextlib import contextmanager
from dataclasses import asdict, is_dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator

from .state_schema import ensure_state_schema

HISTORY_DIRECTORY = "research_history"
DELIVERY_DIRECTORY = "research_delivery"
MAX_PARTITION_BYTES = 80 * 1024 * 1024
_HISTORY_NAME = re.compile(r"^\d{4}-\d{2}-\d{2}-(?:[01]\d|2[0-3])\.jsonl\.gz$")
_DELIVERY_NAME = re.compile(r"^[0-9a-f]{2}\.jsonl$")
_HEX = re.compile(r"^[0-9a-f]{64}$")
_STAGE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
_TERMINAL = frozenset({"SENT", "UNKNOWN", "REJECT"})
_EVIDENCE_FIELDS = frozenset({
    "timestamp", "time", "at", "utc", "quote_at", "quoted_at", "quote_timestamp",
    "observed_at", "sent_at", "send_timestamp", "send_started_at", "send_completed_at",
    "bid", "ask", "spread_bp", "cost_estimate_bp", "payload_sha", "payload_sha256",
    "attempts", "attempt", "attempt_count", "status", "status_code", "reason",
    "reason_code", "result", "outcome", "delivery_status", "elapsed_ms", "latency_ms",
    "message_id", "telegram_message_id", "quote_source", "decision_at",
    "retry_after", "retry_after_seconds", "http_status", "started_at", "completed_at",
    "attempted_at", "request_at", "response_at", "send_at", "error_code", "phase",
    "quotes", "post_attempts", "pair", "event_time_ms", "quoted_cost_estimate_bp",
    "post_started_at_ms", "decision_id", "http_status_code",
})



def _utc(value: datetime | str | None, *, default_now: bool = False) -> datetime:
    if value is None:
        if not default_now:
            raise ValueError("UTC timestamp is required")
        return datetime.now(timezone.utc)
    if isinstance(value, datetime):
        stamp = value
    else:
        stamp = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if stamp.tzinfo is None:
        raise ValueError("Timestamp must include a timezone")
    return stamp.astimezone(timezone.utc)


def _iso(value: datetime | str | None, *, default_now: bool = False) -> str:
    return _utc(value, default_now=default_now).isoformat()


def _jsonable(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, datetime):
        return _iso(value)
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(v) for v in value]
    if is_dataclass(value) and not isinstance(value, type):
        return _jsonable(asdict(value))
    return value


def _canonical(obj: Any) -> bytes:
    return json.dumps(_jsonable(obj), sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def _hash(obj: Any) -> str:
    return hashlib.sha256(_canonical(obj)).hexdigest()


def _seal(record: dict[str, Any]) -> dict[str, Any]:
    normalized = _jsonable(record)
    if "record_sha256" in normalized:
        raise ValueError("record_sha256 is reserved for history integrity")
    return {**normalized, "record_sha256": _hash(normalized)}


def _verify_seal(record: dict[str, Any]) -> None:
    checksum = record.get("record_sha256")
    if not isinstance(checksum, str) or not _HEX.fullmatch(checksum):
        raise ValueError("Missing or invalid research record checksum")
    body = {k: v for k, v in record.items() if k != "record_sha256"}
    if _hash(body) != checksum:
        raise ValueError("Research record checksum mismatch")


def _nonempty(value: Any, label: str, *, upper: bool = False) -> str:
    # None must not accidentally become the valid string "None".
    if value is None:
        raise ValueError(f"{label} is required")
    text = str(value).strip()
    if not text or len(text) > 1024:
        raise ValueError(f"Invalid {label}")
    return text.upper() if upper else text


def _safe_evidence(value: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Persist only bounded operational facts, not tokens, payloads or responses."""
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise ValueError("Delivery evidence must be a mapping")

    def clean(item: Any, depth: int = 0) -> Any:
        if depth > 5:
            raise ValueError("Delivery evidence nesting exceeds limit")
        if isinstance(item, Mapping):
            if len(item) > 40:
                raise ValueError("Delivery evidence mapping too large")
            result = {}
            for key, value in item.items():
                if key not in _EVIDENCE_FIELDS:
                    raise ValueError(f"Unknown or sensitive delivery evidence key: {key}")
                if key in {"payload_sha", "payload_sha256", "decision_id"} and value is not None:
                    _hex_id(value, key)
                result[key] = clean(value, depth + 1)
            return result
        if isinstance(item, (list, tuple)):
            if len(item) > 40:
                raise ValueError("Delivery attempt evidence too large")
            return [clean(v, depth + 1) for v in item]
        if isinstance(item, str):
            # Neither request URL nor an unstructured response/body belongs in
            # this telemetry. Keep codes, dates and short safe labels only.
            if len(item) > 256 or "://" in item or "Bearer " in item or re.search(r"\b\d{6,}:[A-Za-z0-9_-]{20,}\b", item):
                raise ValueError("Unsafe delivery evidence string")
        return _jsonable(item)

    result = clean(value)
    if len(_canonical(result)) > 16384:
        raise ValueError("Delivery evidence exceeds size limit")
    return result


def _hex_id(value: str, label: str) -> str:
    if not isinstance(value, str) or not _HEX.fullmatch(value):
        raise ValueError(f"{label} must be a lowercase SHA256 hex digest")
    return value


def _safe_reason(value: str | None) -> str | None:
    if value is None:
        return None
    text = _nonempty(value, "reason")
    if len(text) > 256 or "://" in text or "Bearer " in text or re.search(r"\b\d{6,}:[A-Za-z0-9_-]{20,}\b", text):
        raise ValueError("Unsafe delivery reason")
    return text


def _recipient_hash(value: str) -> str:
    # Existing recipient_key uses a hmac-sha256: prefix; preserve only the
    # already-derived digest, never the clear recipient identifier.
    if isinstance(value, str) and value.startswith("hmac-sha256:"):
        value = value.removeprefix("hmac-sha256:")
    return _hex_id(value, "recipient_hash")


def clock_identity(contract_type: str, fetched_at: datetime | str) -> str:
    return _hash([_nonempty(contract_type, "contract_type", upper=True), _iso(fetched_at)])


def delivery_identity(recipient_hash: str, symbol: str, side: str, state: str, episode: Any) -> str:
    return _hash([_recipient_hash(recipient_hash),
                  _nonempty(symbol, "symbol", upper=True),
                  _nonempty(side, "side", upper=True),
                  _nonempty(state, "state", upper=True),
                  _nonempty(episode, "episode")])


def _history_filename(fetched_at: datetime | str) -> str:
    return _utc(fetched_at).strftime("%Y-%m-%d-%H.jsonl.gz")


def _validate_history_filename(name: str) -> None:
    if not _HISTORY_NAME.fullmatch(name):
        raise ValueError(f"Invalid UTC hourly research history partition: {name}")
    datetime.strptime(name[:-9], "%Y-%m-%d-%H")


def _validate_delivery_filename(name: str) -> None:
    if not _DELIVERY_NAME.fullmatch(name):
        raise ValueError(f"Invalid research delivery shard: {name}")


def history_paths(directory: Path) -> list[Path]:
    if directory.is_symlink():
        raise ValueError("Research history directory must not be a symlink")
    if not directory.exists():
        return []
    paths = []
    for path in sorted(directory.iterdir()):
        if path.name.startswith("."):
            continue  # atomic temp files / .gitkeep, never committed records
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Unexpected nonregular research history entry: {path.name}")
        _validate_history_filename(path.name)
        paths.append(path)
    return paths


def delivery_paths(directory: Path) -> list[Path]:
    if directory.is_symlink():
        raise ValueError("Research delivery directory must not be a symlink")
    if not directory.exists():
        return []
    paths = []
    for path in sorted(directory.iterdir()):
        if path.name.startswith("."):
            continue
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Unexpected nonregular research delivery entry: {path.name}")
        _validate_delivery_filename(path.name)
        paths.append(path)
    return paths


def _raw_records(data: bytes, source: str) -> list[dict[str, Any]]:
    if len(data) > MAX_PARTITION_BYTES:
        raise ValueError(f"Research partition exceeds bounded uncompressed size: {source}")
    if data and not data.endswith(b"\n"):
        raise ValueError(f"Unterminated research journal: {source}")
    result = []
    for line in data.splitlines():
        if not line:
            continue
        try:
            obj = json.loads(line.decode("utf-8"), parse_constant=lambda v: (_ for _ in ()).throw(ValueError(v)))
        except (UnicodeDecodeError, ValueError) as exc:
            raise ValueError(f"Invalid research record in {source}") from exc
        if not isinstance(obj, dict):
            raise ValueError(f"Research record must be an object: {source}")
        _verify_seal(obj)
        result.append(obj)
    return result


def _read_partition(path: Path, *, compressed: bool) -> list[dict[str, Any]]:
    if path.is_symlink() or path.parent.is_symlink():
        raise ValueError("Research partition must not be a symlink")
    if not path.exists():
        return []
    if path.stat().st_size > MAX_PARTITION_BYTES:
        raise ValueError(f"Research partition exceeds bounded file size: {path.name}")
    try:
        # Bounded decompression protects readers from corrupt or oversized
        # partitions. A valid gzip member may not be partially committed.
        opener = gzip.open if compressed else open
        with opener(path, "rb") as stream:
            data = stream.read(MAX_PARTITION_BYTES + 1)
    except (OSError, EOFError, zlib.error) as exc:
        raise ValueError(f"Cannot read research partition: {path.name}") from exc
    return _raw_records(data, path.name)


def _encode_partition(records: Iterable[dict[str, Any]], *, compressed: bool) -> bytes:
    data = b"".join(_canonical(r) + b"\n" for r in records)
    if len(data) > MAX_PARTITION_BYTES:
        raise ValueError("Research partition exceeds safe uncompressed size")
    encoded = gzip.compress(data, compresslevel=6, mtime=0) if compressed else data
    if len(encoded) > MAX_PARTITION_BYTES:
        raise ValueError("Research partition exceeds safe compressed size")
    return encoded


def atomic_bytes(path: Path, content: bytes) -> None:
    """Atomic replacement and fsync of both file and parent directory."""
    if len(content) > MAX_PARTITION_BYTES:
        raise ValueError(f"Research partition exceeds safe size: {path.name}")
    if path.is_symlink() or path.parent.is_symlink():
        raise ValueError("Research partition must not be a symlink")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
        # Directory fsync closes the rename durability gap on the Linux runner.
        dfd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(dfd)
        finally:
            os.close(dfd)
    finally:
        if os.path.exists(name):
            os.unlink(name)


@contextmanager
def _directory_lock(directory: Path):
    # No lock file is left in the Git state. Linux/macOS directory locks keep
    # read-modify-write atomic across local processes. Fail closed if unavailable.
    try:
        import fcntl
    except ImportError as exc:
        raise RuntimeError("Research history requires filesystem advisory locking") from exc
    if directory.is_symlink():
        raise ValueError("Research journal directory must not be a symlink")
    directory.mkdir(parents=True, exist_ok=True)
    fd = os.open(directory, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def _market_row(row: Any) -> dict[str, Any]:
    if isinstance(row, Mapping):
        converted = dict(row)
    elif callable(getattr(row, "to_dict", None)):
        converted = row.to_dict()
    else:
        raise ValueError("Market row must be a mapping or MarketRow")
    if not isinstance(converted, dict):
        raise ValueError("Market row conversion must return a dictionary")
    if isinstance(converted.get("market"), Mapping):
        market = dict(converted["market"])
        market.pop("raw", None)  # DOM diagnostics are not raw numeric market data.
        converted["market"] = market
        converted.pop("raw", None)
        symbol = _nonempty(converted.get("symbol", market.get("symbol")), "symbol", upper=True)
        if _nonempty(market.get("symbol", symbol), "market.symbol", upper=True) != symbol:
            raise ValueError("Market row symbol mismatch")
        converted["symbol"] = symbol
        market["symbol"] = symbol
        result = converted
    else:
        converted.pop("raw", None)
        symbol = _nonempty(converted.get("symbol"), "symbol", upper=True)
        converted["symbol"] = symbol
        result = {"symbol": symbol, "market": converted}
    return _jsonable(result)


def _validate_clock(record: dict[str, Any], filename: str) -> None:
    if record.get("record_type") != "market_clock" or record.get("schema_version") != 1:
        raise ValueError("Invalid research market clock type/schema")
    fetched, avail = _utc(record["fetched_at"]), _utc(record["available_at"])
    if avail < fetched or _history_filename(fetched) != filename:
        raise ValueError("Invalid research clock availability or partition")
    if record["clock_id"] != clock_identity(record["contract_type"], fetched):
        raise ValueError("Research clock identity mismatch")
    if not isinstance(record.get("metadata"), dict):
        raise ValueError("Invalid research clock metadata")
    rows = record["rows"]
    if not isinstance(rows, list) or not all(isinstance(r, dict) for r in rows):
        raise ValueError("Invalid clock rows")
    symbols = []
    f_known = s_known = 0
    for row in rows:
        market = row.get("market")
        if not isinstance(market, dict):
            raise ValueError("Invalid clock market row")
        symbol = _nonempty(row.get("symbol"), "symbol", upper=True)
        if market.get("symbol") != symbol or row.get("symbol") != symbol:
            raise ValueError("Clock market symbol mismatch")
        symbols.append(symbol)
        f_known += _finite_number(market.get("futures_imbalance_4h"))
        s_known += _finite_number(market.get("spot_imbalance_4h"))
    n = record.get("row_count")
    if isinstance(n, bool) or not isinstance(n, int) or n < len(rows):
        raise ValueError("Invalid clock declared row count")
    if len(symbols) != len(set(symbols)) or record.get("observed_count") != len(rows):
        raise ValueError("Duplicate or miscounted research clock rows")
    expected = "FULL" if n == len(rows) and n > 0 else "PARTIAL"
    if record.get("universe_coverage") != expected:
        raise ValueError("Invalid clock universe coverage")
    if record.get("flow_coverage") != {"f_known": f_known, "s_known": s_known}:
        raise ValueError("Invalid clock flow coverage")


def _finite_number(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def _validate_history(records: list[dict[str, Any]], filename: str) -> dict[tuple[str, str, str], dict[str, Any]]:
    _validate_history_filename(filename)
    by_key: dict[tuple[str, str, str], dict[str, Any]] = {}
    clocks: dict[str, dict[str, Any]] = {}
    for record in records:
        typ = record.get("record_type")
        cid = _hex_id(record.get("clock_id"), "clock_id")
        if typ == "market_clock":
            _validate_clock(record, filename)
            key = cid, typ, ""
            clocks[cid] = record
        elif typ == "market_decisions":
            stage = record.get("stage")
            if record.get("schema_version") != 1 or not isinstance(stage, str) or not _STAGE.fullmatch(stage):
                raise ValueError("Invalid research decision stage/schema")
            if not isinstance(record.get("decisions"), (list, dict)):
                raise ValueError("Research decisions must be a list or object")
            if _history_filename(record["fetched_at"]) != filename:
                raise ValueError("Research decision partition mismatch")
            _utc(record["decided_at"])
            key = cid, typ, stage
        else:
            raise ValueError("Unknown research history record type")
        if key in by_key:
            raise ValueError("Duplicate record within research partition")
        by_key[key] = record
    for record in records:
        if record["record_type"] != "market_decisions":
            continue
        clock = clocks.get(record["clock_id"])
        if clock is None or record["fetched_at"] != clock["fetched_at"]:
            raise ValueError("Research decisions lack their market clock")
        if _utc(record["decided_at"]) < _utc(clock["available_at"]):
            raise ValueError("Research decisions precede observed-market availability")
        _check_decision_symbols(record["decisions"], clock)
        if record["stage"] == "native_outcomes":
            _check_native_roster(record["decisions"], clock)
    return by_key


def _check_decision_symbols(decisions: list | dict, clock: dict[str, Any]) -> None:
    # Dict payloads may be module-level summaries as well as a symbol map.
    # A list with explicit per-symbol decisions is checked against the roster.
    if isinstance(decisions, list):
        roster = {r["symbol"] for r in clock["rows"]}
        for decision in decisions:
            if not isinstance(decision, dict):
                raise ValueError("Each research decision must be an object")
            if "symbol" in decision and _nonempty(decision["symbol"], "decision symbol", upper=True) not in roster:
                raise ValueError("Research decision refers to an unobserved symbol")



def _check_native_roster(decisions: list | dict, clock: dict[str, Any]) -> None:
    if (clock["contract_type"] != "PERPETUAL" or clock["universe_coverage"] != "FULL"
            or not isinstance(decisions, dict) or not isinstance(decisions.get("symbols"), list)):
        raise ValueError("Native outcome stage requires a full observed perpetual roster")
    roster = {r["symbol"] for r in clock["rows"]}
    seen = set()
    for item in decisions["symbols"]:
        if not isinstance(item, dict) or not isinstance(item.get("symbol"), str):
            raise ValueError("Invalid native outcome symbol")
        symbol = item["symbol"]
        if symbol not in roster:
            raise ValueError("Native outcome refers to an unobserved symbol")
        if symbol in seen:
            raise ValueError("Duplicate native outcome symbol")
        seen.add(symbol)
    if "selected_count" in decisions and (type(decisions["selected_count"]) is not int
            or decisions["selected_count"] != len(seen)):
        raise ValueError("Native outcome selected_count mismatch")

def _history_sort(record: dict[str, Any]) -> tuple:
    return (_utc(record["fetched_at"]), record["clock_id"],
            0 if record["record_type"] == "market_clock" else 1,
            record.get("stage", ""))


_P1_STATES = frozenset({"P1_ENTRY", "P1_REVERSAL", "P1_CANCEL"})


def _p1_intent(state, episode, side, clock_id, intent):
    """Strict, sealed metadata: a reservation does not establish a fill."""
    if state not in _P1_STATES:
        if state not in {"WATCH", "EARLY", "CONFIRMED"}:
            raise ValueError("Unknown delivery claim state")
        if intent is not None:
            raise ValueError("Intent is reserved for P1 delivery claims")
        return None
    if clock_id is not None or side not in {"LONG", "SHORT"} or not isinstance(intent, Mapping):
        raise ValueError("P1 claim must have explicit intent and no research clock")
    allowed = {"event_key_sha256", "contract_type", "decision_id", "message_sha256", "action",
               "source_poll_hash", "quote_event_ms", "entry_reference", "generation"}
    required = {"event_key_sha256", "contract_type", "decision_id", "message_sha256", "action", "generation"}
    if not required <= set(intent) <= allowed:
        raise ValueError("Incomplete or unsafe P1 intent")
    data = dict(intent)
    base = _hex_id(data["event_key_sha256"], "event_key_sha256")
    generation = data["generation"]
    if type(generation) is not int or not 0 <= generation <= 2:
        raise ValueError("Invalid P1 delivery generation")
    expected = base if generation == 0 else hashlib.sha256(f"{base}|{generation}".encode()).hexdigest()
    if expected != episode or data["action"] != state:
        raise ValueError("P1 intent identity mismatch")
    _hex_id(data["message_sha256"], "message_sha256")
    if not isinstance(data["decision_id"], str) or not re.fullmatch(r"[a-f0-9]{32}", data["decision_id"]):
        raise ValueError("Invalid P1 decision_id")
    if not isinstance(data["contract_type"], str) or not re.fullmatch(r"[A-Z_]{1,32}", data["contract_type"]):
        raise ValueError("Invalid P1 contract_type")
    if "source_poll_hash" in data:
        _hex_id(data["source_poll_hash"], "source_poll_hash")
    if "quote_event_ms" in data and (type(data["quote_event_ms"]) is not int or data["quote_event_ms"] <= 0):
        raise ValueError("Invalid P1 quote time")
    if "entry_reference" in data and (type(data["entry_reference"]) not in (int,float) or not math.isfinite(data["entry_reference"]) or data["entry_reference"] <= 0):
        raise ValueError("Invalid conditional P1 quote price")
    if state != "P1_CANCEL" and not {"quote_event_ms", "entry_reference"} <= set(data):
        raise ValueError("P1 entry/reversal intent missing conditional quote")
    return data


def _validate_delivery(records: list[dict[str, Any]], filename: str) -> dict[tuple[str, str], dict[str, Any]]:
    _validate_delivery_filename(filename)
    by_key = {}
    prepared = {}
    terminal = {}
    for record in records:
        if record.get("schema_version") != 1:
            raise ValueError("Invalid research delivery schema")
        did = _hex_id(record.get("delivery_id"), "delivery_id")
        if did[:2] + ".jsonl" != filename:
            raise ValueError("Research delivery shard mismatch")
        status = record.get("status")
        if record.get("record_type") != "research_delivery":
            raise ValueError("Invalid research delivery type")
        if status == "PREPARED":
            if did != delivery_identity(record["recipient_hash"], record["symbol"], record["side"], record["state"], record["episode"]):
                raise ValueError("Research delivery identity mismatch")
            _utc(record["prepared_at"])
            if record.get("clock_id") is not None:
                _hex_id(record["clock_id"], "clock_id")
            _p1_intent(record["state"], record["episode"], record["side"], record.get("clock_id"), record.get("intent"))
            prepared[did] = record
            key = did, "PREPARED"
        elif status in _TERMINAL:
            _utc(record["completed_at"])
            _safe_reason(record.get("reason"))
            if "evidence" in record:
                _safe_evidence(record["evidence"])
            terminal[did] = record
            key = did, "TERMINAL"
        else:
            raise ValueError("Unknown research delivery state")
        if key in by_key:
            raise ValueError("Duplicate lifecycle event in research delivery shard")
        by_key[key] = record
    for did, record in terminal.items():
        first = prepared.get(did)
        if first is None or _utc(record["completed_at"]) < _utc(first["prepared_at"]):
            raise ValueError("Research delivery terminal lacks a valid PREPARED claim")
    return by_key


def _delivery_sort(record: dict[str, Any]) -> tuple:
    return (record["delivery_id"], 0 if record["status"] == "PREPARED" else 1)


def _merge_records(remote: dict, local: dict) -> list[dict[str, Any]]:
    merged = dict(remote)
    for key, record in local.items():
        previous = merged.get(key)
        if previous is not None and _canonical(previous) != _canonical(record):
            raise ValueError(f"Conflicting immutable research records: {key}")
        merged[key] = record
    return list(merged.values())


def read_history_partition(path: Path) -> list[dict[str, Any]]:
    """Read one sealed UTC-hour partition, validating decisions against clocks."""
    path = Path(path)
    records = _read_partition(path, compressed=True)
    _validate_history(records, path.name)
    return records


def merge_history_partition(local: Path, remote: Path) -> bytes:
    if local.name != remote.name:
        raise ValueError("Research partition filenames must match")
    a = _validate_history(_read_partition(remote, compressed=True), remote.name)
    b = _validate_history(_read_partition(local, compressed=True), local.name)
    records = sorted(_merge_records(a, b), key=_history_sort)
    _validate_history(records, local.name)
    return _encode_partition(records, compressed=True)


def merge_history_files(source: Path, target: Path) -> dict[str, bytes]:
    # Only source partitions need writing. Validate source and any overlapping
    # target partition; untouched remote-only partitions remain immutable.
    from filecmp import cmp
    history_paths(target)  # reject malformed names in strict mode
    result = {}
    for local in history_paths(source):
        remote = target / local.name
        if remote.exists() and cmp(local, remote, shallow=False):
            # Unchanged archives are not read/decompressed merely to merge a
            # later clock. Readers still validate on access.
            continue
        result[local.name] = merge_history_partition(local, remote)
    return result


def read_delivery_shard(path: Path) -> list[dict[str, Any]]:
    """Read and validate a critical delivery shard (also for remote pre-POST guard)."""
    path = Path(path)
    records = _read_partition(path, compressed=False)
    _validate_delivery(records, path.name)
    return records


def merge_delivery_shard(local: Path, remote: Path) -> bytes:
    """Prepare an immutable union; never accept conflicting lifecycle events."""
    local, remote = Path(local), Path(remote)
    if local.name != remote.name:
        raise ValueError("Research delivery shard filenames must match")
    a = _validate_delivery(read_delivery_shard(remote), remote.name)
    b = _validate_delivery(read_delivery_shard(local), local.name)
    records = sorted(_merge_records(a, b), key=_delivery_sort)
    _validate_delivery(records, local.name)
    return _encode_partition(records, compressed=False)


def merge_delivery_files(source: Path, target: Path) -> dict[str, bytes]:
    # Validate all critical shards, including remote-only ones before any writes.
    local = {p.name: p for p in delivery_paths(source)}
    remote = {p.name: p for p in delivery_paths(target)}
    result = {}
    for name in sorted(set(local) | set(remote)):
        a = _validate_delivery(_read_partition(remote.get(name, target / name), compressed=False), name)
        b = _validate_delivery(_read_partition(local.get(name, source / name), compressed=False), name)
        records = sorted(_merge_records(a, b), key=_delivery_sort)
        _validate_delivery(records, name)
        if name in local:
            content = _encode_partition(records, compressed=False)
            if name not in remote or remote[name].read_bytes() != content:
                result[name] = content
    return result


class ResearchHistory:
    """Compact, immutable research evidence plus durable local delivery claims."""

    def __init__(self, data_dir: Path):
        self.data_dir = Path(data_dir)
        self.directory = self.data_dir / HISTORY_DIRECTORY
        self.delivery_directory = self.data_dir / DELIVERY_DIRECTORY
        self._locations: dict[str, str] = {}

    def record_clock(self, contract_type: str, fetched_at: datetime | str,
                     available_at: datetime | str, rows: Iterable[Any], *,
                     row_count: int | None = None, source_health: Any = None,
                     source_poll_hash: str | None = None,
                     metadata: Mapping[str, Any] | None = None) -> str:
        fetched, available = _iso(fetched_at), _iso(available_at)
        if _utc(available) < _utc(fetched):
            raise ValueError("Market clock availability precedes fetch")
        contract = _nonempty(contract_type, "contract_type", upper=True)
        cid = clock_identity(contract, fetched)
        normalized = [_market_row(row) for row in rows]
        if len({r["symbol"] for r in normalized}) != len(normalized):
            raise ValueError("Duplicate symbol in observed market clock")
        declared = len(normalized) if row_count is None else row_count
        if isinstance(declared, bool) or not isinstance(declared, int) or declared < len(normalized):
            raise ValueError("Declared market row_count is smaller than observed count")
        record = _seal({
            "record_type": "market_clock", "schema_version": 1,
            "clock_id": cid, "contract_type": contract,
            "fetched_at": fetched, "available_at": available,
            "row_count": declared, "observed_count": len(normalized),
            "universe_coverage": "FULL" if declared == len(normalized) and declared else "PARTIAL",
            "source_health": source_health, "source_poll_hash": source_poll_hash,
            "metadata": dict(metadata or {}),
            "flow_coverage": {
                "f_known": sum(_finite_number(r["market"].get("futures_imbalance_4h")) for r in normalized),
                "s_known": sum(_finite_number(r["market"].get("spot_imbalance_4h")) for r in normalized),
            },
            "rows": normalized,
        })
        filename = _history_filename(fetched)
        path = self.directory / filename
        ensure_state_schema(self.data_dir, create=True)
        with _directory_lock(self.directory):
            records = _read_partition(path, compressed=True)
            index = _validate_history(records, filename)
            key = cid, "market_clock", ""
            previous = index.get(key)
            if previous is not None:
                if _canonical(previous) != _canonical(record):
                    raise ValueError("Conflicting immutable market clock")
            else:
                records.append(record)
                records.sort(key=_history_sort)
                _validate_history(records, filename)
                atomic_bytes(path, _encode_partition(records, compressed=True))
        self._locations[cid] = filename
        return cid

    def _find_clock_partition(self, cid: str) -> str:
        _hex_id(cid, "clock_id")
        known = self._locations.get(cid)
        if known is not None:
            return known
        for path in reversed(history_paths(self.directory)):
            records = _read_partition(path, compressed=True)
            index = _validate_history(records, path.name)
            if (cid, "market_clock", "") in index:
                self._locations[cid] = path.name
                return path.name
        raise ValueError("Unknown research market clock")

    def clock_partition_path(self, clock_id: str) -> Path:
        """Locate the archive partition containing an immutable clock."""
        return self.directory / self._find_clock_partition(clock_id)

    def record_decisions(self, clock_id: str, decisions: list | dict, *,
                         decided_at: datetime | str, stage: str = "decision") -> bool:
        if not isinstance(stage, str) or not _STAGE.fullmatch(stage):
            raise ValueError("Invalid research decision stage")
        if not isinstance(decisions, (list, dict)):
            raise ValueError("Research decisions must be a list or object")
        filename = self._find_clock_partition(clock_id)
        path = self.directory / filename
        ensure_state_schema(self.data_dir, create=True)
        with _directory_lock(self.directory):
            records = _read_partition(path, compressed=True)
            index = _validate_history(records, filename)
            clock = index.get((clock_id, "market_clock", ""))
            if clock is None:
                raise ValueError("Research decision market clock missing")
            record = _seal({
                "record_type": "market_decisions", "schema_version": 1,
                "clock_id": clock_id, "stage": stage,
                "fetched_at": clock["fetched_at"], "decided_at": _iso(decided_at),
                "decisions": decisions,
            })
            key = clock_id, "market_decisions", stage
            previous = index.get(key)
            if previous is not None:
                if _canonical(previous) != _canonical(record):
                    raise ValueError("Conflicting immutable research decisions")
                return False
            records.append(record)
            records.sort(key=_history_sort)
            _validate_history(records, filename)
            atomic_bytes(path, _encode_partition(records, compressed=True))
        return True

    def iter_clocks(self, *, contract_type: str | None = None,
                    since: datetime | str | None = None,
                    before: datetime | str | None = None,
                    limit: int | None = None,
                    source_since: datetime | str | None = None) -> Iterator[dict[str, Any]]:
        """Fetched-time order; availability since inclusive/before exclusive.

        source_since optionally bounds source timestamps too, so bounded live
        history retrieval cannot scan years of archives during an outage.
        """
        if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit < 0):
            raise ValueError("History limit must be a nonnegative integer")
        if limit == 0:
            return
        start = _utc(since) if since is not None else None
        source_start = _utc(source_since) if source_since is not None else None
        end = _utc(before) if before is not None else None
        scope = _nonempty(contract_type, "contract_type", upper=True) if contract_type is not None else None
        paths = history_paths(self.directory)
        collected = []
        for path in (reversed(paths) if limit is not None else paths):
            hour = datetime.strptime(path.name[:-9], "%Y-%m-%d-%H").replace(tzinfo=timezone.utc)
            if source_start is not None and hour + timedelta(hours=1) <= source_start:
                if limit is not None:
                    break
                continue
            if end is not None and hour >= end:
                if limit is None:
                    break
                continue
            records = _read_partition(path, compressed=True)
            _validate_history(records, path.name)
            clocks = sorted((r for r in records if r["record_type"] == "market_clock"), key=_history_sort)
            for row in (reversed(clocks) if limit is not None else clocks):
                avail = _utc(row["available_at"])
                if ((scope is not None and row["contract_type"] != scope)
                        or (start is not None and avail < start)
                        or (source_start is not None and _utc(row["fetched_at"]) < source_start)
                        or (end is not None and avail >= end)):
                    continue
                if limit is None:
                    yield row
                else:
                    collected.append(row)
                    if len(collected) >= limit:
                        yield from reversed(collected)
                        return
        if limit is not None:
            yield from reversed(collected)

    @staticmethod
    def _research_unchanged(row: dict[str, Any]) -> bool | None:
        metadata = row.get("metadata") or {}
        if "research_raw_unchanged" in metadata:
            value = metadata["research_raw_unchanged"]
            return value if type(value) is bool else None
        if metadata.get("source_scope") == "FILTERED_COINALYZE_TABLE":
            # Older runtime clocks recorded the P1 last-successful-send hash,
            # which is not the previous raw observation. A→B→A could appear
            # unchanged there after a failed B notification. Infer adjacency
            # from real raw clocks instead of trusting this legacy marker.
            return None
        value = metadata.get("coinalyze_unchanged_vs_last_poll")
        return value if type(value) is bool else None

    @staticmethod
    def _observation(row: dict[str, Any]) -> dict[str, Any]:
        return {
            "record_type": "candidate_observation", "clock_id": row["clock_id"],
            "contract_type": row["contract_type"], "fetched_at": row["fetched_at"],
            "available_at": row["available_at"], "row_count": row["row_count"],
            "watch_symbol_count": row["observed_count"],
            "universe_coverage": row["universe_coverage"],
            "source_health": row.get("source_health"),
            "source_poll_hash": row.get("source_poll_hash"),
            "symbols": row["rows"], **({"metadata": row["metadata"]} if row.get("metadata") else {}),
            **({"coinalyze_unchanged_vs_last_poll": ResearchHistory._research_unchanged(row)}
               if ResearchHistory._research_unchanged(row) is not None else {}),
        }

    def iter_observations(self, **kwargs: Any) -> Iterator[dict[str, Any]]:
        """Candidate-shape adapter for causal feature research, no invented rows."""
        for row in self.iter_clocks(**kwargs):
            yield self._observation(row)

    @staticmethod
    def _valid_anchor(row: dict[str, Any]) -> bool:
        health = row.get("source_health")
        if (row["contract_type"] != "PERPETUAL"
                or row["universe_coverage"] != "FULL"
                or (isinstance(health, dict) and health.get("status") is not None
                    and str(health["status"]).upper() not in ("OK", "RECOVERED_FLOW"))
                or ResearchHistory._research_unchanged(row) is True
                or row["observed_count"] < 20):
            return False
        # ESS anchor calibration uses individually adequate S/Chg24/cap
        # populations. Requiring all F/OI/volume fields jointly would turn an
        # early position score into a different, stricter sample.
        spot = changes = caps = 0
        for item in row["rows"]:
            market = item["market"]
            s, chg, cap = (market.get(k) for k in ("spot_imbalance_4h", "chg24_pct", "market_cap_usd"))
            spot += bool(_finite_number(s) and abs(s) <= 100)
            changes += bool(_finite_number(chg) and chg > -100)
            caps += bool(_finite_number(cap) and cap > 0)
        return all(n >= 20 and n / row["observed_count"] >= .70 for n in (spot, changes, caps))

    def iter_anchor_observations(self, *, contract_type: str, before: datetime | str,
                                 since: datetime | str, limit: int = 40) -> Iterator[dict[str, Any]]:
        """First valid full observation per completed UTC 4h source-time bucket.

        The source clock must be inside [since, before), calibration-effective
        availability max(actual, fetch+5min) strictly before the cutoff, and the
        entire bucket containing before is excluded.
        Search latest completed buckets backwards, reading each bucket's hours
        in chronological order only until its first usable observation.
        """
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
            raise ValueError("Anchor limit must be a nonnegative integer")
        if not limit:
            return
        start, cutoff = _utc(since), _utc(before)
        if start >= cutoff:
            return
        scope = _nonempty(contract_type, "contract_type", upper=True)

        def bucket(t: datetime) -> datetime:
            return t.replace(hour=(t.hour // 4) * 4, minute=0, second=0, microsecond=0)

        current_bucket = bucket(cutoff)
        by_bucket: dict[datetime, list[Path]] = {}
        for path in history_paths(self.directory):
            hour = datetime.strptime(path.name[:-9], "%Y-%m-%d-%H").replace(tzinfo=timezone.utc)
            anchor_bucket = bucket(hour)
            if anchor_bucket >= current_bucket or hour + timedelta(hours=1) <= start:
                continue
            by_bucket.setdefault(anchor_bucket, []).append(path)
        # Match early._distinct_history on the actual ordered raw sequence,
        # not on the sparse returned anchor subset. An unchanged first row
        # may be followed by the true first distinct row in the same bucket.
        from functools import lru_cache
        from .early import _normalize_snapshot

        ordered_paths = sorted(path for paths in by_bucket.values() for path in paths)
        path_buckets = {path: key for key, paths in by_bucket.items() for path in paths}

        @lru_cache(maxsize=12)
        def raw_clocks(path: Path) -> list[dict[str, Any]]:
            records = _read_partition(path, compressed=True)
            _validate_history(records, path.name)
            # Keep only clocks; large decision payloads are not needed for
            # deduplication. Bounded LRU avoids retaining 14 days of data.
            return sorted((r for r in records if r["record_type"] == "market_clock"), key=_history_sort)

        def structural(row: dict[str, Any]) -> bool:
            health = row.get("source_health")
            return (row["contract_type"] == scope == "PERPETUAL"
                    and row["universe_coverage"] == "FULL" and row["observed_count"] >= 20
                    and not (isinstance(health, dict) and health.get("status") is not None
                        and str(health["status"]).upper() not in ("OK", "RECOVERED_FLOW"))
                    and self._research_unchanged(row) is not True
                    and start <= _utc(row["fetched_at"]) < cutoff
                    and _utc(row["available_at"]) < cutoff)

        def same_content(a: dict[str, Any] | None, b: dict[str, Any]) -> bool:
            # Source hash alone is not sufficient; match the normalized raw
            # numeric rows used by the frozen research implementation.
            if a is None or not isinstance(b.get("source_poll_hash"), str) or not b["source_poll_hash"]:
                return False
            if a.get("source_poll_hash") != b["source_poll_hash"]:
                return False
            af, _ = _normalize_snapshot(self._observation(a))
            bf, _ = _normalize_snapshot(self._observation(b))
            return af is not None and bf is not None and af.rows == bf.rows

        def predecessor(anchor_bucket: datetime) -> dict[str, Any] | None:
            # An earlier accepted raw content can be represented by its most
            # recent equal duplicate: the previous-distinct content is the
            # same. Usually this requires only the final hour of the prior
            # bucket. Provider-marked unchanged/degraded rows are skipped.
            for path in reversed(ordered_paths):
                if path_buckets[path] >= anchor_bucket:
                    continue
                for row in reversed(raw_clocks(path)):
                    if structural(row):
                        return row
            return None

        collected = []
        for anchor_bucket in sorted(by_bucket, reverse=True):
            usable = None
            previous = None
            predecessor_checked = False
            for path in sorted(by_bucket[anchor_bucket]):
                for row in raw_clocks(path):
                    if not structural(row):
                        continue
                    if not predecessor_checked:
                        # No hash means no content deduplication for legacy
                        # snapshots; avoid unnecessary older partition IO.
                        if isinstance(row.get("source_poll_hash"), str) and row["source_poll_hash"]:
                            previous = predecessor(anchor_bucket)
                        predecessor_checked = True
                    duplicate = same_content(previous, row)
                    previous = row
                    if duplicate:
                        continue
                    fetched = _utc(row["fetched_at"])
                    effective = max(_utc(row["available_at"]), fetched + timedelta(minutes=5))
                    if effective < cutoff and self._valid_anchor(row):
                        usable = row
                        break
                if usable is not None:
                    break
            if usable is not None:
                collected.append(usable)
                if len(collected) >= limit:
                    break
        for row in reversed(collected):
            # This flag belongs only to the in-memory adapter, never to the
            # immutable record or its hash. The reference iterator already
            # checked actual intervening clocks, so early must not deduplicate
            # the sparse anchor series a second time.
            yield {**self._observation(row), "_ess_anchor_verified": True}

    def iter_decisions(self, *, clock_id: str | None = None,
                       stage: str | None = None) -> Iterator[dict[str, Any]]:
        paths = ([self.directory / self._find_clock_partition(clock_id)]
                 if clock_id is not None else history_paths(self.directory))
        for path in paths:
            records = _read_partition(path, compressed=True)
            _validate_history(records, path.name)
            for record in records:
                if record["record_type"] != "market_decisions":
                    continue
                if clock_id is not None and record["clock_id"] != clock_id:
                    continue
                if stage is not None and record["stage"] != stage:
                    continue
                yield record

    def prepare_delivery(self, recipient_hash: str, symbol: str, side: str,
                         state: str, episode: Any, *, prepared_at: datetime | str | None = None,
                         clock_id: str | None = None, intent: Mapping[str, Any] | None = None) -> str | None:
        """Create an exclusive local claim; None means never resend this episode."""
        did = delivery_identity(recipient_hash, symbol, side, state, episode)
        intent = _p1_intent(str(state).upper(), str(episode), str(side).upper(), clock_id, intent)
        if clock_id is not None:
            _hex_id(clock_id, "clock_id")
        filename = did[:2] + ".jsonl"
        path = self.delivery_directory / filename
        ensure_state_schema(self.data_dir, create=True)
        # Serialize new claims with critical journal maintenance (rearm,
        # pruning and target merge). Maintain root -> delivery lock order.
        with _directory_lock(self.data_dir), _directory_lock(self.delivery_directory):
            records = _read_partition(path, compressed=False)
            index = _validate_delivery(records, filename)
            if (did, "PREPARED") in index:
                return None
            record = _seal({
                "record_type": "research_delivery", "schema_version": 1,
                "delivery_id": did, "status": "PREPARED",
                "recipient_hash": _recipient_hash(recipient_hash), "symbol": _nonempty(symbol, "symbol", upper=True),
                "side": _nonempty(side, "side", upper=True), "state": _nonempty(state, "state", upper=True),
                "episode": _nonempty(episode, "episode"), "clock_id": clock_id,
                "prepared_at": _iso(prepared_at, default_now=True),
                **({"intent": intent} if intent is not None else {}),
            })
            records.append(record)
            records.sort(key=_delivery_sort)
            _validate_delivery(records, filename)
            atomic_bytes(path, _encode_partition(records, compressed=False))
        return did

    def finish_delivery(self, delivery_id: str, status: str, *,
                        completed_at: datetime | str | None = None, reason: str | None = None,
                        evidence: Mapping[str, Any] | None = None) -> bool:
        did = _hex_id(delivery_id, "delivery_id")
        status = _nonempty(status, "status", upper=True)
        if status not in _TERMINAL:
            raise ValueError("Terminal delivery status must be SENT, UNKNOWN or REJECT")
        reason = _safe_reason(reason)
        sanitized_evidence = _safe_evidence(evidence)
        filename = did[:2] + ".jsonl"
        path = self.delivery_directory / filename
        ensure_state_schema(self.data_dir, create=True)
        with _directory_lock(self.delivery_directory):
            records = _read_partition(path, compressed=False)
            index = _validate_delivery(records, filename)
            if (did, "PREPARED") not in index:
                raise ValueError("Cannot finish an unprepared delivery")
            previous = index.get((did, "TERMINAL"))
            if previous is not None:
                if (previous["status"] != status
                        or (reason is not None and previous.get("reason") != reason)
                        or (evidence is not None and _canonical(previous.get("evidence")) != _canonical(sanitized_evidence))):
                    raise ValueError("Conflicting terminal research delivery status")
                return False
            record = _seal({
                "record_type": "research_delivery", "schema_version": 1,
                "delivery_id": did, "status": status,
                "completed_at": _iso(completed_at, default_now=True), "reason": reason,
                "evidence": sanitized_evidence,
            })
            records.append(record)
            records.sort(key=_delivery_sort)
            _validate_delivery(records, filename)
            atomic_bytes(path, _encode_partition(records, compressed=False))
        return True

    def adopt_remote_delivery(self, delivery_id: str, remote_shard: Path, *,
                              confirmed_unsent: bool = False) -> bool:
        """Resolve a duplicate claim discovered on the authoritative remote.

        This is only safe on a freshly created local claim, strictly before
        performing any POST. A PREPARED marker that might have been sent is
        never overwritten. The caller must attest it has not sent anything.
        """
        if confirmed_unsent is not True:
            raise ValueError("Remote claim adoption requires confirmed unsent local claim")
        did = _hex_id(delivery_id, "delivery_id")
        filename = did[:2] + ".jsonl"
        remote_shard = Path(remote_shard)
        if remote_shard.name != filename:
            raise ValueError("Remote delivery shard does not match delivery identity")
        remote = read_delivery_shard(remote_shard)
        authoritative = [r for r in remote if r["delivery_id"] == did]
        remote_index = _validate_delivery(authoritative, filename)
        if (did, "PREPARED") not in remote_index:
            raise ValueError("Authoritative remote PREPARED claim missing")
        path = self.delivery_directory / filename
        ensure_state_schema(self.data_dir, create=True)
        with _directory_lock(self.delivery_directory):
            local = _read_partition(path, compressed=False)
            local_index = _validate_delivery(local, filename)
            if (did, "PREPARED") not in local_index or (did, "TERMINAL") in local_index:
                raise ValueError("Local claim is not an unsent PREPARED delivery")
            merged = [r for r in local if r["delivery_id"] != did] + authoritative
            merged.sort(key=_delivery_sort)
            _validate_delivery(merged, filename)
            if _canonical(local) == _canonical(merged):
                return False
            atomic_bytes(path, _encode_partition(merged, compressed=False))
        return True

    def delivery_record(self, delivery_id: str) -> dict[str, Any] | None:
        """Latest immutable record, including terminal reason (no write)."""
        did = _hex_id(delivery_id, "delivery_id")
        path = self.delivery_directory / (did[:2] + ".jsonl")
        index = _validate_delivery(_read_partition(path, compressed=False), path.name)
        return index.get((did, "TERMINAL"), index.get((did, "PREPARED")))

    def delivery_status(self, delivery_id: str) -> str | None:
        record = self.delivery_record(delivery_id)
        return record["status"] if record is not None else None

    def iter_deliveries(self) -> Iterator[dict[str, Any]]:
        for path in delivery_paths(self.delivery_directory):
            records = _read_partition(path, compressed=False)
            _validate_delivery(records, path.name)
            yield from records
