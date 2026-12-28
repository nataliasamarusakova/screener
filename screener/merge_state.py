#!/usr/bin/env python3
"""Safely merge append-only scanner state from a runner with branch state.

Run with ``python -m screener.merge_state --help``.

The scanner's JSONL files are append-oriented. Git's line-based merge can
conflict when two independent runs append to the same file, so this helper
merges records by their domain identity and validates snapshot integrity before
writing the combined state. It never discards conflicting records silently.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .observation import reconcile

JSONL_FILES = ("snapshots.jsonl", "market_rows.jsonl", "notifications.jsonl")


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _read_jsonl(path: Path, *, strict_tail: bool = False) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    raw = path.read_bytes()
    lines = raw.splitlines()
    records: list[dict[str, Any]] = []
    for index, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            item = json.loads(line.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            # Snapshot/row tails can be discarded because the snapshot manifest
            # and hash validate the complete observation. Notification tails are
            # critical external-side-effect markers: a partial final record may
            # follow a Telegram-accepted POST, so strict_tail must fail closed.
            is_unterminated_tail = index == len(lines) and not raw.endswith(b"\n")
            if is_unterminated_tail and not strict_tail:
                break
            raise ValueError(f"Invalid JSONL record {path}:{index}: {exc}") from exc
        if not isinstance(item, dict):
            raise ValueError(f"JSONL record must be an object: {path}:{index}")
        records.append(item)
    return records


def _write_atomic(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_name, path)
    except Exception:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


def _record_time(record: dict[str, Any], field: str, source: str) -> datetime:
    raw = record.get(field)
    try:
        value = datetime.fromisoformat(str(raw))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid {field!r} timestamp in {source}: {raw!r}") from exc
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _merge_snapshots(remote: list[dict[str, Any]], local: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_id: dict[str, dict[str, Any]] = {}
    for record in [*remote, *local]:
        snapshot_id = str(record.get("snapshot_id") or "")
        if not snapshot_id:
            raise ValueError("Snapshot manifest is missing snapshot_id")
        previous = by_id.get(snapshot_id)
        if previous is not None and _canonical(previous) != _canonical(record):
            raise ValueError(f"Conflicting snapshot manifests for snapshot_id={snapshot_id}")
        by_id[snapshot_id] = record
    return sorted(
        by_id.values(),
        key=lambda row: (_record_time(row, "fetched_at", "snapshots.jsonl"), str(row["snapshot_id"])),
    )


def _snapshot_hash(contract_type: str, rows: list[dict[str, Any]]) -> str:
    normalized = []
    for row in rows:
        item = dict(row)
        item.pop("raw", None)
        normalized.append(item)
    normalized.sort(key=lambda item: (str(item.get("symbol", "")), _canonical(item)))
    payload = {"contract_type": contract_type, "rows": normalized}
    return hashlib.sha256(_canonical(payload).encode("utf-8")).hexdigest()


def _merge_market_rows(
    remote: list[dict[str, Any]], local: list[dict[str, Any]], manifests: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    by_snapshot_symbol: dict[tuple[str, str], dict[str, Any]] = {}
    order_by_record: dict[tuple[str, str], int] = {}
    for source_index, record in enumerate([*remote, *local]):
        snapshot_id = str(record.get("snapshot_id") or "")
        symbol = str(record.get("symbol") or "")
        data = record.get("data")
        if not snapshot_id or not symbol or not isinstance(data, dict) or str(data.get("symbol") or "") != symbol:
            raise ValueError("Invalid market_rows.jsonl record; refusing to merge partial or malformed state")
        key = (snapshot_id, symbol)
        previous = by_snapshot_symbol.get(key)
        if previous is not None and _canonical(previous) != _canonical(record):
            raise ValueError(f"Conflicting market rows for snapshot={snapshot_id}, symbol={symbol}")
        if previous is None:
            by_snapshot_symbol[key] = record
            order_by_record[key] = source_index

    manifest_ids = {str(item["snapshot_id"]) for item in manifests}
    orphaned_snapshots = {snapshot_id for snapshot_id, _symbol in by_snapshot_symbol} - manifest_ids
    if orphaned_snapshots:
        # Store writes all market rows first and the manifest last. A killed
        # process can leave a complete-but-uncommitted row batch; discard it,
        # as Store._history_index() does, rather than blocking notifications.
        for key in [key for key in by_snapshot_symbol if key[0] in orphaned_snapshots]:
            by_snapshot_symbol.pop(key, None)
            order_by_record.pop(key, None)

    manifest_order = {str(item["snapshot_id"]): idx for idx, item in enumerate(manifests)}
    grouped: dict[str, list[dict[str, Any]]] = {}
    for (snapshot_id, _symbol), record in by_snapshot_symbol.items():
        grouped.setdefault(snapshot_id, []).append(record)

    # Preserve source order inside a snapshot; order distinct snapshots by their
    # manifest timestamps so per-symbol history remains chronological.
    merged: list[dict[str, Any]] = []
    ordered_snapshot_ids = sorted(
        grouped,
        key=lambda sid: (manifest_order.get(sid, len(manifest_order)), sid),
    )
    for snapshot_id in ordered_snapshot_ids:
        merged.extend(sorted(
            grouped[snapshot_id],
            key=lambda record: order_by_record[(snapshot_id, str(record["symbol"]))],
        ))

    rows_by_id: dict[str, list[dict[str, Any]]] = {}
    for record in merged:
        rows_by_id.setdefault(str(record["snapshot_id"]), []).append(record["data"])
    for manifest in manifests:
        snapshot_id = str(manifest["snapshot_id"])
        rows = rows_by_id.get(snapshot_id, [])
        expected_count = int(manifest.get("row_count", -1))
        contract_type = str(manifest.get("contract_type") or "")
        expected_hash = str(manifest.get("snapshot_hash") or "")
        if len(rows) != expected_count:
            raise ValueError(
                f"Snapshot {snapshot_id} has {len(rows)} merged rows; manifest expects {expected_count}"
            )
        if not contract_type or not expected_hash or _snapshot_hash(contract_type, rows) != expected_hash:
            raise ValueError(f"Merged rows fail snapshot hash validation for snapshot_id={snapshot_id}")
    return merged


def _merge_notifications(remote: list[dict[str, Any]], local: list[dict[str, Any]]) -> list[dict[str, Any]]:
    unique: dict[str, tuple[int, dict[str, Any]]] = {}
    for index, record in enumerate([*remote, *local]):
        identity = _canonical(record)
        unique.setdefault(identity, (index, record))
    records = list(unique.values())
    records.sort(key=lambda pair: (_record_time(pair[1], "sent_at", "notifications.jsonl"), pair[0]))
    return [record for _, record in records]


def _read_poll_state(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"schema_version": 1, "contracts": {}}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Unreadable poll state file: {path}") from exc
    if not isinstance(value, dict) or not isinstance(value.get("contracts"), dict):
        raise ValueError(f"Invalid poll state schema: {path}")
    return value


def _merge_poll_state(remote_path: Path, local_path: Path) -> str:
    remote = _read_poll_state(remote_path)
    local = _read_poll_state(local_path)
    contracts: dict[str, dict[str, Any]] = {}
    for source in (remote.get("contracts", {}), local.get("contracts", {})):
        for contract, state in source.items():
            if not isinstance(state, dict):
                raise ValueError(f"Invalid poll state for contract {contract!r}")
            previous = contracts.get(str(contract))
            if previous is None:
                contracts[str(contract)] = dict(state)
                continue
            new_at = _record_time({"polled_at": state.get("polled_at")}, "polled_at", "poll_state.json")
            old_at = _record_time({"polled_at": previous.get("polled_at")}, "polled_at", "poll_state.json")
            if new_at == old_at and _canonical(state) != _canonical(previous):
                raise ValueError(
                    f"Conflicting poll states for contract {contract!r} at the same polled_at timestamp"
                )
            if new_at > old_at:
                contracts[str(contract)] = dict(state)
    merged: dict[str, Any] = {"schema_version": 1, "contracts": contracts}
    for cooldown_key in ("binance_cooldown_until", "binance_spot_cooldown_until"):
        cooldowns = [
            state[cooldown_key]
            for state in (remote, local)
            if state.get(cooldown_key)
        ]
        if cooldowns:
            latest = max(
                cooldowns,
                key=lambda raw: _record_time(
                    {cooldown_key: raw}, cooldown_key, "poll_state.json"
                ),
            )
            merged[cooldown_key] = latest

    return _canonical(merged) + "\n"



def _monthly_record_timestamp(record: dict[str, Any], *, record_type: str) -> datetime:
    field = ("evaluated_at" if record_type == "evaluation" else
             "rejected_at" if record_type == "pre_send_rejection" else "event_at")
    value = record.get(field)
    if value is None and record_type == "outcome":
        value = record.get("as_of_1h_open_time_ms")
    return _record_time({field: value}, field, f"signal_{record_type}s")


def _monthly_identity(record: dict[str, Any], *, record_type: str) -> tuple[Any, ...]:
    if record_type == "evaluation":
        return (
            str(record.get("contract_type") or "").upper(),
            str(record.get("symbol") or "").upper(),
            str(record.get("scenario") or "").upper(),
            str(record.get("strategy_version") or ""),
            str(record.get("status") or "").upper(),
            record.get("last_closed_1h_open_time_ms"),
        )
    if record_type == "pre_send_rejection":
        return (
            str(record.get("contract_type") or "").upper(),
            str(record.get("event_key") or ""),
            str(record.get("recipient_key") or ""),
            str(record.get("reason") or "").upper(),
            record.get("last_closed_1h_open_time_ms"),
        )
    return (
        str(record.get("signal_id") or ""),
        str(record.get("outcome_event") or "").upper(),
        str(record.get("evaluation_horizon") or "").upper(),
        str(record.get("exit_model_version") or ""),
        record.get("as_of_1h_open_time_ms"),
    )


def _merge_monthly_append_only(
    source_dir: Path, target_dir: Path, *, record_type: str,
) -> dict[str, str]:
    """Merge independent monthly audit streams by their domain identity.

    These streams are not part of snapshot manifests or SHA-256 validation.
    Conflicting outcome identities fail closed. Evaluation and rejection identities
    collapse runner duplicates and retain the first target/remote branch copy.
    """
    filename_pattern = re.compile(r"^\d{4}-\d{2}\.jsonl$")
    records_by_key: dict[tuple[Any, ...], dict[str, Any]] = {}
    for folder in (target_dir, source_dir):
        if not folder.exists():
            continue
        for path in sorted(folder.iterdir()):
            if not path.is_file() or not filename_pattern.fullmatch(path.name):
                continue
            for record in _read_jsonl(path, strict_tail=True):
                key = _monthly_identity(record, record_type=record_type)
                identity_fields = key[:5] if record_type == "evaluation" else key[:4]
                if not all(identity_fields) or key[-1] is None:
                    raise ValueError(f"Invalid {record_type} identity in {path}: {key!r}")
                previous = records_by_key.get(key)
                if previous is not None and _canonical(previous) != _canonical(record):
                    if record_type == "outcome":
                        raise ValueError(f"Conflicting {record_type} records for identity={key!r}")
                    # Evaluation and rejection identities intentionally collapse
                    # runner-specific duplicates. Keep the first target/remote
                    # record; rejected_at and market_price may differ by runner.
                    continue
                records_by_key.setdefault(key, record)

    grouped: dict[str, list[dict[str, Any]]] = {}
    for record in records_by_key.values():
        stamp = _monthly_record_timestamp(record, record_type=record_type)
        month = f"{stamp:%Y-%m}.jsonl"
        grouped.setdefault(month, []).append(record)

    result: dict[str, str] = {}
    for month, records in grouped.items():
        records.sort(key=lambda item: (
            _monthly_record_timestamp(item, record_type=record_type),
            _canonical(_monthly_identity(item, record_type=record_type)),
        ))
        result[month] = "".join(_canonical(item) + "\n" for item in records)
    return result

def _merge_candidate_observations(source_dir: Path, target_dir: Path, *, day=None) -> dict[str, str]:
    """Merge candidate telemetry into UTC daily files; reject all non-daily journals."""
    filename_pattern = re.compile(r"^\d{4}-\d{2}-\d{2}\.jsonl$")
    records_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    for folder in (target_dir, source_dir):
        if not folder.exists():
            continue
        for path in ([folder / day] if day else sorted(folder.iterdir())):
            if not path.is_file() or path.suffix != ".jsonl":
                continue
            if not filename_pattern.fullmatch(path.name):
                raise ValueError(
                    "candidate_observations accepts only UTC daily YYYY-MM-DD.jsonl files; "
                    f"unexpected file: {path}"
                )
            try:
                datetime.strptime(path.stem, "%Y-%m-%d")
            except ValueError as exc:
                raise ValueError(f"Invalid candidate-observation daily filename: {path}") from exc
            for record in _read_jsonl(path, strict_tail=True):
                if record.get("record_type") != "candidate_observation":
                    raise ValueError(f"Unexpected record type in candidate observation journal: {path}")
                stamp = _record_time(record, "fetched_at", str(path))
                contract = str(record.get("contract_type") or "").upper()
                if (not contract or not isinstance(record.get("symbols"), list)
                        or any(not isinstance(row, dict) for row in record["symbols"])):
                    raise ValueError(f"Invalid candidate observation identity in {path}")
                if path.name != f"{stamp:%Y-%m-%d}.jsonl":
                    raise ValueError(
                        f"Candidate observation timestamp does not match UTC file date: "
                        f"{path.name} contains fetched_at={stamp.isoformat()}"
                    )
                key = (contract, stamp.isoformat())
                previous = records_by_key.get(key)
                records_by_key[key] = reconcile(previous, record) if previous is not None else record

    grouped: dict[str, list[dict[str, Any]]] = {}
    for record in records_by_key.values():
        stamp = _record_time(record, "fetched_at", "candidate_observations")
        grouped.setdefault(f"{stamp:%Y-%m-%d}.jsonl", []).append(record)
    result: dict[str, str] = {}
    for day, records in grouped.items():
        records.sort(key=lambda item: (
            _record_time(item, "fetched_at", "candidate_observations"),
            str(item.get("contract_type") or ""),
        ))
        result[day] = "".join(_canonical(item) + "\n" for item in records)
    return result


def _merge_universe_candles_1h(source_dir: Path, target_dir: Path) -> dict[str, str]:
    """Merge monthly closed-1H universe candles by (symbol, open_time_ms)."""
    filename_pattern = re.compile(r"^\d{4}-\d{2}\.jsonl$")
    records_by_key: dict[tuple[str, int], dict[str, Any]] = {}
    for folder in (target_dir, source_dir):
        if not folder.exists():
            continue
        for path in sorted(folder.iterdir()):
            if not path.is_file() or not filename_pattern.fullmatch(path.name):
                continue
            for record in _read_jsonl(path, strict_tail=True):
                symbol = str(record.get("symbol") or "").upper().strip()
                raw_open = record.get("open_time_ms")
                if not symbol or raw_open is None:
                    raise ValueError(f"Invalid universe 1H candle identity in {path}")
                key = (symbol, int(raw_open))
                previous = records_by_key.get(key)
                if previous is not None and _canonical(previous) != _canonical(record):
                    raise ValueError(f"Conflicting universe 1H candle records for identity={key!r}")
                records_by_key.setdefault(key, record)
    grouped: dict[str, list[dict[str, Any]]] = {}
    for record in records_by_key.values():
        stamp = datetime.fromtimestamp(int(record["open_time_ms"]) / 1000.0, tz=timezone.utc)
        grouped.setdefault(f"{stamp:%Y-%m}.jsonl", []).append(record)
    result: dict[str, str] = {}
    for month, records in grouped.items():
        records.sort(key=lambda item: (str(item.get("symbol") or ""), int(item.get("open_time_ms") or 0)))
        result[month] = "".join(_canonical(item) + "\n" for item in records)
    return result


def merge_state(source_dir: Path, target_dir: Path, *, isolate_analytics: bool = False) -> None:
    source_dir = Path(source_dir)
    target_dir = Path(target_dir)
    source_snapshots = _read_jsonl(source_dir / "snapshots.jsonl")
    target_snapshots = _read_jsonl(target_dir / "snapshots.jsonl")
    manifests = _merge_snapshots(target_snapshots, source_snapshots)

    source_rows = _read_jsonl(source_dir / "market_rows.jsonl")
    target_rows = _read_jsonl(target_dir / "market_rows.jsonl")
    market_rows = _merge_market_rows(target_rows, source_rows, manifests)

    source_notifications = _read_jsonl(source_dir / "notifications.jsonl", strict_tail=True)
    target_notifications = _read_jsonl(target_dir / "notifications.jsonl", strict_tail=True)
    notifications = _merge_notifications(target_notifications, source_notifications)

    source_poll = source_dir / "poll_state.json"
    target_poll = target_dir / "poll_state.json"
    poll_state_content = None
    if source_poll.exists() or target_poll.exists():
        # Validate and prepare every state file before replacing any target.
        poll_state_content = _merge_poll_state(target_poll, source_poll)

    def write_core():
        _write_atomic(target_dir / "snapshots.jsonl", "".join(_canonical(row) + "\n" for row in manifests))
        _write_atomic(target_dir / "market_rows.jsonl", "".join(_canonical(row) + "\n" for row in market_rows))
        _write_atomic(target_dir / "notifications.jsonl", "".join(_canonical(row) + "\n" for row in notifications))
        if poll_state_content is not None:
            _write_atomic(target_poll, poll_state_content)

    streams = {
        "signal_evaluations": lambda a,b: _merge_monthly_append_only(a,b,record_type="evaluation"),
        "signal_outcomes": lambda a,b: _merge_monthly_append_only(a,b,record_type="outcome"),
        "pre_send_rejections": lambda a,b: _merge_monthly_append_only(a,b,record_type="pre_send_rejection"),
        "candidate_observations": _merge_candidate_observations,
        "universe_candles_1h": _merge_universe_candles_1h,
    }
    prepared = {}
    if isolate_analytics:
        write_core()
    def quarantine(name, paths, exc):
        import base64
        files = {str(f.relative_to(source_dir / name)): base64.b64encode(f.read_bytes()).decode("ascii")
                 for f in paths if f.is_file()}
        # Temporary runner paths and branch paths change across Git retries.
        error = str(exc)
        for root in (source_dir, target_dir):
            error = error.replace(str(root / name) + os.sep, name + "/")
        payload = _canonical({"stream": name, "error": error, "encoding": "base64", "files": files})
        digest = hashlib.sha256(payload.encode()).hexdigest()
        _write_atomic(target_dir / "analytics_conflicts" / (digest + ".json"), payload + "\n")
        print(f"::warning::Analytics merge isolated: {name}: {exc}")

    for name, merge in streams.items():
        if isolate_analytics and name == "candidate_observations":
            # Days have disjoint UTC identities. Bound memory and failure scope to one day.
            for path in sorted((source_dir / name).glob("*.jsonl")):
                if not path.is_file():
                    continue
                target = target_dir / name / path.name
                try:
                    files = merge(source_dir / name, target_dir / name, day=path.name)
                except (ValueError, OverflowError) as exc:
                    quarantine(name, [path], exc)
                    continue
                content = files.get(path.name)
                if content is not None and (not target.exists() or target.read_bytes() != content.encode()):
                    _write_atomic(target, content)
            continue
        try:
            prepared[name] = merge(source_dir / name, target_dir / name)
        except (ValueError, OverflowError, OSError) as exc:
            if not isolate_analytics:
                raise
            quarantine(name, sorted((source_dir / name).rglob("*.jsonl")), exc)
    if not isolate_analytics:
        write_core()
    for name, files in prepared.items():
        for filename, content in files.items():
            _write_atomic(target_dir / name / filename, content)
    if isolate_analytics:
        for path in (source_dir / "analytics_conflicts").glob("*.json"):
            _write_atomic(target_dir / "analytics_conflicts" / path.name, path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path, help="Runner state captured before git reset")
    parser.add_argument("--target", required=True, type=Path, help="Latest branch data directory")
    parser.add_argument("--isolate-analytics", action="store_true")
    args = parser.parse_args()
    merge_state(args.source, args.target, isolate_analytics=args.isolate_analytics)


if __name__ == "__main__":
    main()
