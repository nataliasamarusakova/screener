from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import tempfile
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable

from .models import MarketRow
from .state_schema import ensure_state_schema
from .history import ResearchHistory, _directory_lock
from .observation import (reconcile, candidate_paths, candidate_identity, hourly_name,
                          validate_partition, MAX_CANDIDATE_BYTES)

log = logging.getLogger(__name__)

_NOTIFICATION_LIFECYCLE_STATES = {"ACTIVE", "CANCELLED", "REVERSED"}
_NOTIFICATION_QUERY_STATES = _NOTIFICATION_LIFECYCLE_STATES | {"SENT"}


class Store:
    """Persistent storage for snapshots, market rows, notifications and poll state.

    A snapshot manifest is appended only after all of its market-row records have
    been written. The manifest therefore acts as the commit marker: incomplete
    row batches left by an interrupted process are ignored by history queries.
    GitHub Actions serializes scanner runs and commits data/ JSONL files to the
    workflow's current branch, so no dedicated state branch is required.
    """

    def __init__(self, data_dir: Path, *, create_files: bool = True) -> None:
        self.data_dir = Path(data_dir)
        ensure_state_schema(self.data_dir,create=create_files,validate_tree=True)
        if create_files:
            self.data_dir.mkdir(parents=True,exist_ok=True)
        self.snapshots_path = self.data_dir / "snapshots.jsonl"
        self.market_rows_path = self.data_dir / "market_rows.jsonl"
        self.notifications_path = self.data_dir / "notifications.jsonl"
        self.poll_state_path = self.data_dir / "poll_state.json"
        self.runs_path = self.data_dir / "runs.jsonl"
        self.signal_evaluations_dir = self.data_dir / "signal_evaluations"
        self.candidate_observations_dir = self.data_dir / "candidate_observations"
        self.signal_outcomes_dir = self.data_dir / "signal_outcomes"
        self.universe_candles_1h_dir = self.data_dir / "universe_candles_1h"
        self.pre_send_rejections_dir = self.data_dir / "pre_send_rejections"
        self.decision_attempts_dir = self.data_dir / "decision_attempts"
        if create_files:
            for path in self.paths:
                path.touch(exist_ok=True)
            # Analytical directories are created lazily on the first append so
            # dry-runs do not change the persisted data tree.
        self._manifests_cache: list[dict[str, Any]] | None = None
        self._manifests_cache_signature: tuple[int, int, int] | None = None
        self._history_cache: dict[str, list[dict[str, Any]]] | None = None
        self._history_cache_signature: tuple[tuple[int, int, int], tuple[int, int, int]] | None = None
        self._notification_cache: list[dict[str, Any]] | None = None
        self._notification_cache_signature: tuple[int, int] | None = None
        self._signal_evaluation_keys: set[tuple[Any, ...]] | None = None
        self._signal_outcome_keys: set[tuple[Any, ...]] | None = None
        self._signal_outcomes_cache: list[dict[str, Any]] | None = None
        self._universe_candle_keys: set[tuple[str, int]] | None = None
        self._pre_send_rejection_keys: set[tuple[Any, ...]] | None = None
        self._decision_attempt_keys: set[str] | None = None

    @property
    def paths(self) -> tuple[Path, Path, Path, Path]:
        return (
            self.snapshots_path,
            self.market_rows_path,
            self.notifications_path,
            self.runs_path,
        )

    @staticmethod
    def _json_safe(value: Any) -> Any:
        if isinstance(value, float) and not math.isfinite(value):
            return None
        if isinstance(value, dict):
            return {str(key): Store._json_safe(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [Store._json_safe(item) for item in value]
        return value

    @staticmethod
    def _read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
        if not path.exists():
            return
        with path.open("rb") as stream:
            for line_number, raw_line in enumerate(stream, start=1):
                if not raw_line.strip():
                    continue
                try:
                    line = raw_line.decode("utf-8")
                    item = json.loads(line)
                except (UnicodeDecodeError, json.JSONDecodeError):
                    log.warning("Skipping malformed JSONL record: %s:%d", path.name, line_number)
                    continue
                if isinstance(item, dict):
                    yield item

    @staticmethod
    def _read_jsonl_strict(path: Path) -> list[dict[str, Any]]:
        """Read critical state without silently dropping a corrupt middle record.

        Any malformed notification line, including an unterminated tail, stops
        processing. A partial tail may be a notification accepted by Telegram
        before the process died while persisting its local marker; discarding it
        would silently permit a duplicate send.
        """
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
                raise ValueError(f"Invalid critical JSONL record {path}:{index}: {exc}") from exc
            if not isinstance(item, dict):
                raise ValueError(f"Critical JSONL record must be an object: {path}:{index}")
            records.append(item)
        return records

    @staticmethod
    def _repair_trailing_line(path: Path) -> None:
        """Repair a truncated final record left by a process killed mid-append."""
        if not path.exists() or path.stat().st_size == 0:
            return
        with path.open("r+b") as stream:
            stream.seek(-1, os.SEEK_END)
            if stream.read(1) == b"\n":
                return
            stream.seek(0)
            content = stream.read()
            boundary = content.rfind(b"\n")
            tail = content[boundary + 1:]
            # A valid final JSON object without a newline is preserved and
            # terminated; malformed trailing bytes are discarded only to the
            # previous complete line boundary.
            try:
                json.loads(tail.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                stream.truncate(boundary + 1 if boundary >= 0 else 0)
            else:
                stream.seek(0, os.SEEK_END)
                stream.write(b"\n")
            stream.flush()
            os.fsync(stream.fileno())

    @staticmethod
    def _append_jsonl_many(path: Path, payloads: Iterable[dict[str, Any]]) -> None:
        lines = []
        for payload in payloads:
            lines.append(json.dumps(
                Store._json_safe(payload), ensure_ascii=False, sort_keys=True,
                separators=(",", ":"), allow_nan=False,
            ))
        if not lines:
            return
        data = ("\n".join(lines) + "\n").encode("utf-8")
        path.parent.mkdir(parents=True, exist_ok=True)
        Store._repair_trailing_line(path)
        # O_APPEND keeps a batch contiguous; one fsync per snapshot avoids a
        # filesystem sync for every coin in a typical 80–300 row universe.
        fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
        try:
            view = memoryview(data)
            while view:
                written = os.write(fd, view)
                view = view[written:]
            os.fsync(fd)
        finally:
            os.close(fd)

    @staticmethod
    def _append_jsonl(path: Path, payload: dict[str, Any]) -> None:
        Store._append_jsonl_many(path, [payload])

    @staticmethod
    def _rewrite_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
                for record in records:
                    stream.write(json.dumps(
                        Store._json_safe(record), ensure_ascii=False, sort_keys=True,
                        separators=(",", ":"), allow_nan=False,
                    ))
                    stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary_name, path)
            Store._fsync_directory(path.parent)
        except Exception:
            try:
                os.unlink(temporary_name)
            except FileNotFoundError:
                pass
            raise

    @staticmethod
    def _fsync_directory(path: Path) -> None:
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)

    @staticmethod
    def _file_signature(path: Path) -> tuple[int, int, int]:
        try:
            stat = path.stat()
        except FileNotFoundError:
            return (0, 0, 0)
        return stat.st_ino, stat.st_mtime_ns, stat.st_size

    @staticmethod
    def _as_utc_datetime(value: Any) -> datetime:
        if isinstance(value, datetime):
            parsed = value
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            parsed = datetime.fromtimestamp(float(value) / 1000.0, tz=timezone.utc)
        else:
            parsed = datetime.fromisoformat(str(value))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc)

    @classmethod
    def _monthly_jsonl_path(cls, directory: Path, timestamp: Any) -> Path:
        stamp = cls._as_utc_datetime(timestamp)
        return directory / f"{stamp:%Y-%m}.jsonl"

    @classmethod
    def _hourly_jsonl_path(cls, directory: Path, timestamp: Any) -> Path:
        """Return the deterministic UTC-hour partition for new telemetry."""
        return directory / hourly_name(cls._as_utc_datetime(timestamp))

    @staticmethod
    def _hourly_files(directory: Path) -> list[Path]:
        """Accept exclusively UTC hourly journals; reject any other JSONL."""
        return candidate_paths(directory)

    @staticmethod
    def _monthly_files(directory: Path) -> list[Path]:
        if not directory.exists():
            return []
        return sorted(
            path for path in directory.iterdir()
            if path.is_file() and re.fullmatch(r"\d{4}-\d{2}\.jsonl", path.name)
        )

    @classmethod
    def _read_monthly_jsonl(cls, directory: Path) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        for path in cls._monthly_files(directory):
            records.extend(cls._read_jsonl_strict(path))
        return records

    @classmethod
    def _read_hourly_jsonl(cls,directory:Path,*,timestamp_field:str) -> list[dict[str,Any]]:
        result=[]
        for path in cls._hourly_files(directory):
            for record in cls._read_jsonl_strict(path):
                validate_partition(path.name,cls._as_utc_datetime(record[timestamp_field]))
                result.append(record)
        return result

    @staticmethod
    def _signal_evaluation_key(record: dict[str, Any]) -> tuple[Any, ...]:
        return (
            str(record.get("contract_type") or "").upper(),
            str(record.get("symbol") or "").upper(),
            str(record.get("scenario") or "").upper(),
            str(record.get("strategy_version") or ""),
            str(record.get("status") or "").upper(),
            record.get("last_closed_1h_open_time_ms"),
        )

    @staticmethod
    def _signal_outcome_key(record: dict[str, Any]) -> tuple[Any, ...]:
        return (
            str(record.get("signal_id") or ""),
            str(record.get("outcome_event") or "").upper(),
            str(record.get("evaluation_horizon") or "").upper(),
            str(record.get("exit_model_version") or ""),
            record.get("as_of_1h_open_time_ms"),
        )

    @staticmethod
    def _utc_iso(value: datetime) -> str:
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc).isoformat()

    @staticmethod
    def _row_payload(row: MarketRow | dict[str, Any]) -> dict[str, Any]:
        payload = row.to_dict() if isinstance(row, MarketRow) else dict(row)
        payload.pop("raw", None)  # DOM diagnostics are not historical market data.
        return Store._json_safe(payload)

    @classmethod
    def _canonical_snapshot(cls, contract_type: str, rows: list[MarketRow] | list[dict[str, Any]]) -> str:
        normalized = [cls._row_payload(row) for row in rows]
        normalized.sort(key=lambda item: (str(item.get("symbol", "")), json.dumps(item, sort_keys=True, ensure_ascii=False)))
        canonical = json.dumps(
            {"contract_type": contract_type, "rows": normalized},
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def _snapshot_manifests(self) -> list[dict[str, Any]]:
        # Cross-instance append/merge can invalidate a previously warmed cache.
        signature = self._file_signature(self.snapshots_path)
        if self._manifests_cache is None or self._manifests_cache_signature != signature:
            self._manifests_cache = [
                r for r in self._read_jsonl(self.snapshots_path)
                if r.get("record_type") == "snapshot"
            ]
            # Keep the pre-read signature so a concurrent write triggers a
            # refresh on the next access, even if it races this read.
            self._manifests_cache_signature = signature
        return self._manifests_cache

    def _history_index(self) -> dict[str, list[dict[str, Any]]]:
        """Return only snapshots whose manifest, row count and canonical hash agree.

        A manifest is a commit marker, not proof that the committed rows remain
        intact forever. Validate the complete snapshot before exposing any of its
        rows to historical scenario rules.
        """
        signature = (self._file_signature(self.snapshots_path), self._file_signature(self.market_rows_path))
        if self._history_cache is None or self._history_cache_signature != signature:
            rows_by_snapshot: dict[str, list[dict[str, Any]]] = {}
            invalid_snapshots: set[str] = set()
            for item in self._read_jsonl(self.market_rows_path):
                if item.get("record_type") != "market_row":
                    continue
                snapshot_id = str(item.get("snapshot_id") or "")
                symbol = str(item.get("symbol") or "")
                data = item.get("data")
                if not snapshot_id:
                    continue
                if not symbol or not isinstance(data, dict) or str(data.get("symbol") or "") != symbol:
                    invalid_snapshots.add(snapshot_id)
                    continue
                rows_by_snapshot.setdefault(snapshot_id, []).append(item)

            manifest_counts: dict[str, int] = {}
            for manifest in self._snapshot_manifests():
                snapshot_id = str(manifest.get("snapshot_id") or "")
                if snapshot_id:
                    manifest_counts[snapshot_id] = manifest_counts.get(snapshot_id, 0) + 1

            index: dict[str, list[dict[str, Any]]] = {}
            for manifest in self._snapshot_manifests():
                snapshot_id = str(manifest.get("snapshot_id") or "")
                if not snapshot_id:
                    continue
                if manifest_counts.get(snapshot_id) != 1 or snapshot_id in invalid_snapshots:
                    log.error("Ignoring snapshot %s: missing/duplicate manifest or malformed row", snapshot_id)
                    continue
                contract_type = str(manifest.get("contract_type") or "").upper()
                fetched_at = manifest.get("fetched_at")
                expected_count = manifest.get("row_count")
                expected_hash = str(manifest.get("snapshot_hash") or "")
                try:
                    datetime.fromisoformat(str(fetched_at))
                    expected_count = int(expected_count)
                except (TypeError, ValueError):
                    expected_count = -1
                snapshot_rows = rows_by_snapshot.get(snapshot_id, [])
                symbols = [str(item.get("symbol") or "") for item in snapshot_rows]
                row_data = [item["data"] for item in snapshot_rows]
                valid = (
                    bool(contract_type)
                    and expected_count >= 0
                    and len(snapshot_rows) == expected_count
                    and len(set(symbols)) == len(symbols)
                    and bool(expected_hash)
                    and self._canonical_snapshot(contract_type, row_data) == expected_hash
                )
                if not valid:
                    log.error(
                        "Ignoring snapshot %s: integrity check failed (rows=%d expected=%s)",
                        snapshot_id, len(snapshot_rows), expected_count,
                    )
                    continue
                for item in snapshot_rows:
                    symbol = str(item["symbol"])
                    index.setdefault(symbol, []).append({
                        **item["data"],
                        "snapshot_at": fetched_at,
                        "contract_type": contract_type,
                        "_snapshot_id": snapshot_id,
                    })

            for records in index.values():
                records.sort(key=lambda row: str(row.get("snapshot_at", "")))
            self._history_cache = index
            self._history_cache_signature = signature
        return self._history_cache

    def snapshot_unchanged(self, contract_type: str, rows: list[MarketRow]) -> bool:
        # Compare against the latest observation of this same contract universe.
        # A more recent ALL_CONTRACTS snapshot must not make unchanged PERPETUAL
        # data look new (or vice versa) and thereby bypass the entry freshness gate.
        expected_contract = str(contract_type).upper()
        manifests = [
            item for item in self._snapshot_manifests()
            if str(item.get("contract_type") or "").upper() == expected_contract
        ]
        if not manifests:
            return False
        previous = manifests[-1]
        return previous.get("snapshot_hash") == self._canonical_snapshot(contract_type, rows)

    def poll_unchanged(self, contract_type: str, rows: list[MarketRow]) -> bool:
        """Compare current values with the last successfully processed live poll."""
        expected_contract = str(contract_type).upper()
        current_hash = self._canonical_snapshot(expected_contract, rows)
        if not self.poll_state_path.exists():
            # A 4H snapshot is not proof that an intervening 5-minute poll was
            # fully processed. On first deployment, re-evaluate rather than
            # suppressing a signal because a previous run may have failed.
            return False
        state = self._read_poll_state_strict()
        contracts = state["contracts"]
        previous = contracts.get(expected_contract)
        previous_hash = previous.get("snapshot_hash") if isinstance(previous, dict) else None
        return isinstance(previous_hash, str) and bool(previous_hash) and previous_hash == current_hash

    def record_poll(
        self, contract_type: str, rows: list[MarketRow], *, polled_at: datetime | None = None
    ) -> None:
        """Atomically persist a poll only after its live scan completed successfully."""
        with _directory_lock(self.data_dir):
            expected_contract = str(contract_type).upper()
            current_hash = self._canonical_snapshot(expected_contract, rows)
            state = self._read_poll_state_strict()
            contracts = state["contracts"]
            previous = contracts.get(expected_contract)
            timestamp = self._as_utc_datetime(polled_at or datetime.now(timezone.utc))
            if previous is not None:
                if not isinstance(previous, dict):
                    raise ValueError("Invalid previous poll state")
                previous_at = self._as_utc_datetime(previous["polled_at"])
                if timestamp < previous_at:
                    return
                if timestamp == previous_at:
                    if previous.get("snapshot_hash") != current_hash:
                        raise ValueError("Conflicting poll states at the same timestamp")
                    return
            # Even a repeated explicit successful observation advances
            # the ordering watermark; a delayed older poll cannot replace it.
            contracts[expected_contract] = {
                "snapshot_hash": current_hash,
                "polled_at": self._utc_iso(timestamp),
            }
            payload = {**state, "schema_version": 1, "contracts": contracts}
            self._write_poll_state(payload)

    def _read_poll_state_strict(self) -> dict[str, Any]:
        if not self.poll_state_path.exists():
            return {"schema_version": 1, "contracts": {}}
        try:
            state = json.loads(self.poll_state_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Unreadable critical poll state: {self.poll_state_path}") from exc
        if (not isinstance(state, dict) or type(state.get("schema_version")) is not int
                or state["schema_version"] != 1 or not isinstance(state.get("contracts"), dict)):
            raise ValueError(f"Invalid critical poll state schema: {self.poll_state_path}")
        if "telegram_retry_until" in state:
            self._telegram_deadline(state["telegram_retry_until"])
        return state

    @staticmethod
    def _telegram_deadline(raw: Any) -> datetime:
        if not isinstance(raw, str):
            raise ValueError("Invalid telegram_retry_until in critical poll state")
        try:
            parsed = datetime.fromisoformat(raw)
            if parsed.tzinfo is None or parsed.utcoffset() is None:
                raise ValueError("missing timezone")
            return parsed.astimezone(timezone.utc)
        except (ValueError, TypeError, OverflowError) as exc:
            raise ValueError("Invalid telegram_retry_until in critical poll state") from exc

    def _write_poll_state(self, payload: dict[str, Any]) -> None:
        fd, temporary_name = tempfile.mkstemp(
            prefix=f".{self.poll_state_path.name}.", suffix=".tmp", dir=self.data_dir
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
                json.dump(payload, stream, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary_name, self.poll_state_path)
            self._fsync_directory(self.poll_state_path.parent)
        except Exception:
            try:
                os.unlink(temporary_name)
            except FileNotFoundError:
                pass
            raise

    def binance_cooldown_remaining(self, *, now: datetime | None = None, spot: bool = False) -> float:
        """Return remaining persisted Binance Retry-After seconds, failing closed on corrupt state."""
        state = self._read_poll_state_strict()
        raw = state.get("binance_spot_cooldown_until" if spot else "binance_cooldown_until")
        if not raw:
            return 0.0
        try:
            until = datetime.fromisoformat(str(raw))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid binance_cooldown_until in {self.poll_state_path}: {raw!r}") from exc
        if until.tzinfo is None:
            until = until.replace(tzinfo=timezone.utc)
        current = now or datetime.now(timezone.utc)
        if current.tzinfo is None:
            current = current.replace(tzinfo=timezone.utc)
        return max(0.0, (until.astimezone(timezone.utc) - current.astimezone(timezone.utc)).total_seconds())

    def record_binance_cooldown(
        self, retry_after_seconds: float, *, now: datetime | None = None, spot: bool = False
    ) -> datetime | None:
        """Persist the server-mandated cooldown without overwriting poll hashes."""
        with _directory_lock(self.data_dir):
            delay = float(retry_after_seconds)
            if not math.isfinite(delay) or delay <= 0:
                return None
            state = self._read_poll_state_strict()
            current = now or datetime.now(timezone.utc)
            if current.tzinfo is None:
                current = current.replace(tzinfo=timezone.utc)
            proposed = current.astimezone(timezone.utc) + timedelta(seconds=delay)
            key = "binance_spot_cooldown_until" if spot else "binance_cooldown_until"
            existing_raw = state.get(key)
            if existing_raw:
                try:
                    existing = datetime.fromisoformat(str(existing_raw))
                    if existing.tzinfo is None:
                        existing = existing.replace(tzinfo=timezone.utc)
                    proposed = max(proposed, existing.astimezone(timezone.utc))
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"Invalid binance_cooldown_until in {self.poll_state_path}: {existing_raw!r}") from exc
            state[key] = self._utc_iso(proposed)
            state.setdefault("schema_version", 1)
            state.setdefault("contracts", {})
            self._write_poll_state(state)
            return proposed

    def telegram_cooldown_remaining(self, now: datetime | None = None) -> float:
        """Remaining global bot Retry-After window; no state writes."""
        state = self._read_poll_state_strict()
        if "telegram_retry_until" not in state:
            return 0.0
        until = self._telegram_deadline(state["telegram_retry_until"])
        current = self._as_utc_datetime(now or datetime.now(timezone.utc))
        return max(0.0, (until - current).total_seconds())

    def record_telegram_cooldown(self, retry_after_seconds: float, now: datetime | None = None) -> datetime | None:
        """Persist a monotonic global Retry-After deadline before future sends.

        Never shorten an existing server-mandated window. An unrepresentable
        finite long delay becomes a manual-review block, not a short retry.
        """
        try:
            delay = float(retry_after_seconds)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("Invalid Telegram Retry-After delay") from exc
        if not math.isfinite(delay) or delay < 0:
            raise ValueError("Invalid Telegram Retry-After delay")
        with _directory_lock(self.data_dir):
            state = self._read_poll_state_strict()
            current = self._as_utc_datetime(now or datetime.now(timezone.utc))
            try:
                proposed = current + timedelta(seconds=delay)
            except OverflowError:
                proposed = datetime.max.replace(tzinfo=timezone.utc)
                log.warning("Telegram Retry-After exceeds representable UTC range; manual review required")
            if "telegram_retry_until" in state:
                proposed = max(proposed, self._telegram_deadline(state["telegram_retry_until"]))
            elif delay == 0:
                return None
            state["telegram_retry_until"] = proposed.isoformat()
            self._write_poll_state(state)
            return proposed

    def symbol_history_is_current(self, symbol: str, *, contract_type: str) -> bool:
        """Whether a symbol was present in the latest committed universe snapshot."""
        expected_contract = str(contract_type).upper()
        manifests = [
            item for item in self._snapshot_manifests()
            if str(item.get("contract_type") or "").upper() == expected_contract
        ]
        if not manifests:
            return False
        history = self.recent_symbol_history(symbol, limit=1, contract_type=expected_contract)
        if not history:
            return False
        return history[-1].get("_snapshot_id") == manifests[-1].get("snapshot_id")

    def snapshot_due(
        self,
        fetched_at: datetime,
        *,
        interval_hours: float = 4.0,
        tolerance_minutes: int = 10,
        contract_type: str | None = None,
    ) -> bool:
        """Return true only after a complete interval since the last snapshot.

        Coinalyze 4H values are rolling windows. UTC-slot changes alone do not
        make two observations independent: two polls on opposite sides of a
        slot boundary can still be seconds apart. ``tolerance_minutes`` is kept
        for call compatibility; it is used by sequence validation as a late
        polling allowance, never as an early-save allowance.
        """
        manifests = self._snapshot_manifests()
        normalized_contract = str(contract_type).upper() if contract_type else None
        if normalized_contract:
            manifests = [
                item for item in manifests
                if str(item.get("contract_type") or "").upper() == normalized_contract
            ]
        if not manifests:
            return True
        try:
            interval_seconds = float(interval_hours) * 3600.0
            if not math.isfinite(interval_seconds) or interval_seconds <= 0:
                raise ValueError("interval_hours must be positive and finite")
            previous_at = datetime.fromisoformat(str(manifests[-1].get("fetched_at")))
        except (TypeError, ValueError):
            log.warning("Latest snapshot has invalid timestamp or interval; allowing a fresh snapshot")
            return True

        current_at = fetched_at if fetched_at.tzinfo else fetched_at.replace(tzinfo=timezone.utc)
        previous_at = previous_at if previous_at.tzinfo else previous_at.replace(tzinfo=timezone.utc)
        current_ts = current_at.astimezone(timezone.utc).timestamp()
        previous_ts = previous_at.astimezone(timezone.utc).timestamp()
        if current_ts < previous_ts:
            log.warning("Coinalyze fetched_at moved backwards; refusing to create an out-of-order snapshot")
            return False
        elapsed_seconds = current_ts - previous_ts
        return elapsed_seconds >= interval_seconds

    def add_snapshot(
        self,
        fetched_at: datetime,
        contract_type: str,
        rows: list[MarketRow],
        *,
        quality_assessments: dict[str, dict[str, Any]] | None = None,
    ) -> str:
        """Persist a full market snapshot plus optional per-symbol quality diagnostics.

        Quality diagnostics live beside (not inside) the source market row so
        they do not alter the canonical source-data hash or scenario history.
        This also makes filtered symbols inspectable in the same durable log.
        """
        with _directory_lock(self.data_dir):
            snapshot_id = uuid.uuid4().hex
            timestamp = self._utc_iso(fetched_at)
            normalized_rows = [self._row_payload(row) for row in rows]
            assessments = {
                str(symbol).upper(): self._json_safe(dict(value))
                for symbol, value in (quality_assessments or {}).items()
                if isinstance(value, dict)
            }

            # Write row records first. The manifest below is the commit marker; if the
            # process stops mid-write, uncommitted rows are ignored by history queries.
            # Assessment metadata is deliberately excluded from the canonical hash.
            row_records = [{
                "record_type": "market_row",
                "snapshot_id": snapshot_id,
                "symbol": row.get("symbol"),
                "data": row,
                **({"quality_assessment": assessments[str(row.get("symbol") or "").upper()]}
                   if str(row.get("symbol") or "").upper() in assessments else {}),
            } for row in normalized_rows]
            self._append_jsonl_many(self.market_rows_path, row_records)

            self._append_jsonl(self.snapshots_path, {
                "record_type": "snapshot",
                "snapshot_id": snapshot_id,
                "fetched_at": timestamp,
                "contract_type": contract_type,
                "row_count": len(normalized_rows),
                "snapshot_hash": self._canonical_snapshot(contract_type, normalized_rows),
            })
            self._manifests_cache = None
            self._history_cache = None
            return snapshot_id

    def recent_symbol_history(
        self, symbol: str, limit: int = 24, *, contract_type: str | None = None
    ) -> list[dict[str, Any]]:
        records = self._history_index().get(symbol, [])
        if contract_type:
            expected = str(contract_type).upper()
            records = [row for row in records if str(row.get("contract_type") or "").upper() == expected]
        return records[-max(1, limit):]

    def spot_sequence_status(
        self,
        symbol: str,
        required: int = 3,
        interval_hours: float = 4.0,
        tolerance_minutes: int = 30,
        *,
        as_of: datetime | None = None,
        contract_type: str | None = None,
        current_observation: dict[str, Any] | None = None,
    ) -> bool | None:
        """Evaluate the latest consecutive positive Spot observations only.

        An older positive subsequence cannot survive a newer negative reading.
        A missing, stale, out-of-order or poorly-spaced latest observation is
        UNKNOWN (None), not evidence of accumulation.
        """
        if required < 1:
            return None
        history = self.recent_symbol_history(
            symbol, limit=max(100, required * 12), contract_type=contract_type
        )
        if contract_type and not self.symbol_history_is_current(symbol, contract_type=contract_type):
            return None
        if current_observation is not None:
            # A not-yet-committed due snapshot is supplied virtually so LONG B
            # can use it without making SHORT E read the same bearish poll as
            # its own preceding historical observation.
            current = dict(current_observation)
            current.setdefault("symbol", symbol)
            if not history or str(history[-1].get("snapshot_at")) != str(current.get("snapshot_at")):
                history = [*history, current]
        if len(history) < required:
            return None

        target_seconds = float(interval_hours) * 3600.0
        tolerance_seconds = max(0, int(tolerance_minutes)) * 60.0
        if not math.isfinite(target_seconds) or target_seconds <= 0:
            return None

        selected = history[-required:]
        parsed: list[tuple[datetime, float | None]] = []
        for item in selected:
            try:
                timestamp = datetime.fromisoformat(str(item["snapshot_at"]))
            except (KeyError, TypeError, ValueError):
                return None
            if timestamp.tzinfo is None:
                timestamp = timestamp.replace(tzinfo=timezone.utc)
            value = item.get("spot_imbalance_4h")
            try:
                number = float(value) if value is not None else None
            except (TypeError, ValueError):
                number = None
            if number is not None and not math.isfinite(number):
                number = None
            parsed.append((timestamp.astimezone(timezone.utc), number))

        now = as_of or datetime.now(timezone.utc)
        if now.tzinfo is None:
            now = now.replace(tzinfo=timezone.utc)
        latest_at, latest_value = parsed[-1]
        age_seconds = (now.astimezone(timezone.utc) - latest_at).total_seconds()
        if age_seconds < 0 or age_seconds > target_seconds + tolerance_seconds:
            return None
        # A fresh, known non-positive latest reading terminates the sequence,
        # regardless of whether older samples were positive.
        if latest_value is not None and latest_value <= 0:
            return False
        if latest_value is None:
            return None

        for (earlier_at, _), (later_at, _) in zip(parsed, parsed[1:]):
            gap = (later_at - earlier_at).total_seconds()
            if not target_seconds <= gap <= target_seconds + tolerance_seconds:
                return None
        if any(value is None for _, value in parsed):
            return None
        return all(value is not None and value > 0 for _, value in parsed)

    @staticmethod
    def _is_current_notification_record(item: dict[str, Any]) -> bool:
        """Validate the current notification JSONL schema; no migration is performed."""
        if item.get("record_type") != "notification":
            return False
        for field in ("event_key", "recipient_key", "contract_type", "sent_at"):
            value = item.get(field)
            if not isinstance(value, str) or not value.strip():
                return False
        if str(item.get("delivery_status") or "").upper() not in {"SENT", "UNKNOWN", "FAILED"}:
            return False
        try:
            datetime.fromisoformat(str(item["sent_at"]))
        except (TypeError, ValueError):
            return False
        lifecycle_state = str(item.get("event_state") or "").upper()
        if lifecycle_state == "CANCELED" or "chat_id" in item:
            return False
        if lifecycle_state in {"ACTIVE", "CANCELLED", "REVERSED"}:
            if not isinstance(item.get("event_group"), str) or not item["event_group"].strip():
                return False
            if not isinstance(item.get("fingerprint"), str) or not item["fingerprint"].strip():
                return False
            if str(item.get("direction") or "").upper() not in {"LONG", "SHORT"}:
                return False
            level = item.get("invalidation_level")
            if (
                not isinstance(level, (int, float))
                or isinstance(level, bool)
                or not math.isfinite(float(level))
                or float(level) <= 0
            ):
                return False
        return True

    def _notification_file_signature(self) -> tuple[int, int]:
        if not self.notifications_path.exists():
            return (0, 0)
        stat = self.notifications_path.stat()
        return stat.st_mtime_ns, stat.st_size

    def _current_notification_records(self) -> list[dict[str, Any]]:
        """Read current-schema notification records once per unchanged file state."""
        signature = self._notification_file_signature()
        if self._notification_cache is None or signature != self._notification_cache_signature:
            records = self._read_jsonl_strict(self.notifications_path)
            if any(not self._is_current_notification_record(item) for item in records):
                raise ValueError("Invalid notification schema; state untouched")
            self._notification_cache = records
            self._notification_cache_signature = signature
        return self._notification_cache

    def _notification_records(
        self, event_key: str, *, recipient_key: str, contract_type: str,
    ) -> list[dict[str, Any]]:
        expected_contract = str(contract_type).upper()
        expected_recipient = str(recipient_key)
        return [
            item for item in self._current_notification_records()
            if item.get("event_key") == event_key
            and item.get("recipient_key") == expected_recipient
            and str(item.get("contract_type")).upper() == expected_contract
        ]

    def notification_exists(
        self, event_key: str, *, recipient_key: str, contract_type: str,
    ) -> bool:
        return bool(self._notification_records(
            event_key, recipient_key=recipient_key, contract_type=contract_type
        ))

    def latest_notification_state(
        self, event_group: str, *, recipient_key: str, contract_type: str,
    ) -> dict[str, Any] | None:
        """Return the latest current-schema state for one recipient and contract."""
        expected_contract = str(contract_type).upper()
        expected_recipient = str(recipient_key)
        matching = [
            item for item in self._current_notification_records()
            if item.get("event_group") == event_group
            and item.get("fingerprint")
            and str(item.get("event_state") or "").upper() in _NOTIFICATION_QUERY_STATES
            and item.get("recipient_key") == expected_recipient
            and str(item.get("contract_type")).upper() == expected_contract
        ]
        return matching[-1] if matching else None

    def reversal_markers(
        self, *, recipient_keys: list[str] | None = None
    ) -> list[dict[str, Any]]:
        """Return the latest durable reversal marker per event/recipient/contract."""
        allowed_recipients = set(recipient_keys) if recipient_keys is not None else None
        latest: dict[tuple[str, str, str], dict[str, Any]] = {}
        for item in self._current_notification_records():
            if not str(item.get("event_group") or "").startswith("REVERSAL|"):
                continue
            if str(item.get("event_state") or "").upper() != "SENT":
                continue
            if str(item.get("delivery_status") or "").upper() not in {"SENT", "UNKNOWN"}:
                continue
            recipient = str(item.get("recipient_key") or "")
            if allowed_recipients is not None and recipient not in allowed_recipients:
                continue
            key = (
                str(item.get("event_key") or ""),
                recipient,
                str(item.get("contract_type") or "").upper(),
            )
            latest[key] = item
        return list(latest.values())

    def latest_cancelled_close_time_ms(
        self, symbol: str, direction: str, *, recipient_key: str, contract_type: str,
    ) -> int | None:
        """Return the latest cancellation candle close for a pair/direction.

        The cancellation event key is persisted as ``CANCEL|<event>|<close_ms>``.
        Re-entry is allowed only when the Higher Low confirmation candle closes
        strictly after that cancelled candle, preventing an intrabar/old pivot
        confirmation from being treated as a post-cancellation trigger.
        """
        expected_symbol = str(symbol).upper()
        expected_direction = str(direction).upper()
        expected_recipient = str(recipient_key)
        expected_contract = str(contract_type).upper()
        latest_by_group: dict[str, dict[str, Any]] = {}
        for item in self._current_notification_records():
            group = str(item.get("event_group") or "")
            if not group or group.split("|", 1)[0].upper() != expected_symbol:
                continue
            if str(item.get("direction") or "").upper() != expected_direction:
                continue
            if str(item.get("recipient_key") or "") != expected_recipient:
                continue
            if str(item.get("contract_type") or "").upper() != expected_contract:
                continue
            if str(item.get("event_state") or "").upper() not in _NOTIFICATION_LIFECYCLE_STATES:
                continue
            latest_by_group[group] = item

        close_times: list[int] = []
        for item in latest_by_group.values():
            if str(item.get("event_state") or "").upper() not in {"CANCELLED"}:
                continue
            parts = str(item.get("event_key") or "").rsplit("|", 1)
            if len(parts) != 2:
                continue
            try:
                close_time_ms = int(parts[1])
            except (TypeError, ValueError):
                continue
            if close_time_ms > 0:
                close_times.append(close_time_ms)
        return max(close_times) if close_times else None

    def notification_due(
        self, event_key: str, cooldown_hours: float, *,
        recipient_key: str, contract_type: str,
    ) -> bool:
        matching = [
            item for item in self._notification_records(
                event_key, recipient_key=recipient_key, contract_type=contract_type
            )
            if item.get("sent_at")
        ]
        if not matching:
            return True
        last_sent: datetime | None = None
        for item in matching:
            try:
                candidate = datetime.fromisoformat(str(item["sent_at"]))
            except (KeyError, TypeError, ValueError):
                continue
            if candidate.tzinfo is None:
                candidate = candidate.replace(tzinfo=timezone.utc)
            if last_sent is None or candidate > last_sent:
                last_sent = candidate
        if last_sent is None:
            return True
        return datetime.now(timezone.utc) - last_sent >= timedelta(hours=cooldown_hours)

    def record_notification(
        self,
        event_key: str,
        message_id: str | int | None = None,
        *,
        recipient_key: str,
        contract_type: str,
        event_group: str | None = None,
        fingerprint: str | None = None,
        event_state: str | None = None,
        direction: str | None = None,
        invalidation_level: float | None = None,
        pair: str | None = None,
        scenario_code: str | None = None,
        related_event_keys: list[str] | None = None,
        delivery_status: str = "SENT",
        error: str | None = None,
        entry_reference: float | None = None,
        entry_reference_time_ms: int | None = None,
        entry_reference_1h_open_time_ms: int | None = None,
        entry_reference_type: str | None = None,
        signal_opened_at_ms: int | None = None,
        pre_send_market_price: float | None = None,
        pre_send_market_price_at_ms: int | None = None,
        pre_send_market_price_source: str | None = None,
        pre_send_spread_bps: float | None = None,
        strategy_version: str | None = None,
        outcome_as_of_1h_open_time_ms: int | None = None,
        shadow_maker_fee_bps: float | None = None,
        shadow_taker_fee_bps: float | None = None,
        shadow_entry_execution_type: str | None = None,
        shadow_exit_execution_type: str | None = None,
        shadow_notional_usd: float | None = None,
        signal_telemetry: dict[str, Any] | None = None,
    ) -> None:
        """Append a notification using the current recipient/contract schema."""
        if not str(event_key).strip():
            raise ValueError("event_key must be non-empty")
        if not str(recipient_key).strip():
            raise ValueError("recipient_key must be non-empty")
        if not str(contract_type).strip():
            raise ValueError("contract_type must be non-empty")
        normalized_status = str(delivery_status).upper()
        if normalized_status not in {"SENT", "UNKNOWN", "FAILED"}:
            raise ValueError(f"Unsupported delivery_status: {delivery_status}")

        normalized_state = str(event_state).upper() if event_state is not None else None
        if normalized_state == "CANCELED":
            raise ValueError("Unsupported notification state; use CANCELLED")
        if normalized_state in {"ACTIVE", "CANCELLED", "REVERSED"}:
            if not isinstance(event_group, str) or not event_group.strip():
                raise ValueError(f"event_group is required for {normalized_state} notifications")
            if not isinstance(fingerprint, str) or not fingerprint.strip():
                raise ValueError(f"fingerprint is required for {normalized_state} notifications")
            if str(direction or "").upper() not in {"LONG", "SHORT"}:
                raise ValueError(f"direction must be LONG or SHORT for {normalized_state} notifications")
            if (
                not isinstance(invalidation_level, (int, float))
                or isinstance(invalidation_level, bool)
                or not math.isfinite(float(invalidation_level))
                or float(invalidation_level) <= 0
            ):
                raise ValueError(f"invalidation_level must be positive and finite for {normalized_state} notifications")

        record: dict[str, Any] = {
            "record_type": "notification",
            "event_key": str(event_key),
            "sent_at": datetime.now(timezone.utc).isoformat(),
            "telegram_message_id": str(message_id) if message_id is not None else None,
            "delivery_status": normalized_status,
            "recipient_key": str(recipient_key),
            "contract_type": str(contract_type).upper(),
        }
        if event_group is not None:
            record["event_group"] = str(event_group)
        if fingerprint is not None:
            record["fingerprint"] = str(fingerprint)
        if event_state is not None:
            record["event_state"] = normalized_state
        if direction is not None:
            record["direction"] = str(direction).upper()
        if invalidation_level is not None and math.isfinite(float(invalidation_level)):
            record["invalidation_level"] = float(invalidation_level)
        if pair is not None:
            record["pair"] = str(pair).upper()
        if scenario_code is not None:
            record["scenario_code"] = str(scenario_code).upper()
        if related_event_keys is not None:
            record["related_event_keys"] = [str(value) for value in related_event_keys if str(value)]
        if entry_reference is not None:
            value = float(entry_reference)
            if math.isfinite(value) and value > 0:
                record["entry_reference"] = value
        if entry_reference_time_ms is not None:
            record["entry_reference_time_ms"] = int(entry_reference_time_ms)
        if entry_reference_1h_open_time_ms is not None:
            record["entry_reference_1h_open_time_ms"] = int(entry_reference_1h_open_time_ms)
        if entry_reference_type:
            record["entry_reference_type"] = str(entry_reference_type)
        if signal_opened_at_ms is not None:
            value = int(signal_opened_at_ms)
            if value <= 0:
                raise ValueError("signal_opened_at_ms must be positive")
            record["signal_opened_at_ms"] = value
        if pre_send_market_price is not None:
            value = float(pre_send_market_price)
            if not math.isfinite(value) or value <= 0:
                raise ValueError("pre_send_market_price must be finite and positive")
            record["pre_send_market_price"] = value
        if pre_send_market_price_at_ms is not None:
            value = int(pre_send_market_price_at_ms)
            if value <= 0:
                raise ValueError("pre_send_market_price_at_ms must be positive")
            record["pre_send_market_price_at_ms"] = value
        if pre_send_market_price_source:
            record["pre_send_market_price_source"] = str(pre_send_market_price_source)
        if pre_send_spread_bps is not None:
            value = float(pre_send_spread_bps)
            if not math.isfinite(value) or value < 0:
                raise ValueError("pre_send_spread_bps must be finite and non-negative")
            record["pre_send_spread_bps"] = value
        if strategy_version:
            record["strategy_version"] = str(strategy_version)

        for field_name, raw_value in (
            ("shadow_maker_fee_bps", shadow_maker_fee_bps),
            ("shadow_taker_fee_bps", shadow_taker_fee_bps),
        ):
            if raw_value is not None:
                value = float(raw_value)
                if not math.isfinite(value) or value < 0:
                    raise ValueError(f"{field_name} must be finite and non-negative")
                record[field_name] = value
        for field_name, raw_value in (
            ("shadow_entry_execution_type", shadow_entry_execution_type),
            ("shadow_exit_execution_type", shadow_exit_execution_type),
        ):
            if raw_value is not None:
                value = str(raw_value).upper()
                if value not in {"MAKER", "TAKER"}:
                    raise ValueError(f"{field_name} must be MAKER or TAKER")
                record[field_name] = value
        if shadow_notional_usd is not None:
            value = float(shadow_notional_usd)
            if not math.isfinite(value) or value <= 0:
                raise ValueError("shadow_notional_usd must be finite and positive")
            record["shadow_notional_usd"] = value
        if error:
            record["error"] = str(error)[:500]
        if signal_telemetry:
            record["signal_telemetry"] = self._json_safe({
                str(key): value for key, value in signal_telemetry.items() if value is not None
            })
        if outcome_as_of_1h_open_time_ms is not None:
            record["outcome_as_of_1h_open_time_ms"] = int(outcome_as_of_1h_open_time_ms)
        # Never append to an unreadable or incompatible notification journal.
        with _directory_lock(self.data_dir):
            self._current_notification_records()
            cache_was_current = (
                self._notification_cache is not None
                and self._notification_cache_signature == self._notification_file_signature()
            )
            self._append_jsonl(self.notifications_path, record)
            if cache_was_current:
                # Keep the in-memory index warm: repeated notification_exists() calls
                # in the same scan must not re-parse the complete JSONL after every append.
                self._notification_cache.append(record)
                self._notification_cache_signature = self._notification_file_signature()
            else:
                self._notification_cache = None
                self._notification_cache_signature = None

        try:
            self._project_notification(record)
        except (ValueError, TypeError, OverflowError, OSError):
            log.exception("Notification persisted. Outcome projection deferred until journal recovery")

    def _project_notification(self, record):
        """Derive analytics from durable state without calling Telegram."""
        normalized_state = record.get("event_state")
        normalized_status = record.get("delivery_status")
        entry_reference_1h_open_time_ms = record.get("entry_reference_1h_open_time_ms")
        outcome_as_of_1h_open_time_ms = record.get("outcome_as_of_1h_open_time_ms")
        related_event_keys = record.get("related_event_keys")
        signal_telemetry = record.get("signal_telemetry")
        # A new ACTIVE notification is also the durable start marker for its
        # outcome stream. event_key contains the 1H confirmation anchor and is
        # shared across recipients, so multiple Telegram recipients still map
        # to one analytical signal_id.
        if normalized_state == "ACTIVE" and normalized_status in {"SENT", "UNKNOWN"}:
            signal_id = hashlib.sha256(
                f"{record['contract_type']}|{record.get('event_key')}".encode("utf-8")
            ).hexdigest()
            sent_at = record["sent_at"]
            try:
                opened_at_ms = int(entry_reference_1h_open_time_ms) if entry_reference_1h_open_time_ms is not None else int(
                    self._as_utc_datetime(sent_at).timestamp() * 1000
                )
            except (TypeError, ValueError, OverflowError):
                opened_at_ms = int(self._as_utc_datetime(sent_at).timestamp() * 1000)
            self.record_signal_outcome({
                "signal_id": signal_id,
                "outcome_event": "SIGNAL_OPENED",
                "evaluation_horizon": "LIVE",
                "exit_model_version": "STRUCTURAL_1H_V1",
                "as_of_1h_open_time_ms": opened_at_ms,
                "event_at": sent_at,
                "symbol": record.get("pair"),
                "scenario": record.get("scenario_code"),
                "contract_type": record.get("contract_type"),
                "direction": record.get("direction"),
                "entry_reference": record.get("entry_reference"),
                "entry_reference_time_ms": record.get("entry_reference_time_ms"),
                "entry_reference_1h_open_time_ms": record.get("entry_reference_1h_open_time_ms"),
                "entry_reference_type": record.get("entry_reference_type"),
                "signal_opened_at_ms": record.get("signal_opened_at_ms"),
                "pre_send_market_price": record.get("pre_send_market_price"),
                "pre_send_market_price_at_ms": record.get("pre_send_market_price_at_ms"),
                "pre_send_market_price_source": record.get("pre_send_market_price_source"),
                "pre_send_spread_bps": record.get("pre_send_spread_bps"),
                "delivery_status": record.get("delivery_status"),
                "invalidation_level": record.get("invalidation_level"),
                "strategy_version": record.get("strategy_version"),
                "shadow_maker_fee_bps": record.get("shadow_maker_fee_bps"),
                "shadow_taker_fee_bps": record.get("shadow_taker_fee_bps"),
                "shadow_entry_execution_type": record.get("shadow_entry_execution_type"),
                "shadow_exit_execution_type": record.get("shadow_exit_execution_type"),
                "shadow_notional_usd": record.get("shadow_notional_usd"),
                "data_quality": {
                    "entry_reference_available": record.get("entry_reference") is not None,
                    "entry_reference_is_executable_fill": False,
                    "entry_reference_type": record.get("entry_reference_type"),
                    "pre_send_market_price_source": record.get("pre_send_market_price_source"),
                    "execution_assumptions": "SNAPSHOTTED_AT_SIGNAL_OPEN"
                    if record.get("shadow_notional_usd") is not None else "NOT_AVAILABLE",
                },
                **({
                    key: value for key, value in (signal_telemetry or {}).items()
                    if key not in {
                        "signal_id", "outcome_event", "evaluation_horizon", "exit_model_version",
                        "as_of_1h_open_time_ms", "event_at", "symbol", "scenario", "contract_type",
                        "direction", "entry_reference", "entry_reference_time_ms",
                        "entry_reference_1h_open_time_ms", "entry_reference_type",
                        "invalidation_level", "strategy_version", "shadow_maker_fee_bps",
                        "shadow_taker_fee_bps", "shadow_entry_execution_type",
                        "shadow_exit_execution_type", "shadow_notional_usd", "data_quality",
                    }
                    and value is not None
                }),
            })
        elif (
            normalized_state in {"CANCELLED", "REVERSED"}
            and normalized_status in {"SENT", "UNKNOWN"}
            and related_event_keys
            and outcome_as_of_1h_open_time_ms is not None
        ):
            original_event_key = str(related_event_keys[0])
            signal_id = hashlib.sha256(
                f"{record['contract_type']}|{original_event_key}".encode("utf-8")
            ).hexdigest()
            self.record_signal_outcome({
                "signal_id": signal_id,
                "outcome_event": "SIGNAL_REVERSED" if normalized_state == "REVERSED" else "SIGNAL_CANCELLED",
                "evaluation_horizon": "LIVE",
                "exit_model_version": "STRUCTURAL_1H_V1",
                "as_of_1h_open_time_ms": int(outcome_as_of_1h_open_time_ms),
                "event_at": record["sent_at"],
                "symbol": record.get("pair"),
                "scenario": record.get("scenario_code"),
                "contract_type": record.get("contract_type"),
                "direction": record.get("direction"),
                "invalidation_level": record.get("invalidation_level"),
                "related_event_key": original_event_key,
                "data_quality": {"closure_source": "TELEGRAM_LIFECYCLE"},
            })

    def has_signal_evaluation(
        self,
        *,
        contract_type: str,
        symbol: str,
        scenario: str,
        strategy_version: str,
        status: str,
        last_closed_1h_open_time_ms: int | None,
    ) -> bool:
        if self._signal_evaluation_keys is None:
            self._signal_evaluation_keys = {
                self._signal_evaluation_key(item)
                for item in self._read_monthly_jsonl(self.signal_evaluations_dir)
            }
        key = (
            str(contract_type).upper(), str(symbol).upper(), str(scenario).upper(),
            str(strategy_version), str(status).upper(), last_closed_1h_open_time_ms,
        )
        return key in self._signal_evaluation_keys

    def record_signal_evaluation(self, record: dict[str, Any]) -> bool:
        """Append a significant candidate evaluation once per state/candle tuple."""
        required = (
            "contract_type", "symbol", "scenario", "strategy_version", "status",
            "last_closed_1h_open_time_ms", "evaluated_at",
        )
        missing = [field for field in required if field not in record]
        if missing:
            raise ValueError(f"Signal evaluation missing required fields: {', '.join(missing)}")
        normalized = dict(record)
        normalized["contract_type"] = str(normalized["contract_type"]).upper()
        normalized["symbol"] = str(normalized["symbol"]).upper()
        normalized["scenario"] = str(normalized["scenario"]).upper()
        normalized["status"] = str(normalized["status"]).upper()
        if not normalized["symbol"] or not normalized["scenario"] or not normalized["strategy_version"]:
            raise ValueError("Signal evaluation identity fields must be non-empty")
        stamp = self._as_utc_datetime(normalized["evaluated_at"])
        normalized["evaluated_at"] = stamp.isoformat()
        candle_time = normalized["last_closed_1h_open_time_ms"]
        if candle_time is None:
            raise ValueError("Signal evaluation requires a closed 1H candle timestamp")
        normalized["last_closed_1h_open_time_ms"] = int(candle_time)
        key = self._signal_evaluation_key(normalized)
        if self._signal_evaluation_keys is None:
            self._signal_evaluation_keys = {
                self._signal_evaluation_key(item)
                for item in self._read_monthly_jsonl(self.signal_evaluations_dir)
            }
        if key in self._signal_evaluation_keys:
            return False
        path = self._monthly_jsonl_path(self.signal_evaluations_dir, stamp)
        self._append_jsonl(path, normalized)
        self._signal_evaluation_keys.add(key)
        return True

    def record_decision_attempt(self, record: dict[str, Any]) -> bool:
        """Immutable audit record for each evaluated delivery attempt."""
        required=("decision_id","attempted_at","contract_type","event_key","recipient_key","decision_status")
        if any(not record.get(field) for field in required):
            raise ValueError("Decision attempt is missing required identity")
        normalized=dict(record)
        stamp=self._as_utc_datetime(normalized["attempted_at"])
        normalized["attempted_at"]=stamp.isoformat()
        normalized["record_type"]="decision_attempt"
        key=str(normalized["decision_id"])
        if self._decision_attempt_keys is None:
            self._decision_attempt_keys={str(item.get("decision_id")) for item in self._read_hourly_jsonl(self.decision_attempts_dir,timestamp_field="attempted_at")}
        if key in self._decision_attempt_keys:
            return False
        path=self._hourly_jsonl_path(self.decision_attempts_dir,stamp)
        size=len(json.dumps(self._json_safe(normalized),ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False).encode())+1
        if size+(path.stat().st_size if path.exists() else 0)>MAX_CANDIDATE_BYTES:
            raise ValueError("Decision attempt partition exceeds safe Git size")
        self._append_jsonl(path,normalized)
        self._decision_attempt_keys.add(key)
        return True

    @staticmethod
    def _pre_send_rejection_key(record: dict[str, Any]) -> tuple[Any, ...]:
        return (
            str(record.get("contract_type") or "").upper(),
            str(record.get("event_key") or ""),
            str(record.get("recipient_key") or ""),
            str(record.get("reason") or "").upper(),
            record.get("last_closed_1h_open_time_ms"),
            record.get("rejected_at"),
        )

    def record_pre_send_rejection(self, record: dict[str, Any]) -> bool:
        """Append each actual rejected attempt; exact repeated records deduplicate."""
        required = (
            "contract_type", "event_key", "recipient_key", "reason",
            "last_closed_1h_open_time_ms", "rejected_at",
        )
        missing = [field for field in required if field not in record or record.get(field) is None]
        if missing:
            raise ValueError(f"Pre-send rejection missing required fields: {', '.join(missing)}")
        normalized = dict(record)
        normalized["contract_type"] = str(normalized["contract_type"]).upper()
        normalized["event_key"] = str(normalized["event_key"])
        normalized["recipient_key"] = str(normalized["recipient_key"])
        normalized["reason"] = str(normalized["reason"]).upper()
        normalized["last_closed_1h_open_time_ms"] = int(normalized["last_closed_1h_open_time_ms"])
        if not normalized["event_key"] or not normalized["recipient_key"]:
            raise ValueError("Pre-send rejection event_key and recipient_key must be non-empty")
        stamp = self._as_utc_datetime(normalized["rejected_at"])
        normalized["rejected_at"] = stamp.isoformat()
        key = self._pre_send_rejection_key(normalized)
        if self._pre_send_rejection_keys is None:
            self._pre_send_rejection_keys = {
                self._pre_send_rejection_key(item)
                for item in self._read_hourly_jsonl(self.pre_send_rejections_dir,timestamp_field="rejected_at")
            }
        if key in self._pre_send_rejection_keys:
            return False
        # Full evidence lives in decision_attempts; retain a compact replay
        # summary and pointer rather than duplicating the full market/checks.
        for field in ("source_market","evaluated_market","scenario_checks","flow_rank_certainty","guard_checks"):
            normalized.pop(field,None)
        path = self._hourly_jsonl_path(self.pre_send_rejections_dir,stamp)
        size=len(json.dumps(self._json_safe(normalized),ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False).encode())+1
        if size+(path.stat().st_size if path.exists() else 0)>MAX_CANDIDATE_BYTES:
            raise ValueError("Rejection partition exceeds safe Git size")
        self._append_jsonl(path, normalized)
        self._pre_send_rejection_keys.add(key)
        return True

    def pre_send_rejections(self) -> list[dict[str, Any]]:
        return self._read_hourly_jsonl(self.pre_send_rejections_dir,timestamp_field="rejected_at")

    def record_candidate_observation(self, record: dict[str, Any]) -> Path:
        # Merge and prune take the same root lock. Protect the complete
        # read/reconcile/rewrite, not only the final atomic file replacement.
        with _directory_lock(self.data_dir):
            return self._record_candidate_observation_locked(record)

    def _record_candidate_observation_locked(self, record: dict[str, Any]) -> Path:
        """Persist one successful poll's 5-minute candidate/filters observation.

        This journal is deliberately separate from 4H strategy history: repeated
        five-minute observations of rolling Coinalyze metrics are telemetry, not
        independent samples for multi-snapshot scenario predicates.
        """
        required = ("fetched_at", "contract_type", "row_count", "symbols")
        missing = [field for field in required if field not in record]
        if missing:
            raise ValueError(f"Candidate observation missing required fields: {', '.join(missing)}")
        normalized = dict(record)
        normalized["contract_type"] = str(normalized["contract_type"]).upper()
        if not isinstance(normalized["symbols"], list):
            raise ValueError("Candidate observation symbols must be a list")
        normalized["row_count"] = int(normalized["row_count"])
        watch_count = int(normalized.get("watch_symbol_count", len(normalized["symbols"])))
        if normalized["row_count"] < 0 or watch_count < 0 or watch_count != len(normalized["symbols"]):
            raise ValueError("Candidate observation watch_symbol_count must match its detailed symbol count")
        if watch_count > normalized["row_count"]:
            raise ValueError("Candidate observation cannot watch more symbols than the universe row_count")
        normalized["watch_symbol_count"] = watch_count
        if not normalized["contract_type"]:
            raise ValueError("Candidate observation contract_type must be non-empty")
        stamp = self._as_utc_datetime(normalized["fetched_at"])
        normalized["fetched_at"] = stamp.isoformat()
        normalized.setdefault("record_type", "candidate_observation")
        normalized.setdefault("schema_version", 1)
        # Identity belongs to exactly one deterministic UTC-hour file.
        self._hourly_files(self.candidate_observations_dir)
        path = self._hourly_jsonl_path(self.candidate_observations_dir, stamp)
        key = candidate_identity(normalized)
        records = self._read_jsonl_strict(path)
        matches = []
        for i, row in enumerate(records):
            validate_partition(path.name, row["fetched_at"])
            if candidate_identity(row) == key:
                matches.append(i)
        if len(matches) > 1:
            raise ValueError("Duplicate candidate observation identity")
        if matches:
            i = matches[0]
            selected = reconcile(records[i], normalized)
            if selected != records[i]:
                records[i] = selected
                self._bounded_candidate_rewrite(path, records)
            return path
        self._bounded_candidate_rewrite(path, [*records, normalized])
        return path

    def _bounded_candidate_rewrite(self, path: Path, records: list[dict[str, Any]]) -> None:
        size = sum(len(json.dumps(Store._json_safe(record), ensure_ascii=False,
                                  sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")) + 1
                   for record in records)
        if size > MAX_CANDIDATE_BYTES:
            raise ValueError(f"Candidate observation partition exceeds {MAX_CANDIDATE_BYTES} bytes: {path.name}")
        self._rewrite_jsonl(path, records)

    def record_signal_outcome(self, record: dict[str, Any]) -> bool:
        """Append an outcome event once per signal/event/horizon/model/1H candle."""
        required = (
            "signal_id", "outcome_event", "evaluation_horizon", "exit_model_version",
            "as_of_1h_open_time_ms",
        )
        missing = [field for field in required if field not in record]
        if missing:
            raise ValueError(f"Signal outcome missing required fields: {', '.join(missing)}")
        normalized = dict(record)
        for field in ("signal_id", "outcome_event", "evaluation_horizon", "exit_model_version"):
            normalized[field] = str(normalized[field]).strip()
        if not all(normalized[field] for field in ("signal_id", "outcome_event", "evaluation_horizon", "exit_model_version")):
            raise ValueError("Signal outcome identity fields must be non-empty")
        normalized["as_of_1h_open_time_ms"] = int(normalized["as_of_1h_open_time_ms"])
        stamp = normalized.get("event_at")
        if stamp is None:
            stamp = normalized.get("as_of_1h_open_time_ms")
        parsed_stamp = self._as_utc_datetime(stamp)
        normalized.setdefault("event_at", parsed_stamp.isoformat())
        key = self._signal_outcome_key(normalized)
        if self._signal_outcome_keys is None:
            self._signal_outcome_keys = {
                self._signal_outcome_key(item)
                for item in self._read_monthly_jsonl(self.signal_outcomes_dir)
            }
        if key in self._signal_outcome_keys:
            return False
        path = self._monthly_jsonl_path(self.signal_outcomes_dir, parsed_stamp)
        self._append_jsonl(path, normalized)
        self._signal_outcome_keys.add(key)
        if self._signal_outcomes_cache is not None:
            self._signal_outcomes_cache.append(normalized)
        return True

    def signal_evaluations(self) -> list[dict[str, Any]]:
        return sorted(
            self._read_monthly_jsonl(self.signal_evaluations_dir),
            key=lambda item: (str(item.get("evaluated_at") or ""), self._signal_evaluation_key(item)),
        )

    def signal_outcomes(self) -> list[dict[str, Any]]:
        if self._signal_outcomes_cache is None:
            self._signal_outcomes_cache = self._read_monthly_jsonl(self.signal_outcomes_dir)
        return sorted(
            self._signal_outcomes_cache,
            key=lambda item: (int(item.get("as_of_1h_open_time_ms") or 0), self._signal_outcome_key(item)),
        )

    def latest_signal_outcome(
        self, signal_id: str, *, outcome_event: str = "SIGNAL_PROGRESS",
        exit_model_version: str = "STRUCTURAL_1H_V1",
    ) -> dict[str, Any] | None:
        records = [
            item for item in self.signal_outcomes()
            if str(item.get("signal_id") or "") == str(signal_id)
            and str(item.get("outcome_event") or "").upper() == outcome_event.upper()
            and str(item.get("exit_model_version") or "") == exit_model_version
        ]
        return max(records, key=lambda item: int(item.get("as_of_1h_open_time_ms") or 0), default=None)

    def active_notification_states(
        self,
        *,
        recipient_keys: list[str],
        contract_type: str | None = None,
    ) -> list[dict[str, Any]]:
        """Return latest current-schema active alerts per scenario, recipient and contract."""
        allowed_recipients = {str(value) for value in recipient_keys if str(value)}
        if not allowed_recipients:
            return []
        expected_contract = str(contract_type).upper() if contract_type else None
        latest_by_key: dict[tuple[str, str, str], dict[str, Any]] = {}
        for item in self._current_notification_records():
            group = str(item.get("event_group") or "")
            fingerprint = str(item.get("fingerprint") or "")
            state = str(item.get("event_state") or "").upper()
            recipient = str(item.get("recipient_key") or "")
            stored_contract = str(item.get("contract_type") or "").upper()
            if (
                not group or not fingerprint or state not in _NOTIFICATION_LIFECYCLE_STATES
                or not recipient or not stored_contract
            ):
                continue
            if allowed_recipients and recipient not in allowed_recipients:
                continue
            if expected_contract and stored_contract != expected_contract:
                continue
            latest_by_key[(group, recipient, stored_contract)] = item

        active: list[dict[str, Any]] = []
        for item in latest_by_key.values():
            if str(item.get("event_state") or "").upper() != "ACTIVE":
                continue
            if str(item.get("delivery_status") or "").upper() not in {"SENT", "UNKNOWN"}:
                continue
            direction = str(item.get("direction") or "").upper()
            level = item.get("invalidation_level")
            if direction not in {"LONG", "SHORT"}:
                continue
            if (
                not isinstance(level, (int, float))
                or isinstance(level, bool)
                or not math.isfinite(float(level))
                or float(level) <= 0
            ):
                continue
            active.append(dict(item))
        return active

    def pending_terminal_progress(self, *, recipient_keys: list[str], contract_type: str | None = None) -> list[dict[str,Any]]:
        """Recover terminal progress from durable lifecycle, independent of Telegram delivery."""
        if not recipient_keys:
            return []
        allowed=set(recipient_keys)
        expected=str(contract_type).upper() if contract_type else None
        originals={}
        targets={}
        active={(r["contract_type"],r["event_key"]) for r in self.active_notification_states(recipient_keys=recipient_keys,contract_type=contract_type)}
        for r in self._current_notification_records():
            if r.get("recipient_key") not in allowed or (expected and r.get("contract_type")!=expected):
                continue
            if r.get("delivery_status") not in {"SENT","UNKNOWN"}: continue
            if r.get("event_state")=="ACTIVE" and isinstance(r.get("signal_opened_at_ms"),int) and r.get("entry_reference") is not None:
                originals.setdefault((r["contract_type"],r["event_key"]),r)
            if r.get("event_state") in {"CANCELLED","REVERSED"} and isinstance(r.get("outcome_as_of_1h_open_time_ms"),int):
                for event_key in r.get("related_event_keys") or []:
                    key=(r["contract_type"],event_key)
                    targets[key]=max(targets.get(key,0),r["outcome_as_of_1h_open_time_ms"])
        # One cursor per analytical signal (not per Telegram recipient).
        cursors={}
        for r in self.signal_outcomes():
            if r.get("outcome_event")=="SIGNAL_PROGRESS":
                signal=r.get("signal_id")
                cursors[signal]=max(cursors.get(signal,0),int(r.get("as_of_1h_open_time_ms") or 0))
        pending=[]
        for key,target in targets.items():
            original=originals.get(key)
            if not original or key in active: continue
            if target < (original["signal_opened_at_ms"]//3600000)*3600000: continue
            signal=hashlib.sha256(f"{key[0]}|{key[1]}".encode()).hexdigest()
            if cursors.get(signal,0)<target:
                pending.append({**original,"progress_terminal_as_of_1h_open_time_ms":target})
        return pending

    def start_run(self) -> str:
        run_id = uuid.uuid4().hex
        self._append_jsonl(self.runs_path, {
            "record_type": "run_started",
            "run_id": run_id,
            "started_at": datetime.now(timezone.utc).isoformat(),
        })
        return run_id

    def finish_run(
        self, run_id: str, row_count: int, result_count: int,
        status: str = "OK", error: str | None = None,
    ) -> None:
        self._append_jsonl(self.runs_path, {
            "record_type": "run_finished",
            "run_id": run_id,
            "completed_at": datetime.now(timezone.utc).isoformat(),
            "row_count": int(row_count),
            "result_count": int(result_count),
            "status": status,
            "error": error,
        })

    @staticmethod
    def _universe_candle_key(record: dict[str, Any]) -> tuple[str, int]:
        return (
            str(record.get("symbol") or "").upper(),
            int(record["open_time_ms"]),
        )

    def _ensure_universe_candle_keys(self) -> set[tuple[str, int]]:
        if self._universe_candle_keys is None:
            keys: set[tuple[str, int]] = set()
            for item in self._read_monthly_jsonl(self.universe_candles_1h_dir):
                try:
                    keys.add(self._universe_candle_key(item))
                except (KeyError, TypeError, ValueError):
                    continue
            self._universe_candle_keys = keys
        return self._universe_candle_keys

    def has_universe_candle_1h(self, symbol: str, open_time_ms: int) -> bool:
        return (str(symbol).upper(), int(open_time_ms)) in self._ensure_universe_candle_keys()

    def record_universe_candle_1h(self, record: dict[str, Any]) -> bool:
        """Append one closed 1H candle for counterfactual replay (deduped by symbol + open_time_ms)."""
        required = ("symbol", "open_time_ms", "close_time_ms", "open", "high", "low", "close")
        missing = [field for field in required if field not in record or record[field] is None]
        if missing:
            raise ValueError(f"Universe 1H candle missing required fields: {', '.join(missing)}")
        normalized = dict(record)
        normalized["symbol"] = str(normalized["symbol"]).upper().strip()
        if not normalized["symbol"]:
            raise ValueError("Universe 1H candle symbol must be non-empty")
        normalized["open_time_ms"] = int(normalized["open_time_ms"])
        normalized["close_time_ms"] = int(normalized["close_time_ms"])
        key = self._universe_candle_key(normalized)
        keys = self._ensure_universe_candle_keys()
        if key in keys:
            return False
        path = self._monthly_jsonl_path(self.universe_candles_1h_dir, normalized["open_time_ms"])
        self._append_jsonl(path, normalized)
        keys.add(key)
        return True

    def universe_candles_1h(self, symbol: str | None = None) -> list[dict[str, Any]]:
        records = self._read_monthly_jsonl(self.universe_candles_1h_dir)
        if symbol is not None:
            expected = str(symbol).upper()
            records = [item for item in records if str(item.get("symbol") or "").upper() == expected]
        return sorted(
            records,
            key=lambda item: (str(item.get("symbol") or ""), int(item.get("open_time_ms") or 0)),
        )

    def prune(
        self,
        *,
        snapshot_retention_days: int = 30,
        run_retention_days: int = 90,
        notification_retention_days: int = 180,
        signal_evaluation_retention_days: int = 180,
        signal_outcome_retention_days: int = 365,
        isolate_analytics: bool = False,
        candidate_observation_retention_days: int = 30,
        universe_candles_retention_days: int = 90,
        pre_send_rejections_retention_days: int = 90,
    ) -> dict[str, int]:
        """Compact expired JSONL history without changing retained observations."""
        with _directory_lock(self.data_dir):
            return self._prune_locked(
                snapshot_retention_days=snapshot_retention_days, run_retention_days=run_retention_days,
                notification_retention_days=notification_retention_days,
                signal_evaluation_retention_days=signal_evaluation_retention_days,
                signal_outcome_retention_days=signal_outcome_retention_days, isolate_analytics=isolate_analytics,
                candidate_observation_retention_days=candidate_observation_retention_days,
                universe_candles_retention_days=universe_candles_retention_days,
                pre_send_rejections_retention_days=pre_send_rejections_retention_days,
            )

    def _prune_locked(
        self, *, snapshot_retention_days, run_retention_days, notification_retention_days,
        signal_evaluation_retention_days, signal_outcome_retention_days, isolate_analytics,
        candidate_observation_retention_days, universe_candles_retention_days,
        pre_send_rejections_retention_days,
    ) -> dict[str, int]:
        # The root lock now excludes concurrent append/merge. Never use a
        # possibly stale pre-lock manifest cache to choose rows for deletion.
        self._manifests_cache = None
        self._history_cache = None
        self._manifests_cache_signature = None
        self._history_cache_signature = None
        # Validate critical lifecycle state before any retention rewrite.
        raw_notifications = self._current_notification_records()
        # P1 PREPARED/terminal intent records are retained indefinitely. The
        # notification journal is their durable lifecycle evidence; expiring a
        # resolved ACTIVE/CANCELLED/reversal sequence would reclassify the old
        # claim as unresolved and suppress every future fingerprint for that
        # recipient/pair. Preserve the entire small lifecycle journal once P1
        # intent collection begins rather than trying to infer its lineage.
        # New claims acquire this same root lock, so the retention decision
        # cannot race an intent created during pruning.
        preserve_p1_lineage = any(
            row.get("status") == "PREPARED" and row.get("state") in {"P1_ENTRY", "P1_CANCEL", "P1_REVERSAL"}
            for row in ResearchHistory(self.data_dir).iter_deliveries()
        )
        now = datetime.now(timezone.utc)
        snapshot_cutoff = now - timedelta(days=max(9, snapshot_retention_days))
        run_cutoff = now - timedelta(days=max(1, run_retention_days))
        notification_cutoff = now - timedelta(days=max(1, notification_retention_days))

        manifests = self._snapshot_manifests()
        kept_manifests: list[dict[str, Any]] = []
        for item in manifests:
            try:
                timestamp = datetime.fromisoformat(str(item["fetched_at"]))
                if timestamp.tzinfo is None:
                    timestamp = timestamp.replace(tzinfo=timezone.utc)
            except (KeyError, TypeError, ValueError):
                continue
            if timestamp >= snapshot_cutoff:
                kept_manifests.append(item)

        deleted_snapshots = len(manifests) - len(kept_manifests)
        keep_ids = {str(item.get("snapshot_id")) for item in kept_manifests if item.get("snapshot_id")}
        all_rows = list(self._read_jsonl(self.market_rows_path))
        kept_rows = [item for item in all_rows if str(item.get("snapshot_id")) in keep_ids]
        # Deletion reverses the insertion order: remove committed manifests
        # first. A crash before row cleanup can only leave orphan rows, never
        # a committed manifest pointing to missing data. Orphans are ignored
        # by readers/merge and the next prune can safely remove them.
        if deleted_snapshots:
            self._rewrite_jsonl(self.snapshots_path, kept_manifests)
            self._manifests_cache = kept_manifests
            self._manifests_cache_signature = self._file_signature(self.snapshots_path)
            self._history_cache = None
        if len(kept_rows) != len(all_rows):
            self._rewrite_jsonl(self.market_rows_path, kept_rows)
            self._history_cache = None

        runs = list(self._read_jsonl(self.runs_path))
        kept_runs: list[dict[str, Any]] = []
        for item in runs:
            timestamp_value = item.get("completed_at") or item.get("started_at")
            try:
                timestamp = datetime.fromisoformat(str(timestamp_value))
                if timestamp.tzinfo is None:
                    timestamp = timestamp.replace(tzinfo=timezone.utc)
            except (TypeError, ValueError):
                continue
            if timestamp >= run_cutoff:
                kept_runs.append(item)
        deleted_runs = len(runs) - len(kept_runs)
        if deleted_runs:
            self._rewrite_jsonl(self.runs_path, kept_runs)

        notifications = raw_notifications

        # Protect the newest active lifecycle record for every exact
        # scenario-recipient-contract tuple. No inferred recipient or contract
        # scope is accepted.
        latest_state: dict[tuple[str, str, str], dict[str, Any]] = {}
        for item in notifications:
            group = str(item.get("event_group") or "")
            fingerprint = str(item.get("fingerprint") or "")
            state = str(item.get("event_state") or "").upper()
            recipient = str(item.get("recipient_key") or "")
            contract_scope = str(item.get("contract_type") or "").upper()
            if (
                not group or not fingerprint or state not in _NOTIFICATION_LIFECYCLE_STATES
                or not recipient or not contract_scope
            ):
                continue
            latest_state[(group, recipient, contract_scope)] = item
        active_signal_records = [
            item for item in latest_state.values()
            if str(item.get("event_state") or "").upper() == "ACTIVE"
            and str(item.get("delivery_status") or "").upper() in {"SENT", "UNKNOWN"}
            and str(item.get("direction") or "").upper() in {"LONG", "SHORT"}
            and isinstance(item.get("invalidation_level"), (int, float))
            and not isinstance(item.get("invalidation_level"), bool)
            and math.isfinite(float(item["invalidation_level"]))
            and float(item["invalidation_level"]) > 0
        ]
        protected_ids = {id(item) for item in active_signal_records}
        # Keep outcome history for every still-active signal. A position may
        # outlive the normal outcome retention window; dropping its accumulated
        # MFE/MAE would reset the path when the next 1H candle arrives.
        active_signal_ids = {
            hashlib.sha256(
                f"{str(item.get('contract_type') or '').upper()}|{item.get('event_key') or ''}".encode("utf-8")
            ).hexdigest()
            for item in active_signal_records
            if item.get("event_key")
        }
        # A reversal marker is a durable transaction journal entry. Keep it
        # beyond normal notification retention until its new event lifecycle
        # state exists; otherwise a long outage could prune the only recovery
        # record after the old event was already marked REVERSED.
        for item in notifications:
            if (
                str(item.get("event_state") or "").upper() != "SENT"
                or not str(item.get("event_group") or "").startswith("REVERSAL|")
            ):
                continue
            parts = str(item.get("event_key") or "").split("|", 4)
            if len(parts) != 5 or parts[0] != "REVERSAL":
                continue
            new_group = parts[4].rsplit("|", 1)[0]
            state_key = (
                new_group,
                str(item.get("recipient_key") or ""),
                str(item.get("contract_type") or "").upper(),
            )
            latest_new = latest_state.get(state_key)
            if latest_new is None:
                protected_ids.add(id(item))
                continue
            new_event_key = parts[4]
            if str(latest_new.get("event_key") or "") == new_event_key:
                continue
            try:
                previous_at = datetime.fromisoformat(str(latest_new["sent_at"]))
                marker_at = datetime.fromisoformat(str(item["sent_at"]))
                if previous_at.tzinfo is None:
                    previous_at = previous_at.replace(tzinfo=timezone.utc)
                if marker_at.tzinfo is None:
                    marker_at = marker_at.replace(tzinfo=timezone.utc)
            except (KeyError, TypeError, ValueError):
                # If ordering cannot be established, retain the journal marker;
                # pruning must not destroy the only possible recovery record.
                protected_ids.add(id(item))
                continue
            if previous_at < marker_at:
                protected_ids.add(id(item))
        kept_notifications: list[dict[str, Any]] = list(notifications) if preserve_p1_lineage else []
        if not preserve_p1_lineage:
            for item in notifications:
                try:
                    timestamp = datetime.fromisoformat(str(item["sent_at"]))
                    if timestamp.tzinfo is None:
                        timestamp = timestamp.replace(tzinfo=timezone.utc)
                except (KeyError, TypeError, ValueError):
                    continue
                if timestamp >= notification_cutoff or id(item) in protected_ids:
                    kept_notifications.append(item)
        deleted_notifications = len(raw_notifications) - len(kept_notifications)
        if deleted_notifications:
            self._rewrite_jsonl(self.notifications_path, kept_notifications)
        self._notification_cache = kept_notifications
        self._notification_cache_signature = self._notification_file_signature()

        def prune_stream(method, directory, **kwargs):
            try:
                return method(directory, **kwargs)
            except ValueError:
                if not isolate_analytics:
                    raise
                log.exception("Invalid analytics journal in %s, leaving invalid file untouched", directory)
                return 0

        deleted_evaluations = prune_stream(self._prune_monthly_records,
            self.signal_evaluations_dir, timestamp_field="evaluated_at",
            cutoff=now - timedelta(days=max(1, signal_evaluation_retention_days)),
        )
        deleted_outcomes = prune_stream(self._prune_monthly_records,
            self.signal_outcomes_dir, timestamp_field="event_at",
            cutoff=now - timedelta(days=max(1, signal_outcome_retention_days)),
            preserve_signal_ids=active_signal_ids,
        )
        deleted_decisions = prune_stream(self._prune_hourly_records, self.decision_attempts_dir,
            timestamp_field="attempted_at", cutoff=now-timedelta(days=max(1,candidate_observation_retention_days)))
        deleted_candidate_observations = prune_stream(self._prune_hourly_records,
            self.candidate_observations_dir, timestamp_field="fetched_at",
            cutoff=now - timedelta(days=max(1, candidate_observation_retention_days)),
        )
        deleted_universe_candles = prune_stream(self._prune_monthly_records,
            self.universe_candles_1h_dir, timestamp_field="open_time_ms",
            cutoff=now - timedelta(days=max(1, universe_candles_retention_days)),
        )
        deleted_pre_send_rejections = prune_stream(self._prune_hourly_records,
            self.pre_send_rejections_dir, timestamp_field="rejected_at",
            cutoff=now - timedelta(days=max(1, pre_send_rejections_retention_days)),
        )
        self._signal_evaluation_keys = None
        self._signal_outcome_keys = None
        self._signal_outcomes_cache = None
        self._universe_candle_keys = None
        self._pre_send_rejection_keys = None
        self._decision_attempt_keys = None

        if isolate_analytics:
            cutoff = now - timedelta(days=max(1, signal_outcome_retention_days))
            try:
                for record in self._notification_cache:
                    if self._as_utc_datetime(record["sent_at"]) >= cutoff:
                        self._project_notification(record)
            except (ValueError, TypeError, OverflowError, OSError):
                log.exception("Outcome recovery deferred. Notification history retained")

        return {
            "snapshots_deleted": deleted_snapshots,
            "runs_deleted": deleted_runs,
            "notifications_deleted": deleted_notifications,
            "signal_evaluations_deleted": deleted_evaluations,
            "signal_outcomes_deleted": deleted_outcomes,
            "candidate_observations_deleted": deleted_candidate_observations,
            "decision_attempts_deleted": deleted_decisions,
            "universe_candles_1h_deleted": deleted_universe_candles,
            "pre_send_rejections_deleted": deleted_pre_send_rejections,
        }

    def _prune_hourly_records(
        self, directory: Path, *, timestamp_field: str, cutoff: datetime,
    ) -> int:
        """Prune UTC hourly candidate-observation records."""
        deleted = 0
        for path in self._hourly_files(directory):
            records = self._read_jsonl_strict(path)
            kept: list[dict[str, Any]] = []
            for item in records:
                try:
                    stamp = self._as_utc_datetime(item.get(timestamp_field))
                except (TypeError, ValueError, OverflowError):
                    # Preserve malformed telemetry for explicit investigation.
                    kept.append(item)
                    continue
                validate_partition(path.name, stamp)
                if stamp >= cutoff:
                    kept.append(item)
                else:
                    deleted += 1
            if len(kept) != len(records):
                if kept:
                    self._rewrite_jsonl(path, kept)
                else:
                    path.unlink(missing_ok=True)
        return deleted

    def _prune_monthly_records(
        self, directory: Path, *, timestamp_field: str, cutoff: datetime,
        preserve_signal_ids: set[str] | None = None,
    ) -> int:
        deleted = 0
        for path in self._monthly_files(directory):
            records = self._read_jsonl_strict(path)
            kept: list[dict[str, Any]] = []
            for item in records:
                value = item.get(timestamp_field)
                if value is None and timestamp_field == "event_at":
                    value = item.get("as_of_1h_open_time_ms")
                try:
                    stamp = self._as_utc_datetime(value)
                except (TypeError, ValueError, OverflowError):
                    # Invalid timestamps are retained for manual inspection;
                    # pruning must not silently destroy malformed audit data.
                    kept.append(item)
                    continue
                if (
                    stamp >= cutoff
                    or (
                        timestamp_field == "event_at"
                        and str(item.get("signal_id") or "") in (preserve_signal_ids or set())
                    )
                ):
                    kept.append(item)
                else:
                    deleted += 1
            if len(kept) != len(records):
                if kept:
                    self._rewrite_jsonl(path, kept)
                else:
                    path.unlink(missing_ok=True)
        return deleted
