#!/usr/bin/env python3
"""Safely re-arm one permanently failed Telegram notification for a later scan.

Run with ``python -m screener.rearm_failed_notification --help``.
The command is read-only by default. Use --apply only after fixing the cause of
Telegram's permanent rejection (for example, chat ID or bot permissions).
Always copy the exact event_key, recipient_key and contract_type from
``data/notifications.jsonl``. The recipient_key is the stored HMAC value, not
the raw Telegram chat ID. With --apply, the command backs up the JSONL file and
removes only records whose event_state and delivery_status are both FAILED.
A matching durable P1 delivery claim always blocks this command; manual
review of the authoritative claim is required. No claim is ever removed or
rewritten. A legacy event without such a claim may be retried only while
the market trigger is still valid and fresh.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path

from .state_schema import ensure_state_schema
from .history import ResearchHistory, _directory_lock
from .merge_state import _canonical, _read_jsonl, _write_atomic


def rearm_failed_notification(
    data_dir: Path,
    event_key: str,
    recipient_key: str,
    contract_type: str,
    *,
    apply: bool = False,
) -> dict[str, str | int | bool]:
    """Remove only the exact terminal FAILED record, retaining a backup."""
    event_key = str(event_key).strip()
    recipient_key = str(recipient_key).strip()
    contract_type = str(contract_type).strip().upper()
    if not event_key or not recipient_key or not contract_type:
        raise ValueError("event_key, recipient_key and contract_type must be non-empty")

    ensure_state_schema(Path(data_dir),create=False,validate_tree=True)
    path = Path(data_dir) / "notifications.jsonl"
    if not path.is_file():
        raise FileNotFoundError(f"Notification history does not exist: {path}")
    # Apply and inspection share the same directory lock as Store append,
    # retention and target-side merge. Inspection creates no files.
    with _directory_lock(Path(data_dir)):
        return _rearm_locked(path, event_key, recipient_key, contract_type, apply=apply)



def _matching_p1_claims(data_dir, event_key, recipient_key, contract_type):
    """Match the exact key namespace used by service._P1Intent.

    Entry failures use the original event key; permanent cancellation and
    reversal failures add FAILED| to the stable intent key. Generation belongs
    to the claim episode, not to the underlying stable event hash.
    """
    keys = {event_key}
    if event_key.startswith(("FAILED|CANCEL|", "FAILED|REVERSAL|")):
        keys.add(event_key.removeprefix("FAILED|"))
    hashes = {hashlib.sha256(f"{contract_type}|{key}".encode()).hexdigest() for key in keys}
    recipient = recipient_key.removeprefix("hmac-sha256:")
    prepared, terminals = {}, {}
    for record in ResearchHistory(data_dir).iter_deliveries():
        if record["status"] == "PREPARED":
            intent = record.get("intent") or {}
            if (record.get("state") in {"P1_ENTRY", "P1_CANCEL", "P1_REVERSAL"}
                    and record.get("recipient_hash") == recipient
                    and intent.get("contract_type") == contract_type
                    and intent.get("event_key_sha256") in hashes):
                prepared[record["delivery_id"]] = record
        else:
            terminals[record["delivery_id"]] = record["status"]
    return [terminals.get(did, "PREPARED") for did in prepared]

def _rearm_locked(path, event_key, recipient_key, contract_type, *, apply):
    records = _read_jsonl(path, strict_tail=True)
    matching_indices = [
        index for index, record in enumerate(records)
        if record.get("event_key") == event_key
        and record.get("recipient_key") == recipient_key
        and str(record.get("contract_type") or "").upper() == contract_type
    ]
    if not matching_indices:
        raise ValueError("No notification record matches the exact event, recipient and contract")

    matching = [records[index] for index in matching_indices]
    if any(
        str(record.get("event_state") or "").upper() != "FAILED"
        or str(record.get("delivery_status") or "").upper() != "FAILED"
        for record in matching
    ):
        raise ValueError("A matching notification is not exclusively terminal FAILED; refusing to re-arm it")

    result: dict[str, str | int | bool] = {
        "event_key": event_key,
        "recipient_key": recipient_key,
        "contract_type": contract_type,
        "matching_records": len(matching_indices),
        "applied": False,
    }
    claims = _matching_p1_claims(path.parent, event_key, recipient_key, contract_type)
    result["blocked"] = bool(claims)
    result["durable_claim_count"] = len(claims)
    if claims:
        statuses = ", ".join(sorted(set(claims)))
        reason = f"Durable P1 claim exists ({statuses}); manual review required; no re-arm permitted"
        result["reason"] = reason
        if apply:
            raise ValueError(reason)
        return result
    if not apply:
        return result

    backup = path.with_name(
        f"{path.name}.before-rearm-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')}-{uuid.uuid4().hex[:8]}.bak"
    )
    with backup.open("xb") as stream:
        stream.write(path.read_bytes())
        stream.flush()
        os.fsync(stream.fileno())
    dfd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(dfd)
    finally:
        os.close(dfd)
    remove = set(matching_indices)
    retained = [record for index, record in enumerate(records) if index not in remove]
    _write_atomic(path, "".join(_canonical(record) + "\n" for record in retained))
    result["applied"] = True
    result["backup"] = str(backup)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog=(
            "First run without --apply to inspect the exact match. After applying, "
            "review and commit data/notifications.jsonl to the scanner branch. "
            "Re-arming does not force-send an expired signal."
        ),
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--event-key", required=True)
    parser.add_argument("--recipient-key", required=True, help="Stored HMAC recipient key, not the Telegram chat ID")
    parser.add_argument("--contract-type", required=True)
    parser.add_argument("--apply", action="store_true", help="Write the change; otherwise only show what would be removed")
    args = parser.parse_args()
    result = rearm_failed_notification(
        args.data_dir, args.event_key, args.recipient_key, args.contract_type, apply=args.apply,
    )
    for key, value in result.items():
        print(f"{key}: {value}")
    if not args.apply:
        if result.get("blocked"):
            print("Dry-run only. Durable claim blocks --apply: review authoritative state manually.")
        else:
            print("Dry-run only. Add --apply after correcting the Telegram configuration/problem.")


if __name__ == "__main__":
    main()
