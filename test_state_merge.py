from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from screener.merge_state import merge_state
from screener.models import MarketRow
from screener.storage import Store


@pytest.fixture(autouse=True)
def fresh_schema_fixtures(tmp_path):
    from screener.state_schema import ensure_state_schema
    for folder in ("remote","local","target","remote-old","local-new","target-pruned"):
        ensure_state_schema(tmp_path/folder,create=True)


def _write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(item, sort_keys=True, separators=(",", ":")) + "\n" for item in records))


def _snapshot(snapshot_id: str, fetched_at: str, symbol: str, name: str) -> tuple[dict, dict]:
    row = MarketRow(symbol=symbol, name=name, price=1.0, chg24_pct=1.0).to_dict()
    row.pop("raw", None)
    manifest = {
        "record_type": "snapshot",
        "snapshot_id": snapshot_id,
        "fetched_at": fetched_at,
        "contract_type": "PERPETUAL",
        "row_count": 1,
        "snapshot_hash": Store._canonical_snapshot("PERPETUAL", [row]),
    }
    market_row = {
        "record_type": "market_row", "snapshot_id": snapshot_id,
        "symbol": symbol, "data": row,
    }
    return manifest, market_row


def test_merge_state_preserves_concurrent_snapshots_notifications_and_latest_poll(tmp_path):
    remote, local, target = tmp_path / "remote", tmp_path / "local", tmp_path / "target"
    remote_manifest, remote_row = _snapshot("remote-1", "2026-11-16T10:00:00+00:00", "BTCUSDT_PERP", "Bitcoin")
    local_manifest, local_row = _snapshot("local-1", "2026-11-16T10:05:00+00:00", "BTCUSDT_PERP", "Bitcoin")
    remote_notification = {
        "record_type": "notification", "event_key": "event-1", "sent_at": "2026-11-16T10:01:00+00:00",
        "delivery_status": "SENT", "recipient_key": "recipient", "contract_type": "PERPETUAL",
    }
    local_notification = {
        "record_type": "notification", "event_key": "event-2", "sent_at": "2026-11-16T10:06:00+00:00",
        "delivery_status": "SENT", "recipient_key": "recipient", "contract_type": "PERPETUAL",
    }
    _write_jsonl(remote / "snapshots.jsonl", [remote_manifest])
    _write_jsonl(remote / "market_rows.jsonl", [remote_row])
    _write_jsonl(remote / "notifications.jsonl", [remote_notification])
    (remote / "poll_state.json").write_text(json.dumps({
        "schema_version": 1,
        "contracts": {"PERPETUAL": {"snapshot_hash": "old", "polled_at": "2026-11-16T10:00:00+00:00"}},
    }))

    _write_jsonl(local / "snapshots.jsonl", [local_manifest])
    _write_jsonl(local / "market_rows.jsonl", [local_row])
    _write_jsonl(local / "notifications.jsonl", [local_notification])
    (local / "poll_state.json").write_text(json.dumps({
        "schema_version": 1,
        "contracts": {"PERPETUAL": {"snapshot_hash": "new", "polled_at": "2026-11-16T10:05:00+00:00"}},
    }))
    target.mkdir(exist_ok=True)
    for file in ("snapshots.jsonl", "market_rows.jsonl", "notifications.jsonl", "poll_state.json"):
        (target / file).write_bytes((remote / file).read_bytes())

    merge_state(local, target)

    store = Store(target, create_files=False)
    history = store.recent_symbol_history("BTCUSDT_PERP", limit=5, contract_type="PERPETUAL")
    assert len(history) == 2
    assert [item["_snapshot_id"] for item in history] == ["remote-1", "local-1"]
    notifications = [json.loads(line) for line in (target / "notifications.jsonl").read_text().splitlines()]
    assert [item["event_key"] for item in notifications] == ["event-1", "event-2"]
    poll_state = json.loads((target / "poll_state.json").read_text())
    assert poll_state["contracts"]["PERPETUAL"]["snapshot_hash"] == "new"

    # Retrying persistence after an uncertain git-push result must be idempotent.
    first_snapshot_bytes = (target / "snapshots.jsonl").read_bytes()
    first_row_bytes = (target / "market_rows.jsonl").read_bytes()
    first_notification_bytes = (target / "notifications.jsonl").read_bytes()
    merge_state(local, target)
    assert (target / "snapshots.jsonl").read_bytes() == first_snapshot_bytes
    assert (target / "market_rows.jsonl").read_bytes() == first_row_bytes
    assert (target / "notifications.jsonl").read_bytes() == first_notification_bytes


def test_merge_state_keeps_latest_binance_cooldown_from_either_runner(tmp_path):
    remote, local, target = tmp_path / "remote", tmp_path / "local", tmp_path / "target"
    remote.mkdir(exist_ok=True)
    local.mkdir(exist_ok=True)
    target.mkdir(exist_ok=True)
    for folder, cooldown in ((remote, "2026-11-17T09:10:00+00:00"), (local, "2026-11-17T09:15:00+00:00")):
        (folder / "poll_state.json").write_text(json.dumps({
            "schema_version": 1,
            "contracts": {},
            "binance_cooldown_until": cooldown,
        }))
    (target / "poll_state.json").write_bytes((remote / "poll_state.json").read_bytes())

    merge_state(local, target)

    merged = json.loads((target / "poll_state.json").read_text())
    assert merged["binance_cooldown_until"] == "2026-11-17T09:15:00+00:00"


def test_merge_state_rejects_conflicting_duplicate_snapshot_manifest(tmp_path):
    remote, local, target = tmp_path / "remote", tmp_path / "local", tmp_path / "target"
    manifest, row = _snapshot("same-id", "2026-11-16T10:00:00+00:00", "BTCUSDT_PERP", "Bitcoin")
    conflicting = {**manifest, "fetched_at": "2026-11-16T10:05:00+00:00"}
    _write_jsonl(remote / "snapshots.jsonl", [manifest])
    _write_jsonl(remote / "market_rows.jsonl", [row])
    _write_jsonl(local / "snapshots.jsonl", [conflicting])
    _write_jsonl(local / "market_rows.jsonl", [row])
    _write_jsonl(remote / "notifications.jsonl", [])
    _write_jsonl(local / "notifications.jsonl", [])
    target.mkdir(exist_ok=True)
    for file in ("snapshots.jsonl", "market_rows.jsonl", "notifications.jsonl"):
        (target / file).write_bytes((remote / file).read_bytes())

    with pytest.raises(ValueError, match="Conflicting snapshot manifests"):
        merge_state(local, target)


def test_merge_state_discards_uncommitted_market_rows_without_snapshot_manifest(tmp_path):
    remote, local, target = tmp_path / "remote", tmp_path / "local", tmp_path / "target"
    manifest, row = _snapshot("known-id", "2026-11-16T10:00:00+00:00", "BTCUSDT_PERP", "Bitcoin")
    _write_jsonl(remote / "snapshots.jsonl", [manifest])
    _write_jsonl(remote / "market_rows.jsonl", [row])
    _write_jsonl(remote / "notifications.jsonl", [])
    _write_jsonl(local / "snapshots.jsonl", [])
    orphan = {**row, "snapshot_id": "orphan-id"}
    _write_jsonl(local / "market_rows.jsonl", [orphan])
    _write_jsonl(local / "notifications.jsonl", [])
    target.mkdir(exist_ok=True)
    for file in ("snapshots.jsonl", "market_rows.jsonl", "notifications.jsonl"):
        (target / file).write_bytes((remote / file).read_bytes())

    merge_state(local, target)
    merged_rows = [json.loads(line) for line in (target / "market_rows.jsonl").read_text().splitlines()]
    assert [item["snapshot_id"] for item in merged_rows] == ["known-id"]


def test_merge_state_rejects_conflicting_poll_states_with_same_timestamp(tmp_path):
    remote, local, target = tmp_path / "remote", tmp_path / "local", tmp_path / "target"
    remote.mkdir(exist_ok=True)
    local.mkdir(exist_ok=True)
    target.mkdir(exist_ok=True)
    timestamp = "2026-11-16T10:00:00+00:00"
    (remote / "poll_state.json").write_text(json.dumps({
        "schema_version": 1,
        "contracts": {"PERPETUAL": {"snapshot_hash": "hash-a", "polled_at": timestamp}},
    }))
    (local / "poll_state.json").write_text(json.dumps({
        "schema_version": 1,
        "contracts": {"PERPETUAL": {"snapshot_hash": "hash-b", "polled_at": timestamp}},
    }))
    (target / "poll_state.json").write_bytes((remote / "poll_state.json").read_bytes())

    with pytest.raises(ValueError, match="same polled_at timestamp"):
        merge_state(local, target)


def test_merge_state_fails_closed_on_unterminated_notification_tail(tmp_path):
    remote, local, target = tmp_path / "remote", tmp_path / "local", tmp_path / "target"
    manifest, row = _snapshot("committed", "2026-11-16T10:00:00+00:00", "BTCUSDT_PERP", "Bitcoin")
    _write_jsonl(remote / "snapshots.jsonl", [manifest])
    _write_jsonl(remote / "market_rows.jsonl", [row])
    _write_jsonl(remote / "notifications.jsonl", [])
    (local / "snapshots.jsonl").parent.mkdir(parents=True, exist_ok=True)
    (local / "snapshots.jsonl").write_bytes(b"{\"partial\":")
    (local / "market_rows.jsonl").write_bytes(b"")
    (local / "notifications.jsonl").write_bytes(b"{\"record_type\":\"notification\"")
    target.mkdir(exist_ok=True)
    for file in ("snapshots.jsonl", "market_rows.jsonl", "notifications.jsonl"):
        (target / file).write_bytes((remote / file).read_bytes())

    with pytest.raises(ValueError, match="Invalid JSONL record"):
        merge_state(local, target)

    # Snapshot/row readers can still discard an unterminated tail; notification
    # markers deliberately use strict_tail=True because they guard external sends.
    from screener.merge_state import _read_jsonl
    assert _read_jsonl(local / "snapshots.jsonl") == []
    assert _read_jsonl(local / "market_rows.jsonl") == []
    assert (target / "notifications.jsonl").read_text() == ""


def test_merge_state_fails_on_malformed_jsonl_in_middle_of_file(tmp_path):
    remote, local, target = tmp_path / "remote", tmp_path / "local", tmp_path / "target"
    for folder in (remote, local, target):
        folder.mkdir(exist_ok=True)
    valid, _row = _snapshot("valid", "2026-11-16T10:00:00+00:00", "BTCUSDT_PERP", "Bitcoin")
    (remote / "snapshots.jsonl").write_text(json.dumps(valid) + "\nnot-json\n")
    for folder in (remote, local):
        (folder / "market_rows.jsonl").write_text("")
        (folder / "notifications.jsonl").write_text("")
    (local / "snapshots.jsonl").write_text("")
    for file in ("snapshots.jsonl", "market_rows.jsonl", "notifications.jsonl"):
        (target / file).write_bytes((remote / file).read_bytes())

    with pytest.raises(ValueError, match="Invalid JSONL record"):
        merge_state(local, target)


def test_pruning_after_state_merge_removes_expired_remote_snapshots(tmp_path):
    from datetime import datetime, timedelta, timezone

    remote, local, target = tmp_path / "remote-old", tmp_path / "local-new", tmp_path / "target-pruned"
    old_at = (datetime.now(timezone.utc) - timedelta(days=45)).isoformat()
    new_at = datetime.now(timezone.utc).isoformat()
    old_manifest, old_row = _snapshot("old-remote", old_at, "BTCUSDT_PERP", "Bitcoin")
    new_manifest, new_row = _snapshot("new-local", new_at, "BTCUSDT_PERP", "Bitcoin")
    _write_jsonl(remote / "snapshots.jsonl", [old_manifest])
    _write_jsonl(remote / "market_rows.jsonl", [old_row])
    _write_jsonl(remote / "notifications.jsonl", [])
    _write_jsonl(local / "snapshots.jsonl", [new_manifest])
    _write_jsonl(local / "market_rows.jsonl", [new_row])
    _write_jsonl(local / "notifications.jsonl", [])
    target.mkdir(exist_ok=True)
    for name in ("snapshots.jsonl", "market_rows.jsonl", "notifications.jsonl"):
        (target / name).write_bytes((remote / name).read_bytes())

    merge_state(local, target)
    assert len(Store(target, create_files=False).recent_symbol_history(
        "BTCUSDT_PERP", limit=10, contract_type="PERPETUAL"
    )) == 2

    Store(target, create_files=False).prune(snapshot_retention_days=30)
    history = Store(target, create_files=False).recent_symbol_history(
        "BTCUSDT_PERP", limit=10, contract_type="PERPETUAL"
    )
    assert [item["_snapshot_id"] for item in history] == ["new-local"]


def test_merge_monthly_evaluation_and_outcome_streams_independently(tmp_path):
    remote, local, target = tmp_path / "remote", tmp_path / "local", tmp_path / "target"
    evaluation = {
        "contract_type": "PERPETUAL", "symbol": "BTCUSDT", "scenario": "LONG A",
        "strategy_version": "1.1.0-p0", "status": "WAITING",
        "last_closed_1h_open_time_ms": 1_798_761_600_000,
        "evaluated_at": "2026-11-30T23:59:00+00:00",
    }
    outcome = {
        "signal_id": "signal-1", "outcome_event": "SIGNAL_PROGRESS",
        "evaluation_horizon": "LIVE", "exit_model_version": "STRUCTURAL_1H_V1",
        "as_of_1h_open_time_ms": 1_798_761_600_000,
        "event_at": "2026-11-30T23:59:59+00:00", "mfe_pct": 1.2,
    }
    _write_jsonl(remote / "signal_evaluations" / "2026-11.jsonl", [evaluation])
    _write_jsonl(local / "signal_evaluations" / "2026-11.jsonl", [evaluation])
    _write_jsonl(local / "signal_evaluations" / "2026-12.jsonl", [{
        **evaluation, "last_closed_1h_open_time_ms": 1_798_876_800_000,
        "evaluated_at": "2026-12-01T00:59:00+00:00", "status": "CONFIRMED",
    }])
    _write_jsonl(remote / "signal_outcomes" / "2026-11.jsonl", [outcome])
    _write_jsonl(local / "signal_outcomes" / "2026-11.jsonl", [outcome])
    _write_jsonl(local / "signal_outcomes" / "2026-12.jsonl", [{
        **outcome, "as_of_1h_open_time_ms": 1_798_765_200_000,
        "event_at": "2026-12-01T00:59:59+00:00", "mfe_pct": 2.0,
    }])
    remote.mkdir(exist_ok=True)
    local.mkdir(exist_ok=True)
    target.mkdir(exist_ok=True)
    for folder in ("signal_evaluations", "signal_outcomes"):
        (target / folder).mkdir(exist_ok=True)
        for month_file in (remote / folder).glob("*.jsonl"):
            _write_jsonl(target / folder / month_file.name, [json.loads(line) for line in month_file.read_text().splitlines()])

    # Empty core state is sufficient: the new streams are independent append-only sets.
    for folder in (remote, local, target):
        _write_jsonl(folder / "snapshots.jsonl", [])
        _write_jsonl(folder / "market_rows.jsonl", [])
        _write_jsonl(folder / "notifications.jsonl", [])
    merge_state(local, target)

    store = Store(target, create_files=False)
    assert len(store.signal_evaluations()) == 2
    assert len(store.signal_outcomes()) == 2
    assert len(list((target / "signal_evaluations").glob("*.jsonl"))) == 2
    assert len(list((target / "signal_outcomes").glob("*.jsonl"))) == 2

    before = [(path.name, path.read_bytes()) for path in sorted((target / "signal_outcomes").glob("*.jsonl"))]
    merge_state(local, target)
    after = [(path.name, path.read_bytes()) for path in sorted((target / "signal_outcomes").glob("*.jsonl"))]
    assert after == before


def test_merge_monthly_stream_rejects_conflicting_duplicate_identity(tmp_path):
    remote, local, target = tmp_path / "remote", tmp_path / "local", tmp_path / "target"
    common = {
        "signal_id": "signal-1", "outcome_event": "SIGNAL_PROGRESS",
        "evaluation_horizon": "LIVE", "exit_model_version": "STRUCTURAL_1H_V1",
        "as_of_1h_open_time_ms": 1_798_761_600_000,
        "event_at": "2026-11-30T23:59:59+00:00",
    }
    _write_jsonl(remote / "signal_outcomes" / "2026-11.jsonl", [{**common, "mfe_pct": 1.0}])
    _write_jsonl(local / "signal_outcomes" / "2026-11.jsonl", [{**common, "mfe_pct": 2.0}])
    for folder in (remote, local, target):
        _write_jsonl(folder / "snapshots.jsonl", [])
        _write_jsonl(folder / "market_rows.jsonl", [])
        _write_jsonl(folder / "notifications.jsonl", [])
    target.mkdir(exist_ok=True)
    _write_jsonl(target / "signal_outcomes" / "2026-11.jsonl", [{**common, "mfe_pct": 1.0}])

    with pytest.raises(ValueError, match="Conflicting outcome records"):
        merge_state(local, target)


def test_merge_state_merges_candidate_observations_idempotently_and_rejects_conflicts(tmp_path):
    remote, local, target = tmp_path / "remote", tmp_path / "local", tmp_path / "target"
    stamp = "2026-12-06T19:00:00+00:00"
    remote_record = {
        "record_type": "candidate_observation", "schema_version": 1,
        "fetched_at": stamp, "contract_type": "PERPETUAL", "row_count": 1,
        "symbols": [{"symbol": "BTCUSDT_PERP", "scenarios": []}],
    }
    local_record = {
        "record_type": "candidate_observation", "schema_version": 1,
        "fetched_at": "2026-12-06T19:05:00+00:00", "contract_type": "PERPETUAL",
        "row_count": 1, "symbols": [{"symbol": "ETHUSDT_PERP", "scenarios": []}],
    }
    hourly_name = "2026-12-06-19.jsonl"
    _write_jsonl(remote / "candidate_observations" / hourly_name, [remote_record])
    _write_jsonl(local / "candidate_observations" / hourly_name, [local_record])
    target.mkdir(exist_ok=True)
    (target / "candidate_observations").mkdir(exist_ok=True)
    (target / "candidate_observations" / hourly_name).write_bytes(
        (remote / "candidate_observations" / hourly_name).read_bytes()
    )

    merge_state(local, target)
    merged_path = target / "candidate_observations" / "2026-12-06-19.jsonl"
    merged = [json.loads(line) for line in merged_path.read_text().splitlines()]
    assert [item["fetched_at"] for item in merged] == [stamp, local_record["fetched_at"]]

    before = merged_path.read_bytes()
    merge_state(local, target)
    assert merged_path.read_bytes() == before

    conflicting = {**remote_record, "row_count": 2}
    _write_jsonl(local / "candidate_observations" / hourly_name, [conflicting])
    with pytest.raises(ValueError, match="Conflicting candidate observations"):
        merge_state(local, target)


def test_merge_state_rejects_monthly_candidate_observation_file(tmp_path):
    remote, target = tmp_path / "remote", tmp_path / "target"
    remote.mkdir(exist_ok=True)
    target.mkdir(exist_ok=True)
    _write_jsonl(remote / "candidate_observations" / "2026-12.jsonl", [])

    with pytest.raises(ValueError, match="only UTC hourly YYYY-MM-DD-HH.jsonl"):
        merge_state(remote, target)


def test_merge_state_rejects_candidate_observation_in_wrong_utc_day_file(tmp_path):
    remote, target = tmp_path / "remote", tmp_path / "target"
    remote.mkdir(exist_ok=True)
    target.mkdir(exist_ok=True)
    record = {
        "record_type": "candidate_observation", "schema_version": 1,
        "fetched_at": "2026-12-06T19:00:00+00:00", "contract_type": "PERPETUAL",
        "row_count": 0, "symbols": [],
    }
    _write_jsonl(remote / "candidate_observations" / "2026-12-07-19.jsonl", [record])

    with pytest.raises(ValueError, match="timestamp does not match UTC file date"):
        merge_state(remote, target)


def test_merge_state_merges_universe_candles_1h_idempotently_and_rejects_conflicts(tmp_path):
    remote, target = tmp_path / "remote", tmp_path / "target"
    remote.mkdir(exist_ok=True)
    target.mkdir(exist_ok=True)
    c1 = {
        "symbol": "BTCUSDT", "open_time_ms": 1_796_688_000_000,
        "close_time_ms": 1_796_691_599_999, "open": 47000.0, "high": 47200.0,
        "low": 46900.0, "close": 47100.0, "volume": 100.0, "quote_volume": 4700000.0,
    }
    c2 = {
        "symbol": "ETHUSDT", "open_time_ms": 1_796_688_000_000,
        "close_time_ms": 1_796_691_599_999, "open": 2500.0, "high": 2520.0,
        "low": 2490.0, "close": 2510.0, "volume": 200.0, "quote_volume": 500000.0,
    }
    _write_jsonl(target / "universe_candles_1h" / "2026-12.jsonl", [c1])
    _write_jsonl(remote / "universe_candles_1h" / "2026-12.jsonl", [c1, c2])

    merge_state(remote, target)
    merged = [
        json.loads(line)
        for line in (target / "universe_candles_1h" / "2026-12.jsonl").read_text().splitlines()
        if line.strip()
    ]
    assert [(r["symbol"], r["open_time_ms"]) for r in merged] == [
        ("BTCUSDT", 1_796_688_000_000), ("ETHUSDT", 1_796_688_000_000),
    ]

    conflict = {**c1, "close": 47999.0}
    _write_jsonl(remote / "universe_candles_1h" / "2026-12.jsonl", [conflict])
    with pytest.raises(ValueError, match="Conflicting universe 1H candle"):
        merge_state(remote, target)


def test_merge_pre_send_rejections_retains_distinct_attempts(tmp_path):
    remote, local, target = tmp_path / "remote", tmp_path / "local", tmp_path / "target"
    key = {
        "contract_type": "PERPETUAL", "event_key": "BTC|SHORT A|event-1",
        "recipient_key": "hmac-sha256:abc", "reason": "TRIGGER_LAG_OUT_OF_RANGE",
        "last_closed_1h_open_time_ms": 123,
    }
    first = {**key, "rejected_at": "2026-12-01T00:00:00+00:00", "market_price": 100.0}
    second = {**key, "rejected_at": "2026-12-01T00:00:02+00:00", "market_price": 101.0}
    _write_jsonl(remote / "pre_send_rejections" / "2026-12-01-00.jsonl", [first])
    _write_jsonl(local / "pre_send_rejections" / "2026-12-01-00.jsonl", [second])
    for folder in (remote, local, target):
        _write_jsonl(folder / "snapshots.jsonl", [])
        _write_jsonl(folder / "market_rows.jsonl", [])
        _write_jsonl(folder / "notifications.jsonl", [])
    target.mkdir(exist_ok=True)
    _write_jsonl(target / "pre_send_rejections" / "2026-12-01-00.jsonl", [first])

    merge_state(local, target)
    merged = [json.loads(line) for line in (target / "pre_send_rejections" / "2026-12-01-00.jsonl").read_text().splitlines()]
    assert merged == [first, second]
    merge_state(local,target)
    assert [json.loads(line) for line in (target / "pre_send_rejections" / "2026-12-01-00.jsonl").read_text().splitlines()] == merged
