from datetime import datetime, timedelta, timezone

import pytest

from screener.models import MarketRow
from screener.storage import Store


def _row(raw: dict | None = None) -> MarketRow:
    return MarketRow(
        symbol="BTCUSDT_PERP.A",
        name="Bitcoin",
        price=70_000,
        chg24_pct=1.0,
        oi_usd=10_000_000,
        futures_imbalance_4h=2.0,
        spot_imbalance_4h=3.0,
        raw=raw or {},
    )


def test_identical_parsed_values_do_not_create_a_new_snapshot(tmp_path):
    store = Store(tmp_path / "data")
    first_time = datetime.now(timezone.utc)
    store.add_snapshot(first_time, "PERPETUAL", [_row({"row_number": 1})])

    assert store.snapshot_unchanged("PERPETUAL", [_row({"row_number": 99})]) is True
    assert store.snapshot_unchanged("ALL_CONTRACTS", [_row()]) is False

    changed = _row()
    changed.price = 70_100
    assert store.snapshot_unchanged("PERPETUAL", [changed]) is False


def test_poll_unchanged_compares_with_last_successfully_processed_poll(tmp_path):
    data_dir = tmp_path / "data"
    store = Store(data_dir)
    first = _row()
    second = _row()
    second.price = 70_100

    # Merely checking a poll must not persist it: a failed run may not have
    # reached the notification stage, so the next run must retry the same data.
    assert store.poll_unchanged("PERPETUAL", [first]) is False
    assert not (data_dir / "poll_state.json").exists()
    store.record_poll("PERPETUAL", [first])

    assert store.poll_unchanged("PERPETUAL", [first]) is True
    assert store.poll_unchanged("PERPETUAL", [second]) is False
    store.record_poll("PERPETUAL", [second])
    state_before_repeat = (data_dir / "poll_state.json").read_text(encoding="utf-8")
    assert Store(data_dir).poll_unchanged("PERPETUAL", [second]) is True
    assert (data_dir / "poll_state.json").read_text(encoding="utf-8") == state_before_repeat


def test_first_live_poll_is_not_assumed_processed_from_a_four_hour_snapshot(tmp_path):
    data_dir = tmp_path / "data"
    store = Store(data_dir)
    row = _row()
    store.add_snapshot(datetime.now(timezone.utc), "PERPETUAL", [row])

    # A durable 4H snapshot may have been committed by a run that later failed.
    # It cannot substitute for proof that a live scan/notification pass completed.
    assert store.poll_unchanged("PERPETUAL", [row]) is False
    assert not (data_dir / "poll_state.json").exists()


def test_binance_cooldown_is_persisted_and_survives_successful_poll_updates(tmp_path):
    data_dir = tmp_path / "data"
    store = Store(data_dir)
    now = datetime(2026, 11, 17, 9, 0, tzinfo=timezone.utc)

    until = store.record_binance_cooldown(300, now=now)
    assert until == now + timedelta(seconds=300)
    assert store.binance_cooldown_remaining(now=now) == 300

    store.record_poll("PERPETUAL", [_row()], polled_at=now)

    assert store.binance_cooldown_remaining(now=now + timedelta(seconds=120)) == 180
    state = __import__("json").loads((data_dir / "poll_state.json").read_text())
    assert state["contracts"]["PERPETUAL"]["snapshot_hash"]
    assert state["binance_cooldown_until"] == until.isoformat()
    assert store.binance_cooldown_remaining(now=until + timedelta(seconds=1)) == 0


def test_spot_sequence_is_unknown_if_symbol_is_missing_from_latest_universe_snapshot(tmp_path):
    store = Store(tmp_path / "data")
    base = datetime.now(timezone.utc) - timedelta(hours=8)
    for index in range(2):
        row = _row()
        row.spot_imbalance_4h = 2.0
        store.add_snapshot(base + timedelta(hours=4 * index), "PERPETUAL", [row])

    other = _row()
    other.symbol = "ETHUSDT_PERP.A"
    other.name = "Ethereum"
    store.add_snapshot(base + timedelta(hours=8), "PERPETUAL", [other])

    assert store.symbol_history_is_current("BTCUSDT_PERP.A", contract_type="PERPETUAL") is False
    assert store.spot_sequence_status(
        "BTCUSDT_PERP.A", required=2, as_of=base + timedelta(hours=8), contract_type="PERPETUAL"
    ) is None


def test_spot_sequence_requires_distinct_snapshots_near_four_hour_spacing(tmp_path):
    store = Store(tmp_path / "data")
    base = datetime.now(timezone.utc) - timedelta(hours=12)
    for index in range(3):
        row = _row()
        row.spot_imbalance_4h = 2.0 + index
        store.add_snapshot(base + timedelta(hours=4 * index), "PERPETUAL", [row])

    as_of = base + timedelta(hours=8)
    assert store.spot_sequence_status(
        "BTCUSDT_PERP.A", required=3, interval_hours=4, tolerance_minutes=10, as_of=as_of
    ) is True

    negative = _row()
    negative.spot_imbalance_4h = -1.0
    latest_at = base + timedelta(hours=12)
    store.add_snapshot(latest_at, "PERPETUAL", [negative])
    assert store.spot_sequence_status(
        "BTCUSDT_PERP.A", required=3, interval_hours=4, tolerance_minutes=10, as_of=latest_at
    ) is False


def test_prune_retains_recent_market_history_and_drops_dom_raw(tmp_path):
    store = Store(tmp_path / "data")
    now = datetime.now(timezone.utc)
    old = _row({"row_number": 1, "price_raw": "$1"})
    store.add_snapshot(now - timedelta(days=40), "PERPETUAL", [old])
    current = _row({"row_number": 99, "price_raw": "$2"})
    store.add_snapshot(now, "PERPETUAL", [current])

    deleted = store.prune(snapshot_retention_days=30)
    assert deleted["snapshots_deleted"] == 1
    history = store.recent_symbol_history("BTCUSDT_PERP.A", limit=10)
    assert len(history) == 1
    assert "raw" not in history[0]


def test_storage_files_include_expected_jsonl_history(tmp_path):
    import json

    data_dir = tmp_path / "data"
    store = Store(data_dir)
    store.add_snapshot(datetime.now(timezone.utc), "PERPETUAL", [_row()])
    store.poll_unchanged("PERPETUAL", [_row()])

    expected = {
        "snapshots.jsonl",
        "market_rows.jsonl",
        "notifications.jsonl",
        "runs.jsonl", "state_schema.json",
    }
    assert {path.name for path in data_dir.iterdir()} == expected
    assert not list(data_dir.glob("*.sqlite*"))

    snapshot_records = [json.loads(line) for line in (data_dir / "snapshots.jsonl").read_text().splitlines()]
    row_records = [json.loads(line) for line in (data_dir / "market_rows.jsonl").read_text().splitlines()]
    assert snapshot_records[0]["record_type"] == "snapshot"
    assert snapshot_records[0]["row_count"] == 1
    assert row_records[0]["record_type"] == "market_row"
    assert row_records[0]["data"]["symbol"] == "BTCUSDT_PERP.A"


def test_uncommitted_rows_from_interrupted_snapshot_are_ignored(tmp_path):
    store = Store(tmp_path / "data")
    store.add_snapshot(datetime.now(timezone.utc), "PERPETUAL", [_row()])
    store._append_jsonl(store.market_rows_path, {
        "record_type": "market_row",
        "snapshot_id": "interrupted-without-manifest",
        "symbol": "BTCUSDT_PERP.A",
        "data": {"symbol": "BTCUSDT_PERP.A", "spot_imbalance_4h": 99.0},
    })

    history = store.recent_symbol_history("BTCUSDT_PERP.A", limit=10)
    assert len(history) == 1
    assert history[0]["spot_imbalance_4h"] == 3.0


def test_notifications_and_run_events_are_appended_as_jsonl(tmp_path):
    import json

    store = Store(tmp_path / "data")
    run_id = store.start_run()
    store.record_notification("BTC|LONG A|OBSERVATION", 123, recipient_key="recipient-a", contract_type="PERPETUAL")
    store.finish_run(run_id, row_count=1, result_count=1, status="OK")

    notifications = [json.loads(line) for line in store.notifications_path.read_text().splitlines()]
    runs = [json.loads(line) for line in store.runs_path.read_text().splitlines()]
    assert store.notification_exists("BTC|LONG A|OBSERVATION", recipient_key="recipient-a", contract_type="PERPETUAL")
    assert len(notifications) == 1
    assert notifications[0]["telegram_message_id"] == "123"
    assert [record["record_type"] for record in runs] == ["run_started", "run_finished"]
    assert runs[0]["run_id"] == runs[1]["run_id"] == run_id


def test_generic_jsonl_reader_skips_malformed_line_without_losing_following_records(tmp_path):
    store = Store(tmp_path / "data")
    current_record = {"record_type": "run_started", "run_id": "first"}
    store._append_jsonl(store.runs_path, current_record)
    with store.runs_path.open("a", encoding="utf-8") as stream:
        stream.write("{this-is-not-json}\n")
    store._append_jsonl(store.runs_path, {"record_type": "run_finished", "run_id": "last"})

    records = list(Store._read_jsonl(store.runs_path))
    assert [item["run_id"] for item in records] == ["first", "last"]



def test_append_repairs_a_truncated_trailing_jsonl_record(tmp_path):
    import json

    store = Store(tmp_path / "data")
    store.notifications_path.write_text('{"event_key":"valid"}\n{"event_key":"partial', encoding="utf-8")
    store._append_jsonl(store.notifications_path, {
        "record_type": "notification",
        "event_key": "next",
        "sent_at": datetime.now(timezone.utc).isoformat(),
    })

    records = [json.loads(line) for line in store.notifications_path.read_text(encoding="utf-8").splitlines()]
    assert [record["event_key"] for record in records] == ["valid", "next"]


def test_prune_removes_orphan_rows_even_when_no_snapshot_expired(tmp_path):
    store = Store(tmp_path / "data")
    store.add_snapshot(datetime.now(timezone.utc), "PERPETUAL", [_row()])
    store._append_jsonl(store.market_rows_path, {
        "record_type": "market_row",
        "snapshot_id": "orphan-without-manifest",
        "symbol": "BTCUSDT_PERP.A",
        "data": {"symbol": "BTCUSDT_PERP.A", "spot_imbalance_4h": 999.0},
    })

    deleted = store.prune()

    assert deleted["snapshots_deleted"] == 0
    assert len(list(store._read_jsonl(store.market_rows_path))) == 1
    assert store.recent_symbol_history("BTCUSDT_PERP.A", limit=10)[0]["spot_imbalance_4h"] == 3.0


def test_notification_delivery_state_is_isolated_per_recipient_and_contract(tmp_path):
    store = Store(tmp_path / "data")
    event = "XRP|SHORT D|WAIT_BOUNCE"
    store.record_notification(event, 1001, recipient_key="recipient-a", contract_type="PERPETUAL")

    assert store.notification_exists(event, recipient_key="recipient-a", contract_type="PERPETUAL") is True
    assert store.notification_exists(event, recipient_key="recipient-b", contract_type="PERPETUAL") is False
    assert store.notification_exists(event, recipient_key="recipient-a", contract_type="INVERSE") is False
    assert store.notification_due(event, 4, recipient_key="recipient-a", contract_type="PERPETUAL") is False
    assert store.notification_due(event, 4, recipient_key="recipient-b", contract_type="PERPETUAL") is True


def test_snapshot_due_requires_full_rolling_interval_and_is_idempotent(tmp_path):
    base = datetime(2026, 11, 10, 4, 5, tzinfo=timezone.utc)
    store = Store(tmp_path / "sample-data")
    store.add_snapshot(base, "PERPETUAL", [_row()])

    assert store.snapshot_due(base + timedelta(minutes=30), interval_hours=4, tolerance_minutes=10) is False
    assert store.snapshot_due(base + timedelta(hours=3, minutes=55), interval_hours=4, tolerance_minutes=10) is False
    next_observation = base + timedelta(hours=4)
    assert store.snapshot_due(next_observation, interval_hours=4, tolerance_minutes=10) is True
    store.add_snapshot(next_observation, "PERPETUAL", [_row()])
    assert store.snapshot_due(next_observation + timedelta(minutes=5), interval_hours=4, tolerance_minutes=10) is False
    assert store.snapshot_due(next_observation + timedelta(hours=4), interval_hours=4, tolerance_minutes=10) is True


def test_latest_notification_state_tracks_transition_per_recipient(tmp_path):
    store = Store(tmp_path / "data")
    group = "STRKUSDT_PERP.A|LONG A — Trend Continuation"
    store.record_notification("event-A", 1, recipient_key="recipient-a", contract_type="PERPETUAL", event_group=group, fingerprint="A", event_state="ACTIVE", direction="LONG", invalidation_level=70_000)
    assert store.latest_notification_state(group, recipient_key="recipient-a", contract_type="PERPETUAL")["fingerprint"] == "A"
    assert store.latest_notification_state(group, recipient_key="recipient-b", contract_type="PERPETUAL") is None
    store.record_notification("event-B", 2, recipient_key="recipient-a", contract_type="PERPETUAL", event_group=group, fingerprint="B", event_state="ACTIVE", direction="LONG", invalidation_level=70_000)
    assert store.latest_notification_state(group, recipient_key="recipient-a", contract_type="PERPETUAL")["fingerprint"] == "B"
    store.record_notification("event-A-again", 3, recipient_key="recipient-a", contract_type="PERPETUAL", event_group=group, fingerprint="A", event_state="ACTIVE", direction="LONG", invalidation_level=70_000)
    assert store.latest_notification_state(group, recipient_key="recipient-a", contract_type="PERPETUAL")["fingerprint"] == "A"


def test_spot_sequence_requires_latest_samples_and_freshness(tmp_path):
    store = Store(tmp_path / "fresh-spot")
    now = datetime.now(timezone.utc).replace(minute=5, second=0, microsecond=0)
    base = now - timedelta(days=2, hours=8)
    for index in range(3):
        row = _row()
        row.spot_imbalance_4h = 2.0
        store.add_snapshot(base + timedelta(hours=4 * index), "PERPETUAL", [row])
    assert store.spot_sequence_status("BTCUSDT_PERP.A", as_of=now) is None

    latest_negative = _row()
    latest_negative.spot_imbalance_4h = -9.0
    store.add_snapshot(now, "PERPETUAL", [latest_negative])
    assert store.spot_sequence_status("BTCUSDT_PERP.A", as_of=now) is False


def test_long_b_spot_sequence_accepts_late_snapshot_but_not_early_or_over_30m_late(tmp_path):
    base = datetime(2026, 11, 22, 0, 0, tzinfo=timezone.utc)

    def add_positive(store, stamp):
        row = _row()
        row.spot_imbalance_4h = 2.0
        store.add_snapshot(stamp, "PERPETUAL", [row])

    late_store = Store(tmp_path / "long-b-late")
    add_positive(late_store, base)
    add_positive(late_store, base + timedelta(hours=4))
    latest = base + timedelta(hours=8, minutes=14, seconds=38)
    add_positive(late_store, latest)
    assert late_store.spot_sequence_status(
        "BTCUSDT_PERP.A", as_of=latest, tolerance_minutes=30,
    ) is True

    early_store = Store(tmp_path / "long-b-early")
    add_positive(early_store, base)
    add_positive(early_store, base + timedelta(hours=3, minutes=59))
    add_positive(early_store, base + timedelta(hours=7, minutes=58))
    early_as_of = base + timedelta(hours=7, minutes=58)
    assert early_store.spot_sequence_status(
        "BTCUSDT_PERP.A", as_of=early_as_of, tolerance_minutes=30,
    ) is None

    over_late_store = Store(tmp_path / "long-b-over-late")
    add_positive(over_late_store, base)
    add_positive(over_late_store, base + timedelta(hours=4))
    over_late = base + timedelta(hours=8, minutes=31)
    add_positive(over_late_store, over_late)
    assert over_late_store.spot_sequence_status(
        "BTCUSDT_PERP.A", as_of=over_late, tolerance_minutes=30,
    ) is None


def test_history_index_rejects_snapshot_with_hash_or_row_count_mismatch(tmp_path):
    import json

    store = Store(tmp_path / "integrity")
    second = _row()
    second.symbol = "ETHUSDT_PERP.A"
    second.name = "Ethereum"
    store.add_snapshot(datetime.now(timezone.utc), "PERPETUAL", [_row(), second])

    records = [json.loads(line) for line in store.market_rows_path.read_text(encoding="utf-8").splitlines()]
    records[0]["data"]["price"] = 123.45
    store._rewrite_jsonl(store.market_rows_path, records)

    assert store.recent_symbol_history("BTCUSDT_PERP.A") == []
    assert store.recent_symbol_history("ETHUSDT_PERP.A") == []


def test_prune_preserves_old_active_notification_but_removes_old_cancelled(tmp_path):
    import json

    store = Store(tmp_path / "notification-retention")
    old = (datetime.now(timezone.utc) - timedelta(days=181)).isoformat()
    active_group = "BTCUSDT_PERP.A|LONG A — Trend Continuation"
    cancelled_group = "ETHUSDT_PERP.A|LONG A — Trend Continuation"
    store.record_notification("active-event", 1, recipient_key="recipient-a", contract_type="PERPETUAL", event_group=active_group,
        fingerprint="active", event_state="ACTIVE", direction="LONG", invalidation_level=10,
        pair="BTCUSDT", scenario_code="LONG A")
    store.record_notification("cancelled-event", 2, recipient_key="recipient-a", contract_type="PERPETUAL", event_group=cancelled_group,
        fingerprint="cancelled", event_state="CANCELLED", direction="LONG", invalidation_level=10,
        pair="ETHUSDT", scenario_code="LONG A")
    records = [json.loads(line) for line in store.notifications_path.read_text(encoding="utf-8").splitlines()]
    for record in records:
        record["sent_at"] = old
    store._rewrite_jsonl(store.notifications_path, records)

    deleted = store.prune(notification_retention_days=180)

    assert deleted["notifications_deleted"] == 1
    active = store.active_notification_states(recipient_keys=["recipient-a"])
    assert len(active) == 1
    assert active[0]["event_group"] == active_group


def test_read_jsonl_skips_invalid_utf8_line_and_continues(tmp_path):
    path = tmp_path / "notifications.jsonl"
    path.write_bytes(b'{"id":1}\n{\"id\":\xff}\n{\"id\":2}\n')

    records = list(Store._read_jsonl(path))

    assert records == [{"id": 1}, {"id": 2}]


def test_notification_lookup_is_scoped_by_recipient_and_contract_type(tmp_path):
    store = Store(tmp_path / "contract-scope")
    group = "BTCUSDT_PERP.A|LONG A — Trend Continuation"
    for contract_type, event_key in (("PERPETUAL", "perp-event"), ("INVERSE", "inverse-event")):
        store.record_notification(
            event_key, 1, recipient_key="recipient-a", event_group=group,
            fingerprint=event_key, event_state="ACTIVE", direction="LONG",
            invalidation_level=70_000, contract_type=contract_type, delivery_status="SENT",
        )

    assert store.notification_exists("perp-event", recipient_key="recipient-a", contract_type="PERPETUAL")
    assert not store.notification_exists("inverse-event", recipient_key="recipient-a", contract_type="PERPETUAL")
    assert store.latest_notification_state(group, recipient_key="recipient-a", contract_type="PERPETUAL")["contract_type"] == "PERPETUAL"
    assert [item["contract_type"] for item in store.active_notification_states(
        recipient_keys=["recipient-a"], contract_type="PERPETUAL"
    )] == ["PERPETUAL"]




def test_new_and_cancelled_statuses_are_not_treated_as_active(tmp_path):
    store = Store(tmp_path / "non-active-states")
    group = "BTCUSDT_PERP.A|LONG A — Trend Continuation"
    store.record_notification(
        "active-event", 1, recipient_key="recipient-a", event_group=group,
        fingerprint="active-fingerprint", event_state="ACTIVE", direction="LONG", invalidation_level=70_000,
        contract_type="PERPETUAL", delivery_status="SENT",
    )
    store.record_notification(
        "new-event", None, recipient_key="recipient-b", event_group=group,
        fingerprint="new-fingerprint", event_state="NEW", direction="LONG",
        contract_type="PERPETUAL", delivery_status="SENT",
    )
    store.record_notification(
        "cancelled-event", 2, recipient_key="recipient-a", event_group=group,
        fingerprint="active-fingerprint", event_state="CANCELLED", direction="LONG",
        invalidation_level=70_000, contract_type="PERPETUAL", delivery_status="SENT",
    )

    assert store.active_notification_states(recipient_keys=["recipient-a", "recipient-b"]) == []


def test_active_notifications_keep_same_group_separate_across_contract_types(tmp_path):
    store = Store(tmp_path / "active-contract-isolation")
    group = "BTCUSDT_PERP.A|LONG A — Trend Continuation"
    for contract_type, event_key in (("PERPETUAL", "perp-event"), ("INVERSE", "inverse-event")):
        store.record_notification(
            event_key, 1, recipient_key="recipient-a", event_group=group,
            fingerprint=event_key, event_state="ACTIVE", direction="LONG",
            invalidation_level=70_000, contract_type=contract_type, delivery_status="SENT",
        )

    all_active = store.active_notification_states(recipient_keys=["recipient-a"])
    perpetual_active = store.active_notification_states(
        recipient_keys=["recipient-a"], contract_type="PERPETUAL"
    )
    inverse_active = store.active_notification_states(
        recipient_keys=["recipient-a"], contract_type="INVERSE"
    )

    assert {item["event_key"] for item in all_active} == {"perp-event", "inverse-event"}
    assert [item["event_key"] for item in perpetual_active] == ["perp-event"]
    assert [item["event_key"] for item in inverse_active] == ["inverse-event"]


def test_prune_preserves_active_notifications_per_contract_type(tmp_path):
    from datetime import datetime, timedelta, timezone
    import json

    store = Store(tmp_path / "prune-contract-isolation")
    group = "BTCUSDT_PERP.A|LONG A — Trend Continuation"
    old_sent_at = (datetime.now(timezone.utc) - timedelta(days=200)).isoformat()
    for contract_type, event_key in (("PERPETUAL", "perp-event"), ("INVERSE", "inverse-event")):
        store.record_notification(
            event_key, 1, recipient_key="recipient-a", event_group=group,
            fingerprint=event_key, event_state="ACTIVE", direction="LONG",
            invalidation_level=70_000, contract_type=contract_type, delivery_status="SENT",
        )
    records = [json.loads(line) for line in store.notifications_path.read_text(encoding="utf-8").splitlines()]
    for record in records:
        record["sent_at"] = old_sent_at
    store._rewrite_jsonl(store.notifications_path, records)

    store.prune(notification_retention_days=180)

    retained = list(Store._read_jsonl(store.notifications_path))
    assert {item["event_key"] for item in retained} == {"perp-event", "inverse-event"}


def test_prune_recognizes_cancellation_for_same_contract(tmp_path):
    from datetime import datetime, timedelta, timezone
    import json

    store = Store(tmp_path / "prune-current-transition")
    group = "BTCUSDT_PERP.A|LONG A — Trend Continuation"
    old_sent_at = (datetime.now(timezone.utc) - timedelta(days=200)).isoformat()
    store.record_notification(
        "active-event", 1, recipient_key="recipient-a", event_group=group,
        fingerprint="active-fingerprint", event_state="ACTIVE", direction="LONG", invalidation_level=70_000,
        contract_type="PERPETUAL", delivery_status="SENT",
    )
    store.record_notification(
        "cancel-event", 2, recipient_key="recipient-a", contract_type="PERPETUAL", event_group=group,
        fingerprint="active-fingerprint", event_state="CANCELLED", direction="LONG",
        invalidation_level=70_000, delivery_status="SENT",
    )
    records = [json.loads(line) for line in store.notifications_path.read_text(encoding="utf-8").splitlines()]
    for record in records:
        record["sent_at"] = old_sent_at
    store._rewrite_jsonl(store.notifications_path, records)

    store.prune(notification_retention_days=180)

    assert list(Store._read_jsonl(store.notifications_path)) == []


def test_notification_record_requires_current_recipient_and_contract_scope(tmp_path):
    import pytest

    store = Store(tmp_path / "strict-notification-schema")
    with pytest.raises(TypeError):
        store.record_notification("event", 1, recipient_key="recipient-a")
    with pytest.raises(TypeError):
        store.record_notification("event", 1, contract_type="PERPETUAL")


def test_invalid_notification_schema_fails_closed_and_preserves_bytes(tmp_path):
    store = Store(tmp_path / "strict-active-schema")
    group = "BTCUSDT_PERP.A|LONG A — Trend Continuation"
    now = datetime.now(timezone.utc).isoformat()
    store._append_jsonl(store.notifications_path, {
        "record_type": "notification", "event_key": "untyped-event",
        "recipient_key": "recipient-a", "event_group": group,
        "fingerprint": "untyped", "event_state": "ACTIVE",
        "direction": "LONG", "invalidation_level": 70_000,
        "delivery_status": "SENT", "sent_at": now,
    })
    store._append_jsonl(store.notifications_path, {
        "record_type": "notification", "event_key": "chat-id-event",
        "chat_id": "recipient-a", "contract_type": "PERPETUAL",
        "event_group": group, "fingerprint": "chat-id", "event_state": "ACTIVE",
        "direction": "LONG", "invalidation_level": 70_000,
        "delivery_status": "SENT", "sent_at": now,
    })
    store._append_jsonl(store.notifications_path, {
        "record_type": "notification", "event_key": "incomplete-event",
        "recipient_key": "recipient-a", "contract_type": "PERPETUAL",
        "event_group": group, "fingerprint": "incomplete", "event_state": "ACTIVE",
        "delivery_status": "SENT", "sent_at": now,
    })

    import pytest
    before=store.notifications_path.read_bytes()
    with pytest.raises(ValueError, match="Invalid notification schema"):
        store.active_notification_states(recipient_keys=["recipient-a"])
    with pytest.raises(ValueError, match="Invalid notification schema"):
        store.prune()
    assert store.notifications_path.read_bytes() == before


def test_notification_storage_exposes_only_current_schema_api(tmp_path):
    store = Store(tmp_path / "current-schema-api")

    assert not any("migrate" in name for name in dir(store))

    import inspect
    assert "chat_ids" not in inspect.signature(store.active_notification_states).parameters
    assert "chat_id" not in inspect.signature(store.record_notification).parameters


def test_active_notification_write_rejects_incomplete_lifecycle_state(tmp_path):
    import pytest

    store = Store(tmp_path / "required-active-fields")
    with pytest.raises(ValueError, match="event_group"):
        store.record_notification(
            "active-event", recipient_key="recipient-a", contract_type="PERPETUAL",
            event_state="ACTIVE", direction="LONG", invalidation_level=70_000,
        )
    with pytest.raises(ValueError, match="invalidation_level"):
        store.record_notification(
            "active-event", recipient_key="recipient-a", contract_type="PERPETUAL",
            event_group="BTCUSDT_PERP.A|LONG A", fingerprint="fingerprint",
            event_state="ACTIVE", direction="LONG",
        )
    with pytest.raises(ValueError, match="direction"):
        store.record_notification(
            "active-event", recipient_key="recipient-a", contract_type="PERPETUAL",
            event_group="BTCUSDT_PERP.A|LONG A", fingerprint="fingerprint",
            event_state="ACTIVE", direction="UNKNOWN", invalidation_level=70_000,
        )


def test_notification_records_are_cached_and_updated_after_append(tmp_path):
    store = Store(tmp_path / "data")
    store.record_notification(
        "event-1", 1, recipient_key="recipient-a", contract_type="PERPETUAL"
    )

    first = store._current_notification_records()
    second = store._current_notification_records()
    assert first is second
    assert len(first) == 1

    store.record_notification(
        "event-2", 2, recipient_key="recipient-a", contract_type="PERPETUAL"
    )
    refreshed = store._current_notification_records()
    assert refreshed is first
    assert [item["event_key"] for item in refreshed] == ["event-1", "event-2"]


def test_notification_cache_detects_external_file_change_and_prune_refreshes_it(tmp_path):
    store = Store(tmp_path / "data")
    store.record_notification(
        "event-1", 1, recipient_key="recipient-a", contract_type="PERPETUAL"
    )
    cached = store._current_notification_records()
    store._append_jsonl(store.notifications_path, {
        "record_type": "notification", "event_key": "event-2",
        "sent_at": datetime.now(timezone.utc).isoformat(),
        "telegram_message_id": "2", "delivery_status": "SENT",
        "recipient_key": "recipient-a", "contract_type": "PERPETUAL",
    })

    external_refresh = store._current_notification_records()
    assert external_refresh is not cached
    assert len(external_refresh) == 2

    store.prune()
    after_prune = store._current_notification_records()
    assert len(after_prune) == 2
    assert after_prune is store._notification_cache


def test_cancelled_setup_requires_a_newer_trigger_anchor_for_same_pair_direction(tmp_path):
    store = Store(tmp_path / "data")
    group = "ALTUSDT_PERP|SHORT A — Trend Continuation"
    close_time_ms = 1_800_000_000_000
    store.record_notification(
        f"CANCEL|{group}|old-anchor|{close_time_ms}", 10,
        recipient_key="recipient-a", contract_type="PERPETUAL",
        event_group=group, fingerprint="old", event_state="CANCELLED",
        direction="SHORT", invalidation_level=1.25,
    )

    assert store.latest_cancelled_close_time_ms(
        "ALTUSDT_PERP", "SHORT", recipient_key="recipient-a", contract_type="PERPETUAL"
    ) == close_time_ms
    assert store.latest_cancelled_close_time_ms(
        "ALTUSDT_PERP", "LONG", recipient_key="recipient-a", contract_type="PERPETUAL"
    ) is None
    assert store.latest_cancelled_close_time_ms(
        "ALTUSDT_PERP", "SHORT", recipient_key="recipient-b", contract_type="PERPETUAL"
    ) is None

    # A subsequent active lifecycle in the same group clears the old cooldown.
    store.record_notification(
        f"ALTUSDT_PERP|SHORT A — Trend Continuation|{close_time_ms + 3_600_000}", 11,
        recipient_key="recipient-a", contract_type="PERPETUAL",
        event_group=group, fingerprint="new", event_state="ACTIVE",
        direction="SHORT", invalidation_level=1.20,
    )
    assert store.latest_cancelled_close_time_ms(
        "ALTUSDT_PERP", "SHORT", recipient_key="recipient-a", contract_type="PERPETUAL"
    ) is None



def test_noncurrent_cancellation_alias_is_rejected_without_state_change(tmp_path):
    store = Store(tmp_path / "canceled-alias")
    group = "ALTUSDT_PERP|LONG A — Trend Continuation"
    close_time_ms = 1_800_000_000_000
    import pytest
    with pytest.raises(ValueError, match="Unsupported notification state"):
        store.record_notification(
            f"CANCEL|{group}|old-anchor|{close_time_ms}", 1,
            recipient_key="recipient-a", contract_type="PERPETUAL",
            event_group=group, fingerprint="fingerprint", event_state="CANCELED",
            direction="LONG", invalidation_level=1.25, delivery_status="SENT",
        )
    assert store.notifications_path.read_bytes() == b""


def test_new_notification_state_does_not_mask_existing_active_lifecycle(tmp_path):
    store = Store(tmp_path / "new-state-does-not-mask-active")
    group = "BTCUSDT_PERP|LONG A — Trend Continuation"
    common = dict(
        recipient_key="recipient-a", contract_type="PERPETUAL", event_group=group,
        fingerprint="active-fingerprint", direction="LONG", invalidation_level=70_000,
    )
    store.record_notification(
        "active-event", 1, event_state="ACTIVE", delivery_status="SENT", **common
    )
    store.record_notification(
        "new-event", None, event_state="NEW", delivery_status="SENT", **common
    )

    active = store.active_notification_states(recipient_keys=["recipient-a"])
    latest = store.latest_notification_state(
        group, recipient_key="recipient-a", contract_type="PERPETUAL"
    )
    assert [item["event_key"] for item in active] == ["active-event"]
    assert latest is not None and latest["event_state"] == "ACTIVE"


def test_new_state_does_not_hide_cancellation_cooldown(tmp_path):
    store = Store(tmp_path / "new-state-does-not-hide-cancel")
    group = "ALTUSDT_PERP|LONG B — Spot Accumulation"
    close_time_ms = 1_800_000_000_000
    common = dict(
        recipient_key="recipient-a", contract_type="PERPETUAL", event_group=group,
        fingerprint="fingerprint", direction="LONG", invalidation_level=1.25,
    )
    store.record_notification(
        f"CANCEL|{group}|anchor|{close_time_ms}", 1,
        event_state="CANCELLED", delivery_status="SENT", **common
    )
    store.record_notification(
        "new-state", None, event_state="NEW", delivery_status="SENT", **common
    )

    assert store.latest_cancelled_close_time_ms(
        "ALTUSDT_PERP", "LONG", recipient_key="recipient-a", contract_type="PERPETUAL"
    ) == close_time_ms


def test_new_state_does_not_make_old_active_notification_prunable(tmp_path):
    from datetime import datetime, timedelta, timezone
    import json

    store = Store(tmp_path / "new-state-prune")
    group = "BTCUSDT_PERP|LONG A — Trend Continuation"
    store.record_notification(
        "active-old", 1, recipient_key="recipient-a", contract_type="PERPETUAL",
        event_group=group, fingerprint="fp", event_state="ACTIVE", direction="LONG",
        invalidation_level=70_000, delivery_status="SENT",
    )
    store.record_notification(
        "new-later", None, recipient_key="recipient-a", contract_type="PERPETUAL",
        event_group=group, fingerprint="fp", event_state="NEW", direction="LONG",
        delivery_status="SENT",
    )
    records = [json.loads(line) for line in store.notifications_path.read_text(encoding="utf-8").splitlines()]
    old_at = (datetime.now(timezone.utc) - timedelta(days=200)).isoformat()
    records[0]["sent_at"] = old_at
    store._rewrite_jsonl(store.notifications_path, records)

    store.prune(notification_retention_days=180)

    retained = list(Store._read_jsonl(store.notifications_path))
    assert {item["event_key"] for item in retained} == {"active-old", "new-later"}


def test_corrupt_complete_notification_line_fails_closed_instead_of_forgetting_active(tmp_path):
    store = Store(tmp_path / "corrupt-notifications")
    group = "BTCUSDT_PERP|LONG A — Trend Continuation"
    store.record_notification(
        "active-event", 1, recipient_key="recipient-a", contract_type="PERPETUAL",
        event_group=group, fingerprint="fp", event_state="ACTIVE", direction="LONG",
        invalidation_level=70_000, delivery_status="SENT",
    )
    original = store.notifications_path.read_bytes()
    store.notifications_path.write_bytes(original + b'{"broken":\n' + original)

    import pytest
    with pytest.raises(ValueError, match="Invalid critical JSONL record"):
        store.active_notification_states(recipient_keys=["recipient-a"])
    with pytest.raises(ValueError, match="Invalid critical JSONL record"):
        store.prune()


def test_truncated_notification_tail_fails_closed_before_retrying_delivery(tmp_path):
    import pytest

    store = Store(tmp_path / "truncated-notification-tail")
    store.notifications_path.write_text(
        '{"record_type":"notification","event_key":"partial', encoding="utf-8"
    )
    with pytest.raises(ValueError, match="Invalid critical JSONL record"):
        store.active_notification_states(recipient_keys=["recipient-a"])
    with pytest.raises(ValueError, match="Invalid critical JSONL record"):
        store.prune()


def test_prune_keeps_unresolved_reversal_marker_until_new_event_state_is_written(tmp_path):
    from datetime import datetime, timedelta, timezone
    import json

    store = Store(tmp_path / "unresolved-reversal-marker")
    symbol = "BTCUSDT_PERP"
    new_event_key = f"{symbol}|LONG A — Trend Continuation|123"
    marker_key = f"REVERSAL|{symbol}|SHORT|LONG|{new_event_key}"
    store.record_notification(
        marker_key, 42, recipient_key="recipient-a", contract_type="PERPETUAL",
        event_group=f"REVERSAL|{symbol}|SHORT|LONG", fingerprint="new-fp",
        event_state="SENT", direction="LONG", invalidation_level=70_000,
        pair="BTCUSDT", scenario_code="LONG A", related_event_keys=["old-short"],
        delivery_status="SENT",
    )
    records = [json.loads(line) for line in store.notifications_path.read_text(encoding="utf-8").splitlines()]
    records[0]["sent_at"] = (datetime.now(timezone.utc) - timedelta(days=365)).isoformat()
    store._rewrite_jsonl(store.notifications_path, records)

    store.prune(notification_retention_days=180)

    retained = list(Store._read_jsonl_strict(store.notifications_path))
    assert len(retained) == 1
    assert retained[0]["event_key"] == marker_key


def test_prune_keeps_reversal_marker_when_new_group_has_only_older_cancelled_state(tmp_path):
    from datetime import datetime, timedelta, timezone
    import json

    store = Store(tmp_path / "unresolved-reversal-with-old-cancel")
    symbol = "BTCUSDT_PERP"
    new_event_key = f"{symbol}|LONG A — Trend Continuation|456"
    new_group = f"{symbol}|LONG A — Trend Continuation"
    marker_key = f"REVERSAL|{symbol}|SHORT|LONG|{new_event_key}"
    store.record_notification(
        "CANCEL|older-long-event|123", 41, recipient_key="recipient-a",
        contract_type="PERPETUAL", event_group=new_group,
        fingerprint="old-long-fp", event_state="CANCELLED", direction="LONG",
        invalidation_level=70_000, pair="BTCUSDT", scenario_code="LONG A",
        delivery_status="SENT",
    )
    store.record_notification(
        marker_key, 42, recipient_key="recipient-a", contract_type="PERPETUAL",
        event_group=f"REVERSAL|{symbol}|SHORT|LONG", fingerprint="new-fp",
        event_state="SENT", direction="LONG", invalidation_level=69_000,
        pair="BTCUSDT", scenario_code="LONG A", related_event_keys=["old-short"],
        delivery_status="SENT",
    )
    records = [json.loads(line) for line in store.notifications_path.read_text(encoding="utf-8").splitlines()]
    now = datetime.now(timezone.utc)
    records[0]["sent_at"] = (now - timedelta(days=365)).isoformat()
    records[1]["sent_at"] = (now - timedelta(days=364)).isoformat()
    store._rewrite_jsonl(store.notifications_path, records)

    store.prune(notification_retention_days=180)

    retained = list(Store._read_jsonl_strict(store.notifications_path))
    assert [item["event_key"] for item in retained] == [marker_key]


def test_signal_evaluation_and_outcome_monthly_journals_dedupe_across_months(tmp_path):
    store = Store(tmp_path / "data")
    evaluation = {
        "contract_type": "PERPETUAL", "symbol": "BTCUSDT", "scenario": "LONG A",
        "strategy_version": "1.1.0-p0", "status": "WAITING_FOR_RETEST",
        "last_closed_1h_open_time_ms": 1_798_761_600_000,
        "evaluated_at": "2026-11-30T23:59:00+00:00",
    }
    assert store.record_signal_evaluation(evaluation) is True
    assert store.record_signal_evaluation(evaluation) is False
    changed_status = {**evaluation, "status": "CONFIRMED_SIGNAL"}
    assert store.record_signal_evaluation(changed_status) is True
    next_month = {**evaluation, "evaluated_at": "2026-12-01T00:05:00+00:00", "last_closed_1h_open_time_ms": 1_798_876_800_000}
    assert store.record_signal_evaluation(next_month) is True

    outcome = {
        "signal_id": "signal-1", "outcome_event": "SIGNAL_PROGRESS", "evaluation_horizon": "LIVE",
        "exit_model_version": "STRUCTURAL_1H_V1", "as_of_1h_open_time_ms": 1_798_761_600_000,
        "event_at": "2026-11-30T23:59:59+00:00", "mfe_pct": 2.0,
    }
    assert store.record_signal_outcome(outcome) is True
    assert store.record_signal_outcome(outcome) is False
    next_hour = {**outcome, "as_of_1h_open_time_ms": 1_798_765_200_000, "event_at": "2026-12-01T00:59:59+00:00", "mfe_pct": 3.0}
    assert store.record_signal_outcome(next_hour) is True

    assert (tmp_path / "data" / "signal_evaluations" / "2026-11.jsonl").exists()
    assert (tmp_path / "data" / "signal_evaluations" / "2026-12.jsonl").exists()
    assert (tmp_path / "data" / "signal_outcomes" / "2026-11.jsonl").exists()
    assert (tmp_path / "data" / "signal_outcomes" / "2026-12.jsonl").exists()
    assert len(store.signal_evaluations()) == 3
    assert len(store.signal_outcomes()) == 2
    assert store.latest_signal_outcome("signal-1")["mfe_pct"] == 3.0


def test_signal_evaluation_requires_closed_candle_timestamp(tmp_path):
    store = Store(tmp_path / "data")
    with pytest.raises(ValueError, match="closed 1H candle"):
        store.record_signal_evaluation({
            "contract_type": "PERPETUAL", "symbol": "BTCUSDT", "scenario": "LONG A",
            "strategy_version": "1.1.0-p0", "status": "WAIT", "last_closed_1h_open_time_ms": None,
            "evaluated_at": "2026-11-25T00:00:00+00:00",
        })


def test_notification_lifecycle_initializes_and_closes_signal_outcome(tmp_path):
    store = Store(tmp_path / "data")
    event_key = "BTCUSDT_PERP.A|LONG A|1710000000000"
    common = {
        "contract_type": "PERPETUAL",
        "event_group": "BTCUSDT_PERP.A|LONG A", "fingerprint": "fingerprint",
        "direction": "LONG", "invalidation_level": 99.0,
        "pair": "BTCUSDT", "scenario_code": "LONG_A",
    }
    store.record_notification(
        event_key, recipient_key="recipient", event_state="ACTIVE",
        delivery_status="SENT", entry_reference=100.0,
        entry_reference_time_ms=1_790_000_000_000,
        entry_reference_1h_open_time_ms=1_789_996_400_000,
        entry_reference_type="BINANCE_FUTURES_LAST_CLOSED_1H_CLOSE",
        strategy_version="1.1.0-p0",
        signal_telemetry={"extension_atr_at_sent": 1.25, "spot_flow_incomplete_at_sent": True},
        **common,
    )
    signal_id = store.signal_outcomes()[0]["signal_id"]
    opened = store.signal_outcomes()[0]
    assert opened["outcome_event"] == "SIGNAL_OPENED"
    assert opened["extension_atr_at_sent"] == 1.25
    notification_record = store._current_notification_records()[0]
    assert notification_record["signal_telemetry"]["extension_atr_at_sent"] == 1.25

    store.record_notification(
        "CANCEL|" + event_key + "|1790003600000", recipient_key="recipient",
        event_state="CANCELLED", delivery_status="SENT",
        related_event_keys=[event_key], outcome_as_of_1h_open_time_ms=1_790_000_000_000,
        **common,
    )
    outcomes = [item for item in store.signal_outcomes() if item["signal_id"] == signal_id]
    assert {item["outcome_event"] for item in outcomes} == {"SIGNAL_OPENED", "SIGNAL_CANCELLED"}


def test_prune_preserves_outcomes_for_still_active_signal_beyond_retention(tmp_path):
    store = Store(tmp_path / "active-outcome-retention")
    old_sent = (datetime.now(timezone.utc) - timedelta(days=400)).isoformat()
    entry_open_ms = int((datetime.now(timezone.utc) - timedelta(days=400)).timestamp() * 1000)
    event_key = "BTCUSDT_PERP.A|LONG A|old-trigger"
    store.record_notification(
        event_key, recipient_key="recipient", contract_type="PERPETUAL",
        event_group="BTCUSDT_PERP.A|LONG A", fingerprint="old-fingerprint",
        event_state="ACTIVE", direction="LONG", invalidation_level=99.0,
        pair="BTCUSDT", scenario_code="LONG_A", delivery_status="SENT",
        entry_reference=100.0, entry_reference_time_ms=entry_open_ms,
        entry_reference_1h_open_time_ms=entry_open_ms - 3_600_000,
    )
    signal_id = store.signal_outcomes()[0]["signal_id"]
    store.record_signal_outcome({
        "signal_id": signal_id, "outcome_event": "SIGNAL_PROGRESS",
        "evaluation_horizon": "LIVE", "exit_model_version": "STRUCTURAL_1H_V1",
        "as_of_1h_open_time_ms": entry_open_ms,
        "event_at": old_sent, "mfe_pct": 4.0, "mae_pct": -1.0,
    })

    store.prune(signal_outcome_retention_days=365)

    records = [item for item in store.signal_outcomes() if item["signal_id"] == signal_id]
    assert {item["outcome_event"] for item in records} == {"SIGNAL_OPENED", "SIGNAL_PROGRESS"}


def test_failed_active_notification_does_not_open_signal_outcome(tmp_path):
    store = Store(tmp_path / "data")
    store.record_notification(
        "event-1", recipient_key="recipient", contract_type="PERPETUAL",
        event_group="BTC|LONG A", fingerprint="fp", event_state="ACTIVE",
        direction="LONG", invalidation_level=99.0, pair="BTCUSDT",
        scenario_code="LONG_A", delivery_status="FAILED",
    )
    assert store.signal_outcomes() == []


def test_snapshot_persists_quality_assessments_for_filtered_rows_without_changing_source_history(tmp_path):
    import json
    from datetime import datetime, timezone

    store = Store(tmp_path / "data")
    row = MarketRow(
        symbol="LOWOIUSDT_PERP.A", name="Low OI", price=1.0,
        oi_usd=12_000_000.0, volume24_usd=40_000_000.0,
    )
    snapshot_id = store.add_snapshot(
        datetime.now(timezone.utc), "PERPETUAL", [row],
        quality_assessments={"LOWOIUSDT_PERP.A": {
            "quality_clean": False,
            "quality_flags": ["OI=$12,000,000<40m"],
            "oi_vol_ratio": 0.3,
        }},
    )

    record = json.loads(store.market_rows_path.read_text().splitlines()[0])

    assert record["snapshot_id"] == snapshot_id
    assert record["quality_assessment"]["quality_clean"] is False
    assert record["quality_assessment"]["quality_flags"] == ["OI=$12,000,000<40m"]
    history = store.recent_symbol_history("LOWOIUSDT_PERP.A", contract_type="PERPETUAL")
    assert len(history) == 1
    assert history[0]["oi_usd"] == 12_000_000.0
    assert "quality_assessment" not in history[0]


def test_five_minute_candidate_observations_are_separate_from_independent_snapshots(tmp_path):
    import json

    store = Store(tmp_path / "data")
    now = datetime.now(timezone.utc)
    row = _row()
    store.add_snapshot(now - timedelta(hours=1), "PERPETUAL", [row])
    store.record_candidate_observation({
        "fetched_at": now.isoformat(),
        "contract_type": "PERPETUAL",
        "row_count": 1,
        "coinalyze_unchanged_vs_last_poll": False,
        "independent_4h_snapshot_saved": False,
        "symbols": [{"symbol": row.symbol, "scenarios": [{
            "scenario": "LONG A", "status": "NOT_MET",
            "failed_checks": [["OI 4H growth", "0.1", ">= 1.0"]],
        }]}],
    })

    history = store.recent_symbol_history(row.symbol, limit=10, contract_type="PERPETUAL")
    assert len(history) == 1
    assert store.snapshot_due(now, interval_hours=4, contract_type="PERPETUAL") is False

    observation_files = list((tmp_path / "data" / "candidate_observations").glob("*.jsonl"))
    assert [path.name for path in observation_files] == [f"{now:%Y-%m-%d-%H}.jsonl"]
    saved = json.loads(observation_files[0].read_text().splitlines()[0])
    assert saved["record_type"] == "candidate_observation"
    assert saved["schema_version"] == 1
    assert saved["symbols"][0]["scenarios"][0]["failed_checks"][0][0] == "OI 4H growth"


def test_candidate_observation_retention_prunes_expired_daily_records(tmp_path):
    import json

    store = Store(tmp_path / "data")
    now = datetime.now(timezone.utc)
    store.record_candidate_observation({
        "fetched_at": (now - timedelta(days=40)).isoformat(),
        "contract_type": "PERPETUAL", "row_count": 0, "symbols": [],
    })
    store.record_candidate_observation({
        "fetched_at": now.isoformat(),
        "contract_type": "PERPETUAL", "row_count": 0, "symbols": [],
    })

    deleted = store.prune(candidate_observation_retention_days=30)
    assert deleted["candidate_observations_deleted"] == 1
    files = list((tmp_path / "data" / "candidate_observations").glob("*.jsonl"))
    assert [path.name for path in files] == [f"{now:%Y-%m-%d-%H}.jsonl"]
    records = [json.loads(line) for path in files for line in path.read_text().splitlines()]
    assert len(records) == 1
    assert records[0]["fetched_at"] == now.isoformat()


def test_candidate_observation_uses_utc_date_for_daily_partition(tmp_path):
    import json

    store = Store(tmp_path / "data")
    store.record_candidate_observation({
        "fetched_at": "2026-12-07T00:30:00+02:00",
        "contract_type": "PERPETUAL", "row_count": 0, "symbols": [],
    })
    files = list((tmp_path / "data" / "candidate_observations").glob("*.jsonl"))
    assert [path.name for path in files] == ["2026-12-06-22.jsonl"]
    saved = json.loads(files[0].read_text().splitlines()[0])
    assert saved["fetched_at"] == "2026-12-06T22:30:00+00:00"


def test_candidate_observation_storage_rejects_monthly_file(tmp_path):
    store = Store(tmp_path / "data")
    directory = tmp_path / "data" / "candidate_observations"
    directory.mkdir(parents=True)
    (directory / "2026-12.jsonl").write_text("{}\n")

    with pytest.raises(ValueError, match="only UTC hourly YYYY-MM-DD-HH.jsonl"):
        store.record_candidate_observation({
            "fetched_at": datetime.now(timezone.utc),
            "contract_type": "PERPETUAL", "row_count": 0, "symbols": [],
        })
    with pytest.raises(ValueError, match="only UTC hourly YYYY-MM-DD-HH.jsonl"):
        store.prune(candidate_observation_retention_days=30)


def test_candidate_observation_rejects_mismatched_row_count(tmp_path):
    store = Store(tmp_path / "data")
    with pytest.raises(ValueError, match="watch_symbol_count must match"):
        store.record_candidate_observation({
            "fetched_at": datetime.now(timezone.utc),
            "contract_type": "PERPETUAL", "row_count": 2,
            "watch_symbol_count": 1, "symbols": [],
        })


def test_pre_send_rejection_journal_deduplicates_and_prunes(tmp_path):
    from datetime import datetime, timedelta, timezone

    store = Store(tmp_path / "data")
    now = datetime.now(timezone.utc)
    base = {
        "contract_type": "PERPETUAL", "event_key": "BTC|SHORT A|1", "recipient_key": "hmac-sha256:abc",
        "reason": "TRIGGER_LAG_OUT_OF_RANGE", "last_closed_1h_open_time_ms": 123,
        "rejected_at": now.isoformat(), "market_price": 100.0,
    }
    assert store.record_pre_send_rejection(base) is True
    assert store.record_pre_send_rejection(base) is False
    assert store.record_pre_send_rejection({**base, "rejected_at": (now + timedelta(seconds=1)).isoformat(), "market_price": 101.0}) is True
    assert len(store.pre_send_rejections()) == 2
    assert not (tmp_path / "data" / "pre_send_rejections" / "raw_chat_id.jsonl").exists()

    old = {**base, "event_key": "ETH|SHORT A|2", "last_closed_1h_open_time_ms": 456,
           "rejected_at": (now - timedelta(days=120)).isoformat()}
    store.record_pre_send_rejection(old)
    deleted = store.prune(pre_send_rejections_retention_days=90)
    assert deleted["pre_send_rejections_deleted"] == 1
    assert len(store.pre_send_rejections()) == 2


def test_candidate_base_atomic_upgrade(tmp_path, monkeypatch):
    import json
    store = Store(tmp_path / 'data')
    base = dict(fetched_at=datetime.now(timezone.utc), contract_type='PERPETUAL', row_count=0, symbols=[], diagnostics_phase='BASE')
    path = store.record_candidate_observation(base)
    enriched = dict(base, diagnostics_phase='POST_NOTIFICATION')
    original = store._rewrite_jsonl
    def fail(*args):
        raise OSError('injected failure')
    monkeypatch.setattr(store, '_rewrite_jsonl', fail)
    import pytest
    with pytest.raises(OSError):
        store.record_candidate_observation(enriched)
    assert json.loads(path.read_text())['diagnostics_phase'] == 'BASE'
    monkeypatch.setattr(store, '_rewrite_jsonl', original)
    store.record_candidate_observation(enriched)
    assert json.loads(path.read_text())['diagnostics_phase'] == 'POST_NOTIFICATION'
