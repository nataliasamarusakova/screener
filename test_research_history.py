"""Integrity, archival, causal and critical-delivery tests for 2.0 history."""
from __future__ import annotations

import gzip
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from screener.history import (
    ResearchHistory, clock_identity, delivery_identity, read_delivery_shard,
    merge_delivery_shard, HISTORY_DIRECTORY, DELIVERY_DIRECTORY,
)
from screener.models import MarketRow
from screener.state_schema import ensure_state_schema, SCHEMA
from screener.merge_state import merge_state

UTC = timezone.utc
T = datetime(2026, 12, 31, 12, 0, tzinfo=UTC)
HASH = "a" * 64


def rows():
    return [
        MarketRow("BTC", "Bitcoin", price=100., spot_imbalance_4h=None,
                  futures_imbalance_4h=5., raw={"secret_dom": "should_not_archive"}),
        {"symbol": "ETH", "name": "Ethereum", "price": 20.,
         "spot_imbalance_4h": 0., "futures_imbalance_4h": float("nan")},
    ]


def record(h, *, t=T, available=None, data=None, **kw):
    return h.record_clock("perpetual", t, available or t + timedelta(seconds=2),
                          rows() if data is None else data, **kw)


def test_full_raw_clock_preserves_missing_fields_and_has_no_constructor_writes(tmp_path):
    data = tmp_path / "new"
    h = ResearchHistory(data)
    assert not data.exists()
    cid = record(h, metadata={"coinalyze_unchanged_vs_last_poll": True},
                 source_poll_hash="test-source", source_health={"status": "OK"})
    assert cid == clock_identity("PERPETUAL", T)
    clocks = list(h.iter_clocks())
    assert len(clocks) == 1
    clock = clocks[0]
    assert clock["available_at"] == (T + timedelta(seconds=2)).isoformat()
    assert clock["flow_coverage"] == {"f_known": 1, "s_known": 1}
    assert clock["universe_coverage"] == "FULL"
    assert clock["row_count"] == clock["observed_count"] == 2
    assert clock["rows"][0]["market"]["spot_imbalance_4h"] is None
    assert clock["rows"][1]["market"]["spot_imbalance_4h"] == 0.
    assert clock["rows"][1]["market"]["futures_imbalance_4h"] is None
    assert "raw" not in clock["rows"][0]["market"]
    obs = list(h.iter_observations())[0]
    assert obs["symbols"] == clock["rows"]
    assert obs["source_poll_hash"] == "test-source"
    assert obs["coinalyze_unchanged_vs_last_poll"] is True
    assert obs["watch_symbol_count"] == 2
    assert json.loads((data / "state_schema.json").read_text()) == SCHEMA
    path = data / HISTORY_DIRECTORY / "2026-12-31-12.jsonl.gz"
    assert path.is_file()
    assert b"secret_dom" not in gzip.decompress(path.read_bytes())


def test_immutable_clock_exact_replay_conflict_and_scope(tmp_path):
    h = ResearchHistory(tmp_path)
    cid = record(h)
    path = tmp_path / HISTORY_DIRECTORY / "2026-12-31-12.jsonl.gz"
    before = path.read_bytes()
    assert record(h) == cid
    assert path.read_bytes() == before
    with pytest.raises(ValueError, match="Conflicting"):
        record(h, data=[{"symbol": "BTC", "price": 101.}])
    assert path.read_bytes() == before
    other = h.record_clock("all_contracts", T, T + timedelta(seconds=2), rows())
    assert other != cid
    assert len(list(h.iter_clocks(contract_type="perpetual"))) == 1
    assert len(list(h.iter_clocks())) == 2


def test_partial_declared_missing_and_bad_clock_inputs(tmp_path):
    h = ResearchHistory(tmp_path)
    cid = record(h, row_count=3)
    c = list(h.iter_clocks())[0]
    assert c["universe_coverage"] == "PARTIAL"
    assert c["row_count"] == 3 and c["observed_count"] == 2
    with pytest.raises(ValueError, match="Duplicate symbol"):
        record(h, t=T + timedelta(minutes=5), data=[{"symbol": "BTC"}, {"symbol": "btc"}])
    with pytest.raises(ValueError, match="row_count"):
        record(h, t=T + timedelta(minutes=5), row_count=1)
    with pytest.raises(ValueError, match="precedes"):
        record(h, t=T + timedelta(minutes=5), available=T)
    with pytest.raises(ValueError, match="timezone"):
        record(h, t=T.replace(tzinfo=None))
    assert len(list(h.iter_clocks())) == 1


def test_decisions_separate_immutable_clock_and_rejection_reasons(tmp_path):
    h = ResearchHistory(tmp_path)
    cid = record(h)
    data = [
        {"symbol": "BTC", "side": "LONG", "status": "REJECTED", "reason": "MISSING_SPOT"},
        {"symbol": "BTC", "side": "SHORT", "status": "REJECTED", "reason": "MISSING_SPOT"},
        {"symbol": "ETH", "side": "NONE", "status": "WATCH", "reason": "RISK_MAGNITUDE"},
    ]
    assert h.record_decisions(cid, data, decided_at=T + timedelta(seconds=4), stage="p1")
    assert not h.record_decisions(cid, data, decided_at=T + timedelta(seconds=4), stage="p1")
    with pytest.raises(ValueError, match="Conflicting"):
        h.record_decisions(cid, data[:-1], decided_at=T + timedelta(seconds=4), stage="p1")
    with pytest.raises(ValueError, match="precede"):
        h.record_decisions(cid, data, decided_at=T, stage="before")
    with pytest.raises(ValueError, match="unobserved"):
        h.record_decisions(cid, [{"symbol": "SOL"}], decided_at=T + timedelta(seconds=5), stage="bad")
    assert h.record_decisions(cid, {"status": "diagnostics"}, decided_at=T + timedelta(seconds=5),
                              stage="diagnostics")
    obs = list(h.iter_observations())
    assert len(obs) == 1 and "decisions" not in obs[0]
    d = list(ResearchHistory(tmp_path).iter_decisions(clock_id=cid, stage="p1"))
    assert [r["decisions"] for r in d] == [data]


def test_causal_available_bounds_and_limit_does_not_read_old_partitions(tmp_path, monkeypatch):
    h = ResearchHistory(tmp_path)
    r0 = record(h, t=T - timedelta(hours=4))
    r1 = record(h, t=T - timedelta(hours=2), available=T + timedelta(minutes=1))
    r2 = record(h, t=T, available=T + timedelta(seconds=1))
    r3 = record(h, t=T + timedelta(hours=1))
    # Late-published r1 cannot become historical data before actual availability.
    assert [r["clock_id"] for r in h.iter_clocks(before=T + timedelta(seconds=2))] == [r0, r2]
    assert [r["clock_id"] for r in h.iter_clocks(since=T + timedelta(seconds=1),
                                                before=T + timedelta(minutes=1))] == [r2]
    import screener.history as mod
    hits = []
    orig = mod._read_partition
    def track(path, **kw):
        hits.append(path.name)
        return orig(path, **kw)
    monkeypatch.setattr(mod, "_read_partition", track)
    assert [x["clock_id"] for x in h.iter_observations(limit=1)] == [r3]
    assert len(hits) == 1
    assert list(h.iter_clocks(limit=0)) == []


def test_archive_corruption_and_atomic_write_failure_are_not_silent(tmp_path, monkeypatch):
    h = ResearchHistory(tmp_path)
    record(h)
    path = tmp_path / HISTORY_DIRECTORY / "2026-12-31-12.jsonl.gz"
    before = path.read_bytes()
    import screener.history as mod
    with monkeypatch.context() as m:
        def fail(*args, **kwargs):
            raise OSError("simulated atomic replace failure")
        m.setattr(mod.os, "replace", fail)
        with pytest.raises(OSError):
            record(h, t=T + timedelta(minutes=5))
    assert path.read_bytes() == before
    assert len(list(h.iter_clocks())) == 1
    raw = json.loads(gzip.decompress(before).splitlines()[0])
    raw["rows"][0]["market"]["price"] = 999.0
    path.write_bytes(gzip.compress((json.dumps(raw) + "\n").encode()))
    with pytest.raises(ValueError, match="checksum"):
        list(h.iter_clocks())


def test_delivery_prepared_ambiguity_terminal_recipient_side_episode_and_evidence(tmp_path):
    h = ResearchHistory(tmp_path)
    did = h.prepare_delivery(f"hmac-sha256:{HASH}", "btc", "NONE", "WATCH", "episode", prepared_at=T)
    assert did == delivery_identity(HASH, "BTC", "NONE", "WATCH", "episode")
    assert did is not None
    assert ResearchHistory(tmp_path).delivery_status(did) == "PREPARED"
    assert ResearchHistory(tmp_path).prepare_delivery(HASH, "BTC", "NONE", "WATCH", "episode") is None
    assert h.prepare_delivery("b"*64, "BTC", "NONE", "WATCH", "episode") != did
    assert h.prepare_delivery(HASH, "BTC", "LONG", "WATCH", "episode") != did
    assert h.prepare_delivery(HASH, "BTC", "NONE", "WATCH", "next-episode") != did
    evidence = {
        "quotes": [{"status": "OBSERVED", "pair": "BTCUSDT", "bid": 100., "ask": 100.01,
                    "event_time_ms": 100000, "spread_bp": 1., "quoted_cost_estimate_bp": 11.}],
        "post_attempts": [{"outcome": "UNKNOWN", "attempt": 1, "post_started_at_ms": 100001,
                           "payload_sha256": "2"*64, "decision_id": did, "http_status_code": 502}],
    }
    assert h.finish_delivery(did, "UNKNOWN", completed_at=T + timedelta(seconds=1), reason="UNKNOWN",
                             evidence=evidence)
    assert not h.finish_delivery(did, "UNKNOWN", reason="UNKNOWN", evidence=evidence)
    assert h.delivery_status(did) == "UNKNOWN"
    assert h.prepare_delivery(HASH, "BTC", "NONE", "WATCH", "episode") is None
    with pytest.raises(ValueError, match="Conflicting"):
        h.finish_delivery(did, "SENT")
    terminal = [r for r in h.iter_deliveries() if r["delivery_id"] == did and r["status"] != "PREPARED"][0]
    assert terminal["evidence"] == evidence
    with pytest.raises(ValueError, match="SHA256"):
        h.prepare_delivery("raw_chat_id", "BTC", "NONE", "WATCH", "episode")


def test_delivery_bad_evidence_does_not_erase_prepared(tmp_path):
    h = ResearchHistory(tmp_path)
    did = h.prepare_delivery(HASH, "BTC", "LONG", "EARLY", "e", prepared_at=T)
    with pytest.raises(ValueError, match="sensitive"):
        h.finish_delivery(did, "SENT", evidence={"token": "should_not_store"})
    with pytest.raises(ValueError, match="Unsafe"):
        h.finish_delivery(did, "SENT", evidence={"reason": "https://api.telegram.org/botsecret"})
    assert h.delivery_status(did) == "PREPARED"
    assert h.prepare_delivery(HASH, "BTC", "LONG", "EARLY", "e") is None
    assert h.finish_delivery(did, "REJECT")
    assert h.prepare_delivery(HASH, "BTC", "LONG", "EARLY", "e") is None


def test_concurrent_local_delivery_only_one_claim(tmp_path):
    ensure_state_schema(tmp_path, create=True)
    def claim(_):
        return ResearchHistory(tmp_path).prepare_delivery(HASH, "BTC", "LONG", "EARLY", "e",
                                                           prepared_at=T)
    with ThreadPoolExecutor(max_workers=8) as ex:
        ids = list(ex.map(claim, range(16)))
    assert sum(i is not None for i in ids) == 1


def test_remote_authoritative_adoption_only_before_post(tmp_path):
    local, remote = tmp_path / "local", tmp_path / "remote"
    h, r = ResearchHistory(local), ResearchHistory(remote)
    a = h.prepare_delivery(HASH, "BTC", "LONG", "EARLY", "e", prepared_at=T)
    b = r.prepare_delivery(HASH, "BTC", "LONG", "EARLY", "e", prepared_at=T + timedelta(seconds=1))
    assert a == b
    r.finish_delivery(b, "UNKNOWN", completed_at=T + timedelta(seconds=2))
    other = h.prepare_delivery(HASH, "ETH", "LONG", "EARLY", "e", prepared_at=T)
    remote_shard = remote / DELIVERY_DIRECTORY / (b[:2] + ".jsonl")
    with pytest.raises(ValueError, match="unsent"):
        h.adopt_remote_delivery(a, remote_shard)
    assert h.adopt_remote_delivery(a, remote_shard, confirmed_unsent=True)
    assert h.delivery_status(a) == "UNKNOWN"
    assert h.delivery_status(other) == "PREPARED"
    assert h.prepare_delivery(HASH, "BTC", "LONG", "EARLY", "e") is None
    with pytest.raises(ValueError, match="unsent"):
        h.adopt_remote_delivery(a, remote_shard, confirmed_unsent=True)


def test_merge_both_archives_and_critical_conflicts(tmp_path):
    source, target = tmp_path / "source", tmp_path / "target"
    hs, ht = ResearchHistory(source), ResearchHistory(target)
    a, b = record(hs), record(ht, t=T+timedelta(minutes=5))
    hs.record_decisions(a, [{"symbol":"BTC","reason":"MISSING_SPOT"}], decided_at=T+timedelta(seconds=30))
    did = hs.prepare_delivery(HASH, "BTC", "LONG", "EARLY", "e", prepared_at=T)
    hs.finish_delivery(did, "SENT", completed_at=T+timedelta(seconds=1))
    merge_state(source, target, isolate_analytics=False)
    assert {r["clock_id"] for r in ht.iter_clocks()} == {a,b}
    assert len(list(ht.iter_decisions(clock_id=a))) == 1
    assert ht.delivery_status(did) == "SENT"
    # Exact repeated merge does not duplicate immutable records.
    merge_state(source, target, isolate_analytics=True)
    assert len(list(ht.iter_clocks())) == 2
    assert len([r for r in ht.iter_deliveries() if r["delivery_id"] == did]) == 2
    rival = tmp_path/"rival"
    hr = ResearchHistory(rival)
    other = hr.prepare_delivery(HASH, "BTC", "LONG", "EARLY", "e",
                                prepared_at=T+timedelta(seconds=3))
    assert other == did
    with pytest.raises(ValueError, match="Conflicting immutable"):
        merge_state(rival, target, isolate_analytics=True)
    assert ht.delivery_status(did) == "SENT"


def test_history_conflict_isolation_keeps_remote_and_raw_conflict(tmp_path):
    source, target = tmp_path / "source", tmp_path / "target"
    hs, ht = ResearchHistory(source), ResearchHistory(target)
    record(hs, data=[{"symbol":"BTC","price":100}])
    record(ht, data=[{"symbol":"BTC","price":101}])
    with pytest.raises(ValueError, match="Conflicting immutable"):
        merge_state(source,target,isolate_analytics=False)
    merge_state(source,target,isolate_analytics=True)
    assert list(ht.iter_clocks())[0]["rows"][0]["market"]["price"] == 101
    conflicts = list((target/"analytics_conflicts").glob("*.json"))
    assert conflicts and json.loads(conflicts[0].read_text())["stream"] == HISTORY_DIRECTORY


def test_operational_prune_keeps_research_archives(tmp_path):
    from screener.storage import Store
    store = Store(tmp_path)
    h = ResearchHistory(tmp_path)
    old = datetime(2023,1,1,tzinfo=UTC)
    record(h, t=old)
    did = h.prepare_delivery(HASH, "BTC", "LONG", "EARLY", "e", prepared_at=old)
    store.prune(candidate_observation_retention_days=1)
    assert len(list(h.iter_clocks())) == 1
    assert h.delivery_status(did) == "PREPARED"


def test_legacy_schema_rejected_without_new_files(tmp_path):
    legacy = {**SCHEMA, "state_schema": "1.2"}
    (tmp_path/"state_schema.json").write_text(json.dumps(legacy))
    h = ResearchHistory(tmp_path)
    with pytest.raises(ValueError, match="Incompatible"):
        record(h)
    assert not (tmp_path/HISTORY_DIRECTORY).exists()
    assert json.loads((tmp_path/"state_schema.json").read_text()) == legacy


def _anchor_rows(n=30, good=30, *, f=None):
    return [{"symbol": f"C{i}", "spot_imbalance_4h": 1. if i < good else None,
             "chg24_pct": 1. if i < good else None,
             "market_cap_usd": 1e8 if i < good else None,
             "futures_imbalance_4h": f} for i in range(n)]


def test_anchor_earliest_valid_per_completed_bucket_and_no_f_clock_requirement(tmp_path, monkeypatch):
    h = ResearchHistory(tmp_path)
    good = _anchor_rows()
    # These three invalid observations are skipped, not used as 4h anchors.
    record(h, t=T - timedelta(hours=12), data=_anchor_rows(good=20),
           source_health={"status": "OK"})  # 20/30 < 70%
    record(h, t=T - timedelta(hours=12) + timedelta(minutes=5), data=good,
           source_health={"status": "DEGRADED_FLOW"})
    record(h, t=T - timedelta(hours=12) + timedelta(minutes=10), data=good,
           source_health={"status": "OK"}, metadata={"coinalyze_unchanged_vs_last_poll": True})
    a = record(h, t=T - timedelta(hours=12) + timedelta(minutes=15), data=good,
               source_health={"status": "RECOVERED_FLOW"})  # missing F allowed in ESS reference
    record(h, t=T - timedelta(hours=12) + timedelta(minutes=20), data=good)
    b = record(h, t=T - timedelta(hours=8), data=good)
    # First 08:00 observation is published after before; use 08:05 valid.
    record(h, t=T-timedelta(hours=4), available=T+timedelta(minutes=30), data=good)
    c = record(h, t=T-timedelta(hours=4)+timedelta(minutes=5), data=good)
    record(h, t=T, data=good)  # current bucket excluded wholesale
    before=T+timedelta(minutes=10)
    ids=[x["clock_id"] for x in h.iter_anchor_observations(contract_type="perpetual",
                                           since=T-timedelta(days=1),before=before)]
    assert ids==[a,b,c]
    import screener.history as mod
    hits=[]
    orig=mod._read_partition
    def track(path, **kw):
        hits.append(path.name)
        return orig(path, **kw)
    monkeypatch.setattr(mod,"_read_partition",track)
    ids=[x["clock_id"] for x in h.iter_anchor_observations(contract_type="perpetual",
                                      since=T-timedelta(days=1),before=before,limit=1)]
    assert ids==[c]
    # Only the newest completed bucket's first hour is decompressed.
    assert len(hits)==1


def test_anchor_s_c_cap_coverage_independently_not_joint(tmp_path):
    h=ResearchHistory(tmp_path)
    a=_anchor_rows()
    # Every field individually 21/30 valid (>=70%), joint overlap <20.
    for i,r in enumerate(a):
        if i<9:r["spot_imbalance_4h"]=None
        if 9<=i<18:r["chg24_pct"]=None
        if 18<=i<27:r["market_cap_usd"]=None
    cid=record(h,t=T-timedelta(hours=4),data=a,source_health={"status":"OK"})
    got=list(h.iter_anchor_observations(contract_type="PERPETUAL",since=T-timedelta(days=1),before=T))
    assert [r["clock_id"] for r in got]==[cid]


def test_anchor_respects_calibration_effective_five_minute_lag(tmp_path):
    h = ResearchHistory(tmp_path)
    good = _anchor_rows()
    # Source clock belongs to previous completed 4h bucket, actual availability
    # precedes before, but frozen calibration's conservative +5min does not.
    record(h, t=T-timedelta(minutes=1), available=T, data=good,
           source_health={"status":"OK"})
    got=list(h.iter_anchor_observations(contract_type="PERPETUAL", since=T-timedelta(days=1),
                                       before=T+timedelta(minutes=1)))
    assert got==[]


def test_recent_source_window_does_not_scan_old_archive_when_fewer_rows(tmp_path, monkeypatch):
    h = ResearchHistory(tmp_path)
    for days in (100, 50, 20, 1):
        record(h,t=T-timedelta(days=days))
    recent = record(h,t=T-timedelta(minutes=30))
    import screener.history as mod
    hits=[]
    orig=mod._read_partition
    def track(path, **kw):
        hits.append(path.name)
        return orig(path, **kw)
    monkeypatch.setattr(mod,"_read_partition",track)
    got=list(h.iter_observations(since=T-timedelta(hours=12),source_since=T-timedelta(hours=12),
                                  before=T,limit=120))
    assert [r["clock_id"] for r in got]==[recent]
    assert len(hits)==1


def test_research_symlink_partition_refused_without_overwriting_target(tmp_path):
    h = ResearchHistory(tmp_path / "data")
    record(h)
    path = h.directory / "2026-12-31-12.jsonl.gz"
    outside = tmp_path / "outside"
    outside.write_bytes(path.read_bytes())
    original = outside.read_bytes()
    path.unlink()
    path.symlink_to(outside)
    with pytest.raises(ValueError, match="symlink"):
        record(h, t=T+timedelta(minutes=5))
    with pytest.raises(ValueError, match="nonregular"):
        list(h.iter_clocks())
    assert outside.read_bytes() == original
