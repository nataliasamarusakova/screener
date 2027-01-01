"""Remote state durability regressions: isolated file:// Git, never GitHub/Telegram."""

import os
import subprocess
from pathlib import Path

import pytest

from screener.history import ResearchHistory, read_delivery_shard
from screener.state_schema import ensure_state_schema
from screener import research_git

HASH = "a" * 64
T1 = "2027-01-02T03:04:05Z"
T2 = "2027-01-02T03:04:06Z"


def git(path, *args):
    return subprocess.check_output(["git", "-C", str(path), *args], stderr=subprocess.PIPE, text=True).strip()


@pytest.fixture
def remote(tmp_path):
    seed = tmp_path / "seed"
    bare = tmp_path / "remote.git"
    seed.mkdir()
    git(seed, "init", "-b", "main")
    for filename in (".github/workflows/screener.yml", "requirements.txt", "VERSION", "screener/state_schema.py", "scripts/check_checkout_revision.sh", "data/.gitkeep"):
        target = seed / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("" if target.name == ".gitkeep" else "contract\n")
    git(seed, "add", ".")
    git(seed, "-c", "user.name=Test", "-c", "user.email=test@example.invalid", "commit", "-m", "seed")
    git(tmp_path, "clone", "--bare", str(seed), str(bare))
    return bare


def clone(remote, name, *, deep=False):
    runner = remote.parent / name
    cmd = ["clone", "--branch", "main"]
    if not deep:
        cmd += ["--depth=1"]
    git(remote.parent, *cmd, remote.as_uri(), str(runner))
    return runner


def configure_host(monkeypatch, runner):
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.setenv("RESEARCH_GIT_DURABILITY", "true")
    monkeypatch.setenv("GITHUB_REF", "refs/heads/main")
    monkeypatch.setenv("SCREENER_SCAN_SOURCE_SHA", git(runner, "rev-parse", "HEAD"))


def prepare(runner, *, at=T1, episode="episode"):
    ensure_state_schema(runner / "data", create=True)
    history = ResearchHistory(runner / "data")
    # Already authoritative claims cannot be re-created in a fresh runner.
    # Use one causal source clock per invocation, preserving timing identity.
    if any(r["episode"] == episode for r in history.iter_deliveries() if r["status"] == "PREPARED"):
        return history, history.prepare_delivery(HASH, "BTC", "LONG", "EARLY", episode, prepared_at=at)
    clock = history.record_clock("PERPETUAL", at, at, [{"symbol": "BTC", "price": 100.0}])
    for stage in ("p1", "research", "research_context"):
        history.record_decisions(clock, [{"symbol": "BTC", "decision": "TEST"}], decided_at=at, stage=stage)
    return history, history.prepare_delivery(HASH, "BTC", "LONG", "EARLY", episode, prepared_at=at, clock_id=clock)


def commit_and_push(runner, filename, content):
    path = runner / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)
    git(runner, "add", filename)
    git(runner, "-c", "user.name=Test", "-c", "user.email=test@example.invalid", "commit", "-m", "update")
    git(runner, "push", "origin", "HEAD:refs/heads/main")


def test_persist_prepared_commits_only_claim_and_schema(remote, monkeypatch):
    runner = clone(remote, "runner")
    configure_host(monkeypatch, runner)
    history, did = prepare(runner)
    (runner / "data" / "local-only.jsonl").write_text("private local test\n")
    old_head = git(runner, "rev-parse", "HEAD")
    local_state = git(runner, "status", "--porcelain")
    assert research_git.persist_prepared(history, did)
    assert git(runner, "rev-parse", "HEAD") == old_head
    assert git(runner, "status", "--porcelain") == local_state
    audit = clone(remote, "audit")
    assert not (audit / "data" / "local-only.jsonl").exists()
    assert set(git(remote, "diff-tree", "--no-commit-id", "--name-only", "-r", old_head, "main").splitlines()) == {
        "data/state_schema.json", f"data/research_delivery/{did[:2]}.jsonl", "data/research_history/2027-01-02-03.jsonl.gz"
    }
    assert read_delivery_shard(audit / "data" / "research_delivery" / f"{did[:2]}.jsonl") == read_delivery_shard(history.delivery_directory / f"{did[:2]}.jsonl")
    audit_history = ResearchHistory(audit / "data")
    claim = next(audit_history.iter_deliveries())
    assert claim["clock_id"] == next(audit_history.iter_clocks())["clock_id"]
    assert {r["stage"] for r in audit_history.iter_decisions(clock_id=claim["clock_id"])} == {"p1", "research", "research_context"}
    assert not research_git.persist_prepared(history, did)
    assert prepare(audit)[1] is None


def test_stale_runner_preserves_remote_state_only_commit(remote, monkeypatch):
    runner = clone(remote, "runner")
    configure_host(monkeypatch, runner)
    history, did = prepare(runner)
    concurrent = clone(remote, "other")
    ensure_state_schema(concurrent / "data", create=True)
    commit_and_push(concurrent, "data/state_schema.json", (concurrent / "data/state_schema.json").read_text())
    commit_and_push(concurrent, "data/market_rows.jsonl", "concurrent state\n")
    parent_sha = git(concurrent, "rev-parse", "HEAD")
    assert research_git.persist_prepared(history, did)
    assert git(remote, "rev-parse", "main^") == parent_sha
    audit = clone(remote, "audit")
    assert (audit / "data/market_rows.jsonl").read_text() == "concurrent state\n"


def test_duplicate_remote_claim_adopted_unsent_even_if_prepared_at_differs(remote, monkeypatch):
    runner = clone(remote, "runner")
    other = clone(remote, "other")
    configure_host(monkeypatch, runner)
    h1, did = prepare(runner)
    h2, did2 = prepare(other, at=T2)
    assert did == did2
    assert research_git.persist_prepared(h1, did)
    configure_host(monkeypatch, other)
    assert not research_git.persist_prepared(h2, did)
    assert read_delivery_shard(h1.delivery_directory / f"{did[:2]}.jsonl") == read_delivery_shard(h2.delivery_directory / f"{did[:2]}.jsonl")


def test_changed_code_fails_closed(remote, monkeypatch):
    runner = clone(remote, "runner")
    configure_host(monkeypatch, runner)
    history, did = prepare(runner)
    concurrent = clone(remote, "other")
    commit_and_push(concurrent, "screener/state_schema.py", "new implementation\n")
    assert not research_git.persist_prepared(history, did)
    assert history.delivery_status(did) == "PREPARED"
    audit = clone(remote, "audit")
    assert not (audit / "data/research_delivery").exists()


def test_push_ambiguity_fails_closed_after_remote_received_it(remote, monkeypatch):
    runner = clone(remote, "runner")
    configure_host(monkeypatch, runner)
    history, did = prepare(runner)
    real_git = research_git._git

    def ambiguous(*args, **kwargs):
        outcome = real_git(*args, **kwargs)
        if args[1] == "push":
            raise subprocess.TimeoutExpired("simulated local file push", 1)
        return outcome

    monkeypatch.setattr(research_git, "_git", ambiguous)
    assert not research_git.persist_prepared(history, did)
    audit = clone(remote, "audit")
    assert ResearchHistory(audit / "data").delivery_status(did) == "PREPARED"
    assert history.delivery_status(did) == "PREPARED"


def test_unknown_schema_fails_closed(remote, monkeypatch):
    runner = clone(remote, "runner")
    configure_host(monkeypatch, runner)
    history, did = prepare(runner)
    concurrent = clone(remote, "other")
    commit_and_push(concurrent, "data/legacy.jsonl", "unversioned nonempty data\n")
    assert not research_git.persist_prepared(history, did)
    audit = clone(remote, "audit")
    assert not (audit / "data/state_schema.json").exists()


def test_without_host_opt_in_fails_closed(remote, monkeypatch):
    runner = clone(remote, "runner")
    configure_host(monkeypatch, runner)
    history, did = prepare(runner)
    monkeypatch.setenv("RESEARCH_GIT_DURABILITY", "false")
    assert not research_git.persist_prepared(history, did)
    assert git(remote, "rev-parse", "main") == git(runner, "rev-parse", "HEAD")


def test_queued_workflow_accepts_state_only_changes_and_rejects_schema_change(remote, monkeypatch):
    runner = clone(remote, "runner", deep=True)
    initial = git(runner, "rev-parse", "HEAD")
    commit_and_push(runner, "data/market_rows.jsonl", "new state\n")
    script = Path(__file__).resolve().parent / "scripts/check_checkout_revision.sh"
    env_path = runner / "test_github_env"
    env = dict(os.environ, GITHUB_REF="refs/heads/main", GITHUB_WORKFLOW_SHA=initial, GITHUB_ENV=str(env_path))
    result = subprocess.run(["bash", str(script)], cwd=runner, env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout
    assert f"SCREENER_SCAN_SOURCE_SHA={git(runner, 'rev-parse', 'HEAD')}" in env_path.read_text()
    commit_and_push(runner, "screener/state_schema.py", "new schema contract\n")
    result = subprocess.run(["bash", str(script)], cwd=runner, env=env, capture_output=True, text=True)
    assert result.returncode != 0
    assert "changed while this run was queued" in result.stdout

def test_claim_without_source_evidence_fails_closed(remote, monkeypatch):
    runner = clone(remote, "runner")
    configure_host(monkeypatch, runner)
    ensure_state_schema(runner / "data", create=True)
    history = ResearchHistory(runner / "data")
    did = history.prepare_delivery(HASH, "BTC", "LONG", "EARLY", "missing", prepared_at=T1)
    assert not research_git.persist_prepared(history, did)
    assert git(remote, "rev-parse", "main") == git(runner, "rev-parse", "HEAD")


def test_second_claim_reuses_already_committed_evidence_partition(remote, monkeypatch):
    runner = clone(remote, "runner")
    configure_host(monkeypatch, runner)
    history, did = prepare(runner)
    assert research_git.persist_prepared(history, did)
    claim = next(history.iter_deliveries())
    did2 = history.prepare_delivery(HASH, "BTC", "LONG", "CONFIRMED", "same-clock", prepared_at=T2, clock_id=claim["clock_id"])
    assert research_git.persist_prepared(history, did2)
    assert git(remote, "diff-tree", "--no-commit-id", "--name-only", "-r", "main^", "main") == f"data/research_delivery/{did2[:2]}.jsonl"

def test_same_did_race_after_fetch_adopts_authority_and_allows_merge(remote, monkeypatch):
    from pytest import MonkeyPatch
    from screener.merge_state import merge_state
    a = clone(remote, "runner_a")
    b = clone(remote, "runner_b")
    h1, did = prepare(a, at=T1)
    h2, did2 = prepare(b, at=T2)
    assert did == did2
    real_git = research_git._git
    fired = False

    def race(*args, **kwargs):
        nonlocal fired
        if args[0] == a and args[1] == "push" and not fired:
            fired = True
            with MonkeyPatch.context() as mp:
                configure_host(mp, b)
                assert research_git.persist_prepared(h2, did)
        return real_git(*args, **kwargs)

    configure_host(monkeypatch, a)
    monkeypatch.setattr(research_git, "_git", race)
    assert not research_git.persist_prepared(h1, did)
    assert fired
    assert read_delivery_shard(h1.delivery_directory / f"{did[:2]}.jsonl") == read_delivery_shard(h2.delivery_directory / f"{did[:2]}.jsonl")
    audit = clone(remote, "audit")
    merge_state(a / "data", audit / "data", isolate_analytics=True)
    history = ResearchHistory(audit / "data")
    assert len(list(history.iter_clocks())) == 2  # both raw observations retained
    assert len(list(history.iter_deliveries())) == 1
    assert history.delivery_status(did) == "PREPARED"


def test_version_only_deployment_blocks_remote_reservation(remote, monkeypatch):
    runner = clone(remote, "runner")
    configure_host(monkeypatch, runner)
    history, did = prepare(runner)
    concurrent = clone(remote, "other")
    commit_and_push(concurrent, "VERSION", "2.0.1\n")
    assert not research_git.persist_prepared(history, did)
    audit = clone(remote, "audit")
    assert not (audit / "data/research_delivery").exists()


def test_version_only_deployment_blocks_queued_checkout(remote):
    runner = clone(remote, "runner", deep=True)
    initial = git(runner, "rev-parse", "HEAD")
    commit_and_push(runner, "VERSION", "2.0.1\n")
    script = Path(__file__).resolve().parent / "scripts/check_checkout_revision.sh"
    env = dict(os.environ, GITHUB_REF="refs/heads/main", GITHUB_WORKFLOW_SHA=initial, GITHUB_ENV=str(runner / "test_env"))
    result = subprocess.run(["bash", str(script)], cwd=runner, env=env, capture_output=True, text=True)
    assert result.returncode != 0
    assert "changed while this run was queued" in result.stdout


def _prepare_p1(runner, *, at=T1, state="P1_ENTRY", key="test-stable-p1-event"):
    import hashlib
    ensure_state_schema(runner / "data", create=True)
    history = ResearchHistory(runner / "data")
    eid = hashlib.sha256(f"PERPETUAL|{key}".encode()).hexdigest()
    quote = {} if state == "P1_CANCEL" else {"quote_event_ms": 1798859045000, "entry_reference": 100.0}
    did = history.prepare_delivery(
        HASH, "BTC", "LONG", state, eid, prepared_at=at, clock_id=None,
        intent={"event_key_sha256": eid, "generation": 0,
                "contract_type": "PERPETUAL", "decision_id": "a" * 32,
                "message_sha256": "b" * 64, "action": state, **quote},
    )
    return history, did


@pytest.mark.parametrize("state", ["P1_ENTRY", "P1_REVERSAL", "P1_CANCEL"])
def test_p1_remote_intent_committed_without_fake_research_clock(remote, monkeypatch, state):
    runner = clone(remote, "runner")
    configure_host(monkeypatch, runner)
    history, did = _prepare_p1(runner, state=state)
    assert research_git.persist_prepared(history, did)
    audit = clone(remote, "audit")
    h = ResearchHistory(audit / "data")
    claim = next(h.iter_deliveries())
    assert claim["state"] == state and claim["clock_id"] is None
    assert claim["intent"]["action"] == state
    assert h.delivery_status(did) == "PREPARED"
    assert not list(h.iter_clocks())
    assert not research_git.persist_prepared(history, did)


def test_p1_after_fetch_race_suppresses_loser_and_preserves_winner(remote, monkeypatch):
    from pytest import MonkeyPatch
    from screener.merge_state import merge_state
    a = clone(remote, "runner_a")
    b = clone(remote, "runner_b")
    h1, did = _prepare_p1(a, at=T1)
    h2, did2 = _prepare_p1(b, at=T2)
    assert did == did2
    real_git = research_git._git
    fired = False

    def race(*args, **kwargs):
        nonlocal fired
        if args[0] == a and args[1] == "push" and not fired:
            fired = True
            with MonkeyPatch.context() as mp:
                configure_host(mp, b)
                assert research_git.persist_prepared(h2, did)
        return real_git(*args, **kwargs)

    configure_host(monkeypatch, a)
    monkeypatch.setattr(research_git, "_git", race)
    assert not research_git.persist_prepared(h1, did)
    assert fired
    audit = clone(remote, "audit")
    merge_state(a / "data", audit / "data", isolate_analytics=True)
    h = ResearchHistory(audit / "data")
    assert len(list(h.iter_deliveries())) == 1
    assert h.delivery_status(did) == "PREPARED"
    assert read_delivery_shard(h1.delivery_directory / f"{did[:2]}.jsonl") == read_delivery_shard(h2.delivery_directory / f"{did[:2]}.jsonl")


def test_stale_runner_different_p1_fingerprint_blocked_by_authoritative_pair(remote, monkeypatch):
    # Different DID is not made safe just because stale worktree has no
    # local claim for it. Terminal reason certifies no POST in this worker.
    a = clone(remote, "runner_a")
    b = clone(remote, "runner_b")
    h1, did1 = _prepare_p1(a, at="2026-12-31T12:00:00Z", key="fingerprint-a")
    h2, did2 = _prepare_p1(b, at="2026-12-31T12:00:01Z", key="fingerprint-b")
    assert did1 != did2
    configure_host(monkeypatch, a)
    assert research_git.persist_prepared(h1, did1)
    configure_host(monkeypatch, b)
    assert not research_git.persist_prepared(h2, did2)
    assert h2.delivery_status(did2) == "REJECT"
    assert h2.delivery_record(did2)["reason"] == "P1_RETRYABLE_NOT_DELIVERED"
    audit = clone(remote, "audit")
    h = ResearchHistory(audit / "data")
    assert h.delivery_status(did1) == "PREPARED"
    assert h.delivery_status(did2) is None


def test_remote_definite_reject_allows_other_p1_fingerprint(remote, monkeypatch):
    a = clone(remote, "runner_a")
    b = clone(remote, "runner_b")
    h1, did1 = _prepare_p1(a, at="2026-12-31T12:00:00Z", key="fingerprint-a")
    h2, did2 = _prepare_p1(b, at="2026-12-31T12:00:01Z", key="fingerprint-b")
    configure_host(monkeypatch, a)
    assert research_git.persist_prepared(h1, did1)
    winner = clone(remote, "winner")
    hw = ResearchHistory(winner / "data")
    hw.finish_delivery(did1, "REJECT", reason="P1_RETRYABLE_NOT_DELIVERED")
    path = f"data/research_delivery/{did1[:2]}.jsonl"
    commit_and_push(winner, path, (winner / path).read_text())
    configure_host(monkeypatch, b)
    assert research_git.persist_prepared(h2, did2)


def test_remote_p1_lifecycle_resolves_previous_claim(remote, monkeypatch):
    a = clone(remote, "runner_a")
    h1, did1 = _prepare_p1(a, key="fingerprint-a")
    configure_host(monkeypatch, a)
    assert research_git.persist_prepared(h1, did1)
    winner = clone(remote, "winner")
    import json
    notification = {"record_type":"notification", "event_key":"fingerprint-a", "recipient_key":f"hmac-sha256:{HASH}",
                    "contract_type":"PERPETUAL", "sent_at":T1, "delivery_status":"SENT",
                    "event_state":"ACTIVE", "event_group":"BTC|A", "fingerprint":"f1",
                    "direction":"LONG", "invalidation_level":90.0}
    commit_and_push(winner, "data/notifications.jsonl", json.dumps(notification) + "\n")
    # New runner has seen prior authoritative lifecycle, so remote pair
    # check must not block a genuinely new candidate forever.
    b = clone(remote, "runner_b")
    h2, did2 = _prepare_p1(b, at=T2, key="fingerprint-b")
    configure_host(monkeypatch, b)
    assert research_git.persist_prepared(h2, did2)


def test_stale_resolved_p1_lifecycle_blocks_same_pair_only(remote, monkeypatch):
    import json
    a = clone(remote, "runner_a")
    b = clone(remote, "runner_b")
    h1, did1 = _prepare_p1(a, at="2026-12-31T12:00:00Z", key="fingerprint-a")
    h2, did2 = _prepare_p1(b, at="2026-12-31T12:00:01Z", key="fingerprint-b")
    configure_host(monkeypatch, a)
    assert research_git.persist_prepared(h1, did1)
    winner = clone(remote, "winner")
    notification = {"record_type":"notification", "event_key":"fingerprint-a", "recipient_key":f"hmac-sha256:{HASH}",
                    "contract_type":"PERPETUAL", "sent_at":T1, "delivery_status":"SENT",
                    "event_state":"ACTIVE", "event_group":"BTC|A", "fingerprint":"f1",
                    "direction":"LONG", "invalidation_level":90.0}
    commit_and_push(winner, "data/notifications.jsonl", json.dumps(notification) + "\n")
    configure_host(monkeypatch, b)
    assert not research_git.persist_prepared(h2, did2)
    assert h2.delivery_status(did2) == "REJECT"
    # Same recipient and contract, a different symbol; fixture remains stale.
    from hashlib import sha256
    base = sha256(b"PERPETUAL|eth-other").hexdigest()
    did3 = h2.prepare_delivery(HASH, "ETH", "LONG", "P1_ENTRY", base, prepared_at="2026-12-31T12:00:02Z",
        clock_id=None, intent={"event_key_sha256":base,"generation":0,"contract_type":"PERPETUAL","decision_id":"a"*32,
        "message_sha256":"b"*64,"action":"P1_ENTRY","quote_event_ms":1798859045000,"entry_reference":100.0})
    assert research_git.persist_prepared(h2, did3)


def test_p1_different_did_race_after_authoritative_check_rejects_unsent_loser(remote, monkeypatch):
    from pytest import MonkeyPatch
    from screener.merge_state import merge_state
    a = clone(remote, "runner_a")
    b = clone(remote, "runner_b")
    h1, did1 = _prepare_p1(a, at="2026-12-31T12:00:00Z", key="fingerprint-a")
    h2, did2 = _prepare_p1(b, at="2026-12-31T12:00:01Z", key="fingerprint-b")
    assert did1 != did2
    real_git = research_git._git
    fired = False

    def race(*args, **kwargs):
        nonlocal fired
        if args[0] == a and args[1] == "push" and not fired:
            fired = True
            with MonkeyPatch.context() as mp:
                configure_host(mp, b)
                assert research_git.persist_prepared(h2, did2)
        return real_git(*args, **kwargs)

    configure_host(monkeypatch, a)
    monkeypatch.setattr(research_git, "_git", race)
    assert not research_git.persist_prepared(h1, did1)
    assert fired
    assert h1.delivery_status(did1) == "REJECT"
    audit = clone(remote, "audit")
    merge_state(a / "data", audit / "data", isolate_analytics=True)
    h = ResearchHistory(audit / "data")
    assert h.delivery_status(did1) == "REJECT"
    assert h.delivery_status(did2) == "PREPARED"


def test_corrupt_remote_pair_lifecycle_fails_closed_without_false_reject(remote, monkeypatch):
    a = clone(remote, "runner_a")
    b = clone(remote, "runner_b")
    h1, did1 = _prepare_p1(a, at="2026-12-31T12:00:00Z", key="fingerprint-a")
    h2, did2 = _prepare_p1(b, at="2026-12-31T12:00:01Z", key="fingerprint-b")
    configure_host(monkeypatch, a)
    assert research_git.persist_prepared(h1, did1)
    winner = clone(remote, "winner")
    commit_and_push(winner, "data/notifications.jsonl", "{broken\n")
    configure_host(monkeypatch, b)
    assert not research_git.persist_prepared(h2, did2)
    assert h2.delivery_status(did2) == "PREPARED"
