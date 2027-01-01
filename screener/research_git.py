"""Remote PREPARED reservation for an ephemeral GitHub-hosted scanner.

Research PREPARED and exact UTC-hour evidence, or sealed P1 intent, are committed. A temporary Git index
is used; the scanner's working tree/index and all other state remain untouched.
A normal fast-forward push and exact remote-tip check are required before the
caller may send. Any failure/ambiguity means no POST and no blind retry.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import subprocess
import tempfile
import uuid
from pathlib import Path
from typing import TYPE_CHECKING

from .state_schema import SCHEMA, SCHEMA_FILE

if TYPE_CHECKING:
    from .history import ResearchHistory

LOG = logging.getLogger(__name__)
_SHA1 = re.compile(r"^[0-9a-f]{40}$")
_DID = re.compile(r"^[0-9a-f]{64}$")
_GIT_TIMEOUT = 15
_MAX_SHARD_BYTES = 80 * 1024 * 1024
_MAX_PAIR_SCAN_BYTES = 128 * 1024 * 1024
_DELIVERY_PATH = re.compile(r'^data/research_delivery/[0-9a-f]{2}\.jsonl$')
_REQUIRED_EVIDENCE_STAGES = {"p1", "research", "research_context"}
_RESEARCH_STATES = frozenset({"WATCH", "EARLY", "CONFIRMED"})
_P1_STATES = frozenset({"P1_ENTRY", "P1_REVERSAL", "P1_CANCEL"})
_CONTRACT_PATHS = (".github/workflows/screener.yml", "screener", "scripts", "requirements.txt", "VERSION")


def _git(
    repo: Path,
    *args: str,
    data: bytes | None = None,
    index: Path | None = None,
) -> bytes:
    # Do not log stdout/stderr (Git errors can contain credential-bearing URLs).
    env = os.environ.copy()
    if index is not None:
        env["GIT_INDEX_FILE"] = str(index)
    proc = subprocess.run(
        ["git", *args],
        cwd=repo,
        env=env,
        input=data,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
        timeout=_GIT_TIMEOUT,
    )
    return proc.stdout


def _sha(data: bytes) -> str:
    value = data.decode("ascii").strip()
    if not _SHA1.fullmatch(value):
        raise ValueError("Invalid Git object identifier")
    return value


def _tree_entries(data: bytes) -> list[tuple[bytes, bytes, int, str]]:
    result = []
    for item in data.split(b"\0"):
        if not item:
            continue
        metadata, raw_path = item.split(b"\t", 1)
        mode, kind, oid, size = metadata.split()
        if kind != b"blob" or not size.isdigit() or not _SHA1.fullmatch(oid.decode("ascii")):
            raise ValueError("Unexpected Git tree entry in state")
        result.append((mode, oid, int(size), raw_path.decode("utf-8")))
    return result


def _read_blob(repo: Path, commit: str, path: str, max_bytes: int) -> bytes | None:
    entries = _tree_entries(_git(repo, "ls-tree", "-r", "-l", "-z", commit, "--", path))
    if not entries:
        return None
    if len(entries) != 1:
        raise ValueError("Ambiguous remote state entry")
    mode, oid, size, found = entries[0]
    if found != path or mode != b"100644" or size > max_bytes:
        raise ValueError("Invalid remote state blob type or size")
    content = _git(repo, "cat-file", "blob", oid.decode("ascii"))
    if len(content) != size:
        raise ValueError("Remote state blob size mismatch")
    return content



def _remote_p1_pair_block(repo: Path, checkout_sha: str, commit: str, claim: dict, folder: Path) -> str | None:
    """Check all authoritative delivery shards and lifecycle markers at one tip.

    The stale worktree and local-only terminal events cannot authorize a POST.
    Read all 256 possible shards in a bounded batch, using the same lifecycle
    base hash and recipient identity as the service. Unknown/corrupt state
    raises rather than silently dropping a potentially sent event.
    """
    from .history import read_delivery_shard
    from .storage import Store

    entries = []
    for mode, oid, size, path in _tree_entries(_git(repo, "ls-tree", "-r", "-l", "-z", commit, "--", "data/research_delivery")):
        if path == "data/research_delivery/.gitkeep" and mode == b"100644" and size == 0:
            continue
        if mode != b"100644" or not _DELIVERY_PATH.fullmatch(path) or not 0 <= size <= _MAX_SHARD_BYTES:
            raise ValueError("Invalid authoritative P1 delivery shard")
        entries.append((oid, size, path))
    if len(entries) > 256 or sum(size for _, size, _ in entries) > _MAX_PAIR_SCAN_BYTES:
        raise ValueError("Authoritative P1 delivery scan exceeds safety budget")
    blob_batch = _git(repo, "cat-file", "--batch", data=b"".join(oid + b"\n" for oid, _, _ in entries)) if entries else b""
    pos = 0
    relevant = {}
    terminals = {}
    for oid, expected_size, path in entries:
        end = blob_batch.find(b"\n", pos)
        if end < 0:
            raise ValueError("Incomplete authoritative delivery blob batch")
        header = blob_batch[pos:end].split()
        if header != [oid, b"blob", str(expected_size).encode("ascii")]:
            raise ValueError("Unexpected authoritative delivery blob")
        pos = end + 1
        finish = pos + expected_size
        if blob_batch[finish:finish + 1] != b"\n":
            raise ValueError("Invalid authoritative delivery blob length")
        shard = folder / Path(path).name
        shard.write_bytes(blob_batch[pos:finish])
        pos = finish + 1
        for row in read_delivery_shard(shard):
            did = row["delivery_id"]
            if row["status"] == "PREPARED":
                intent = row.get("intent") or {}
                if (did != claim["delivery_id"] and row["state"] in _P1_STATES
                        and row["recipient_hash"] == claim["recipient_hash"]
                        and row["symbol"] == claim["symbol"]
                        and intent.get("contract_type") == claim["intent"]["contract_type"]):
                    relevant[did] = intent["event_key_sha256"]
            elif did in relevant:
                terminals[did] = row["status"]
    if pos != len(blob_batch):
        raise ValueError("Trailing bytes in authoritative delivery blob batch")
    unresolved = {base for did, base in relevant.items() if terminals.get(did) != "REJECT"}
    if not unresolved and checkout_sha == commit:
        return None

    # Include the authoritative/current-checkout lifecycle in the aggregate
    # read budget, not only the delivery shard batch.
    remaining = _MAX_PAIR_SCAN_BYTES - sum(size for _, size, _ in entries)
    raw = _read_blob(repo, commit, "data/notifications.jsonl", min(_MAX_SHARD_BYTES, remaining))
    remaining -= len(raw or b"")
    def parse_lifecycle(content, name):
        if content is None:
            return []
        path = folder / name
        path.write_bytes(content)
        records = Store._read_jsonl_strict(path)
        if any(not Store._is_current_notification_record(row) for row in records):
            raise ValueError("Invalid authoritative P1 notification lifecycle")
        return records

    lifecycle = parse_lifecycle(raw, "notifications.jsonl")
    contract = claim["intent"]["contract_type"]
    digest = claim["recipient_hash"]
    recipients = {digest, f"hmac-sha256:{digest}"}
    def for_recipient_contract(row):
        return row.get("recipient_key") in recipients and str(row.get("contract_type") or "").upper() == contract

    def lifecycle_bases(row):
        keys = [row["event_key"]]
        if row.get("event_state") == "CANCELLED":
            related = row.get("related_event_keys") or []
            if not isinstance(related, list) or any(not isinstance(key, str) or not key for key in related):
                raise ValueError("Invalid authoritative P1 cancellation lifecycle")
            keys.extend(f"CANCEL|{key}" for key in related)
        return {hashlib.sha256(f"{contract}|{key}".encode()).hexdigest() for key in keys if key}

    resolved = set()
    for row in lifecycle:
        if for_recipient_contract(row) and row.get("delivery_status") in {"SENT", "UNKNOWN"}:
            resolved.update(lifecycle_bases(row))
    if unresolved - resolved:
        return "P1_REMOTE_PREVIOUS_UNRESOLVED"

    if checkout_sha != commit:
        # Even a resolved ACTIVE/REVERSED/CANCELLED event can invalidate a
        # stale candidate. Compare exact pair lifecycle on the source
        # checkout vs the remote tip. Other pairs do not block this one.
        source = _read_blob(repo, checkout_sha, "data/notifications.jsonl", min(_MAX_SHARD_BYTES, remaining))
        if raw != source:
            source_lifecycle = parse_lifecycle(source, "source_notifications.jsonl")
            bases = set(relevant.values()) | {claim["intent"]["event_key_sha256"]}
            def pair_rows(rows):
                selected = []
                for row in rows:
                    if not for_recipient_contract(row):
                        continue
                    group = str(row.get("event_group") or "").upper().split("|")
                    symbol = group[1] if group[0] == "REVERSAL" and len(group) > 1 else group[0]
                    if symbol == claim["symbol"] or bool(lifecycle_bases(row) & bases):
                        selected.append(json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False))
                return sorted(selected)
            if pair_rows(lifecycle) != pair_rows(source_lifecycle):
                return "P1_REMOTE_LIFECYCLE_CHANGED"
    return None


def _schema_blob(repo: Path, commit: str, data_dir: Path) -> bytes | None:
    """Return local schema bytes only when a genuinely fresh branch needs a marker."""
    marker = data_dir / SCHEMA_FILE
    if marker.is_symlink() or not marker.is_file():
        raise ValueError("Local research state marker missing or invalid")
    local = marker.read_bytes()
    if len(local) > 16384 or json.loads(local) != SCHEMA:
        raise ValueError("Local research state schema incompatible")
    remote = _read_blob(repo, commit, f"data/{SCHEMA_FILE}", 16384)
    if remote is not None:
        if json.loads(remote) != SCHEMA:
            raise ValueError("Remote research state schema incompatible")
        return None
    # The first pre-POST commit may precede the regular state-persistence step.
    # Initialize a marker only for a truly empty repository state. Never
    # silently version or migrate previously populated, unrecognized data.
    for mode, _, size, path in _tree_entries(_git(repo, "ls-tree", "-r", "-l", "-z", commit, "--", "data")):
        if mode != b"100644" or (size and Path(path).name != ".gitkeep"):
            raise ValueError("Unversioned remote data is not empty")
    return local


def _stage_blob(repo: Path, index: Path, path: str, content: bytes) -> None:
    blob = _sha(_git(repo, "hash-object", "-w", "--stdin", data=content))
    _git(repo, "update-index", "--add", "--cacheinfo", "100644", blob, path, index=index)


def _reserve(history: ResearchHistory, delivery_id: str) -> bool:
    # Imported lazily to keep the CLI usable in local/non-hosted modes.
    from .history import read_delivery_shard, merge_delivery_shard, merge_history_partition, read_history_partition

    if not _DID.fullmatch(delivery_id):
        raise ValueError("Invalid research delivery identity")
    ref = os.environ.get("GITHUB_REF", "")
    checkout_sha = os.environ.get("SCREENER_SCAN_SOURCE_SHA", "")
    if os.environ.get("GITHUB_ACTIONS") != "true" or os.environ.get("RESEARCH_GIT_DURABILITY") != "true":
        raise ValueError("Remote research durability not enabled")
    if not ref.startswith("refs/heads/") or not _SHA1.fullmatch(checkout_sha):
        raise ValueError("Research durability requires a validated branch checkout")

    data_dir = Path(history.data_dir).resolve()
    repo = data_dir.parent
    top = Path(_git(repo, "rev-parse", "--show-toplevel").decode().strip()).resolve()
    if top != repo or data_dir != top / "data":
        raise ValueError("Research durability requires the checked-out data directory")
    _git(repo, "check-ref-format", ref)
    if _sha(_git(repo, "rev-parse", "--verify", "HEAD")) != checkout_sha:
        raise ValueError("Checkout revision changed before research reservation")

    filename = delivery_id[:2] + ".jsonl"
    local_shard = history.delivery_directory / filename
    if local_shard.is_symlink() or local_shard.parent.is_symlink():
        raise ValueError("Invalid local research delivery path")
    records = read_delivery_shard(local_shard)
    claim = [r for r in records if r["delivery_id"] == delivery_id]
    if len(claim) != 1 or claim[0].get("status") != "PREPARED":
        raise ValueError("Research delivery is not a new local PREPARED record")

    # Actual research alerts always need the complete immutable source clock
    # and three decision stages. P1 uses a separate, strictly validated,
    # sealed delivery intent, never masquerading as a research market clock.
    state = claim[0].get("state")
    clock_id = claim[0].get("clock_id")
    evidence = None
    if state in _RESEARCH_STATES:
        if not isinstance(clock_id, str) or not _DID.fullmatch(clock_id):
            raise ValueError("Research PREPARED claim lacks a source clock")
        evidence = history.clock_partition_path(clock_id)
        if evidence.is_symlink() or evidence.parent.is_symlink() or evidence.stat().st_size > _MAX_SHARD_BYTES:
            raise ValueError("Invalid local research history partition")
        evidence_records = read_history_partition(evidence)
        if not any(r["record_type"] == "market_clock" and r["clock_id"] == clock_id for r in evidence_records):
            raise ValueError("Research PREPARED source clock not recorded")
        stages = {
            r["stage"] for r in evidence_records
            if r["record_type"] == "market_decisions" and r["clock_id"] == clock_id
        }
        if not _REQUIRED_EVIDENCE_STAGES.issubset(stages):
            raise ValueError("Research PREPARED source decision evidence incomplete")
    elif state in _P1_STATES:
        # read_delivery_shard has checked the seal and P1 intent schema.
        # The explicit gate here prevents unknown types from bypassing the
        # required research clock path.
        if clock_id is not None or not isinstance(claim[0].get("intent"), dict):
            raise ValueError("P1 PREPARED claim lacks a sealed P1 intent")
    else:
        raise ValueError("Unrecognized PREPARED delivery kind")

    # Shallow fetch avoids accidentally downloading full commit history. It
    # updates FETCH_HEAD, but never changes the scanner's index or files.
    _git(repo, "fetch", "--depth=1", "--no-tags", "origin", ref)
    parent = _sha(_git(repo, "rev-parse", "--verify", "FETCH_HEAD"))
    _git(repo, "diff", "--quiet", checkout_sha, parent, "--", *_CONTRACT_PATHS)
    marker = _schema_blob(repo, parent, data_dir)
    relative = f"data/research_delivery/{filename}"
    remote_content = _read_blob(repo, parent, relative, _MAX_SHARD_BYTES)

    with tempfile.TemporaryDirectory(prefix="screener-research-git-") as tmp:
        folder = Path(tmp)
        local_copy = folder / "local" / filename
        remote_copy = folder / "remote" / filename
        local_copy.parent.mkdir()
        remote_copy.parent.mkdir()
        # Commit ONLY the newly reserved PREPARED delivery record, not later terminal
        # records or unrelated local deliveries waiting for regular persistence.
        local_copy.write_text(
            json.dumps(claim[0], ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n",
            encoding="utf-8",
        )
        if remote_content is not None:
            remote_copy.write_bytes(remote_content)
            remote_records = read_delivery_shard(remote_copy)
            if any(r["delivery_id"] == delivery_id for r in remote_records):
                # Another worker has reserved (or already attempted) this
                # episode. Adopt its immutable record if the local claim was
                # never posted, then fail closed; never finish it here.
                history.adopt_remote_delivery(delivery_id, remote_copy, confirmed_unsent=True)
                return False
        if state in _P1_STATES:
            pair_folder = folder / "pair"
            pair_folder.mkdir()
            if _remote_p1_pair_block(repo, checkout_sha, parent, claim[0], pair_folder):
                # No push/POST for this claim has occurred. This is a
                # definitive prior-claim block, not an ambiguous delivery.
                history.finish_delivery(delivery_id, "REJECT", reason="P1_RETRYABLE_NOT_DELIVERED")
                LOG.warning("P1 authoritative pair state blocks this reservation; suppressing POST")
                return False
        merged = merge_delivery_shard(local_copy, remote_copy)
        if len(merged) > _MAX_SHARD_BYTES:
            raise ValueError("Research delivery shard too large")

        # Commit the validated source clock and all decision stages in the
        # same reservation. A crash after POST cannot leave a dangling
        # clock_id. Reuse an already identical authoritative partition.
        evidence_relative = None
        merged_evidence = remote_evidence_bytes = None
        if evidence is not None:
            evidence_relative = f"data/research_history/{evidence.name}"
            remote_evidence_bytes = _read_blob(repo, parent, evidence_relative, _MAX_SHARD_BYTES)
            remote_evidence = folder / "remote" / evidence.name
            if remote_evidence_bytes is not None:
                remote_evidence.write_bytes(remote_evidence_bytes)
            merged_evidence = merge_history_partition(evidence, remote_evidence)
            if len(merged_evidence) > _MAX_SHARD_BYTES:
                raise ValueError("Research evidence partition too large")

        # Temporary index must not exist before read-tree. No git reset or
        # ordinary git add/commit, which would touch the scanner's worktree.
        index = folder / "index"
        _git(repo, "read-tree", parent, index=index)
        _stage_blob(repo, index, relative, merged)
        intended_paths = {relative}
        if evidence_relative is not None and merged_evidence is not None and merged_evidence != remote_evidence_bytes:
            _stage_blob(repo, index, evidence_relative, merged_evidence)
            intended_paths.add(evidence_relative)
        if marker is not None:
            _stage_blob(repo, index, f"data/{SCHEMA_FILE}", marker)
            intended_paths.add(f"data/{SCHEMA_FILE}")
        tree = _sha(_git(repo, "write-tree", index=index))
        # A nonce makes even simultaneous byte-identical PREPARED attempts
        # create distinct commits; the second push cannot be "up to date".
        commit = _sha(
            _git(
                repo,
                "-c", "user.name=github-actions[bot]",
                "-c", "user.email=41898282+github-actions[bot]@users.noreply.github.com",
                "commit-tree", tree, "-p", parent,
                "-m", f"Reserve Screener research delivery [skip ci] {uuid.uuid4().hex}",
            )
        )
        changed = {
            p.decode("utf-8") for p in
            _git(repo, "diff-tree", "--no-commit-id", "--name-only", "-r", "-z", parent, commit).split(b"\0")
            if p
        }
        if changed != intended_paths:
            raise ValueError("Unexpected files in remote reservation commit")

        # Only a normal FF push can reserve the marker. In a race or any
        # ambiguous network outcome, do not retry/POST this episode.
        try:
            _git(repo, "push", "--porcelain", "origin", f"{commit}:{ref}")
            observed = _git(repo, "ls-remote", "--exit-code", "--refs", "origin", ref)
            if observed.decode("ascii").strip() != f"{commit}\t{ref}":
                raise ValueError("Remote reservation tip could not be confirmed")
            return True
        except (OSError, ValueError, UnicodeError, subprocess.SubprocessError):
            # A competing worker may have reserved this same DID *after*
            # our initial fetch but before our push. No POST/retry is
            # permitted. Reconcile only an authoritative same-DID claim
            # on a compatible branch, preserving other local records.
            try:
                _git(repo, "fetch", "--depth=1", "--no-tags", "origin", ref)
                winner = _sha(_git(repo, "rev-parse", "--verify", "FETCH_HEAD"))
                _git(repo, "diff", "--quiet", checkout_sha, winner, "--", *_CONTRACT_PATHS)
                _schema_blob(repo, winner, data_dir)
                winner_content = _read_blob(repo, winner, relative, _MAX_SHARD_BYTES)
                if winner_content is not None:
                    remote_copy.write_bytes(winner_content)
                    if any(r["delivery_id"] == delivery_id for r in read_delivery_shard(remote_copy)):
                        history.adopt_remote_delivery(delivery_id, remote_copy, confirmed_unsent=True)
                        return False
                if state in _P1_STATES:
                    post_race_pair = folder / "post_race_pair"
                    post_race_pair.mkdir()
                    if _remote_p1_pair_block(repo, checkout_sha, winner, claim[0], post_race_pair):
                        # Verified no same-DID claim on the current tip, and
                        # no Telegram POST performed by this worker.
                        history.finish_delivery(delivery_id, "REJECT", reason="P1_RETRYABLE_NOT_DELIVERED")
            except (OSError, ValueError, UnicodeError, subprocess.SubprocessError):
                # If unavailable, keep the local PREPARED and fail closed.
                # A subsequent conflicting merge requires manual recovery.
                pass
            LOG.warning("Research remote PREPARED reservation not confirmed; suppressing delivery")
            return False


def persist_prepared(history: ResearchHistory, delivery_id: str) -> bool:
    """True only for a newly and verifiably reserved remote record.

    A False result suppresses this delivery. The caller must not append a
    terminal event to a claim it did not send. Local PREPARED remains safe to
    merge after an ambiguous failure, and duplicate remote claims are adopted.
    """
    try:
        return _reserve(history, delivery_id)
    except (OSError, ValueError, UnicodeError, subprocess.SubprocessError, ImportError, AttributeError, KeyError, TypeError):
        LOG.warning("Research remote PREPARED reservation unavailable; suppressing delivery")
        return False
