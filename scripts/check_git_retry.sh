#!/usr/bin/env bash
# Execute the actual persistence step against an ephemeral local bare repository.
# Never contact GitHub or Telegram, and never modify the caller's repository.
set -euo pipefail
cd "$(dirname "$0")/.."
project="$PWD"
d=$(mktemp -d)
trap 'rm -rf "$d"' EXIT
mkdir "$d/runner" "$d/temp"
awk '
  /- name: Persist scanner state on the current branch/ { inside=1; next }
  inside && /^      - name: / { exit }
  inside && /^        run: \|/ { body=1; next }
  inside && body { sub(/^          /,""); print }
' .github/workflows/screener.yml | sed 's/${{ inputs.dry_run }}/false/g' > "$d/run"
bash -n "$d/run"
# Source and fixed contract must be identical across local resets and remote updates.
cp -r screener scripts .github requirements.txt VERSION .gitignore "$d/runner/"
cd "$d/runner"
unset GIT_DIR GIT_WORK_TREE GIT_INDEX_FILE
export PYTHONPATH="${PYTHONPATH:-}:$PWD"
mkdir data
python - <<'PY'
from pathlib import Path
from screener.state_schema import ensure_state_schema
ensure_state_schema(Path("data"), create=True)
for path in ("market_rows", "snapshots", "notifications"):
    Path(f"data/{path}.jsonl").touch()
PY
git init -q -b main
git add data screener scripts .github requirements.txt VERSION .gitignore
git -c user.email=t@example.org -c user.name=test commit -qm base
git clone -q --bare . "$d/remote.git"
git remote add origin "file://$d/remote.git"
sha="$(git rev-parse HEAD)"

# Reserve a source clock + PREPARED on the remote, then stage completion
# only locally, as the real scanner would. Later persistence must merge both.
GITHUB_ACTIONS=true RESEARCH_GIT_DURABILITY=true GITHUB_REF=refs/heads/main SCREENER_SCAN_SOURCE_SHA="$sha" python - <<'PY'
from datetime import datetime, timezone
from pathlib import Path
from screener.history import ResearchHistory
from screener.research_git import persist_prepared
from screener.storage import Store
now = datetime.now(timezone.utc)
data = Path("data")
h = ResearchHistory(data)
clock = h.record_clock("PERPETUAL", now, now, [{"symbol":"BTC", "price":100.0}])
for stage in ("p1","research","research_context"):
    h.record_decisions(clock, [{"symbol":"BTC","test":True}], decided_at=now, stage=stage)
did = h.prepare_delivery("a"*64,"BTC","LONG","EARLY","test",prepared_at=now,clock_id=clock)
assert persist_prepared(h,did)
assert h.finish_delivery(did,"SENT",completed_at=now)
Store(data,create_files=False).record_candidate_observation({
    "fetched_at": now.isoformat(), "contract_type":"PERPETUAL",
    "row_count":0, "symbols":[]
})
Path("../identity").write_text(did)
PY
# First regular state push is definitively rejected; second must succeed
# after obtaining the remote PREPARED and re-merging the local SENT record.
printf '#!/bin/sh\nrm hooks/pre-receive\nexit 1\n' > "$d/remote.git/hooks/pre-receive"
chmod +x "$d/remote.git/hooks/pre-receive"
GITHUB_EVENT_NAME=repository_dispatch GITHUB_REF=refs/heads/main SCREENER_SCAN_SOURCE_SHA="$sha" RUNNER_TEMP="$d/temp" GITHUB_ENV="$d/env" bash "$d/run" >"$d/log" 2>&1 || { tail -100 "$d/log"; exit 1; }
grep 'attempt 2/5' "$d/log"
git clone -q --depth=1 --branch main "file://$d/remote.git" "$d/audit"
(
cd "$d/audit"
PYTHONPATH="$project:${PYTHONPATH:-}" python - <<'PY'
from pathlib import Path
from screener.history import ResearchHistory
from screener.storage import Store
h = ResearchHistory(Path("data"))
did = Path("../identity").read_text()
assert h.delivery_status(did) == "SENT"
claim = next(r for r in h.iter_deliveries() if r["status"] == "PREPARED")
assert next(h.iter_clocks())["clock_id"] == claim["clock_id"]
assert {r["stage"] for r in h.iter_decisions(clock_id=claim["clock_id"])} == {"p1","research","research_context"}
assert len(list(Path("data/candidate_observations").glob("*.jsonl"))) == 1
assert len(list(h.iter_deliveries())) == 2
PY
)
echo 'Git retry and complete remote research-state persistence PASS (local file:// only)'
