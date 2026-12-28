#!/usr/bin/env bash
# Run only against an ephemeral local bare repository.
set -euo pipefail
cd "$(dirname "$0")/.."
d=$(mktemp -d)
trap 'rm -rf "$d"' EXIT
sed -n '/- name: Persist scanner state on the current branch/,$p' .github/workflows/screener.yml |
  sed '1,/^        run: |/d;s/^          //;s/${{ inputs.dry_run }}/false/g' > "$d/run"
bash -n "$d/run"
cp -r screener .gitignore "$d/"
cd "$d"
unset GIT_DIR GIT_WORK_TREE GIT_INDEX_FILE
mkdir data
touch data/{market_rows,snapshots,notifications}.jsonl
git init -q -b main
git add data screener .gitignore
git -c user.email=t@example.org -c user.name=test commit -qm base
git clone -q --bare . remote.git
git remote add origin "$d/remote.git"
printf '#!/bin/sh\nrm hooks/pre-receive\nexit 1\n' > remote.git/hooks/pre-receive
chmod +x remote.git/hooks/pre-receive
mkdir data/candidate_observations
day=$(date -u +%F)
echo "{\"record_type\":\"candidate_observation\",\"contract_type\":\"PERPETUAL\",\"fetched_at\":\"${day}T00:00:00Z\",\"symbols\":[]}" >data/candidate_observations/$day.jsonl
echo '{' > data/candidate_observations/2000-09-10.jsonl
GITHUB_EVENT_NAME=schedule GITHUB_REF=refs/heads/main bash run >log 2>&1 || { tail log; exit 1; }
grep 'attempt 2/5' log
test "$(git --git-dir=remote.git ls-tree -r --name-only HEAD data/analytics_conflicts | wc -l)" -eq 1
git --git-dir=remote.git show "HEAD:data/candidate_observations/$day.jsonl" | grep PERPETUAL
echo 'Git retry PASS'
