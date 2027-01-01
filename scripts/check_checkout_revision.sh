#!/usr/bin/env bash
# A queued repository_dispatch must use fresh branch state, but an older workflow
# must not run a newer incompatible workflow/state contract. Only small source
# blobs are checked; never fetch the entire historical state commit just for this.
set -euo pipefail

if [[ "${GITHUB_REF:-}" != refs/heads/* ]]; then
    echo "::error::Screener requires a branch ref"
    exit 1
fi
workflow_sha="${GITHUB_WORKFLOW_SHA:-}"
if [[ ! "$workflow_sha" =~ ^[0-9a-f]{40}$ ]]; then
    echo "::error::Cannot verify workflow revision"
    exit 1
fi
scan_sha="$(git rev-parse --verify HEAD)"
if [[ ! "$scan_sha" =~ ^[0-9a-f]{40}$ ]]; then
    echo "::error::Cannot verify checked-out revision"
    exit 1
fi

for path in .github/workflows/screener.yml requirements.txt screener/state_schema.py VERSION; do
    actual="$(git rev-parse --verify "HEAD:$path")"
    if git cat-file -e "$workflow_sha^{commit}" 2>/dev/null; then
        expected="$(git rev-parse --verify "$workflow_sha:$path")"
    else
        # The checked-out branch tip may no longer be the triggering commit.
        # GitHub's contents endpoint returns the object's blob SHA without
        # materializing the old data tree. GH_TOKEN exists only in this step.
        if [[ -z "${GITHUB_REPOSITORY:-}" || -z "${GH_TOKEN:-}" ]]; then
            echo "::error::Unable to verify the workflow contract"
            exit 1
        fi
        if ! expected="$(gh api --method GET \
            "repos/${GITHUB_REPOSITORY}/contents/${path}?ref=${workflow_sha}" \
            --jq .sha 2>/dev/null)"; then
            echo "::error::Unable to verify the workflow contract against GitHub"
            exit 1
        fi
    fi
    if [[ ! "$expected" =~ ^[0-9a-f]{40}$ || "$expected" != "$actual" ]]; then
        echo "::error::Workflow, dependencies, version or state schema changed while this run was queued; start a fresh dispatch"
        exit 1
    fi
done

printf 'SCREENER_SCAN_SOURCE_SHA=%s\n' "$scan_sha" >> "${GITHUB_ENV:?Missing GITHUB_ENV}"
echo "Latest branch checkout matches the queued workflow contract"
