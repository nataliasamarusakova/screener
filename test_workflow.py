from pathlib import Path

import pytest


def test_workflow_persists_jsonl_on_current_branch_without_state_branch():
    workflow = (Path(__file__).resolve().parent / ".github/workflows/screener.yml").read_text()
    assert "Persist scanner state on the current branch" in workflow
    assert 'git push origin "HEAD:${GITHUB_REF}"' in workflow
    assert "refs/heads/screener-state" not in workflow
    assert "Restore persistent analysis history" not in workflow
    assert "DATA_DIR: data" in workflow
    assert "actions/checkout@v4" in workflow
    assert "fetch-depth: 1" in workflow
    assert "fetch-tags: false" in workflow
    assert "sqlite" not in workflow.lower()


def test_data_jsonl_is_not_ignored():
    gitignore = (Path(__file__).resolve().parent / ".gitignore").read_text()
    assert "data/*.jsonl" not in gitignore


def test_workflow_verifies_exact_runtime_dependencies_and_stealth_browser_api():
    workflow = (Path(__file__).resolve().parent / ".github/workflows/screener.yml").read_text()
    assert "Verify pinned runtime dependencies" in workflow
    assert '"playwright-stealth": "2.0.3"' in workflow
    assert '"playwright": "1.66.1"' in workflow
    assert 'browser.version != "161.0.8219.4"' in workflow
    assert 'page.evaluate("navigator.language")' in workflow
    assert "from playwright_stealth import Stealth" in workflow
    assert "Stealth().apply_stealth_sync(context)" in workflow
    assert workflow.index("Stealth().apply_stealth_sync(context)") < workflow.index("page = context.new_page()")
    assert 'page.evaluate("navigator.webdriver")' in workflow


def test_workflow_caches_playwright_browser_and_pinned_wireproxy():
    workflow = (Path(__file__).resolve().parent / ".github/workflows/screener.yml").read_text()
    assert "uses: actions/cache@v4" in workflow
    assert "~/.cache/ms-playwright" in workflow
    assert "~/.cache/wireproxy" in workflow
    assert "hashFiles('requirements.txt')" in workflow
    assert "if: steps.cache-runtime.outputs.cache-hit != 'true'" in workflow
    assert "if: steps.cache-runtime.outputs.cache-hit == 'true'" in workflow
    assert workflow.count("python -m playwright install chromium") == 1
    assert "https://fapi.binance.com/fapi/v1/ping" in workflow
    assert "https://ipinfo.io/json" not in workflow
    assert "OUTPUT_DIR" not in workflow
    assert "analysis.json" not in workflow



def test_workflow_queues_pending_runs_and_does_not_commit_per_run_journal():
    root = Path(__file__).resolve().parent
    workflow = (root / ".github/workflows/screener.yml").read_text()
    gitignore = (root / ".gitignore").read_text()
    assert "queue: single" in workflow
    assert "cancel-in-progress: false" in workflow
    assert "git add data/state_schema.json data/snapshots.jsonl data/market_rows.jsonl data/notifications.jsonl" in workflow
    assert 'if [[ -f data/poll_state.json ]]; then' in workflow
    assert 'git add data/poll_state.json' in workflow
    journal_set = 'for journal in signal_evaluations signal_outcomes analytics_conflicts decision_attempts research_history research_delivery; do'
    assert journal_set in workflow.split("backup_state() {", 1)[1].split('backup_state "$state_backup"', 1)[0]
    assert journal_set in workflow.split('python -m screener.merge_state --source', 1)[1]
    assert 'git add "data/$journal/"' in workflow
    assert 'git add -A data/candidate_observations/' in workflow
    assert 'git add -A data/pre_send_rejections/' in workflow
    assert 'data/pre_send_rejections' in workflow
    assert 'cp -a "data/$journal/." "$state_backup/$journal/"' in workflow
    assert workflow.index('backup_state "$next_backup"') < workflow.index('rm -rf "$previous_backup"')
    assert 'copy_candidate_observations_hourly "data/candidate_observations" "$state_backup/candidate_observations"' in workflow
    assert 'for journal in "$source_dir"/[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]-[0-9][0-9].jsonl' in workflow
    assert 'cp -a "data/candidate_observations/."' not in workflow
    assert "git add data/state_schema.json data/snapshots.jsonl data/market_rows.jsonl data/notifications.jsonl data/runs.jsonl" not in workflow
    assert "cp -a data/state_schema.json data/snapshots.jsonl data/market_rows.jsonl data/notifications.jsonl" in workflow
    assert "git rm --cached -f data/runs.jsonl" not in workflow
    assert "data/runs.jsonl" in gitignore
    assert "python -m screener.merge_state --source" in workflow
    assert "for attempt in 1 2 3 4 5" in workflow
    assert 'git fetch --depth=1 --no-tags origin "$GITHUB_REF"' in workflow
    assert 'git reset --hard FETCH_HEAD' in workflow
    assert 'if: always()' in workflow
    assert 'if: always() && !cancelled()' not in workflow
    assert 'timeout-minutes: 15' in workflow
    assert 'timeout-minutes: 25' in workflow
    assert 'COINALYZE_TIMEOUT_MS: "45000"' in workflow
    assert 'COINALYZE_PAGE_ATTEMPTS: "3"' in workflow
    assert 'COINALYZE_RETRY_BACKOFF_SEC: "3"' in workflow



def test_runtime_requirements_are_exactly_pinned_in_one_file():
    root = Path(__file__).resolve().parent
    requirements = (root / "requirements.txt").read_text().splitlines()
    assert requirements == [
        "beautifulsoup4==4.15.0",
        "lxml==6.1.3",
        "playwright==1.66.1",
        "playwright-stealth==2.0.3",
        "requests==2.34.2",
        "pytest==8.4.2",
    ]
    assert not (root / "requirements-dev.txt").exists()
    assert not (root / "constraints.txt").exists()



def test_workflow_prunes_after_remote_and_runner_state_are_merged():
    workflow = (Path(__file__).resolve().parent / ".github/workflows/screener.yml").read_text()
    merge_at = workflow.index("python -m screener.merge_state --source")
    prune_at = workflow.index('Store(Path("data"), create_files=False).prune', merge_at)
    stage_at = workflow.index("git add data/state_schema.json", merge_at)
    assert merge_at < prune_at < stage_at



def test_workflow_runs_regressions_before_scanning_and_skips_persistence_if_tests_fail():
    workflow = (Path(__file__).resolve().parent / ".github/workflows/screener.yml").read_text()
    tests_at = workflow.index("- name: Run full regression suite")
    scan_at = workflow.index("python -m screener\n", tests_at)
    persist_at = workflow.index("- name: Persist scanner state on the current branch")
    assert tests_at < scan_at < persist_at
    assert "if: always() && steps.tests.outcome == 'success'" in workflow[persist_at:]

def test_persist_step_python_heredoc_terminator_is_at_shell_column_zero():
    workflow = (Path(__file__).resolve().parent / ".github/workflows/screener.yml").read_text()
    persist = workflow.split("- name: Persist scanner state on the current branch", 1)[1]
    lines = persist.splitlines()
    command_index = next(i for i, line in enumerate(lines) if line.strip() == "python - <<'PY'")
    command_indent = len(lines[command_index]) - len(lines[command_index].lstrip(" "))
    terminator_index = next(i for i in range(command_index + 1, len(lines)) if lines[i].strip() == "PY")
    terminator_indent = len(lines[terminator_index]) - len(lines[terminator_index].lstrip(" "))
    assert terminator_indent == command_indent


def test_workflow_passes_side_specific_shadow_fee_assumptions_from_repository_variables():
    workflow = (Path(__file__).resolve().parent / ".github/workflows/screener.yml").read_text()
    assert "TRADING_FEE_BPS_PER_SIDE" not in workflow
    assert "MAKER_FEE_BPS: ${{ vars.MAKER_FEE_BPS || '2' }}" in workflow
    assert "TAKER_FEE_BPS: ${{ vars.TAKER_FEE_BPS || '5' }}" in workflow
    assert "SHADOW_ENTRY_EXECUTION_TYPE: ${{ vars.SHADOW_ENTRY_EXECUTION_TYPE || 'TAKER' }}" in workflow
    assert "SHADOW_EXIT_EXECUTION_TYPE: ${{ vars.SHADOW_EXIT_EXECUTION_TYPE || 'TAKER' }}" in workflow
    assert "SHADOW_NOTIONAL_USD: ${{ vars.SHADOW_NOTIONAL_USD || '1000' }}" in workflow


def test_workflow_persists_and_prunes_universe_candles_1h_archive():
    workflow = (Path(__file__).resolve().parent / ".github/workflows/screener.yml").read_text()
    assert 'data/universe_candles_1h' in workflow
    assert 'universe_candles_retention_days=90' in workflow
    assert 'git add "data/universe_candles_1h/"' in workflow


def test_clean_start_release_contract_is_not_part_of_recurring_pytest():
    """One-shot archive assertions belong to release validation, not every cron run."""
    import ast
    source = ast.parse(Path(__file__).read_text())
    names = {node.name for node in source.body if isinstance(node, ast.FunctionDef)}
    assert not any("clean_start_package" in name or "idempotent_clean_start" in name for name in names)


def test_only_current_state_schema_can_be_persisted_without_destructive_reset():
    workflow = (Path(__file__).resolve().parent / ".github/workflows/screener.yml").read_text()
    assert ".clean_start_pending" not in workflow
    assert "rm -rf data" not in workflow
    assert "if [[ ! -f data/state_schema.json ]]" in workflow
    assert "git add data/state_schema.json" in workflow
    assert 'python -m screener.merge_state --source "$state_backup" --target data' in workflow


def test_candidate_observation_deletions_are_staged(tmp_path):
    """Exercise Git's index semantics: -A stages tracked-file deletion."""
    import subprocess
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.email", "test@example.invalid"], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "Test"], check=True)
    journal_dir = repo / "data/candidate_observations"
    journal_dir.mkdir(parents=True)
    journal = journal_dir / "2026-12-19.jsonl"
    journal.write_text("{}\n")
    subprocess.run(["git", "-C", str(repo), "add", "data/candidate_observations"], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-qm", "seed"], check=True)
    journal.unlink()
    subprocess.run(["git", "-C", str(repo), "add", "-A", "data/candidate_observations/"], check=True)
    staged = subprocess.check_output(["git", "-C", str(repo), "diff", "--cached", "--name-status"], text=True)
    assert "D\tdata/candidate_observations/2026-12-19.jsonl" in staged


def test_universe_archive_runs_after_notification_collection():
    source = (Path(__file__).resolve().parent / "screener/service.py").read_text()
    collect_at = source.index("notifications = _collect_notifications(")
    archive_at = source.index("_archive_universe_candles_1h(", collect_at)
    assert collect_at < archive_at
    assert "except BinanceScanAbortError as exc:" in source[archive_at:archive_at + 1000]


def test_coinalyze_ci_uses_headed_chromium_under_xvfb_and_checks_headless_markers():
    workflow = (Path(__file__).resolve().parent / ".github/workflows/screener.yml").read_text()
    assert "sudo apt-get install -y xvfb" in workflow
    verify = workflow.split("- name: Verify Playwright Chromium launch", 1)[1].split("- name:", 1)[0]
    assert "xvfb-run -a python" in verify
    assert "launch(headless=False" in verify
    assert '"HeadlessChrome" in str(value)' in verify
    assert "navigator.userAgentData.brands" in verify
    assert 'COINALYZE_HEADLESS: "false"' in workflow
    live = workflow.split("- name: Analyse Coinalyze table and notify Telegram", 1)[1].split("- name:", 1)[0]
    assert "xvfb-run -a python -m screener" in live


def test_coinalyze_headless_environment_default_remains_true():
    source = (Path(__file__).resolve().parent / "screener/config.py").read_text()
    assert '_bool_env("COINALYZE_HEADLESS", True)' in source


def test_pre_send_rejection_journal_is_backed_up_before_remote_hard_reset():
    workflow = (Path(__file__).resolve().parent / ".github/workflows/screener.yml").read_text()
    backup = workflow.index(
        'cp -a data/pre_send_rejections/. "$state_backup/pre_send_rejections/"'
    )
    reset = workflow.index("git reset --hard FETCH_HEAD")
    assert backup < reset
    assert 'mkdir -p "$state_backup/pre_send_rejections"' in workflow[:reset]
    assert 'git add -A data/pre_send_rejections/' in workflow

def test_workflow_fresh_branch_checkout_contract_and_research_durability():
    root = Path(__file__).resolve().parent
    workflow = (root / ".github/workflows/screener.yml").read_text()
    assert "ref: ${{ github.ref }}" in workflow
    assert "if: github.ref_type == 'branch'" in workflow
    assert "run: bash scripts/check_checkout_revision.sh" in workflow
    assert workflow.index("Verify queued workflow and state contract") < workflow.index("Validate state schema before scanning") < workflow.index("Run full regression suite")
    assert 'git diff --quiet "$SCREENER_SCAN_SOURCE_SHA" FETCH_HEAD -- .github/workflows/screener.yml screener scripts requirements.txt VERSION' in workflow
    assert 'RESEARCH_GIT_DURABILITY: "true"' in workflow
    assert "SCREENER_RESEARCH_ENABLED:" in workflow
    assert "SCREENER_RESEARCH_TELEGRAM_ENABLED:" in workflow
    assert "SCREENER_RESEARCH_NATIVE_ENABLED:" in workflow
    assert "SCREENER_P1_CONTROL_TELEGRAM_ENABLED:" in workflow
    assert 'SCREENER_STATE_BACKUP=%s' in workflow
    artifact = workflow.split("- name: Preserve failed persistence state", 1)[1]
    assert "steps.persist_state.outcome == 'failure'" in artifact
    assert 'path: ${{ env.SCREENER_STATE_BACKUP }}' in artifact
    assert 'retention-days: 7' in artifact
    assert '\n          fi\n' in workflow

def test_wireproxy_config_failure_redacts_raw_tool_output_and_removes_secret_files(tmp_path):
    import base64
    import os
    import subprocess
    import shutil

    workflow = (Path(__file__).resolve().parent / ".github/workflows/screener.yml").read_text()
    def step(name):
        block = workflow.split("      - name: " + name + "\n", 1)[1]
        block = block.split("\n      - name: ", 1)[0].split("        run: |\n", 1)[1]
        return "\n".join(line[10:] for line in block.splitlines() if line.startswith("          ")) + "\n"

    fake = tmp_path / ".local/bin/wireproxy"
    fake.parent.mkdir(parents=True)
    fake.write_text("#!/bin/sh\necho SYNTHETIC_REDACTION_CANARY >&2\nexit 1\n")
    fake.chmod(0o755)
    key = base64.b64encode(b"a" * 32).decode()
    env_file = tmp_path / "github_env"
    env = dict(os.environ, HOME=str(tmp_path), GITHUB_ENV=str(env_file),
               WIREGUARD_CONF=f"[Interface]\nPrivateKey = {key}\n[Peer]\nPublicKey = {key}")
    env.pop("VPN_DIR", None)
    started = subprocess.run(["bash", "-c", step("Start Binance-only WireGuard proxy")], env=env, capture_output=True, text=True)
    vpn_dir = Path(env_file.read_text().split("=", 1)[1].strip())
    try:
        assert started.returncode == 1
        assert "configuration check failed" in started.stdout
        assert "SYNTHETIC_REDACTION_CANARY" not in started.stdout + started.stderr
        assert key not in started.stdout + started.stderr
        assert (vpn_dir / "wg.conf").exists() and not (vpn_dir / "wireproxy.pid").exists()
        stopped = subprocess.run(["bash", "-c", step("Stop Binance-only WireProxy")], env=dict(env, VPN_DIR=str(vpn_dir)), capture_output=True, text=True)
        assert stopped.returncode == 0
        assert not vpn_dir.exists()
    finally:
        shutil.rmtree(vpn_dir, ignore_errors=True)
