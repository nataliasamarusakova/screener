from __future__ import annotations

import argparse
import logging

from . import VERSION
from .config import load_settings
from .service import run_scan_once


def _scan_health(result: dict) -> tuple[str, str, str, list[str]]:
    """Separate a complete market scan from successfully performed maintenance.

    Return only bounded status labels for operator output. A normal no-signal
    or unchanged poll and intentional disabled modules are not failures.
    """
    status = str(result.get("status") or "UNAVAILABLE")
    source_status = (result.get("source_health") or {}).get("status")
    if source_status is None:
        source_status = "OK" if status == "OK" else status
    maintenance = result.get("active_maintenance") or result.get("maintenance") or {}
    maintenance_status = maintenance.get("status") or (
        "PARTIAL" if maintenance.get("progress_failed") or
        maintenance.get("cancellations_checked",0) < maintenance.get("active_positions",0) else
        "OK" if maintenance else "NOT_REQUIRED")
    chart_status = ("BUDGET_EXHAUSTED" if result.get("chart_budget_incomplete") else
        "DISABLED" if result.get("p1_alert_guard") == "P1_CONTROL_DISABLED" else
        "NOT_AVAILABLE" if status != "OK" and not result.get("rows") else "WITHIN_BUDGET")
    reasons = []
    if status != "OK" or not result.get("rows"):
        reasons.append("SOURCE_SCAN_INCOMPLETE")
    if source_status not in {"OK", "RECOVERED_FLOW"}:
        reasons.append("SOURCE_DEGRADED_OR_UNAVAILABLE")
    if result.get("alert_guard") != "OK":
        reasons.append("SOURCE_CONTRACT_GUARDED")
    if maintenance_status == "PARTIAL":
        reasons.append("ACTIVE_MAINTENANCE_PARTIAL")
    if chart_status == "BUDGET_EXHAUSTED":
        reasons.append("P1_CHART_BUDGET_EXHAUSTED")
    if result.get("retryable_delivery_failures"):
        reasons.append("P1_DELIVERY_RETRYABLE")
    if result.get("telegram_status", "NOT_REPORTED") not in {
            "OK", "READY", "AVAILABLE", "DISABLED", "NOT_CONFIGURED", "NOT_REQUIRED", "NOT_REPORTED", "DRY_RUN"}:
        reasons.append("TELEGRAM_DELIVERY_DEFERRED_OR_GUARDED")
    if result.get("diagnostics_status") in {"PARTIAL", "ABORTED", "ERROR", "DEFERRED", "BINANCE_GUARD"}:
        reasons.append("POST_NOTIFICATION_DIAGNOSTICS_INCOMPLETE")
    # A rotating native archive is intentionally incomplete on some symbols.
    # Its PARTIAL label is visible, but is not itself a core scan failure.
    if result.get("native_outcomes_status") in {"BINANCE_GUARD", "ABORTED", "ERROR"}:
        reasons.append("NATIVE_OUTCOMES_INCOMPLETE")
    if result.get("manual_review_required"):
        reasons.append("P1_MANUAL_REVIEW_REQUIRED")
    if result.get("research_status", "UNAVAILABLE") not in {"AVAILABLE", "DISABLED"}:
        reasons.append("RESEARCH_INCOMPLETE")
    if any((item.get("reason") or "").startswith("P1_") or
           (item.get("delivery") or {}).get("delivery_unknown") or
           (item.get("delivery") or {}).get("permanent_failure")
           for item in result.get("notifications", [])):
        reasons.append("P1_DELIVERY_GUARDED_OR_UNKNOWN")
    if any(item.get("status") in {"PREPARE_UNCONFIRMED", "UNKNOWN", "REJECT"} for item in result.get("research_notifications", [])):
        reasons.append("RESEARCH_DELIVERY_GUARDED_OR_UNKNOWN")
    return str(source_status), str(maintenance_status), chart_status, reasons


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="screener",
        description="Analyze the saved Coinalyze Perpetual table and send Telegram observation alerts.",
    )
    parser.add_argument("--version", action="version", version=VERSION)
    parser.add_argument("--dry-run", action="store_true", help="Analyze without sending Telegram messages")
    args = parser.parse_args()

    settings = load_settings()
    logging.basicConfig(
        level=getattr(logging, settings.log_level, logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    dry_run = args.dry_run or settings.dry_run
    result = run_scan_once(settings, dry_run=dry_run)
    print(
        f"Scan: {result['status']} | rows={result['rows']} | "
        f"contract={result['contract_type']} | dry_run={dry_run} | version={VERSION}"
    )
    print(
        f"signals={len(result['results'])} | notifications={len(result['notifications'])} | "
        f"alert_guard={result['alert_guard']}"
    )
    research_notifications = result.get("research_notifications", [])
    research_sent = sum(x.get("status") == "SENT" for x in research_notifications)
    print(f"research_status={result.get('research_status', 'UNAVAILABLE')} | "
          f"research_candidates={result.get('research_candidates', 0)} | "
          f"research_notifications={len(research_notifications)} | research_sent={research_sent}")
    source, maintenance, chart, reasons = _scan_health(result)
    print(f"source_status={source} | active_maintenance={maintenance} | p1_chart_status={chart} | "
          f"p1_alert_guard={result.get('p1_alert_guard', 'UNAVAILABLE')} | "
          f"retryable_delivery_failures={bool(result.get('retryable_delivery_failures'))} | "
          f"manual_review_required={bool(result.get('manual_review_required'))} | "
          f"manual_review_count={result.get('manual_review_count', 0)}")
    print(f"telegram_status={result.get('telegram_status', 'NOT_REPORTED')} | "
          f"telegram_next_eligible_at={result.get('telegram_next_eligible_at') or 'NONE'} | "
          f"telegram_retry_after_seconds={result.get('telegram_retry_after_seconds', 0)} | "
          f"diagnostics_status={result.get('diagnostics_status', 'NOT_REPORTED')} | "
          f"native_outcomes_status={result.get('native_outcomes_status', 'NOT_REPORTED')}")
    print(f"scan_health={'COMPLETE' if not reasons else 'INCOMPLETE'} | reasons={','.join(reasons) or 'NONE'}")
    # The hosted workflow's always() persistence step still preserves the
    # collected state. Nonzero is deliberately distinct from a full scan.
    return 2 if reasons else 0


if __name__ == "__main__":
    raise SystemExit(main())
