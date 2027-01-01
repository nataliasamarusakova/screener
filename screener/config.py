from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


# P1 thresholds are kept with runtime code so GitHub Actions needs no external config file.
DEFAULT_P1_CONFIG: dict[str, Any] = {
    "universe": {
        "expected_contract_type": "PERPETUAL",
        "allow_unknown_contract_type_for_alerts": False,
    },
    "thresholds": {
        "strong_flow_quantile": 0.15,
        "strong_flow_min_rows": 20,
        "oi_4h_alt_pct": 1.0,
        "oi_4h_major_pct": 0.3,
        "oi_4h_small_usd": 2_000_000.0,
        "funding_hot_pct": 0.03,
        "funding_negative_pct": -0.005,
        "ls_long_extreme": 2.5,
        "ls_short_extreme": 0.9,
        "quality_vol_mktcap_max": 2.0,
        "quality_oi_vol_min": 0.1,
        "quality_oi_min_usd": 30_000_000.0,
        # Initial guardrails, not statistically calibrated thresholds. Require
        # either meaningful USD size or a material share of open interest.
        "liquidation_min_side_usd": 500_000.0,
        "liquidation_min_side_oi_ratio": 0.005,
        # Guardrail only: do not treat liquidation coverage as causal on tiny OI changes.
        "oi_24h_min_drop_usd_for_liq_coverage": 1_000_000.0,
        "oi_24h_min_drop_pct_for_short_d": -1.0,
    },
    "scenario": {
        # P1 does not quantify "significant" short liquidations; keep trigger UNKNOWN.
        "short_squeeze_min_short_liqs_usd": 0.0,
        "spot_accumulation_required_snapshots": 3,
        "snapshot_interval_hours": 4.0,
        # SHORT E sequence validation may accept each 4h observation interval
        # up to 10m late. Store.snapshot_due() still requires the full 4h;
        # this tolerance never permits an early or overlapping snapshot.
        "snapshot_interval_tolerance_minutes": 10,
        # LONG B spot-accumulation snapshots can arrive late on Actions;
        # this tolerance is one-sided and never allows early/overlapping samples.
        "spot_accumulation_snapshot_tolerance_minutes": 30,
    },
    "structure": {
        "swing_left_bars": 2,
        "swing_right_bars": 2,
        "pivot_lookback_bars": 60,
        # With right=2, age=3 permits the confirmation candle plus one later
        # closed bar. The live guard separately caps higher-low lag at one bar.
        "higher_low_max_age_bars": 3,
        "higher_low_min_rise_atr": 0.25,
        "higher_low_max_extension_atr": 2.0,
        "retest_lookback_bars": 8,
        # A confirmed retest expires after three subsequent closed 1H bars.
        # This is intentionally separate from the 8-bar breakout/retest window.
        "retest_max_age_bars": 3,
        "retest_atr_tolerance": 0.25,
        "retest_max_extension_atr": 2.0,
        # Ignore pivots formed/confirmed after the breakout. A pre-existing
        # unbroken resistance blocks only when less than 0.5 ATR headroom remains.
        "long_retest_pivot_policy": "nearest_resistance_room",
        "retest_adverse_body_ratio": 0.50,
        "retest_adverse_close_position": 0.33,
        # Optional 4H trend veto remains OFF until a sufficiently long 4H
        # history is available for a meaningful EMA20/EMA50 calculation.
        "long_retest_require_bullish_4h": False,
        # Live delivery guards use the fresh quote, not the stale 1H close.
        "pre_send_min_extension_atr": 0.35,
        "pre_send_max_extension_atr": 1.25,
        "pre_send_min_drift_r": -0.50,
        "pre_send_max_drift_r": 0.40,
        "pre_send_max_entry_delay_minutes": 45.0,
        "long_a_entry_quality_enabled": True,
        "long_a_min_drift_r": 0.0,
        "long_a_max_entry_delay_minutes": 15.0,
        "pre_send_max_hl_trigger_lag_bars": 1,
        "pre_send_max_retest_trigger_lag_bars": 3,
        "pre_send_max_trigger_lag_bars": 1,
        "weak_rejection_wick_body_ratio": 0.75,
        "weak_rejection_atr_tolerance": 0.5,
        # A failed breakout is a short-lived event, not a level that can remain
        # valid after the market has accepted price above resistance.
        "failed_breakout_max_age_bars": 3,
        # Reject structurally micro-sized stops while retaining the historical
        # SUI 0.6019% case. This is measured from executable price to invalidation.
        "min_stop_distance_pct": 0.30,
        "max_round_trip_fee_r": 0.33,
    },
    "scanner": {
        # Five-minute diagnostics are telemetry only; P1 multi-snapshot rules
        # continue to consume the independent 4H snapshot journal.
        "candidate_observation_retention_days": 90,
        "max_chart_candidates": 100,
        "max_wait_bounce_chart_candidates": 5,
        "fetch_15m_context": True,
        "market_context_max_candidates": 20,
        "market_context_oi_limit": 500,
        "market_context_funding_limit": 200,
        "market_context_kline_limit": 300,
        # Lightweight hourly closed-candle archive for all Coinalyze universe
        # symbols to enable honest future counterfactual replay.
        "record_universe_candles_1h": True,
        "universe_candles_retention_days": 90,
        # Best-effort 5m fetch when a 1H bar hits both target and stop/BE.
        "resolve_ambiguous_with_5m": True,
    },
}


@dataclass(slots=True)
class Settings:
    coinalyze_url: str
    coinalyze_p_sid: str
    coinalyze_chat_sid: str
    coinalyze_max_pages: int
    coinalyze_headless: bool
    coinalyze_timeout_ms: int
    binance_base_url: str
    binance_http_proxy: str
    binance_vpn_enabled: bool
    binance_kline_limit: int
    binance_request_interval_sec: float
    binance_fetch_orderbook: bool
    binance_orderbook_limit: int
    execution_notional_usd: float
    telegram_bot_token: str
    telegram_chat_ids: list[str]
    data_dir: Path
    log_level: str
    dry_run: bool
    p1: dict[str, Any]
    telegram_storage_hash_key: str = ""
    coinalyze_page_attempts: int = 3
    coinalyze_retry_backoff_sec: float = 3.0
    # Explicit shadow execution assumptions. Rates are per side and applied to
    # traded notional, never margin. The $1,000 default is a research reference,
    # not an order size or an estimate of the user's future position size.
    maker_fee_bps: float = 2.0
    taker_fee_bps: float = 5.0
    shadow_entry_execution_type: str = "TAKER"
    shadow_exit_execution_type: str = "TAKER"
    shadow_notional_usd: float = 1_000.0
    # Research observations are separate from P1 control notifications.
    research_enabled: bool = True
    research_telegram_enabled: bool = True
    research_git_durability: bool = False
    research_native_enabled: bool = True
    p1_control_alerts_enabled: bool = True


def _bool_env(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None or not value.strip():
        return default
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    # In particular, a typo such as DRY_RUN=tru must not switch to live
    # delivery, and RESEARCH_GIT_DURABILITY=tru must not disable reservations.
    raise ValueError(f"{name} must be a boolean (true/false)")


def _text_env(name: str, default: str) -> str:
    value = os.getenv(name)
    return value.strip() if value is not None and value.strip() else default


def _float_env(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return float(default)
    try:
        value = float(raw.strip())
    except ValueError as exc:
        raise ValueError(f"{name} must be a valid number") from exc
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return value


def _int_env(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return int(default)
    try:
        return int(raw.strip())
    except ValueError as exc:
        raise ValueError(f"{name} must be a valid integer") from exc


def load_settings(root: Path = ROOT) -> Settings:
    """Load runtime settings exclusively from GitHub Actions environment variables."""
    strategy = DEFAULT_P1_CONFIG

    chat_ids = [
        item.strip()
        for item in os.getenv("TELEGRAM_CHAT_IDS", "").replace(";", ",").split(",")
        if item.strip()
    ]
    data_dir = Path(os.getenv("DATA_DIR", "data"))
    if not data_dir.is_absolute():
        data_dir = root / data_dir

    def fee_setting(env_name: str, default: float) -> float:
        value = _float_env(env_name, default)
        if value < 0:
            raise ValueError(f"{env_name} must be a finite non-negative number of basis points")
        return value

    entry_execution_type = _text_env("SHADOW_ENTRY_EXECUTION_TYPE", "TAKER").upper()
    exit_execution_type = _text_env("SHADOW_EXIT_EXECUTION_TYPE", "TAKER").upper()
    if entry_execution_type not in {"MAKER", "TAKER"}:
        raise ValueError("SHADOW_ENTRY_EXECUTION_TYPE must be MAKER or TAKER")
    if exit_execution_type not in {"MAKER", "TAKER"}:
        raise ValueError("SHADOW_EXIT_EXECUTION_TYPE must be MAKER or TAKER")
    shadow_notional = _float_env("SHADOW_NOTIONAL_USD", 1_000.0)
    if not math.isfinite(shadow_notional) or shadow_notional <= 0:
        raise ValueError("SHADOW_NOTIONAL_USD must be a finite positive number")

    settings = Settings(
        coinalyze_url=os.getenv("COINALYZE_URL", "").strip(),
        coinalyze_p_sid=os.getenv("COINALYZE_P_SID", "").strip(),
        coinalyze_chat_sid=os.getenv("COINALYZE_CHAT_SID", "").strip(),
        coinalyze_max_pages=max(1, min(100, _int_env("COINALYZE_MAX_PAGES", 20))),
        coinalyze_headless=_bool_env("COINALYZE_HEADLESS", True),
        coinalyze_timeout_ms=max(5000, min(120_000, _int_env("COINALYZE_TIMEOUT_MS", 45_000))),
        binance_base_url=_text_env("BINANCE_BASE_URL", "https://fapi.binance.com").rstrip("/"),
        binance_http_proxy=os.getenv("BINANCE_HTTP_PROXY", "").strip(),
        binance_vpn_enabled=_bool_env("BINANCE_VPN_ENABLED", False),
        binance_kline_limit=max(100, min(1500, _int_env("BINANCE_KLINE_LIMIT", 300))),
        binance_request_interval_sec=max(0.0, _float_env("BINANCE_REQUEST_INTERVAL_SEC", 0.12)),
        binance_fetch_orderbook=_bool_env("BINANCE_FETCH_ORDERBOOK", False),
        binance_orderbook_limit=max(5, min(1000, _int_env("BINANCE_ORDERBOOK_LIMIT", 100))),
        execution_notional_usd=max(0.0, _float_env("EXECUTION_NOTIONAL_USD", 0.0)),
        telegram_bot_token=os.getenv("TELEGRAM_BOT_TOKEN", "").strip(),
        telegram_chat_ids=chat_ids,
        data_dir=data_dir,
        log_level=os.getenv("LOG_LEVEL", "INFO").upper(),
        dry_run=_bool_env("DRY_RUN", True),
        p1={section: values.copy() for section, values in strategy.items()},
        telegram_storage_hash_key=os.getenv("TELEGRAM_STORAGE_HASH_KEY", "").strip(),
        coinalyze_page_attempts=max(1, min(5, _int_env("COINALYZE_PAGE_ATTEMPTS", 3))),
        coinalyze_retry_backoff_sec=max(
            0.0, min(30.0, _float_env("COINALYZE_RETRY_BACKOFF_SEC", 3.0))
        ),
        maker_fee_bps=fee_setting("MAKER_FEE_BPS", 2.0),
        taker_fee_bps=fee_setting("TAKER_FEE_BPS", 5.0),
        shadow_entry_execution_type=entry_execution_type,
        shadow_exit_execution_type=exit_execution_type,
        shadow_notional_usd=shadow_notional,
        research_enabled=_bool_env("SCREENER_RESEARCH_ENABLED", True),
        research_telegram_enabled=_bool_env("SCREENER_RESEARCH_TELEGRAM_ENABLED", True),
        research_git_durability=_bool_env("RESEARCH_GIT_DURABILITY", False),
        research_native_enabled=_bool_env("SCREENER_RESEARCH_NATIVE_ENABLED", True),
        p1_control_alerts_enabled=_bool_env("SCREENER_P1_CONTROL_TELEGRAM_ENABLED", True),
    )

    settings.p1.setdefault("scanner", {})["fetch_15m_context"] = _bool_env(
        "BINANCE_FETCH_15M_CONTEXT", True
    )
    settings.p1["structure"]["long_a_entry_quality_enabled"] = _bool_env("SCREENER_LONG_A_ENTRY_QUALITY", True)
    if not settings.coinalyze_url:
        raise ValueError("Missing GitHub Secret COINALYZE_URL")
    if not settings.coinalyze_p_sid or not settings.coinalyze_chat_sid:
        raise ValueError("Missing GitHub Secrets COINALYZE_P_SID and/or COINALYZE_CHAT_SID")
    if settings.binance_vpn_enabled and not settings.binance_http_proxy:
        raise ValueError("BINANCE_VPN_ENABLED=true requires BINANCE_HTTP_PROXY")
    if settings.binance_http_proxy and not settings.binance_http_proxy.startswith(("http://", "https://")):
        raise ValueError("BINANCE_HTTP_PROXY must use http:// or https://")
    return settings
