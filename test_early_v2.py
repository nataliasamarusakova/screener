from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timedelta, timezone
import json
from hashlib import sha256
import math

import pytest

from screener.early import (
    BLOCK_NAMES, CalibrationCell, FrozenCalibration, SIDES, SIZES, REGIMES,
    METHOD_ID, calibrate_frozen, evaluate_early, load_frozen_calibration,
    DEFAULT_CALIBRATION_PATH,
)


T = datetime(2027, 1, 2, 12, 0, tzinfo=timezone.utc)


def rows(sequence=0):
    out = []
    for i in range(90):
        cap = 1_000_000 + i * 100_000
        # All six fields valid. Mild variation keeps empirical ranks finite.
        v = (i % 5 + sequence % 5) * .001
        out.append({
            "symbol": f"C{i:02}",
            "market": {
                "symbol": f"C{i:02}",
                "market_cap_usd": float(cap),
                "volume24_usd": cap * (.2 + v),
                "oi_usd": cap * .1,
                "oi_vol_ratio": .4 + v,
                "oi_mktcap_ratio": .1 + v,
                "vol_mktcap_ratio": .2 + v,
                "chg24_pct": 1.0,
                "spot_imbalance_4h": 1.0 + v,
                "futures_imbalance_4h": -1.0 + v,
                "fr_avg_pct": .01,
                "fr_oiw_pct": .02 + v,
                "pfr_oiw_pct": .03 + v,
                "pfr_avg_pct": .02,
                "ls_ratio_1d": .8 + v,
                "ls_ratio_1h": 1.0,
                "oi_chg4h_pct": 1.0 + v,
                "oi_chg24_pct": 2.0,
                "oi_chg4h_usd": 100.0,
                "oi_chg24_usd": 200.0,
                "price": 100.0 + sequence,
                "liq_total24_usd": 1000.0 + sequence,
                "liq_short24_usd": 400.0,
                "liq_long24_usd": 600.0 + sequence,
            },
        })
    return out


def snapshot(t, sequence=0, **kwargs):
    r = rows(sequence)
    return {
        "contract_type": "PERPETUAL", "fetched_at": t.isoformat(),
        "available_at": (t + timedelta(seconds=20)).isoformat(),
        "row_count": len(r), "universe_coverage": "FULL",
        "source_health": {"status": "OK"},
        "symbols": r, **kwargs,
    }


def anchor_history(n=25, *, gap=0):
    # Prior completed UTC 4h buckets; distinct from dynamic 5m input.
    return [snapshot(T - timedelta(hours=4 * (n - i + gap)) + timedelta(minutes=10), i)
            for i in range(n)]


def history(n=50):
    return anchor_history(25, gap=3) + [snapshot(T - timedelta(minutes=5 * (n - i)), i) for i in range(n)]


def frozen(when=T - timedelta(days=1), *, q70=.60, q85=.90):
    return FrozenCalibration(
        tuple(CalibrationCell(s, z, r, "size_regime", 100, q70, q85, max(.99, q85))
              for s in SIDES for z in SIZES for r in REGIMES),
        "test-fixture", "synthetic QA only", when,
    )


def current(*, confirmed=True):
    s = snapshot(T, 100)
    r = s["symbols"][40]["market"]
    # Strong current raw observation, same size bucket and liquidity guards.
    r.update({
        "spot_imbalance_4h": 20.0, "pfr_oiw_pct": .2,
        "fr_oiw_pct": .1 if confirmed else .001,
        "ls_ratio_1d": .2, "oi_chg4h_pct": 6.0,
        "volume24_usd": r["market_cap_usd"] * .3,
        "price": 200.0, "oi_vol_ratio": .405, "oi_mktcap_ratio": .105,
    })
    return s


def observe(s, hist, cal, at=None):
    return evaluate_early(s, hist, cal, evaluated_at=at or T + timedelta(seconds=30))


def test_raw_availability_not_paper_and_confirmed_state():
    s = current()
    z = observe(s, history(), frozen())
    state = z["states"]["C40"]["LONG"]
    assert z["status"] == "AVAILABLE"
    assert z["available_at"] == s["available_at"]
    assert z["paper_eligible_not_before"] == (T + timedelta(minutes=5)).isoformat()
    assert z["paper_time_reached"] is False
    assert z["trade_eligible"] is False and state["trade_eligible"] is False
    assert state["state"] == "CONFIRMED"
    assert state["sign_count"] == 5 and state["score"] == pytest.approx(1.0)
    assert set(state["blocks"]) == set(BLOCK_NAMES)
    assert z["history_clocks"] == 20
    assert z["regime"] == "risk_on"
    json.dumps(z, allow_nan=False)


def test_early_and_cold_start():
    s = current(confirmed=False)
    z = observe(s, history(), frozen())
    assert z["states"]["C40"]["LONG"]["state"] == "EARLY"
    assert z["states"]["C40"]["LONG"]["sign_count"] == 4
    cold = observe(s, history(), None)
    a = cold["states"]["C40"]["LONG"]
    assert a["state"] == "WATCH" and a["score"] is not None
    assert "CALIBRATION_UNAVAILABLE" in a["reasons"]


def test_future_actual_and_calibration_fail_closed():
    s = current()
    z = observe(s, history(), frozen(), at=T + timedelta(seconds=10))
    assert z["status"] == "NOT_YET_AVAILABLE"
    assert z["states"]["C40"]["LONG"]["state"] == "WATCH"
    assert z["states"]["C40"]["dynamic"]["status"] == "NOT_YET_AVAILABLE"
    z = observe(s, history(), frozen(when=T + timedelta(days=1)))
    assert z["calibration_status"] == "CALIBRATION_NOT_YET_KNOWN"
    assert z["states"]["C40"]["LONG"]["state"] == "WATCH"
    no_cut = FrozenCalibration(frozen().cells)
    z = observe(s, history(), no_cut)
    assert z["calibration_status"] == "CALIBRATION_CUTOFF_UNAVAILABLE"


def test_recovered_flow_vs_degraded_and_full_roster():
    s = current()
    s["source_health"] = {"status": "RECOVERED_FLOW"}
    assert observe(s, history(), frozen())["states"]["C40"]["LONG"]["state"] == "CONFIRMED"
    s["source_health"] = {"status": "DEGRADED_FLOW"}
    assert observe(s, history(), frozen())["status"] == "DEGRADED_SOURCE"
    s = current()
    s["universe_coverage"] = "WATCH"
    z = observe(s, history(), frozen())
    assert z["status"] == "PARTIAL_UNIVERSE"
    assert all(v["LONG"]["state"] == "WATCH" for v in z["states"].values())
    s = current()
    s["symbols"][1] = deepcopy(s["symbols"][0])
    assert observe(s, history(), frozen())["status"] == "DUPLICATE_SYMBOL"


def test_history_duplicates_conflicts_and_future_prefix():
    s = current()
    h = anchor_history(5)
    # Five prior completed UTC buckets; duplicates cannot inflate it.
    expected = observe(s, h, frozen())
    assert expected["history_clocks"] == 5
    duplicate = observe(s, h + [deepcopy(h[0])], frozen())
    assert duplicate == expected
    future = snapshot(T + timedelta(minutes=5), 999)
    late = deepcopy(h[0])
    late["fetched_at"] = (T - timedelta(days=1)).isoformat()
    late["available_at"] = (T + timedelta(hours=2)).isoformat()
    assert observe(s, h + [future, late], frozen()) == expected
    conflict = deepcopy(h[0])
    conflict["symbols"][0]["market"]["spot_imbalance_4h"] = 9.0
    z = observe(s, h + [conflict], frozen())
    assert z["history_clocks"] == 4
    assert z["states"]["C40"]["LONG"]["state"] == "WATCH"
    assert "INSUFFICIENT_FULL_HISTORY" in z["states"]["C40"]["LONG"]["reasons"]


def test_unchanged_source_does_not_inflate_history():
    s = current()
    h = anchor_history(5)
    h[0]["coinalyze_unchanged_vs_last_poll"] = True
    z = observe(s, h, frozen())
    assert z["history_clocks"] == 4
    s["coinalyze_unchanged_vs_last_poll"] = True
    z = observe(s, history(), frozen())
    assert z["states"]["C40"]["LONG"]["state"] == "WATCH"
    assert "UNCHANGED_SOURCE_SNAPSHOT" in z["states"]["C40"]["LONG"]["reasons"]


@pytest.mark.parametrize("field,value", [
    ("oi_usd", -1.0), ("oi_mktcap_ratio", -1.0),
    ("oi_vol_ratio", -1.0), ("spot_imbalance_4h", 101.0),
    ("ls_ratio_1d", 0.0), ("oi_chg4h_pct", -100.0),
    ("oi_chg24_pct", math.inf), ("fr_avg_pct", math.nan),
    ("pfr_oiw_pct", True), ("volume24_usd", 0.0),
])
def test_bad_economic_values_watch(field, value):
    s = current()
    s["symbols"][40]["market"][field] = value
    z = observe(s, history(), frozen())
    a = z["states"]["C40"]["LONG"]
    assert a["state"] == "WATCH"
    assert "PARTIAL_DATA" in a["reasons"]
    assert a["data_eligible"] is False
    json.dumps(z, allow_nan=False)


def test_cp_and_missing_regime():
    s = current()
    s["symbols"][40]["market"]["fr_oiw_pct"] = -.1
    z = observe(s, history(), frozen())
    a = z["states"]["C40"]["LONG"]
    assert a["state"] == "WATCH" and a["positioning_conflict"]
    assert "POSITIONING_CONFLICT" in a["reasons"]
    s = current()
    for x in s["symbols"][:30]:
        x["market"]["spot_imbalance_4h"] = None
    z = observe(s, history(), frozen())
    assert z["regime"] is None
    assert z["states"]["C40"]["LONG"]["state"] == "WATCH"


def test_all_dynamic_windows_exact_causal_anchor_and_units():
    h = history()
    s = current()
    z = observe(s, h, frozen())
    d = z["states"]["C40"]["dynamic"]["changes_by_minutes"]
    assert set(d) == {"5", "15", "30", "60", "240"}
    for minute, item in d.items():
        assert item["status"] == "AVAILABLE"
        target = T - timedelta(minutes=int(minute))
        prior = next(x for x in h if x["fetched_at"] == target.isoformat())
        assert item["anchor_fetched_at"] == prior["fetched_at"]
        assert item["anchor_available_at"] == prior["available_at"]
        assert item["actual_minutes"] == int(minute)
    expected_old_price = h[-1]["symbols"][40]["market"]["price"]
    assert d["5"]["price_return_pct"] == pytest.approx((200 / expected_old_price - 1) * 100)
    # Exact same anchor for all fields: do not reach farther back just to fill missing data.
    h[-1]["symbols"][40]["market"]["spot_imbalance_4h"] = None
    z = observe(s, h, frozen())
    assert z["states"]["C40"]["dynamic"]["changes_by_minutes"]["5"]["fields"]["spot_imbalance_4h"]["delta"] is None
    z = observe(s, h[:-2], frozen())
    item = z["states"]["C40"]["dynamic"]["changes_by_minutes"]["5"]
    assert item["status"] == "UNAVAILABLE" and item["anchor_fetched_at"] is None


def test_magnitude_and_rolling_breadth_are_descriptive():
    z = observe(current(), history(), frozen())
    b = z["breadth"]
    assert b["spot_positive_fraction"] == 1
    assert b["rolling_q25"] == b["rolling_q50"] == b["rolling_q75"] == 1
    m = z["states"]["C40"]["magnitude"]
    assert m["turnover_cap"] == pytest.approx(.3)
    assert m["oi_cap"] == pytest.approx(.1)
    assert m["diagnostic_only"]
    assert z["states"]["C40"]["LONG"]["trade_eligible"] is False


def test_exact_threshold_boundaries():
    s = current()
    q = frozen(q70=1., q85=1.)
    assert observe(s, history(), q)["states"]["C40"]["LONG"]["state"] == "CONFIRMED"
    # Low threshold cannot make a missing mandatory block valid.
    s["symbols"][40]["market"]["spot_imbalance_4h"] = None
    assert observe(s, history(), frozen())["states"]["C40"]["LONG"]["state"] == "WATCH"


def test_frozen_calibration_checksum(tmp_path):
    if not DEFAULT_CALIBRATION_PATH.exists():
        pytest.skip("default freeze not installed")
    z = load_frozen_calibration()
    assert len(z.cells) == 18 and len(z.checksum) == 64
    payload = json.loads(DEFAULT_CALIBRATION_PATH.read_text())
    payload["cells"][0]["q70"] = .001
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="checksum"):
        load_frozen_calibration(bad)
    payload = json.loads(DEFAULT_CALIBRATION_PATH.read_text())
    del payload["metadata"]["end_exclusive_utc"]
    body = {k:v for k,v in payload.items() if k != "sha256"}
    payload["sha256"] = sha256(json.dumps(body, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    bad.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="cutoff"):
        load_frozen_calibration(bad)


def test_default_calibration_when_installed():
    if not DEFAULT_CALIBRATION_PATH.exists():
        pytest.skip("default freeze not installed")
    z = evaluate_early(current(), history(), evaluated_at=T+timedelta(seconds=30))
    assert z["calibration_status"] == "FROZEN"
    assert z["states"]["C40"]["LONG"]["state"] == "CONFIRMED"


def test_dense_polls_do_not_compress_ess_reference():
    s = current()
    dense = [snapshot(T - timedelta(minutes=5*(18-i)), i) for i in range(18)]
    z = observe(s, dense, frozen())
    assert z["history_clocks"] == 1
    assert z["states"]["C40"]["LONG"]["state"] == "WATCH"
    assert "INSUFFICIENT_FULL_HISTORY" in z["states"]["C40"]["LONG"]["reasons"]


def test_earliest_valid_anchor_skips_invalid_first():
    from screener.early import valid_anchor_snapshot
    h = anchor_history(5)
    first = deepcopy(h[-1])
    for item in first["symbols"][:31]:
        item["market"]["spot_imbalance_4h"] = None
    earlier = stamp_iso = datetime.fromisoformat(first["fetched_at"]) - timedelta(minutes=5)
    first["fetched_at"] = earlier.isoformat()
    first["available_at"] = (earlier+timedelta(seconds=20)).isoformat()
    assert not valid_anchor_snapshot(first)
    assert valid_anchor_snapshot(h[-1])
    later = snapshot(datetime.fromisoformat(h[-1]["fetched_at"])+timedelta(minutes=30))
    z = observe(current(), h+[first,later], frozen())
    assert z["history_clocks"] == 5
    assert z["reference_clock_times"][-1] == h[-1]["fetched_at"]


def test_offline_calibration_prefix_only_and_deterministic():
    # A synthetic calibration may use fallback same-size buckets; no price
    # outcome, selected coin outcome, or later observation enters fitting.
    h = anchor_history(24)
    start = datetime.fromisoformat(h[8]["fetched_at"])
    end = T
    kwargs = {"provenance": "synthetic calibration QA"}
    a = calibrate_frozen(h, start, end, **kwargs)
    b = calibrate_frozen(h + [snapshot(T+timedelta(days=1), 900)], start, end, **kwargs)
    assert a == b
    assert a["metadata"]["calibration_side_rows"] > 0
    assert len(a["cells"]) == 18
    assert all(x["calibration_n"] >= 20 for x in a["cells"])


def test_pinned_default_hash_rejects_recomputed_tampered_release(tmp_path, monkeypatch):
    import screener.early as early
    if not DEFAULT_CALIBRATION_PATH.exists():
        pytest.skip("default freeze not installed")
    p = tmp_path / "replacement.json"
    payload = json.loads(DEFAULT_CALIBRATION_PATH.read_text())
    payload["provenance"] = "unapproved replacement"
    body = {k:v for k,v in payload.items() if k != "sha256"}
    payload["sha256"] = sha256(json.dumps(body,sort_keys=True,ensure_ascii=False,separators=(",",":"),allow_nan=False).encode()).hexdigest()
    p.write_text(json.dumps(payload))
    monkeypatch.setattr(early, "DEFAULT_CALIBRATION_PATH", p)
    with pytest.raises(ValueError, match="release lock"):
        early.load_frozen_calibration(p)
