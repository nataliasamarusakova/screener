"""Integration tests against sealed prospective ResearchHistory records."""
from datetime import datetime, timedelta, timezone
import hashlib
import json

import pytest

from screener.early import METHOD_ID, load_frozen_calibration
from screener.history import ResearchHistory
from screener.research_native import BAR_FIELDS, SOURCE_INTEGRITY_POLICY
from scripts.research_report import BAR_MS, HOLD_MS, build_report, main

UTC = timezone.utc
T = datetime(2027, 1, 2, tzinfo=UTC)
ENTRY = T + timedelta(minutes=10)
CUTOFF = ENTRY + timedelta(hours=4)
ENTRY_MS = int(ENTRY.timestamp()*1000)
EXIT_MS = int(CUTOFF.timestamp()*1000)-1
RECIPIENT = hashlib.sha256(b"test recipient").hexdigest()
PAYLOAD = hashlib.sha256(b"test payload").hexdigest()


def roster():
    return [{"symbol": symbol, "price": 100.}
            for symbol in ["COIN"] + [f"ALT{i}" for i in range(19)]]


def research(history, *, t=T, side="LONG", state="CONFIRMED", selected=True, duplicate=False):
    cal = load_frozen_calibration()
    cell = cal.get(side, "mid", "chop")
    assert cell is not None
    available = t + timedelta(seconds=2)
    decided = t + timedelta(minutes=6, microseconds=1)
    cid = history.record_clock("PERPETUAL", t, available, roster(), source_health={"status": "OK"})
    context = {"method_id": METHOD_ID, "status": "AVAILABLE", "research_only": True, "trade_eligible": False,
               "calibration_status": "FROZEN", "calibration_sha256": cal.checksum,
               "fetched_at": t.isoformat(), "available_at": available.isoformat(),
               "paper_eligible_not_before": (t+timedelta(minutes=5)).isoformat(),
               "history_clocks": 20, "reference_cadence": "first_valid_full_per_completed_utc_4h_bucket",
               "regime": "chop"}
    signs = {key: True for key in ("forecast", "fact", "spot", "crowd", "accel")}
    if state == "EARLY":
        signs["forecast"] = False
    label = {"state": state, "score": cell.q85 if state == "CONFIRMED" else cell.q70,
             "signs": signs, "sign_count": sum(signs.values()), "data_eligible": True,
             "research_only": True, "trade_eligible": False, "positioning_conflict": False,
             "thresholds": {key: getattr(cell, key) for key in ("q70","q85","q95","source","calibration_n")}}
    row = {"symbol":"COIN", "research": {"LONG":{"state":"WATCH"}, "SHORT":{"state":"WATCH"}, "size":"mid", "dynamic":{}}}
    row["research"][side] = label
    if selected:
        row["notification_candidate"] = {"symbol": "COIN", "side": side, "state": state, "score":label["score"]}
    history.record_decisions(cid, [row, row] if duplicate else [row], decided_at=decided, stage="research")
    history.record_decisions(cid, context, decided_at=decided, stage="research_context")
    return cid


def native(history, *, sample=CUTOFF, omit=None, conflict=False, funding="returned", verified=False, legacy=False, ambiguous=False):
    cutoff = int(CUTOFF.timestamp()*1000)
    started, observed, finished = (sample+timedelta(seconds=n) for n in (1,2,3))
    cid = history.record_clock("PERPETUAL", sample, sample+timedelta(seconds=1), roster())
    bars = []
    for i in range(48):
        if i == omit:
            continue
        t = ENTRY_MS + i*BAR_MS
        vals = [t,t+BAR_MS-1,100. if i == 0 else 105.,116. if conflict and i==7 else 115.,
                90.,110. if i == 47 else 105.,10.,1000.,50,5.,500.]
        assert len(vals)==len(BAR_FIELDS)
        bars.append(vals)
    settlements = [
        {"symbol":"COINUSDT","fundingTime":ENTRY_MS,"fundingRate":"0.009","markPrice":"100"},
        {"symbol":"COINUSDT","fundingTime":ENTRY_MS+3_600_000,"fundingRate":"0.001","markPrice":"105"},
        {"symbol":"COINUSDT","fundingTime":EXIT_MS,"fundingRate":"-0.002","markPrice":"110"}]
    unknown = []
    status = "RETURNED"
    if funding == "duplicate":
        settlements.append({**settlements[1], "fundingRate":"-0.123"})
    if funding == "unknown":
        unknown = [settlements[1]["fundingTime"]]
        settlements[1]["markPrice"] = None
        status = "PARTIAL"
    elif funding == "empty":
        settlements=[]
        status="EMPTY_RETURNED"
    result = {"status":status,"available_at":observed.isoformat(),"settlements":settlements,
              "observed_count":len(settlements),"rejected":0,"duplicate_funding_times_ms":[],
              "unknown_mark_price_times_ms":unknown,"coverage_verified":verified}
    data = {"schema_version":1,"source":"BINANCE_USDM_USDT_PERPETUAL_PUBLIC",
            "scope":"ROTATING_BUCKET_OF_FULL_OBSERVED_ROSTER","use":"OUTCOME_BACKFILL_ONLY_NOT_SIGNAL_INPUT",
            "sample_started_at":sample.isoformat(),"cutoff_ms":cutoff,"started_at":started.isoformat(),
            "finished_at":finished.isoformat(),"bar_fields":list(BAR_FIELDS),
            "bars_start_ms":cutoff-HOLD_MS,"bars_end_ms_inclusive":cutoff-1,
            "funding_start_ms":cutoff-86_400_000,"funding_end_ms_inclusive":cutoff-1,
            "symbols":[{"symbol":"COIN","pair":"COINUSDT","attempted":True,
                        "candles":{"status":"PARTIAL" if omit is not None else "COMPLETE",
                                   "available_at":observed.isoformat(),"bars":bars},
                        "funding":result}]}
    if not legacy:
        data["source_integrity_policy"] = SOURCE_INTEGRITY_POLICY
    if ambiguous:
        candles = data["symbols"][0]["candles"]
        # Exact older-client failure: last-wins retained 48 rows with 49 raw.
        candles["status"] = "PARTIAL"
        candles["bars"][-1][3] = 150.
        candles["bars"][-1][5] = 140.
        candles["fetch_meta"] = {"raw_valid_count":49,"contiguous_count":48,"gap_truncated":False}
    history.record_decisions(cid,data,decided_at=finished+timedelta(seconds=1),stage="native_outcomes")


def test_exact_path_fees_signed_funding_and_delivery_readonly(tmp_path):
    h = ResearchHistory(tmp_path)
    cid=research(h)
    native(h)
    did=h.prepare_delivery(RECIPIENT,"COIN","LONG","CONFIRMED","episode",prepared_at=ENTRY-timedelta(minutes=1),
                           clock_id=cid)
    h.finish_delivery(did,"SENT",completed_at=ENTRY-timedelta(seconds=1),
        evidence={"quotes":[{"status":"OBSERVED","pair":"COINUSDT","bid":100.,"ask":101.,
                             "event_time_ms":ENTRY_MS-30_000}],
                  "post_attempts":[{"attempt":1,"post_started_at_ms":ENTRY_MS-20_000,
                                    "outcome":"SENT","payload_sha256":PAYLOAD}]})
    before={p.relative_to(tmp_path):p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    r=build_report(tmp_path,as_of=CUTOFF+timedelta(minutes=1))
    e=r["events"][0]
    assert e["entry_time_ms"]==ENTRY_MS and e["exit_time_ms"]==EXIT_MS
    assert e["price_status"]=="PRICE_KNOWN" and e["native_bars_known"]==48
    assert e["gross_bp"]==pytest.approx(1000)
    assert e["mfe_bp"]==pytest.approx(1500)
    assert e["mae_bp"]==pytest.approx(-1000)
    assert e["funding_known_settlements"]==2
    assert e["funding_conditional_bp"]==pytest.approx(11.5)
    assert e["funding_verified_bp"] is None
    assert e["net_fees_only_bp"]==pytest.approx({"20":979,"35":963.25,"50":947.5})
    assert e["net_conditional_funding_bp"]==pytest.approx({"20":990.5,"35":974.75,"50":959})
    assert e["net_verified_funding_bp"] is None
    assert e["delivery_status"]=="AT_LEAST_ONE_SENT"
    assert e["delivery_quotes"][0]["spread_bp"]==pytest.approx(1/100.5*10000)
    assert e["first_post_started_at_ms"]==ENTRY_MS-20_000
    assert r["overall"]["episodes"]==r["by_side"]["LONG"]["episodes"]==1
    assert r["by_utc_entry_day"][0]["date"]=="2027-01-02"
    assert r["overall"]["funding_conditional_n"]==1 and r["overall"]["funding_verified_n"]==0
    assert RECIPIENT not in json.dumps(r)
    assert before=={p.relative_to(tmp_path):p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}


def test_short_and_verified_funding(tmp_path):
    h=ResearchHistory(tmp_path)
    research(h,side="SHORT",state="EARLY",selected=False)
    native(h,verified=True)
    e=build_report(tmp_path,as_of=CUTOFF+timedelta(minutes=1))["events"][0]
    assert e["gross_bp"]==pytest.approx(-1000)
    assert e["mfe_bp"]==pytest.approx(1000)
    assert e["mae_bp"]==pytest.approx(-1500)
    assert e["funding_verified_bp"]==pytest.approx(-11.5)
    assert e["net_verified_funding_bp"]["20"]==pytest.approx(-1032.5)
    assert e["delivery_status"]=="NOT_SELECTED_FOR_NOTIFICATION"


@pytest.mark.parametrize("funding,expected",[
    ("unknown","UNKNOWN_MARK_OR_CONFLICTING_SETTLEMENT"),
    ("empty","API_RETURNED_NOT_INDEPENDENTLY_VERIFIED"),
])
def test_unknown_or_empty_funding_not_verified(tmp_path,funding,expected):
    h=ResearchHistory(tmp_path)
    research(h)
    native(h,funding=funding)
    e=build_report(tmp_path,as_of=CUTOFF+timedelta(minutes=1))["events"][0]
    assert e["price_status"]=="PRICE_KNOWN"
    assert e["funding_status"]==expected
    assert e["net_verified_funding_bp"] is None
    if funding=="unknown":
        assert e["funding_observed_bp"]==pytest.approx(22)
        assert e["net_conditional_funding_bp"] is None
    else:
        assert e["funding_conditional_bp"]==0


def test_gap_repair_and_conflict(tmp_path):
    h=ResearchHistory(tmp_path)
    research(h)
    native(h,omit=7)
    a=build_report(tmp_path,as_of=CUTOFF+timedelta(minutes=1))["events"][0]
    assert a["price_status"]=="MISSING_NATIVE_BAR_PATH" and a["native_bars_known"]==47
    native(h,sample=CUTOFF+timedelta(minutes=2))
    b=build_report(tmp_path,as_of=CUTOFF+timedelta(minutes=3))["events"][0]
    assert b["price_status"]=="PRICE_KNOWN"
    native(h,sample=CUTOFF+timedelta(minutes=4),conflict=True)
    c=build_report(tmp_path,as_of=CUTOFF+timedelta(minutes=5))["events"][0]
    assert c["price_status"]=="CONFLICTING_NATIVE_BAR"


def test_forward_start_and_dedup_without_outcome_selection(tmp_path):
    h=ResearchHistory(tmp_path)
    research(h,t=T-timedelta(minutes=15))
    research(h)
    research(h,t=T+timedelta(minutes=20))
    research(h,t=T+timedelta(minutes=30),duplicate=True)
    report=build_report(tmp_path,as_of=T+timedelta(hours=1))
    assert report["source_counts"]["PRE_FORWARD_CLOCK"]==1
    assert report["source_counts"]["invalid_or_duplicate_research_row"]==2
    assert report["overall"]["episodes"]==1 and report["overall"]["duplicate_within_5h"]==1
    assert report["events"][0]["price_status"]=="OUTCOME_WINDOW_NOT_YET_PAST"
    assert report["events"][1]["price_status"]=="NOT_EVALUATED_DUPLICATE"
    native(h)
    before=build_report(tmp_path,as_of=CUTOFF)
    assert before["events"][0]["price_status"]=="UNRESOLVED_NATIVE_INSTRUMENT"


def test_empty_directory_no_write_and_corruption(tmp_path,capsys):
    path=tmp_path/"absent"
    assert main(["--data-dir",str(path),"--json"])==0
    assert json.loads(capsys.readouterr().out)["overall"]["episodes"]==0
    assert not path.exists()
    h=ResearchHistory(tmp_path)
    cid=research(h)
    h.clock_partition_path(cid).write_bytes(b"not gzip")
    assert main(["--data-dir",str(tmp_path),"--json"])==2
    assert "Отчёт не построен" in capsys.readouterr().err


def test_legacy_unmarked_native_is_unknown_preserve_raw_and_allow_strict_backfill(tmp_path):
    h=ResearchHistory(tmp_path)
    research(h)
    native(h,legacy=True,ambiguous=True,verified=True)
    before={p.relative_to(tmp_path):p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    r=build_report(tmp_path,as_of=CUTOFF+timedelta(minutes=1))
    e=r["events"][0]
    assert e["price_status"]=="LEGACY_UNVERIFIED_NATIVE_EVIDENCE"
    assert e["legacy_native_evidence_excluded"] is True
    assert "gross_bp" not in e
    assert r["native_counts"]["legacy_unverified_native_stage"]==1
    assert r["native_counts"]["unique_bar_times"]==r["native_counts"]["observed_funding_times"]==0
    assert r["overall"]["known_price"]==0 and r["overall"]["funding_verified_n"]==0
    assert before=={p.relative_to(tmp_path):p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    native(h,sample=CUTOFF+timedelta(minutes=2))
    clean=build_report(tmp_path,as_of=CUTOFF+timedelta(minutes=3))["events"][0]
    assert clean["price_status"]=="PRICE_KNOWN"
    assert clean["gross_bp"]==pytest.approx(1000)
    assert clean["funding_conditional_bp"]==pytest.approx(11.5)
    assert clean["funding_verified_bp"] is None
    assert clean["legacy_native_evidence_excluded"] is True


def test_tagged_ambiguous_meta_batch_still_unknown(tmp_path):
    h=ResearchHistory(tmp_path)
    research(h)
    native(h,ambiguous=True)
    r=build_report(tmp_path,as_of=CUTOFF+timedelta(minutes=1))
    assert r["native_counts"]["ambiguous_candle_batch_rejected"]==1
    assert r["events"][0]["price_status"]=="MISSING_NATIVE_BAR_PATH"
    assert r["overall"]["known_price"]==0


def test_tagged_duplicate_funding_batch_is_not_used_even_if_marked_returned(tmp_path):
    h=ResearchHistory(tmp_path)
    research(h)
    native(h,funding="duplicate")
    r=build_report(tmp_path,as_of=CUTOFF+timedelta(minutes=1))
    e=r["events"][0]
    assert e["price_status"]=="PRICE_KNOWN"
    assert e["funding_conditional_bp"] is None and e["funding_verified_bp"] is None
    assert r["native_counts"]["ambiguous_funding_batch_rejected"]==1
