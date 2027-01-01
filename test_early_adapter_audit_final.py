"""Parity of the production bounded history adapter with a causal full replay."""
from datetime import timedelta
import hashlib
import pytest
from screener.history import ResearchHistory
from screener.early import evaluate_early
from screener.research_runtime import merge_live_history
from test_early_v2 import T,current,snapshot,frozen


def record(h, t, seq, full):
    z=snapshot(t,seq,source_poll_hash=hashlib.sha256(str(seq).encode()).hexdigest(),
               coinalyze_unchanged_vs_last_poll=False)
    h.record_clock("PERPETUAL",z["fetched_at"],z["available_at"],z["symbols"],row_count=z["row_count"],
                   source_health=z["source_health"],source_poll_hash=z["source_poll_hash"],
                   metadata={"coinalyze_unchanged_vs_last_poll":False})
    full.append(z)


def compare(h, full):
    recent=list(h.iter_observations(contract_type="PERPETUAL",since=T-timedelta(hours=12),
                                   source_since=T-timedelta(hours=12),before=T,limit=120))
    anchors=list(h.iter_anchor_observations(contract_type="PERPETUAL",since=T-timedelta(days=14),
                                          before=T,limit=40))
    bounded=merge_live_history(anchors,recent)
    a=evaluate_early(current(),full,frozen(),evaluated_at=T+timedelta(seconds=30))
    b=evaluate_early(current(),bounded,frozen(),evaluated_at=T+timedelta(seconds=30))
    assert a["reference_clock_times"] == b["reference_clock_times"]
    assert a["history_clocks"] == b["history_clocks"]
    assert a["size_terciles"] == b["size_terciles"]
    assert a["states"]["C40"]["LONG"] == b["states"]["C40"]["LONG"]
    assert a["states"]["C40"]["LONG"]["state"] == "CONFIRMED"
    assert b["paper_eligible_not_before"] == a["paper_eligible_not_before"]
    return a,b


@pytest.mark.parametrize("buckets",[5,8])
def test_first_repeated_in_bucket_does_not_shadow_valid_changed_anchor(tmp_path,buckets):
    h=ResearchHistory(tmp_path);full=[];seq=0
    for i in range(buckets):
        t=T-timedelta(hours=(buckets-i)*4)+timedelta(minutes=1)
        record(h,t,seq,full)
        if i:
            seq+=1
            record(h,t+timedelta(minutes=5),seq,full)
    a,b=compare(h,full)
    assert a["history_clocks"] == buckets


def test_a_b_a_is_not_unchanged_when_b_was_not_a_selected_anchor(tmp_path):
    h=ResearchHistory(tmp_path);full=[]
    # First two buckets independently select A; a real B was observed in
    # the interim, but B was not the selected anchor.
    buckets=8
    for i in range(buckets):
        t=T-timedelta(hours=(buckets-i)*4)+timedelta(minutes=1)
        record(h,t,0 if i in (0,1) else i,full)
        if not i:
            record(h,t+timedelta(minutes=5),100,full)
    a,b=compare(h,full)
    assert a["history_clocks"] == buckets


def test_research_unchanged_uses_raw_clock_not_successful_p1_marker(tmp_path,monkeypatch):
    from datetime import datetime, timezone
    from screener import research_runtime as rr
    from test_research_runtime_v2 import _setup,_roster
    t=T
    settings,_=_setup(monkeypatch,tmp_path,[t])
    now=[t+timedelta(seconds=2)]
    monkeypatch.setattr(rr,"_now",lambda:now[0])
    def poll(i,seq,unchanged):
        stamp=t+timedelta(minutes=5*i)
        now[0]=stamp+timedelta(seconds=2)
        scrape=_roster(stamp)
        if seq=="B":
            scrape.rows[0].price += 1
        return rr.observe(settings,scrape,{"status":"OK"},seq,dry_run=False,unchanged=unchanged)
    a=poll(0,"A",False)
    b=poll(1,"B",False)
    # P1 B notification failed, so its successful marker is still A.
    back=poll(2,"A",True)
    repeated=poll(3,"A",False)
    assert a.candidates and b.candidates and back.candidates
    assert not back.snapshot["coinalyze_unchanged_vs_last_poll"]
    assert back.evaluation["unchanged_source"] is False
    assert repeated.snapshot["coinalyze_unchanged_vs_last_poll"] and not repeated.candidates
    clocks=list(ResearchHistory(tmp_path).iter_clocks())
    assert clocks[2]["metadata"]["p1_unchanged_vs_last_successful_poll"] is True
    assert clocks[2]["metadata"]["research_raw_unchanged"] is False
    assert clocks[3]["metadata"]["research_raw_unchanged"] is True


def test_previous_history_read_failure_preserves_new_raw_and_blocks_research(tmp_path,monkeypatch):
    from screener import research_runtime as rr
    from test_research_runtime_v2 import _setup,_roster
    settings,_=_setup(monkeypatch,tmp_path,[T])
    monkeypatch.setattr(rr,"_now",lambda:T+timedelta(seconds=2))
    def fail(*a,**kw):
        raise ValueError("injected historical read error")
    monkeypatch.setattr(ResearchHistory,"iter_observations",fail)
    with pytest.raises(ValueError,match="injected historical read"):
        rr.observe(settings,_roster(T),{"status":"OK"},"A",dry_run=False)
    h=ResearchHistory(tmp_path)
    clocks=list(h.iter_clocks())
    assert len(clocks)==1 and clocks[0]["metadata"]["research_raw_unchanged"] is None
    assert not list(h.iter_decisions()) and not list(h.iter_deliveries())
