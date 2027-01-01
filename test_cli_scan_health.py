"""A healthy run is not synonymous with maintenance-only or incomplete source."""
from types import SimpleNamespace
import copy
import runpy
import pytest
from screener import cli


def base():
    return {"status":"OK","rows":30,"contract_type":"PERPETUAL","results":[],"notifications":[],
        "alert_guard":"OK","research_status":"AVAILABLE","research_notifications":[],"research_candidates":0,
        "source_health":{"status":"OK"},"active_maintenance":{"status":"OK","active_positions":0,"cancellations_checked":0},
        "p1_alert_guard":"OK","chart_budget_incomplete":False,"retryable_delivery_failures":False}


def run(monkeypatch,capsys,result):
    monkeypatch.setattr(cli,"load_settings",lambda:SimpleNamespace(log_level="INFO",dry_run=True))
    monkeypatch.setattr(cli,"run_scan_once",lambda settings,**kwargs:result)
    monkeypatch.setattr("sys.argv",["screener","--dry-run"])
    code=cli.main(); return code,capsys.readouterr().out


@pytest.mark.parametrize('change',[{}, {'no_new_coinalyze_data':True}, {'research_status':'DISABLED','p1_alert_guard':'P1_CONTROL_DISABLED'}, {'source_health':{'status':'RECOVERED_FLOW'}}, {'native_outcomes_status':'PARTIAL','diagnostics_status':'COMPLETE'}, {'native_outcomes_status':'DEFERRED','diagnostics_status':'COMPLETE'}, {'notifications':[{'sent':False,'suppressed':True,'reason':'PRE_SEND_PRICE_GUARD'}]}])
def test_healthy_no_signals_unchanged_or_intentional_disable(monkeypatch,capsys,change):
    item=base();item.update(change)
    code,out=run(monkeypatch,capsys,item)
    assert code==0 and 'scan_health=COMPLETE' in out
    assert 'source_status=' in out and 'active_maintenance=' in out


@pytest.mark.parametrize('change,reason',[({'status':'COINALYZE_TIMEOUT_MAINTENANCE_OK','rows':0,'contract_type':'UNKNOWN','alert_guard':'COINALYZE_TIMEOUT_MAINTENANCE_ONLY'},'SOURCE_SCAN_INCOMPLETE'),({'status':'COINALYZE_FLOW_DEGRADED','source_health':{'status':'DEGRADED_FLOW'}},'SOURCE_DEGRADED_OR_UNAVAILABLE'),({'alert_guard':'UNKNOWN_CONTRACT'},'SOURCE_CONTRACT_GUARDED'),({'active_maintenance':{'status':'PARTIAL'}},'ACTIVE_MAINTENANCE_PARTIAL'),({'chart_budget_incomplete':True},'P1_CHART_BUDGET_EXHAUSTED'),({'retryable_delivery_failures':True},'P1_DELIVERY_RETRYABLE'),({'manual_review_required':True,'manual_review_count':1},'P1_MANUAL_REVIEW_REQUIRED'),({'research_status':'DECISION_PERSIST_ERROR'},'RESEARCH_INCOMPLETE'),({'notifications':[{'reason':'P1_PRIOR_CLAIM_MANUAL_REVIEW','suppressed':True}]},'P1_DELIVERY_GUARDED_OR_UNKNOWN'),({'notifications':[{'delivery':{'delivery_unknown':True}}]},'P1_DELIVERY_GUARDED_OR_UNKNOWN'),({'research_notifications':[{'status':'UNKNOWN'}]},'RESEARCH_DELIVERY_GUARDED_OR_UNKNOWN'),({'telegram_status':'COOLDOWN_ACTIVE','telegram_next_eligible_at':'2027-01-02T00:00:00+00:00'},'TELEGRAM_DELIVERY_DEFERRED_OR_GUARDED'),({'diagnostics_status':'BINANCE_GUARD'},'POST_NOTIFICATION_DIAGNOSTICS_INCOMPLETE'),({'native_outcomes_status':'BINANCE_GUARD'},'NATIVE_OUTCOMES_INCOMPLETE')])
def test_incomplete_is_nonzero_with_reason(monkeypatch,capsys,change,reason):
    item=base();item.update(change)
    code,out=run(monkeypatch,capsys,item)
    assert code==2 and 'scan_health=INCOMPLETE' in out and reason in out


def test_python_module_propagates_exit_status(monkeypatch):
    monkeypatch.setattr(cli,'main',lambda:2)
    with pytest.raises(SystemExit) as exc:runpy.run_module('screener',run_name='__main__')
    assert exc.value.code==2
