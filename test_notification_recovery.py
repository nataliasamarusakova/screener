from __future__ import annotations

import json

import pytest

from screener.rearm_failed_notification import rearm_failed_notification


def _record(event_key: str, status: str = "FAILED") -> dict:
    return {
        "record_type": "notification",
        "event_key": event_key,
        "recipient_key": "hmac-sha256:recipient",
        "contract_type": "PERPETUAL",
        "event_state": status,
        "delivery_status": status,
        "sent_at": "2026-11-16T10:00:00+00:00",
    }


def test_rearm_failed_notification_is_read_only_by_default(tmp_path):
    from screener.state_schema import ensure_state_schema
    ensure_state_schema(tmp_path,create=True)
    path = tmp_path / "notifications.jsonl"
    path.write_text(json.dumps(_record("FAILED|event-1")) + "\n")

    result = rearm_failed_notification(
        tmp_path, "FAILED|event-1", "hmac-sha256:recipient", "PERPETUAL",
    )

    assert result["applied"] is False
    assert result["matching_records"] == 1
    assert len(path.read_text().splitlines()) == 1
    assert not list(tmp_path.glob("*.bak"))


def test_rearm_failed_notification_removes_only_exact_failed_record_and_backs_up(tmp_path):
    from screener.state_schema import ensure_state_schema
    ensure_state_schema(tmp_path,create=True)
    path = tmp_path / "notifications.jsonl"
    rows = [_record("FAILED|event-1"), _record("FAILED|event-2")]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))

    result = rearm_failed_notification(
        tmp_path, "FAILED|event-1", "hmac-sha256:recipient", "PERPETUAL", apply=True,
    )

    remaining = [json.loads(line) for line in path.read_text().splitlines()]
    backups = list(tmp_path.glob("notifications.jsonl.before-rearm-*.bak"))
    assert result["applied"] is True
    assert [row["event_key"] for row in remaining] == ["FAILED|event-2"]
    assert len(backups) == 1
    assert len(backups[0].read_text().splitlines()) == 2


def test_rearm_failed_notification_refuses_sent_or_unknown_events(tmp_path):
    from screener.state_schema import ensure_state_schema
    ensure_state_schema(tmp_path,create=True)
    path = tmp_path / "notifications.jsonl"
    rows = [_record("event-1"), _record("event-1", status="SENT")]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))

    with pytest.raises(ValueError, match="not exclusively terminal FAILED"):
        rearm_failed_notification(
            tmp_path, "event-1", "hmac-sha256:recipient", "PERPETUAL", apply=True,
        )
    assert len(path.read_text().splitlines()) == 2
    assert not list(tmp_path.glob("*.bak"))


def _p1_claim(data_dir, event, recipient, *, contract="PERPETUAL", action="P1_ENTRY", generation=0, status=None):
    import hashlib
    from screener.history import ResearchHistory
    base=hashlib.sha256(f"{contract}|{event}".encode()).hexdigest()
    episode=base if generation==0 else hashlib.sha256(f"{base}|{generation}".encode()).hexdigest()
    h=ResearchHistory(data_dir)
    intent={"event_key_sha256":base,"contract_type":contract,"decision_id":"b"*32,
            "message_sha256":"a"*64,"generation":generation,"action":action}
    if action!="P1_CANCEL":
        intent.update(quote_event_ms=1,entry_reference=100.)
    did=h.prepare_delivery(recipient,"BTC","LONG",action,episode,intent=intent)
    if status:
        h.finish_delivery(did,status,reason="OFFLINE_TEST")
    return did


@pytest.mark.parametrize("event,intent_event,action,status,generation",[
    ("entry","entry","P1_ENTRY",None,0),
    ("entry","entry","P1_ENTRY","SENT",0),
    ("entry","entry","P1_ENTRY","UNKNOWN",1),
    ("entry","entry","P1_ENTRY","REJECT",2),
    ("FAILED|CANCEL|entry","CANCEL|entry","P1_CANCEL","REJECT",0),
    ("FAILED|REVERSAL|BTC|LONG|SHORT|new","REVERSAL|BTC|LONG|SHORT|new","P1_REVERSAL","REJECT",0),
])
def test_rearm_durable_p1_claim_preview_blocks_apply_and_preserves_every_byte(tmp_path,event,intent_event,action,status,generation):
    from screener.state_schema import ensure_state_schema
    ensure_state_schema(tmp_path,create=True)
    recipient="hmac-sha256:"+"c"*64
    path=tmp_path/"notifications.jsonl"
    row={**_record(event),"recipient_key":recipient}
    path.write_text(json.dumps(row)+"\n")
    _p1_claim(tmp_path,intent_event,recipient,action=action,status=status,generation=generation)
    before={p.relative_to(tmp_path):p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    preview=rearm_failed_notification(tmp_path,event,recipient,"PERPETUAL")
    assert preview["blocked"] and preview["durable_claim_count"]==1 and not preview["applied"]
    assert (status or "PREPARED") in preview["reason"]
    with pytest.raises(ValueError,match="manual review required"):
        rearm_failed_notification(tmp_path,event,recipient,"PERPETUAL",apply=True)
    assert {p.relative_to(tmp_path):p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}==before


def test_rearm_legacy_not_blocked_by_different_event_recipient_or_contract(tmp_path):
    from screener.state_schema import ensure_state_schema
    ensure_state_schema(tmp_path,create=True)
    recipient="hmac-sha256:"+"c"*64
    path=tmp_path/"notifications.jsonl"
    path.write_text(json.dumps({**_record("entry"),"recipient_key":recipient})+"\n")
    _p1_claim(tmp_path,"other",recipient,status="REJECT")
    _p1_claim(tmp_path,"entry","hmac-sha256:"+"d"*64,status="REJECT")
    _p1_claim(tmp_path,"entry",recipient,contract="ALL_CONTRACTS",status="REJECT")
    preview=rearm_failed_notification(tmp_path,"entry",recipient,"PERPETUAL")
    assert not preview["blocked"] and preview["durable_claim_count"]==0
    applied=rearm_failed_notification(tmp_path,"entry",recipient,"PERPETUAL",apply=True)
    assert applied["applied"] and not path.read_text().strip()
