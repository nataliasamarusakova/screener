"""Offline adversarial P1 lifecycle durability tests; every Telegram POST is mocked."""
import pytest
from screener import service
from screener.history import ResearchHistory
from screener import telegram as tg
from test_pre_post_guard_v2 import make_entry, Response, FakeClock, active
from test_notification_lifecycle import _activate_short, _enriched, _settings, _waiting_short, _recipient_key
from screener.storage import Store

OK=lambda x:Response(200,{'ok':True,'result':{'message_id':x}})


def records(store):
    return list(ResearchHistory(store.data_dir).iter_deliveries())


@pytest.mark.parametrize('reversal',[False,True])
def test_sent_before_lifecycle_write_crash_no_second_post(monkeypatch,tmp_path,reversal):
    clock,quote,posts,settings,store,result,scan=make_entry(monkeypatch,tmp_path,[.7662,.7663],[OK(1),OK(2)],reversal=reversal)
    original=store.record_notification
    def fail(*a,**kw): raise OSError('synthetic disk failure after accepted POST')
    monkeypatch.setattr(store,'record_notification',fail)
    with pytest.raises(OSError):scan()
    assert len(posts)==1
    assert [r['status'] for r in records(store)]==['PREPARED','SENT']
    assert records(store)[0]['state']==('P1_REVERSAL' if reversal else 'P1_ENTRY')
    monkeypatch.setattr(store,'record_notification',original)
    second=scan()
    assert second[0]['reason']=='P1_PRIOR_CLAIM_MANUAL_REVIEW' and len(posts)==1
    assert len(active(store,settings))==int(reversal)  # old side preserved; no fabricated new entry


def test_hard_kill_in_post_leaves_prepared_and_blocks_other_fingerprint(monkeypatch,tmp_path):
    class Kill(BaseException): pass
    clock,quote,posts,settings,store,result,scan=make_entry(monkeypatch,tmp_path,[.7662,.7663],[OK(1),OK(2)])
    def kill(_url,*,json,timeout):
        posts.append(json)
        raise Kill('accepted then process died')
    monkeypatch.setattr(tg.requests,'post',kill)
    with pytest.raises(Kill):scan()
    assert len(posts)==1 and [r['status'] for r in records(store)]==['PREPARED']
    assert not active(store,settings)
    # New event fingerprint on same symbol; unresolved delivery has no known entry.
    result.technical['trend_retest_long']['retest_open_time_ms']-=1
    monkeypatch.setattr(tg.requests,'post',lambda *a,**k:pytest.fail('second event posted after unresolved intent'))
    second=scan()
    assert second[0]['reason']=='P1_PRIOR_CLAIM_MANUAL_REVIEW' and not active(store,settings)


def test_definite_429_exhaustion_can_claim_one_new_generation(monkeypatch,tmp_path):
    rejected=lambda:Response(429,{'ok':False,'parameters':{'retry_after':0}})
    clock,quote,posts,settings,store,result,scan=make_entry(monkeypatch,tmp_path,[.7662]*4,[rejected(),rejected(),rejected(),OK(2)])
    first=scan()[0]
    assert service._has_retryable_notification_failures([first]) and len(posts)==3
    assert [r['status'] for r in records(store)]==['PREPARED','REJECT']
    assert records(store)[1]['reason']=='P1_RETRYABLE_NOT_DELIVERED'
    assert scan()[0]['sent'] and len(posts)==4
    claims=[r for r in records(store) if r['status']=='PREPARED']
    assert {r['intent']['generation'] for r in claims}=={0,1}
    assert len({r['intent']['event_key_sha256'] for r in claims})==1
    assert not scan() and len(posts)==4


def test_http408_never_retried_on_later_scan(monkeypatch,tmp_path):
    clock,quote,posts,settings,store,result,scan=make_entry(monkeypatch,tmp_path,[.7662,.7663],[Response(408,{}),OK(2)])
    first=scan()[0]
    assert first['delivery']['delivery_unknown'] is True
    assert not service._has_retryable_notification_failures([first])
    assert not scan() and len(posts)==1
    assert [r['status'] for r in records(store)]==['PREPARED','UNKNOWN']


def test_cancellation_sent_before_lifecycle_write_crash_no_second_post(monkeypatch,tmp_path):
    rows=_enriched(); settings=_settings(); store=Store(tmp_path/'data'); _activate_short(store,rows[0],level=.7659)
    result=_waiting_short(rows[0],last_close=.78)
    clock=FakeClock(monkeypatch); posts=[]
    telegram=tg.TelegramClient('mock-token',['chat-1'],min_interval_per_chat_sec=0,min_interval_global_sec=0)
    monkeypatch.setattr(tg.requests,'post',lambda *a,**k: posts.append(k['json']['text']) or OK(2))
    original=store.record_notification
    def fail(*a,**kw):raise OSError('after accepted cancellation')
    monkeypatch.setattr(store,'record_notification',fail)
    def scan():return service._collect_notifications([result],rows,settings,store,False,False,
        fetched_at=clock.base,telegram_client=telegram,technical_by_symbol={rows[0].symbol:result.technical})
    with pytest.raises(OSError):scan()
    assert len(posts)==1 and records(store)[0]['state']=='P1_CANCEL'
    monkeypatch.setattr(store,'record_notification',original)
    ans=scan()
    assert ans[0]['reason']=='P1_PRIOR_CLAIM_MANUAL_REVIEW' and len(posts)==1
    assert len(active(store,settings))==1


def test_remote_prepare_refusal_never_posts_and_does_not_create_new_generation(monkeypatch,tmp_path):
    from screener import research_git
    clock,quote,posts,settings,store,result,scan=make_entry(monkeypatch,tmp_path,[.7662,.7663],[OK(1)])
    settings.research_git_durability=True
    monkeypatch.setattr(research_git,'persist_prepared',lambda *a,**k:False)
    assert scan()[0]['reason']=='P1_PREPARE_UNCONFIRMED' and not posts
    assert scan()[0]['reason']=='P1_PRIOR_CLAIM_MANUAL_REVIEW' and not posts
    assert [r['status'] for r in records(store)]==['PREPARED']


@pytest.mark.parametrize('direction,execution,expected,source',[('LONG','TAKER',.7662,'BINANCE_BEST_ASK'),('LONG','MAKER',.7658,'BINANCE_BEST_BID'),('SHORT','TAKER',.7658,'BINANCE_BEST_BID'),('SHORT','MAKER',.7662,'BINANCE_BEST_ASK')])
def test_exact_executable_side_before_p1_intent_and_post(monkeypatch,tmp_path,direction,execution,expected,source):
    from test_notification_lifecycle import _confirmed_result
    rows=_enriched(); settings=_settings(); store=Store(tmp_path/'data'); settings.shadow_entry_execution_type=execution
    code=f'{direction} A'; result=_confirmed_result(rows[0],direction,code,level=.75 if direction=='LONG' else .78,close=.766)
    if direction=='SHORT':
        hour=result.technical['last_closed_1h']['open_time_ms']
        result.technical['trend_retest_short']={'level':.78,'atr14':.02,'confirmed':True,'retest_open_time_ms':hour}
    clock=FakeClock(monkeypatch); posts=[]
    class Quotes:
        def fetch_book_ticker(self,pair):return {'symbol':pair,'best_bid':.7658,'best_ask':.7662,'event_time_ms':clock.now_ms()}
    telegram=tg.TelegramClient('mock-token',['chat-1'],min_interval_per_chat_sec=0,min_interval_global_sec=0)
    def post(*a,**k):
        claims=records(store)
        assert len(claims)==1 and claims[0]['status']=='PREPARED' and claims[0]['intent']['entry_reference']==pytest.approx(expected)
        posts.append(k['json']['text']);return OK(7)
    monkeypatch.setattr(tg.requests,'post',post)
    out=service._collect_notifications([result],rows,settings,store,True,False,fetched_at=clock.base,binance_client=Quotes(),telegram_client=telegram)
    assert out[0]['sent'] and len(posts)==1
    assert active(store,settings)[0]['pre_send_market_price_source']==source
    assert active(store,settings)[0]['entry_reference']==pytest.approx(expected)


def test_remote_prepare_slow_invalidates_prepared_quote_before_post(monkeypatch,tmp_path):
    from screener import research_git
    clock,quote,posts,settings,store,result,scan=make_entry(monkeypatch,tmp_path,[.7662],[])
    settings.research_git_durability=True
    def slow(*args,**kwargs):clock.elapsed+=31;return True
    monkeypatch.setattr(research_git,'persist_prepared',slow)
    answer=scan()[0]
    assert answer['suppressed'] and not posts
    assert records(store)[1]['status']=='REJECT'
    assert records(store)[1]['reason']=='P1_RETRYABLE_NOT_DELIVERED'
