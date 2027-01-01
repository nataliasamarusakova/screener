"""Offline regression tests: provider integrity cannot be optimized away."""
from datetime import datetime, timezone, timedelta

import pytest
from screener.binance import BinanceClient, BinanceDataError, SpotMarketClient, SpotDataError
from screener.coinalyze import IncompleteUniverseError, _pagination_next_url, _complete_pagination_url, fetch_table
from screener.models import MarketRow
from screener.metrics import analyze_universe
from screener.scenarios import evaluate_scenarios

BASE = 'https://coinalyze.net/?columns=x&filter=y&contract_type=perpetual'


def test_source_pagination_next_cannot_skip_visible_or_hidden_intermediate_page():
    with pytest.raises(IncompleteUniverseError, match='immediate'):
        _pagination_next_url('<ul class="pagination"><a rel="next" href="?page=3">Next</a></ul>', BASE)


@pytest.mark.parametrize('param', ['columns', 'filter', 'contract_type'])
def test_source_pagination_query_cannot_change_universe(param):
    with pytest.raises(IncompleteUniverseError, match='changed selected'):
        _complete_pagination_url(f'?page=2&{param}=different', BASE)


def test_source_start_page_must_be_one_without_contacting_browser():
    with pytest.raises(IncompleteUniverseError, match='page 1'):
        fetch_table(url=BASE+'&page=2', p_sid='fake', chat_sid='fake')


def _bar(opened, **kw):
    row = [opened, '100', '101', '99', '100', '10', opened+299999,'1000',25,'5','500','0']
    for key, value in kw.items():
        row[int(key[1:])] = value
    return row


def _opened():
    return int(datetime.now(timezone.utc).timestamp()*1000)//300000*300000-300000


def _client(monkeypatch, rows, is_spot=False):
    c = SpotMarketClient(min_interval_sec=0) if is_spot else BinanceClient('https://fapi.binance.com', min_interval_sec=0)
    if not is_spot:
        monkeypatch.setattr(c, 'resolve_symbol', lambda _: 'BTCUSDT')
    monkeypatch.setattr(c, '_get_json', lambda *_args, **_kwargs: rows)
    return c


@pytest.mark.parametrize('is_spot', [False, True])
def test_source_conflicting_duplicate_ohlc_rejected(monkeypatch,is_spot):
    t=_opened(); c=_client(monkeypatch, [_bar(t),_bar(t,i4='99.5')], is_spot)
    with pytest.raises(SpotDataError if is_spot else BinanceDataError,match='Duplicate'):
        c.fetch_candles('BTCUSDT','5m',**({} if is_spot else {'min_candles':1}))


@pytest.mark.parametrize('is_spot',[False,True])
@pytest.mark.parametrize('mode',['negative_low','offgrid','out_of_range','overflow'])
def test_source_invalid_ohlc_not_used(monkeypatch,is_spot,mode):
    t=_opened(); row = {'negative_low':_bar(t,i3='-1'),'offgrid':_bar(t-1),
                            'out_of_range':_bar(t-300000),'overflow':_bar(t,i8=float('inf'))}[mode]
    c=_client(monkeypatch,[row],is_spot)
    args=dict(start_time_ms=t,end_time_ms=t+299999)
    if is_spot:
        assert c.fetch_candles('BTCUSDT','5m',**args)==[]
    else:
        with pytest.raises(BinanceDataError,match='Only 0'):
            c.fetch_candles('BTCUSDT','5m',min_candles=1,allow_stale=True,**args)


@pytest.mark.parametrize('kind',['funding','oi'])
@pytest.mark.parametrize('mode',['duplicate','wrong_symbol','missing_symbol','malformed','out_of_range'])
def test_source_funding_and_oi_never_hide_malformed_or_ambiguous_evidence(monkeypatch,kind,mode):
    t=_opened(); stamp='fundingTime' if kind=='funding' else 'timestamp'
    row={'symbol':'BTCUSDT',stamp:t,**({'fundingRate':'0.0001','markPrice':'100'} if kind=='funding' else {'sumOpenInterest':'12','sumOpenInterestValue':'1200'})}
    other = dict(row)
    if mode=='duplicate': other['fundingRate' if kind=='funding' else 'sumOpenInterest']='0.1'
    elif mode=='wrong_symbol': other.update(symbol='ETHUSDT'); other[stamp]+=1
    elif mode=='missing_symbol': other.pop('symbol'); other[stamp]+=1
    elif mode=='malformed': other.pop('fundingRate' if kind=='funding' else 'sumOpenInterest'); other[stamp]+=1
    else: other[stamp]=t-1
    c=_client(monkeypatch,[row,other]); call=c.fetch_funding_rate_history if kind=='funding' else c.fetch_open_interest_history
    with pytest.raises(BinanceDataError): call('BTCUSDT',start_time_ms=t,end_time_ms=t+299999)


def test_source_short_e_cannot_consume_future_observation():
    row=MarketRow(symbol='ALT',name='ALT',price=10,chg24_pct=-2,
        market_cap_usd=1e9,volume24_usd=2e8,oi_usd=1e8,oi_chg24_pct=-1,oi_chg4h_pct=-.2,
        liq_long24_usd=4e5,liq_short24_usd=6e5,futures_imbalance_4h=-4,spot_imbalance_4h=-5)
    enriched,stats=analyze_universe([row],{})
    now=datetime.now(timezone.utc)
    future=now+timedelta(minutes=4)
    history=[dict(snapshot_at=(future-timedelta(hours=h)).isoformat(),liq_long24_usd=3e5,
        liq_short24_usd=7e5,oi_usd=1e8,oi_chg24_pct=-3,futures_imbalance_4h=1,spot_imbalance_4h=1) for h in (8,4,0)]
    def evaluate(at):
        return next(r for r in evaluate_scenarios(enriched[0],stats,{},history=history,as_of=at,
                      technical={'failed_breakout_rejection':{'confirmed':True}}) if r.scenario.startswith('SHORT E'))
    assert evaluate(now).status=='NOT_MET'
    assert evaluate(future).status=='CONFIRMED_SIGNAL'


@pytest.mark.parametrize('is_spot',[False,True])
def test_source_malformed_duplicate_does_not_disappear_before_uniqueness_check(monkeypatch,is_spot):
    t=_opened();c=_client(monkeypatch,[_bar(t,i3='-1'),_bar(t)],is_spot)
    with pytest.raises(SpotDataError if is_spot else BinanceDataError,match='Duplicate'):
        c.fetch_candles('BTCUSDT','5m',**({} if is_spot else {'min_candles':1}))


@pytest.mark.parametrize('is_spot',[False,True])
def test_source_fractional_epoch_not_truncated_into_valid_bar(monkeypatch,is_spot):
    t=_opened();row=_bar(t,i0=t+0.5);c=_client(monkeypatch,[row],is_spot)
    if is_spot: assert c.fetch_candles('BTCUSDT','5m')==[]
    else:
        with pytest.raises(BinanceDataError,match='Only 0'):
            c.fetch_candles('BTCUSDT','5m',min_candles=1)


@pytest.mark.parametrize('is_spot,status', [(False,451),(True,403),(True,451)])
def test_source_access_block_latches_without_retrying_or_fetching_more_symbols(monkeypatch,is_spot,status):
    c=SpotMarketClient(min_interval_sec=0) if is_spot else BinanceClient('https://fapi.binance.com',min_interval_sec=0)
    calls=[]
    class Response:
        status_code=status
        headers={}
    def get(*a,**k): calls.append(1);return Response()
    monkeypatch.setattr(c.session,'get',get)
    for _ in range(2):
        with pytest.raises(SpotDataError if is_spot else BinanceDataError): c._get_json('/test')
    assert calls==[1]


@pytest.mark.parametrize('actual', [BASE+'&page=3', BASE.replace('filter=y','filter=z')+'&page=2',
    BASE.replace('&filter=y','')+'&page=2', BASE.replace('https://','http://')+'&page=2'])
def test_source_navigation_redirect_must_preserve_actual_table_identity(actual):
    from screener.coinalyze import _verify_loaded_page
    with pytest.raises(IncompleteUniverseError): _verify_loaded_page('',actual,BASE,2)


def test_source_js_page_transition_needs_ordinal_not_just_changed_roster():
    from screener.coinalyze import _verify_loaded_page
    with pytest.raises(IncompleteUniverseError):
        _verify_loaded_page('<ul class="pagination"><li class="active">3</li></ul>',BASE,BASE,2,js=True)
    _verify_loaded_page('<ul class="pagination"><li class="active">2</li></ul>',BASE,BASE,2,js=True)
    _verify_loaded_page('',BASE+'&page=2',BASE,2)
