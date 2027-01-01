"""Offline regression proof against latest published ZIP's real source shape."""
from bs4 import BeautifulSoup
import pytest
from screener.coinalyze import detect_contract_type, parse_table, IncompleteUniverseError
from screener.metrics import analyze_universe
from screener.scenarios import evaluate_scenarios
from test_coinalyze import FIXTURE_HTML, TEST_TABLE_URL

def test_contradictory_dom_contract_selection_must_not_be_perpetual():
    html='<h1>Perpetual Contracts</h1><ul class="tabs"><li class="active">All Contracts</li><li>Perpetual Contracts</li></ul>'
    with pytest.raises(IncompleteUniverseError, match="contract selection conflicts"):
        detect_contract_type(html,TEST_TABLE_URL)

def test_same_unit_generic_oi_must_not_create_false_directional_confirmation():
    soup=BeautifulSoup(FIXTURE_HTML,"lxml")
    first,second=soup.select("tbody tr")
    target=first.find_all("td")
    target[3].string="+3%"
    target[10].string="-0.5%"
    target[11].string="+8%"
    for i in range(18):
        clone=BeautifulSoup(str(second),"lxml").select_one("tr")
        clone["data-coin"]="ALT"+str(i)
        soup.select_one("tbody").append(clone)
    raw,_,_,missing_required=parse_table(str(soup))
    rows,stats=analyze_universe(raw,{})
    result=next(x for x in evaluate_scenarios(rows[0],stats,{},
                technical={"trend_retest_long":{"confirmed":True}}) if x.scenario.startswith("LONG A"))
    print("known OI",raw[0].oi_chg4h_pct,raw[0].oi_chg4h_usd,
          "missing",missing_required, "flags",rows[0].quality_flags, "LONG A",result.status)
    assert raw[0].oi_chg4h_pct is None
    assert result.status != "CONFIRMED_SIGNAL"

def test_growing_unpaginated_table_at_scroll_cap_must_not_return_full():
    from types import SimpleNamespace
    import pytest
    from screener.coinalyze import CoinalyzeError, _page_content
    class Page:
        n = 30
        def goto(self,*a,**kw): return SimpleNamespace(status=200)
        def wait_for_selector(self,*a,**kw): pass
        def wait_for_timeout(self,*a,**kw): pass
        def evaluate(self,script):
            if "document.body.scrollHeight" in script:
                self.n+=1
        def locator(self,sel):
            return SimpleNamespace(count=lambda: 0 if sel==".pagination" else self.n)
        def content(self):
            return "<still-growing-table>"
    p=Page()
    with pytest.raises(CoinalyzeError):
        _page_content(p,TEST_TABLE_URL,1234)

def test_duplicate_usd_unknown_but_independent_pct_preserved():
    from screener.coinalyze import _disambiguate_oi
    cells=BeautifulSoup("<table><tr><td>+2%</td><td>$1m</td><td>$2m</td></tr></table>","lxml").select("td")
    conflicts=set()
    assert _disambiguate_oi(cells,[0,1,2],ambiguous_units=conflicts)==(2.,None)
    assert conflicts=={"usd"}

def test_generic_oi_duplicate_units_on_every_row_remain_unknown_without_schema_shift():
    html='<table><thead><tr><th>Coin</th><th>OI chg 4h</th><th>OI chg 4h</th></tr></thead><tbody><tr data-coin="A"><td>A</td><td>-1%</td><td>+2%</td></tr><tr data-coin="B"><td>B</td><td>-3%</td><td>+4%</td></tr></tbody></table>'
    rows,_,_,missing=parse_table(html)
    assert all(r.oi_chg4h_pct is None and r.oi_chg4h_usd is None for r in rows)
    assert not {"oi_chg4h_pct","oi_chg4h_usd"} & set(missing)  # headers still present, cell values unknown
    assert all("oi_chg4h_pct" in r.raw["invalid_market_fields"] for r in rows)

def test_contract_selected_control_and_generic_heading_can_agree():
    html='<h1>All Contracts | Perpetual Contracts</h1><a aria-selected="true">Perpetual Contracts</a>'
    assert detect_contract_type(html,TEST_TABLE_URL)=="PERPETUAL"
    contradictory=html+'<a class="active">All Contracts</a>'
    with pytest.raises(IncompleteUniverseError, match="contract selection conflicts"):
        detect_contract_type(contradictory,TEST_TABLE_URL)

def test_no_pagination_settled_table_and_explicit_pagination_pass():
    from types import SimpleNamespace
    from screener.coinalyze import _page_content
    class Page:
        n=30
        def __init__(self,pagination): self.pagination=pagination
        def goto(self,*a,**kw): return SimpleNamespace(status=200)
        def wait_for_selector(self,*a,**kw): pass
        def wait_for_timeout(self,*a,**kw): pass
        def evaluate(self,script):
            if self.pagination and "document.body.scrollHeight" in script: self.n+=1
        def locator(self,sel): return SimpleNamespace(count=lambda: int(self.pagination) if sel==".pagination" else self.n)
        def content(self): return "<table></table>"
    for paginated in (True,False):
        assert _page_content(Page(paginated),TEST_TABLE_URL,1234)=="<table></table>"
