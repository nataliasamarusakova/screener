from screener.coinalyze import (
    CoinalyzeError,
    CoinalyzeTimeoutError,
    RetryableCoinalyzeError,
    _page_content_with_retry,
    build_session_cookies,
    detect_contract_type,
    fetch_table,
    _pagination_urls,
    _pagination_next_url,
    parse_number,
    parse_table,
)


FIXTURE_HTML = """
<html><body><h1>Perpetual contracts</h1><table><thead><tr>
<th></th><th>Coin</th><th>Price</th><th>Chg 24H</th><th>Mkt Cap</th><th>FDV</th><th>Vol 24H</th><th>Open Interest</th>
<th>OI Chg 24H</th><th>OI Chg 24H</th><th>OI Chg 4H</th><th>OI Chg 4H</th><th>OI Share</th>
<th>OI / VOL24H</th><th>OI / MktCap</th><th>VOL24H / MktCap</th><th>FR AVG</th><th>PFR AVG</th><th>FR AVG OI_W</th><th>PFR AVG OI_W</th>
<th>Liqs. 24H</th><th>Short Liqs. 24H</th><th>Long Liqs. 24H</th><th>Liqs. 24H / Vol 24H</th><th>Liqs. 24H / OI</th>
<th>L/S Ratio (1H)</th><th>Long (1H)</th><th>Short (1H)</th><th>L/S Ratio (1D)</th><th>Long (1D)</th><th>Short (1D)</th>
<th>BTC Corr. 7D</th><th>FUTURES IMBALANCE 4H</th><th>SPOT IMBALANCE 4H</th>
</tr></thead><tbody>
<tr data-coin="BTCUSDT_PERP.A">
<td></td><td><span>Bitcoin</span></td><td>$74,790.08</td><td>-1.47%</td><td>$1.5t</td><td>$1.5t</td><td>$50.2b</td><td>$26.5b</td><td>-0.56%</td><td>$-147.9m</td><td>+1.58%</td><td>$411.1m</td><td>47.57%</td>
<td>0.527</td><td>0.018</td><td>0.033</td><td>+0.0080%</td><td>+0.0072%</td><td>+0.0086%</td><td>+0.0090%</td>
<td>$208.3m</td><td>$19.9m</td><td>$188.4m</td><td>0.0041</td><td>0.0079</td>
<td>1.64</td><td>62.06%</td><td>37.90%</td><td>1.61</td><td>61.70%</td><td>38.27%</td><td>+1.00</td><td>4.9580</td><td>9.5607</td>
</tr>
<tr data-coin="ETHUSDT_PERP.A">
<td></td><td><span>Ethereum</span></td><td>$2,124.33</td><td>-4.97%</td><td>$260.0b</td><td>$260.0b</td><td>$34.4b</td><td>$13.7b</td><td>-8.50%</td><td>$-1.3b</td><td>+1.03%</td><td>$138.7m</td><td>24.55%</td>
<td>0.397</td><td>0.053</td><td>0.132</td><td>+0.0000%</td><td>+0.0007%</td><td>-0.0021%</td><td>+0.0031%</td>
<td>$318.7m</td><td>$24.6m</td><td>$294.1m</td><td>0.0093</td><td>0.0233</td>
<td>1.95</td><td>66.09%</td><td>33.85%</td><td>1.90</td><td>65.44%</td><td>34.50%</td><td>0.82</td><td>4.6794</td><td>8.5289</td>
</tr>
</tbody></table></body></html>
"""
TEST_TABLE_URL = "https://coinalyze.net/?columns=test-columns&filter=test-filter&contract_type=perpetual"


def test_parse_number_keeps_na_missing_and_compact_usd():
    assert parse_number("n/a") is None
    assert parse_number("—") is None
    assert parse_number("$-147.9m") == -147_900_000
    assert parse_number("+0.0080%") == 0.008
    assert parse_number("1.5t") == 1_500_000_000_000


def test_parse_table_maps_duplicate_oi_change_columns_and_custom_imbalance():
    rows, headers, missing, missing_required = parse_table(FIXTURE_HTML)
    assert len(rows) == 2
    assert not missing_required
    assert missing == []
    btc = rows[0]
    assert btc.symbol == "BTCUSDT_PERP.A"
    assert btc.name == "Bitcoin"
    assert btc.oi_chg24_pct == -0.56
    assert btc.oi_chg24_usd == -147_900_000
    assert btc.oi_chg4h_pct == 1.58
    assert btc.oi_chg4h_usd == 411_100_000
    assert btc.futures_imbalance_4h == 4.9580
    assert btc.spot_imbalance_4h == 9.5607
    assert btc.btc_corr7d == 1.0
    assert btc.ls_ratio_1h == 1.64
    assert btc.long_accounts_1h_pct == 62.06
    assert btc.short_accounts_1h_pct == 37.90
    assert btc.long_accounts_1d_pct == 61.70
    assert btc.short_accounts_1d_pct == 38.27
    assert btc.liq_vol_ratio == 0.0041
    assert btc.liq_oi_ratio == 0.0079
    assert "FUTURES IMBALANCE 4H" in headers


def test_parse_table_keeps_leading_row_header_in_column_alignment():
    html = FIXTURE_HTML.replace('<td></td><td><span>Bitcoin</span>', '<th scope="row"></th><td><span>Bitcoin</span>', 1)

    rows, _, _, missing_required = parse_table(html)

    assert not missing_required
    assert rows[0].name == "Bitcoin"
    assert rows[0].price == 74_790.08
    assert rows[0].chg24_pct == -1.47
    assert rows[0].oi_usd == 26_500_000_000
    assert rows[0].futures_imbalance_4h == 4.958


def test_zero_rounded_price_does_not_drop_the_market_row():
    html = FIXTURE_HTML.replace("$74,790.08", "$0.0000")
    rows, _, _, _ = parse_table(html)
    assert len(rows) == 2
    assert rows[0].price is None
    assert rows[0].raw["price_rounded_or_invalid_zero"] is True


def test_negative_volume_capitalization_and_ls_ratios_are_rejected():
    html = FIXTURE_HTML.replace("$1.5t</td><td>$1.5t", "$-1.5t</td><td>$-1.5t", 1)
    html = html.replace("$50.2b</td>", "$-50.2b</td>", 1)
    html = html.replace("<td>1.64</td>", "<td>-1.64</td>", 1)
    html = html.replace("<td>1.61</td>", "<td>-1.61</td>", 1)

    rows, _, _, _ = parse_table(html)
    row = rows[0]

    assert row.market_cap_usd is None
    assert row.fdv_usd is None
    assert row.volume24_usd is None
    assert row.ls_ratio_1h is None
    assert row.ls_ratio_1d is None
    assert {"market_cap_usd", "fdv_usd", "volume24_usd", "ls_ratio_1h", "ls_ratio_1d"}.issubset(
        set(row.raw["invalid_market_fields"])
    )


def test_parser_accepts_data_symbol_attribute_fallback():
    html = FIXTURE_HTML.replace("data-coin=", "data-symbol=")
    rows, _, _, _ = parse_table(html)
    assert {row.symbol for row in rows} == {"BTCUSDT_PERP.A", "ETHUSDT_PERP.A"}


def test_explicit_saved_url_contract_type_wins_over_generic_navigation_text():
    html = "<html><body><nav>All Contracts | Perpetual contracts</nav><table></table></body></html>"
    url = (
        "https://coinalyze.net/?columns=x&filter=y&contract_type=perpetual"
    )
    assert detect_contract_type(html, url) == "PERPETUAL"


def test_explicit_all_contracts_url_is_not_misclassified_as_perpetual():
    html = "<html><body><h1>All Contracts</h1></body></html>"
    assert detect_contract_type(html, "https://coinalyze.net/?contract_type=all") == "ALL_CONTRACTS"


def test_p1_required_market_quality_columns_are_reported_when_missing():
    html = FIXTURE_HTML.replace("<th>VOL24H / MktCap</th>", "<th>Turnover</th>")
    _, _, missing, missing_required = parse_table(html)
    assert "vol_mktcap_ratio" in missing
    assert "vol_mktcap_ratio" in missing_required


def test_session_cookies_match_existing_divergence_main_names_and_scope():
    cookies = build_session_cookies("p-cookie-value", "chat-cookie-value")
    assert [item["name"] for item in cookies] == ["p_sid", "chat_sid", "cookies_accepted"]
    assert cookies[0]["value"] == "p-cookie-value"
    assert cookies[1]["value"] == "chat-cookie-value"
    assert all(item["domain"] == "coinalyze.net" and item["path"] == "/" for item in cookies)


def test_session_cookies_fail_closed_when_either_secret_is_missing():
    try:
        build_session_cookies("only-one", "")
    except CoinalyzeError as exc:
        assert "COINALYZE_CHAT_SID" in str(exc)
    else:
        raise AssertionError("Expected missing-cookie configuration error")


def test_pagination_keeps_user_selected_columns_filter_and_contract_type():
    html = (
        '<html><body><div class="pagination"><a href="?page=2">2</a>'
        '<a href="#page=3">3</a></div></body></html>'
    )
    base = (
        "https://coinalyze.net/?columns=custom-columns&filter=my-filter&contract_type=perpetual"
    )
    urls = _pagination_urls(html, base)
    assert len(urls) == 2
    assert "columns=custom-columns" in urls[1]
    assert "filter=my-filter" in urls[1]
    assert "contract_type=perpetual" in urls[1]
    assert "page=2" in urls[1]


def test_scanner_requires_saved_perpetual_url_as_runtime_secret():
    from screener.coinalyze import CoinalyzeError

    try:
        fetch_table(url="https://coinalyze.net/", p_sid="p", chat_sid="c")
    except CoinalyzeError as exc:
        assert "contract_type=perpetual" in str(exc)
    else:
        raise AssertionError("Expected an explicit Perpetual URL requirement")


def test_fetch_table_uses_session_cookies_and_reads_the_saved_page(monkeypatch):
    import sys
    import types

    html = FIXTURE_HTML
    captured = {"contexts": [], "cookies_by_context": [], "context_kwargs": []}
    goto_calls = []

    class FakeLocator:
        def __init__(self, selector):
            self.selector = selector
            self.first = self

        def count(self):
            return 2 if self.selector == "tbody tr" else 0

    class FakePage:
        def goto(self, target_url, *_args, **_kwargs):
            self.url = target_url
            goto_calls.append(target_url)
            captured["url"] = target_url
            captured["wait_until"] = _kwargs.get("wait_until")
            if len(goto_calls) == 1:
                raise TimeoutError("temporary navigation timeout")

        def wait_for_timeout(self, *_args):
            pass

        def wait_for_selector(self, *_args, **_kwargs):
            pass

        def locator(self, selector):
            return FakeLocator(selector)

        def evaluate(self, *_args):
            pass

        def content(self):
            return html

    class FakeContext:
        def __init__(self):
            captured["contexts"].append(self)

        def add_cookies(self, cookies):
            captured["cookies_by_context"].append(cookies)

        def new_page(self):
            captured.setdefault("browser_order", []).append("new_page")
            return FakePage()

        def close(self):
            pass

    class FakeBrowser:
        def new_context(self, **kwargs):
            captured["context_kwargs"].append(kwargs)
            return FakeContext()

        def close(self):
            pass

    class FakePlaywright:
        chromium = types.SimpleNamespace(launch=lambda **_kwargs: FakeBrowser())

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            pass

    sync_api = types.ModuleType("playwright.sync_api")
    sync_api.sync_playwright = lambda: FakePlaywright()
    playwright_pkg = types.ModuleType("playwright")
    playwright_pkg.sync_api = sync_api
    monkeypatch.setitem(sys.modules, "playwright", playwright_pkg)
    monkeypatch.setitem(sys.modules, "playwright.sync_api", sync_api)
    def record_stealth(target):
        captured["stealth_target"] = target
        captured.setdefault("browser_order", []).append("stealth")

    monkeypatch.setattr("screener.coinalyze._apply_stealth", record_stealth)
    monkeypatch.setattr("screener.coinalyze.time.sleep", lambda _delay: None)

    result = fetch_table(
        url=TEST_TABLE_URL,
        p_sid="session-p",
        chat_sid="session-chat",
        max_pages=5,
    )

    assert result.contract_type == "PERPETUAL"
    assert result.missing_required_columns == []
    assert result.missing_columns == []
    assert captured["url"] == TEST_TABLE_URL
    assert captured["wait_until"] == "commit"
    assert captured["browser_order"].index("stealth") < captured["browser_order"].index("new_page")
    assert captured["stealth_target"] is not None
    assert len(captured["contexts"]) == 2
    assert len(captured["cookies_by_context"]) == 2
    assert all([cookie["name"] for cookie in cookies] == [
        "p_sid", "chat_sid", "cookies_accepted"
    ] for cookies in captured["cookies_by_context"])
    assert all("user_agent" not in kwargs for kwargs in captured["context_kwargs"])
    assert all("extra_http_headers" not in kwargs for kwargs in captured["context_kwargs"])
    assert all(kwargs["locale"] == "en-US" for kwargs in captured["context_kwargs"])
    assert all(kwargs["timezone_id"] == "Europe/Berlin" for kwargs in captured["context_kwargs"])
    assert all(kwargs["screen"] == {"width": 1920, "height": 1080} for kwargs in captured["context_kwargs"])
    assert all(kwargs["device_scale_factor"] == 1 for kwargs in captured["context_kwargs"])
    assert captured["browser_order"].count("stealth") == 2
    assert {row.symbol for row in result.rows} == {"BTCUSDT_PERP.A", "ETHUSDT_PERP.A"}


def test_fetch_table_loads_all_contiguous_pagination_urls_from_first_page(monkeypatch):
    import sys
    import types

    page_urls = [
        TEST_TABLE_URL,
        TEST_TABLE_URL + "&page=2",
        TEST_TABLE_URL + "&page=3",
    ]
    page_rows = [
        ("BTCUSDT_PERP.A", "ETHUSDT_PERP.A"),
        ("BNBUSDT_PERP.A", "SOLUSDT_PERP.A"),
        ("XRPUSDT_PERP.A", "DOGEUSDT_PERP.A"),
    ]
    pagination = (
        '<ul class="pagination">'
        '<li><a href="?page=1">1</a></li>'
        '<li><a href="?page=2">2</a></li>'
        '<li><a href="?page=3">3</a></li>'
        '</ul>'
    )
    html_by_url = {}
    for url, symbols in zip(page_urls, page_rows):
        html = FIXTURE_HTML
        replacements = {
            "BTCUSDT_PERP.A": symbols[0],
            "ETHUSDT_PERP.A": symbols[1],
            "Bitcoin": symbols[0].replace("USDT_PERP.A", ""),
            "Ethereum": symbols[1].replace("USDT_PERP.A", ""),
        }
        for old, new in replacements.items():
            html = html.replace(old, new)
        html = html.replace("</body>", pagination + "</body>")
        html_by_url[url] = html

    captured = {"visited": []}

    class FakeLocator:
        def __init__(self, selector):
            self.selector = selector
            self.first = self

        def count(self):
            if self.selector == "tbody tr":
                return 2
            if self.selector == ".pagination":
                return 1
            return 0

        def locator(self, selector):
            return FakeLocator(selector)

    class FakePage:
        def __init__(self):
            self.url = ""

        def goto(self, target_url, *_args, **_kwargs):
            self.url = target_url
            captured["visited"].append(target_url)

        def wait_for_timeout(self, *_args):
            pass

        def wait_for_selector(self, *_args, **_kwargs):
            pass

        def locator(self, selector):
            return FakeLocator(selector)

        def evaluate(self, *_args):
            pass

        def content(self):
            from urllib.parse import parse_qs, urlparse
            page_number = parse_qs(urlparse(self.url).query).get("page", ["1"])[0]
            canonical_test_url = TEST_TABLE_URL if page_number == "1" else TEST_TABLE_URL + f"&page={page_number}"
            return html_by_url[canonical_test_url]

    class FakeContext:
        def add_cookies(self, _cookies):
            pass

        def new_page(self):
            return FakePage()

        def close(self):
            pass

    class FakeBrowser:
        def new_context(self, **_kwargs):
            return FakeContext()

        def close(self):
            pass

    class FakePlaywright:
        chromium = types.SimpleNamespace(launch=lambda **_kwargs: FakeBrowser())

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            pass

    sync_api = types.ModuleType("playwright.sync_api")
    sync_api.sync_playwright = lambda: FakePlaywright()
    playwright_pkg = types.ModuleType("playwright")
    playwright_pkg.sync_api = sync_api
    monkeypatch.setitem(sys.modules, "playwright", playwright_pkg)
    monkeypatch.setitem(sys.modules, "playwright.sync_api", sync_api)
    monkeypatch.setattr("screener.coinalyze._apply_stealth", lambda _page: None)

    result = fetch_table(
        url=TEST_TABLE_URL,
        p_sid="session-p",
        chat_sid="session-chat",
        max_pages=5,
    )

    from urllib.parse import parse_qs, urlparse
    visited_pages = [parse_qs(urlparse(item).query).get("page", ["1"])[0] for item in captured["visited"]]
    assert visited_pages == ["1", "2", "3"]
    assert all("columns=test-columns" in item and "filter=test-filter" in item for item in captured["visited"])
    assert result.pages_loaded == 3
    assert len(result.rows) == 6
    assert {row.symbol for row in result.rows} == {
        "BTCUSDT_PERP.A", "ETHUSDT_PERP.A",
        "BNBUSDT_PERP.A", "SOLUSDT_PERP.A",
        "XRPUSDT_PERP.A", "DOGEUSDT_PERP.A",
    }

    # A known page count beyond the configured cap must fail closed before
    # returning a partial market universe.
    import pytest
    from screener.coinalyze import IncompleteUniverseError
    captured["visited"].clear()
    with pytest.raises(IncompleteUniverseError, match="превышает лимит"):
        fetch_table(
            url=TEST_TABLE_URL,
            p_sid="session-p",
            chat_sid="session-chat",
            max_pages=2,
        )
    assert len(captured["visited"]) == 1


def test_coinalyze_navigation_retries_transient_timeouts_with_exponential_backoff(monkeypatch):
    import screener.coinalyze as coinalyze_module

    calls = []
    delays = []

    timeouts = []

    def flaky_page_content(_page, _url, _timeout_ms):
        calls.append(1)
        timeouts.append(_timeout_ms)
        if len(calls) < 3:
            raise TimeoutError("navigation timed out")
        return FIXTURE_HTML

    monkeypatch.setattr(coinalyze_module, "_page_content", flaky_page_content)
    monkeypatch.setattr(coinalyze_module.time, "sleep", delays.append)

    html = _page_content_with_retry(
        object(), TEST_TABLE_URL, timeout_ms=45_000, attempts=3,
        retry_backoff_sec=2.0, jitter_sec=0,
    )

    assert html == FIXTURE_HTML
    assert len(calls) == 3
    assert delays == [5.0, 15.0]
    assert timeouts == [45_000, 60_000, 60_000]



def test_coinalyze_navigation_recreates_context_and_page_after_timeout(monkeypatch):
    import screener.coinalyze as coinalyze_module

    closed = []
    created = []
    pages = [object(), object()]

    class Resource:
        def __init__(self, label):
            self.label = label

        def close(self):
            closed.append(self.label)

    contexts = [Resource("context-1"), Resource("context-2")]

    def factory(attempt):
        created.append(attempt)
        return contexts[attempt - 1], pages[attempt - 1]

    calls = []

    def flaky(page, _url, _timeout_ms):
        calls.append(page)
        if len(calls) == 1:
            raise TimeoutError("navigation timed out")
        return FIXTURE_HTML

    monkeypatch.setattr(coinalyze_module, "_page_content", flaky)
    monkeypatch.setattr(coinalyze_module.time, "sleep", lambda _delay: None)
    session = {"context": contexts[0], "page": pages[0]}

    result = _page_content_with_retry(
        pages[0], TEST_TABLE_URL, 45_000, attempts=2,
        page_factory=factory, session_ref=session, jitter_sec=0,
    )

    assert result == FIXTURE_HTML
    assert calls == pages
    assert created == [2]
    assert "context-1" in closed and "context-2" not in closed
    assert session == {"context": contexts[1], "page": pages[1]}


def test_coinalyze_navigation_diagnostics_log_only_safe_document_metadata(caplog):
    import logging
    from types import SimpleNamespace
    from screener.coinalyze import _attach_navigation_diagnostics

    handlers = {}
    class FakePage:
        def on(self, event, callback):
            handlers[event] = callback

    page = FakePage()
    _attach_navigation_diagnostics(page, 2)
    secret = "TOP_SECRET_COOKIE_VALUE"
    request_headers = {
        "accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "accept-language": "en-US",
        "user-agent": "Mozilla/5.0 Chrome/161.0.0.0 Safari/537.36",
        "sec-fetch-dest": "document",
        "sec-fetch-mode": "navigate",
        "sec-fetch-site": "none",
        "cookie": secret,
        "authorization": f"Bearer {secret}",
    }
    request = SimpleNamespace(
        resource_type="document", headers=request_headers,
        failure=f"failed https://coinalyze.net/?sid={secret}",
    )
    response = SimpleNamespace(
        request=SimpleNamespace(resource_type="document"),
        status=503,
        headers={"server": "cloudflare", "cf-ray": "abc123-FRA", "cf-mitigated": "challenge", "set-cookie": secret},
    )

    with caplog.at_level(logging.INFO, logger="screener.coinalyze"):
        handlers["request"](request)
        handlers["response"](response)
        handlers["requestfailed"](request)

    output = caplog.text
    assert "accept-language" in output and "en-US" in output
    assert "sec-fetch-mode" in output and "navigate" in output
    assert "user-agent" in output and "Chrome/161.0.0.0" in output
    assert "status=503" in output
    assert "cloudflare" in output and "abc123-FRA" in output and "challenge" in output
    assert "TOP_SECRET_COOKIE_VALUE" not in output
    assert "coinalyze.net" not in output
    assert "set-cookie" not in output
    assert "authorization" not in output
    assert "cookie" not in output


def test_coinalyze_navigation_does_not_retry_expired_cookies(monkeypatch):
    import screener.coinalyze as coinalyze_module
    calls = []

    def expired(_page, _url, _timeout_ms):
        calls.append(1)
        raise CoinalyzeError("Coinalyze cookies expired; refresh session")

    monkeypatch.setattr(coinalyze_module, "_page_content", expired)
    monkeypatch.setattr(coinalyze_module.time, "sleep", lambda _delay: None)
    import pytest
    with pytest.raises(CoinalyzeError, match="cookies expired"):
        _page_content_with_retry(object(), TEST_TABLE_URL, 45_000, attempts=3)
    assert len(calls) == 1

def test_coinalyze_navigation_does_not_retry_unexpected_programming_errors(monkeypatch):
    import screener.coinalyze as coinalyze_module

    calls = []

    def broken_page(_page, _url, _timeout_ms):
        calls.append(1)
        raise ValueError("unexpected parser bug")

    monkeypatch.setattr(coinalyze_module, "_page_content", broken_page)
    monkeypatch.setattr(coinalyze_module.time, "sleep", lambda _delay: None)

    try:
        _page_content_with_retry(object(), TEST_TABLE_URL, timeout_ms=45_000, attempts=4)
    except ValueError as exc:
        assert "parser bug" in str(exc)
    else:
        raise AssertionError("Unexpected programming errors must not be retried")

    assert len(calls) == 1


def test_coinalyze_navigation_does_not_retry_permanent_authentication_error(monkeypatch):
    import screener.coinalyze as coinalyze_module

    calls = []

    def unauthenticated_page(_page, _url, _timeout_ms):
        calls.append(1)
        raise CoinalyzeError("Coinalyze session is not authenticated")

    monkeypatch.setattr(coinalyze_module, "_page_content", unauthenticated_page)
    monkeypatch.setattr(coinalyze_module.time, "sleep", lambda _delay: None)

    try:
        _page_content_with_retry(object(), TEST_TABLE_URL, timeout_ms=45_000, attempts=4)
    except CoinalyzeError as exc:
        assert "not authenticated" in str(exc)
    else:
        raise AssertionError("Expected a permanent authentication error")

    assert len(calls) == 1


def test_coinalyze_timeout_restarts_entire_browser_process(monkeypatch):
    import screener.coinalyze as coinalyze_module

    closed = []
    class Resource:
        def __init__(self, label):
            self.label = label
        def close(self):
            closed.append(self.label)

    old_browser, new_browser = Resource("browser-old"), Resource("browser-new")
    old_context, new_context = Resource("context-old"), Resource("context-new")
    old_page, new_page = Resource("page-old"), Resource("page-new")
    calls = []

    def page_content(page, _url, _timeout_ms):
        calls.append(page)
        if page is old_page:
            raise TimeoutError("navigation timeout")
        return FIXTURE_HTML

    restarts = []
    def restart(attempt):
        restarts.append(attempt)
        old_browser.close()
        return new_browser, new_context, new_page

    monkeypatch.setattr(coinalyze_module, "_page_content", page_content)
    monkeypatch.setattr(coinalyze_module.time, "sleep", lambda _delay: None)
    session = {"browser": old_browser, "context": old_context, "page": old_page}
    result = _page_content_with_retry(
        old_page, TEST_TABLE_URL, 1000, attempts=2, browser_restart_factory=restart,
        session_ref=session, jitter_sec=0,
    )

    assert result == FIXTURE_HTML
    assert restarts == [2]
    assert calls == [old_page, new_page]
    assert "browser-old" in closed
    assert "page-old" in closed and "context-old" in closed
    assert session == {"browser": new_browser, "context": new_context, "page": new_page}


def test_coinalyze_root_probe_is_credential_free_and_logs_only_safe_metadata(monkeypatch, caplog):
    import logging
    import urllib.request
    import screener.coinalyze as coinalyze_module

    captured = {}
    class Response:
        status = 204
        def __enter__(self): return self
        def __exit__(self, *_args): return False
        def getcode(self): return self.status

    class FakeOpener:
        def open(self, request, timeout):
            captured["url"] = request.full_url
            captured["headers"] = dict(request.header_items())
            captured["timeout"] = timeout
            return Response()

    monkeypatch.setattr(urllib.request, "build_opener", lambda: FakeOpener())
    caplog.set_level(logging.WARNING, logger="screener.coinalyze")
    result = coinalyze_module._probe_coinalyze_root(timeout_seconds=10.0)

    assert captured["url"] == "https://coinalyze.net/"
    assert "?" not in captured["url"] and "cookie" not in {k.lower() for k in captured["headers"]}
    assert captured["timeout"] == 10.0
    assert result["status_code"] == 204
    assert set(result) == {"status_code", "error_type", "elapsed_ms"}
    assert "https://" not in caplog.text and "cookie" not in caplog.text.lower()


def test_coinalyze_retry_exhaustion_runs_exactly_one_root_probe(monkeypatch):
    import pytest
    import screener.coinalyze as coinalyze_module
    calls = []
    def timeout(*_args):
        raise TimeoutError("private query=https://secret.invalid/?token=do-not-log")
    monkeypatch.setattr(coinalyze_module, "_page_content", timeout)
    monkeypatch.setattr(coinalyze_module, "_probe_coinalyze_root", lambda **kwargs: calls.append(kwargs))
    monkeypatch.setattr(coinalyze_module.time, "sleep", lambda _delay: None)
    with pytest.raises(CoinalyzeTimeoutError):
        _page_content_with_retry(object(), TEST_TABLE_URL, 1000, attempts=3, jitter_sec=0)
    assert calls == [{"timeout_seconds": 10.0}]


def test_coinalyze_navigation_fails_closed_after_all_retry_attempts(monkeypatch):
    import screener.coinalyze as coinalyze_module

    calls = []

    def always_timeout(_page, _url, _timeout_ms):
        calls.append(1)
        raise TimeoutError("navigation timed out")

    monkeypatch.setattr(coinalyze_module, "_page_content", always_timeout)
    monkeypatch.setattr(coinalyze_module, "_probe_coinalyze_root", lambda **_kwargs: {"status_code": 200})
    monkeypatch.setattr(coinalyze_module.time, "sleep", lambda _delay: None)

    try:
        _page_content_with_retry(
            object(), TEST_TABLE_URL, timeout_ms=12_345, attempts=3, retry_backoff_sec=0
        )
    except CoinalyzeError as exc:
        assert "после 3 попыток" in str(exc)
        assert "timeout=12345ms" in str(exc)
    else:
        raise AssertionError("A failed scrape must not return partial or stale market data")

    assert len(calls) == 3


def test_scan_marks_failed_and_never_analyzes_old_data_when_coinalyze_is_unavailable(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace

    import pytest
    import screener.service as service_module

    data_dir = tmp_path / "data"
    settings = SimpleNamespace(
        data_dir=data_dir,
        dry_run=False,
        coinalyze_url=TEST_TABLE_URL,
        coinalyze_p_sid="p-session",
        coinalyze_chat_sid="chat-session",
        coinalyze_max_pages=20,
        coinalyze_headless=True,
        coinalyze_timeout_ms=45_000, telegram_chat_ids=[],
    )

    def unavailable_source(**_kwargs):
        raise CoinalyzeError("Coinalyze unavailable after retries")

    monkeypatch.setattr(service_module, "fetch_table", unavailable_source)

    result = service_module.run_scan_once(settings, dry_run=False)
    assert result["status"] == "COINALYZE_SOURCE_ERROR_MAINTENANCE_OK"
    assert not result["poll_state_updated"] and not result["notifications"]

    run_records = [json.loads(line) for line in (data_dir / "runs.jsonl").read_text().splitlines()]
    assert [record["record_type"] for record in run_records] == ["run_started", "run_finished"]
    assert run_records[-1]["status"] == "COINALYZE_SOURCE_ERROR_MAINTENANCE_OK"
    assert run_records[-1]["row_count"] == 0
    assert (data_dir / "notifications.jsonl").read_text() == ""


def test_coinalyze_table_readiness_failure_is_retryable_but_login_is_not():
    class FakeLocator:
        def __init__(self, text):
            self.text = text

        def inner_text(self, **_kwargs):
            return self.text

    class FakePage:
        def __init__(self, body_text):
            self.body_text = body_text

        def goto(self, *_args, **kwargs):
            assert kwargs["wait_until"] == "commit"

        def content(self):
            return "<html></html>"

        def wait_for_selector(self, *_args, **_kwargs):
            raise TimeoutError("table not ready")

        def locator(self, _selector):
            return FakeLocator(self.body_text)

    from screener.coinalyze import _page_content

    try:
        _page_content(FakePage("temporary empty response"), TEST_TABLE_URL, 1000)
    except RetryableCoinalyzeError:
        pass
    else:
        raise AssertionError("A missing table after timeout should be retryable")

    try:
        _page_content(FakePage("Please sign in to continue"), TEST_TABLE_URL, 1000)
    except CoinalyzeError as exc:
        assert not isinstance(exc, RetryableCoinalyzeError)
        assert "cookies" in str(exc)
    else:
        raise AssertionError("An expired session should be a permanent error")


def test_volume_24h_market_capitalization_header_alias():
    html = FIXTURE_HTML.replace("<th>VOL24H / MktCap</th>", "<th>Volume 24H / Market Capitalization</th>")
    rows, _, missing, missing_required = parse_table(html)
    assert "vol_mktcap_ratio" not in missing
    assert "vol_mktcap_ratio" not in missing_required
    assert rows[0].vol_mktcap_ratio == 0.033


def test_coin_name_uses_header_index_not_assumed_second_cell():
    html = FIXTURE_HTML.replace("<th></th><th>Coin</th>", "<th>Coin</th>")
    html = html.replace("<td></td><td><span>Bitcoin</span></td>", "<td><span>Bitcoin</span></td>")
    html = html.replace("<td></td><td><span>Ethereum</span></td>", "<td><span>Ethereum</span></td>")
    rows, _, _, _ = parse_table(html)
    assert rows[0].name == "Bitcoin"
    assert rows[1].name == "Ethereum"


def test_parser_rejects_negative_liquidation_amounts_without_dropping_market_row():
    html = (
        FIXTURE_HTML
        .replace("$208.3m", "$-208.3m", 1)
        .replace("$19.9m", "$-19.9m", 1)
        .replace("$188.4m", "$-188.4m", 1)
    )

    rows, _, _, _ = parse_table(html)

    assert len(rows) == 2
    btc = rows[0]
    assert btc.liq_total24_usd is None
    assert btc.liq_short24_usd is None
    assert btc.liq_long24_usd is None
    assert set(btc.raw["invalid_market_fields"]) == {
        "liq_total24_usd", "liq_short24_usd", "liq_long24_usd"
    }


def test_parser_rejects_imbalance_outside_physical_range():
    html = (
        FIXTURE_HTML
        .replace("4.9580", "104.9580", 1)
        .replace("9.5607", "-109.5607", 1)
    )

    rows, _, _, _ = parse_table(html)

    assert len(rows) == 2
    btc = rows[0]
    assert btc.futures_imbalance_4h is None
    assert btc.spot_imbalance_4h is None
    assert set(btc.raw["invalid_market_fields"]) == {
        "futures_imbalance_4h", "spot_imbalance_4h"
    }


def test_parse_table_ignores_unrelated_tables_and_grouped_headers():
    unrelated = "<table><thead><tr><th>Layout</th></tr></thead><tbody><tr><td>menu</td></tr></tbody></table>"
    grouped_header = "<tr><th colspan='34'>Grouped market columns</th></tr>"
    html = FIXTURE_HTML.replace("<thead><tr>", f"<thead>{grouped_header}<tr>", 1)
    rows, headers, _, missing_required = parse_table(unrelated + html)

    assert [row.symbol for row in rows] == ["BTCUSDT_PERP.A", "ETHUSDT_PERP.A"]
    assert "Coin" in headers
    assert missing_required == []


def test_parse_table_rejects_duplicate_symbol_within_one_page():
    import re
    import pytest

    row = re.search(r"<tr data-coin=\"BTCUSDT_PERP\.A\">.*?</tr>", FIXTURE_HTML, re.S).group(0)
    html = FIXTURE_HTML.replace("</tbody>", row + "</tbody>", 1)

    with pytest.raises(CoinalyzeError, match="Duplicate Coinalyze symbol BTCUSDT_PERP.A"):
        parse_table(html)


def test_parse_table_rejects_out_of_range_btc_correlation():
    html = FIXTURE_HTML.replace("+1.00</td>", "1.20</td>", 1)
    rows, _, _, _ = parse_table(html)

    assert rows[0].btc_corr7d is None
    assert "btc_corr7d" in rows[0].raw["invalid_market_fields"]


def test_pagination_next_disabled_checks_bootstrap_parent_state():
    from screener.coinalyze import _pagination_next_is_disabled

    class FakeButton:
        def __init__(self, *, visible=True, disabled=False):
            self.visible = visible
            self.disabled = disabled

        def is_visible(self):
            return self.visible

        def evaluate(self, _script):
            return self.disabled

        def get_attribute(self, _name):
            return None

    assert _pagination_next_is_disabled(FakeButton(disabled=True)) is True
    assert _pagination_next_is_disabled(FakeButton(visible=False)) is True
    assert _pagination_next_is_disabled(FakeButton()) is False


def test_parse_number_handles_mixed_and_decimal_comma_formats():
    assert parse_number("1.234,56") == 1234.56
    assert parse_number("4,9580") == 4.958
    assert parse_number("1,234.56") == 1234.56
    assert parse_number("1,234") == 1234.0
    assert parse_number("–") is None


def test_duplicate_oi_column_without_unit_is_not_guessed_as_usd():
    from bs4 import BeautifulSoup
    from screener.coinalyze import _disambiguate_oi

    cells = BeautifulSoup("<table><tr><td>1.58</td><td>$250k</td></tr></table>", "lxml").select("td")
    percent, usd = _disambiguate_oi(cells, [0, 1])
    assert percent is None
    assert usd == 250_000


def test_pagination_accepts_www_variant_of_same_coinalyze_host():
    html = '<div class="pagination"><a href="https://www.coinalyze.net/?page=2">2</a></div>'
    urls = _pagination_urls(html, "https://coinalyze.net/?columns=x&contract_type=perpetual")
    assert len(urls) == 2
    assert "www.coinalyze.net" in urls[1]
    assert "columns=x" in urls[1]


def test_one_hour_long_short_ratio_is_optional_for_p1_schema():
    from screener.coinalyze import REQUIRED_FOR_P1

    # P1 scenarios use the 1D account ratio; the 1H ratio is parsed for
    # diagnostics only and must not disable every alert when absent.
    assert "ls_ratio_1h" not in REQUIRED_FOR_P1
    assert "ls_ratio_1d" in REQUIRED_FOR_P1



def test_parse_number_extracts_compact_suffix_before_thousands_separator():
    assert parse_number("$1,234M") == 1_234_000_000
    assert parse_number("$1,234K") == 1_234_000
    assert parse_number("$-1,234M") == -1_234_000_000
    assert parse_number("1,234.56M") == 1_234_560_000
    assert parse_number("1.234,56M") == 1_234_560_000
    assert parse_number("1.2M USD") == 1_200_000
    assert parse_number("1,234 USDT") == 1_234
    assert parse_number("-1.17%") == -1.17


def test_sequential_pagination_url_discovery_reuses_all_contiguous_links():
    from screener.coinalyze import _sequential_pagination_urls

    html = (
        '<div class="pagination">'
        '<a href="?page=1">1</a>'
        '<a href="?page=2">2</a>'
        '<a href="?page=3">3</a>'
        '</div>'
    )
    urls = _sequential_pagination_urls(html, TEST_TABLE_URL)

    assert len(urls) == 2
    assert "page=2" in urls[0]
    assert "page=3" in urls[1]
    assert all("columns=test-columns" in url for url in urls)
    assert all("filter=test-filter" in url for url in urls)
    assert all("contract_type=perpetual" in url for url in urls)


def test_sequential_pagination_url_discovery_rejects_hidden_page_gaps():
    from screener.coinalyze import _sequential_pagination_urls

    html = (
        '<div class="pagination">'
        '<a href="?page=2">2</a>'
        '<a href="?page=3">3</a>'
        '<span class="ellipsis">...</span>'
        '<a href="?page=8">8</a>'
        '</div>'
    )

    assert _sequential_pagination_urls(html, TEST_TABLE_URL) == []


def test_javascript_pagination_finds_only_the_immediate_numeric_page_button():
    from screener.coinalyze import _find_js_pagination_next_button

    class FakeCandidate:
        def __init__(self, label):
            self.label = label

        def inner_text(self):
            return self.label

        def is_visible(self):
            return True

        def evaluate(self, _script):
            return False

        def get_attribute(self, _name):
            return None

    class FakeLocator:
        def __init__(self, count=0):
            self.first = self
            self._count = count

        def count(self):
            return self._count

        def locator(self, _selector):
            return FakeLocator()

    class FakePage:
        def __init__(self, candidates):
            self.candidates = candidates

        def locator(self, _selector):
            return FakeLocator(count=1)

        def query_selector_all(self, _selector):
            return self.candidates

    html = (
        '<ul class="pagination">'
        '<li class="active">1</li>'
        '<li><button>2</button></li>'
        '<li><span class="ellipsis">...</span></li>'
        '<li><a href="?page=8">8</a></li>'
        '</ul>'
    )
    from screener.coinalyze import _pagination_next_url
    assert _pagination_next_url(html, TEST_TABLE_URL) is None

    immediate = FakeCandidate("2")
    distant = FakeCandidate("8")

    selected = _find_js_pagination_next_button(
        FakePage([distant, immediate]), html, TEST_TABLE_URL
    )
    assert selected is immediate

    assert _find_js_pagination_next_button(
        FakePage([distant]), html, TEST_TABLE_URL
    ) is None

    disabled_next_html = html.replace("<button>2</button>", '<button disabled="disabled">2</button>')
    import pytest
    from screener.coinalyze import IncompleteUniverseError
    with pytest.raises(IncompleteUniverseError, match="refusing to skip hidden pages"):
        _pagination_next_url(disabled_next_html, TEST_TABLE_URL)


def test_wait_for_javascript_pagination_transition_polls_until_first_row_changes():
    from screener.coinalyze import _wait_for_table_transition

    class FakeRows:
        def __init__(self, page):
            self.page = page
            self.first = self

        def get_attribute(self, name):
            self.page.reads += 1
            symbol = "OLD" if self.page.reads < 2 else "NEW"
            return symbol if name in {"data-coin", "data-symbol"} else None

    class FakePage:
        def __init__(self):
            self.reads = 0
            self.waits = []

        def wait_for_timeout(self, milliseconds):
            self.waits.append(milliseconds)

        def locator(self, _selector):
            return FakeRows(self)

    page = FakePage()
    assert _wait_for_table_transition(page, "OLD", attempts=5, interval_ms=250) is True
    assert len(page.waits) == 2
    assert page.waits == [250, 250]


def test_pagination_ignores_page_one_alias_of_base_url():
    html = '<div class="pagination"><a href="?page=1">1</a><a href="?page=2">2</a></div>'
    base = "https://coinalyze.net/?columns=x&contract_type=perpetual"
    urls = _pagination_urls(html, base)
    assert len(urls) == 2
    assert "page=2" in urls[1]


def test_pagination_walks_next_page_and_fails_closed_at_bootstrap_ellipsis():
    html = (
        '<ul class="pagination">'
        '<li><a href="?page=1">1</a></li>'
        '<li><a href="?page=2">2</a></li>'
        '<li><a href="?page=3">3</a></li>'
        '<li class="disabled"><span>...</span></li>'
        '<li><a href="?page=8">8</a></li>'
        '</ul>'
    )
    base = "https://coinalyze.net/?columns=x&contract_type=perpetual&page=1"
    from urllib.parse import parse_qs, urlparse
    assert parse_qs(urlparse(_pagination_next_url(html, base)).query)["page"] == ["2"]
    from screener.coinalyze import IncompleteUniverseError
    with __import__("pytest").raises(IncompleteUniverseError, match="skip hidden pages"):
        _pagination_next_url(html, base.replace("page=1", "page=3"))


def test_pagination_uses_explicit_next_link_across_hidden_page_range():
    html = (
        '<ul class="pagination">'
        '<li><a href="?page=2">2</a></li>'
        '<li class="next"><a rel="next" href="?page=4">Next</a></li>'
        '</ul>'
    )
    base = "https://coinalyze.net/?columns=x&contract_type=perpetual&page=3"
    from urllib.parse import parse_qs, urlparse
    assert parse_qs(urlparse(_pagination_next_url(html, base)).query)["page"] == ["4"]


def test_single_generic_oi_change_column_is_classified_from_cell_unit_not_as_usd():
    html = """
    <table><thead><tr><th>Coin</th><th>Open Interest Change 24H</th><th>OI Chg 4H</th></tr></thead>
    <tbody><tr data-coin="ALTUSDT_PERP"><td>ALT</td><td>-1.17%</td><td>$1.2M</td></tr></tbody></table>
    """
    rows, _, _, missing_required = parse_table(html)
    row = rows[0]

    assert row.oi_chg24_pct == -1.17
    assert row.oi_chg24_usd is None
    assert row.oi_chg4h_pct is None
    assert row.oi_chg4h_usd == 1_200_000
    assert "oi_chg24_usd" in missing_required
    assert "oi_chg24_pct" not in missing_required
    assert "oi_chg4h_pct" in missing_required


def test_single_bare_generic_oi_change_column_remains_ambiguous():
    html = """
    <table><thead><tr><th>Coin</th><th>OI Chg 24H</th></tr></thead>
    <tbody><tr data-coin="ALTUSDT_PERP"><td>ALT</td><td>-1.17</td></tr></tbody></table>
    """
    rows, _, _, missing_required = parse_table(html)
    assert rows[0].oi_chg24_pct is None
    assert rows[0].oi_chg24_usd is None
    assert "oi_chg24_pct" in missing_required
    assert "oi_chg24_usd" in missing_required


def test_javascript_next_control_is_deferred_to_browser_click_instead_of_skipping_pages():
    html = (
        '<ul class="pagination">'
        '<li><a href="?page=1">1</a></li>'
        '<li><a href="?page=2">2</a></li>'
        '<li><a href="?page=3">3</a></li>'
        '<li><span class="ellipsis">...</span></li>'
        '<li><a href="?page=8">8</a></li>'
        '<li class="next"><a href="#" aria-label="Next">Next</a></li>'
        '</ul>'
    )
    base = "https://coinalyze.net/?columns=x&contract_type=perpetual&page=3"
    assert _pagination_next_url(html, base) is None


def test_parse_table_accepts_unicode_coin_ticker_without_changing_identity():
    html = FIXTURE_HTML.replace(
        'data-coin="BTCUSDT_PERP.A"', 'data-coin="牛来"', 1
    ).replace("<span>Bitcoin</span>", "<span>牛来</span>", 1)

    rows, _, _, _ = parse_table(html)

    assert rows[0].symbol == "牛来"
    assert rows[0].source_symbol == "牛来"
    assert rows[0].name == "牛来"


def test_parse_table_rejects_symbol_delimiter_injection():
    html = """
    <table><thead><tr><th>Coin</th></tr></thead>
    <tbody><tr data-coin="BTC|SHORT|INJECT"><td>Bitcoin</td></tr></tbody></table>
    """
    from screener.coinalyze import CoinalyzeError
    import pytest
    with pytest.raises(CoinalyzeError, match="unsafe event identity"):
        parse_table(html)


def test_javascript_pagination_falls_back_to_dom_click_when_overlay_intercepts():
    from screener.coinalyze import _click_js_pagination_next_with_retry

    class FakeCandidate:
        def __init__(self, page):
            self.page = page
            self.click_calls = 0
            self.dom_click_calls = 0

        def inner_text(self):
            return "2"

        def is_visible(self):
            return True

        def evaluate(self, script):
            if "node.click()" in script:
                self.dom_click_calls += 1
                self.page.symbol = "NEW"
                return None
            return False

        def get_attribute(self, _name):
            return None

        def click(self, timeout=None):
            self.click_calls += 1
            raise TimeoutError("pagination overlay intercepted pointer events")

    class FakeLocator:
        def __init__(self, count=0):
            self.first = self
            self._count = count

        def count(self):
            return self._count

        def locator(self, _selector):
            return FakeLocator()

    class FakeRows:
        def __init__(self, page):
            self.page = page
            self.first = self

        def get_attribute(self, name):
            return self.page.symbol if name in {"data-coin", "data-symbol"} else None

    class FakePage:
        def __init__(self):
            self.symbol = "OLD"
            self.button = FakeCandidate(self)

        def locator(self, selector):
            return FakeRows(self) if selector == "tbody tr" else FakeLocator(count=1)

        def query_selector_all(self, _selector):
            return [self.button]

        def wait_for_timeout(self, _milliseconds):
            return None

    page = FakePage()
    html = '<div class="pagination"><button>2</button></div>'

    assert _click_js_pagination_next_with_retry(
        page, html, TEST_TABLE_URL, "OLD", attempts=2, retry_backoff_sec=0
    ) is True
    assert page.button.click_calls == 1
    assert page.button.dom_click_calls == 1
    assert page.symbol == "NEW"


def test_javascript_pagination_fails_closed_when_dom_click_does_not_advance():
    import pytest
    from screener.coinalyze import IncompleteUniverseError, _click_js_pagination_next_with_retry

    class FakeCandidate:
        def inner_text(self):
            return "2"

        def is_visible(self):
            return True

        def evaluate(self, script):
            if "node.click()" in script:
                return None
            return False

        def get_attribute(self, _name):
            return None

        def click(self, timeout=None):
            raise TimeoutError("overlay intercepted pointer events")

    class FakeLocator:
        first = None

        def __init__(self, count=0):
            self.first = self
            self._count = count

        def count(self):
            return self._count

        def locator(self, _selector):
            return FakeLocator()

    class FakeRows:
        first = None

        def __init__(self):
            self.first = self

        def get_attribute(self, name):
            return "OLD" if name in {"data-coin", "data-symbol"} else None

    class FakePage:
        def locator(self, selector):
            return FakeRows() if selector == "tbody tr" else FakeLocator(count=1)

        def query_selector_all(self, _selector):
            return [FakeCandidate()]

        def wait_for_timeout(self, _milliseconds):
            return None

    with pytest.raises(IncompleteUniverseError, match="Не удалось подтвердить переход"):
        _click_js_pagination_next_with_retry(
            FakePage(), '<div class="pagination"><button>2</button></div>',
            TEST_TABLE_URL, "OLD", attempts=2, retry_backoff_sec=0,
        )


def test_coinalyze_403_attention_required_fails_fast_without_long_table_wait(caplog):
    import logging
    import pytest
    from types import SimpleNamespace
    from screener.coinalyze import _page_content

    class FakeLocator:
        def inner_text(self, **_kwargs):
            return "Attention Required"

    class FakePage:
        def __init__(self):
            self.waits = []
            self.selector_timeouts = []

        def goto(self, *_args, **_kwargs):
            return SimpleNamespace(status=403)

        def title(self):
            return "Attention Required! | Cloudflare"

        def wait_for_timeout(self, ms):
            self.waits.append(ms)

        def wait_for_selector(self, selector, timeout):
            self.selector_timeouts.append(timeout)
            raise TimeoutError("not a table")

        def locator(self, _selector):
            return FakeLocator()

    page = FakePage()
    with caplog.at_level(logging.WARNING):
        with pytest.raises(CoinalyzeError, match="заблокирован Cloudflare/WAF"):
            _page_content(page, TEST_TABLE_URL, 60_000)

    assert page.waits == [2_000]
    assert page.selector_timeouts == [3_000]
    assert "Attention Required! | Cloudflare" in caplog.text
    assert "https://" not in caplog.text


def test_coinalyze_403_just_a_moment_is_not_classified_as_hard_waf_block():
    from types import SimpleNamespace
    from screener.coinalyze import _page_content

    class FakeLocator:
        def inner_text(self, **_kwargs):
            return "Please wait"

        def count(self):
            return 1

    class FakePage:
        def __init__(self):
            self.timeouts = []

        def goto(self, *_args, **_kwargs):
            return SimpleNamespace(status=403)

        def title(self):
            return "Just a moment..."

        def wait_for_timeout(self, ms):
            self.timeouts.append(ms)

        def wait_for_selector(self, _selector, timeout):
            assert timeout == 1234

        def locator(self, selector):
            if selector == ".pagination":
                class EmptyLocator:
                    def count(self):
                        return 0
                return EmptyLocator()
            return FakeLocator()

        def evaluate(self, _script):
            return None

        def content(self):
            return "<html></html>"

    page = FakePage()
    # The selector becomes ready immediately; the JS challenge is not treated
    # as a permanent WAF block solely because the initial document was 403.
    assert _page_content(page, TEST_TABLE_URL, 1234) == "<html></html>"
    assert page.timeouts[0] == 1500


def test_safe_coinalyze_document_title_redacts_urls_and_secret_values():
    from screener.coinalyze import _safe_document_title

    title = _safe_document_title("Attention Required https://example.invalid/path?token=abc session=private")
    assert "https://" not in title
    assert "abc" not in title
    assert "private" not in title
    assert "[redacted]" in title
    assert len(_safe_document_title("x" * 500)) == 120


def test_binance_only_timeout_maintenance_checks_active_positions_and_records_progress(monkeypatch):
    from types import SimpleNamespace
    import screener.service as service_module
    from screener.models import Candle

    active = [{
        "event_group": "BTCUSDT_PERP.A|LONG_TEST", "pair": "BTCUSDT",
        "contract_type": "PERPETUAL", "event_key": "event-1",
        "recipient_key": "recipient-1",
    }]
    class FakeStore:
        def active_notification_states(self, **kwargs):
            assert kwargs["recipient_keys"] and kwargs["recipient_keys"][0].startswith("hmac-sha256:")
            return active
    class FakeBinance:
        def __init__(self, *args, **kwargs):
            self.init_args = args
            self.init_kwargs = kwargs
        def fetch_candles(self, symbol, interval, limit):
            assert symbol == "BTCUSDT" and interval == "1h" and limit == 1000
            import time
            start = int(time.time() // 3600 - 1) * 3600000
            return [Candle(start, start + 3599999, 100, 105, 99, 103, 1, 100, 10)]

    observed = {}
    def collect(results, rows, settings, store, alerts_allowed, dry_run, **kwargs):
        observed["collect"] = (results, rows, alerts_allowed, dry_run, kwargs)
        return [{"type": "cancellation", "symbol": "BTCUSDT_PERP.A"}]
    def progress(store, active_states, candles, **kwargs):
        observed["progress"] = (active_states, candles, kwargs)
        return 2

    monkeypatch.setattr(service_module, "BinanceClient", FakeBinance)
    monkeypatch.setattr(service_module, "_collect_notifications", collect)
    monkeypatch.setattr(service_module, "_record_signal_progress", progress)
    settings = SimpleNamespace(
        telegram_chat_ids=["chat"], telegram_storage_hash_key="storage-key",
        binance_base_url="https://fapi.binance.com", binance_request_interval_sec=0.1,
        binance_http_proxy="http://127.0.0.1:18080", binance_vpn_enabled=True,
        p1={"scanner": {}},
    )
    result = service_module._maintain_active_positions_after_coinalyze_timeout(settings, FakeStore())

    assert result == {
        "active_positions": 1, "cancellations_checked": 1,
        "signal_progress_records": 2,
        "notifications": [{"type": "cancellation", "symbol": "BTCUSDT_PERP.A"}],
    }
    assert observed["collect"][0:4] == ([], [], False, False)
    assert observed["progress"][0] == active
    assert observed["progress"][2]["resolve_ambiguous_with_5m"] is True
    assert "BTCUSDT" in observed["progress"][1]
    assert "BTCUSDT_PERP.A" in observed["progress"][1]


def test_scan_timeout_runs_maintenance_and_never_advances_poll_state(tmp_path, monkeypatch):
    import screener.service as service_module
    from types import SimpleNamespace

    settings = SimpleNamespace(
        data_dir=tmp_path / "data", dry_run=False, p1={"scanner": {}},
        coinalyze_url=TEST_TABLE_URL, coinalyze_p_sid="p", coinalyze_chat_sid="c",
        coinalyze_max_pages=20, coinalyze_headless=False, coinalyze_timeout_ms=45_000,
        coinalyze_page_attempts=3, coinalyze_retry_backoff_sec=3.0,
    )
    monkeypatch.setattr(service_module, "fetch_table", lambda **_kwargs: (_ for _ in ()).throw(CoinalyzeTimeoutError("timeout")))
    monkeypatch.setattr(service_module, "_maintain_active_positions_after_coinalyze_timeout",
                        lambda *_args, **_kwargs: {"active_positions": 1, "cancellations_checked": 0, "signal_progress_records": 1})

    result = service_module.run_scan_once(settings, dry_run=False)

    assert result["status"] == "COINALYZE_TIMEOUT_MAINTENANCE_PARTIAL"
    assert result["poll_state_updated"] is False
    assert not (settings.data_dir / "poll_state.json").exists()


def test_timeout_maintenance_continues_after_one_symbol_fetch_error(monkeypatch, caplog):
    from types import SimpleNamespace
    import logging
    import screener.service as service_module
    from screener.models import Candle

    active = [
        {"event_group": "BTCUSDT_PERP.A|LONG_TEST", "pair": "BTCUSDT", "contract_type": "PERPETUAL", "event_key": "btc", "recipient_key": "r"},
        {"event_group": "ETHUSDT_PERP.A|LONG_TEST", "contract_type": "PERPETUAL", "event_key": "eth", "recipient_key": "r"},
    ]

    class FakeStore:
        def active_notification_states(self, **kwargs):
            return active

    class FakeBinance:
        def __init__(self, *args, **kwargs):
            self.requested = []
            instances.append(self)

        def fetch_candles(self, symbol, interval, limit):
            self.requested.append((symbol, interval, limit))
            if symbol == "BTCUSDT":
                raise RuntimeError("temporary symbol failure")
            assert symbol == "ETHUSDT_PERP.A"
            return [Candle(1_700_000_000_000, 1_700_003_599_999, 100, 105, 99, 103, 1, 100, 10)]

    instances = []
    observed = {}
    def collect(*args, **kwargs):
        observed["candles"] = kwargs["candles_1h_by_symbol"]
        observed["technical"] = kwargs["technical_by_symbol"]
        return [{"type": "cancellation", "symbol": "ETHUSDT_PERP.A"}]

    def progress(_store, states, candles, **kwargs):
        observed["progress_states"] = states
        observed["progress_candles"] = candles
        observed["progress_kwargs"] = kwargs
        return 1

    monkeypatch.setattr(service_module, "BinanceClient", FakeBinance)
    monkeypatch.setattr(service_module, "_collect_notifications", collect)
    monkeypatch.setattr(service_module, "_record_signal_progress", progress)
    settings = SimpleNamespace(
        telegram_chat_ids=["chat"], telegram_storage_hash_key="secret",
        binance_base_url="https://fapi.binance.com", binance_request_interval_sec=0,
        binance_http_proxy=None, binance_vpn_enabled=False,
        p1={"scanner": {"resolve_ambiguous_with_5m": False}},
    )

    with caplog.at_level(logging.WARNING):
        result = service_module._maintain_active_positions_after_coinalyze_timeout(settings, FakeStore())

    assert result["cancellations_checked"] == 0  # one failed request and one stale candle
    assert instances[0].requested == [("BTCUSDT", "1h", 1000), ("ETHUSDT_PERP.A", "1h", 1000)]
    assert "ETHUSDT_PERP.A" in observed["candles"]
    assert "BTCUSDT_PERP.A" not in observed["candles"]
    assert observed["progress_kwargs"]["resolve_ambiguous_with_5m"] is False
    assert result["notifications"] == [{"type": "cancellation", "symbol": "ETHUSDT_PERP.A"}]
    assert "temporary symbol failure" not in caplog.text
    assert "Binance 1H fetch failed for BTCUSDT (RuntimeError)" in caplog.text


def test_timeout_maintenance_propagates_binance_scan_abort(monkeypatch):
    import pytest
    from types import SimpleNamespace
    import screener.service as service_module
    from screener.binance import BinanceScanAbortError

    active = [{
        "event_group": "BTCUSDT_PERP.A|LONG_TEST", "pair": "BTCUSDT",
        "contract_type": "PERPETUAL", "event_key": "btc", "recipient_key": "r",
    }]

    class FakeStore:
        def active_notification_states(self, **kwargs):
            return active

    class FakeBinance:
        def __init__(self, *args, **kwargs):
            pass
        def fetch_candles(self, *args, **kwargs):
            raise BinanceScanAbortError("rate limited", retry_after_seconds=30)

    monkeypatch.setattr(service_module, "BinanceClient", FakeBinance)
    settings = SimpleNamespace(
        telegram_chat_ids=["chat"], telegram_storage_hash_key="secret",
        binance_base_url="https://fapi.binance.com", binance_request_interval_sec=0,
        binance_http_proxy=None, binance_vpn_enabled=False, p1={"scanner": {}},
    )
    with pytest.raises(BinanceScanAbortError, match="rate limited"):
        service_module._maintain_active_positions_after_coinalyze_timeout(settings, FakeStore())


def test_cli_main_prints_complete_timeout_result_without_keyerror(tmp_path, monkeypatch, capsys):
    from types import SimpleNamespace
    import sys
    import screener.cli as cli_module
    import screener.service as service_module

    settings = SimpleNamespace(
        data_dir=tmp_path / "data", dry_run=False, log_level="INFO", p1={"scanner": {}},
        coinalyze_url=TEST_TABLE_URL, coinalyze_p_sid="p", coinalyze_chat_sid="c",
        coinalyze_max_pages=20, coinalyze_headless=False, coinalyze_timeout_ms=45_000,
        coinalyze_page_attempts=3, coinalyze_retry_backoff_sec=3.0,
    )
    monkeypatch.setattr(cli_module, "load_settings", lambda: settings)
    monkeypatch.setattr(sys, "argv", ["screener"])
    monkeypatch.setattr(
        service_module, "fetch_table",
        lambda **_kwargs: (_ for _ in ()).throw(CoinalyzeTimeoutError("timeout")),
    )
    monkeypatch.setattr(
        service_module, "_maintain_active_positions_after_coinalyze_timeout",
        lambda *_args, **_kwargs: {
            "active_positions": 1, "cancellations_checked": 1,
            "signal_progress_records": 0,
            "notifications": [{"type": "cancellation", "symbol": "BTCUSDT"}],
        },
    )

    assert cli_module.main() == 2
    output = capsys.readouterr().out
    assert "Scan: COINALYZE_TIMEOUT_MAINTENANCE_OK | rows=0 | contract=UNKNOWN" in output
    assert "signals=0 | notifications=1 | alert_guard=COINALYZE_TIMEOUT_MAINTENANCE_ONLY" in output
    assert "scan_health=INCOMPLETE" in output



def test_timeout_maintenance_binance_abort_persists_cooldown_in_scan(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import pytest
    import screener.service as service_module
    from screener.binance import BinanceScanAbortError

    class FakeStore:
        def __init__(self, *_args, **_kwargs):
            self.cooldowns = []
            self.finished = []
        def prune(self, **kwargs):
            return {}
        def start_run(self):
            return "run-1"
        def binance_cooldown_remaining(self):
            return 0
        def finish_run(self, *args):
            self.finished.append(args)
        def record_binance_cooldown(self, seconds):
            self.cooldowns.append(seconds)
            return None

    store = FakeStore()
    class FakeBinance:
        def __init__(self, *args, **kwargs):
            pass
        def fetch_candles(self, *args, **kwargs):
            raise BinanceScanAbortError("rate limited", retry_after_seconds=45)

    monkeypatch.setattr(service_module, "Store", lambda *_args, **_kwargs: store)
    monkeypatch.setattr(service_module, "fetch_table", lambda **_kwargs: (_ for _ in ()).throw(CoinalyzeTimeoutError("timeout")))
    monkeypatch.setattr(service_module, "BinanceClient", FakeBinance)
    settings = SimpleNamespace(
        data_dir=tmp_path / "data", dry_run=False, p1={"scanner": {}},
        coinalyze_url=TEST_TABLE_URL, coinalyze_p_sid="p", coinalyze_chat_sid="c",
        coinalyze_max_pages=20, coinalyze_headless=False, coinalyze_timeout_ms=45_000,
        coinalyze_page_attempts=3, coinalyze_retry_backoff_sec=3.0,
        telegram_chat_ids=["chat"], telegram_storage_hash_key="secret",
        binance_base_url="https://fapi.binance.com", binance_request_interval_sec=0,
        binance_http_proxy=None, binance_vpn_enabled=False,
    )
    # The active state is supplied by the store instance used by the helper.
    store.active_notification_states = lambda **kwargs: [{
        "event_group": "BTCUSDT_PERP.A|LONG_TEST", "pair": "BTCUSDT",
        "contract_type": "PERPETUAL", "event_key": "btc", "recipient_key": "r",
    }]

    with pytest.raises(BinanceScanAbortError, match="rate limited"):
        service_module.run_scan_once(settings, dry_run=False)

    assert store.cooldowns == [45]
    assert store.finished and store.finished[-1][3] == "BINANCE_ABORT"
