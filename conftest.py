"""Fail closed if a unit test accidentally reaches a real network.

All exchange, Coinalyze and Telegram responses in this suite must come from
explicit test doubles. Keep this guard in the repository so CI uses it too.
"""
import socket
import urllib.request

import playwright.sync_api

import pytest
import requests.adapters


@pytest.fixture(autouse=True)
def deny_real_network(monkeypatch):
    attempts = []

    def blocker(name):
        def denied(*args, **kwargs):
            # Never include URLs, headers, credentials or other call arguments.
            attempts.append(name)
            # pytest.fail inherits BaseException, not Exception: application
            # retry/degradation handlers cannot silently swallow this failure.
            pytest.fail(f"Unexpected real network in offline test: {name}")
        return denied

    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", blocker("HTTPAdapter.send"))
    monkeypatch.setattr(urllib.request.OpenerDirector, "open", blocker("OpenerDirector.open"))
    # Playwright spawns a separate driver/browser. Block launching the real
    # driver too; existing parser tests replace the entire module with a fake.
    monkeypatch.setattr(playwright.sync_api, "sync_playwright", blocker("sync_playwright"))
    # The Git durability integration uses only deliberately local remotes.
    monkeypatch.setenv("GIT_ALLOW_PROTOCOL", "file")
    for name in ("connect", "connect_ex", "sendto"):
        monkeypatch.setattr(socket.socket, name, blocker("socket." + name))
    for name in ("create_connection", "getaddrinfo", "gethostbyname", "gethostbyname_ex"):
        monkeypatch.setattr(socket, name, blocker("socket." + name))
    yield
    # In case a caller explicitly catches BaseException, fail at teardown too.
    assert not attempts, "Offline test attempted real network: " + ", ".join(attempts)
