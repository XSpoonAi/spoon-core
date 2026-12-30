"""Mocked coverage for the opt-in CashbackBake MCP example. No network access."""

import asyncio
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from examples.mcp import cashbackbake_demo as demo


class FakeTool:
    def __init__(self, name, result="ok", error=None):
        self.name, self.result, self.error = name, result, error
        self.calls, self.cleanups = [], 0

    async def execute(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        return self.result

    async def cleanup(self):
        self.cleanups += 1


class FakeServer:
    def __init__(self, tools=(), error=None):
        self.tools, self.error, self.cleanups = list(tools), error, 0

    async def expand_server_tools(self):
        if self.error:
            raise self.error
        return self.tools

    async def cleanup(self):
        self.cleanups += 1


def install(monkeypatch, *tools, error=None):
    server = FakeServer(tools, error)
    monkeypatch.setattr(demo, "create_cashbackbake_tool", lambda: server)
    return server


def run(*args, **kwargs):
    return asyncio.run(demo.run_demo(*args, **kwargs))


def test_connection_is_anonymous_http():
    config = demo.create_cashbackbake_tool().mcp_config
    assert config["url"] == "https://mcp.bake-now.com"
    assert config["transport"] == "http"
    assert "Authorization" not in config["headers"]


def test_search_sends_only_what_was_given(monkeypatch):
    search, prices = FakeTool(demo.SEARCH), FakeTool(demo.PRICES)
    server = install(monkeypatch, search, prices)
    assert run("JP") == {demo.SEARCH: "ok"}
    assert search.calls == [{"country": "JP", "kind": "esim"}]
    assert prices.calls == []
    assert (search.cleanups, prices.cleanups, server.cleanups) == (1, 1, 1)


def test_brand_is_priced_with_amount(monkeypatch):
    search, prices = FakeTool(demo.SEARCH), FakeTool(demo.PRICES)
    install(monkeypatch, search, prices)
    run("US", brand="Amazon.com", amount=25)
    assert prices.calls == [
        {"country": "US", "brand": "Amazon.com", "coin": "USDC", "amount": 25}
    ]
    assert search.calls == []


def test_other_server_tools_are_dropped_but_cleaned_up(monkeypatch):
    order = FakeTool("create_global_order")
    tools = [FakeTool(demo.SEARCH), FakeTool(demo.PRICES), order]
    assert set(demo.select_read_only(tools)) == set(demo.READ_ONLY_TOOLS)
    install(monkeypatch, *tools)
    run("JP")
    assert order.calls == []
    assert order.cleanups == 1


def test_missing_tool_is_named(monkeypatch):
    server = install(monkeypatch, FakeTool(demo.SEARCH))
    with pytest.raises(RuntimeError, match=demo.PRICES):
        run("JP")
    assert server.cleanups == 1


@pytest.mark.parametrize("error", [RuntimeError("500"), asyncio.TimeoutError()])
def test_call_failure_propagates_and_cleans_up(monkeypatch, error):
    search = FakeTool(demo.SEARCH, error=error)
    server = install(monkeypatch, search, FakeTool(demo.PRICES))
    with pytest.raises(type(error)):
        run("JP")
    assert (search.cleanups, server.cleanups) == (1, 1)


def test_discovery_failure_cleans_up(monkeypatch):
    server = install(monkeypatch, error=ConnectionError("down"))
    with pytest.raises(ConnectionError):
        run("JP")
    assert server.cleanups == 1
