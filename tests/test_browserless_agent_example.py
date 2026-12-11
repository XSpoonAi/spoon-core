"""Mocked coverage for the opt-in Browserless MCP agent example.

No network access and no LLM: a fake MCP server stands in for
https://mcp.browserless.io/mcp and a scripted ChatBot drives the SpoonOS agent.
The fake server keys browsers by the returned ``sessionId`` handle and counts
MCP sessions, so the tests can show that browser state survives Spoon's
per-call MCP reconnects only because the handle is echoed back.
"""

import asyncio
import json
import os
import sys
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, Mock

import pytest
from fastmcp.client.client import CallToolResult
from mcp.types import TextContent

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from examples.mcp import browserless_agent_demo as demo
from spoon_ai.chat import ChatBot
from spoon_ai.schema import Function, LLMResponse, ToolCall

TOKEN = "bl-test-token-do-not-print"
SANDBOX = demo.SANDBOX_URL
AGENT_SCHEMA = {
    "type": "object",
    "properties": {
        "commands": {"type": "array", "items": {"type": "object"}},
        "rationale": {"type": "string"},
        "sessionId": {"type": "string"},
        "keepSessionAlive": {"type": "boolean"},
        "proxy": {"type": "object"},
    },
    "required": ["rationale"],
}
LISTING = f"{SANDBOX}/products?category=audio&q=wireless&sort=price_asc"
PAGES = {
    f"{SANDBOX}/products": "24 products\nlink /products/1\nsearchbox ref=input#q",
    f"{SANDBOX}/products?q=wireless": (
        '4 products matching "wireless"\nProBass A100 Wireless Headphones $83.98 AUDIO\n'
        "GripElite A289 Wireless Charger $144.45 ACCESSORIES"
    ),
    f"{SANDBOX}/products?q=wireless&category=audio": (
        '3 products in Audio matching "wireless"\nProBass A100 Wireless Headphones $83.98'
    ),
    LISTING: (
        f"URL: {LISTING}\n3 products in Audio matching \"wireless\"\n"
        "ProBass A100 Wireless Headphones $83.98 AUDIO In Stock /products/1\n"
        "AuraSound C533 Wireless Headphones $104.05 $154.72 AUDIO Out of Stock /products/5\n"
        "SonicWave A216 Earbuds $170.23 AUDIO Out of Stock /products/2"
    ),
    f"{SANDBOX}/products/1": "ProBass A100 Wireless Headphones\nBrand ProBass\nBattery Life 51 hours",
}
TRANSITIONS = {
    (f"{SANDBOX}/products", "button#search"): f"{SANDBOX}/products?q=wireless",
    (f"{SANDBOX}/products?q=wireless", "a#cat-audio"): f"{SANDBOX}/products?q=wireless&category=audio",
    (f"{SANDBOX}/products?q=wireless&category=audio", "select#sort"): LISTING,
}


def agent_tool(schema=None):
    return {"name": "browserless_agent", "description": "Drive a browser", "inputSchema": schema or AGENT_SCHEMA}


class FakeBrowserlessServer:
    """Stand-in for the hosted server, reached through MCPTool.get_session()."""

    def __init__(self, tools=None, *, delay=0.0, rotate_handle=False, omit_handle=False,
                 error_methods=(), close_error=None):
        self.tools = [agent_tool(), {"name": "browserless_smartscraper"}] if tools is None else tools
        self.delay = delay
        self.rotate_handle = rotate_handle
        self.omit_handle = omit_handle
        self.error_methods = set(error_methods)
        self.close_error = close_error
        self.browsers = {}  # handle -> current URL
        self.calls = []
        self.sessions_opened = 0
        self.cleanup_count = 0
        self._next = 0

    async def list_available_tools(self):
        return list(self.tools)

    async def cleanup(self):
        self.cleanup_count += 1

    @asynccontextmanager
    async def get_session(self):
        # Spoon opens a fresh MCP session for every call; the server only keeps
        # browsers that are addressed by their handle.
        self.sessions_opened += 1
        yield self

    def _new_handle(self):
        self._next += 1
        return f"s:{self._next}"

    async def call_tool(self, name, arguments, raise_on_error=True):
        assert name == "browserless_agent"
        self.calls.append(json.loads(json.dumps(arguments)))
        if self.delay:
            await asyncio.sleep(self.delay)
        methods = [c["method"] for c in arguments["commands"]]
        if "close" in methods:
            if self.close_error:
                raise self.close_error
            self.browsers.pop(arguments.get("sessionId"), None)
            return CallToolResult([TextContent(type="text", text="Browser session closed.")], None)

        handle = arguments.get("sessionId")
        if handle not in self.browsers:
            # Unknown or missing handle: a new blank browser.
            handle = handle or self._new_handle()
            self.browsers[handle] = "about:blank"
        if self.rotate_handle and len(self.calls) > 1:
            handle = self._new_handle()
            self.browsers[handle] = "about:blank"

        url = self.browsers[handle]
        for command in arguments["commands"]:
            params = command.get("params", {})
            if command["method"] == "goto":
                url = params["url"]
            elif command["method"] in {"click", "select"}:
                url = TRANSITIONS.get((url, params.get("selector")), url)
        self.browsers[handle] = url

        is_error = bool(self.error_methods & set(methods))
        body = "SELECTOR_NOT_FOUND: element missing" if is_error else PAGES.get(url, f"URL: {url}")
        if not self.omit_handle:
            body += (
                f"\n\nsessionId: {handle} — pass this back as `sessionId` on your next "
                "browserless_agent call to continue this kept-alive browser."
            )
        return CallToolResult([TextContent(type="text", text=body)], None, is_error=is_error)


def make_browser(server, **kwargs):
    return demo.BrowserSessionTool.from_server_schema(server, agent_tool(), **kwargs)


def call(name, arguments, n=[0]):
    n[0] += 1
    return ToolCall(id=f"call_{n[0]}", function=Function(name=name, arguments=json.dumps(arguments)))


def browse(*commands):
    return call("browserless_agent", {"rationale": "Working", "commands": list(commands)})


def good_report():
    return {
        "query": "wireless",
        "category": "Audio",
        "sort": "price_asc",
        "listing_url": LISTING,
        "products": [
            {"name": "ProBass A100 Wireless Headphones", "price": 83.98, "category": "Audio",
             "in_stock": True, "brand": "ProBass", "specs": {"Battery Life": "51 hours"},
             "url": f"{SANDBOX}/products/1"},
            {"name": "AuraSound C533 Wireless Headphones", "price": 104.05, "original_price": 154.72,
             "category": "Audio", "in_stock": False, "url": f"{SANDBOX}/products/5"},
            {"name": "SonicWave A216 Earbuds", "price": 170.23, "category": "Audio",
             "in_stock": False, "url": f"{SANDBOX}/products/2"},
        ],
    }


CATALOG_SCRIPT = [
    browse({"method": "goto", "params": {"url": f"{SANDBOX}/products"}}, {"method": "snapshot"}),
    browse({"method": "type", "params": {"selector": "input#q", "text": "wireless"}},
           {"method": "click", "params": {"selector": "button#search"}}, {"method": "snapshot"}),
    browse({"method": "click", "params": {"selector": "a#cat-audio"}}, {"method": "snapshot"}),
    browse({"method": "select", "params": {"selector": "select#sort", "value": "price_asc"}},
           {"method": "text"}),
    browse({"method": "goto", "params": {"url": f"{SANDBOX}/products/1"}}, {"method": "text"},
           {"method": "close"}),
    call("submit_results", good_report()),
]


def scripted_llm(script):
    responses = [
        LLMResponse(content="", tool_calls=[tc], finish_reason="tool_calls", native_finish_reason="tool_calls")
        for tc in script
    ]
    responses.append(LLMResponse(content="done", tool_calls=[], finish_reason="stop", native_finish_reason="stop"))
    llm = Mock(spec=ChatBot)
    llm.ask_tool = AsyncMock(side_effect=responses)
    llm.ask = AsyncMock(return_value="")
    return llm


@pytest.fixture
def env(monkeypatch):
    monkeypatch.setenv("BROWSERLESS_TOKEN", TOKEN)
    monkeypatch.delenv("BROWSERLESS_API_URL", raising=False)
    return os.environ


def install(monkeypatch, server):
    monkeypatch.setattr(demo, "create_browserless_server", lambda config: server)
    return server


# --- configuration ---------------------------------------------------------


def test_missing_token_is_reported_before_any_connection(monkeypatch):
    monkeypatch.delenv("BROWSERLESS_TOKEN", raising=False)
    with pytest.raises(demo.BrowserlessConfigError, match="BROWSERLESS_TOKEN is not set"):
        demo.load_mcp_config()


def test_blank_token_counts_as_missing():
    with pytest.raises(demo.BrowserlessConfigError):
        demo.load_mcp_config(env={"BROWSERLESS_TOKEN": "   "})


def test_committed_config_uses_streamable_http_and_header_auth(env):
    config = demo.load_mcp_config()
    assert config["url"] == "https://mcp.browserless.io/mcp"
    assert config["transport"] == "http"
    assert config["headers"]["Authorization"] == f"Bearer {TOKEN}"
    assert TOKEN not in config["url"]
    assert config["max_retries"] == 1
    # Optional regional header is dropped when BROWSERLESS_API_URL is unset.
    assert "x-browserless-api-url" not in config["headers"]


def test_regional_endpoint_header_is_added_when_set(env, monkeypatch):
    monkeypatch.setenv("BROWSERLESS_API_URL", "https://production-lon.browserless.io")
    config = demo.load_mcp_config()
    assert config["headers"]["x-browserless-api-url"] == "https://production-lon.browserless.io"


def test_committed_config_builds_an_mcp_tool(env):
    tool = demo.create_browserless_server(demo.load_mcp_config())
    assert tool.mcp_config["transport"] == "http"


def write_config(tmp_path, **server):
    entry = {"name": "browserless", "type": "mcp", "mcp_server": server}
    path = tmp_path / "mcp.json"
    path.write_text(json.dumps(entry))
    return path


def test_token_in_url_is_rejected(env, tmp_path):
    path = write_config(tmp_path, url="https://mcp.browserless.io/mcp?token=${BROWSERLESS_TOKEN}", transport="http")
    with pytest.raises(demo.BrowserlessConfigError, match="Authorization header"):
        demo.load_mcp_config(path)


def test_sse_transport_is_rejected(env, tmp_path):
    path = write_config(tmp_path, url="https://mcp.browserless.io/mcp", transport="sse")
    with pytest.raises(demo.BrowserlessConfigError, match="Streamable HTTP"):
        demo.load_mcp_config(path)


def test_config_must_be_an_mcp_entry(env, tmp_path):
    path = tmp_path / "mcp.json"
    for content in ({"type": "builtin"}, ["not", "an", "object"]):
        path.write_text(json.dumps(content))
        with pytest.raises(demo.BrowserlessConfigError, match="mcp_server"):
            demo.load_mcp_config(path)


def test_llm_configuration_check():
    with pytest.raises(demo.BrowserlessConfigError, match="OPENAI_API_KEY"):
        demo.check_llm_configured({})
    demo.check_llm_configured({"ANTHROPIC_API_KEY": "x"})
    demo.check_llm_configured({"LLM_PROVIDER": "ollama"})


# --- tool discovery --------------------------------------------------------


async def test_discovery_returns_the_agent_definition():
    definition = await demo.discover_agent_tool(FakeBrowserlessServer())
    assert definition["name"] == "browserless_agent"


async def test_empty_discovery_points_at_credentials():
    with pytest.raises(demo.BrowserlessToolsUnavailable, match="401"):
        await demo.discover_agent_tool(FakeBrowserlessServer(tools=[]))


async def test_reduced_surface_without_agent_tool_is_explained():
    server = FakeBrowserlessServer(tools=[{"name": "browserless_smartscraper"}, {"name": "browserless_map"}])
    with pytest.raises(demo.BrowserlessToolsUnavailable) as raised:
        await demo.discover_agent_tool(server)
    assert "browserless_map" in str(raised.value)


async def test_schema_without_session_fields_is_rejected():
    schema = {"type": "object", "properties": {"commands": {}, "rationale": {}}}
    with pytest.raises(demo.BrowserlessToolsUnavailable, match="sessionId"):
        await demo.discover_agent_tool(FakeBrowserlessServer(tools=[agent_tool(schema)]))


def test_llm_sees_only_server_defined_command_fields():
    browser = make_browser(FakeBrowserlessServer())
    assert set(browser.parameters["properties"]) == {"commands", "rationale"}
    assert browser.parameters["properties"]["commands"] == AGENT_SCHEMA["properties"]["commands"]


# --- browser session handling ---------------------------------------------


async def test_handle_is_threaded_across_fresh_mcp_sessions():
    server = FakeBrowserlessServer()
    browser = make_browser(server, creation_options={"proxy": {"proxy": "residential"}})

    await browser.execute(commands=[{"method": "goto", "params": {"url": f"{SANDBOX}/products"}}], rationale="Opening")
    second = await browser.execute(commands=[{"method": "snapshot"}], rationale="Looking")

    first_args, second_args = server.calls
    assert first_args["keepSessionAlive"] is True
    assert first_args["proxy"] == {"proxy": "residential"}
    assert "sessionId" not in first_args
    assert second_args["sessionId"] == "s:1"
    assert "keepSessionAlive" not in second_args and "proxy" not in second_args
    # Two MCP sessions, one browser: the page from call 1 is still loaded.
    assert server.sessions_opened == 2
    assert "24 products" in second
    assert browser.activity.session_ids == ["s:1", "s:1"]


async def test_without_the_handle_state_would_be_lost():
    """Control: the same fake opens a blank browser when no handle is echoed."""
    server = FakeBrowserlessServer()
    await server.call_tool("browserless_agent", {"commands": [{"method": "goto", "params": {"url": f"{SANDBOX}/products"}}]})
    result = await server.call_tool("browserless_agent", {"commands": [{"method": "snapshot"}]})
    assert "about:blank" in result.content[0].text


async def test_changed_handle_raises_session_lost():
    browser = make_browser(FakeBrowserlessServer(rotate_handle=True))
    await browser.execute(commands=[{"method": "snapshot"}], rationale="One")
    with pytest.raises(demo.BrowserSessionLost):
        await browser.execute(commands=[{"method": "snapshot"}], rationale="Two")


async def test_missing_handle_on_first_call_raises_session_lost():
    browser = make_browser(FakeBrowserlessServer(omit_handle=True))
    with pytest.raises(demo.BrowserSessionLost):
        await browser.execute(commands=[{"method": "snapshot"}], rationale="One")


async def test_close_from_the_llm_is_ignored():
    server = FakeBrowserlessServer()
    browser = make_browser(server)
    text = await browser.execute(commands=[{"method": "snapshot"}, {"method": "close"}], rationale="x")
    assert [c["method"] for c in server.calls[0]["commands"]] == ["snapshot"]
    assert "ignored" in text
    assert server.browsers  # still open


async def test_tool_errors_are_returned_to_the_agent_and_keep_the_session():
    server = FakeBrowserlessServer(error_methods={"click"})
    browser = make_browser(server)
    await browser.execute(commands=[{"method": "snapshot"}], rationale="One")
    text = await browser.execute(commands=[{"method": "click", "params": {"selector": "a"}}], rationale="Two")
    assert text.startswith("Browserless reported an error")
    assert browser.session_id == "s:1"


async def test_call_budget_and_empty_batches():
    server = FakeBrowserlessServer()
    browser = make_browser(server, max_calls=1)
    assert "at least one command" in await browser.execute(commands=[], rationale="x")
    await browser.execute(commands=[{"method": "snapshot"}], rationale="x")
    assert "budget" in await browser.execute(commands=[{"method": "snapshot"}], rationale="x")
    assert len(server.calls) == 1


async def test_long_output_is_truncated_for_the_llm_but_kept_for_checks():
    server = FakeBrowserlessServer()
    PAGES[f"{SANDBOX}/long"] = "x" * 500 + "TAIL"
    browser = make_browser(server, max_output_chars=100)
    text = await browser.execute(commands=[{"method": "goto", "params": {"url": f"{SANDBOX}/long"}}], rationale="x")
    assert "truncated" in text and "TAIL" not in text
    assert browser.activity.observed("TAIL")


async def test_call_timeout_propagates():
    browser = make_browser(FakeBrowserlessServer(delay=1), call_timeout=0.05)
    with pytest.raises(asyncio.TimeoutError):
        await browser.execute(commands=[{"method": "snapshot"}], rationale="x")


async def test_close_reports_outcome_and_is_idempotent():
    server = FakeBrowserlessServer()
    browser = make_browser(server)
    await browser.execute(commands=[{"method": "snapshot"}], rationale="x")

    assert await browser.close(success=True) is True
    assert await browser.close(success=True) is True
    close_args = server.calls[-1]
    assert len(server.calls) == 2
    assert close_args["sessionId"] == "s:1"
    assert [c["method"] for c in close_args["commands"]] == ["reportOutcome", "close"]
    assert server.browsers == {}
    assert "closed" in await browser.execute(commands=[{"method": "snapshot"}], rationale="x")


async def test_close_without_a_session_sends_nothing():
    server = FakeBrowserlessServer()
    assert await make_browser(server).close() is False
    assert server.calls == []


async def test_close_failure_is_logged_not_raised():
    server = FakeBrowserlessServer(close_error=ConnectionError("gone"))
    browser = make_browser(server)
    await browser.execute(commands=[{"method": "snapshot"}], rationale="x")
    assert await browser.close() is False
    assert browser.activity.session_closed is False


# --- structured results ----------------------------------------------------


def test_submit_schema_is_inline():
    tool = demo.SubmitResultsTool.for_model(demo.CatalogReport)
    assert "$ref" not in json.dumps(tool.parameters)
    assert tool.parameters["properties"]["products"]["items"]["properties"]["url"]["type"] == "string"


async def test_submit_rejects_invalid_results_then_accepts_valid_ones():
    tool = demo.SubmitResultsTool.for_model(demo.CatalogReport)
    bad = good_report()
    bad["products"][0]["url"] = "/products/1"
    assert "Invalid result" in await tool.execute(**bad)
    assert tool.report is None
    assert await tool.execute(**good_report()) == "Result recorded."
    assert tool.report.products[1].original_price == 154.72


def observed_activity(**overrides):
    activity = demo.BrowserActivity(
        calls=5,
        methods=["goto", "snapshot", "type", "click", "click", "select", "text"],
        goto_urls=[f"{SANDBOX}/products"],
        session_ids=["s:1"] * 5,
        observed_text=PAGES[LISTING],
    )
    for key, value in overrides.items():
        setattr(activity, key, value)
    return activity


def verify(report=None, **activity):
    return demo.verify_catalog_report(
        demo.CatalogReport.model_validate(report or good_report()),
        observed_activity(**activity), "wireless", "Audio", "price_asc",
    )


def test_verification_accepts_observed_filtered_sorted_results():
    result = verify()
    assert result.ok, result.problems


def test_verification_flags_results_outside_the_filter():
    report = good_report()
    report["products"].append({"name": "GripElite A289 Wireless Charger", "price": 144.45,
                               "category": "Accessories", "url": f"{SANDBOX}/products/9"})
    result = verify(report)
    assert any("not Audio" in p for p in result.problems)


def test_verification_flags_unsorted_and_unobserved_products():
    report = good_report()
    report["products"].reverse()
    report["products"].append({"name": "Invented Speaker", "price": 999.0, "category": "Audio",
                               "url": f"{SANDBOX}/products/99"})
    problems = verify(report).problems
    assert any("ascending" in p for p in problems)
    assert any("Invented Speaker" in p for p in problems)


def test_verification_requires_search_and_filter_in_the_browser():
    report = good_report()
    report["listing_url"] = f"{SANDBOX}/products"
    problems = verify(report, methods=["goto", "text"],
                      goto_urls=[f"{SANDBOX}/products?q=wireless&category=audio"]).problems
    assert any("search query" in p for p in problems)
    assert any("category filter" in p for p in problems)
    assert any("search box" in p for p in problems)
    assert any("unfiltered catalog" in p for p in problems)
    assert any("click" in p for p in problems)


def test_catalog_scenario_rejects_unknown_sort():
    with pytest.raises(ValueError):
        demo.catalog_scenario(sort="random")


# --- full agent runs -------------------------------------------------------


async def test_agent_run_returns_verified_results_and_closes_the_browser(env, monkeypatch):
    server = install(monkeypatch, FakeBrowserlessServer())
    llm = scripted_llm(CATALOG_SCRIPT)

    output = await demo.run_browserless_agent(
        demo.catalog_scenario(), mcp_config=demo.load_mcp_config(), llm=llm
    )

    assert output["verification"]["ok"], output["verification"]
    assert [p["name"] for p in output["result"]["products"]][0] == "ProBass A100 Wireless Headphones"
    assert output["browser"]["session_kept"] is True
    assert output["browser"]["session_closed"] is True
    # Every browser call after the first echoed the same handle over a new MCP session.
    assert {c.get("sessionId") for c in server.calls[1:]} == {"s:1"}
    assert server.sessions_opened == len(server.calls)
    assert server.calls[-1]["commands"][-1]["method"] == "close"
    assert server.calls[-1]["commands"][0]["params"] == {"success": True}
    assert server.cleanup_count == 1
    assert TOKEN not in json.dumps(output)


async def test_agent_without_a_submission_fails_and_still_closes(env, monkeypatch):
    server = install(monkeypatch, FakeBrowserlessServer())
    llm = scripted_llm(CATALOG_SCRIPT[:2])

    with pytest.raises(RuntimeError, match="submit_results"):
        await demo.run_browserless_agent(demo.catalog_scenario(), mcp_config={}, llm=llm)

    assert server.browsers == {}
    assert server.calls[-1]["commands"][0] == {"method": "reportOutcome", "params": {"success": False}}
    assert server.cleanup_count == 1


async def test_llm_failure_mid_run_still_closes_the_browser(env, monkeypatch):
    server = install(monkeypatch, FakeBrowserlessServer())
    llm = scripted_llm([])
    first = LLMResponse(content="", tool_calls=[CATALOG_SCRIPT[0]], finish_reason="tool_calls")
    llm.ask_tool = AsyncMock(side_effect=[first, RuntimeError("LLM provider down")])

    with pytest.raises(RuntimeError, match="LLM provider down"):
        await demo.run_browserless_agent(demo.catalog_scenario(), mcp_config={}, llm=llm)

    assert server.browsers == {}
    assert server.cleanup_count == 1


async def test_run_timeout_cancels_and_still_closes_the_browser(env, monkeypatch):
    server = FakeBrowserlessServer()
    install(monkeypatch, server)
    original = server.call_tool

    async def slow_after_first(name, arguments, raise_on_error=True):
        if server.calls and "close" not in [c["method"] for c in arguments["commands"]]:
            await asyncio.sleep(5)
        return await original(name, arguments, raise_on_error)

    server.call_tool = slow_after_first

    with pytest.raises(TimeoutError):
        await demo.run_browserless_agent(
            demo.catalog_scenario(), mcp_config={}, llm=scripted_llm(CATALOG_SCRIPT), run_timeout=0.5
        )

    assert server.calls[-1]["commands"][-1]["method"] == "close"
    assert server.browsers == {}
    assert server.cleanup_count == 1


async def test_discovery_failure_cleans_up_without_opening_a_browser(env, monkeypatch):
    server = install(monkeypatch, FakeBrowserlessServer(tools=[]))
    with pytest.raises(demo.BrowserlessToolsUnavailable):
        await demo.run_browserless_agent(demo.catalog_scenario(), mcp_config={}, llm=scripted_llm([]))
    assert server.calls == []
    assert server.cleanup_count == 1


# --- command line ----------------------------------------------------------


@pytest.fixture(autouse=True)
def isolate_cli(monkeypatch):
    # Keep a developer's local .env out of the CLI tests, and undo the logging
    # levels main() sets so later tests that read caplog are unaffected.
    monkeypatch.setattr(demo, "load_dotenv", lambda **kwargs: False)
    import logging

    names = ("", "httpx", "mcp", "fastmcp", "spoon_ai")
    saved = {name: logging.getLogger(name).level for name in names}
    root_handlers = list(logging.getLogger().handlers)
    yield
    for name, level in saved.items():
        logging.getLogger(name).setLevel(level)
    logging.getLogger().handlers[:] = root_handlers


def test_cli_missing_token_exits_2_without_connecting(monkeypatch, capsys):
    monkeypatch.delenv("BROWSERLESS_TOKEN", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setattr(demo, "create_browserless_server", Mock(side_effect=AssertionError("connected")))
    assert demo.main([]) == 2
    assert "BROWSERLESS_TOKEN is not set" in capsys.readouterr().err


def test_cli_missing_llm_key_exits_2(monkeypatch, capsys):
    monkeypatch.setenv("BROWSERLESS_TOKEN", TOKEN)
    for name in demo.LLM_KEY_VARS + ("LLM_PROVIDER", "DEFAULT_LLM_PROVIDER"):
        monkeypatch.delenv(name, raising=False)
    assert demo.main([]) == 2
    err = capsys.readouterr().err
    assert "No LLM provider" in err and TOKEN not in err


def test_cli_proxy_country_requires_proxy(env, monkeypatch, capsys):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    assert demo.main(["--proxy-country", "us"]) == 2
    assert "--proxy" in capsys.readouterr().err


def test_cli_runs_the_agent_and_prints_json(env, monkeypatch, capsys):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    server = install(monkeypatch, FakeBrowserlessServer())
    real_run = demo.run_browserless_agent

    async def run_with_script(scenario, **kwargs):
        return await real_run(scenario, llm=scripted_llm(CATALOG_SCRIPT), **kwargs)

    monkeypatch.setattr(demo, "run_browserless_agent", run_with_script)
    assert demo.main(["--proxy", "datacenter", "--proxy-country", "US"]) == 0
    captured = capsys.readouterr()
    assert json.loads(captured.out)["verification"]["ok"] is True
    assert server.calls[0]["proxy"] == {"proxy": "datacenter", "proxyCountry": "us"}
    assert TOKEN not in captured.out + captured.err


def test_cli_reports_llm_provider_errors_and_closes_the_browser(env, monkeypatch, capsys):
    from spoon_ai.llm.errors import ProviderUnavailableError

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    server = install(monkeypatch, FakeBrowserlessServer())
    real_run = demo.run_browserless_agent
    llm = scripted_llm(CATALOG_SCRIPT[:1])
    first_step = LLMResponse(
        content="", tool_calls=[CATALOG_SCRIPT[0]], finish_reason="tool_calls", native_finish_reason="tool_calls"
    )
    llm.ask_tool = AsyncMock(side_effect=[first_step, ProviderUnavailableError("openai")])

    async def run_with_failing_llm(scenario, **kwargs):
        return await real_run(scenario, llm=llm, **kwargs)

    monkeypatch.setattr(demo, "run_browserless_agent", run_with_failing_llm)
    assert demo.main([]) == 1
    err = capsys.readouterr().err
    assert "Run failed: LLM provider error" in err and TOKEN not in err
    assert server.calls[-1]["commands"][-1]["method"] == "close"
    assert server.browsers == {}
