"""Drive a Browserless cloud browser from a SpoonOS agent over MCP.

The agent connects to the hosted Browserless MCP server through Spoon's
existing ``MCPTool`` Streamable HTTP transport. The LLM decides which browser
commands to send; this module keeps one Browserless browser alive across
those calls, bounds the run, checks the agent's structured answer against
what the browser returned, and always closes the browser afterwards.

Scenarios:

* ``catalog`` (default): search the Browserless scraping sandbox catalog,
  apply a category filter and a sort order through the page controls, open the
  matching product pages and return names, prices, specs and URLs.
* ``turnstile-form`` (optional): fill the sandbox contact form, which is
  protected by a Cloudflare Turnstile challenge, and try Browserless's
  ``solve`` command before submitting.

Run ``python -m examples.mcp.browserless_agent_demo --help`` for options and
see ``examples/mcp/browserless_agent.md`` for setup.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Optional
from urllib.parse import parse_qs, urlparse

from dotenv import load_dotenv
from pydantic import BaseModel, Field, PrivateAttr, ValidationError, field_validator

from spoon_ai.agents.spoon_react_mcp import SpoonReactMCP
from spoon_ai.llm.errors import LLMError
from spoon_ai.tools.base import BaseTool
from spoon_ai.tools.mcp_tool import MCPTool

logger = logging.getLogger("browserless_agent_demo")

CONFIG_PATH = Path(__file__).with_name("browserless_mcp.json")
AGENT_TOOL = "browserless_agent"
SUBMIT_TOOL = "submit_results"
SANDBOX_URL = "https://scraping-sandbox.netlify.app"
# Inputs this example relies on; checked against the server's own schema.
REQUIRED_AGENT_PROPERTIES = ("commands", "rationale", "sessionId", "keepSessionAlive")
LLM_KEY_VARS = (
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "OPENROUTER_API_KEY",
    "DEEPSEEK_API_KEY",
    "GEMINI_API_KEY",
)
# Kept-alive replies end with "sessionId: <handle> — pass this back ...".
SESSION_LINE = re.compile(r"sessionId:\s+(\S+)\s+[—-]")
ENV_REFERENCE = re.compile(r"\$\{([A-Z0-9_]+)\}")
SORT_OPTIONS = {
    "price_asc": "Price: Low to High",
    "price_desc": "Price: High to Low",
    "rating": "Best Rating",
    "name_asc": "Name: A-Z",
}


class BrowserlessConfigError(RuntimeError):
    """Missing credentials or an unusable MCP configuration."""


class BrowserlessToolsUnavailable(RuntimeError):
    """The server could not be reached or does not expose browserless_agent."""


class BrowserSessionLost(RuntimeError):
    """The server did not keep the browser session this run started."""


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


def _expand(value: str, env: Mapping[str, str]) -> str:
    return ENV_REFERENCE.sub(lambda m: env.get(m.group(1), "").strip(), value)


def load_mcp_config(
    path: Path | str = CONFIG_PATH, env: Mapping[str, str] | None = None
) -> dict[str, Any]:
    """Read a ``{"type": "mcp", "mcp_server": {...}}`` entry into an MCPTool config.

    ``${VAR}`` references in the URL and headers are filled from the
    environment. Headers that expand to an empty value are dropped, so the
    optional regional ``x-browserless-api-url`` header disappears when
    ``BROWSERLESS_API_URL`` is unset.
    """
    env = os.environ if env is None else env
    if not env.get("BROWSERLESS_TOKEN", "").strip():
        raise BrowserlessConfigError(
            "BROWSERLESS_TOKEN is not set. Create an API token at "
            "https://browserless.io/account and export it as BROWSERLESS_TOKEN."
        )

    try:
        entry = json.loads(Path(path).read_text())
    except (OSError, ValueError) as exc:
        raise BrowserlessConfigError(f"Cannot read MCP config {path}: {exc}") from exc
    if not isinstance(entry, dict):
        entry = {}
    server = entry.get("mcp_server")
    if entry.get("type") != "mcp" or not isinstance(server, dict):
        raise BrowserlessConfigError(
            f"{path} must contain a tool entry with type 'mcp' and an 'mcp_server' object"
        )

    url = _expand(str(server.get("url", "")), env)
    if not url.startswith("https://") and not url.startswith("http://"):
        raise BrowserlessConfigError("mcp_server.url must be an http(s) URL")
    if "token" in parse_qs(urlparse(url).query):
        raise BrowserlessConfigError(
            "Do not put the token in the MCP URL; use the Authorization header so it "
            "stays out of URLs and logs."
        )
    if server.get("transport") != "http":
        raise BrowserlessConfigError(
            "Browserless MCP serves Streamable HTTP only; set mcp_server.transport to 'http'."
        )

    headers = {}
    for name, value in (server.get("headers") or {}).items():
        expanded = _expand(str(value), env)
        if expanded and expanded.strip() != "Bearer":
            headers[name] = expanded

    return {
        "url": url,
        "transport": "http",
        "timeout": int(server.get("timeout", 120)),
        # Browser actions are not idempotent: never let the transport replay them.
        "max_retries": 1,
        "headers": headers,
    }


def create_browserless_server(mcp_config: dict[str, Any]) -> MCPTool:
    """One MCPTool for the server; used for discovery and as the transport."""
    return MCPTool(
        name="browserless",
        description="Browserless hosted MCP server",
        mcp_config=mcp_config,
    )


def check_llm_configured(env: Mapping[str, str] | None = None) -> None:
    env = os.environ if env is None else env
    if env.get("LLM_PROVIDER") or env.get("DEFAULT_LLM_PROVIDER"):
        return
    if any(env.get(name, "").strip() for name in LLM_KEY_VARS):
        return
    raise BrowserlessConfigError(
        "No LLM provider is configured. Set one of "
        + ", ".join(LLM_KEY_VARS)
        + " (or LLM_PROVIDER for a keyless local provider)."
    )


async def discover_agent_tool(server: MCPTool) -> dict[str, Any]:
    """Return the server's browserless_agent definition or explain why it is missing."""
    tools = await server.list_available_tools()
    if not tools:
        raise BrowserlessToolsUnavailable(
            "Could not list tools from the Browserless MCP server. Check that "
            "BROWSERLESS_TOKEN is valid (the server answers 401 otherwise), the URL "
            "in the MCP config, and network access."
        )
    by_name = {tool.get("name"): tool for tool in tools}
    agent = by_name.get(AGENT_TOOL)
    if agent is None:
        raise BrowserlessToolsUnavailable(
            f"The server did not expose '{AGENT_TOOL}'. It listed: "
            + ", ".join(sorted(name for name in by_name if name))
            + ". Use the full hosted server at https://mcp.browserless.io/mcp."
        )
    properties = (agent.get("inputSchema") or {}).get("properties") or {}
    missing = [name for name in REQUIRED_AGENT_PROPERTIES if name not in properties]
    if missing:
        raise BrowserlessToolsUnavailable(
            f"'{AGENT_TOOL}' no longer accepts: {', '.join(missing)}. "
            "This example needs an updated release."
        )
    return agent


# ---------------------------------------------------------------------------
# Browser session tool
# ---------------------------------------------------------------------------


@dataclass
class BrowserActivity:
    """What the browser actually did and returned during a run."""

    calls: int = 0
    methods: list[str] = field(default_factory=list)
    goto_urls: list[str] = field(default_factory=list)
    session_ids: list[str] = field(default_factory=list)
    observed_text: str = ""
    session_closed: bool = False

    def observed(self, fragment: str) -> bool:
        return bool(fragment) and fragment in self.observed_text


AGENT_TOOL_DESCRIPTION = """Send a batch of commands to one cloud browser (Browserless).
The browser stays open between calls with the same cookies, URL and page state.
The harness manages its lifetime: never send `close`.

Commands (each item is {"method": ..., "params": {...}}):
- goto {url}            open a page
- snapshot {}           list interactive elements with `ref=` selectors
- type {selector, text} type into a field
- click {selector}      click an element
- select {selector, value}  choose a <select> option by value
- text {selector?}      read visible text (whole page without selector)
- waitForSelector {selector}, waitForNavigation {}, back {}
- solve {type?, wait?, timeout?}  detect and solve a CAPTCHA (Browserless Cloud)

Rules:
1. Snapshot before you click, type or select. Use selectors exactly as the latest
   snapshot shows them after `ref=`; never invent CSS selectors.
2. A batch returns only its LAST command's result, so end every batch with
   `snapshot` or `text`.
3. Put at most one page-changing command (click, goto, select) in a batch, after
   any typing. A snapshot is stale after a page change.
4. `rationale` is a short progress label, 50 characters or fewer."""


class BrowserSessionTool(BaseTool):
    """Expose browserless_agent to the LLM while keeping one browser alive.

    The first call sets ``keepSessionAlive: true``; every later call echoes the
    ``sessionId`` the server returned. The handle, not the MCP connection,
    identifies the browser: Spoon's MCPTool opens a fresh MCP session per call,
    and the Browserless server keeps the browser across those reconnects as
    long as the handle comes back. ``close()`` ends the browser.
    """

    name: str = AGENT_TOOL
    description: str = AGENT_TOOL_DESCRIPTION
    parameters: dict = Field(default_factory=dict)

    _server: MCPTool = PrivateAttr()
    _creation_options: dict = PrivateAttr(default_factory=dict)
    _call_timeout: float = PrivateAttr(default=120.0)
    _max_calls: int = PrivateAttr(default=12)
    _max_output_chars: int = PrivateAttr(default=12000)
    _session_id: Optional[str] = PrivateAttr(default=None)
    _activity: BrowserActivity = PrivateAttr(default_factory=BrowserActivity)

    @classmethod
    def from_server_schema(
        cls,
        server: MCPTool,
        agent_definition: dict[str, Any],
        *,
        creation_options: Optional[dict[str, Any]] = None,
        call_timeout: float = 120.0,
        max_calls: int = 12,
        max_output_chars: int = 12000,
    ) -> "BrowserSessionTool":
        properties = agent_definition["inputSchema"]["properties"]
        tool = cls(
            parameters={
                "type": "object",
                # Reuse the server's own definitions; session fields stay internal.
                "properties": {
                    "commands": properties["commands"],
                    "rationale": properties["rationale"],
                },
                "required": ["commands", "rationale"],
            }
        )
        tool._server = server
        tool._creation_options = dict(creation_options or {})
        tool._call_timeout = call_timeout
        tool._max_calls = max_calls
        tool._max_output_chars = max_output_chars
        return tool

    @property
    def session_id(self) -> Optional[str]:
        return self._session_id

    @property
    def activity(self) -> BrowserActivity:
        return self._activity

    async def _call_agent(self, arguments: dict[str, Any]):
        # Use the MCPTool's session management, but keep the full CallToolResult:
        # MCPTool.execute returns only the first text block and retries on timeout.
        async with self._server.get_session() as session:
            return await asyncio.wait_for(
                session.call_tool(AGENT_TOOL, arguments, raise_on_error=False),
                timeout=self._call_timeout,
            )

    async def execute(self, commands: Any = None, rationale: str = "", **_: Any) -> str:
        activity = self._activity
        if activity.session_closed:
            return "The browser session is closed. Call submit_results with what you observed."
        if activity.calls >= self._max_calls:
            return (
                f"Browser call budget ({self._max_calls}) reached. "
                "Call submit_results now with what you have observed."
            )

        batch = []
        dropped_close = False
        for command in commands if isinstance(commands, list) else []:
            if not isinstance(command, dict) or not isinstance(command.get("method"), str):
                continue
            if command["method"] == "close":
                dropped_close = True
                continue
            batch.append({"method": command["method"], "params": command.get("params") or {}})
        if not batch:
            return 'Send at least one command, e.g. [{"method": "snapshot", "params": {}}].'

        arguments: dict[str, Any] = {
            "commands": batch,
            "rationale": (rationale or "Working in the browser").strip()[:50],
        }
        if self._session_id:
            arguments["sessionId"] = self._session_id
        else:
            arguments["keepSessionAlive"] = True
            arguments.update(self._creation_options)

        activity.calls += 1
        for command in batch:
            activity.methods.append(command["method"])
            if command["method"] == "goto":
                activity.goto_urls.append(str(command["params"].get("url", "")))
        logger.info("browserless_agent call %d: %s", activity.calls, [c["method"] for c in batch])

        result = await self._call_agent(arguments)
        text = "\n".join(
            block.text for block in (result.content or []) if getattr(block, "text", None)
        )

        # The server appends the session line last; ignore look-alikes in page text.
        matches = SESSION_LINE.findall(text)
        handle = matches[-1] if matches else None
        if handle:
            if self._session_id and handle != self._session_id:
                raise BrowserSessionLost(
                    "Browserless returned a different browser session; page state was not kept."
                )
            if not self._session_id:
                self._session_id = handle
            activity.session_ids.append(handle)
        elif not self._session_id and not result.is_error:
            raise BrowserSessionLost(
                "Browserless did not return a sessionId for the kept-alive browser."
            )

        activity.observed_text += "\n" + text
        if len(text) > self._max_output_chars:
            text = text[: self._max_output_chars] + "\n[output truncated by the example]"
        if dropped_close:
            text += "\n(Note: `close` was ignored; the harness closes the browser.)"
        if result.is_error:
            return f"Browserless reported an error:\n{text}"
        return text

    async def close(self, success: Optional[bool] = None, timeout: float = 30.0) -> bool:
        """Close the kept-alive browser. Safe to call more than once."""
        if self._activity.session_closed or not self._session_id:
            return self._activity.session_closed
        commands: list[dict[str, Any]] = []
        if success is not None:
            commands.append({"method": "reportOutcome", "params": {"success": success}})
        commands.append({"method": "close", "params": {}})
        try:
            await asyncio.wait_for(
                self._call_agent(
                    {
                        "sessionId": self._session_id,
                        "rationale": "Closing the browser",
                        "commands": commands,
                    }
                ),
                timeout=timeout,
            )
        except Exception as exc:  # noqa: BLE001 - cleanup must not mask the run's error
            logger.warning(
                "Could not close the Browserless session (%s); it is reaped after "
                "15 idle minutes.",
                type(exc).__name__,
            )
            return False
        self._activity.session_closed = True
        return True


# ---------------------------------------------------------------------------
# Structured results
# ---------------------------------------------------------------------------


class Product(BaseModel):
    name: str = Field(min_length=1)
    price: float = Field(ge=0, description="Current price shown on the page, as a number")
    original_price: Optional[float] = Field(
        default=None, description="Struck-through price, if the page shows one"
    )
    category: str = Field(min_length=1)
    in_stock: Optional[bool] = None
    brand: Optional[str] = None
    specs: dict[str, str] = Field(
        default_factory=dict, description="Specification rows read from the product page"
    )
    url: str = Field(description="Absolute product page URL")

    @field_validator("url")
    @classmethod
    def _absolute_url(cls, value: str) -> str:
        if not value.startswith(("http://", "https://")):
            raise ValueError("url must be absolute (https://...)")
        return value


class CatalogReport(BaseModel):
    query: str
    category: str
    sort: str
    listing_url: str = Field(description="Catalog URL after search, filter and sort")
    products: list[Product]
    notes: Optional[str] = None


class FormReport(BaseModel):
    page_url: str
    submitted: bool = Field(description="True only if the page confirmed the submission")
    captcha_found: Optional[bool] = Field(default=None, description="From the solve response")
    captcha_solved: Optional[bool] = Field(default=None, description="From the solve response")
    confirmation_text: Optional[str] = Field(
        default=None, description="Confirmation or error text exactly as the page showed it"
    )
    blocked_reason: Optional[str] = None


def _schema_for(model: type[BaseModel]) -> dict[str, Any]:
    """Inline JSON schema (no $refs) that every provider's tool format accepts."""
    schema = model.model_json_schema()
    defs = schema.pop("$defs", {})

    def resolve(node: Any) -> Any:
        if isinstance(node, dict):
            if "$ref" in node:
                return resolve(defs[node["$ref"].split("/")[-1]])
            return {k: resolve(v) for k, v in node.items() if k != "title"}
        if isinstance(node, list):
            return [resolve(item) for item in node]
        return node

    return resolve(schema)


class SubmitResultsTool(BaseTool):
    """Validates and stores the agent's final answer, then ends the run."""

    name: str = SUBMIT_TOOL
    description: str = (
        "Submit the final structured result. Only include values you observed in "
        "browser output. Call once when the task is complete."
    )
    parameters: dict = Field(default_factory=dict)

    _model: type[BaseModel] = PrivateAttr()
    _report: Optional[BaseModel] = PrivateAttr(default=None)

    @classmethod
    def for_model(cls, model: type[BaseModel]) -> "SubmitResultsTool":
        tool = cls(parameters=_schema_for(model))
        tool._model = model
        return tool

    @property
    def report(self) -> Optional[BaseModel]:
        return self._report

    async def execute(self, **kwargs: Any) -> str:
        try:
            self._report = self._model.model_validate(kwargs)
        except ValidationError as exc:
            return f"Invalid result, fix these fields and call {SUBMIT_TOOL} again:\n{exc}"
        return "Result recorded."


class BrowserlessAgent(SpoonReactMCP):
    """SpoonReactMCP agent that stops once a valid result is submitted."""

    name: str = "browserless_agent_demo"
    description: str = "Automates a cloud browser through the Browserless MCP server"

    def _should_finish_execution(self, name: str, result: Any, **kwargs: Any) -> bool:
        submit = self.available_tools.tool_map.get(SUBMIT_TOOL)
        return getattr(submit, "report", None) is not None


# ---------------------------------------------------------------------------
# Scenarios
# ---------------------------------------------------------------------------


@dataclass
class Verification:
    ok: bool
    problems: list[str]
    warnings: list[str]


@dataclass
class Scenario:
    name: str
    prompt: str
    report_model: type[BaseModel]
    verify: Callable[[Any, BrowserActivity], Verification]


SYSTEM_PROMPT = f"""You are a SpoonOS agent that completes web tasks in a real cloud
browser through the `{AGENT_TOOL}` tool. Work step by step and check every page
change with a fresh `snapshot` or `text` read.

Only report names, prices, URLs and messages that appeared in `{AGENT_TOOL}`
output. Never guess or invent data. If the site blocks you or an element is
missing, say so in the result instead of making something up.

When the task is complete, call `{SUBMIT_TOOL}` exactly once."""

NEXT_STEP_PROMPT = (
    f"Continue the task with `{AGENT_TOOL}`. When you have everything, call `{SUBMIT_TOOL}`."
)


def catalog_scenario(
    query: str = "wireless",
    category: str = "Audio",
    sort: str = "price_asc",
    max_results: int = 3,
) -> Scenario:
    if sort not in SORT_OPTIONS:
        raise ValueError(f"sort must be one of {sorted(SORT_OPTIONS)}")
    prompt = f"""Find products in the Browserless scraping sandbox catalog.

1. goto {SANDBOX_URL}/products (exactly this URL, without query parameters) and snapshot.
2. Search for "{query}" with the page's search box: type the text, then click the
   Search submit button. Snapshot.
3. Apply the "{category}" filter by clicking it in the CATEGORIES sidebar. Snapshot.
4. Sort with the sort dropdown: `select` the option labelled "{SORT_OPTIONS[sort]}"
   (value "{sort}"). Then read the listing with `text`.
5. For up to {max_results} matching products, in the listed order, open each
   product page and read its brand, stock status and specifications with `text`.
6. Call {SUBMIT_TOOL} with query="{query}", category="{category}", sort="{sort}",
   listing_url set to the catalog URL after the filters, and the products in the
   listed order with absolute URLs ({SANDBOX_URL}/products/<id>)."""

    def verify(report: CatalogReport, activity: BrowserActivity) -> Verification:
        return verify_catalog_report(report, activity, query, category, sort)

    return Scenario("catalog", prompt, CatalogReport, verify)


def verify_catalog_report(
    report: CatalogReport,
    activity: BrowserActivity,
    query: str,
    category: str,
    sort: str,
) -> Verification:
    """Check that search and filters were applied in the browser and shaped the result."""
    problems: list[str] = []
    warnings: list[str] = []
    sandbox_host = urlparse(SANDBOX_URL).netloc

    if not activity.goto_urls or urlparse(activity.goto_urls[0]).query:
        problems.append("The run did not start from the unfiltered catalog page.")
    if "type" not in activity.methods:
        problems.append("The search box was never used (no `type` command).")
    if not {"click", "select"} & set(activity.methods):
        problems.append("No filter or sort control was operated (no `click`/`select`).")

    listing = urlparse(report.listing_url)
    params = {k: v[0] for k, v in parse_qs(listing.query).items()}
    if listing.netloc != sandbox_host or listing.path.rstrip("/") != "/products":
        problems.append(f"listing_url is not the sandbox catalog: {report.listing_url}")
    if params.get("q", "").lower() != query.lower():
        problems.append("listing_url does not carry the search query.")
    if params.get("category", "").lower() != category.lower():
        problems.append("listing_url does not carry the category filter.")
    if params.get("sort") != sort:
        warnings.append("listing_url does not carry the sort order.")
    if not activity.observed(listing.query):
        warnings.append("The browser output never showed the listing_url query string.")

    if not report.products:
        problems.append("No products were returned.")
    for product in report.products:
        url = urlparse(product.url)
        if url.netloc != sandbox_host or not re.fullmatch(r"/products/\d+", url.path):
            problems.append(f"Unexpected product URL: {product.url}")
        if product.category.lower() != category.lower():
            problems.append(f"{product.name} is in {product.category}, not {category}.")
        if not activity.observed(product.name):
            problems.append(f"{product.name} never appeared in browser output.")
        if not activity.observed(f"{product.price:.2f}"):
            warnings.append(f"Price {product.price:.2f} for {product.name} was not seen verbatim.")

    prices = [p.price for p in report.products]
    if sort == "price_asc" and prices != sorted(prices):
        problems.append("Products are not in ascending price order.")
    if sort == "price_desc" and prices != sorted(prices, reverse=True):
        problems.append("Products are not in descending price order.")
    names = [p.name.lower() for p in report.products]
    if sort == "name_asc" and names != sorted(names):
        problems.append("Products are not in A-Z order.")

    return Verification(not problems, problems, warnings)


def turnstile_form_scenario() -> Scenario:
    prompt = f"""Submit the contact form at {SANDBOX_URL}/contact-us, which is
protected by a Cloudflare Turnstile challenge. This sandbox belongs to
Browserless and exists for automation testing.

1. goto {SANDBOX_URL}/contact-us and snapshot.
2. type "demo@example.com" into Email, `select` the "General Question" subject,
   and type "Test message from the SpoonOS Browserless example." into Message.
3. Run `solve` with params {{}} and read its JSON response (found, solved).
   If found is false, run `solve` once more with {{"type": "cloudflare", "wait": true}}.
4. Snapshot, click "Send message", then read the page with `text`.
5. Call {SUBMIT_TOOL}. Set submitted=true only if the page shows a confirmation.
   Copy captcha_found and captcha_solved from the solve response and the
   confirmation or error text exactly as shown."""

    def verify(report: FormReport, activity: BrowserActivity) -> Verification:
        problems: list[str] = []
        warnings: list[str] = []
        if "solve" not in activity.methods:
            problems.append("The `solve` command was never sent.")
        if not report.submitted:
            problems.append(
                "The form was not confirmed as submitted"
                + (f": {report.blocked_reason}" if report.blocked_reason else ".")
            )
        if report.submitted and not (
            report.confirmation_text and activity.observed(report.confirmation_text)
        ):
            problems.append("The confirmation text was not seen in browser output.")
        if report.captcha_solved is None:
            warnings.append("The solve outcome was not reported.")
        return Verification(not problems, problems, warnings)

    return Scenario("turnstile-form", prompt, FormReport, verify)


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------


async def run_browserless_agent(
    scenario: Scenario,
    *,
    mcp_config: Optional[dict[str, Any]] = None,
    llm: Any = None,
    creation_options: Optional[dict[str, Any]] = None,
    max_steps: int = 14,
    max_browser_calls: int = 12,
    run_timeout: float = 300.0,
    call_timeout: float = 120.0,
) -> dict[str, Any]:
    """Run one scenario end to end and always release the browser."""
    mcp_config = mcp_config if mcp_config is not None else load_mcp_config()
    server = create_browserless_server(mcp_config)
    browser: Optional[BrowserSessionTool] = None
    verification: Optional[Verification] = None
    output: dict[str, Any] = {}
    try:
        async with asyncio.timeout(run_timeout):
            definition = await discover_agent_tool(server)
            browser = BrowserSessionTool.from_server_schema(
                server,
                definition,
                creation_options=creation_options,
                call_timeout=call_timeout,
                max_calls=max_browser_calls,
            )
            submit = SubmitResultsTool.for_model(scenario.report_model)
            if llm is None:
                from spoon_ai.chat import ChatBot

                llm = ChatBot()
            agent = BrowserlessAgent(
                llm=llm,
                tools=[browser, submit],
                special_tool_names=[SUBMIT_TOOL],
                system_prompt=SYSTEM_PROMPT,
                next_step_prompt=NEXT_STEP_PROMPT,
                max_steps=max_steps,
                x402_enabled=False,
            )
            await agent.run(scenario.prompt)
            if submit.report is None:
                raise RuntimeError(
                    f"The agent stopped after {agent.max_steps} steps or without calling "
                    f"{SUBMIT_TOOL}; no result to return."
                )
            verification = scenario.verify(submit.report, browser.activity)
            output = {
                "scenario": scenario.name,
                "result": submit.report.model_dump(),
                "verification": {
                    "ok": verification.ok,
                    "problems": verification.problems,
                    "warnings": verification.warnings,
                },
            }
    finally:
        if browser is not None:
            await browser.close(success=verification.ok if verification else False)
        await server.cleanup()

    activity = browser.activity
    output["browser"] = {
        "calls": activity.calls,
        "methods": activity.methods,
        "session_kept": len(set(activity.session_ids)) == 1,
        "session_closed": activity.session_closed,
    }
    return output


def _creation_options(args: argparse.Namespace) -> dict[str, Any]:
    if not args.proxy:
        if args.proxy_country:
            raise BrowserlessConfigError("--proxy-country requires --proxy")
        return {}
    proxy: dict[str, Any] = {"proxy": args.proxy}
    if args.proxy_country:
        proxy["proxyCountry"] = args.proxy_country.lower()
    return {"proxy": proxy}


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--scenario", choices=["catalog", "turnstile-form"], default="catalog")
    parser.add_argument("--query", default="wireless")
    parser.add_argument("--category", default="Audio")
    parser.add_argument("--sort", choices=sorted(SORT_OPTIONS), default="price_asc")
    parser.add_argument("--max-results", type=int, default=3)
    parser.add_argument("--config", default=str(CONFIG_PATH), help="MCP tool entry (JSON)")
    parser.add_argument("--proxy", choices=["residential", "datacenter"],
                        help="Route the browser through a Browserless proxy (uses more units)")
    parser.add_argument("--proxy-country", help="ISO-2 country for --proxy, e.g. us")
    parser.add_argument("--max-steps", type=int, default=14)
    parser.add_argument("--timeout", type=float, default=300.0, help="Whole-run limit in seconds")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    if not args.verbose:
        # Keep request and step logging quiet; the script never logs headers.
        for name in ("httpx", "mcp", "fastmcp", "spoon_ai"):
            logging.getLogger(name).setLevel(logging.WARNING)

    scenario = (
        turnstile_form_scenario()
        if args.scenario == "turnstile-form"
        else catalog_scenario(args.query, args.category, args.sort, args.max_results)
    )
    # Same .env convention as the rest of SpoonOS; existing variables win.
    load_dotenv(override=False)
    try:
        check_llm_configured()
        mcp_config = load_mcp_config(args.config)
        output = asyncio.run(
            run_browserless_agent(
                scenario,
                mcp_config=mcp_config,
                creation_options=_creation_options(args),
                max_steps=args.max_steps,
                run_timeout=args.timeout,
            )
        )
    except BrowserlessConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2
    except (BrowserlessToolsUnavailable, BrowserSessionLost, RuntimeError, TimeoutError) as exc:
        print(f"Run failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    except LLMError as exc:
        # SpoonOS logs the underlying cause just before this line.
        print(f"Run failed: LLM provider error: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(output, indent=2))
    return 0 if output["verification"]["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
