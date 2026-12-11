# Browserless MCP agent example

A SpoonOS agent that drives a real cloud browser through the hosted
[Browserless MCP server](https://docs.browserless.io/mcp/browserless-mcp-server/setup).
The LLM decides the clicks, typing and page reads. The browser runs on
Browserless. It is an opt-in example: nothing in SpoonOS changes, and no agent
gets Browserless tools unless you run this script or reuse its code.

Browserless works alongside content-retrieval tools such as Firecrawl rather
than replacing them. Firecrawl gets web content to the agent. Browserless gives
the agent a browser to act in: it clicks through search and filter controls,
fills and submits forms, stays logged in across steps, and handles CAPTCHAs it
meets on the way. See [What else Browserless unlocks](#what-else-browserless-unlocks)
for features beyond this example.

The example connects with Spoon's existing `MCPTool` over Streamable HTTP. It
gives the agent two tools:

- `browserless_agent`: sends a batch of browser commands (`goto`, `snapshot`,
  `type`, `click`, `select`, `text`, `solve`, ...) to one browser that stays
  open for the whole run. Its `commands` and `rationale` inputs are copied from
  the schema the server publishes, so the script does not redefine them.
- `submit_results`: takes the final answer as validated JSON and ends the run.

## Scenarios

**`catalog` (default)** uses the product catalog in the Browserless
[scraping sandbox](https://scraping-sandbox.netlify.app/products), a
public demo site with fictional products. The agent:

1. opens `/products` without any query parameters,
2. types a search term into the search box and submits it,
3. clicks a category in the sidebar,
4. picks a sort order from the dropdown,
5. opens the matching product pages, and
6. returns names, prices, stock status, brand, specifications and URLs.

Afterwards the script checks the answer against what the browser returned. It
must start from the unfiltered page and use the search box, a category link
and the sort control. The final listing URL must carry the query and category.
Every product must be in that category and sorted as requested, and every
product name must have appeared in browser output. With the defaults, the
search alone matches four products in two categories, and the Audio filter
narrows that to three. So the check also shows that the filter changed the
result.

**`turnstile-form` (optional)** fills the sandbox
[contact form](https://scraping-sandbox.netlify.app/contact-us), which is
protected by a Cloudflare Turnstile challenge. The agent runs Browserless's
`solve` command before it clicks **Send message**. It reports what `solve`
returned (`found`, `solved`) and the page's confirmation or error text. It
uses `demo@example.com` and a test message on a sandbox Browserless runs for
automation testing. Do not point this scenario at forms you are not
authorized to automate.

## Install

Use Python 3.12+ and a fresh virtual environment, from the repository root:

```bash
python -m venv .venv-browserless
source .venv-browserless/bin/activate
pip install -e . -r examples/mcp/requirements-browserless.txt
```

The requirements pin FastMCP 2.12.5, which installs MCP 1.16.0 and provides
the transport classes `MCPTool` imports, Pydantic `<2.12`, and `openai<3`
(openai 3.x moved to `httpx2`, and Spoon's OpenAI-compatible providers then
fail to start). The live runs used Python 3.12, fastmcp 2.12.5, mcp 1.16.0,
pydantic 2.11.10 and openai 2.54.0 with an OpenAI key. The tool schemas were
checked against `@browserless.io/mcp` 1.55.0.

## Configure

Get an API token from your [Browserless account](https://browserless.io/account),
then export it with an LLM key. The script reads only environment variables:

```bash
export BROWSERLESS_TOKEN=your-browserless-api-token
export OPENAI_API_KEY=sk-your-openai-key        # or ANTHROPIC_API_KEY, OPENROUTER_API_KEY, ...
# Optional:
# export LLM_PROVIDER=anthropic                 # pick a provider explicitly
# export BROWSERLESS_API_URL=https://production-lon.browserless.io   # regional browsers
```

SpoonOS chooses the LLM provider as usual: `LLM_PROVIDER` if set, otherwise
the first configured key. A `.env` file in the working directory also works.
Never commit it.

The MCP connection is defined in
[`browserless_mcp.json`](browserless_mcp.json), a tool entry in the same shape
as other SpoonOS MCP configs:

```json
{
  "name": "browserless",
  "type": "mcp",
  "mcp_server": {
    "url": "https://mcp.browserless.io/mcp",
    "transport": "http",
    "timeout": 120,
    "headers": {
      "Authorization": "Bearer ${BROWSERLESS_TOKEN}",
      "x-browserless-api-url": "${BROWSERLESS_API_URL}",
      "User-Agent": "spoon-core (Browserless MCP example)"
    }
  }
}
```

`load_mcp_config()` fills in `${VAR}` from the environment and drops headers
that end up empty, so the regional header is left out unless
`BROWSERLESS_API_URL` is set. It also refuses three things:

- a missing token,
- a `?token=` in the URL (the token belongs in the header, out of URLs and logs),
- any transport other than `http`. The hosted server speaks Streamable HTTP
  only, and its legacy SSE endpoints return 404.

Pass `--config path/to/file.json` to use a different entry, such as a
self-hosted Browserless MCP server.

## Run

```bash
python -m examples.mcp.browserless_agent_demo
python -m examples.mcp.browserless_agent_demo --query headphones --category Audio --sort rating --max-results 2
python -m examples.mcp.browserless_agent_demo --scenario turnstile-form
```

Useful flags: `--proxy residential|datacenter` and `--proxy-country us` route
the browser through a Browserless proxy. `--timeout` (default 300 s) bounds the
whole run, `--max-steps` (default 14) bounds agent steps, and `-v` shows
progress logs. The script prints JSON and exits with code 0 when verification
passes, 1 when the run or verification fails, and 2 for configuration errors.

### Sample task and output

The default task is the following: search the catalog for "wireless", keep
only Audio products, sort by price (low to high), and return up to three
products with their details.

The output below comes from a live run against the hosted Browserless MCP
server on 2026-12-11, using SpoonOS's default OpenAI model (`gpt-5.4`). It
took 51 seconds. Each product's `specs` is shortened to two entries here; the
run returned all of them. The model chooses its own steps, so your `calls`
and `methods` may differ.

```json
{
  "scenario": "catalog",
  "result": {
    "query": "wireless",
    "category": "Audio",
    "sort": "price_asc",
    "listing_url": "https://scraping-sandbox.netlify.app/products?category=audio&q=wireless&sort=price_asc",
    "products": [
      {
        "name": "ProBass A100 Wireless Headphones",
        "price": 83.98,
        "original_price": null,
        "category": "Audio",
        "in_stock": true,
        "brand": "ProBass",
        "specs": {"Connectivity": "Bluetooth 5.3", "Battery Life": "51 hours"},
        "url": "https://scraping-sandbox.netlify.app/products/1"
      },
      {
        "name": "AuraSound C533 Wireless Headphones",
        "price": 104.05,
        "original_price": 154.72,
        "category": "Audio",
        "in_stock": false,
        "brand": "AuraSound",
        "specs": {"Connectivity": "Bluetooth 5.3", "Battery Life": "42 hours"},
        "url": "https://scraping-sandbox.netlify.app/products/5"
      },
      {
        "name": "SonicWave A216 Earbuds",
        "price": 170.23,
        "original_price": null,
        "category": "Audio",
        "in_stock": false,
        "brand": "SonicWave",
        "specs": {"Connectivity": "Bluetooth 5.2", "Battery Life": "52 hours (with case)"},
        "url": "https://scraping-sandbox.netlify.app/products/2"
      }
    ],
    "notes": null
  },
  "verification": {"ok": true, "problems": [], "warnings": []},
  "browser": {
    "calls": 8,
    "methods": ["goto", "snapshot", "type", "click", "snapshot", "click", "snapshot", "select", "text", "snapshot", "goto", "text", "goto", "text", "goto", "text"],
    "session_kept": true,
    "session_closed": true
  }
}
```

## Browser sessions

Browserless agent sessions are one-shot by default: the browser closes after
each call. To keep one browser across calls, the server documents this
contract: send `keepSessionAlive: true` on the first call, then send back the
`sessionId` it returns on every later call.

This matters in SpoonOS, because `MCPTool` opens a new MCP connection for each
call. The Browserless server ties a kept browser to the returned handle, not
to the MCP connection, so the browser survives those reconnects as long as the
handle comes back. The example therefore does not leave that to the LLM:

- The first `browserless_agent` call adds `keepSessionAlive: true` and any
  proxy options. Later calls add the `sessionId` the server returned. The LLM
  never sees or sets either field.
- If the server ever returns a different handle, the run stops with
  `BrowserSessionLost` instead of continuing on a blank page.
- A `close` command from the LLM is ignored. When the run ends, whether by
  success, failure, timeout or exception, the script sends `reportOutcome`
  and `close` with the handle, then cleans up the MCP client.
- Each browser call is limited to 120 s, the whole run to `--timeout`, and the
  agent to `--max-steps` steps and 12 browser calls.

The mocked tests check all of this. A fake server keys browsers by handle and
opens a fresh MCP session per call; the tests also cover errors, timeouts and
cleanup.

Kept browsers hold a concurrency slot until closed. If a run is killed before
cleanup, Browserless closes the idle browser after 15 minutes.

## Bot protection, proxies and CAPTCHAs

From the `browserless_agent` schema and the
[server source](https://github.com/browserless/browserless-mcp) (v1.55.0):

| Capability | How it is enabled |
| --- | --- |
| Windows desktop persona (`os`, default `windows`) and human-like cursor movement (`humanlike`, default on) | Automatic on new agent sessions. No configuration in this example. |
| Residential or datacenter proxy, with optional country | Explicit: `--proxy residential --proxy-country us`. Sent as the `proxy` object on the first call, because the server reads it once when the browser opens. |
| CAPTCHA solving (Cloudflare, reCAPTCHA, hCaptcha, DataDome and others) | Explicit: the agent sends the `solve` command. Browserless marks it experimental and Browserless Cloud only. |

These features help workflows continue when a site challenges automation,
but they do not guarantee every check is passed. Start without a proxy, and
add one only when a site blocks you. The default `catalog` scenario does not
need a proxy or a CAPTCHA solve. The `turnstile-form` scenario is the place to
try `solve` on a target that exists for testing. Read its `captcha_found`,
`captcha_solved` and `verification` fields to see what actually happened.
In one live run on 2026-12-11 with `--proxy residential` (48 seconds, 5
browser calls), the agent ran `solve`, submitted the form and read the
sandbox's confirmation text. That is a single run on one test site. It does
not show whether the form would have failed without `solve`, or how other
sites behave. See
the Browserless [bot detection guide](https://docs.browserless.io/baas/bot-detection/overview)
for more.

## What is sent where

- **To Browserless** (`mcp.browserless.io`, which drives a browser in
  Browserless Cloud): your API token in the `Authorization` header, and each
  command batch, including the URLs to open and any text the agent types.
  Pages are loaded from Browserless's network, or the proxy you choose. Do not
  type secrets into pages through this example.
- **To your LLM provider**: the task, the system prompt, both tool schemas and
  every browser result, such as page snapshots and page text, truncated to
  12,000 characters per call. Treat page content from untrusted sites as
  untrusted input to the model.
- The token never appears in the MCP URL or in the script's output. The script
  does not log request headers.

## Usage and cost

- Browserless meters units by browser session time, so kept-alive time counts.
  The example closes the browser as soon as the run ends. A default catalog
  run needs roughly 6 to 10 browser calls and is capped at 12.
- Residential proxy traffic costs more per MB than datacenter. Browserless
  bills successful CAPTCHA solves separately; see its CAPTCHA documentation for
  current unit costs.
- LLM cost depends on your provider and model. Each step sends the
  conversation so far, including the snapshots, back to the model.
- You can check usage in the Browserless dashboard, or with the server's
  read-only `browserless_usage` tool.

## Troubleshooting

| Symptom | Cause and fix |
| --- | --- |
| `Configuration error: BROWSERLESS_TOKEN is not set` | Export the token in the shell that runs the script. Nothing is sent until it is set. |
| `Configuration error: No LLM provider is configured` | Set an LLM key such as `OPENAI_API_KEY` or `ANTHROPIC_API_KEY`, or `LLM_PROVIDER` for a keyless local provider. |
| `Could not list tools ... (the server answers 401 otherwise)` | The token is wrong or revoked, the URL in the config is wrong (no trailing `/mcp/`, no `/sse`), or the network blocks `mcp.browserless.io`. |
| `The server did not expose 'browserless_agent'` | You are connected to a reduced tool surface, such as a directory connector or a self-hosted server in compliance mode. Use `https://mcp.browserless.io/mcp`. |
| `'browserless_agent' no longer accepts: ...` | The server's schema changed. Update this example. |
| `TimeoutError` or `Run failed: TimeoutError` | A single browser call took longer than 120 s, or the whole run hit `--timeout`. Raise `--timeout` for long tasks; the browser is closed either way. |
| `BrowserSessionLost` | The server returned a different handle or none. Rerun. If a browser sits idle for more than 15 minutes, Browserless closes it, and a later call with the old handle would open a blank page, so keep runs short. A `404 Session not found` from the MCP layer means an idle MCP session expired; `MCPTool` opens a new one on the next call. |
| Results empty, or verification lists problems | The agent may have hit a block page or missed a control. Run with `-v` to see each command. Retry with `--proxy residential` if the site blocks datacenter IPs. For CAPTCHAs, use the `solve` command; see the `turnstile-form` scenario. |
| `Run failed: LLM provider error: [openai] Provider service unavailable`, after `Invalid timeout: expected ... httpx2.Timeout` | openai 3.x is installed. Reinstall with `examples/mcp/requirements-browserless.txt`, which pins `openai<3`. |
| `The agent stopped ... without calling submit_results` | The model ran out of steps or stopped early. Raise `--max-steps`, or use a stronger model. |

## What else Browserless unlocks

This example covers the browser agent, kept-alive sessions, a residential
proxy and `solve`. The features below are documented by Browserless but are
not exercised here.

**More options on `browserless_agent`.** Pass them on the first call through
`creation_options` (see [Reuse](#reuse-in-your-own-agent)), for example
`{"profile": "my-login"}`:

- `profile` starts the browser already signed in from a saved
  [authenticated profile](https://docs.browserless.io/baas/features/authenticated-profiles)
  (cookies, localStorage and IndexedDB). `createProfile` opens a session for
  saving one.
- `integrationId` connects a
  [1Password integration](https://docs.browserless.io/baas/features/1password),
  so the agent can fill a stored login with `loadSecret` without the password
  going into the prompt.
- `emulationOs` and `emulatedDevice` switch to a Windows, macOS, Android or
  iOS identity, including specific phones and tablets
  ([OS emulation](https://docs.browserless.io/baas/bot-detection/os-emulation)).
- `record` arms screen recording. `stopRecording` returns a WebM link.

**Other tools on the same server.** The
[Browserless MCP server](https://docs.browserless.io/mcp/browserless-mcp-server/setup#tools)
also exposes stateless tools. Add one to an agent with its own `MCPTool`,
using the same `mcp_config` and the tool's name:

- `browserless_function` runs your own Puppeteer code in a cloud browser.
- `browserless_export` saves a page as HTML, PDF, an image, or an offline ZIP
  with its assets.
- `browserless_performance` runs a Lighthouse audit (performance,
  accessibility, SEO, best practices).
- `browserless_smartscraper`, `browserless_crawl`, `browserless_map` and
  `browserless_search` cover one-off page reads, crawls, site maps and web
  search on the same token.
- Read-only [account tools](https://docs.browserless.io/mcp/account-tools)
  report plan, usage, request logs, running sessions and saved profiles.

**Beyond MCP.**

- [Browsers as a Service](https://docs.browserless.io/baas/start) runs your
  existing Puppeteer or Playwright code on managed browsers over WebSocket.
- [BrowserQL](https://docs.browserless.io/browserql/start) is a GraphQL API
  built for sites that resist automation, with stealth, CAPTCHA solving and
  human-like input.
- [REST APIs](https://docs.browserless.io/rest-apis/intro) return
  screenshots, PDFs and page content in one HTTP call.
- [Hybrid automation](https://docs.browserless.io/baas/monitor-sessions/hybrid-automation)
  hands a running session to a person through a live URL, for a 2FA code or a
  step the agent can't finish, then resumes.
- [Session replay](https://docs.browserless.io/baas/monitor-sessions/session-replay)
  records sessions so you can watch what an agent did in the dashboard.
- [Stealth routes](https://docs.browserless.io/baas/bot-detection/stealth),
  [proxies](https://docs.browserless.io/baas/bot-detection/proxies) and
  [CAPTCHA solving](https://docs.browserless.io/baas/bot-detection/captchas)
  (Cloudflare, reCAPTCHA, hCaptcha, DataDome, Akamai and others) are covered
  in the [bot detection overview](https://docs.browserless.io/baas/bot-detection/overview).
- [Self-hosting](https://docs.browserless.io/enterprise/open-source) with the
  open-source Docker image, or Enterprise and private deployments.

Start at [docs.browserless.io](https://docs.browserless.io/) or
[browserless.io](https://www.browserless.io/).

## Reuse in your own agent

Import `load_mcp_config`, `create_browserless_server`, `discover_agent_tool`
and `BrowserSessionTool.from_server_schema()` to give any SpoonOS agent a
persistent Browserless browser. Pass first-call options such as `proxy` or
`profile` to `from_server_schema()` as `creation_options`. Call
`await browser.close()` and `await server.cleanup()` in a `finally` block.
