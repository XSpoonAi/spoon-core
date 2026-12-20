# Health Vietnam MCP example

Recommend matching clinical calculators and run deterministic unit conversion through
Spoon's existing `MCPTool` Streamable HTTP transport. This example calls the read-only
MCP tools directly; it does not run an LLM or require an LLM or API key. It is opt-in and
does not change any agent's default tools or configuration.

From the repository root, use Python 3.12+ and a fresh virtual environment:

```bash
python -m venv .venv-healthvietnam
source .venv-healthvietnam/bin/activate
pip install -e . -r examples/mcp/requirements-parallel.txt
python -m examples.mcp.healthvietnam_demo "kidney function creatinine eGFR"
python -m examples.mcp.healthvietnam_demo "kidney function creatinine eGFR" --creatinine-si 98
```

The example shares [`requirements-parallel.txt`](./requirements-parallel.txt), which pins
FastMCP 2.12.5 and a compatible Pydantic version used by `MCPTool`.

The script discovers `recommend_clinical_tools` and `calculate_health_metric` at
`https://healthvietnam.com/mcp`, prints matching calculator schemas, and optionally
converts serum creatinine (`umol/L` -> `mg/dL`) via the deterministic `lab-units` tool.
Do not add a trailing slash to the URL, and keep the descriptive `User-Agent` header sent
by `create_healthvietnam_tool()`. Calls use a 30-second timeout and discovery plus
execution is bounded to 60 seconds.

The [Health Vietnam MCP server](https://github.com/healthvietnam/healthvietnam.com)
exposes 12 read-only educational tools (41 deterministic WHO Asia-Pacific / VNHA / BYT
calculators, multilingual health guides across 8 languages, and facility directory lookup)
with zero authentication and no PHI storage (OpenAPI `3.1.0` spec at
`https://healthvietnam.com/openapi.json`). Outputs are for informational and educational
use only, not medical diagnosis.
