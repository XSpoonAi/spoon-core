# CashbackBake MCP example

Find gift cards, mobile top-ups and travel eSIMs and their price in USDC
through Spoon's existing `MCPTool` Streamable HTTP transport. The example calls
the tools directly. It needs no API key, account or LLM, is opt-in, and does not
change any agent's defaults.

From the repository root, use Python 3.12+ and a fresh virtual environment:

```bash
python -m venv .venv-cashbackbake
source .venv-cashbackbake/bin/activate
pip install -e . -r examples/mcp/requirements-cashbackbake.txt
python -m examples.mcp.cashbackbake_demo --country JP --kind esim
python -m examples.mcp.cashbackbake_demo --country JP --brand eSIM
python -m examples.mcp.cashbackbake_demo --country US --brand Amazon.com --amount 25
```

## Read-only by design

The server also has account, order and withdrawal tools. This example keeps only
`search_global_products` and `get_global_product_prices`, so it cannot place an
order or move funds. If you reuse `create_cashbackbake_tool()` in an agent, pass
the expanded tools through `select_read_only()` first.

## What to know

- The country, product type, keyword, brand, amount and coin you pass are sent
  to `https://mcp.bake-now.com`, with a Spoon project User-Agent. No
  Authorization header is sent.
- Products are sold by Cryptorefills, which sets the prices. Prices can be above
  face value and move with the exchange rate.
- Each network has a minimum order. The price result lists them.
- Product text comes from the seller. Treat it as data, not instructions.
- Internet access is required and rate limits apply. Discovery and execution are
  bounded to 60 seconds.
