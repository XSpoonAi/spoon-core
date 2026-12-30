"""Find real goods and their price in USDC through Spoon's MCPTool, without API keys or an LLM."""

import argparse
import asyncio

from spoon_ai import __version__
from spoon_ai.tools.mcp_tool import MCPTool

CASHBACKBAKE_MCP_URL = "https://mcp.bake-now.com"
SEARCH = "search_global_products"
PRICES = "get_global_product_prices"
# The server also has account, order and withdrawal tools. Only these two
# read-only tools are used, so nothing here can place an order or move funds.
READ_ONLY_TOOLS = (SEARCH, PRICES)


def create_cashbackbake_tool() -> MCPTool:
    """Create an opt-in anonymous Streamable HTTP connection."""
    return MCPTool(
        name="cashbackbake_mcp",
        description="Find gift cards, mobile top-ups and travel eSIMs priced in crypto",
        mcp_config={
            "url": CASHBACKBAKE_MCP_URL,
            "transport": "http",
            "timeout": 20,
            "max_retries": 1,
            "headers": {
                "User-Agent": f"spoon-core/{__version__} (CashbackBake MCP example)",
            },
        },
    )


def select_read_only(expanded) -> dict:
    """Keep the two read-only tools and fail clearly if the server lacks one."""
    tools = {tool.name: tool for tool in expanded if tool.name in READ_ONLY_TOOLS}
    missing = sorted(set(READ_ONLY_TOOLS) - tools.keys())
    if missing:
        raise RuntimeError(
            "CashbackBake MCP server did not expose the required tools: "
            + ", ".join(missing)
        )
    return tools


async def run_demo(
    country: str,
    kind: str = "esim",
    query: str | None = None,
    brand: str | None = None,
    amount: float | None = None,
    coin: str = "USDC",
) -> dict[str, str]:
    """Search a country's products, or price one brand when it is given."""
    server = create_cashbackbake_tool()
    expanded = []
    try:
        async with asyncio.timeout(60):
            expanded = await server.expand_server_tools()
            tools = select_read_only(expanded)
            if brand is None:
                search_args = {"country": country, "kind": kind}
                if query:
                    search_args["query"] = query
                return {SEARCH: await tools[SEARCH].execute(**search_args)}
            price_args: dict[str, object] = {
                "country": country,
                "brand": brand,
                "coin": coin,
            }
            if amount is not None:
                price_args["amount"] = amount
            return {PRICES: await tools[PRICES].execute(**price_args)}
    finally:
        for tool in [*expanded, server]:
            await tool.cleanup()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--country", default="JP", help="ISO code of the country of use")
    parser.add_argument(
        "--kind", default="esim", choices=["esim", "giftcard", "mobile_topup"]
    )
    parser.add_argument("--query", help="Brand or keyword to search for")
    parser.add_argument("--brand", help="Price this brand, exactly as search returned it")
    parser.add_argument("--amount", type=float, help="Face value for custom-amount brands")
    parser.add_argument("--coin", default="USDC")
    args = parser.parse_args()
    try:
        results = asyncio.run(
            run_demo(
                args.country.upper(),
                args.kind,
                args.query,
                args.brand,
                args.amount,
                args.coin,
            )
        )
    except Exception as error:
        raise SystemExit(f"CashbackBake MCP example failed: {error}") from None
    for name, result in results.items():
        print(f"\n{name}:\n{result}")


if __name__ == "__main__":
    main()
