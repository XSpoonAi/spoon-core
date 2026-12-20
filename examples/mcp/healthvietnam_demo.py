"""Discover clinical calculators and convert lab units via Health Vietnam MCP."""

import argparse
import asyncio

from spoon_ai import __version__
from spoon_ai.tools.mcp_tool import MCPTool

HEALTHVIETNAM_MCP_URL = "https://healthvietnam.com/mcp"


def create_healthvietnam_tool() -> MCPTool:
    """Create an opt-in zero-auth Streamable HTTP connection."""
    return MCPTool(
        name="healthvietnam_mcp",
        description=(
            "Query read-only clinical calculator recommendations and deterministic "
            "metric calculations from Health Vietnam MCP"
        ),
        mcp_config={
            "url": HEALTHVIETNAM_MCP_URL,
            "transport": "http",
            "timeout": 30,
            "max_retries": 1,
            "headers": {
                "User-Agent": f"spoon-core/{__version__} (Health Vietnam MCP example)",
            },
        },
    )


async def run_demo(query: str, calc_creatinine_si: float | None = None) -> dict[str, object]:
    """Discover tools, recommend matching calculators, and optionally run lab-units conversion."""
    server = create_healthvietnam_tool()
    expanded = []
    try:
        async with asyncio.timeout(60):
            expanded = await server.expand_server_tools()
            tools = {tool.name: tool for tool in expanded}
            required = (
                {"recommend_clinical_tools", "calculate_health_metric"}
                if calc_creatinine_si is not None
                else {"recommend_clinical_tools"}
            )
            missing = sorted(required - tools.keys())
            if missing:
                raise RuntimeError(
                    "Health Vietnam MCP server did not expose the required tools: "
                    + ", ".join(missing)
                )

            recommendations = await tools["recommend_clinical_tools"].execute(
                query=query,
                lang="en",
                limit=3,
            )
            results: dict[str, object] = {"recommend_clinical_tools": recommendations}
            if calc_creatinine_si is not None:
                results["calculate_health_metric"] = await tools[
                    "calculate_health_metric"
                ].execute(
                    tool="lab-units",
                    inputs={
                        "analyte": "creatinine",
                        "value": calc_creatinine_si,
                        "direction": "si-to-conv",
                    },
                    lang="en",
                )
            return results
    finally:
        for tool in [*expanded, server]:
            await tool.cleanup()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query", nargs="?", default="kidney function creatinine eGFR")
    parser.add_argument(
        "--creatinine-si",
        type=float,
        metavar="UMOL_L",
        help="Also convert serum creatinine from umol/L to mg/dL via lab-units",
    )
    args = parser.parse_args()
    for name, result in asyncio.run(run_demo(args.query, args.creatinine_si)).items():
        print(f"\n{name}:\n{result}")


if __name__ == "__main__":
    main()
