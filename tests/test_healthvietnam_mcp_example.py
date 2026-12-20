"""Mocked coverage for the opt-in Health Vietnam MCP example.

No network access: the MCP tools are replaced with fakes so tool discovery,
deterministic parameter passing, error paths, and cleanup can be checked.
"""

import asyncio
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from examples.mcp.healthvietnam_demo import (
    HEALTHVIETNAM_MCP_URL,
    create_healthvietnam_tool,
    run_demo,
)


class FakeTool:
    """Stand-in for one MCPTool expanded from the server's tool list."""

    def __init__(self, name, result=None, error=None):
        self.name = name
        self.result = result
        self.error = error
        self.calls = []
        self.cleanup_count = 0

    async def execute(self, **kwargs):
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        return self.result

    async def cleanup(self):
        self.cleanup_count += 1


class FakeServer:
    """Stand-in for the one-per-server MCPTool the example creates."""

    def __init__(self, tools=None, discovery_error=None):
        self.tools = tools or []
        self.discovery_error = discovery_error
        self.cleanup_count = 0

    async def expand_server_tools(self):
        if self.discovery_error is not None:
            raise self.discovery_error
        return list(self.tools)

    async def cleanup(self):
        self.cleanup_count += 1


def install_server(monkeypatch, server):
    monkeypatch.setattr(
        "examples.mcp.healthvietnam_demo.create_healthvietnam_tool", lambda: server
    )
    return server


def test_create_healthvietnam_tool_targets_the_current_endpoint():
    tool = create_healthvietnam_tool()
    config = tool.mcp_config

    assert config["url"] == "https://healthvietnam.com/mcp"
    assert HEALTHVIETNAM_MCP_URL == config["url"]
    assert not config["url"].endswith("/mcp/")
    assert config["transport"] == "http"
    assert "Authorization" not in config["headers"]
    assert config["headers"].get("User-Agent")


@pytest.mark.asyncio
async def test_recommend_only_runs_without_calculation(monkeypatch):
    rec = FakeTool("recommend_clinical_tools", result=json.dumps({"recommendations": [{"slug": "egfr"}]}))
    calc = FakeTool("calculate_health_metric")
    server = install_server(monkeypatch, FakeServer([rec, calc]))

    results = await run_demo("kidney function eGFR")

    assert set(results) == {"recommend_clinical_tools"}
    assert rec.calls == [{"query": "kidney function eGFR", "lang": "en", "limit": 3}]
    assert calc.calls == []
    assert rec.cleanup_count == 1
    assert calc.cleanup_count == 1
    assert server.cleanup_count == 1


@pytest.mark.asyncio
async def test_recommend_and_calculate_creatinine_si(monkeypatch):
    rec = FakeTool("recommend_clinical_tools", result=json.dumps({"recommendations": [{"slug": "egfr"}]}))
    calc = FakeTool("calculate_health_metric", result=json.dumps({"result": {"conv": 1.11}}))
    server = install_server(monkeypatch, FakeServer([rec, calc]))

    results = await run_demo("creatinine units", 98.0)

    assert set(results) == {"recommend_clinical_tools", "calculate_health_metric"}
    assert calc.calls == [
        {
            "tool": "lab-units",
            "inputs": {
                "analyte": "creatinine",
                "value": 98.0,
                "direction": "si-to-conv",
            },
            "lang": "en",
        }
    ]
    assert rec.cleanup_count == 1
    assert calc.cleanup_count == 1
    assert server.cleanup_count == 1


@pytest.mark.asyncio
async def test_missing_calculator_tool_raises_and_cleans_up(monkeypatch):
    rec = FakeTool("recommend_clinical_tools", result="{}")
    server = install_server(monkeypatch, FakeServer([rec]))

    with pytest.raises(RuntimeError, match="calculate_health_metric"):
        await run_demo("creatinine units", 98.0)

    assert rec.calls == []
    assert rec.cleanup_count == 1
    assert server.cleanup_count == 1


@pytest.mark.asyncio
async def test_empty_tool_list_raises_and_cleans_up(monkeypatch):
    server = install_server(monkeypatch, FakeServer([]))

    with pytest.raises(RuntimeError, match="recommend_clinical_tools"):
        await run_demo("creatinine units")

    assert server.cleanup_count == 1


@pytest.mark.asyncio
async def test_discovery_failure_cleans_up_the_server(monkeypatch):
    server = install_server(
        monkeypatch, FakeServer(discovery_error=ConnectionError("server unreachable"))
    )

    with pytest.raises(ConnectionError):
        await run_demo("creatinine units")

    assert server.cleanup_count == 1
