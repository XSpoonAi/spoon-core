"""Check the opt-in gate, Spoon script contract, and keyless fallback."""

import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import httpx
import pytest

from spoon_ai.skills.manager import SkillManager

SKILLS_DIR = Path(__file__).resolve().parents[1] / "examples" / "skills"
SCRIPT_PATH = SKILLS_DIR / "research" / "scripts" / "webrouter_search.py"

spec = importlib.util.spec_from_file_location("webrouter_search", SCRIPT_PATH)
webrouter_search = importlib.util.module_from_spec(spec)
spec.loader.exec_module(webrouter_search)


@pytest.mark.parametrize("raw", [" penguins ", '{"query": "penguins"}', '{"input": "penguins"}'])
def test_read_query(raw):
    assert webrouter_search.read_query(raw) == "penguins"


@pytest.mark.parametrize(
    ("enabled", "message"),
    [("0", "search is disabled"), ("1", "Install WebRouter")],
)
def test_script_without_webrouter(tmp_path, enabled, message):
    result = subprocess.run(
        [sys.executable, "-S", str(SCRIPT_PATH)],
        input="penguins",
        env={"HOME": str(tmp_path), "WEBROUTER_SEARCH_ENABLED": enabled},
        capture_output=True,
        text=True,
        check=True,
        timeout=5,
    )
    output = json.loads(result.stdout)
    assert output["status"] == "error"
    assert message in output["message"]


@pytest.mark.parametrize("all_fail", [False, True])
def test_keyless_fallback(monkeypatch, tmp_path, all_fail):
    pytest.importorskip("web_router")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("WEBROUTER_SEARCH_ENABLED", "1")
    monkeypatch.setenv("NIMBLE_API_KEY", "ambient-test-value")
    monkeypatch.setenv("YDC_API_KEY", "ambient-test-value")
    monkeypatch.setenv("EXA_API_KEY", "ambient-test-value")
    monkeypatch.setenv("PARALLEL_API_KEY", "ambient-test-value")
    hosts = []

    def respond(request):
        host = request.url.host
        hosts.append(host)
        assert "authorization" not in request.headers
        assert "x-api-key" not in request.headers
        assert b"ambient-test-value" not in request.content
        assert json.loads(request.content)["params"]["arguments"]["query"] == "penguins"
        if host == "api.you.com" or all_fail:
            return httpx.Response(429, request=request)

        assert host == "mcp.exa.ai"
        hits = [
            {"title": "Penguins", "url": f"https://example.com/{i}", "text": "A" * 1100}
            for i in range(6)
        ]
        return httpx.Response(
            200,
            request=request,
            json={"result": {"content": [{"type": "text", "text": json.dumps({"results": hits})}]}},
        )

    def send(client, request, **kwargs):
        return respond(request)

    async def async_send(client, request, **kwargs):
        return respond(request)

    monkeypatch.setattr(httpx.Client, "send", send)
    monkeypatch.setattr(httpx.AsyncClient, "send", async_send)

    output = webrouter_search.search("penguins")

    if all_fail:
        assert hosts == ["api.you.com", "mcp.exa.ai", "search.parallel.ai"]
        assert output["status"] == "error"
    else:
        assert hosts == ["api.you.com", "mcp.exa.ai"]
        assert output["status"] == "success"
        assert output["query"] == "penguins"
        assert len(output["results"]) == 5
        assert output["results"][0] == {
            "title": "Penguins", "url": "https://example.com/0", "content": "A" * 1000,
        }


@pytest.mark.asyncio
async def test_research_skill_registers_disabled_script(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("WEBROUTER_SEARCH_ENABLED", "0")
    manager = SkillManager(skill_paths=[str(SKILLS_DIR)], include_default_paths=False)
    await manager.activate("research")
    tools = {tool.name: tool for tool in manager.get_script_tools("research")}

    assert set(tools) == {
        "run_script_research_tavily_search",
        "run_script_research_keenable_search",
        "run_script_research_youcom_search",
        "run_script_research_webrouter_search",
    }
    output = json.loads(await tools["run_script_research_webrouter_search"].execute(input="penguins"))
    assert output["status"] == "error"
    assert "search is disabled" in output["message"]
