"""Mocked coverage for the research skill's opt-in SearchApi search script.

No network access: requests.get is replaced with a fake so the opt-in gate, key
check, request, result mapping, and error paths can be checked. The executor
tests run the script without the opt-in flag, so it exits before any request.
"""

import importlib.util
import io
import json
from pathlib import Path

import pytest
import requests

from spoon_ai.skills.executor import ScriptExecutor
from spoon_ai.skills.manager import SkillManager
from spoon_ai.skills.models import ScriptType, SkillScript

SKILLS_PATH = Path(__file__).parent.parent / "examples" / "skills"
SCRIPT_PATH = SKILLS_PATH / "research" / "scripts" / "searchapi_search.py"

spec = importlib.util.spec_from_file_location("searchapi_search", SCRIPT_PATH)
searchapi_search = importlib.util.module_from_spec(spec)
spec.loader.exec_module(searchapi_search)

REDIRECT = "https://www.google.com/goto?url=CAESabc"


def payload(results=None, status="Success", **extra):
    data = {"search_metadata": {"status": status}, **extra}
    if results is not None:
        data["organic_results"] = results
    return data


class FakeResponse:
    def __init__(self, data, status_code=200):
        self.data = data
        self.status_code = status_code

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code} error")

    def json(self):
        return self.data


@pytest.fixture
def fake_http(monkeypatch):
    calls = []
    state = {"response": FakeResponse(payload([]))}

    def get(url, params=None, headers=None, timeout=None):
        calls.append({"url": url, "params": params, "headers": headers, "timeout": timeout})
        if isinstance(state["response"], Exception):
            raise state["response"]
        return state["response"]

    monkeypatch.setattr(searchapi_search.requests, "get", get)
    return calls, state


@pytest.fixture
def enabled(monkeypatch):
    monkeypatch.setenv("SEARCHAPI_SEARCH_ENABLED", "1")
    monkeypatch.setenv("SEARCHAPI_API_KEY", "test-key")


# Opt-in and key


@pytest.mark.parametrize("value", [None, "", "0", "false", "no"])
def test_disabled_unless_opted_in(monkeypatch, fake_http, value):
    if value is None:
        monkeypatch.delenv("SEARCHAPI_SEARCH_ENABLED", raising=False)
    else:
        monkeypatch.setenv("SEARCHAPI_SEARCH_ENABLED", value)
    monkeypatch.setenv("SEARCHAPI_API_KEY", "test-key")
    calls, _ = fake_http

    result = searchapi_search.search("solana validators")

    assert calls == []
    assert result["status"] == "error"
    assert "SEARCHAPI_SEARCH_ENABLED=1" in result["message"]


@pytest.mark.parametrize("value", ["1", "true", "YES"])
def test_enabled_makes_request(monkeypatch, enabled, fake_http, value):
    monkeypatch.setenv("SEARCHAPI_SEARCH_ENABLED", value)
    calls, _ = fake_http

    assert searchapi_search.search("solana validators")["status"] == "success"
    assert len(calls) == 1


@pytest.mark.parametrize("key", [None, "", "  ", "secret\nkey", "sécret"])
def test_missing_or_invalid_key_sends_nothing(monkeypatch, enabled, fake_http, key):
    if key is None:
        monkeypatch.delenv("SEARCHAPI_API_KEY")
    else:
        monkeypatch.setenv("SEARCHAPI_API_KEY", key)
    calls, _ = fake_http

    result = searchapi_search.search("solana validators")

    assert calls == []
    assert result == {
        "status": "error",
        "message": "SEARCHAPI_API_KEY is missing or contains invalid characters.",
    }


def test_request(enabled, fake_http):
    calls, _ = fake_http

    searchapi_search.search("solana validators")

    assert calls == [{
        "url": "https://www.searchapi.io/api/v1/search",
        "params": {"engine": "google", "q": "solana validators"},
        "headers": {"Authorization": "Bearer test-key"},
        "timeout": 20,
    }]


# Executor and skill definition


def test_executor_passes_searchapi_env_through(enabled):
    env = ScriptExecutor()._build_environment()

    assert env["SEARCHAPI_SEARCH_ENABLED"] == "1"
    assert env["SEARCHAPI_API_KEY"] == "test-key"


def test_executor_omits_unset_searchapi_env(monkeypatch):
    monkeypatch.delenv("SEARCHAPI_SEARCH_ENABLED", raising=False)
    monkeypatch.delenv("SEARCHAPI_API_KEY", raising=False)

    env = ScriptExecutor()._build_environment()

    assert "SEARCHAPI_SEARCH_ENABLED" not in env
    assert "SEARCHAPI_API_KEY" not in env


@pytest.mark.asyncio
async def test_executor_runs_script_disabled_by_default(monkeypatch):
    monkeypatch.delenv("SEARCHAPI_SEARCH_ENABLED", raising=False)
    script = SkillScript(
        name="searchapi_search",
        type=ScriptType.PYTHON,
        file=str(SCRIPT_PATH),
    )

    result = await ScriptExecutor(enabled=True).execute(script, input_text="neo n3")

    assert result.success is True
    output = json.loads(result.stdout)
    assert output["status"] == "error"
    assert "SEARCHAPI_SEARCH_ENABLED=1" in output["message"]


@pytest.mark.asyncio
async def test_research_skill_exposes_script():
    manager = SkillManager(skill_paths=[str(SKILLS_PATH)], auto_discover=True)

    skill = await manager.activate("research")

    scripts = {script.name: script.file for script in skill.metadata.scripts.definitions}
    assert scripts["searchapi_search"] == "searchapi_search.py"


# Result mapping and errors


def test_results_map_snippet_to_content_and_name_redirect_sites(enabled, fake_http):
    _, state = fake_http
    state["response"] = FakeResponse(payload([
        {"title": "A", "link": "https://a.example", "domain": "a.example", "snippet": "text"},
        {"title": "B", "link": REDIRECT, "domain": "www.b.example", "source": "B Inc"},
        {"title": "C", "link": REDIRECT, "source": "C Inc"},
        {"title": "D", "link": REDIRECT},
        {"title": "no link"},
        {"title": "E", "link": "https://e.example"},
    ]))

    assert searchapi_search.search("query", max_results=4) == {
        "status": "success",
        "query": "query",
        "results": [
            {"title": "A", "url": "https://a.example", "content": "text"},
            {"title": "B (b.example)", "url": REDIRECT, "content": ""},
            {"title": "C (C Inc)", "url": REDIRECT, "content": ""},
            {"title": "D", "url": REDIRECT, "content": ""},
        ],
    }


@pytest.mark.parametrize("data", [
    payload([]),
    payload(error="Google didn't return any results."),
])
def test_empty_results_are_a_success(enabled, fake_http, data):
    _, state = fake_http
    state["response"] = FakeResponse(data)

    assert searchapi_search.search("query") == {"status": "success", "query": "query", "results": []}


@pytest.mark.parametrize("response, message", [
    (FakeResponse(payload([{"title": "A", "link": "https://a.example"}]), status_code=429), "429 error"),
    (requests.Timeout("timed out"), "timed out"),
    (FakeResponse(payload([{"title": "A", "link": "https://a.example"}], status="Error")), "search status: Error"),
    (FakeResponse({"organic_results": []}), "search status: None"),
    (FakeResponse(payload([], error="Unexpected failure")), "no usable results"),
    (FakeResponse(payload([{"title": "no link"}])), "no usable results"),
])
def test_errors_return_error_status(enabled, fake_http, response, message):
    _, state = fake_http
    state["response"] = response

    result = searchapi_search.search("query")

    assert result["status"] == "error"
    assert message in result["message"]


# Input


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("  bitcoin etf flows \n", "bitcoin etf flows"),
        ('{"query": "eth staking"}', "eth staking"),
        ('{"input": "neo x"}', "neo x"),
        ("{}", ""),
    ],
)
def test_read_query(raw, expected):
    assert searchapi_search.read_query(raw) == expected


def test_main_prints_results(monkeypatch, capsys, enabled, fake_http):
    monkeypatch.setattr("sys.stdin", io.StringIO('{"query": "neo n3"}'))
    calls, _ = fake_http

    searchapi_search.main()

    assert json.loads(capsys.readouterr().out)["query"] == "neo n3"
    assert calls[0]["params"]["q"] == "neo n3"


def test_main_without_query_prints_error(monkeypatch, capsys):
    monkeypatch.setattr("sys.stdin", io.StringIO(""))

    searchapi_search.main()

    assert json.loads(capsys.readouterr().out)["status"] == "error"
