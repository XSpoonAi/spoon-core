#!/usr/bin/env python3
"""Opt-in web search with fallback across keyless WebRouter backends."""

import json
import os
import sys

ENABLE_ENV = "WEBROUTER_SEARCH_ENABLED"
KEYLESS_BACKENDS = ("you-mcp", "exa-mcp", "parallel-mcp")
BACKEND_TIMEOUT = 8
MAX_RESULTS = 5
MAX_CONTENT_CHARS = 1000


def search(query: str) -> dict:
    if os.environ.get(ENABLE_ENV, "").strip().lower() not in ("1", "true", "yes"):
        return {
            "status": "error",
            "message": f"WebRouter search is disabled. Set {ENABLE_ENV}=1 to enable it.",
        }

    try:
        from web_router import WebRouter, WebRouterError
    except ModuleNotFoundError as exc:
        if exc.name != "web_router":
            raise
        return {
            "status": "error",
            "message": 'Install WebRouter in the Spoon environment: pip install "webrouter>=0.19.0"',
        }

    chain = [(name, {"timeout": BACKEND_TIMEOUT}) for name in KEYLESS_BACKENDS]
    try:
        with WebRouter(
            use_environment=False,
            provider_config={"auto": {"chain": chain}},
        ) as router:
            response = router.search(
                query, provider="auto", max_results=MAX_RESULTS, timeout=25, data_apis=False
            )
    except WebRouterError:
        return {"status": "error", "message": "WebRouter could not complete the search."}

    return {
        "status": "success",
        "query": query,
        "results": [
            {
                "title": item.title,
                "url": item.url,
                "content": (item.content or item.description)[:MAX_CONTENT_CHARS],
            }
            for item in response.results[:MAX_RESULTS]
        ],
    }


def read_query(raw: str) -> str:
    """Accept plain text or a JSON object with a query or input field."""
    raw = raw.strip()
    try:
        data = json.loads(raw)
    except ValueError:
        return raw
    if isinstance(data, dict):
        return str(data.get("query") or data.get("input") or "").strip()
    return raw


def main():
    query = read_query(sys.stdin.read())
    if query:
        result = search(query)
    else:
        result = {"status": "error", "message": "No query provided. Pass query via stdin."}
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
