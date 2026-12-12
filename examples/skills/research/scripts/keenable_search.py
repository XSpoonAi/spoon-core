#!/usr/bin/env python3
"""
Keenable Search Script for Research Skill
This script uses the Keenable search API to search for information on any topic.

Opt-in: it makes no request unless KEENABLE_SEARCH_ENABLED=1 is set.
It works without an API key; set KEENABLE_API_KEY for higher rate limits.
"""

import json
import os
import sys

import requests

PUBLIC_SEARCH_URL = "https://api.keenable.ai/v1/search/public"
KEYED_SEARCH_URL = "https://api.keenable.ai/v1/search"
APP_TITLE = "spoon-core"
MAX_CONTENT_CHARS = 1000
MAX_OBJECTIVE_CHARS = 1000
ENABLE_ENV = "KEENABLE_SEARCH_ENABLED"


def is_enabled() -> bool:
    """Keenable search runs only when the user sets KEENABLE_SEARCH_ENABLED=1."""
    return os.environ.get(ENABLE_ENV, "").strip().lower() in ("1", "true", "yes")


def search(query: str, max_results: int = 5, objective: str | None = None) -> dict:
    """
    Search using the Keenable API (keyless unless KEENABLE_API_KEY is set).

    ``objective`` is optional: what the agent is trying to achieve, which
    Keenable's rerankers use. It is sent only when non-blank (trimmed, at most
    MAX_OBJECTIVE_CHARS characters).
    """
    if not is_enabled():
        return {
            "status": "error",
            "message": (
                "Keenable search is disabled. It is opt-in: set "
                f"{ENABLE_ENV}=1 to send search queries to api.keenable.ai."
            ),
        }

    headers = {"X-Keenable-Title": APP_TITLE}
    api_key = os.environ.get("KEENABLE_API_KEY", "").strip()
    if api_key:
        url = KEYED_SEARCH_URL
        headers["X-API-Key"] = api_key
    else:
        url = PUBLIC_SEARCH_URL

    body = {"query": query, "max_results": max_results}
    objective = (objective or "").strip()[:MAX_OBJECTIVE_CHARS].strip()
    if objective:
        body["objective"] = objective

    try:
        response = requests.post(
            url,
            json=body,
            headers=headers,
            timeout=20,
        )
        response.raise_for_status()

        # Format results; the page text is in "snippet"
        results = []
        for item in response.json().get("results", []):
            results.append({
                "title": item.get("title", ""),
                "url": item.get("url", ""),
                "content": (item.get("snippet") or "")[:MAX_CONTENT_CHARS],
            })

        return {
            "status": "success",
            "query": query,
            "results": results,
        }

    except Exception as e:
        return {
            "status": "error",
            "message": str(e)
        }


def read_query(raw: str) -> str:
    """Accept a plain query or a JSON object with "query" or "input"."""
    raw = raw.strip()
    try:
        data = json.loads(raw)
    except ValueError:
        return raw
    if isinstance(data, dict):
        return str(data.get("query") or data.get("input") or "").strip()
    return raw


def read_objective(raw: str) -> str:
    """Return the optional "objective" from a JSON object, else an empty string."""
    try:
        data = json.loads(raw.strip())
    except ValueError:
        return ""
    if isinstance(data, dict) and isinstance(data.get("objective"), str):
        return data["objective"]
    return ""


def main():
    """Main entry point."""
    # Read query from stdin
    raw = sys.stdin.read()
    query = read_query(raw)

    if not query:
        print(json.dumps({
            "status": "error",
            "message": "No query provided. Pass query via stdin."
        }))
        return

    # Perform search
    result = search(query, objective=read_objective(raw))

    # Output JSON result
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
