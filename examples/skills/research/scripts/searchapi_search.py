#!/usr/bin/env python3
"""
SearchApi Search Script for Research Skill
This script uses the SearchApi Google engine to search for information on any topic.

Opt-in: it makes no request unless SEARCHAPI_SEARCH_ENABLED=1 is set.
It also needs an API key in SEARCHAPI_API_KEY.
"""

import json
import os
import re
import sys

import requests

SEARCH_URL = "https://www.searchapi.io/api/v1/search"
ENABLE_ENV = "SEARCHAPI_SEARCH_ENABLED"
NO_RESULTS_ERROR = "Google didn't return any results."
GOOGLE_REDIRECT_PREFIX = "https://www.google.com/goto?"


def is_enabled() -> bool:
    """SearchApi search runs only when the user sets SEARCHAPI_SEARCH_ENABLED=1."""
    return os.environ.get(ENABLE_ENV, "").strip().lower() in ("1", "true", "yes")


def format_result(item: dict) -> dict:
    """Map a Google result to the format the other search scripts return."""
    title = item.get("title") or ""
    url = item["link"]
    # Google returns some links as redirects, so name the site they point to
    site = (item.get("domain") or item.get("source") or "").removeprefix("www.")
    if site and url.startswith(GOOGLE_REDIRECT_PREFIX):
        title = f"{title} ({site})"
    return {"title": title, "url": url, "content": item.get("snippet") or ""}


def search(query: str, max_results: int = 5) -> dict:
    """
    Search Google using SearchApi. Returns at most one page (up to 10 results).
    """
    if not is_enabled():
        return {
            "status": "error",
            "message": (
                "SearchApi search is disabled. It is opt-in: set "
                f"{ENABLE_ENV}=1 to send search queries to SearchApi."
            ),
        }

    api_key = os.environ.get("SEARCHAPI_API_KEY", "").strip()
    if not re.fullmatch(r"[!-~]+", api_key):
        return {
            "status": "error",
            "message": "SEARCHAPI_API_KEY is missing or contains invalid characters.",
        }

    try:
        response = requests.get(
            SEARCH_URL,
            params={"engine": "google", "q": query},
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=20,
        )
        response.raise_for_status()
        data = response.json()

        # A 200 response can still carry a failed search
        status = (data.get("search_metadata") or {}).get("status")
        rows = data.get("organic_results") or []
        items = [item for item in rows if item.get("link")]
        failed = status != "Success" or data.get("error") not in (None, "", NO_RESULTS_ERROR)
        if failed or (rows and not items):
            return {
                "status": "error",
                "message": f"SearchApi returned no usable results (search status: {status}).",
            }

        return {
            "status": "success",
            "query": query,
            "results": [format_result(item) for item in items[:max_results]],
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


def main():
    """Main entry point."""
    # Read query from stdin
    query = read_query(sys.stdin.read())

    if not query:
        print(json.dumps({
            "status": "error",
            "message": "No query provided. Pass query via stdin."
        }))
        return

    # Perform search
    result = search(query)

    # Output JSON result
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
