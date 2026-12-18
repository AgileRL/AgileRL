# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""A version's rows past the preview (AF5.15g): ``datasets rows`` and ``show-row`` read them through ``version_rows``."""

from __future__ import annotations

import httpx

from agilerl.cli_datasets import version_rows
from agilerl.client import ArenaClient

AGENT = "01JA0000000000000000000001"
DATASET = "01JD0000000000000000000001"
DATASETS = f"/api/agents/{AGENT}/datasets"
ROWS = f"{DATASETS}/{DATASET}/rows"


def found(key: str) -> dict:
    """A row of session ``key`` on the training side."""
    return {
        "file": "segments.parquet",
        "rowInFile": 0,
        "row": {"session_id": key},
        "rowKey": key,
        "side": "training",
        "pinned": False,
    }


def page(keys: list[str], next_cursor: str | None) -> dict:
    return {
        "rows": [found(key) for key in keys],
        "total": 500,
        "scanned": 5000,
        "nextCursor": next_cursor,
    }


class FakeArena:
    """Lists one dataset named ``calls`` and answers ``/rows`` from ``pages``, by cursor."""

    def __init__(self, pages: dict[str | None, dict]) -> None:
        self.pages = pages
        self.queries: list[dict[str, str]] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if (request.method, request.url.path) == ("GET", DATASETS):
            return httpx.Response(200, json=[{"id": DATASET, "name": "calls"}])
        assert (request.method, request.url.path) == ("GET", ROWS)
        query = dict(request.url.params)
        self.queries.append(query)
        return httpx.Response(200, json=self.pages[query.get("cursor")])


def client_of(fake: FakeArena) -> ArenaClient:
    client = ArenaClient(api_key="cli-key", base_url="https://arena.test")
    client.http = httpx.Client(
        base_url="https://arena.test/api", transport=httpx.MockTransport(fake)
    )
    return client


def test_a_page_reads_from_its_cursor_in_the_named_version() -> None:
    fake = FakeArena({"0.40.0": page(["a", "b"], "1.2.0")})

    read = version_rows(
        client_of(fake), AGENT, "calls:v3", {"limit": 2, "cursor": "0.40.0"}
    )

    assert fake.queries == [{"version": "3", "limit": "2", "cursor": "0.40.0"}]
    assert [row["rowKey"] for row in read["rows"]] == ["a", "b"]
    assert read["nextCursor"] == "1.2.0"


def test_a_page_does_not_go_on_without_a_search() -> None:
    fake = FakeArena({None: page(["a"], "0.1.0")})

    read = version_rows(client_of(fake), AGENT, "calls", {"limit": 2})

    assert len(fake.queries) == 1
    assert read["nextCursor"] == "0.1.0"


def test_a_search_keeps_asking_for_the_rest_until_the_page_is_full() -> None:
    fake = FakeArena(
        {
            None: page([], "0.5000.0"),
            "0.5000.0": page(["x"], "0.9000.0"),
            "0.9000.0": page(["y"], "1.0.0"),
        }
    )

    read = version_rows(client_of(fake), AGENT, "calls", {"limit": 2, "q": "refund"})

    assert [query.get("cursor") for query in fake.queries] == [
        None,
        "0.5000.0",
        "0.9000.0",
    ]
    assert [query["limit"] for query in fake.queries] == ["2", "2", "1"]
    assert all(query["q"] == "refund" for query in fake.queries)
    assert [row["rowKey"] for row in read["rows"]] == ["x", "y"]
    assert read["nextCursor"] == "1.0.0"


def test_a_key_search_stops_at_the_versions_end() -> None:
    fake = FakeArena({None: page([], "3.0.0"), "3.0.0": page(["deep"], None)})

    read = version_rows(client_of(fake), AGENT, "calls", {"limit": 100, "key": "deep"})

    assert len(fake.queries) == 2
    assert all(query["key"] == "deep" for query in fake.queries)
    assert [row["rowKey"] for row in read["rows"]] == ["deep"]
    assert read["nextCursor"] is None
