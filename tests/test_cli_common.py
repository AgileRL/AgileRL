# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""A command's --agent resolves to the agent's id against Arena's agent list."""

from __future__ import annotations

import httpx

from agilerl.cli_common import agent_id
from agilerl.cli_data import environment_id
from agilerl.client import ArenaClient

AGENTS = [
    {
        "items": [{"id": "01JA0000000000000000000001", "name": "triage"}],
        "nextCursor": "page-2",
        "hasMore": True,
        "total": 2,
    },
    {
        "items": [{"id": "01JA0000000000000000000002", "name": "support-bot"}],
        "nextCursor": None,
        "hasMore": False,
        "total": 2,
    },
]


def test_an_agent_name_is_found_on_any_page_of_the_agent_list() -> None:
    def agents_page(request: httpx.Request) -> httpx.Response:
        page = 1 if request.url.params.get("cursor") == "page-2" else 0
        return httpx.Response(200, json=AGENTS[page])

    client = ArenaClient(api_key="test-key", base_url="https://arena.test")
    client.http = httpx.Client(
        base_url="https://arena.test/api", transport=httpx.MockTransport(agents_page)
    )

    assert agent_id(client, "support-bot") == "01JA0000000000000000000002"


def test_an_environment_name_is_found_in_the_shared_page_items() -> None:
    page = {
        "items": [{"id": "01JE0000000000000000000001", "name": "retail"}],
        "nextCursor": None,
        "hasMore": False,
        "total": 1,
    }
    client = ArenaClient(api_key="test-key", base_url="https://arena.test")
    client.http = httpx.Client(
        base_url="https://arena.test/api",
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json=page)),
    )

    assert environment_id(client, "01JA0000000000000000000001", "retail") == (
        "01JE0000000000000000000001"
    )
