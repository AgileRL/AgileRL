# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""``arena agent traces list`` and the SDK's ``traces`` page the agent's sessions as the UI does."""

from __future__ import annotations

import json

import httpx
import pytest
from click.testing import CliRunner, Result

from agilerl import cli_common
from agilerl.cli import main
from agilerl.client import ArenaClient
from tests.test_sdk import arena_recording

AGENT = "01M9GAHVHDQZVN1M3XCMH0259N"
SESSION = "01M9GAHVHDQZVN1M3XCMH0259P"
PAGE = {
    "items": [{"id": SESSION, "state": "closed", "turns": 2}],
    "nextCursor": "c2",
    "hasMore": True,
}


def run(
    args: list[str], monkeypatch: pytest.MonkeyPatch, *options: str
) -> tuple[Result, list[httpx.Request]]:
    """Run ``arena OPTIONS agent ARGS`` against a fake Arena whose routes answer ``PAGE``."""
    sent: list[httpx.Request] = []

    def answer(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(200, json=PAGE)

    def client(**_: object) -> ArenaClient:
        built = ArenaClient(api_key="cli-key", base_url="https://arena.test")
        built.http = httpx.Client(
            base_url="https://arena.test/api", transport=httpx.MockTransport(answer)
        )
        return built

    monkeypatch.setattr(cli_common, "ArenaClient", client)
    command = [*options, "agent", *args, "--agent", AGENT]
    return CliRunner().invoke(main, command), sent


def test_traces_list_pages_the_agents_sessions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result, sent = run(
        ["traces", "list", "--page-size", "5", "--cursor", "c1"], monkeypatch
    )

    assert result.exit_code == 0, result.output
    assert sent[-1].url.path == f"/api/agents/{AGENT}/traces"
    assert dict(sent[-1].url.params) == {"pageSize": "5", "cursor": "c1"}


def test_traces_list_prints_the_sessions_and_the_next_cursor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result, _ = run(["traces", "list"], monkeypatch)

    assert result.exit_code == 0, result.output
    assert SESSION in result.output
    assert "--cursor c2" in result.output


def test_traces_list_prints_the_whole_page_as_json(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result, _ = run(["traces", "list"], monkeypatch, "--json")

    assert result.exit_code == 0, result.output
    assert json.loads(result.output) == PAGE


def test_the_sdk_pages_the_agents_sessions_and_reads_one() -> None:
    sent: list[httpx.Request] = []
    arena = arena_recording(sent)

    arena.traces.list(AGENT, cursor="c1", page_size=5)
    arena.traces.get(AGENT, SESSION)

    assert [(request.url.path, dict(request.url.params)) for request in sent] == [
        (f"/api/agents/{AGENT}/traces", {"cursor": "c1", "pageSize": "5"}),
        (f"/api/agents/{AGENT}/traces/{SESSION}", {}),
    ]
