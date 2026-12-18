# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""``arena agent runs list`` sends the list route's ``model`` and ``dataset`` filters."""

from __future__ import annotations

import httpx
import pytest
from click.testing import CliRunner

from agilerl import cli_common
from agilerl.cli import main
from agilerl.client import ArenaClient

AGENT = "01JA0000000000000000000001"


@pytest.mark.parametrize(
    ("args", "params"),
    [
        ((), {}),
        (
            ("--model", "Qwen/Qwen3-8B", "--dataset", "support-traces"),
            {"model": "Qwen/Qwen3-8B", "dataset": "support-traces"},
        ),
    ],
)
def test_runs_list_sends_its_filters(
    monkeypatch: pytest.MonkeyPatch, args: tuple[str, ...], params: dict[str, str]
) -> None:
    sent: list[httpx.Request] = []

    def answer(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(
            200, json={"items": [], "nextCursor": None, "hasMore": False}
        )

    def client(**_: object) -> ArenaClient:
        built = ArenaClient(api_key="cli-key", base_url="https://arena.test")
        built.http = httpx.Client(
            base_url="https://arena.test/api", transport=httpx.MockTransport(answer)
        )
        return built

    monkeypatch.setattr(cli_common, "ArenaClient", client)

    result = CliRunner().invoke(
        main, ["agent", "runs", "list", *args, "--agent", AGENT]
    )

    assert result.exit_code == 0, result.output
    assert [(r.method, r.url.path, dict(r.url.params)) for r in sent] == [
        ("GET", f"/api/agents/{AGENT}/training-runs", params)
    ]
