# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""``arena agent runs logs`` sends the logs route's ``tail``."""

from __future__ import annotations

import httpx
import pytest
from click.testing import CliRunner

from agilerl import cli_common
from agilerl.cli import main
from agilerl.client import ArenaClient

AGENT = "01JA0000000000000000000001"
RUN = "01JR0000000000000000000001"


@pytest.mark.parametrize(
    ("args", "params"),
    [((), {}), (("--tail", "60"), {"tail": "60"})],
)
def test_runs_logs_sends_its_tail(
    monkeypatch: pytest.MonkeyPatch, args: tuple[str, ...], params: dict[str, str]
) -> None:
    sent: list[httpx.Request] = []

    def answer(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(200, json={"logs": "step 1", "truncated": False})

    def client(**_: object) -> ArenaClient:
        built = ArenaClient(api_key="cli-key", base_url="https://arena.test")
        built.http = httpx.Client(
            base_url="https://arena.test/api", transport=httpx.MockTransport(answer)
        )
        return built

    monkeypatch.setattr(cli_common, "ArenaClient", client)

    result = CliRunner().invoke(
        main, ["agent", "runs", "logs", RUN, *args, "--agent", AGENT]
    )

    assert result.exit_code == 0, result.output
    assert [(r.method, r.url.path, dict(r.url.params)) for r in sent] == [
        ("GET", f"/api/agents/{AGENT}/training-runs/{RUN}/logs", params)
    ]


def test_runs_logs_refuses_a_tail_below_one() -> None:
    result = CliRunner().invoke(
        main, ["agent", "runs", "logs", RUN, "--tail", "0", "--agent", AGENT]
    )

    assert result.exit_code == 2
    assert "--tail" in result.output
