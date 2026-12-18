# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""``arena agent settings`` refuses a session idle timeout it can't send, before any request (AF13.9f P13), and turns trace recording on or off (AF14.444)."""

from __future__ import annotations

import json

import httpx
import pytest
from click.testing import CliRunner, Result

from agilerl import cli_common
from agilerl.cli import main
from agilerl.client import ArenaClient

AGENT = "01M9GAHVHDQZVN1M3XCMH0259N"


def run(args: list[str]) -> Result:
    """Run ``arena agent settings --agent AGENT ARGS`` with no Arena key, so any request would fail otherwise."""
    return CliRunner().invoke(main, ["agent", "settings", "--agent", AGENT, *args])


def test_session_idle_minutes_with_default_session_idle_is_a_usage_error() -> None:
    result = run(["--session-idle-minutes", "5", "--default-session-idle"])

    assert result.exit_code == 2, result.output
    assert "--default-session-idle" in result.output


@pytest.mark.parametrize("minutes", ["0", "1441"])
def test_session_idle_minutes_outside_1_to_1440_is_refused_before_any_request(
    minutes: str,
) -> None:
    result = run(["--session-idle-minutes", minutes])

    assert result.exit_code == 2, result.output
    assert "1<=x<=1440" in result.output


SETTINGS = {
    "spendCapUsdMonth": None,
    "rateLimitRpm": None,
    "piiRedaction": True,
    "harness": None,
    "sessionIdleMinutes": None,
    "recordTraces": True,
}


def patches(monkeypatch: pytest.MonkeyPatch, args: list[str]) -> list[object]:
    """Run ``arena agent settings --agent AGENT ARGS`` against a fake Arena; the bodies it PATCHed."""
    sent: list[object] = []

    def answer(request: httpx.Request) -> httpx.Response:
        if request.method == "PATCH":
            sent.append(json.loads(request.content))
        return httpx.Response(200, json=SETTINGS)

    def client(**_: object) -> ArenaClient:
        built = ArenaClient(api_key="cli-key", base_url="https://arena.test")
        built.http = httpx.Client(
            base_url="https://arena.test/api", transport=httpx.MockTransport(answer)
        )
        return built

    monkeypatch.setattr(cli_common, "ArenaClient", client)
    result = run(args)
    assert result.exit_code == 0, result.output
    return sent


def test_no_record_traces_patches_record_traces_false(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert patches(monkeypatch, ["--no-record-traces"]) == [{"recordTraces": False}]


def test_record_traces_patches_record_traces_true(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert patches(monkeypatch, ["--record-traces"]) == [{"recordTraces": True}]


def test_leaving_out_both_record_traces_flags_sends_no_record_traces(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sent = patches(monkeypatch, ["--rate-limit", "60"])

    assert sent == [{"rateLimitRpm": 60}]
