# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""``arena agent settings`` refuses a session idle timeout it can't send, before any request (AF13.9f P13), and turns trace recording on or off (AF14.444)."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from click.testing import CliRunner, Result

from agilerl.cli import main
from tests.arena_views import SETTINGS_VIEW
from tests.test_cli_command_cleanup import ROOT, FakeArena, serve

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


@pytest.fixture
def arena() -> Iterator[FakeArena]:
    yield from serve(FakeArena())


def patches(arena: FakeArena, *args: str) -> list[object]:
    """Run ``arena agent settings ARGS`` against ``arena``; the bodies it PATCHed."""
    path = f"{ROOT}/settings"
    arena.routes[("PATCH", path)] = SETTINGS_VIEW
    result = arena.agent("settings", *args)
    assert result.exit_code == 0, result.output
    return [
        body
        for method, sent_to, body in arena.writes()
        if (method, sent_to) == ("PATCH", path)
    ]


def test_no_record_traces_patches_record_traces_false(arena: FakeArena) -> None:
    assert patches(arena, "--no-record-traces") == [{"recordTraces": False}]


def test_record_traces_patches_record_traces_true(arena: FakeArena) -> None:
    assert patches(arena, "--record-traces") == [{"recordTraces": True}]


def test_leaving_out_both_record_traces_flags_sends_no_record_traces(
    arena: FakeArena,
) -> None:
    assert patches(arena, "--rate-limit", "60") == [{"rateLimitRpm": 60}]
