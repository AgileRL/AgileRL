# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""``agent deploy`` names the hourly price before anything starts."""

from __future__ import annotations

import json
from collections.abc import Iterator

import pytest

from tests.test_cli_command_cleanup import AGENT, ROOT, VERSION, FakeArena, serve

DEPLOYMENTS = f"{ROOT}/deployments"
QUOTE = f"{DEPLOYMENTS}/quote"
ON_L4 = {"pricePerHourUsd": 3.6, "resourceClassName": "l4x1"}
DEPLOY = ("deploy", "--version", VERSION)


@pytest.fixture
def arena() -> Iterator[FakeArena]:
    server = FakeArena()
    server.routes[("POST", QUOTE)] = ON_L4
    yield from serve(server)


@pytest.mark.parametrize("extra", [(), ("--yes",)], ids=["bare", "yes"])
def test_quote_prints_the_price_and_deploys_nothing(
    arena: FakeArena, extra: tuple[str, ...]
) -> None:
    result = arena.agent(*DEPLOY, "--quote", *extra)

    assert result.exit_code == 0, result.output
    assert result.stdout == "Estimated deployment cost: $3.60/hour on l4x1.\n"
    assert [path for _, path, _ in arena.writes()] == [QUOTE]


def test_quote_under_json_prints_arenas_reply(arena: FakeArena) -> None:
    result = arena.agent(*DEPLOY, "--quote", json_output=True)

    assert json.loads(result.stdout) == ON_L4


def test_quote_of_a_managed_deploy_says_it_bills_no_hourly_price(
    arena: FakeArena,
) -> None:
    arena.routes[("POST", QUOTE)] = {
        "pricePerHourUsd": None,
        "resourceClassName": None,
    }

    result = arena.agent(*DEPLOY, "--quote")

    assert result.stdout == "Estimated deployment cost: no hourly charge.\n"


def test_without_a_terminal_the_refused_question_names_the_price(
    arena: FakeArena,
) -> None:
    result = arena.agent(*DEPLOY)

    assert result.exit_code == 1
    shown = " ".join(result.output.split())
    assert f"Deploy {VERSION} on {AGENT}? Estimated cost: $3.60/hour on l4x1." in shown
    assert "--yes" in shown
    assert [path for _, path, _ in arena.writes()] == [QUOTE]


def test_a_server_that_cannot_quote_still_gets_the_question(arena: FakeArena) -> None:
    arena.routes[("POST", QUOTE)] = lambda _query: (405, None)

    result = arena.agent(*DEPLOY)

    assert result.exit_code == 1
    assert f"Deploy {VERSION} on {AGENT}?" in " ".join(result.output.split())
    assert [path for _, path, _ in arena.writes()] == [QUOTE]
