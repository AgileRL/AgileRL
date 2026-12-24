# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""The CLI's side of docs/design/af14-1010-walkthrough-evals-platform.md: ``compare --suite`` and ``serving-fit`` without an agent."""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from tests.test_cli_command_cleanup import AGENT, FakeArena, serve

VERSION = "01M9GAHVHDQZVN1M3XCMH0259P"
BASE_MODEL = "Qwen/Qwen3.6-35B-A3B"


@pytest.fixture
def arena() -> Iterator[FakeArena]:
    fake = FakeArena()
    fake.routes |= {
        ("GET", f"agents/{AGENT}/model-versions/compare"): {"versions": []},
        ("POST", "compute/serving-fit"): [],
    }
    yield from serve(fake)


def test_compare_with_a_suite_asks_arena_for_that_suite(arena: FakeArena) -> None:
    result = arena.cli(
        *("agent", "model-versions", "compare", VERSION),
        *("--suite", "support-suite", "--agent", AGENT),
        json_output=True,
    )

    assert result.exit_code == 0, result.output
    query = arena.calls[-1][2]
    assert query == {"ids": VERSION, "suite": "support-suite"}


def test_serving_fit_of_a_base_model_needs_no_agent_and_sends_none(
    arena: FakeArena,
) -> None:
    result = arena.cli("compute", "serving-fit", "--base-model", BASE_MODEL)

    assert result.exit_code == 0, result.output
    assert arena.calls[-1][3] == {"baseModel": BASE_MODEL}


def test_serving_fit_of_a_version_sends_the_agent_it_belongs_to(
    arena: FakeArena,
) -> None:
    result = arena.cli("compute", "serving-fit", "--version", VERSION, "--agent", AGENT)

    assert result.exit_code == 0, result.output
    assert arena.calls[-1][3] == {"agentId": AGENT, "modelVersionId": VERSION}
