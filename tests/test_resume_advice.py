# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""AF14.1940 e. Both clients preserve the API's advice on a refused resume."""

import re
from collections.abc import Iterator

import pytest

from agilerl.exceptions import ArenaValidationError
from tests.test_cli_command_cleanup import FakeArena, serve
from tests.test_cli_resume import RUN_PATH, answer_resume, resume, run
from tests.test_sdk_resume import AGENT, RUN, arena_answering

CHECKPOINT = "01JEXAMPLE0000000000000001"
REFUSALS = [
    {
        "error": "checkpoints_in_use",
        "description": "Step 200 is in use by model version v2. Start a new run from step 100.",
        "inUse": ["model version v2"],
    },
    {
        "error": "checkpoint_incomplete",
        "description": "Step 200 is incomplete. Start a new run from step 100.",
    },
]


@pytest.fixture
def arena() -> Iterator[FakeArena]:
    fake = FakeArena()
    fake.routes[("GET", RUN_PATH)] = run()
    yield from serve(fake)


@pytest.mark.parametrize("refusal", REFUSALS)
def test_cli_shows_the_resume_refusal(arena: FakeArena, refusal: dict) -> None:
    answer_resume(arena, (409, refusal))

    result = resume(arena, "--checkpoint", CHECKPOINT, "--yes")

    assert result.exit_code != 0
    assert refusal["description"] in " ".join(result.stderr.split())


@pytest.mark.parametrize("refusal", REFUSALS)
def test_sdk_shows_the_resume_refusal(refusal: dict) -> None:
    sdk = arena_answering([], 409, refusal)
    step = CHECKPOINT if refusal["error"] == "checkpoints_in_use" else None

    with pytest.raises(ArenaValidationError, match=re.escape(refusal["description"])):
        sdk.training_runs.resume_run(AGENT, RUN, checkpoint_id=step)
