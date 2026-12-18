# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""``Arena.training_runs.resume_run`` against a fake Arena (AF2.44c, ``docs/design/af2-44c-user-resume.md``, "G2. No SDK resume_run").

Numbers in ``[]`` are the design's "Tests added".
"""

from __future__ import annotations

import json

import httpx
import pytest

from agilerl.client import ArenaClient
from agilerl.exceptions import ArenaResumeNotConfirmedError, ArenaValidationError
from agilerl.sdk import Arena

AGENT = "01JF8Z5R2M3N4P5Q6R7S8T9V0W"
RUN = "01JF8Z5R2M3N4P5Q6R7S8T9V0X"
RESUME_PATH = f"/api/agents/{AGENT}/training-runs/{RUN}/resume"
RESUMED = {
    "run": {"id": RUN, "name": "support-run", "phase": "Stopped"},
    "attempt": 1,
    "fromCheckpoint": {"id": "01JEXAMPLE0000000000000001", "step": 200},
    "deletedSteps": [300, 400],
    "changed": True,
}
NOT_CONFIRMED = {
    "error": "resume_not_confirmed",
    "description": "Resuming from step 200 deletes 2 later checkpoints and their files.",
    "fromCheckpoint": {"id": "01JEXAMPLE0000000000000001", "step": 200},
    "deletedCheckpoints": [
        {"id": "01JEXAMPLE0000000000000003", "step": 300, "archived": False},
        {"id": "01JEXAMPLE0000000000000004", "step": 400, "archived": True},
    ],
    "deletedSteps": [300, 400],
    "estimateUsd": 41.2,
}
IN_USE = {
    "error": "checkpoints_in_use",
    "description": "This run can't be resumed from step 200: later checkpoints are in use: model version v3.",
    "inUse": ["model version v3"],
}


def arena_answering(
    sent: list[httpx.Request], status: int, body: dict[str, object]
) -> Arena:
    """An SDK whose client records each request and answers ``status`` with ``body``."""

    def answer(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(status, json=body)

    client = ArenaClient(api_key="test-key", base_url="https://arena.test")
    client.http = httpx.Client(
        base_url="https://arena.test/api", transport=httpx.MockTransport(answer)
    )
    return Arena(client)


def test_a_confirmed_resume_returns_the_200_body() -> None:
    sent: list[httpx.Request] = []

    body = arena_answering(sent, 200, RESUMED).training_runs.resume_run(
        AGENT,
        RUN,
        checkpoint_id="01JEXAMPLE0000000000000001",
        confirm_deleted_steps=[300, 400],
    )

    assert body == RESUMED
    assert [(r.method, r.url.path) for r in sent] == [("POST", RESUME_PATH)]
    assert json.loads(sent[0].content) == {
        "checkpointId": "01JEXAMPLE0000000000000001",
        "confirmDeletedSteps": [300, 400],
    }


def test_from_scratch_sends_the_flag_and_no_confirm_when_none_is_given() -> None:
    sent: list[httpx.Request] = []

    arena_answering(sent, 200, RESUMED).training_runs.resume_run(
        AGENT, RUN, from_scratch=True
    )

    assert json.loads(sent[0].content) == {"fromScratch": True}


def test_another_409_is_not_a_missing_confirm() -> None:
    other = {"error": "conflict", "description": "Already resuming from step 200."}

    with pytest.raises(ArenaValidationError) as raised:
        arena_answering([], 409, other).training_runs.resume_run(AGENT, RUN)

    assert not isinstance(raised.value, ArenaResumeNotConfirmedError)


def test_the_confirm_409_raises_with_what_would_be_deleted() -> None:
    with pytest.raises(ArenaResumeNotConfirmedError) as raised:
        arena_answering([], 409, NOT_CONFIRMED).training_runs.resume_run(AGENT, RUN)

    assert raised.value.deleted_steps == [300, 400]
    assert raised.value.from_checkpoint == NOT_CONFIRMED["fromCheckpoint"]
    assert raised.value.deleted_checkpoints == NOT_CONFIRMED["deletedCheckpoints"]
    assert raised.value.estimate_usd == 41.2
    assert isinstance(raised.value, ArenaValidationError)


def test_checkpoints_in_use_raises_a_validation_error_carrying_the_names() -> None:
    with pytest.raises(ArenaValidationError) as raised:
        arena_answering([], 409, IN_USE).training_runs.resume_run(
            AGENT, RUN, checkpoint_id="01JEXAMPLE0000000000000001"
        )

    assert raised.value.in_use == ["model version v3"]  # type: ignore[attr-defined]  # subclass attribute


def test_a_checkpoint_with_from_scratch_raises_value_error_and_sends_nothing() -> None:
    sent: list[httpx.Request] = []

    with pytest.raises(ValueError, match=r"checkpoint|from_scratch"):
        arena_answering(sent, 200, RESUMED).training_runs.resume_run(
            AGENT, RUN, checkpoint_id="01JEXAMPLE0000000000000001", from_scratch=True
        )

    assert sent == []
