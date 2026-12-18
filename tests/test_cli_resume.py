# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""``arena agent runs resume`` against a fake Arena (AF2.44c, ``docs/design/af2-44c-user-resume.md``, "CLI and UI contract").

Numbers in ``[]`` are the design's "Tests the tester writes".
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

import httpx
import pytest
from click.testing import CliRunner, Result

from agilerl.cli import main

AGENT = "01JF8Z5R2M3N4P5Q6R7S8T9V0W"
RUN = "01JF8Z5R2M3N4P5Q6R7S8T9V0X"
RUN_PATH = f"agents/{AGENT}/training-runs/{RUN}"
RESUME_PATH = f"{RUN_PATH}/resume"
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
RESUMED = {
    "run": {"id": RUN, "name": "support-run", "phase": "Stopped"},
    "attempt": 1,
    "fromCheckpoint": {"id": "01JEXAMPLE0000000000000001", "step": 200},
    "deletedSteps": [300, 400],
    "changed": True,
}


@dataclass
class FakeArena:
    """Answers the resume route from a script of responses, and records each body."""

    answers: list[httpx.Response] = field(default_factory=list)
    bodies: list[Any] = field(default_factory=list)

    checkpoints: list[dict[str, Any]] = field(default_factory=list)

    def handle(self, request: httpx.Request) -> httpx.Response:
        path = request.url.raw_path.decode().split("?")[0].removeprefix("/api/")
        if (request.method, path) == ("GET", RUN_PATH):
            return httpx.Response(
                200, json={"id": RUN, "checkpoints": self.checkpoints}
            )
        assert (request.method, path) == ("POST", RESUME_PATH)
        self.bodies.append(json.loads(request.content) if request.content else None)
        return self.answers.pop(0)


@pytest.fixture
def arena(monkeypatch: pytest.MonkeyPatch) -> FakeArena:
    fake = FakeArena()
    real = httpx.Client

    def client(**kwargs: Any) -> httpx.Client:
        return real(transport=httpx.MockTransport(fake.handle), **kwargs)

    monkeypatch.setattr(httpx, "Client", client)
    monkeypatch.setenv("ARENA_API_KEY", "cli-key")
    monkeypatch.setenv("ARENA_BASE_URL", "http://arena.test")
    return fake


def resume(*args: str) -> Result:
    # CliRunner gives the command no terminal.
    return CliRunner().invoke(
        main, ["agent", "runs", "resume", RUN, "--agent", AGENT, *args]
    )


def test_yes_confirms_with_exactly_the_steps_the_first_409_listed(
    arena: FakeArena,
) -> None:
    """[19] The CLI's step 3: the second request echoes the steps the first 409 named."""
    arena.answers = [
        httpx.Response(409, json=NOT_CONFIRMED),
        httpx.Response(200, json=RESUMED),
    ]

    result = resume("--checkpoint", "01JEXAMPLE0000000000000001", "--yes")

    assert result.exit_code == 0, result.output
    assert len(arena.bodies) == 2
    assert "confirmDeletedSteps" not in (arena.bodies[0] or {})
    assert arena.bodies[1]["confirmDeletedSteps"] == [300, 400]
    assert arena.bodies[1]["checkpointId"] == "01JEXAMPLE0000000000000001"


def test_without_yes_and_without_a_terminal_it_fails_naming_yes_after_one_request(
    arena: FakeArena,
) -> None:
    """[20] ``must_confirm``: no terminal and no ``--yes`` never sends the confirm."""
    arena.answers = [httpx.Response(409, json=NOT_CONFIRMED)]

    result = resume("--checkpoint", "01JEXAMPLE0000000000000001")

    assert result.exit_code != 0
    assert "--yes" in result.output
    assert len(arena.bodies) == 1


def checkpoint(id_: str, step: int, *, best: bool = False, last: bool = False) -> dict:
    return {"id": id_, "step": step, "isBest": best, "isLast": last}


@pytest.mark.parametrize(
    ("choice", "expected"),
    [("best", "01JEXAMPLE0000000000000002"), ("last", "01JEXAMPLE0000000000000003")],
)
def test_best_and_last_resume_from_the_runs_best_and_last_checkpoint_rows(
    arena: FakeArena, choice: str, expected: str
) -> None:
    """P17: ``best`` and ``last`` are sent as the id of the row the run marks so."""
    arena.checkpoints = [
        checkpoint("01JEXAMPLE0000000000000003", 300, last=True),
        checkpoint("01JEXAMPLE0000000000000002", 200, best=True),
        checkpoint("01JEXAMPLE0000000000000001", 100),
    ]
    arena.answers = [httpx.Response(200, json=RESUMED)]

    result = resume("--checkpoint", choice, "--yes")

    assert result.exit_code == 0, result.output
    assert arena.bodies == [{"checkpointId": expected}]


def test_best_on_a_run_with_no_best_checkpoint_is_a_usage_error_with_no_resume(
    arena: FakeArena,
) -> None:
    """P17: a missing best row is named, and no resume is sent."""
    arena.checkpoints = [checkpoint("01JEXAMPLE0000000000000001", 100, last=True)]

    result = resume("--checkpoint", "best", "--yes")

    assert result.exit_code == 2, result.output
    assert "no best checkpoint" in result.output
    assert arena.bodies == []


@pytest.mark.parametrize("args", [(), ("--from-scratch",)])
def test_a_resume_without_a_checkpoint_is_a_usage_error_with_no_request(
    arena: FakeArena, args: tuple[str, ...]
) -> None:
    """P17: ``--checkpoint`` is required, as the run page always picks one."""
    result = resume(*args, "--yes")

    assert result.exit_code == 2, result.output
    assert arena.bodies == []
