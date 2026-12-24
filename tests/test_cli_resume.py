# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""``arena agent runs resume`` against a fake Arena (AF2.44c, ``docs/design/af2-44c-user-resume.md``, "CLI and UI contract").

Numbers in ``[]`` are the design's "Tests the tester writes".
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest
from click.testing import Result

from tests.arena_views import ESCAPED, RAW
from tests.test_cli_command_cleanup import FakeArena, serve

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


@pytest.fixture
def arena() -> Iterator[FakeArena]:
    fake = FakeArena()
    fake.routes[("GET", RUN_PATH)] = run()
    yield from serve(fake)


def run(**changes: Any) -> dict[str, Any]:
    """The run as Arena shows it: ended, with no checkpoints, unless ``changes`` say otherwise."""
    return {
        "id": RUN,
        "name": "support-run",
        "phase": "Stopped",
        "checkpoints": [],
        **changes,
    }


def answer_resume(arena: FakeArena, *answers: tuple[int, dict[str, Any]]) -> None:
    """Answer each resume request with the next ``(status, body)`` of ``answers``."""
    replies = iter(answers)
    arena.routes[("POST", RESUME_PATH)] = lambda _query: next(replies)


def resume_bodies(arena: FakeArena) -> list[Any]:
    """The body of each resume request, which are the only writes there may be."""
    writes = arena.writes()
    assert {(method, path) for method, path, _ in writes} <= {("POST", RESUME_PATH)}
    return [body for _, _, body in writes]


def resume(arena: FakeArena, *args: str) -> Result:
    # The command gets no terminal.
    return arena.cli("agent", "runs", "resume", RUN, "--agent", AGENT, *args)


def test_yes_confirms_with_exactly_the_steps_the_first_409_listed(
    arena: FakeArena,
) -> None:
    """[19] The CLI's step 3: the second request echoes the steps the first 409 named."""
    answer_resume(arena, (409, NOT_CONFIRMED), (200, RESUMED))

    result = resume(arena, "--checkpoint", "01JEXAMPLE0000000000000001", "--yes")

    assert result.exit_code == 0, result.output
    first, second = resume_bodies(arena)
    assert "confirmDeletedSteps" not in (first or {})
    assert second["confirmDeletedSteps"] == [300, 400]
    assert second["checkpointId"] == "01JEXAMPLE0000000000000001"


def test_without_yes_and_without_a_terminal_it_fails_naming_yes_after_one_request(
    arena: FakeArena,
) -> None:
    """[20] ``must_confirm``: no terminal and no ``--yes`` never sends the confirm."""
    answer_resume(arena, (409, NOT_CONFIRMED))

    result = resume(arena, "--checkpoint", "01JEXAMPLE0000000000000001")

    assert result.exit_code != 0
    assert "--yes" in result.output
    assert len(resume_bodies(arena)) == 1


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
    checkpoints = [
        checkpoint("01JEXAMPLE0000000000000003", 300, last=True),
        checkpoint("01JEXAMPLE0000000000000002", 200, best=True),
        checkpoint("01JEXAMPLE0000000000000001", 100),
    ]
    arena.routes[("GET", RUN_PATH)] = run(checkpoints=checkpoints)
    answer_resume(arena, (200, RESUMED))

    result = resume(arena, "--checkpoint", choice, "--yes")

    assert result.exit_code == 0, result.output
    assert resume_bodies(arena) == [{"checkpointId": expected}]


def test_best_on_a_run_with_no_best_checkpoint_is_a_usage_error_with_no_resume(
    arena: FakeArena,
) -> None:
    """P17: a missing best row of an ended run is named, and no resume is sent."""
    checkpoints = [checkpoint("01JEXAMPLE0000000000000001", 100, last=True)]
    arena.routes[("GET", RUN_PATH)] = run(checkpoints=checkpoints)

    result = resume(arena, "--checkpoint", "best", "--yes")

    assert result.exit_code == 2, result.output
    assert "This run has no best checkpoint." in " ".join(result.output.split())
    assert resume_bodies(arena) == []


@pytest.mark.parametrize("phase", ["Pending", "Running"])
@pytest.mark.parametrize("choice", ["best", "last"])
def test_a_choice_of_checkpoint_on_a_run_not_ended_says_it_is_still_running(
    arena: FakeArena, choice: str, phase: str
) -> None:
    """AF14.1050 promise 6."""
    arena.routes[("GET", RUN_PATH)] = run(phase=phase)

    result = resume(arena, "--checkpoint", choice, "--yes")

    assert result.exit_code == 2, result.output
    assert f"Run support-run has not finished; no {choice} checkpoint yet." in " ".join(
        result.output.split()
    )
    assert resume_bodies(arena) == []


def test_a_run_not_ended_prints_control_characters_of_its_name_as_escapes(
    arena: FakeArena,
) -> None:
    """AF14.1050 failure spec."""
    arena.routes[("GET", RUN_PATH)] = run(name=RAW, phase="Running")

    result = resume(arena, "--checkpoint", "best", "--yes")

    assert f"Run {ESCAPED} has not finished" in " ".join(result.output.split())


@pytest.mark.parametrize("args", [(), ("--from-scratch",)])
def test_a_resume_without_a_checkpoint_is_a_usage_error_with_no_request(
    arena: FakeArena, args: tuple[str, ...]
) -> None:
    """P17: ``--checkpoint`` is required, as the run page always picks one."""
    result = resume(arena, *args, "--yes")

    assert result.exit_code == 2, result.output
    assert arena.calls == []
