# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""One word per thing across the CLI (docs/design/cli-terminology.md).

Arena is the loopback server of ``test_cli_command_cleanup``: it answers each
``(method, path)`` with a canned body and records every request.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from typing import Any

import pytest

from tests.arena_views import (
    EVAL_REPORT,
    EVAL_RUN_VIEW,
    SUITE_EVAL,
    SUITE_RUN_VIEW,
)
from tests.test_cli_command_cleanup import (
    AGENT,
    ENV,
    ROOT,
    VERSION,
    FakeArena,
)

SUITE_RUN = "01JX0000000000000000000001"
REFUNDS_RUN = "01JX0000000000000000000002"
TONE_RUN = "01JX0000000000000000000003"
# A value only the refunds eval run's report holds.
REFUNDS_REPORT_NOTE = "refunds-report-7f3a"
HOSTED = {
    "id": "hosted",
    "name": "hosted",
    "kind": "hosted",
    "availability": {"status": "online", "reason": None},
    "workloads": ["training", "deploy"],
    "trainingDefault": True,
    "platformFees": None,
    "classes": [],
}


@pytest.fixture
def arena() -> Iterator[FakeArena]:
    server = FakeArena()
    # A short poll, so shutdown returns at once.
    thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
    )
    thread.start()
    yield server
    server.shutdown()
    server.server_close()


# Errors: an old CLI name is click's "No such command", exit 2.


@pytest.mark.parametrize(
    "args",
    [
        ("agent", "promote", "--version", VERSION, "--yes"),
        ("agent", "versions", "list"),
        ("agent", "prompts", "use-version", "support", "v1"),
        ("agent", "rubrics", "use-version", "quality", "v1"),
        ("agent", "evals", "use-version", "refunds", "v1"),
        ("agent", "eval-suites", "use-version", "release", "v1"),
        ("agent", "environments", "use-version", ENV, "v1"),
        ("agent", "prompts", "pin", "support:v2", "--yes"),
        ("agent", "datasets", "delete", "calls", "--yes"),
        ("agent", "datasets", "rejected", "calls"),
        (
            "agent",
            "environments",
            "versions",
            "create",
            ENV,
            "v2",
            "--url",
            "https://env.example.com",
        ),
        ("targets", "list"),
        ("targets", "show", "hosted"),
    ],
    ids=lambda args: " ".join(args[:4]),
)
def test_an_old_name_is_no_such_command_and_sends_nothing(
    arena: FakeArena, args: tuple[str, ...]
) -> None:
    """cli-terminology §1, §2, §4 and Errors."""
    on_agent = ("--agent", AGENT) if args[0] == "agent" else ()

    result = arena.cli(*args, *on_agent)

    assert result.exit_code == 2, result.output
    assert "No such command" in result.output
    assert arena.calls == []


# §4: set-current replaces use-version.


@pytest.mark.parametrize("kind", ["evals", "eval-suites"])
def test_set_current_sets_the_current_version(arena: FakeArena, kind: str) -> None:
    """cli-terminology §4: ``<kind> set-current NAME vN``."""
    result = arena.agent(kind, "set-current", "quality", "v1")

    assert result.exit_code == 0, result.output
    assert arena.writes() == [("PUT", f"{ROOT}/{kind}/quality/current", {"version": 1})]


# §2: compute replaces target.


def test_compute_list_lists_the_compute(arena: FakeArena) -> None:
    """cli-terminology §2: ``arena compute list`` reads ``GET /compute``."""
    arena.routes[("GET", "compute")] = [HOSTED]

    result = arena.cli("compute", "list")

    assert result.exit_code == 0, result.output
    assert [(m, p) for m, p, _, _ in arena.calls] == [("GET", "compute")]
    assert "hosted" in result.output


def test_compute_show_reads_only_the_compute_routes(arena: FakeArena) -> None:
    """cli-terminology §2: ``arena compute show NAME`` reads ``/compute`` or ``/compute/{name}``."""
    arena.routes[("GET", "compute")] = [HOSTED]
    arena.routes[("GET", "compute/hosted")] = HOSTED

    result = arena.cli("compute", "show", "hosted")

    assert result.exit_code == 0, result.output
    paths = [p for _, p, _, _ in arena.calls]
    assert paths
    assert all(p in ("compute", "compute/hosted") for p in paths), paths


def test_deploy_compute_sends_compute(arena: FakeArena) -> None:
    """cli-terminology §2: ``deploy --compute`` sends ``compute``, not ``target``."""
    result = arena.agent("deploy", "--version", VERSION, "--compute", "hosted", "--yes")

    assert result.exit_code == 0, result.output
    [(_, _, body)] = arena.writes()
    assert body["compute"] == {"kind": "hosted"}
    assert "target" not in body


def test_deploy_target_is_no_such_option(arena: FakeArena) -> None:
    """cli-terminology Errors: ``--target`` is gone from ``deploy``."""
    result = arena.agent("deploy", "--version", VERSION, "--target", "hosted", "--yes")

    assert result.exit_code == 2, result.output
    assert "No such option" in result.output
    assert arena.writes() == []


# §6: eval-runs show ID --eval NAME.


def serve_suite_run(arena: FakeArena) -> None:
    """A finished suite run of two evals, refunds and tone, each with its eval run."""
    arena.routes[("GET", f"{ROOT}/eval-suite-runs/{SUITE_RUN}")] = {
        **SUITE_RUN_VIEW,
        "id": SUITE_RUN,
        "evals": [
            {**SUITE_EVAL, "name": "refunds", "evalRunId": REFUNDS_RUN},
            {**SUITE_EVAL, "name": "tone", "evalRunId": TONE_RUN},
        ],
    }
    arena.routes[("GET", f"{ROOT}/eval-runs/{REFUNDS_RUN}")] = eval_run(
        REFUNDS_RUN, REFUNDS_REPORT_NOTE
    )
    arena.routes[("GET", f"{ROOT}/eval-runs/{TONE_RUN}")] = eval_run(
        TONE_RUN, "tone-report"
    )


def eval_run(run_id: str, note: str) -> dict[str, Any]:
    """An EvalRunView that has succeeded, its report holding ``note``."""
    return {
        **EVAL_RUN_VIEW,
        "id": run_id,
        "report": {
            **EVAL_REPORT,
            "summary": {**EVAL_REPORT["summary"], "note": note},
        },
    }


def test_eval_runs_show_eval_reads_that_evals_run(arena: FakeArena) -> None:
    """cli-terminology §6: ``--eval NAME`` reads ``GET …/eval-runs/{id}`` for that eval."""
    serve_suite_run(arena)

    result = arena.agent("eval-runs", "show", SUITE_RUN, "--eval", "refunds")

    assert result.exit_code == 0, result.output
    assert arena.gets(f"{ROOT}/eval-runs/{REFUNDS_RUN}")
    assert not arena.gets(f"{ROOT}/eval-runs/{TONE_RUN}")


def test_eval_runs_show_eval_prints_that_evals_report(arena: FakeArena) -> None:
    """cli-terminology §6: it prints that eval's result and report."""
    serve_suite_run(arena)

    result = arena.agent(
        "eval-runs", "show", SUITE_RUN, "--eval", "refunds", json_output=True
    )

    assert result.exit_code == 0, result.output
    assert REFUNDS_REPORT_NOTE in json.dumps(json.loads(result.output))


def test_eval_runs_show_unknown_eval_fails_listing_the_runs_evals(
    arena: FakeArena,
) -> None:
    """cli-terminology Errors: an eval the run doesn't have is an error that lists its evals."""
    serve_suite_run(arena)

    result = arena.agent("eval-runs", "show", SUITE_RUN, "--eval", "latency")

    assert result.exit_code != 0
    shown = " ".join(result.output.split())
    assert "refunds" in shown
    assert "tone" in shown
    assert not [p for _, p, _, _ in arena.calls if "/eval-runs/" in p]
