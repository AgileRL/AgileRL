# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""What ``agent train`` and ``agent runs`` print (docs/design/af14-760-cli-output.md, "MR 3 in detail", Training)."""

from __future__ import annotations

import json
import re
import signal
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from agilerl.config import store_key
from agilerl.manifest_flags import bundled_schema
from tests.arena_views import (
    AGENT,
    AGENT_DETAIL,
    BASE_MODEL,
    CHECKPOINT,
    CHECKPOINT_VIEW,
    CREATED_AT,
    EVAL_RESULT,
    EVAL_RUN,
    MODEL_VERSION,
    RUN,
    RUN_DETAIL,
    RUN_QUOTE,
    RUN_VIEW,
    SUITE_RUN,
    SUITE_RUN_VIEW,
)
from tests.test_cli_account_output import FAULTS, Fault, printed
from tests.test_cli_command_cleanup import ROOT, FakeArena, ctrl_c, page, serve

ON_AGENT = ("--agent", AGENT)
RUNS = f"{ROOT}/training-runs"
RUN_ROUTE = f"{RUNS}/{RUN}"
METRICS = f"{RUN_ROUTE}/metrics"
SUITE_RUNS = f"{ROOT}/eval-suite-runs"
LOGS = f"{RUN_ROUTE}/logs"
# What RUN_QUOTE prints, before and after a run starts.
QUOTE_LINES = [
    "Quote: hosted, l40sx4 (1 x 4 x l40s), $27.53/h, head node included",
    "  context 8,192 tokens",
    "  steps 12, about 380.0 s/step",
    "  about 1.3 h",
    "  Train and evaluate: ~$49.98",
    "  Step time, hours and cost are estimates.",
]
MANIFEST_OK = "ok: manifest is valid."
# Arena's reply once a run resumes.
RESUMED = {
    "run": RUN_VIEW,
    "attempt": 1,
    "fromCheckpoint": {"id": CHECKPOINT, "step": 2},
    "deletedSteps": [3],
    "changed": True,
}


def gpu_class(shape: str, hardware: str, price: float, **fit: Any) -> dict[str, Any]:
    """A ClassView the run fits on one node, unless ``fit`` says otherwise."""
    return {
        "shape": shape,
        "displayName": hardware,
        "gpuType": shape.rsplit("x", 1)[0],
        "gpusPerNode": int(shape.rsplit("x", 1)[1]),
        "pricePerHour": price,
        "available": True,
        "capacity": {"room": "unknown", "reason": None},
        "fit": {
            "fits": True,
            "reason": None,
            "cheapest": False,
            "numNodes": 1,
            **fit,
        },
    }


def compute(name: str, *classes: dict[str, Any]) -> dict[str, Any]:
    """A TargetView of compute ``name``."""
    return {
        "id": name,
        "name": name,
        "kind": "hosted" if name == "hosted" else "cluster",
        "availability": {"status": "online", "reason": None},
        "workloads": ["training", "deploy"],
        "trainingDefault": name == "hosted",
        "platformFees": None,
        "classes": list(classes),
    }


L40S = gpu_class("l40sx4", "4\u00d7 L40S", 26.24, cheapest=True)
B200 = {
    **gpu_class("b200x8", "8\u00d7 B200", 136.0),
    "capacity": {"room": "low", "reason": "The cloud reports few."},
}
TOO_SMALL = gpu_class(
    "l4x1", "1\u00d7 L4", 1.2, fits=False, reason="The model needs 80 GB."
)
NO_ROOM = gpu_class(
    "a100-80x8", "8\u00d7 A100", 40.0, fits=False, reason="None are free."
)


@pytest.fixture
def arena() -> Iterator[FakeArena]:
    fake = FakeArena()
    fake.routes |= {
        ("GET", ROOT): AGENT_DETAIL,
        ("GET", "schemas/training"): bundled_schema("training"),
        ("POST", f"{RUNS}/validate"): {"ok": True, "errors": []},
        ("POST", "compute/fit"): [compute("hosted", L40S)],
        ("POST", f"{RUNS}/quote"): RUN_QUOTE,
        ("POST", RUNS): {**RUN_DETAIL, "orgFirstTrainingRun": False},
        ("GET", RUNS): page(RUN_VIEW),
        ("GET", RUN_ROUTE): RUN_DETAIL,
        ("PATCH", RUN_ROUTE): {**RUN_VIEW, "name": "baseline v2"},
        ("POST", f"{RUN_ROUTE}/stop"): {**RUN_VIEW, "stopRequested": True},
        ("POST", f"{RUN_ROUTE}/archive"): RUN_VIEW,
        ("GET", METRICS): [],
        ("GET", LOGS): {"logs": "step 1", "truncated": False},
        ("GET", SUITE_RUNS): [],
    }
    yield from serve(fake)


@pytest.fixture
def manifest(tmp_path: Path) -> str:
    path = tmp_path / "run.yaml"
    path.write_text(
        "training_type: reinforcement\nenvironment: gsm\ncompute: hosted\n",
        encoding="utf-8",
    )
    return str(path)


# train


def test_train_says_what_it_started_and_how_to_follow_it_after_the_quote(
    arena: FakeArena, manifest: str
) -> None:
    result = arena.agent("train", "-f", manifest, "--yes")

    assert result.exit_code == 0, result.output
    assert result.stdout.splitlines() == [
        *QUOTE_LINES,
        "Started run support-cispo on l40sx4 (~$49.98).",
        f"Check status: arena agent runs show support-cispo --agent {AGENT}",
        f"Open: {arena.open_url(AGENT, 'run', RUN)}",
    ]
    assert "Idempotency key" not in result.stderr


def test_train_with_a_used_key_says_nothing_new_started(
    arena: FakeArena, manifest: str
) -> None:
    replayed = {**RUN_DETAIL, "orgFirstTrainingRun": False, "alreadyStarted": True}
    arena.routes[("POST", RUNS)] = replayed

    result = arena.agent(
        "train", "-f", manifest, "--yes", "--idempotency-key", "retry-7"
    )

    assert result.exit_code == 0, result.output
    assert result.stdout.splitlines()[len(QUOTE_LINES) :] == [
        (
            "Run support-cispo was already started with this idempotency key; "
            "no new run was created."
        ),
        f"Check status: arena agent runs show support-cispo --agent {AGENT}",
        f"Open: {arena.open_url(AGENT, 'run', RUN)}",
    ]


def test_train_follows_the_run_without_an_agent_nobody_passed(
    arena: FakeArena, manifest: str
) -> None:
    result = arena.cli(
        *("agent", "train", "-f", manifest, "--yes"), env={"ARENA_AGENT": AGENT}
    )

    assert result.exit_code == 0, result.output
    assert (
        result.stdout.splitlines()[-2]
        == "Check status: arena agent runs show support-cispo"
    )


def test_train_as_json_is_arenas_reply_without_an_idempotency_key(
    arena: FakeArena, manifest: str
) -> None:
    result = arena.agent("train", "-f", manifest, "--yes", json_output=True)

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == {**RUN_DETAIL, "orgFirstTrainingRun": False}
    assert "Idempotency key" not in result.stderr


@FAULTS
def test_a_run_that_does_not_start_prints_the_error_and_its_idempotency_key(
    arena: FakeArena, manifest: str, fault: Fault
) -> None:
    arena.routes[("POST", RUNS)] = fault

    result = arena.agent(
        "train", "-f", manifest, "--yes", "--idempotency-key", "retry-7"
    )

    assert result.exit_code == 1, result.output
    assert "Error: " in result.stderr
    assert "Idempotency key: retry-7" in result.stderr.splitlines()
    assert "Idempotency key" not in result.stdout
    assert "Open: " not in result.stdout


def test_a_run_that_does_not_start_prints_the_key_the_cli_made(
    arena: FakeArena, manifest: str
) -> None:
    arena.routes[("POST", RUNS)] = lambda _query: (
        500,
        {"error": "internal", "description": "Try again."},
    )

    result = arena.agent("train", "-f", manifest, "--yes")

    assert result.exit_code == 1, result.output
    assert re.search(r"^Idempotency key: \S+$", result.stderr, re.MULTILINE)


@pytest.mark.usefixtures(ctrl_c.__name__)
def test_ctrl_c_while_a_run_starts_prints_the_key_it_sent(
    arena: FakeArena, manifest: str
) -> None:
    ended = threading.Event()

    def interrupt(_query: dict[str, str]) -> tuple[int, Any]:
        signal.pthread_kill(threading.main_thread().ident, signal.SIGINT)
        ended.wait(timeout=5)
        return 500, None

    arena.routes[("POST", RUNS)] = interrupt

    result = arena.agent("train", "-f", manifest, "--yes")
    ended.set()

    assert result.exit_code != 0
    [sent] = arena.keys
    assert f"Idempotency key: {sent}" in result.stderr.splitlines()
    assert sent not in result.stdout


# train --quote


def quoted(arena: FakeArena, manifest: str, *computes: dict[str, Any]) -> list[str]:
    """The lines ``train --quote`` prints between the manifest's verdict and the quote."""
    arena.routes[("POST", "compute/fit")] = list(computes)
    lines = printed(arena, "agent", "train", "-f", manifest, "--quote", *ON_AGENT)
    assert lines[0] == MANIFEST_OK
    assert lines[-len(QUOTE_LINES) :] == QUOTE_LINES
    return lines[1 : -len(QUOTE_LINES)]


def test_train_quote_lists_the_classes_that_fit_and_counts_the_rest(
    arena: FakeArena, manifest: str
) -> None:
    lines = quoted(arena, manifest, compute("hosted", L40S, TOO_SMALL, B200, NO_ROOM))

    assert lines == [
        "Class\tHardware\t$/h\tCapacity\tNote",
        "l40sx4\t4\u00d7 L40S\t26.24\tunknown\tcheapest that fits",
        "b200x8\t8\u00d7 B200\t136.00\tlow\t",
        "2 other classes do not fit this run.",
    ]


def test_train_quote_counts_one_class_that_does_not_fit(
    arena: FakeArena, manifest: str
) -> None:
    lines = quoted(arena, manifest, compute("hosted", L40S, TOO_SMALL))

    assert lines[-1] == "1 other class does not fit this run."


def test_train_quote_counts_nothing_when_every_class_fits(
    arena: FakeArena, manifest: str
) -> None:
    lines = quoted(arena, manifest, compute("hosted", L40S))

    assert lines == [
        "Class\tHardware\t$/h\tCapacity\tNote",
        "l40sx4\t4\u00d7 L40S\t26.24\tunknown\tcheapest that fits",
    ]


def test_train_quote_notes_the_nodes_of_a_class_that_needs_more_than_one(
    arena: FakeArena, manifest: str
) -> None:
    lines = quoted(
        arena,
        manifest,
        compute(
            "hosted",
            gpu_class("l40sx4", "4\u00d7 L40S", 26.24, cheapest=True, numNodes=2),
            gpu_class("b200x8", "8\u00d7 B200", 136.0, numNodes=3),
        ),
    )

    assert [line.split("\t")[-1] for line in lines[1:]] == [
        "cheapest that fits, 2 nodes",
        "3 nodes",
    ]


def test_train_quote_names_the_compute_when_there_are_several(
    arena: FakeArena, manifest: str
) -> None:
    lines = quoted(
        arena, manifest, compute("hosted", L40S, TOO_SMALL), compute("lab", B200)
    )

    assert lines == [
        "Compute\tClass\tHardware\t$/h\tCapacity\tNote",
        "hosted\tl40sx4\t4\u00d7 L40S\t26.24\tunknown\tcheapest that fits",
        "lab\tb200x8\t8\u00d7 B200\t136.00\tlow\t",
        "1 other class does not fit this run.",
    ]


def test_train_quote_says_why_when_no_class_fits(
    arena: FakeArena, manifest: str
) -> None:
    lines = quoted(arena, manifest, compute("hosted", TOO_SMALL, NO_ROOM))

    assert lines == [
        "Class\tHardware\tWhy",
        "l4x1\t1\u00d7 L4\tThe model needs 80 GB.",
        "a100-80x8\t8\u00d7 A100\tNone are free.",
    ]


def test_train_quote_says_why_no_class_fits_before_arena_refuses_the_quote(
    arena: FakeArena, manifest: str
) -> None:
    arena.routes[("POST", "compute/fit")] = [compute("hosted", TOO_SMALL)]
    arena.routes[("POST", f"{RUNS}/quote")] = lambda _query: (
        422,
        {"error": "invalid", "description": "No class fits this run."},
    )

    result = arena.agent("train", "-f", manifest, "--quote")

    assert result.exit_code == 1, result.output
    assert result.stdout.splitlines() == [
        MANIFEST_OK,
        "Class\tHardware\tWhy",
        "l4x1\t1\u00d7 L4\tThe model needs 80 GB.",
    ]
    assert "No class fits this run." in result.stderr


def test_train_quote_names_each_compute_when_no_class_fits_on_several(
    arena: FakeArena, manifest: str
) -> None:
    lines = quoted(
        arena, manifest, compute("hosted", TOO_SMALL), compute("lab", NO_ROOM)
    )

    assert lines == [
        "Compute\tClass\tHardware\tWhy",
        "hosted\tl4x1\t1\u00d7 L4\tThe model needs 80 GB.",
        "lab\ta100-80x8\t8\u00d7 A100\tNone are free.",
    ]


@pytest.mark.parametrize(
    ("hourly", "shown"), [(3.6, "$3.60/h"), (1234.5, "$1,234.50/h")]
)
def test_the_quotes_price_an_hour_is_money(
    arena: FakeArena, manifest: str, hourly: float, shown: str
) -> None:
    arena.routes[("POST", f"{RUNS}/quote")] = {**RUN_QUOTE, "hourlyUsd": hourly}

    lines = printed(arena, "agent", "train", "-f", manifest, "--quote", *ON_AGENT)

    assert f"Quote: hosted, l40sx4 (1 x 4 x l40s), {shown}, head node included" in lines


def test_the_quote_on_your_own_cluster_says_nothing_of_a_head_node(
    arena: FakeArena, manifest: str
) -> None:
    """AF14.1050 promise 14."""
    arena.routes[("POST", f"{RUNS}/quote")] = {**RUN_QUOTE, "compute": "lab"}

    lines = printed(arena, "agent", "train", "-f", manifest, "--quote", *ON_AGENT)

    assert "Quote: lab, l40sx4 (1 x 4 x l40s), $27.53/h" in lines


def test_train_quote_draws_the_classes_as_a_table(
    arena: FakeArena, manifest: str
) -> None:
    arena.routes[("POST", "compute/fit")] = [compute("hosted", L40S, B200)]

    result = arena.cli(
        *("--output", "table", "agent", "train", "-f", manifest, "--quote"),
        *ON_AGENT,
    )

    assert result.exit_code == 0, result.output
    assert [line.rstrip() for line in result.stdout.splitlines()[1:4]] == [
        "Class   Hardware     $/h  Capacity  Note",
        "l40sx4  4\u00d7 L40S    26.24  unknown   cheapest that fits",
        "b200x8  8\u00d7 B200   136.00  low",
    ]


NO_TRAINING_TYPE = [{"path": "reduced.training_type", "message": "Field required"}]


def test_train_without_a_manifest_prints_arenas_refusal_on_one_line(
    arena: FakeArena,
) -> None:
    """AF14.1050 promises 4 and 5."""
    arena.routes[("GET", "compute")] = [compute("hosted", L40S)]
    arena.routes[("POST", f"{RUNS}/quote")] = lambda _query: (
        422,
        {
            "error": "invalid",
            "description": "reduced.training_type: Field required",
            "errors": NO_TRAINING_TYPE,
        },
    )

    result = arena.agent("train")

    assert result.exit_code == 1
    assert [
        line for line in result.stderr.splitlines() if not line.startswith("agent: ")
    ] == ["Error: Invalid request (422): training_type: Field required"]


def test_an_invalid_manifests_errors_name_its_fields_without_reduced(
    arena: FakeArena, manifest: str
) -> None:
    """AF14.1050 promise 4."""
    arena.routes[("POST", f"{RUNS}/validate")] = {
        "ok": False,
        "errors": NO_TRAINING_TYPE,
    }

    result = arena.agent("train", "-f", manifest, "--quote")

    assert result.exit_code == 1
    assert "  training_type: Field required" in result.stderr.splitlines()


def test_warnings_of_the_quote_and_the_manifest_go_to_stderr(
    arena: FakeArena, manifest: str
) -> None:
    arena.routes[("POST", f"{RUNS}/validate")] = {
        "ok": True,
        "errors": [],
        "warnings": [{"path": "training.batch_size", "message": "It is large."}],
    }
    arena.routes[("POST", f"{RUNS}/quote")] = {
        **RUN_QUOTE,
        "warnings": ["Too many Pods."],
    }

    result = arena.agent("train", "-f", manifest, "--quote")

    assert result.exit_code == 0, result.output
    assert "It is large." in result.stderr
    assert "Too many Pods." in result.stderr
    assert result.stdout.splitlines()[-len(QUOTE_LINES) :] == QUOTE_LINES
    assert "It is large." not in result.stdout
    assert "Too many Pods." not in result.stdout


# runs list


def test_runs_list_prints_the_six_columns(arena: FakeArena) -> None:
    waiting = {
        **RUN_VIEW,
        "name": "faq-sft",
        "trainingType": "supervised",
        "compute": "lab",
        "phase": "Pending",
        "waitingMessage": "Waiting for machines.",
        "costUsd": None,
    }
    arena.routes[("GET", RUNS)] = page(RUN_VIEW, waiting)

    assert printed(arena, "agent", "runs", "list", *ON_AGENT) == [
        "Name\tKind\tStatus\tCompute\tCost\tCreated",
        "support-cispo\treinforcement\tRunning\thosted\t$27.53\t2026-12-17 07:19",
        "faq-sft\tsupervised\tPending\tlab\t\t2026-12-17 07:19",
    ]


def test_runs_list_on_a_terminal_aligns_its_columns(arena: FakeArena) -> None:
    lines = printed(arena, "--output", "table", "agent", "runs", "list", *ON_AGENT)

    assert [line.rstrip() for line in lines] == [
        "Name           Kind           Status   Compute    Cost  Created",
        "support-cispo  reinforcement  Running  hosted   $27.53  2026-12-17 07:19",
    ]


# runs show


def show(arena: FakeArena, **changes: Any) -> dict[str, str]:
    """The lines ``runs show`` prints once the run has ``changes``, by label."""
    arena.routes[("GET", RUN_ROUTE)] = {**RUN_DETAIL, **changes}
    lines = printed(arena, "agent", "runs", "show", RUN, *ON_AGENT)
    return dict(line.partition(": ")[::2] for line in lines)


def test_runs_show_prints_a_run_under_way_with_its_id_and_link_last(
    arena: FakeArena,
) -> None:
    assert printed(arena, "agent", "runs", "show", RUN, *ON_AGENT) == [
        "name: support-cispo",
        "status: Running",
        "kind: reinforcement",
        f"model: {BASE_MODEL}",
        "environment: gsm:v1",
        "progress: 3 of 12 steps, about 40 minutes left",
        "compute: hosted, l40sx4",
        "cost: $27.53 of ~$49.98",
        "created: 2026-12-17 07:19",
        f"id: {RUN}",
        f"open: {arena.open_url(AGENT, 'run', RUN)}",
    ]


def test_runs_show_prints_every_line_of_a_run_that_has_them_all(
    arena: FakeArena,
) -> None:
    arena.routes[("GET", RUN_ROUTE)] = {
        **RUN_DETAIL,
        "phase": "Succeeded",
        "datasetId": "01JD0000000000000000000001",
        "datasetVersionId": "01JW0000000000000000000002",
        "datasetReference": "faq:v2",
        "promptVersionId": "01JQ0000000000000000000002",
        "promptReference": "support:v2",
        "harness": "codex@0.177.4",
        "harnessConfig": {"name": "codex", "version": 2},
        "progress": {
            "step": 12,
            "steps": 12,
            "elapsedSeconds": 4600,
            "secondsLeft": None,
        },
        "result": {
            "modelVersionId": MODEL_VERSION,
            "label": "v3",
            "step": 2,
            "afterRunEval": {"phase": "Succeeded", **EVAL_RESULT},
        },
        "afterRunEval": {
            "evalRunId": EVAL_RUN,
            "heldOut": {"source": "trainingDataset", "dataset": "faq:v2"},
            "phase": "Succeeded",
            "message": None,
            "result": EVAL_RESULT,
        },
    }

    assert printed(arena, "agent", "runs", "show", RUN, *ON_AGENT) == [
        "name: support-cispo",
        "status: Succeeded",
        "kind: reinforcement",
        f"model: {BASE_MODEL}",
        "dataset: faq:v2",
        "environment: gsm:v1",
        "system prompt: support:v2",
        "harness: codex@0.177.4, codex:v2",
        "progress: 12 of 12 steps",
        "compute: hosted, l40sx4",
        "cost: $27.53 of ~$49.98",
        "model version: v3, from step 2",
        "eval: Succeeded: 0.82 (0.79 to 0.85), on the rows of faq:v2 held out from training",
        "created: 2026-12-17 07:19",
        f"id: {RUN}",
        f"open: {arena.open_url(AGENT, 'run', RUN)}",
    ]


@pytest.mark.parametrize(
    ("changes", "status"),
    [
        ({"phase": "Failed", "failureReason": "Out of memory."}, "Out of memory."),
        (
            {
                "phase": "Pending",
                "waitingReason": "WaitingForCapacity",
                "waitingMessage": "No h100 is free.",
            },
            "No h100 is free.",
        ),
        (
            {"phase": "Pending", "waitingReason": "WaitingForDataset"},
            "waiting for dataset",
        ),
        (
            {"phase": "Stopping", "waitingMessage": "Saving a checkpoint."},
            "Saving a checkpoint.",
        ),
    ],
    ids=["failed", "message", "reason", "stopping"],
)
def test_runs_show_says_why_a_run_failed_or_waits(
    arena: FakeArena, changes: dict[str, Any], status: str
) -> None:
    assert show(arena, **changes)["status"] == f"{changes['phase']}: {status}"


def test_runs_show_a_queued_resume_does_not_repeat_the_old_failure(
    arena: FakeArena,
) -> None:
    status = show(
        arena,
        phase="Failed",
        failureReason="The trainer ran out of memory.",
        waitingReason="ResumeQueued",
        waitingMessage="Resume queued. It starts once the machines are released.",
    )["status"]

    assert status == "Queued to resume: It starts once the machines are released."


STARTING = "Starting run. Cluster setup may take a few minutes."


@pytest.mark.parametrize(
    ("message", "shown"),
    [
        (
            'a trainer worker is waiting in init container "prefetch-model-0"',
            "Waiting for trainer initialization.",
        ),
        (
            "the Ray head's readiness probe is failing",
            "The trainer is not passing health checks yet.",
        ),
        (
            (
                "waiting for 2 trainer workers to join: "
                "a trainer worker's readiness probe is failing"
            ),
            "The trainer is not passing health checks yet.",
        ),
        (
            "waiting for 1 trainer worker to join",
            "Waiting for 1 trainer worker to join.",
        ),
        (
            "waiting for 2 trainer workers to join: something new",
            "Waiting for 2 trainer workers to join.",
        ),
        (
            "a trainer worker can't be scheduled: 0/3 nodes are available.",
            "The cluster cannot schedule the run on a machine yet.",
        ),
        (
            "the inference server can't pull its container image: denied",
            "The cluster cannot download the trainer image yet.",
        ),
        (
            'the Ray head\'s init container "setup" runs out of memory',
            (
                "The trainer ran out of memory during startup. "
                "Use more GPUs or a shorter context."
            ),
        ),
        (
            "a trainer worker keeps crashing",
            "The trainer keeps crashing during startup.",
        ),
        (
            "a trainer worker can't start its container: no such file",
            "The cluster cannot start the trainer.",
        ),
        (
            "a trainer worker is missing a Secret or ConfigMap: secret x",
            "The trainer is missing required cluster configuration.",
        ),
        (
            "a trainer worker can't mount its volume: timeout",
            "The cluster cannot attach storage for the run.",
        ),
        (
            "the Ray head is downloading the trainer: 0.2 of 9.5 GB",
            "Downloading the trainer: 0.2 of 9.5 GB.",
        ),
        (
            "Kubernetes refused a pod: violates PodSecurity",
            "The cluster's security policy rejected the trainer pod.",
        ),
        (
            "the cluster's operator failed to install it and is retrying: helm",
            "The cluster could not create the training job yet; retrying.",
        ),
        ("an operator message of a later version", STARTING),
    ],
)
def test_runs_show_says_in_words_what_holds_a_starting_run(
    arena: FakeArena, message: str, shown: str
) -> None:
    lines = show(
        arena,
        phase="Starting",
        waitingReason="Starting",
        waitingMessage=message,
    )

    assert lines["status"] == f"Starting: {shown}"


def test_runs_show_keeps_the_message_of_a_named_wait_while_starting(
    arena: FakeArena,
) -> None:
    lines = show(
        arena,
        phase="Starting",
        waitingReason="WaitingForCapacity",
        waitingMessage="No h100 is free.",
    )

    assert lines["status"] == "Starting: No h100 is free."


def test_runs_show_says_the_machines_are_not_answering_while_starting(
    arena: FakeArena,
) -> None:
    message = "The machines for this job are not answering. Arena keeps trying."

    lines = show(
        arena,
        phase="Starting",
        waitingReason="Starting",
        waitingMessage=message,
    )

    assert lines["status"] == "Starting: No response from servers - retrying."


def test_runs_show_as_json_keeps_the_clusters_words(arena: FakeArena) -> None:
    message = "the Ray head's readiness probe is failing"
    arena.routes[("GET", RUN_ROUTE)] = {
        **RUN_DETAIL,
        "phase": "Starting",
        "waitingMessage": message,
    }

    result = arena.agent("runs", "show", RUN, json_output=True)

    assert json.loads(result.stdout)["waitingMessage"] == message


@pytest.mark.parametrize("phase", ["Failed", "Pending"])
def test_runs_show_status_is_the_phase_when_arena_gives_no_reason(
    arena: FakeArena, phase: str
) -> None:
    assert show(arena, phase=phase)["status"] == phase


@pytest.mark.parametrize("phase", ["Starting", "Pending"])
def test_runs_show_leaves_out_a_reason_that_repeats_the_phase(
    arena: FakeArena, phase: str
) -> None:
    assert show(arena, phase=phase, waitingReason=phase)["status"] == phase


@pytest.mark.parametrize(
    ("seconds", "left"),
    [
        (30, "1 minute"),
        (89, "1 minute"),
        (120, "2 minutes"),
        (5340, "89 minutes"),
        (5400, "1.5 hours"),
        (9000, "2.5 hours"),
    ],
)
def test_runs_show_says_how_long_is_left(
    arena: FakeArena, seconds: int, left: str
) -> None:
    progress = {**RUN_DETAIL["progress"], "secondsLeft": seconds}

    assert (
        show(arena, progress=progress)["progress"]
        == f"3 of 12 steps, about {left} left"
    )


def test_runs_show_names_the_step_alone_when_arena_has_no_total(
    arena: FakeArena,
) -> None:
    progress = {"step": 3, "steps": None, "elapsedSeconds": 800, "secondsLeft": None}

    assert show(arena, progress=progress)["progress"] == "step 3"


@pytest.mark.parametrize(
    ("changes", "cost"),
    [
        ({"costUsd": None, "refundUsd": None}, "~$49.98"),
        ({"costUsd": 0.0}, "~$49.98"),
        (
            {"costUsd": 22.53, "refundUsd": 5.0},
            "$22.53 of ~$49.98, $5.00 refunded",
        ),
        (
            {"costUsd": 0.0, "refundUsd": 27.53},
            "~$49.98, $27.53 refunded",
        ),
        (
            {"costUsd": None, "refundUsd": 27.53},
            "~$49.98, $27.53 refunded",
        ),
        (
            {"costUsd": 1111.63, "estimateUsd": 1333.88},
            "$1,111.63 of ~$1,333.88",
        ),
    ],
    ids=[
        "not billed",
        "billed nothing yet",
        "refunded",
        "all refunded",
        "all refunded, no cost",
        "thousands",
    ],
)
def test_runs_show_cost_is_what_was_billed_of_the_estimate(
    arena: FakeArena, changes: dict[str, Any], cost: str
) -> None:
    assert show(arena, **changes)["cost"] == cost


def test_runs_show_names_the_compute_alone_without_a_quote(arena: FakeArena) -> None:
    assert show(arena, quote=None)["compute"] == "hosted"


def test_runs_show_names_an_unlabelled_model_version_by_its_id(
    arena: FakeArena,
) -> None:
    result = {
        "modelVersionId": MODEL_VERSION,
        "label": None,
        "step": 2,
        "afterRunEval": None,
    }

    assert (
        show(arena, result=result)["model version"] == f"{MODEL_VERSION}, from step 2"
    )


def test_runs_show_says_when_its_model_version_was_deleted(arena: FakeArena) -> None:
    result = {"modelVersionId": None, "label": None, "step": 2, "afterRunEval": None}

    assert show(arena, result=result)["model version"] == "deleted, from step 2"


@pytest.mark.parametrize(
    ("phase", "message", "shown"),
    [
        ("Running", None, "Running"),
        (
            "Running",
            "runs in suite run 01JABCDEFGHJKMNPQRSTVWXYZ0's job",
            "Running",
        ),
        ("Running", "Waiting for machines.", "Running: Waiting for machines."),
        ("Pending", "Waiting for machines.", "Pending: Waiting for machines."),
        ("Failed", "The judge refused.", "Failed: The judge refused."),
        ("Skipped", "The agent has no suite.", "Skipped: The agent has no suite."),
    ],
)
def test_runs_show_eval_is_its_phase_and_why(
    arena: FakeArena, phase: str, message: str | None, shown: str
) -> None:
    after = {
        "evalRunId": None if phase == "Skipped" else EVAL_RUN,
        "heldOut": None,
        "phase": phase,
        "message": message,
        "result": None,
    }

    assert show(arena, afterRunEval=after)["eval"] == shown


def test_runs_show_eval_says_its_score_has_no_answer_key(arena: FakeArena) -> None:
    after = {
        "evalRunId": EVAL_RUN,
        "heldOut": None,
        "noAnswerKey": True,
        "phase": "Succeeded",
        "message": None,
        "result": EVAL_RESULT,
    }

    assert show(arena, afterRunEval=after)["eval"] == (
        "Succeeded: 0.82 (0.79 to 0.85). "
        "No answer key: the judge's opinion, not accuracy"
    )


@pytest.mark.parametrize("phase", ["Pending", "Running", "Succeeded"])
def test_runs_show_names_the_eval_run_that_eval_runs_stop_takes(
    arena: FakeArena, phase: str
) -> None:
    # Newest first: a later training run's eval run reuses the same eval.
    holding_the_eval = [
        {
            **SUITE_RUN_VIEW,
            "id": "01JY0000000000000000000002",
            "trainingRunId": "01JR0000000000000000000002",
        },
        {**SUITE_RUN_VIEW, "trigger": "after_run", "trainingRunId": RUN},
    ]
    arena.routes[("GET", SUITE_RUNS)] = lambda query: (
        200,
        holding_the_eval
        if query == {"evalRunId": EVAL_RUN, "trigger": "after_run"}
        else [],
    )
    after = {
        "evalRunId": EVAL_RUN,
        "heldOut": None,
        "phase": phase,
        "message": None,
        "result": None,
    }

    assert show(arena, afterRunEval=after)["eval run"] == SUITE_RUN


def test_a_runs_warnings_go_to_stderr(arena: FakeArena) -> None:
    warning = "95% of the latest answers were cut off."
    arena.routes[("GET", RUN_ROUTE)] = {**RUN_DETAIL, "warnings": [warning]}

    result = arena.agent("runs", "show", RUN)

    assert result.exit_code == 0, result.output
    assert warning in " ".join(result.stderr.split())
    assert "cut off" not in result.stdout


# runs metrics


def metric(
    series: str, category: str | None, points: dict[int, float | None]
) -> dict[str, Any]:
    """A RunMetricView of ``series`` with a value at each step of ``points``."""
    return {
        "name": series.split("/")[0],
        "series": series,
        "displayName": None,
        "category": category,
        "points": [
            {
                "step": step,
                "value": value,
                "recordedAt": CREATED_AT,
                "elapsedSeconds": 60 * step,
                "attempt": 0,
            }
            for step, value in points.items()
        ],
    }


GPU = metric("gpu_memory", "resource", {1: 71.25, 2: 80.5})
RATE = metric("learning_rate", "hyperparam", {1: 0.0001, 2: 0.0001})
REWARD = metric("reward", "training", {1: 0.25, 2: None, 3: 0.75})
LOSS_A = metric("loss/agent_0", "training", {1: 1.84213, 2: 0.0067714})
LOSS_B = metric("loss/agent_1", "training", {2: 0.5, 4: 0.25})


def metrics(arena: FakeArena, *args: str) -> list[str]:
    return printed(arena, "agent", "runs", "metrics", RUN, *args, *ON_AGENT)


def test_runs_metrics_prints_a_row_per_series_training_first_then_machines(
    arena: FakeArena,
) -> None:
    arena.routes[("GET", METRICS)] = [GPU, RATE, REWARD, LOSS_A]

    assert metrics(arena) == [
        "Metric\tSteps\tFirst\tLast\tLowest\tHighest",
        "reward\t2\t0.25\t0.75\t0.25\t0.75",
        "loss/agent_0\t2\t1.842\t0.006771\t0.006771\t1.842",
        "learning_rate\t2\t0.0001\t0.0001\t0.0001\t0.0001",
        "gpu_memory\t2\t71.25\t80.5\t71.25\t80.5",
    ]


def test_a_metric_without_a_category_comes_after_training_before_machines(
    arena: FakeArena,
) -> None:
    unnamed = metric("custom", None, {1: 0.5})
    arena.routes[("GET", METRICS)] = [GPU, unnamed, REWARD]

    assert [line.split("\t")[0] for line in metrics(arena)[1:]] == [
        "reward",
        "custom",
        "gpu_memory",
    ]


@pytest.mark.parametrize(
    ("value", "shown"),
    [
        (0.0067714, "0.006771"),
        (1.84213, "1.842"),
        (123.456, "123.5"),
        (-1.23456, "-1.235"),
        (1000.0, "1,000"),
        (12400.4, "12,400"),
        (-12400.4, "-12,400"),
        (0.0, "0"),
        (3.0, "3"),
    ],
)
def test_a_metrics_value_has_at_most_four_digits_and_is_whole_from_a_thousand(
    arena: FakeArena, value: float, shown: str
) -> None:
    arena.routes[("GET", METRICS)] = [metric("loss", "training", {1: value})]

    assert metrics(arena)[1] == "\t".join(["loss", "1", *[shown] * 4])


def test_a_metric_with_no_values_has_blank_figures(arena: FakeArena) -> None:
    arena.routes[("GET", METRICS)] = [metric("loss", "training", {1: None})]

    assert metrics(arena)[1] == "loss\t0\t\t\t\t"


def test_a_named_metric_prints_its_value_at_each_step(arena: FakeArena) -> None:
    arena.routes[("GET", METRICS)] = [GPU, REWARD]

    assert metrics(arena, "--metric", "reward") == [
        "Step\treward",
        "1\t0.25",
        "2\t",
        "3\t0.75",
    ]


def test_a_metrics_name_takes_all_of_its_series_and_every_step_one_of_them_has(
    arena: FakeArena,
) -> None:
    arena.routes[("GET", METRICS)] = [REWARD, LOSS_A, LOSS_B]

    assert metrics(arena, "--metric", "loss") == [
        "Step\tloss/agent_0\tloss/agent_1",
        "1\t1.842\t",
        "2\t0.006771\t0.5",
        "4\t\t0.25",
    ]


def test_metric_is_repeatable_and_takes_one_series_of_a_name(arena: FakeArena) -> None:
    arena.routes[("GET", METRICS)] = [REWARD, LOSS_A, LOSS_B]

    lines = metrics(arena, "--metric", "reward", "--metric", "loss/agent_1")

    assert lines[0] == "Step\treward\tloss/agent_1"


def test_named_metrics_print_in_the_order_named(arena: FakeArena) -> None:
    arena.routes[("GET", METRICS)] = [REWARD, LOSS_A, LOSS_B]

    lines = metrics(arena, "--metric", "loss/agent_1", "--metric", "reward")

    assert lines == [
        "Step\tloss/agent_1\treward",
        "1\t\t0.25",
        "2\t0.5\t",
        "3\t\t0.75",
        "4\t0.25\t",
    ]


def test_a_metric_the_run_does_not_report_exits_2_and_is_named(
    arena: FakeArena,
) -> None:
    arena.routes[("GET", METRICS)] = [REWARD]

    result = arena.agent(
        "runs", "metrics", RUN, "--metric", "reward", "--metric", "entropy"
    )

    assert result.exit_code == 2, result.output
    assert "entropy" in result.stderr
    assert "No such option" not in result.stderr
    assert result.stdout == ""


def test_a_named_metric_of_a_run_with_no_finished_step_prints_no_results(
    arena: FakeArena,
) -> None:
    """AF14.1310: Arena reports no metric at all until a step finishes."""
    arena.routes[("GET", METRICS)] = []

    assert metrics(arena, "--metric", "loss") == ["No results."]


def test_named_metrics_as_json_keep_only_their_series(arena: FakeArena) -> None:
    arena.routes[("GET", METRICS)] = [REWARD, LOSS_A, LOSS_B]

    result = arena.agent("runs", "metrics", RUN, "--metric", "loss", json_output=True)

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == [LOSS_A, LOSS_B]


# runs logs


def logs(arena: FakeArena, text: str, truncated: bool = False) -> Any:
    """``runs logs`` of a run whose log is ``text``."""
    arena.routes[("GET", LOGS)] = {"logs": text, "truncated": truncated}
    result = arena.agent("runs", "logs", RUN)
    assert result.exit_code == 0, result.output
    return result


def test_runs_logs_prints_the_log_line_by_line(arena: FakeArena) -> None:
    result = logs(arena, "step 1\tloss 0.9\n\n  Error: out of memory")

    assert result.stdout.splitlines() == [
        "step 1\tloss 0.9",
        "",
        "  Error: out of memory",
    ]
    assert "Log output is truncated" not in result.stderr


@pytest.mark.parametrize("output", ["compact", "table"])
def test_a_long_log_line_is_not_wrapped(arena: FakeArena, output: str) -> None:
    line = " ".join(f"word{n}" for n in range(60))
    arena.routes[("GET", LOGS)] = {"logs": line, "truncated": False}

    result = arena.cli("--output", output, "agent", "runs", "logs", RUN, *ON_AGENT)

    assert result.stdout.splitlines() == [line]


def test_runs_logs_drops_colours_and_escapes_other_control_characters(
    arena: FakeArena,
) -> None:
    result = logs(arena, "\x1b[1;31mred\x1b[0m\nclear \x1b[2J bell \x07")

    assert result.stdout.splitlines() == ["red", r"clear \x1b[2J bell \x07"]


def test_a_carriage_return_in_a_log_is_a_line_break(arena: FakeArena) -> None:
    result = logs(arena, "10%\r100%\r\ndone")

    assert result.stdout.splitlines() == ["10%", "100%", "done"]


def test_runs_logs_says_on_stderr_when_only_the_end_is_shown(arena: FakeArena) -> None:
    result = logs(arena, "step 9", truncated=True)

    assert result.stdout.splitlines() == ["step 9"]
    assert (
        "Log output is truncated; showing only the latest lines."
        in result.stderr.splitlines()
    )


def test_runs_logs_says_on_stderr_when_there_is_no_log_yet(arena: FakeArena) -> None:
    result = logs(arena, "")

    assert result.stdout == ""
    assert "No logs yet." in result.stderr.splitlines()


# runs checkpoints list


def test_checkpoints_list_prints_the_list_alone(arena: FakeArena) -> None:
    earlier = {
        **CHECKPOINT_VIEW,
        "id": "01JC0000000000000000000001",
        "step": 1,
        "isBest": False,
        "isLast": False,
        "evalLoss": None,
        "modelVersionId": None,
    }
    arena.routes[("GET", RUN_ROUTE)] = {
        **RUN_DETAIL,
        "bestEvalLoss": 0.4,
        "checkpoints": [CHECKPOINT_VIEW, earlier],
    }

    assert printed(arena, "agent", "runs", "checkpoints", "list", RUN, *ON_AGENT) == [
        "Step\tEval loss\tBest\tLast\tModel version\tID",
        f"2\t0.4\tyes\tyes\t{MODEL_VERSION}\t{CHECKPOINT}",
        "1\t\t\t\t\t01JC0000000000000000000001",
    ]


# runs stop, archive, rename and resume


@pytest.mark.parametrize("phase", ["Starting", "Running", "Stopping", "Finishing"])
def test_stopping_a_run_says_an_eval_follows_and_how_to_stop_it(
    arena: FakeArena, phase: str
) -> None:
    arena.routes[("POST", f"{RUN_ROUTE}/stop")] = {**RUN_VIEW, "phase": phase}
    show_run = f"arena agent runs show {RUN} --agent {AGENT}"
    stop_eval = f"arena agent eval-runs stop EVAL_RUN_ID --agent {AGENT}"

    said = " ".join(printed(arena, "agent", "runs", "stop", RUN, *ON_AGENT))

    assert said.startswith("Stopping support-cispo. ")
    assert (
        "Arena then evaluates its best checkpoint and charges you for the eval, "
        "unless it skips the eval, as when there is no checkpoint or the run was "
        "started with --eval none."
    ) in said
    assert (
        f"To stop the eval, run '{show_run}' for its eval run ID once it starts, "
        f"then '{stop_eval}'."
    ) in said


@pytest.mark.parametrize("phase", ["Starting", "Running", "Stopping", "Finishing"])
def test_stopping_a_run_says_how_to_skip_an_eval_that_has_not_started(
    arena: FakeArena, phase: str
) -> None:
    arena.routes[("POST", f"{RUN_ROUTE}/stop")] = {**RUN_VIEW, "phase": phase}

    said = " ".join(printed(arena, "agent", "runs", "stop", RUN, *ON_AGENT))

    commands = re.findall(rf"arena agent runs stop {RUN}[^'.]*", said)
    assert [sorted(command.split()) for command in commands] == [
        sorted(f"arena agent runs stop {RUN} --no-eval --agent {AGENT}".split())
    ]
    ((_, _, body),) = arena.writes()
    assert body in (None, {}, {"noEval": False})


@pytest.mark.parametrize("phase", ["Running", "Finishing"])
def test_stopping_a_run_that_gets_no_eval_prints_no_eval_advice(
    arena: FakeArena, phase: str
) -> None:
    reply = {**RUN_VIEW, "phase": phase, "noEval": True}
    arena.routes[("POST", f"{RUN_ROUTE}/stop")] = reply

    said = "\n".join(printed(arena, "agent", "runs", "stop", RUN, *ON_AGENT))

    assert said.startswith("Stopping support-cispo.")
    for advice in ("evaluates", "charges", "eval-runs stop", "--no-eval"):
        assert advice not in said


def test_stopping_with_no_eval_asks_arena_for_no_eval(arena: FakeArena) -> None:
    arena.routes[("POST", f"{RUN_ROUTE}/stop")] = {**RUN_VIEW, "noEval": True}

    printed(arena, "agent", "runs", "stop", RUN, "--no-eval", *ON_AGENT)

    assert arena.writes() == [("POST", f"{RUN_ROUTE}/stop", {"noEval": True})]


@pytest.mark.parametrize(
    "phase",
    ["Pending", "Allocating", "Starting", "Running", "Stopping", "Finishing"],
)
def test_stopping_with_no_eval_says_no_eval_will_follow(
    arena: FakeArena, phase: str
) -> None:
    reply = {**RUN_VIEW, "phase": phase, "noEval": True}
    arena.routes[("POST", f"{RUN_ROUTE}/stop")] = reply

    said = "\n".join(
        printed(arena, "agent", "runs", "stop", RUN, "--no-eval", *ON_AGENT)
    )

    assert said.startswith("Stopping support-cispo.")
    assert "no eval will follow" in said.lower()
    for advice in ("evaluates", "charges", "eval-runs stop"):
        assert advice not in said


def test_stopping_with_no_eval_as_json_is_arenas_reply(arena: FakeArena) -> None:
    reply = {**RUN_VIEW, "stopRequested": True, "noEval": True}
    arena.routes[("POST", f"{RUN_ROUTE}/stop")] = reply

    result = arena.agent("runs", "stop", RUN, "--no-eval", json_output=True)

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == reply
    assert result.stderr == ""


# An Arena from before --no-eval answers without noEval, or never turns it on.
OLDER_ARENAS_RUN = {key: value for key, value in RUN_VIEW.items() if key != "noEval"}


@pytest.mark.parametrize("json_output", [False, True], ids=["text", "json"])
@pytest.mark.parametrize(
    "reply",
    [OLDER_ARENAS_RUN, {**RUN_VIEW, "noEval": False}],
    ids=["no-noEval", "noEval-false"],
)
@pytest.mark.parametrize("phase", ["Pending", "Running", "Finishing"])
def test_no_eval_that_arena_did_not_take_warns_that_the_eval_runs_and_fails(
    arena: FakeArena, phase: str, reply: dict[str, Any], json_output: bool
) -> None:
    arena.routes[("POST", f"{RUN_ROUTE}/stop")] = {**reply, "phase": phase}

    result = arena.agent("runs", "stop", RUN, "--no-eval", json_output=json_output)

    assert arena.paths() == [("POST", f"{RUN_ROUTE}/stop")]
    assert result.exit_code != 0
    assert "still run" in result.stderr
    assert "eval-runs stop" in result.stderr
    assert "no eval will follow" not in result.stdout.lower()


@pytest.mark.parametrize(
    "reply", [RUN_VIEW, OLDER_ARENAS_RUN], ids=["noEval-false", "no-noEval"]
)
@pytest.mark.parametrize("phase", ["Stopped", "Failed"])
def test_no_eval_on_an_ended_run_cancels_the_resume_and_says_it_changed_nothing(
    arena: FakeArena, phase: str, reply: dict[str, Any]
) -> None:
    arena.routes[("POST", f"{RUN_ROUTE}/stop")] = {**reply, "phase": phase}

    lines = printed(arena, "agent", "runs", "stop", RUN, "--no-eval", *ON_AGENT)

    assert "Canceled pending resume for support-cispo." in lines
    assert any("--no-eval" in line and "changed nothing" in line for line in lines)


@pytest.mark.parametrize("phase", ["Running", "Stopping"])
def test_runs_show_says_a_run_that_gets_no_eval_has_eval_none(
    arena: FakeArena, phase: str
) -> None:
    shown = show(arena, phase=phase, noEval=True, afterRunEval=None)

    assert {label.lower(): value for label, value in shown.items()}.get(
        "eval"
    ) == "none"


@pytest.mark.parametrize("phase", ["Pending", "Admitted", "Allocating"])
def test_stopping_a_run_with_no_machines_yet_names_no_eval(
    arena: FakeArena, phase: str
) -> None:
    arena.routes[("POST", f"{RUN_ROUTE}/stop")] = {**RUN_VIEW, "phase": phase}

    assert printed(arena, "agent", "runs", "stop", RUN, *ON_AGENT) == [
        "Stopping support-cispo."
    ]


@pytest.mark.parametrize("phase", ["Succeeded", "Stopped", "Failed"])
def test_stopping_an_ended_run_says_its_resume_is_withdrawn(
    arena: FakeArena, phase: str
) -> None:
    arena.routes[("POST", f"{RUN_ROUTE}/stop")] = {**RUN_VIEW, "phase": phase}

    assert printed(arena, "agent", "runs", "stop", RUN, *ON_AGENT) == [
        "Canceled pending resume for support-cispo."
    ]


@pytest.mark.parametrize(
    ("args", "said"),
    [
        (("archive", RUN, "--yes"), "Archived support-cispo."),
        (("rename", RUN, "baseline v2"), "Renamed to baseline v2."),
    ],
    ids=["archive", "rename"],
)
def test_archive_and_rename_print_one_line(
    arena: FakeArena, args: tuple[str, ...], said: str
) -> None:
    assert printed(arena, "agent", "runs", *args, *ON_AGENT) == [said]


def test_what_a_resume_deletes_goes_to_stderr_and_the_resume_to_stdout(
    arena: FakeArena,
) -> None:
    replies = [
        (
            409,
            {
                "error": "resume_not_confirmed",
                "description": "Resuming from step 2 deletes 1 later checkpoint.",
                "fromCheckpoint": {"id": CHECKPOINT, "step": 2},
                "deletedCheckpoints": [
                    {
                        "id": "01JC0000000000000000000003",
                        "step": 3,
                        "archived": False,
                    }
                ],
                "deletedSteps": [3],
                "estimateUsd": 41.2,
            },
        ),
        (
            200,
            RESUMED,
        ),
    ]
    arena.routes[("POST", f"{RUN_ROUTE}/resume")] = lambda _query: replies.pop(0)

    result = arena.agent("runs", "resume", RUN, "--checkpoint", CHECKPOINT, "--yes")

    assert result.exit_code == 0, result.output
    assert result.stdout.splitlines() == [
        "Resuming support-cispo from step 2 (attempt 1).",
        f"Open: {arena.open_url(AGENT, 'run', RUN)}",
    ]
    assert "Will delete checkpoint at step 3." in result.stderr
    assert "Estimated run cost: $41.20." in result.stderr


def test_checkpoints_delete_says_what_it_deleted(arena: FakeArena) -> None:
    arena.routes[("DELETE", f"{RUN_ROUTE}/checkpoints/{CHECKPOINT}")] = 204

    lines = printed(
        *(arena, "agent", "runs", "checkpoints", "delete", RUN, CHECKPOINT),
        *("--yes", *ON_AGENT),
    )

    assert lines == [f"Deleted {CHECKPOINT}."]


# The server a link goes to (docs/design/af14-1100-cli-web-links.md, "In the CLI" and "Failure spec")

NOWHERE = "http://127.0.0.1:9"


@pytest.mark.parametrize(
    ("option", "variable", "stored"),
    [
        ("{arena}", NOWHERE, NOWHERE),
        (None, "{arena}", NOWHERE),
        (None, None, "{arena}"),
        ("{arena}/", None, None),
        (None, "{arena}/", None),
    ],
    ids=[
        "--base-url",
        "ARENA_BASE_URL",
        "the stored key's",
        "--base-url with a slash",
        "ARENA_BASE_URL with a slash",
    ],
)
def test_a_link_goes_to_the_server_the_command_talked_to(
    arena: FakeArena, option: str | None, variable: str | None, stored: str | None
) -> None:
    def address(of: str | None) -> str | None:
        return of and of.format(arena=arena.url)

    if stored:
        store_key({"token": "cli-key", "id": "k1"}, address(stored))
    root = ("--base-url", address(option)) if option else ()

    result = arena.cli(
        *(*root, "agent", "runs", "show", RUN, *ON_AGENT),
        api_key=None if variable is None and stored else "cli-key",
        env={"ARENA_BASE_URL": address(variable)},
    )

    assert result.exit_code == 0, result.output
    assert (
        result.stdout.splitlines()[-1] == f"open: {arena.open_url(AGENT, 'run', RUN)}"
    )


def test_a_link_keeps_the_path_of_the_servers_address(arena: FakeArena) -> None:
    arena.routes[("GET", f"/arena/api/{RUN_ROUTE}")] = RUN_DETAIL
    address = f"{arena.url}/arena"

    result = arena.cli(
        "agent", "runs", "show", RUN, *ON_AGENT, env={"ARENA_BASE_URL": address}
    )

    assert result.exit_code == 0, result.output
    assert result.stdout.splitlines()[-1] == f"open: {address}/open/{AGENT}/run/{RUN}"


def test_a_link_takes_no_request_of_its_own(arena: FakeArena) -> None:
    lines = printed(arena, "agent", "runs", "show", RUN, *ON_AGENT)

    assert lines[-1] == f"open: {arena.open_url(AGENT, 'run', RUN)}"
    assert arena.paths() == [("GET", RUN_ROUTE)]


# --json


@pytest.mark.parametrize(
    ("args", "route", "reply"),
    [
        (("list",), ("GET", RUNS), page(RUN_VIEW)),
        (("show", RUN), ("GET", RUN_ROUTE), {**RUN_DETAIL, "warnings": ["Noisy."]}),
        (("metrics", RUN), ("GET", METRICS), [GPU, REWARD]),
        (("logs", RUN), ("GET", LOGS), {"logs": "\x1b[31mred", "truncated": True}),
        (("stop", RUN), ("POST", f"{RUN_ROUTE}/stop"), RUN_VIEW),
        (("archive", RUN, "--yes"), ("POST", f"{RUN_ROUTE}/archive"), RUN_VIEW),
        (("rename", RUN, "b"), ("PATCH", RUN_ROUTE), RUN_VIEW),
        (
            ("resume", RUN, "--checkpoint", CHECKPOINT, "--yes"),
            ("POST", f"{RUN_ROUTE}/resume"),
            RESUMED,
        ),
    ],
    ids=lambda value: value[0] if isinstance(value, tuple) else "",
)
def test_json_is_arenas_reply_from_one_request(
    arena: FakeArena, args: tuple[str, ...], route: tuple[str, str], reply: Any
) -> None:
    arena.routes[route] = reply

    result = arena.agent("runs", *args, json_output=True)

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == reply
    assert result.stderr == ""
    assert arena.paths() == [route]


def test_train_quote_as_json_is_arenas_replies_with_every_class(
    arena: FakeArena, manifest: str
) -> None:
    computes = [compute("hosted", L40S, TOO_SMALL)]
    arena.routes[("POST", "compute/fit")] = computes

    result = arena.agent("train", "-f", manifest, "--quote", json_output=True)

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == {
        "validation": {"ok": True, "errors": []},
        "quote": RUN_QUOTE,
        "fit": computes,
    }


# The quote's harness (docs/design/af14-1050b-harness-output.md, promise 1)

PLAYED = {"harness": "codex@0.98.0", "harnessConfig": "codex:v2"}
HARNESS_LINE = "  harness codex@0.98.0, config codex:v2"
QUOTE_LINES_WITH_HARNESS = [*QUOTE_LINES[:2], HARNESS_LINE, *QUOTE_LINES[2:]]


def quote_lines(arena: FakeArena, manifest: str, **changes: Any) -> list[str]:
    """What ``train --quote`` prints from its ``Quote:`` line on, once the quote has ``changes``."""
    arena.routes[("POST", f"{RUNS}/quote")] = {**RUN_QUOTE, **changes}
    lines = printed(arena, "agent", "train", "-f", manifest, "--quote", *ON_AGENT)
    [start] = [n for n, line in enumerate(lines) if line.startswith("Quote: ")]
    return lines[start:]


def test_train_quote_names_the_harness_and_its_config_after_the_context(
    arena: FakeArena, manifest: str
) -> None:
    assert quote_lines(arena, manifest, **PLAYED) == QUOTE_LINES_WITH_HARNESS


def test_train_quote_names_the_harness_after_the_price_when_there_is_no_context(
    arena: FakeArena, manifest: str
) -> None:
    lines = quote_lines(arena, manifest, contextLength=None, **PLAYED)

    assert lines == [QUOTE_LINES[0], HARNESS_LINE, *QUOTE_LINES[2:]]


def test_train_quote_names_a_harness_with_no_config_alone(
    arena: FakeArena, manifest: str
) -> None:
    lines = quote_lines(arena, manifest, harness="codex@0.98.0")

    assert lines == [*QUOTE_LINES[:2], "  harness codex@0.98.0", *QUOTE_LINES[2:]]


def test_train_quote_has_no_harness_line_when_no_harness_plays(
    arena: FakeArena, manifest: str
) -> None:
    assert quote_lines(arena, manifest) == QUOTE_LINES


def test_train_names_the_harness_in_the_quote_it_prints_before_it_starts(
    arena: FakeArena, manifest: str
) -> None:
    arena.routes[("POST", f"{RUNS}/quote")] = {**RUN_QUOTE, **PLAYED}

    lines = printed(arena, "agent", "train", "-f", manifest, "--yes", *ON_AGENT)

    assert lines[: len(QUOTE_LINES_WITH_HARNESS)] == QUOTE_LINES_WITH_HARNESS


def test_train_as_json_names_the_harness_on_stderr_with_the_rest_of_the_quote(
    arena: FakeArena, manifest: str
) -> None:
    arena.routes[("POST", f"{RUNS}/quote")] = {**RUN_QUOTE, **PLAYED}

    result = arena.agent("train", "-f", manifest, "--yes", json_output=True)

    assert result.exit_code == 0, result.output
    assert result.stderr.splitlines() == QUOTE_LINES_WITH_HARNESS
    assert json.loads(result.stdout) == {**RUN_DETAIL, "orgFirstTrainingRun": False}


def test_train_quote_as_json_keeps_arenas_harness_fields(
    arena: FakeArena, manifest: str
) -> None:
    reply = {**RUN_QUOTE, **PLAYED}
    arena.routes[("POST", f"{RUNS}/quote")] = reply

    result = arena.agent("train", "-f", manifest, "--quote", json_output=True)

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["quote"] == reply


# AF14.1390: a run that measures no eval loss


def test_checkpoints_without_an_eval_loss_have_no_column_for_it(
    arena: FakeArena,
) -> None:
    unmeasured = {**CHECKPOINT_VIEW, "evalLoss": None}
    arena.routes[("GET", RUN_ROUTE)] = {**RUN_DETAIL, "checkpoints": [unmeasured]}

    [header, _] = printed(arena, "agent", "runs", "checkpoints", "list", RUN, *ON_AGENT)

    assert header.split("\t") == ["Step", "Best", "Last", "Model version", "ID"]
