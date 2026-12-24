# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""Control characters and failed requests in the training, eval, model version and deployment commands (docs/design/af14-760-cli-output.md, "MR 3 in detail", Control characters and Failure spec)."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from agilerl.manifest_flags import bundled_schema
from tests.arena_views import (
    AGENT,
    AGENT_DETAIL,
    CHANGE_VIEW,
    CHECKPOINT,
    COMPARED_VERSION,
    DEPLOYED_VIEW,
    DEPLOYMENT,
    ESCAPED,
    EVAL_QUOTE,
    EVAL_QUOTE_GPU,
    EVAL_QUOTE_LINE,
    EVAL_RESULT,
    EVAL_RUN,
    EVAL_RUN_VIEW,
    MODEL_VERSION,
    RAW,
    REVISION_VIEW,
    RUN,
    RUN_DETAIL,
    RUN_QUOTE,
    RUN_QUOTE_EVAL,
    RUN_VIEW,
    SCORED_MODEL,
    SUITE_EVAL,
    SUITE_RUN,
    SUITE_RUN_VIEW,
    VERSION_ITEM,
    VERSION_VIEW,
)
from tests.test_cli_account_output import FAULTS, Fault
from tests.test_cli_command_cleanup import CLUSTER, ROOT, FakeArena, page, serve
from tests.test_cli_eval_output import RESOLVED_SUITE
from tests.test_cli_run_output import L40S, TOO_SMALL, compute, metric

RUNS = f"{ROOT}/training-runs"
RUN_ROUTE = f"{RUNS}/{RUN}"
SUITE_RUNS = f"{ROOT}/eval-suite-runs"
SUITE_RUN_ROUTE = f"{SUITE_RUNS}/{SUITE_RUN}"
EVAL_RUN_ROUTE = f"{ROOT}/eval-runs/{EVAL_RUN}"
VERSIONS = f"{ROOT}/model-versions"
VERSION_ROUTE = f"{VERSIONS}/{MODEL_VERSION}"
DEPLOYMENTS = f"{ROOT}/deployments"
CURRENT = f"{DEPLOYMENTS}/current"
SHOW_ROUTE = f"{DEPLOYMENTS}/{DEPLOYMENT}"
CHECKPOINT_ROUTE = f"{RUN_ROUTE}/checkpoints/{CHECKPOINT}"
REGISTRY = f"{ROOT}/checkpoints/{CHECKPOINT}/registry"
RESOLVED = f"{ROOT}/eval-suites/release/resolved"
# Stands for the path of a manifest file.
MANIFEST = "MANIFEST"
TRAIN = ("train", "-f", MANIFEST)
EVAL = ("eval", "--version", MODEL_VERSION)
SHOW_EVAL = ("eval-runs", "show", SUITE_RUN, "--eval", "triage-gold")
DEPLOY = ("deploy", "--version", MODEL_VERSION, "--yes")


@pytest.fixture
def arena() -> Iterator[FakeArena]:
    fake = FakeArena()
    fake.routes |= {
        ("GET", "schemas/training"): bundled_schema("training"),
        ("POST", f"{RUNS}/validate"): {"ok": True, "errors": []},
        ("POST", "compute/fit"): [compute("hosted", L40S)],
        ("POST", f"{RUNS}/quote"): RUN_QUOTE,
        ("POST", RUNS): {**RUN_DETAIL, "orgFirstTrainingRun": False},
        ("GET", RUN_ROUTE): RUN_DETAIL,
        ("POST", f"{SUITE_RUNS}/quote"): EVAL_QUOTE,
        ("POST", SUITE_RUNS): SUITE_RUN_VIEW,
        ("GET", SUITE_RUN_ROUTE): SUITE_RUN_VIEW,
        ("GET", EVAL_RUN_ROUTE): EVAL_RUN_VIEW,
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


def filled(args: tuple[str, ...], manifest: str) -> list[str]:
    """``args`` with the manifest's path in place of ``MANIFEST``."""
    return [manifest if arg == MANIFEST else arg for arg in args]


# Control characters

RAW_SKIP = {"reason": "DatasetMissing", "message": RAW}
RAW_QUOTE_EVAL = {
    **RUN_QUOTE_EVAL,
    "skipped": [{"eval": "faq", "reason": "NotServed", "message": RAW}],
}


@pytest.mark.parametrize("output", ["compact", "table"])
@pytest.mark.parametrize(
    ("args", "route", "reply"),
    [
        pytest.param(
            (*TRAIN, "--yes"),
            ("POST", RUNS),
            {**RUN_DETAIL, "orgFirstTrainingRun": False, "name": RAW},
            id="train",
        ),
        pytest.param(
            (*TRAIN, "--quote"),
            ("POST", f"{RUNS}/quote"),
            {**RUN_QUOTE, "eval": RAW_QUOTE_EVAL},
            id="the quote",
        ),
        pytest.param(
            (*TRAIN, "--quote"),
            ("POST", "compute/fit"),
            [
                compute(
                    "hosted",
                    {**TOO_SMALL, "fit": {**TOO_SMALL["fit"], "reason": RAW}},
                )
            ],
            id="why no class fits",
        ),
        pytest.param(
            ("runs", "list"),
            ("GET", RUNS),
            page({**RUN_VIEW, "name": RAW}),
            id="runs list",
        ),
        pytest.param(
            ("runs", "show", RUN),
            ("GET", RUN_ROUTE),
            {**RUN_DETAIL, "phase": "Failed", "failureReason": RAW},
            id="runs show",
        ),
        pytest.param(
            ("runs", "metrics", RUN),
            ("GET", f"{RUN_ROUTE}/metrics"),
            [metric(RAW, "training", {1: 0.5})],
            id="runs metrics",
        ),
        pytest.param(
            ("runs", "metrics", RUN, "--metric", "loss"),
            ("GET", f"{RUN_ROUTE}/metrics"),
            [metric(f"loss/{RAW}", "training", {1: 0.5})],
            id="a named metric",
        ),
        pytest.param(
            ("runs", "stop", RUN),
            ("POST", f"{RUN_ROUTE}/stop"),
            {**RUN_VIEW, "name": RAW},
            id="runs stop",
        ),
        pytest.param(
            ("runs", "archive", RUN, "--yes"),
            ("POST", f"{RUN_ROUTE}/archive"),
            {**RUN_VIEW, "name": RAW},
            id="runs archive",
        ),
        pytest.param(
            ("runs", "rename", RUN, "b"),
            ("PATCH", RUN_ROUTE),
            {**RUN_VIEW, "name": RAW},
            id="runs rename",
        ),
        pytest.param(
            ("runs", "resume", RUN, "--checkpoint", CHECKPOINT, "--yes"),
            ("POST", f"{RUN_ROUTE}/resume"),
            {
                "run": {**RUN_VIEW, "name": RAW},
                "attempt": 1,
                "fromCheckpoint": {"id": CHECKPOINT, "step": 2},
                "deletedSteps": [],
                "changed": True,
            },
            id="runs resume",
        ),
        pytest.param(
            (*EVAL, "--quote"),
            ("POST", f"{SUITE_RUNS}/quote"),
            {**EVAL_QUOTE, "evals": [{**EVAL_QUOTE_LINE, "skipped": RAW_SKIP}]},
            id="eval --quote",
        ),
        pytest.param(
            ("eval-runs", "list"),
            ("GET", SUITE_RUNS),
            page({**SUITE_RUN_VIEW, "model": {**SCORED_MODEL, "displayName": RAW}}),
            id="eval-runs list",
        ),
        pytest.param(
            ("eval-runs", "show", SUITE_RUN),
            ("GET", SUITE_RUN_ROUTE),
            {
                **SUITE_RUN_VIEW,
                "evals": [
                    {**SUITE_EVAL, "phase": "Failed", "message": RAW, "result": None}
                ],
            },
            id="eval-runs show",
        ),
        pytest.param(
            SHOW_EVAL,
            ("GET", EVAL_RUN_ROUTE),
            {
                **EVAL_RUN_VIEW,
                "phase": "Failed",
                "message": RAW,
                "report": None,
                "result": None,
            },
            id="eval-runs show --eval",
        ),
        pytest.param(
            ("eval-suites", "resolve", "release"),
            ("GET", RESOLVED),
            {
                **RESOLVED_SUITE,
                "evals": [{**RESOLVED_SUITE["evals"][0], "name": RAW}],
            },
            id="eval-suites resolve",
        ),
        pytest.param(
            ("model-versions", "list"),
            ("GET", VERSIONS),
            page({**VERSION_ITEM, "displayName": RAW}),
            id="model-versions list",
        ),
        pytest.param(
            ("model-versions", "show", MODEL_VERSION),
            ("GET", VERSION_ROUTE),
            {**VERSION_VIEW, "displayName": RAW},
            id="model-versions show",
        ),
        pytest.param(
            ("model-versions", "add", "--checkpoint", CHECKPOINT),
            ("POST", REGISTRY),
            {**VERSION_VIEW, "displayName": RAW},
            id="model-versions add",
        ),
        pytest.param(
            ("model-versions", "compare", MODEL_VERSION),
            ("GET", f"{VERSIONS}/compare"),
            {
                "versions": [
                    {
                        **COMPARED_VERSION,
                        "version": {**VERSION_ITEM, "displayName": RAW},
                    }
                ]
            },
            id="model-versions compare",
        ),
        pytest.param(
            ("deployments", "list"),
            ("GET", DEPLOYMENTS),
            page({**REVISION_VIEW, "modelVersionLabel": RAW}),
            id="deployments list",
        ),
        pytest.param(
            ("deployments", "show", DEPLOYMENT),
            ("GET", SHOW_ROUTE),
            {
                **DEPLOYED_VIEW,
                "change": {**CHANGE_VIEW, "fromModelVersionLabel": RAW},
            },
            id="deployments show",
        ),
        pytest.param(
            DEPLOY,
            ("POST", DEPLOYMENTS),
            {**DEPLOYED_VIEW, "compute": RAW},
            id="deploy",
        ),
        pytest.param(
            (*TRAIN, "--quote"),
            ("POST", f"{RUNS}/quote"),
            {**RUN_QUOTE, "harness": RAW},
            id="a training quote's harness",
        ),
        pytest.param(
            (*TRAIN, "--quote"),
            ("POST", f"{RUNS}/quote"),
            {**RUN_QUOTE, "harness": "codex@0.98.0", "harnessConfig": RAW},
            id="a training quote's harness config",
        ),
    ],
)
def test_control_characters_in_a_reply_print_as_escapes(
    arena: FakeArena,
    manifest: str,
    args: tuple[str, ...],
    route: tuple[str, str],
    reply: Any,
    output: str,
) -> None:
    arena.routes[route] = reply

    result = arena.cli(
        "--output", output, "agent", *filled(args, manifest), "--agent", AGENT
    )

    assert result.exit_code == 0, result.output
    assert ESCAPED in result.stdout
    assert "\x07" not in result.stdout


@pytest.mark.parametrize(
    ("args", "route", "reply"),
    [
        pytest.param(
            (*TRAIN, "--quote"),
            ("POST", f"{RUNS}/validate"),
            {
                "ok": True,
                "errors": [],
                "warnings": [{"path": "training.batch_size", "message": RAW}],
            },
            id="a manifest's warning",
        ),
        pytest.param(
            (*TRAIN, "--quote"),
            ("POST", f"{RUNS}/validate"),
            {"ok": False, "errors": [{"path": "training", "message": RAW}]},
            id="a manifest's error",
        ),
        pytest.param(
            (*TRAIN, "--quote"),
            ("POST", f"{RUNS}/quote"),
            {**RUN_QUOTE, "warnings": [RAW]},
            id="a quote's warning",
        ),
        pytest.param(
            ("runs", "show", RUN),
            ("GET", RUN_ROUTE),
            {**RUN_DETAIL, "warnings": [RAW]},
            id="a run's warning",
        ),
        pytest.param(
            (*EVAL, "--yes"),
            ("POST", f"{SUITE_RUNS}/quote"),
            {**EVAL_QUOTE, "evals": [{**EVAL_QUOTE_LINE, "skipped": RAW_SKIP}]},
            id="a skipped eval",
        ),
        pytest.param(
            (*EVAL, "--quote"),
            ("POST", f"{SUITE_RUNS}/quote"),
            {**EVAL_QUOTE, "gpus": [{**EVAL_QUOTE_GPU, "reason": RAW}]},
            id="the machines' reason",
        ),
        pytest.param(
            SHOW_EVAL,
            ("GET", EVAL_RUN_ROUTE),
            {**EVAL_RUN_VIEW, "result": {**EVAL_RESULT, "warning": RAW}},
            id="an eval's warning",
        ),
        pytest.param(
            DEPLOY,
            ("POST", DEPLOYMENTS),
            {**DEPLOYED_VIEW, "warnings": [RAW]},
            id="a deploy's warning",
        ),
        pytest.param(
            (*EVAL, "--quote"),
            ("POST", f"{SUITE_RUNS}/quote"),
            {**EVAL_QUOTE, "harness": RAW},
            id="an eval quote's harness, --quote",
        ),
        pytest.param(
            (*EVAL, "--quote"),
            ("POST", f"{SUITE_RUNS}/quote"),
            {**EVAL_QUOTE, "harness": "codex@0.98.0", "harnessConfig": RAW},
            id="an eval quote's harness config, --quote",
        ),
        pytest.param(
            (*EVAL, "--quote"),
            ("POST", f"{SUITE_RUNS}/quote"),
            {**EVAL_QUOTE, "warnings": [RAW]},
            id="an eval quote's warning, --quote",
        ),
        pytest.param(
            (*EVAL, "--yes"),
            ("POST", f"{SUITE_RUNS}/quote"),
            {**EVAL_QUOTE, "harness": RAW},
            id="an eval quote's harness, --yes",
        ),
        pytest.param(
            (*EVAL, "--yes"),
            ("POST", f"{SUITE_RUNS}/quote"),
            {**EVAL_QUOTE, "harness": "codex@0.98.0", "harnessConfig": RAW},
            id="an eval quote's harness config, --yes",
        ),
        pytest.param(
            (*EVAL, "--yes"),
            ("POST", f"{SUITE_RUNS}/quote"),
            {**EVAL_QUOTE, "warnings": [RAW]},
            id="an eval quote's warning, --yes",
        ),
    ],
)
def test_control_characters_on_stderr_print_as_escapes(
    arena: FakeArena,
    manifest: str,
    args: tuple[str, ...],
    route: tuple[str, str],
    reply: Any,
) -> None:
    arena.routes[route] = reply

    result = arena.agent(*filled(args, manifest))

    assert ESCAPED in result.stderr
    assert "\x07" not in result.output


@pytest.mark.parametrize("key", ["currentUrl", "newUrl"])
def test_control_characters_in_a_changed_url_print_as_escapes(
    arena: FakeArena, key: str
) -> None:
    refusal = {
        "error": "UrlChangeNotConfirmed",
        "description": "This moves the agent.",
        "currentUrl": "https://old.test",
        "newUrl": "https://new.test",
        key: RAW,
    }
    answers = [(409, refusal), (202, DEPLOYED_VIEW)]
    arena.routes[("POST", DEPLOYMENTS)] = lambda _query: answers.pop(0)

    result = arena.agent(*DEPLOY)

    assert result.exit_code == 0, result.output
    assert ESCAPED in result.stderr


def test_control_characters_in_a_clusters_notes_print_as_escapes(
    arena: FakeArena,
) -> None:
    arena.routes[("GET", f"clusters/{CLUSTER}/resource-classes/suggested")] = {
        "reportedAt": "2026-12-22T09:25:41Z",
        "suggestions": [],
        "classesWithoutNodes": [{"id": "cls-8", "name": RAW, "nodeSelector": {}}],
        "needsOperatorUpgrade": False,
    }

    result = arena.cli("clusters", "classes", "suggested", CLUSTER)

    assert result.exit_code == 0, result.output
    assert ESCAPED in result.stdout
    assert "\x07" not in result.stdout


def test_a_chat_reply_written_to_a_pipe_stays_as_sent(arena: FakeArena) -> None:
    arena.routes[("GET", ROOT)] = {**AGENT_DETAIL, "url": arena.url}
    # CliRunner drops ANSI sequences from what it captures, so the reply has none.
    arena.routes[("POST", "/v1/chat/completions")] = {
        "choices": [{"message": {"role": "assistant", "content": "Hi\x07\x9b"}}]
    }

    result = arena.agent("chat", "hello", "--key", "ar_agent_test")

    assert result.exit_code == 0, result.output
    assert result.stdout == "Hi\x07\x9b\n"


# Failures


@FAULTS
@pytest.mark.parametrize(
    ("args", "route"),
    [
        (TRAIN, ("POST", f"{RUNS}/quote")),
        ((*TRAIN, "--quote"), ("POST", f"{RUNS}/validate")),
        ((*TRAIN, "--quote"), ("POST", "compute/fit")),
        ((*TRAIN, "--quote"), ("POST", f"{RUNS}/quote")),
        (("runs", "list"), ("GET", RUNS)),
        (("runs", "show", RUN), ("GET", RUN_ROUTE)),
        (("runs", "metrics", RUN), ("GET", f"{RUN_ROUTE}/metrics")),
        (("runs", "logs", RUN), ("GET", f"{RUN_ROUTE}/logs")),
        (("runs", "checkpoints", "list", RUN), ("GET", RUN_ROUTE)),
        (
            ("runs", "checkpoints", "delete", RUN, CHECKPOINT, "--yes"),
            ("DELETE", CHECKPOINT_ROUTE),
        ),
        (("runs", "stop", RUN), ("POST", f"{RUN_ROUTE}/stop")),
        (("runs", "archive", RUN, "--yes"), ("POST", f"{RUN_ROUTE}/archive")),
        (("runs", "rename", RUN, "b"), ("PATCH", RUN_ROUTE)),
        (
            ("runs", "resume", RUN, "--checkpoint", CHECKPOINT, "--yes"),
            ("POST", f"{RUN_ROUTE}/resume"),
        ),
        ((*EVAL, "--quote"), ("POST", f"{SUITE_RUNS}/quote")),
        ((*EVAL, "--yes"), ("POST", SUITE_RUNS)),
        (("eval-runs", "list"), ("GET", SUITE_RUNS)),
        (("eval-runs", "show", SUITE_RUN), ("GET", SUITE_RUN_ROUTE)),
        (("eval-runs", "latest"), ("GET", f"{SUITE_RUNS}/latest")),
        (SHOW_EVAL, ("GET", EVAL_RUN_ROUTE)),
        (("eval-runs", "stop", SUITE_RUN), ("POST", f"{SUITE_RUN_ROUTE}/stop")),
        (("eval-suites", "resolve", "release"), ("GET", RESOLVED)),
        (("model-versions", "list"), ("GET", VERSIONS)),
        (("model-versions", "show", MODEL_VERSION), ("GET", VERSION_ROUTE)),
        (("model-versions", "add", "--checkpoint", CHECKPOINT), ("POST", REGISTRY)),
        (("model-versions", "label", MODEL_VERSION, "v3"), ("PATCH", VERSION_ROUTE)),
        (
            ("model-versions", "remove", MODEL_VERSION, "--yes"),
            ("PATCH", VERSION_ROUTE),
        ),
        (
            ("model-versions", "compare", MODEL_VERSION),
            ("GET", f"{VERSIONS}/compare"),
        ),
        (("deployments", "list"), ("GET", DEPLOYMENTS)),
        (("deployments", "show", DEPLOYMENT), ("GET", SHOW_ROUTE)),
        (
            ("deployments", "update", DEPLOYMENT, "--scale-to-zero", "10"),
            ("PATCH", SHOW_ROUTE),
        ),
        (DEPLOY, ("POST", DEPLOYMENTS)),
        (("rollback", "--yes"), ("POST", f"{ROOT}/rollback")),
        (("start", "--yes"), ("POST", f"{CURRENT}/start")),
        (("stop", "--yes"), ("POST", f"{CURRENT}/stop")),
    ],
    ids=lambda value: " ".join(value),
)
def test_a_failed_request_prints_arenas_error_and_nothing_on_stdout(
    arena: FakeArena,
    manifest: str,
    args: tuple[str, ...],
    route: tuple[str, str],
    fault: Fault,
) -> None:
    arena.routes[route] = fault

    result = arena.agent(*filled(args, manifest))

    assert result.exit_code == 1, result.output
    assert "Error: " in result.stderr
    assert result.stdout == ""


# Paging


@pytest.mark.parametrize(
    ("command", "path", "row"),
    [
        ("runs", RUNS, RUN_VIEW),
        ("eval-runs", SUITE_RUNS, SUITE_RUN_VIEW),
        ("model-versions", VERSIONS, VERSION_ITEM),
        ("deployments", DEPLOYMENTS, REVISION_VIEW),
    ],
    ids=["runs", "eval-runs", "model-versions", "deployments"],
)
def test_a_list_with_more_to_come_says_so_on_stderr(
    arena: FakeArena, command: str, path: str, row: dict[str, Any]
) -> None:
    arena.routes[("GET", path)] = page(row, next_cursor="next-page")

    result = arena.agent(command, "list")

    assert result.exit_code == 0, result.output
    assert "More: --cursor next-page" in result.stderr.splitlines()
    assert len(result.stdout.splitlines()) == 2
    assert "next-page" not in result.stdout
