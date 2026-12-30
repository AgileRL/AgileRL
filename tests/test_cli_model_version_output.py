# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""What ``agent model-versions`` prints (docs/design/af14-760-cli-output.md, "MR 3 in detail", Model versions)."""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

import pytest

from tests.arena_views import (
    AGENT,
    BASE_MODEL,
    CHECKPOINT,
    COMPARED_VERSION,
    CREATED_AT,
    EVAL_RESULT,
    LOSES_IMAGES,
    MODEL_VERSION,
    OTHER_VERSION,
    REVISION_VIEW,
    SCORE,
    UPDATED_AT,
    VERSION_ITEM,
    VERSION_VIEW,
)
from tests.test_cli_account_output import printed
from tests.test_cli_command_cleanup import ROOT, FakeArena, page, serve

ON_AGENT = ("--agent", AGENT)
VERSIONS = f"{ROOT}/model-versions"
VERSION_ROUTE = f"{VERSIONS}/{MODEL_VERSION}"
REGISTRY = f"{ROOT}/checkpoints/{CHECKPOINT}/registry"
LABELLED = {
    **VERSION_ITEM,
    "id": OTHER_VERSION,
    "displayName": "v2",
    "label": "v2",
    "live": True,
    "liveCompute": {"servingMode": "dedicated", "clusterName": None},
    "latestEval": EVAL_RESULT,
}


@pytest.fixture
def arena() -> Iterator[FakeArena]:
    fake = FakeArena()
    fake.routes |= {
        ("GET", VERSIONS): page(VERSION_ITEM, LABELLED),
        ("GET", VERSION_ROUTE): VERSION_VIEW,
        ("PATCH", VERSION_ROUTE): VERSION_VIEW,
        ("POST", REGISTRY): VERSION_VIEW,
    }
    yield from serve(fake)


def test_model_versions_list_gives_an_id_only_to_a_version_without_a_label(
    arena: FakeArena,
) -> None:
    assert printed(arena, "agent", "model-versions", "list", *ON_AGENT) == [
        "Version\tKind\tBase model\tLive\tLatest eval\tID",
        f"support-cispo, best\tcheckpoint\t{BASE_MODEL}\t\t\t{MODEL_VERSION}",
        f"v2\tcheckpoint\t{BASE_MODEL}\tyes\t0.82 (0.79 to 0.85)\t",
    ]


def test_model_versions_show_prints_a_version_with_its_id_last(
    arena: FakeArena,
) -> None:
    lines = printed(arena, "agent", "model-versions", "show", MODEL_VERSION, *ON_AGENT)

    assert lines == [
        "version: support-cispo, best",
        f"base model: {BASE_MODEL}",
        "kept as: best",
        "created: 2026-12-17 07:19",
        f"id: {MODEL_VERSION}",
    ]


def test_adding_a_version_says_so_and_links_to_it(arena: FakeArena) -> None:
    lines = printed(
        *(arena, "agent", "model-versions", "add", "--checkpoint", CHECKPOINT),
        *ON_AGENT,
    )

    assert lines == [
        f"Added support-cispo, best ({MODEL_VERSION}).",
        f"Open: {arena.open_url(AGENT, 'model-version', MODEL_VERSION)}",
    ]


@pytest.mark.parametrize(
    ("args", "said"),
    [
        (("label", MODEL_VERSION, "v3"), f"Labelled {MODEL_VERSION} as v3."),
        (
            ("label", MODEL_VERSION, "--clear"),
            f"Removed label from {MODEL_VERSION}.",
        ),
        (
            ("remove", MODEL_VERSION, "--yes"),
            f"Removed {MODEL_VERSION} from the registry.",
        ),
    ],
    ids=["label", "clear", "remove"],
)
def test_a_change_to_a_version_prints_one_line(
    arena: FakeArena, args: tuple[str, ...], said: str
) -> None:
    assert printed(arena, "agent", "model-versions", *args, *ON_AGENT) == [said]


@pytest.mark.parametrize(
    ("args", "said"),
    [
        (("label", "v2", "--clear"), f"Removed label from {OTHER_VERSION}."),
        (("remove", "v2", "--yes"), "Removed v2 from the registry."),
    ],
    ids=["clear", "remove"],
)
def test_a_version_named_by_its_label_is_named_by_id_once_the_label_goes(
    arena: FakeArena, args: tuple[str, ...], said: str
) -> None:
    arena.routes[("PATCH", f"{VERSIONS}/{OTHER_VERSION}")] = {
        **VERSION_VIEW,
        "id": OTHER_VERSION,
    }

    assert printed(arena, "agent", "model-versions", *args, *ON_AGENT) == [said]


# compare

EVAL_DETAILS: dict[str, Any] = {
    "rubricVersionId": "01JB0000000000000000000001",
    "rubric": "quality:v1",
    "judgeModel": "zai-org/GLM-5.3-Flash",
    "conversations": 1248,
    "errored": 0,
    "latencyP50Ms": 900,
    "latencyP95Ms": 2100,
    "ttftP50Ms": 336,
    "ttftP95Ms": 480,
    "costUsd": 62.4,
    "costPerCallUsd": 0.05,
}
LIVE_SPAN = {
    **REVISION_VIEW,
    "startedAt": CREATED_AT,
    "stoppedAt": None,
    "live": True,
}
ENDED_SPAN = {
    **LIVE_SPAN,
    "phase": "Stopped",
    "stoppedAt": UPDATED_AT,
    "live": False,
}
COMPARED_LIVE: dict[str, Any] = {
    "version": {
        **LABELLED,
        "latestEval": {**EVAL_RESULT, "suite": {"name": "release", "version": 1}},
    },
    "latestEvalDetails": EVAL_DETAILS,
    "featureCheck": {**LOSES_IMAGES, "ok": True, "warnings": []},
    "featureCheckUnavailable": None,
    "servingHistory": [LIVE_SPAN],
    "recentCalls": {
        "calls": 1234,
        "latencyP50Ms": 900,
        "latencyP95Ms": 1500,
        "ttftP50Ms": 300,
        "ttftP95Ms": 500,
        "costPerCallUsd": None,
    },
    "latestEnvironmentEval": {
        "evalRunId": "01JX0000000000000000000002",
        "environment": "gsm:v1",
        "rubric": "exact:v1",
        "score": {"point": "0.6000", "lower": "0.5000", "upper": "0.7000"},
        "evaluatedAt": UPDATED_AT,
        "episodes": 50,
        "scored": 50,
        "errored": 0,
        "endReasons": {"done": 50},
    },
}


def compared(arena: FakeArena, *versions: dict[str, Any]) -> list[str]:
    """The lines ``compare`` prints for ``versions``."""
    arena.routes[("GET", f"{VERSIONS}/compare")] = {"versions": list(versions)}
    ids = [version["version"]["id"] for version in versions]
    return printed(arena, "agent", "model-versions", "compare", *ids, *ON_AGENT)


def test_compare_prints_a_row_per_fact_and_a_column_per_version(
    arena: FakeArena,
) -> None:
    candidate = {
        **COMPARED_VERSION,
        "featureCheck": LOSES_IMAGES,
        "servingHistory": [ENDED_SPAN],
    }

    assert compared(arena, candidate, COMPARED_LIVE) == [
        "Fact\tsupport-cispo, best\tv2",
        "Latest eval\t\t0.82 (0.79 to 0.85)",
        "From suite\t\trelease:v1",
        "Rows scored\t\t1,248",
        "Judge\t\tzai-org/GLM-5.3-Flash",
        "Time to first token\t\tp50 336 ms, p95 480 ms",
        "Cost per call\t\t$0.05",
        "Environment eval\t\t0.60 (0.50 to 0.70)",
        "Feature check\tloses images\tok",
        "Serving\t2026-12-22 09:25\tnow",
        "Calls in 24 h\t\t1,234",
    ]


def test_compare_leaves_out_the_facts_no_version_has(arena: FakeArena) -> None:
    scored = {
        **COMPARED_VERSION,
        "version": {**VERSION_ITEM, "latestEval": {**EVAL_RESULT, "score": SCORE}},
    }

    assert compared(arena, scored) == [
        "Fact\tsupport-cispo, best",
        "Latest eval\t0.82 (0.79 to 0.85)",
    ]


@pytest.mark.parametrize(
    ("usd", "shown"), [(0.000417, "$0.00042"), (0.0046, "$0.0046")]
)
def test_compare_keeps_two_digits_of_a_call_under_a_cent(
    arena: FakeArena, usd: float, shown: str
) -> None:
    cheap = {
        **COMPARED_VERSION,
        "latestEvalDetails": {**EVAL_DETAILS, "costPerCallUsd": usd},
    }

    assert f"Cost per call\t{shown}" in compared(arena, cheap)


@pytest.mark.parametrize(
    ("phase", "live", "shown"),
    [("Starting", False, "Starting"), ("Idle", True, "now")],
    ids=["not live yet", "scaled to zero"],
)
def test_compare_says_the_phase_of_a_deployment_only_until_it_is_live(
    arena: FakeArena, phase: str, live: bool, shown: str
) -> None:
    span = {**LIVE_SPAN, "phase": phase, "live": live}

    assert compared(arena, {**COMPARED_VERSION, "servingHistory": [span]}) == [
        "Fact\tsupport-cispo, best",
        f"Serving\t{shown}",
    ]


def test_compare_leaves_out_a_time_and_a_cost_arena_did_not_measure(
    arena: FakeArena,
) -> None:
    unmeasured = {
        **EVAL_DETAILS,
        "ttftP50Ms": None,
        "ttftP95Ms": None,
        "costUsd": None,
        "costPerCallUsd": None,
    }

    assert compared(arena, {**COMPARED_VERSION, "latestEvalDetails": unmeasured}) == [
        "Fact\tsupport-cispo, best",
        "Rows scored\t1,248",
        "Judge\tzai-org/GLM-5.3-Flash",
    ]


def test_compare_names_everything_a_version_loses(arena: FakeArena) -> None:
    loses_both = {
        **COMPARED_VERSION,
        "featureCheck": {
            **LOSES_IMAGES,
            "candidate": {"readsImages": False, "contextTokens": 8192},
            "warnings": ["images", "context"],
        },
    }

    assert compared(arena, loses_both)[-1] == (
        "Feature check\tloses images, context (8,192 tokens, was 262,144)"
    )


def test_compare_says_why_there_is_no_feature_check(arena: FakeArena) -> None:
    unserved = {
        **COMPARED_VERSION,
        "featureCheckUnavailable": "The agent serves nothing.",
    }

    assert compared(arena, unserved)[-1] == "Feature check\tThe agent serves nothing."


def test_compare_draws_a_table(arena: FakeArena) -> None:
    arena.routes[("GET", f"{VERSIONS}/compare")] = {
        "versions": [{**COMPARED_VERSION, "servingHistory": [LIVE_SPAN]}]
    }

    lines = printed(
        *(arena, "--output", "table", "agent", "model-versions", "compare"),
        *(MODEL_VERSION, *ON_AGENT),
    )

    assert [line.rstrip() for line in lines] == [
        "Fact     support-cispo, best",
        "Serving  now",
    ]


# --json


@pytest.mark.parametrize(
    ("args", "route", "reply"),
    [
        (("list",), ("GET", VERSIONS), page(VERSION_ITEM, LABELLED)),
        (("show", MODEL_VERSION), ("GET", VERSION_ROUTE), VERSION_VIEW),
        (
            ("compare", MODEL_VERSION, OTHER_VERSION),
            ("GET", f"{VERSIONS}/compare"),
            {"versions": [COMPARED_VERSION, COMPARED_LIVE]},
        ),
        (("add", "--checkpoint", CHECKPOINT), ("POST", REGISTRY), VERSION_VIEW),
        (("label", MODEL_VERSION, "v3"), ("PATCH", VERSION_ROUTE), VERSION_VIEW),
        (("remove", MODEL_VERSION, "--yes"), ("PATCH", VERSION_ROUTE), VERSION_VIEW),
    ],
    ids=lambda value: value[0] if isinstance(value, tuple) else "",
)
def test_json_is_arenas_reply_from_one_request(
    arena: FakeArena, args: tuple[str, ...], route: tuple[str, str], reply: Any
) -> None:
    arena.routes[route] = reply

    result = arena.agent("model-versions", *args, json_output=True)

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == reply
    assert result.stderr == ""
    assert arena.paths() == [route]


# AF14.1390: what the list marks


def test_model_versions_list_names_suites_and_marks_what_left_the_registry(
    arena: FakeArena,
) -> None:
    suited = {**EVAL_RESULT, "suite": {"name": "release", "version": 1}}
    arena.routes[("GET", VERSIONS)] = page(
        {**VERSION_ITEM, "inRegistry": False},
        {**LABELLED, "latestEval": suited},
    )

    header, removed, kept = printed(
        arena, "agent", "model-versions", "list", "--all", *ON_AGENT
    )

    assert header.split("\t")[-3:] == ["From suite", "ID", "In registry"]
    assert removed.split("\t")[-1] == "no"
    assert kept.split("\t")[-3:] == ["release:v1", "", "yes"]
