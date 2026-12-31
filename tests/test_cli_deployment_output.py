# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""What ``agent deployments``, ``deploy``, ``rollback``, ``start`` and ``stop`` print (docs/design/af14-760-cli-output.md, "MR 3 in detail", Deployments)."""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

import pytest

from tests.arena_views import (
    AGENT,
    BASE_MODEL,
    CHANGE_VIEW,
    DEPLOYED_VIEW,
    DEPLOYMENT,
    DEPLOYMENT_VIEW,
    ESCAPED,
    EVAL_RUN,
    LOSES_IMAGES,
    MODEL_VERSION,
    OTHER_VERSION,
    RAW,
    REVISION_VIEW,
)
from tests.test_cli_account_output import printed
from tests.test_cli_command_cleanup import ROOT, FakeArena, page, serve

ON_AGENT = ("--agent", AGENT)
DEPLOYMENTS = f"{ROOT}/deployments"
CURRENT = f"{DEPLOYMENTS}/current"
SHOW_ROUTE = f"{DEPLOYMENTS}/{DEPLOYMENT}"
MANAGED = {
    **REVISION_VIEW,
    "servingMode": "managed",
    "managedModel": BASE_MODEL,
    "modelVersionLabel": None,
    "replicas": None,
}
# What Arena answers for one deployment: a DeployedView, which has no managedModel.
SERVING_VIEW = {
    **DEPLOYED_VIEW,
    "phase": "Serving",
    "startedAt": "2026-12-17T07:25:00Z",
    "billedFrom": "2026-12-17T07:19:41Z",
    "replicas": {"desired": 2, "ready": 1},
}
# What a revision on a cluster's own provider account has, in either view: no GPUs, so no replicas.
ON_PROVIDER_ACCOUNT = {
    "servingMode": "byoc",
    "servedBy": "clusterLlm",
    "compute": "lab",
    "billedFrom": None,
    "replicas": None,
}
FOLLOW = f"arena agent deployments show {DEPLOYMENT} --agent {AGENT}"


@pytest.fixture
def arena() -> Iterator[FakeArena]:
    fake = FakeArena()
    fake.routes |= {
        ("GET", DEPLOYMENTS): page(REVISION_VIEW),
        ("GET", SHOW_ROUTE): SERVING_VIEW,
        ("PATCH", SHOW_ROUTE): DEPLOYED_VIEW,
    }
    yield from serve(fake)


# deployments list


def test_deployments_list_prints_the_seven_columns(arena: FakeArena) -> None:
    unlabelled = {
        **REVISION_VIEW,
        "revision": 2,
        "phase": "Stopped",
        "modelVersionLabel": None,
        "change": {**CHANGE_VIEW, "action": "rollback", "by": None},
    }
    managed = {
        **MANAGED,
        "revision": 3,
        "change": CHANGE_VIEW,
    }
    arena.routes[("GET", DEPLOYMENTS)] = page(managed, unlabelled, REVISION_VIEW)

    assert printed(arena, "agent", "deployments", "list", *ON_AGENT) == [
        "Revision\tModel\tStatus\tCompute\tStarted by\tCreated\tID",
        (
            f"3\t{BASE_MODEL}\tServing\thosted\tdeploy, by ada@example.com\t"
            f"2026-12-17 07:19\t{DEPLOYMENT}"
        ),
        (
            f"2\t{MODEL_VERSION}\tStopped\thosted\trollback\t"
            f"2026-12-17 07:19\t{DEPLOYMENT}"
        ),
        f"1\tv3\tServing\thosted\tfirst deploy\t2026-12-17 07:19\t{DEPLOYMENT}",
    ]


# deployments show


def show(arena: FakeArena, **changes: Any) -> dict[str, str]:
    """The lines ``deployments show`` prints once the revision has ``changes``, by label."""
    arena.routes[("GET", SHOW_ROUTE)] = {**SERVING_VIEW, **changes}
    lines = printed(arena, "agent", "deployments", "show", DEPLOYMENT, *ON_AGENT)
    return dict(line.partition(": ")[::2] for line in lines)


def test_deployments_show_prints_a_first_deploy_with_its_id_last(
    arena: FakeArena,
) -> None:
    lines = printed(arena, "agent", "deployments", "show", DEPLOYMENT, *ON_AGENT)

    assert lines == [
        "revision: 3",
        "model: v3",
        "status: Serving",
        "serving: dedicated",
        "compute: hosted",
        "replicas: 1 of 2 ready",
        "started by: first deploy",
        "created: 2026-12-17 07:19",
        f"id: {DEPLOYMENT}",
    ]


def test_deployments_show_prints_every_line_of_a_revision_that_has_them_all(
    arena: FakeArena,
) -> None:
    arena.routes[("GET", SHOW_ROUTE)] = {
        **SERVING_VIEW,
        "revision": 4,
        "servingMode": "byoc",
        "compute": "lab",
        "promptVersionId": "01JQ0000000000000000000002",
        "promptReference": "support:v2",
        "scaleToZero": {"idleMinutes": 10},
        "wakeError": "No machine was free.",
        "reachable": False,
        "unreachableReason": "The cluster's edge can't reach Arena.",
        "change": {
            **CHANGE_VIEW,
            "evalRunId": EVAL_RUN,
            "featureCheck": LOSES_IMAGES,
        },
    }

    lines = printed(arena, "agent", "deployments", "show", DEPLOYMENT, *ON_AGENT)

    assert lines == [
        "revision: 4",
        "model: v3",
        "status: Serving, not reachable: The cluster's edge can't reach Arena.",
        "serving: on your cluster",
        "compute: lab",
        "system prompt: support:v2",
        "replicas: 1 of 2 ready",
        "scales to zero: after 10 minutes idle",
        "wake error: No machine was free.",
        "started by: deploy, by ada@example.com",
        "replaced: v2",
        f"eval run: {EVAL_RUN}",
        "feature check: loses images",
        "created: 2026-12-17 07:19",
        f"id: {DEPLOYMENT}",
    ]


@pytest.mark.parametrize(
    ("changes", "model"),
    [
        ({"servingMode": "managed", "replicas": None}, "v3"),
        ({"modelVersionLabel": None}, MODEL_VERSION),
    ],
    ids=["managed", "unlabelled"],
)
def test_deployments_show_names_the_model_it_serves(
    arena: FakeArena, changes: dict[str, Any], model: str
) -> None:
    assert show(arena, **changes)["model"] == model


@pytest.mark.parametrize(
    ("changes", "serving"),
    [
        ({"servingMode": "managed", "replicas": None}, "managed"),
        (
            {"servingMode": "managed", "servedBy": "managed", "replicas": None},
            "managed",
        ),
        ({"servingMode": "dedicated", "servedBy": "hostedGpu"}, "dedicated"),
        (
            {"servingMode": "byoc", "servedBy": "clusterGpu", "compute": "lab"},
            "on your cluster",
        ),
        (ON_PROVIDER_ACCOUNT, "on your cluster's provider account"),
    ],
    ids=[
        "managed, older Arena",
        "managed",
        "dedicated",
        "cluster GPUs",
        "provider account",
    ],
)
def test_deployments_show_says_how_it_is_served(
    arena: FakeArena, changes: dict[str, Any], serving: str
) -> None:
    """The Serving line for each way of serving. The every-line test above has a cluster on an older Arena, which sends no servedBy."""
    assert show(arena, **changes)["serving"] == serving


@pytest.mark.parametrize(
    ("action", "prompt", "by", "started"),
    [
        ("rollback", None, "ada@example.com", "rollback, by ada@example.com"),
        ("deploy", "support:v2", None, "deploy"),
        (
            "prompt",
            "support:v2",
            "ada@example.com",
            "prompt support:v2, by ada@example.com",
        ),
        ("prompt", None, None, "prompt removed"),
    ],
    ids=["rollback", "deploy", "prompt", "no prompt"],
)
def test_deployments_show_says_what_started_a_revision_and_who(
    arena: FakeArena, action: str, prompt: str | None, by: str | None, started: str
) -> None:
    change = {
        **CHANGE_VIEW,
        "action": action,
        "by": None if by is None else {**CHANGE_VIEW["by"], "email": by},
    }

    assert show(arena, promptReference=prompt, change=change)["started by"] == started


def test_deployments_show_names_an_unlabelled_replaced_version_by_its_id(
    arena: FakeArena,
) -> None:
    change = {**CHANGE_VIEW, "fromModelVersionLabel": None}

    assert show(arena, change=change)["replaced"] == OTHER_VERSION


def test_deployments_show_says_a_feature_check_found_nothing(arena: FakeArena) -> None:
    passed = {**LOSES_IMAGES, "ok": True, "warnings": []}

    shown = show(arena, change={**CHANGE_VIEW, "featureCheck": passed})

    assert shown["feature check"] == "ok"


# AF14.1050 promise 11: why it isn't serving


def ready(status: str, message: str) -> dict[str, Any]:
    """The ``Ready`` ``Condition`` of a deployment."""
    return {
        "type": "Ready",
        "status": status,
        "reason": "Reason",
        "message": message,
        "observedGeneration": 1,
        "lastTransitionAt": "2026-12-17T07:20:00Z",
    }


@pytest.mark.parametrize(
    ("phase", "status", "message"),
    [
        ("Pending", "False", "No l4x1 is free."),
        ("Starting", "Unknown", "No l4x1 is free."),
        ("Failed", "False", "The model did not load."),
        ("Idle", "False", "No calls for 30 minutes."),
        ("Draining", "False", "The model did not load."),
        ("Suspended", "False", "serving stopped: out_of_credits"),
        ("Stopped", "False", "The cluster was lost."),
    ],
)
def test_deployments_show_says_why_it_is_not_serving(
    arena: FakeArena, phase: str, status: str, message: str
) -> None:
    shown = show(arena, phase=phase, conditions=[ready(status, message)])

    assert shown.get("reason") == message


@pytest.mark.parametrize(
    ("phase", "suspended_by", "message"),
    [
        ("Draining", None, "serving stopped: stopped_by_user"),
        ("Stopped", None, "serving stopped: stopped_by_user"),
        ("Suspended", None, "serving stopped: stopped_by_user"),
        # Billing suspended it first, and its message stays.
        ("Stopped", "user", "serving stopped: out_of_credits"),
    ],
)
def test_a_deployment_a_user_stopped_gives_no_reason(
    arena: FakeArena, phase: str, suspended_by: str | None, message: str
) -> None:
    shown = show(
        arena,
        phase=phase,
        suspendedBy=suspended_by,
        conditions=[ready("False", message)],
    )

    assert "reason" not in shown


def test_the_reason_comes_right_after_the_status(arena: FakeArena) -> None:
    changes = {"phase": "Failed", "conditions": [ready("False", "No l4x1 is free.")]}

    labels = list(show(arena, **changes))

    assert labels[labels.index("status") + 1] == "reason"


def test_a_reason_prints_control_characters_as_escapes(arena: FakeArena) -> None:
    shown = show(arena, phase="Failed", conditions=[ready("False", RAW)])

    assert shown.get("reason") == ESCAPED


@pytest.mark.parametrize(
    "changes",
    [
        {"phase": "Serving", "conditions": [ready("True", "It serves.")]},
        {"phase": "Failed", "conditions": [ready("False", "")]},
        {
            "phase": "Failed",
            "conditions": [{**ready("False", "Not this."), "type": "Priced"}],
        },
        {"phase": "Failed", "conditions": []},
        {"phase": "Failed", "conditions": None},
    ],
    ids=["ready", "no message", "another condition", "no conditions", "null"],
)
def test_deployments_show_gives_no_reason_without_a_message_that_it_is_not_ready(
    arena: FakeArena, changes: dict[str, Any]
) -> None:
    assert "reason" not in show(arena, **changes)


# AF14.1050 promise 10: a revision number


@pytest.fixture
def two_pages(arena: FakeArena) -> FakeArena:
    """Arena with revision 13 on the first page of deployments and 3, ``DEPLOYMENT``, on the next."""
    newer = {**REVISION_VIEW, "id": "01JP0000000000000000000013", "revision": 13}
    older = {**REVISION_VIEW, "revision": 3}
    arena.routes[("GET", DEPLOYMENTS)] = lambda query: (
        200,
        page(older)
        if query.get("cursor") == "older"
        else page(newer, next_cursor="older"),
    )
    return arena


def test_deployments_show_takes_a_revision_on_any_page(two_pages: FakeArena) -> None:
    lines = printed(two_pages, "agent", "deployments", "show", "3", *ON_AGENT)

    assert lines[0] == "revision: 3"
    assert lines[-1] == f"id: {DEPLOYMENT}"


def test_deployments_update_changes_the_revision_it_is_given(
    two_pages: FakeArena,
) -> None:
    result = two_pages.agent("deployments", "update", "3", "--scale-to-zero", "10")

    assert result.exit_code == 0, result.output
    assert two_pages.writes() == [
        ("PATCH", SHOW_ROUTE, {"scaleToZero": {"idleMinutes": 10}})
    ]


@pytest.mark.parametrize(
    "args",
    [("show", "9"), ("update", "9", "--scale-to-zero", "10")],
    ids=["show", "update"],
)
def test_an_unknown_revision_is_named_and_changes_nothing(
    two_pages: FakeArena, args: tuple[str, ...]
) -> None:
    result = two_pages.agent("deployments", *args)

    assert result.exit_code == 1, result.output
    assert "Error: Deployment revision 9 not found." in result.stderr.splitlines()
    assert two_pages.writes() == []


# deployments update


@pytest.mark.parametrize(
    ("minutes", "setting", "said"),
    [
        ("10", {"idleMinutes": 10}, "Scales to zero after 10 minutes idle."),
        ("off", None, "Scale to zero is off."),
    ],
)
def test_deployments_update_says_when_it_scales_to_zero(
    arena: FakeArena, minutes: str, setting: dict[str, int] | None, said: str
) -> None:
    arena.routes[("PATCH", SHOW_ROUTE)] = {**DEPLOYED_VIEW, "scaleToZero": setting}

    lines = printed(
        *(arena, "agent", "deployments", "update", DEPLOYMENT),
        *("--scale-to-zero", minutes, *ON_AGENT),
    )

    assert lines == [said]


# deploy, rollback, start, stop and prompts serve

DEPLOY = ("deploy", "--version", MODEL_VERSION)
SERVE_PROMPT = ("prompts", "serve", "support:v2")
CHANGES = pytest.mark.parametrize(
    ("command", "route"),
    [
        (DEPLOY, DEPLOYMENTS),
        (("rollback",), f"{ROOT}/rollback"),
        (("start",), f"{CURRENT}/start"),
        (SERVE_PROMPT, f"{CURRENT}/prompt"),
    ],
    ids=["deploy", "rollback", "start", "prompts serve"],
)


def asks_then_takes(arena: FakeArena, route: str, *refusals: dict[str, Any]) -> None:
    """Arena refuses the change with each of ``refusals``, then makes it."""
    answers = [(409, refusal) for refusal in refusals] + [(202, DEPLOYED_VIEW)]
    arena.routes[("POST", route)] = lambda _query: answers.pop(0)


def price(usd: float) -> dict[str, Any]:
    """A PriceNotConfirmedView."""
    return {
        "error": "PriceNotConfirmed",
        "description": "Confirm the price.",
        "pricePerHourUsd": usd,
    }


@CHANGES
def test_the_price_of_a_change_goes_to_stderr_as_money(
    arena: FakeArena, command: tuple[str, ...], route: str
) -> None:
    asks_then_takes(arena, route, price(3.6))

    result = arena.agent(*command, "--yes")

    assert result.exit_code == 0, result.output
    assert (
        "This GPU deployment is billed at $3.60 per hour." in result.stderr.splitlines()
    )
    [line, link] = result.stdout.splitlines()
    assert "evision 3" in line
    assert "billed" not in line
    assert link == f"Open: {arena.open_url(AGENT)}"


@pytest.mark.parametrize(
    ("command", "route"),
    [(DEPLOY, DEPLOYMENTS), (("rollback",), f"{ROOT}/rollback")],
    ids=["deploy", "rollback"],
)
def test_a_change_of_url_goes_to_stderr(
    arena: FakeArena, command: tuple[str, ...], route: str
) -> None:
    old, new = "https://support.old.test", "https://support.new.test"
    asks_then_takes(
        arena,
        route,
        {
            "error": "UrlChangeNotConfirmed",
            "description": "This moves the agent.",
            "currentUrl": old,
            "newUrl": new,
        },
    )

    result = arena.agent(*command, "--yes")

    assert result.exit_code == 0, result.output
    assert old in result.stderr
    assert new in result.stderr
    assert old not in result.stdout
    assert new not in result.stdout


def test_what_callers_lose_and_arenas_warnings_go_to_stderr(arena: FakeArena) -> None:
    arena.routes[("POST", DEPLOYMENTS)] = {
        "changeId": "01JC0000000000000000000009",
        "deployment": DEPLOYED_VIEW,
        "warnings": ["No finished eval found."],
        "featureCheck": {
            **LOSES_IMAGES,
            "candidate": {"readsImages": True, "contextTokens": 2048},
            "warnings": ["context"],
        },
    }

    result = arena.agent(*DEPLOY, "--yes")

    assert result.exit_code == 0, result.output
    assert "No finished eval found." in result.stderr
    assert "Requests over 2,048 tokens will be refused" in " ".join(
        result.stderr.split()
    )
    assert result.stdout.splitlines() == [
        f"Revision 3 is Pending on hosted. Run '{FOLLOW}' to check when it is serving.",
        f"Open: {arena.open_url(AGENT)}",
    ]


@pytest.mark.parametrize(("usd", "shown"), [(3.6, "$3.60"), (1234.5, "$1,234.50")])
def test_a_deploys_quote_is_money_on_stdout(
    arena: FakeArena, usd: float, shown: str
) -> None:
    arena.routes[("POST", f"{DEPLOYMENTS}/quote")] = {
        "pricePerHourUsd": usd,
        "resourceClassName": "l4x1",
    }

    assert printed(arena, "agent", *DEPLOY, "--quote", *ON_AGENT) == [
        f"Estimated deployment cost: {shown}/hour on l4x1."
    ]


def test_a_price_that_moved_is_money(arena: FakeArena) -> None:
    asks_then_takes(arena, DEPLOYMENTS, price(2.5), price(3.5))

    result = arena.agent(*DEPLOY, "--yes")

    assert result.exit_code == 1
    assert "The hourly price changed to $3.50 per hour." in " ".join(
        result.stderr.split()
    )


def test_stop_says_what_it_stops_and_how_to_serve_again(arena: FakeArena) -> None:
    arena.routes[("POST", f"{CURRENT}/stop")] = {**DEPLOYED_VIEW, "phase": "Serving"}

    assert printed(arena, "agent", "stop", "--yes", *ON_AGENT) == [
        f"Stopping revision 3. Run 'arena agent start --agent {AGENT}' to resume serving."
    ]


# --json


@CHANGES
def test_json_of_a_change_is_arenas_reply(
    arena: FakeArena, command: tuple[str, ...], route: str
) -> None:
    arena.routes[("POST", route)] = DEPLOYED_VIEW

    result = arena.agent(*command, "--yes", json_output=True)

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == DEPLOYED_VIEW


def test_json_of_a_deployment_update_is_arenas_reply(arena: FakeArena) -> None:
    result = arena.agent(
        *("deployments", "update", DEPLOYMENT, "--scale-to-zero", "10"),
        json_output=True,
    )

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == DEPLOYED_VIEW
    assert result.stderr == ""


@pytest.mark.parametrize(
    ("args", "path", "reply"),
    [
        (("list",), DEPLOYMENTS, page({**REVISION_VIEW, "change": CHANGE_VIEW})),
        (("show", DEPLOYMENT), SHOW_ROUTE, SERVING_VIEW),
        (("list",), DEPLOYMENTS, page({**REVISION_VIEW, **ON_PROVIDER_ACCOUNT})),
        (
            ("show", DEPLOYMENT),
            SHOW_ROUTE,
            {
                **SERVING_VIEW,
                **ON_PROVIDER_ACCOUNT,
                "resourceClassName": None,
                "pricePerHourUsd": None,
            },
        ),
    ],
    ids=["list", "show", "list, provider account", "show, provider account"],
)
def test_json_of_the_history_is_arenas_reply(
    arena: FakeArena, args: tuple[str, ...], path: str, reply: Any
) -> None:
    arena.routes[("GET", path)] = reply

    result = arena.agent("deployments", *args, json_output=True)

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == reply
    assert result.stderr == ""


# AF14.1390: a start's reason, and a start before the stop has drained


@pytest.mark.parametrize(
    ("operator", "said"),
    [
        ('is waiting in init container "prefetch-model"', "Downloading the model."),
        (
            "'s readiness probe is failing: dial tcp: connect: connection refused",
            "Loading the model.",
        ),
        ("is downloading the trainer: unpacking 7.8 GB", "server image"),
        ("keeps crashing (CrashLoopBackOff)", "keeps crashing"),
    ],
)
def test_a_starting_server_says_what_it_is_doing(
    arena: FakeArena, operator: str, said: str
) -> None:
    space = "" if operator.startswith("'") else " "
    message = f"the inference server{space}{operator}"

    shown = show(arena, phase="Starting", conditions=[ready("False", message)])

    assert said in shown["reason"]


SCALES_TO_ZERO = {"idleMinutes": 10}


def revision_view(phase: str, message: str) -> dict[str, Any]:
    """The revision as Arena shows it after the start, with its ``Ready`` condition."""
    return {**SERVING_VIEW, "phase": phase, "conditions": [ready("False", message)]}


def start_while_draining(arena: FakeArena, view: Any, **changes: Any) -> str:
    """What ``start`` says of a draining revision, when reading it then answers ``view``."""
    # A start replies with the DeploymentView from before it: Draining, no conditions.
    reply = {
        **DEPLOYMENT_VIEW,
        "servingMode": "dedicated",
        "servedBy": "hostedGpu",
        "managedModel": None,
        "phase": "Draining",
        "billedFrom": "2026-12-17T07:19:41Z",
        "replicas": {"desired": 1, "ready": 1},
        **changes,
    }
    arena.routes[("POST", f"{CURRENT}/start")] = reply
    arena.routes[("GET", SHOW_ROUTE)] = view

    [line, _] = printed(arena, "agent", "start", "--yes", *ON_AGENT)

    return line


@pytest.mark.parametrize(
    "scale_to_zero", [None, SCALES_TO_ZERO], ids=["always on", "scales to zero"]
)
def test_start_before_the_stop_drained_says_it_serves_again(
    arena: FakeArena, scale_to_zero: dict[str, int] | None
) -> None:
    view = revision_view("Draining", "serving stopped: stopped_by_user")

    line = start_while_draining(arena, view, scaleToZero=scale_to_zero)

    assert "still draining" in line
    assert "serves again" in line
    assert "new machines" in line
    assert "once drained" not in line


@pytest.mark.parametrize(
    ("phase", "message"),
    [
        ("Draining", "no calls for 10 minutes"),
        ("Idle", "scaled to zero; the next call wakes it"),
    ],
    ids=["draining", "drain ended before the read"],
)
def test_start_during_a_scale_to_zero_drain_does_not_promise_a_restart(
    arena: FakeArena, phase: str, message: str
) -> None:
    view = revision_view(phase, message)

    line = start_while_draining(arena, view, scaleToZero=SCALES_TO_ZERO)

    assert "the next call wakes it" in line
    assert "again" not in line


def test_a_start_arena_took_succeeds_when_why_it_drains_cannot_be_read(
    arena: FakeArena,
) -> None:
    def fails(_query: dict[str, str]) -> tuple[int, dict[str, str]]:
        return 500, {"error": "Internal"}

    line = start_while_draining(arena, fails, scaleToZero=SCALES_TO_ZERO)

    assert "still draining" in line
    assert "again" not in line


def test_a_start_whose_drain_ended_before_the_read_says_it_is_starting(
    arena: FakeArena,
) -> None:
    view = revision_view("Pending", "")

    line = start_while_draining(arena, view, scaleToZero=SCALES_TO_ZERO)

    assert line.startswith("Starting revision 1.")


def test_rollback_given_a_revision_is_refused_and_rolls_nothing_back(
    arena: FakeArena,
) -> None:
    result = arena.agent("rollback", "1", "--yes")

    assert result.exit_code == 2, result.output
    assert "agent deploy --version" in result.stderr
    assert arena.writes() == []
