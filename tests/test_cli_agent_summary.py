# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""``arena agent summary`` shows ``GET /api/agents/summary``: each agent's calls today, as the UI does."""

from __future__ import annotations

import json
from collections.abc import Iterator

import pytest

from tests.test_cli_account_output import (
    EXHAUSTED,
    GRACE,
    MARKETPLACES,
    without_restore_advice,
)
from tests.test_cli_command_cleanup import FakeArena, serve

MANAGED = "01M9GAHVHDQZVN1M3XCMH0259N"
BYOC = "01M9GAHVHDQZVN1M3XCMH0259P"


def row(agent_id: str, name: str, calls: list[int] | None) -> dict:
    """A summary row of a serving agent with *calls* over the last 7 days."""
    return {
        "id": agent_id,
        "name": name,
        "slug": name,
        "urlHost": name,
        "status": "serving",
        "deployment": None,
        "model": None,
        "callsToday": None if calls is None else calls[-1],
        "spendThisMonthUsd": 0.56,
        "trainingRunsInProgress": 0,
        "evalsInProgress": 0,
        "callsLast7Days": calls,
        "lastActiveAt": "2026-12-10T15:53:33Z",
        "runsOn": None,
        "attention": [],
        "deployProgress": None,
    }


SUMMARY = {
    "tiles": {
        "agents": {
            "serving": 2,
            "deploying": 0,
            "failed": 0,
            "suspended": 0,
            "stopped": 0,
            "draft": 1,
            "total": 3,
            "training": 1,
            "queued": 0,
        },
        "callsToday": 8,
        "spendThisMonthUsd": 0.56,
        "credits": {
            "balanceUsd": 12.5,
            "creditState": "ok",
            "invoiced": False,
            "runwayDays": None,
            "outOfCreditSince": None,
            "servingStopsAt": None,
            "neverFundedReason": None,
            "autoTopUp": {
                "enabled": False,
                "thresholdUsd": 5.0,
                "amountUsd": 20.0,
                "disabledReason": None,
                "disabledAt": None,
            },
        },
    },
    "attention": {
        "items": [
            {
                "agentId": BYOC,
                "agentName": "tpm-draft",
                "kind": "draftWithoutModel",
                "resourceId": None,
                "since": "2026-12-10T15:00:00Z",
            }
        ],
        "hasMore": False,
    },
    "agents": {
        "items": [
            row(MANAGED, "tpm-managed", [0, 0, 0, 0, 0, 0, 8]),
            row(BYOC, "tpm-byoc", None),
        ],
        "nextCursor": "next-page",
        "hasMore": True,
        "total": 3,
    },
}


@pytest.fixture
def arena() -> Iterator[FakeArena]:
    fake = FakeArena()
    fake.routes[("GET", "agents/summary")] = SUMMARY
    yield from serve(fake)


def shown(arena: FakeArena, **changes: object) -> list[str]:
    """The lines ``agent summary`` prints on stdout once Arena's summary has ``changes``."""
    arena.routes[("GET", "agents/summary")] = {**SUMMARY, **changes}
    result = arena.cli("agent", "summary")
    assert result.exit_code == 0, result.output
    return result.stdout.splitlines()


def agents(*rows: dict) -> dict:
    return {"items": list(rows), "nextCursor": None, "hasMore": False, "total": 1}


def test_json_is_the_routes_reply(arena: FakeArena) -> None:
    result = arena.cli("--json", "agent", "summary")

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == SUMMARY
    assert arena.paths() == [("GET", "agents/summary")]


def test_the_page_and_sort_are_sent(arena: FakeArena) -> None:
    result = arena.cli(
        *("agent", "summary", "--sort", "lastActiveAt"),
        *("--page-size", "5", "--cursor", "c1"),
    )

    assert result.exit_code == 0, result.output
    assert arena.gets("agents/summary") == [
        {"sort": "lastActiveAt", "pageSize": "5", "cursor": "c1"}
    ]


def test_the_tiles_the_agents_and_what_needs_attention_print_in_that_order(
    arena: FakeArena,
) -> None:
    counted = agents(row(MANAGED, "tpm-managed", [0, 0, 0, 0, 500, 700, 8]))

    lines = [line for line in shown(arena, agents=counted) if line]

    assert lines == [
        "agents: 3 (2 serving, 1 draft)",
        "training: 1",
        "calls today: 8",
        "spend this month: $0.56",
        "credits: $12.50",
        "runway: no credit spend in the last 7 days",
        "Name\tStatus\tCalls today\tCalls 7 days\tSpend this month\tLast active",
        "tpm-managed\tServing\t8\t1,208\t$0.56\t2026-12-10 15:53",
        "Needs attention:",
        "Agent\tWhat\tSince",
        "tpm-draft\tnothing deployed\t2026-12-10 15:00",
    ]


@pytest.mark.parametrize(
    ("training", "queued", "shown_training"),
    [(2, 1, "2, 1 queued"), (0, 3, "0, 3 queued"), (2, 0, "2")],
)
def test_agents_training_or_queued_are_counted_in_the_training_line_alone(
    arena: FakeArena, training: int, queued: int, shown_training: str
) -> None:
    """AF14.1050 promise 15."""
    counts = {**SUMMARY["tiles"]["agents"], "training": training, "queued": queued}

    lines = shown(arena, tiles={**SUMMARY["tiles"], "agents": counts})

    assert lines[:2] == [
        "agents: 3 (2 serving, 1 draft)",
        f"training: {shown_training}",
    ]


def test_with_nothing_to_attend_to_the_summary_ends_with_the_agents(
    arena: FakeArena,
) -> None:
    lines = shown(arena, attention={"items": [], "hasMore": False})

    assert "Needs attention:" not in lines
    assert lines[-1].startswith("tpm-byoc\t")


@pytest.mark.parametrize(
    ("kind", "what"),
    [
        ("evalReadyToPromote", "eval ready to promote"),
        ("trainingDataReady", "training data ready"),
        ("runWaitingForGpus", "run waiting for GPUs"),
        ("draftWithoutModel", "nothing deployed"),
        ("deployFailed", "deploy failed"),
        ("deployStarting", "deploy starting"),
        ("quotaNearlyUsed", "quotaNearlyUsed"),
    ],
)
def test_what_needs_attention_is_in_words_or_as_sent_when_unknown(
    arena: FakeArena, kind: str, what: str
) -> None:
    item = {**SUMMARY["attention"]["items"][0], "kind": kind}

    lines = shown(arena, attention={"items": [item], "hasMore": False})

    assert lines[-1] == f"tpm-draft\t{what}\t2026-12-10 15:00"


@pytest.mark.parametrize(
    ("change", "state"),
    [
        ({"creditState": "exhausted"}, "out of credit"),
        (
            {"creditState": "never_funded", "neverFundedReason": "email_not_verified"},
            "no credit yet: verify your email",
        ),
        (
            {"creditState": "never_funded", "neverFundedReason": "no_grant"},
            "no credit yet",
        ),
    ],
    ids=["exhausted", "email not verified", "no grant"],
)
def test_credits_that_are_not_ok_say_the_state_after_the_balance(
    arena: FakeArena, change: dict[str, str], state: str
) -> None:
    tile = {**SUMMARY["tiles"]["credits"], "balanceUsd": 0.0, **change}

    lines = shown(arena, tiles={**SUMMARY["tiles"], "credits": tile})

    assert f"credits: $0.00, {state}" in lines


def test_summary_credits_grace_shows_actual_serving_stops_at_and_exposes_it_in_json(
    arena: FakeArena,
) -> None:
    tile = {
        **SUMMARY["tiles"]["credits"],
        "balanceUsd": 0.0,
        "creditState": "grace",
        "outOfCreditSince": "2026-12-22T09:25:41Z",
        "servingStopsAt": "2026-12-22T10:25:41Z",
    }

    lines = shown(arena, tiles={**SUMMARY["tiles"], "credits": tile})
    [credits_line] = [line for line in lines if line.startswith("credits: ")]

    assert "$0.00" in credits_line
    assert "2026-12-22 09:25" in credits_line
    assert "2026-12-22 10:25" in credits_line
    assert "24 hours" not in credits_line

    as_json = arena.cli("--json", "agent", "summary")
    assert as_json.exit_code == 0, as_json.output
    assert (
        json.loads(as_json.stdout)["tiles"]["credits"]["servingStopsAt"]
        == "2026-12-22T10:25:41Z"
    )


def summary_of(arena: FakeArena, **credit: object) -> list[str]:
    """The tiles' lines once the credits tile has ``credit``."""
    tile = {**SUMMARY["tiles"]["credits"], **credit}
    lines = shown(arena, tiles={**SUMMARY["tiles"], "credits": tile})
    return lines[: lines.index("")]


TILES = [
    "agents: 3 (2 serving, 1 draft)",
    "training: 1",
    "calls today: 8",
    "spend this month: $0.56",
]
NO_RUNWAY = "runway: no credit spend in the last 7 days"


@pytest.mark.parametrize(("mode", "marketplace"), MARKETPLACES)
@pytest.mark.parametrize(
    ("credit", "credits_line"),
    [
        ({}, "credits: $12.50"),
        (EXHAUSTED, "credits: $0.00, out of credit"),
        (
            GRACE,
            "credits: $0.00, out of credit since 2026-12-31 00:45, serving stops at 2026-12-31 01:45",
        ),
    ],
    ids=["credit left", "exhausted", "grace"],
)
def test_a_suspended_buyer_is_told_which_subscription_to_restore(
    arena: FakeArena,
    credit: dict[str, object],
    credits_line: str,
    mode: str,
    marketplace: str,
) -> None:
    """MKT39z, settled 31 December, point 1. Today's lines stay, and one is added."""
    lines = summary_of(arena, billingMode=mode, subscriptionSuspended=True, **credit)

    assert without_restore_advice(lines, marketplace) == [
        *TILES,
        credits_line,
        NO_RUNWAY,
    ]


def test_a_suspended_buyer_on_a_marketplace_this_cli_does_not_know_is_told_to_restore(
    arena: FakeArena,
) -> None:
    """MKT39z part 3 review, finding 1. An installed CLI meets marketplaces Arena adds later."""
    lines = summary_of(
        arena, billingMode="newcloud", subscriptionSuspended=True, **EXHAUSTED
    )

    assert without_restore_advice(lines, "marketplace") == [*TILES, *CREDIT]


@pytest.mark.parametrize(("mode", "marketplace"), MARKETPLACES)
def test_json_is_the_routes_reply_for_a_suspended_buyer(
    arena: FakeArena, mode: str, marketplace: str
) -> None:
    """MKT39z, settled 31 December, point 1."""
    tile = {
        **SUMMARY["tiles"]["credits"],
        **EXHAUSTED,
        "billingMode": mode,
        "subscriptionSuspended": True,
    }
    reply = {**SUMMARY, "tiles": {**SUMMARY["tiles"], "credits": tile}}
    arena.routes[("GET", "agents/summary")] = reply

    result = arena.cli("--json", "agent", "summary")

    assert json.loads(result.stdout) == reply
    assert marketplace not in result.stdout


INVOICED = "runway: invoiced (not paid from credits)"
CREDIT = ["credits: $0.00, out of credit", NO_RUNWAY]


@pytest.mark.parametrize(
    ("credit", "lines"),
    [
        ({}, CREDIT),
        ({"billingMode": "payg", "subscriptionSuspended": False}, CREDIT),
        ({"billingMode": "azure", "subscriptionSuspended": False}, CREDIT),
        *(
            (
                {"billingMode": mode, "subscriptionSuspended": False, "invoiced": True},
                [INVOICED],
            )
            for mode in ("aws", "gcp", "snowflake", "invoice")
        ),
        (
            {"billingMode": "invoice", "subscriptionSuspended": True, "invoiced": True},
            [INVOICED],
        ),
    ],
    ids=[
        "older API",
        "prepaid",
        "azure",
        "aws",
        "gcp",
        "snowflake",
        "invoice",
        "contract beside a suspension",
    ],
)
def test_the_summary_of_any_other_buyer_stays_as_it_is(
    arena: FakeArena, credit: dict[str, object], lines: list[str]
) -> None:
    """MKT39z, settled 31 December, point 1. Once its subscription is cancelled a buyer is ``payg``."""
    assert summary_of(arena, **{**EXHAUSTED, **credit}) == [*TILES, *lines]


def test_calls_arena_has_not_counted_say_so(arena: FakeArena) -> None:
    lines = shown(
        arena,
        tiles={**SUMMARY["tiles"], "callsToday": None},
        agents=agents(row(BYOC, "tpm-byoc", None)),
    )

    assert "calls today: not counted yet" in lines
    [byoc] = [line for line in lines if "tpm-byoc" in line]
    assert byoc.split("\t")[2:4] == ["not counted yet", "not counted yet"]


def test_a_serving_agent_callers_cannot_reach_says_so(arena: FakeArena) -> None:
    unreachable = row(BYOC, "tpm-byoc", None)
    unreachable["deployment"] = {
        "phase": "Serving",
        "reachable": False,
        "unreachableReason": "The cluster's edge has no public address.",
    }

    lines = shown(arena, agents=agents(unreachable))

    [byoc] = [line for line in lines if "tpm-byoc" in line]
    assert byoc.split("\t")[1] == "Serving, not reachable"


def test_an_invoiced_organization_s_credits_say_usage_is_invoiced(
    arena: FakeArena,
) -> None:
    """MKT39h promise 22. Invoiced summaries omit the old credit amount and state."""
    invoiced = {
        **SUMMARY["tiles"]["credits"],
        "invoiced": True,
        "creditState": "exhausted",
    }

    lines = shown(arena, tiles={**SUMMARY["tiles"], "credits": invoiced})

    assert "runway: invoiced (not paid from credits)" in lines
    assert not any(line.startswith("credits:") for line in lines)
    assert "$12.50" not in "\n".join(lines)
    assert "out of credit" not in "\n".join(lines)


def test_a_draft_with_a_run_in_progress_is_training(arena: FakeArena) -> None:
    draft = {**row(BYOC, "tpm-train-first", None), "status": "draft"}
    draft["trainingRunsInProgress"] = 1

    lines = shown(arena, agents=agents(draft))

    [line] = [line for line in lines if "tpm-train-first" in line]
    assert line.split("\t")[1] == "Training"
