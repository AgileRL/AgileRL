# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""What the account and compute commands print (docs/design/af14-760-cli-output.md, "MR 1 in detail").

Values are the design's samples and tables; replies have the shapes of
``platform/frontend/src/api-types``.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterator
from datetime import datetime, timedelta, timezone
from typing import Any

import pytest

from tests.test_cli_command_cleanup import (
    AGENT,
    KEY_ROWS,
    FakeArena,
    dropped,
    page,
    refused,
    serve,
)
from tests.test_cli_output import ORGS, USER

CANARY = "01MA1DY26C68SH9YYXGWS31PNS"
ARCHIVED = "01MA1VE1HH2MFG2E49YZ8JYEWE"
UNLISTED = "01MA6SG74PZ1Z7DS8M6AT7MZQP"
BALANCE = {
    "billedToName": None,
    "billedToEmail": None,
    "hasSavedCard": False,
    "billingMode": "payg",
    "balanceUsd": 100.0,
    "creditState": "ok",
    "outOfCreditSince": None,
    "servingStopsAt": None,
    "neverFundedReason": None,
    "autoTopUp": {
        "enabled": False,
        "thresholdUsd": 10.0,
        "amountUsd": 50.0,
        "disabledReason": None,
        "disabledAt": None,
    },
}
# The four rows add to $97.48; their printed amounts would add to $97.49.
USAGE = [
    {"agentId": CANARY, "amountUsd": 93.646804},
    {"agentId": ARCHIVED, "amountUsd": 1.680466},
    {"agentId": UNLISTED, "amountUsd": 0.029418},
    {"agentId": None, "amountUsd": 2.126835},
]
PERIOD = ("--from", "2025-12-01", "--to", "2025-12-23")
SECRET = {
    "name": "OPENAI_API_KEY",
    "lastFour": "wxyz",
    "createdAt": "2026-12-01T10:00:00Z",
    "updatedAt": "2026-12-01T10:00:00Z",
    "updatedBy": "Ada",
}
AGENT_KEYS = f"agents/{AGENT}/keys"


def compute_class(
    shape: str,
    hardware: str,
    price: float | None,
    room: str = "free",
    available: bool = True,
    reason: str | None = None,
) -> dict[str, Any]:
    """A ``ClassView``."""
    return {
        "shape": shape,
        "displayName": hardware,
        "gpuType": "l40s",
        "gpusPerNode": 4,
        "pricePerHour": price,
        "available": available,
        "capacity": {"room": room, "reason": reason},
        "fit": None,
    }


COMPUTE = [
    {
        "id": "hosted",
        "name": "hosted",
        "kind": "hosted",
        "availability": {"status": "online", "reason": None},
        "workloads": ["training", "deploy"],
        "trainingDefault": True,
        "platformFees": None,
        "classes": [
            compute_class("l40sx4", "4\u00d7 L40S", 26.24, "unknown"),
            compute_class("l4x1", "1\u00d7 L4", 1.2, "low"),
            compute_class("a100-80x1", "1\u00d7 A100 80GB", 5, "free", available=False),
            compute_class(
                "b300x8",
                "8\u00d7 B300",
                152.0,
                "none",
                available=False,
                reason="None free.",
            ),
        ],
    },
    {
        "id": "01JF8Z5R2M3N4P5Q6R7S8T9V0W",
        "name": "lab",
        "kind": "cluster",
        "availability": {"status": "offline", "reason": "It has not polled."},
        "workloads": ["deploy"],
        "trainingDefault": False,
        "platformFees": None,
        "classes": [compute_class("l40sx4", "4\u00d7 L40S", None)],
    },
]


def fit_class(
    shape: str, hardware: str, price: float, reason: str | None, cheapest: bool = False
) -> dict[str, Any]:
    """A ``ServingFitClass`` that fits unless it has a reason not to."""
    return {
        "shape": shape,
        "displayName": hardware,
        "gpuType": "l4",
        "gpusPerNode": 1,
        "pricePerHour": price,
        "room": "free",
        "fits": reason is None,
        "reason": reason,
        "cheapest": cheapest,
    }


SERVING_FIT = [
    {
        "id": "hosted",
        "name": "hosted",
        "kind": "hosted",
        "classes": [
            fit_class("l4x1", "1\u00d7 L4", 0.9, "The weights need 40 GB a GPU."),
            fit_class("l4x2", "2\u00d7 L4", 1.8, None, cheapest=True),
            fit_class("l4x4", "4\u00d7 L4", 3.6, None),
        ],
        "gpuTypes": [{"gpuType": "l4", "shape": "l4x2", "reason": None}],
        "reason": None,
    },
    {
        "id": "01JF8Z5R2M3N4P5Q6R7S8T9V0W",
        "name": "edge-serve",
        "kind": "cluster",
        "classes": [],
        "gpuTypes": [],
        "reason": "Three GPUs don't split this model.",
    },
]
SERVING_FIT_ARGS = (
    *("compute", "serving-fit", "--base-model", "Qwen/Qwen3.6-35B-A3B"),
    *("--agent", AGENT),
)


@pytest.fixture
def arena() -> Iterator[FakeArena]:
    fake = FakeArena()
    fake.routes |= {
        ("GET", "users/me"): USER,
        ("GET", "users/me/orgs"): ORGS,
        ("GET", "billing/balance"): BALANCE,
        ("GET", "billing/usage"): USAGE,
        ("GET", "agents"): page({"id": CANARY, "name": "launch-canary-17dec"}),
        ("GET", "organizations/current/secrets"): [SECRET],
        ("GET", "users/me/cli-keys"): KEY_ROWS,
        ("GET", AGENT_KEYS): KEY_ROWS,
        ("GET", "harnesses"): [{"name": "aider", "description": "Edits code."}],
        ("GET", "compute"): COMPUTE,
        ("POST", "compute/serving-fit"): SERVING_FIT,
    }
    yield from serve(fake)


def printed(arena: FakeArena, *args: str) -> list[str]:
    """The lines ``arena ARGS`` prints on stdout, once it exits 0."""
    result = arena.cli(*args)
    assert result.exit_code == 0, result.output
    return result.stdout.splitlines()


FAULTS = pytest.mark.parametrize("fault", [refused, dropped])
Fault = Callable[[dict[str, str]], tuple[int, Any]]


# whoami


def test_whoami_prints_the_person_their_organization_and_the_server(
    arena: FakeArena,
) -> None:
    assert printed(arena, "whoami") == [
        "name: Michael Doherty",
        "email: michael@agilerl.com",
        "organization: AgileRL (Admin)",
        f"server: {arena.url.removeprefix('http://')}",
    ]


def test_whoami_leaves_out_the_name_of_a_user_without_one(arena: FakeArena) -> None:
    arena.routes[("GET", "users/me")] = {
        key: value
        for key, value in USER.items()
        if key not in ("firstName", "lastName")
    }

    assert printed(arena, "whoami") == [
        "email: michael@agilerl.com",
        "organization: AgileRL (Admin)",
        f"server: {arena.url.removeprefix('http://')}",
    ]


@FAULTS
def test_whoami_prints_the_person_when_the_organizations_cannot_be_read(
    arena: FakeArena, fault: Fault
) -> None:
    arena.routes[("GET", "users/me/orgs")] = fault

    assert printed(arena, "whoami") == [
        "name: Michael Doherty",
        "email: michael@agilerl.com",
        f"server: {arena.url.removeprefix('http://')}",
    ]


# credits


def credits_with(arena: FakeArena, **changes: Any) -> list[str]:
    arena.routes[("GET", "billing/balance")] = {**BALANCE, **changes}
    return printed(arena, "credits")


def test_credits_of_an_organization_that_pays_as_it_goes(arena: FakeArena) -> None:
    assert credits_with(arena) == [
        "balance: $100.00",
        "billing: pay as you go",
        "auto top-up: off",
    ]


def test_credits_of_an_invoiced_organization_show_only_billing(
    arena: FakeArena,
) -> None:
    """MKT39h promise 22. A contract shows its invoice details alone."""
    lines = credits_with(
        arena,
        billingMode="invoice",
        creditState="exhausted",
        billedToName="AgileRL",
        billedToEmail="nick@agilerl.com",
    )

    assert lines == ["billing: invoice; invoices to AgileRL <nick@agilerl.com>"]


@pytest.mark.parametrize(
    ("mode", "marketplace"),
    [
        ("aws", "AWS Marketplace"),
        ("gcp", "Google Cloud Marketplace"),
        ("snowflake", "Snowflake Marketplace"),
    ],
)
def test_credits_name_the_marketplace_that_bills(
    arena: FakeArena, mode: str, marketplace: str
) -> None:
    """MKT39h promise 22. An invoiced marketplace buyer sees the payer alone."""
    assert credits_with(arena, billingMode=mode, creditState="exhausted") == [
        f"billing: {marketplace}",
    ]


@pytest.mark.parametrize(
    ("mode", "marketplace"),
    [
        ("aws", "AWS Marketplace"),
        ("gcp", "Google Cloud Marketplace"),
        ("snowflake", "Snowflake Marketplace"),
        ("azure", "Azure Marketplace"),
    ],
)
def test_credits_show_a_suspended_marketplace_buyer_their_balance(
    arena: FakeArena, mode: str, marketplace: str
) -> None:
    """MKT39z. A suspended buyer spends credit, so they see what is left."""
    lines = credits_with(arena, billingMode=mode, subscriptionSuspended=True)

    assert lines[:2] == ["balance: $100.00", f"billing: {marketplace}"]


MARKETPLACES = [
    ("aws", "AWS Marketplace"),
    ("gcp", "Google Cloud Marketplace"),
    ("snowflake", "Snowflake Marketplace"),
    ("azure", "Azure Marketplace"),
]
EXHAUSTED = {"balanceUsd": 0.0, "creditState": "exhausted"}
GRACE = {
    "balanceUsd": 0.0,
    "creditState": "grace",
    "outOfCreditSince": "2026-12-31T00:45:00Z",
    "servingStopsAt": "2026-12-31T01:45:00Z",
}


def without_restore_advice(lines: list[str], marketplace: str) -> list[str]:
    """``lines`` but the one that tells a suspended buyer on ``marketplace`` what to restore."""
    advice = (
        f"Your {marketplace} subscription is suspended. "
        "Restore the subscription to keep your agents running."
    )
    assert "\n".join(lines).count(advice) == 1, lines
    return [line for line in lines if advice not in line]


@pytest.mark.parametrize(("mode", "marketplace"), MARKETPLACES)
@pytest.mark.parametrize(
    ("credit", "balance", "state"),
    [
        ({}, "$100.00", []),
        (EXHAUSTED, "$0.00", ["state: out of credit"]),
        (
            GRACE,
            "$0.00",
            [
                "state: out of credit since 2026-12-31 00:45, serving stops at 2026-12-31 01:45"
            ],
        ),
    ],
    ids=["credit left", "exhausted", "grace"],
)
def test_credits_tell_a_suspended_buyer_which_subscription_to_restore(
    arena: FakeArena,
    credit: dict[str, Any],
    balance: str,
    state: list[str],
    mode: str,
    marketplace: str,
) -> None:
    """MKT39z, settled 31 December, point 1. Today's lines stay, and one is added."""
    lines = credits_with(arena, billingMode=mode, subscriptionSuspended=True, **credit)

    assert without_restore_advice(lines, marketplace) == [
        f"balance: {balance}",
        f"billing: {marketplace}",
        *state,
    ]


def test_credits_warn_while_a_marketplace_subscription_is_pending(
    arena: FakeArena,
) -> None:
    lines = credits_with(
        arena,
        billingMode="gcp",
        subscriptionSuspended=False,
        graceCharge="Usage until then is still charged.",
        **GRACE,
    )
    output = "\n".join(lines)
    assert "2026-12-31 01:45" in output
    assert "Usage until then is still charged." in output


def test_credits_on_a_marketplace_this_cli_does_not_know(arena: FakeArena) -> None:
    """MKT39z part 3 review, finding 1. An installed CLI meets marketplaces Arena adds later."""
    suspended = credits_with(
        arena, billingMode="newcloud", subscriptionSuspended=True, **EXHAUSTED
    )
    other = credits_with(arena, billingMode="newcloud", subscriptionSuspended=False)

    assert without_restore_advice(suspended, "marketplace") == [
        "balance: $0.00",
        "billing: newcloud",
        "state: out of credit",
    ]
    assert "billing: newcloud" in other
    assert "suspended" not in "\n".join(other)


@pytest.mark.parametrize(("mode", "marketplace"), MARKETPLACES)
def test_credits_as_json_stay_arenas_reply_for_a_suspended_buyer(
    arena: FakeArena, mode: str, marketplace: str
) -> None:
    """MKT39z, settled 31 December, point 1. The reply already has the flag."""
    reply = {**BALANCE, "billingMode": mode, "subscriptionSuspended": True, **EXHAUSTED}
    arena.routes[("GET", "billing/balance")] = reply

    output = "\n".join(printed(arena, "--json", "credits"))

    assert json.loads(output) == reply
    assert marketplace not in output


@pytest.mark.parametrize(
    "flag",
    [{"subscriptionSuspended": False}, {}],
    ids=["not suspended", "older API"],
)
@pytest.mark.parametrize(
    ("mode", "lines"),
    [
        (
            "payg",
            [
                "balance: $0.00",
                "billing: pay as you go",
                "auto top-up: off",
                "state: out of credit",
            ],
        ),
        ("invoice", ["billing: invoice"]),
        ("aws", ["billing: AWS Marketplace"]),
        ("gcp", ["billing: Google Cloud Marketplace"]),
        ("snowflake", ["billing: Snowflake Marketplace"]),
        ("azure", ["billing: Azure Marketplace"]),
    ],
)
def test_credits_of_any_other_buyer_stay_as_they_are(
    arena: FakeArena, mode: str, lines: list[str], flag: dict[str, bool]
) -> None:
    """MKT39z, settled 31 December, point 1. Once its subscription is cancelled a buyer is ``payg``."""
    assert credits_with(arena, billingMode=mode, **EXHAUSTED, **flag) == lines


@pytest.mark.parametrize("mode", ["aws", "gcp", "snowflake", "azure"])
def test_credits_offer_a_suspended_marketplace_buyer_no_paid_credit(
    arena: FakeArena, mode: str
) -> None:
    """MKT39z. A signup notice offers paid credit, which a suspended buyer isn't asked for."""
    message = "Signup credit isn't available. You can add paid credit in Settings."
    lines = credits_with(
        arena,
        billingMode=mode,
        subscriptionSuspended=True,
        signupCredit={"status": "declined", "message": message},
    )

    assert "balance: $100.00" in lines
    assert "paid credit" not in "\n".join(lines)


@pytest.mark.parametrize("mode", ["aws", "gcp", "snowflake", "azure"])
def test_credits_hide_the_signup_notice_from_an_active_marketplace_buyer(
    arena: FakeArena, mode: str
) -> None:
    """AZ33. Its usage is invoiced, so signup credit pays for nothing."""
    message = "Signup credit isn't available. You can add paid credit in Settings."
    lines = credits_with(
        arena,
        billingMode=mode,
        subscriptionSuspended=False,
        signupCredit={"status": "declined", "message": message},
    )

    assert message not in "\n".join(lines)


def test_credits_show_a_contract_with_a_suspended_subscription_only_billing(
    arena: FakeArena,
) -> None:
    """MKT39z review, finding 2. The contract pays, whatever became of the marketplace."""
    lines = credits_with(arena, billingMode="invoice", subscriptionSuspended=True)

    assert lines == ["billing: invoice"]


@pytest.mark.parametrize("mode", ["aws", "gcp", "snowflake", "azure"])
def test_credits_show_an_active_marketplace_buyer_no_balance(
    arena: FakeArena, mode: str
) -> None:
    """MKT39z. The marketplace bills an active subscription, so credit pays for nothing."""
    lines = credits_with(arena, billingMode=mode, subscriptionSuspended=False)

    assert not any(line.startswith("balance:") for line in lines)


@pytest.mark.parametrize(
    ("change", "shown"),
    [
        ({"enabled": True}, "$50.00 when the balance falls below $10.00"),
        ({"disabledReason": "card declined"}, "off (card declined)"),
    ],
    ids=["on", "switched off"],
)
def test_credits_show_the_auto_top_up(
    arena: FakeArena, change: dict[str, Any], shown: str
) -> None:
    lines = credits_with(arena, autoTopUp={**BALANCE["autoTopUp"], **change})

    assert lines[2] == f"auto top-up: {shown}"


@pytest.mark.parametrize(
    ("change", "shown"),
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
def test_credits_show_a_state_that_is_not_ok(
    arena: FakeArena, change: dict[str, Any], shown: str
) -> None:
    assert credits_with(arena, **change)[-1] == f"state: {shown}"


@pytest.mark.parametrize(
    ("stops_at", "shown_stop"),
    [
        ("2026-12-22T10:25:41Z", "2026-12-22 10:25"),
        ("2026-12-23T09:25:41Z", "2026-12-23 09:25"),
    ],
    ids=["one hour", "24 hours"],
)
def test_credits_grace_shows_actual_serving_stops_at_instead_of_fixed_24_hours(
    arena: FakeArena, stops_at: str, shown_stop: str
) -> None:
    lines = credits_with(
        arena,
        balanceUsd=0.0,
        creditState="grace",
        outOfCreditSince="2026-12-22T09:25:41Z",
        servingStopsAt=stops_at,
    )
    [state] = [line for line in lines if line.startswith("state: ")]
    assert "Usage until then is still charged." in "\n".join(lines)
    assert "2026-12-22 09:25" in state
    assert shown_stop in state
    assert "24 hours" not in state

    as_json = arena.cli("--json", "credits")
    assert as_json.exit_code == 0, as_json.output
    assert json.loads(as_json.stdout)["servingStopsAt"] == stops_at
    assert "Usage until then is still charged." not in "\n".join(
        credits_with(arena, balanceUsd=0.0, creditState="exhausted")
    )


@pytest.mark.parametrize(
    ("amount", "shown"),
    [
        (1234.5, "$1,234.50"),
        (0.004, "<$0.01"),
        (-1.5, "-$1.50"),
        (0, "$0.00"),
    ],
)
def test_money_is_dollars_and_cents(
    arena: FakeArena, amount: float, shown: str
) -> None:
    assert credits_with(arena, balanceUsd=amount)[0] == f"balance: {shown}"


# usage


def test_usage_names_each_agent_in_arenas_order_then_totals(arena: FakeArena) -> None:
    assert printed(arena, "usage", *PERIOD) == [
        "Agent\tSpend",
        "launch-canary-17dec\t$93.65",
        f"{ARCHIVED}\t$1.68",
        f"{UNLISTED}\t$0.03",
        "Not associated with an agent\t$2.13",
        "Total, 1-22 Dec 2025\t$97.48",
    ]


def test_a_usage_table_aligns_the_spend_right(arena: FakeArena) -> None:
    arena.routes[("GET", "billing/usage")] = [USAGE[0], USAGE[3]]

    lines = printed(arena, "--output", "table", "usage", *PERIOD)

    assert [re.sub(r"\x1b\[[0-9;]*m", "", line).rstrip() for line in lines] == [
        "Agent                          Spend",
        "launch-canary-17dec           $93.65",
        "Not associated with an agent   $2.13",
        "Total, 1-22 Dec 2025          $95.77",
    ]


def test_usage_finds_an_archived_agents_name_on_a_later_page(arena: FakeArena) -> None:
    def agents(query: dict[str, str]) -> tuple[int, Any]:
        if query.get("includeArchived") != "true":
            return 200, page()
        if query.get("cursor") == "c2":
            return 200, page({"id": ARCHIVED, "name": "old-bot"})
        first = {"id": CANARY, "name": "launch-canary-17dec"}
        return 200, page(first, next_cursor="c2")

    arena.routes[("GET", "agents")] = agents

    assert printed(arena, "usage", *PERIOD)[1:3] == [
        "launch-canary-17dec\t$93.65",
        "old-bot\t$1.68",
    ]


@FAULTS
def test_usage_prints_spend_with_ids_when_agent_names_cannot_be_read(
    arena: FakeArena, fault: Fault
) -> None:
    arena.routes[("GET", "agents")] = fault

    assert printed(arena, "usage", *PERIOD) == [
        "Agent\tSpend",
        f"{CANARY}\t$93.65",
        f"{ARCHIVED}\t$1.68",
        f"{UNLISTED}\t$0.03",
        "Not associated with an agent\t$2.13",
        "Total, 1-22 Dec 2025\t$97.48",
    ]


@pytest.mark.parametrize(
    ("start", "end", "days"),
    [
        ("2025-12-22", "2025-12-23", "22 Dec 2025"),
        ("2025-11-28", "2025-12-04", "28 Nov 2025 - 3 Dec 2025"),
    ],
    ids=["one day", "across months"],
)
def test_the_usage_total_names_the_days_it_covers(
    arena: FakeArena, start: str, end: str, days: str
) -> None:
    lines = printed(arena, "usage", "--from", start, "--to", end)

    assert lines[-1] == f"Total, {days}\t$97.48"


def test_the_usage_total_stops_at_today(arena: FakeArena) -> None:
    before = datetime.now(timezone.utc)
    end = f"{before + timedelta(days=9):%Y-%m-%d}"

    lines = printed(arena, "usage", "--from", f"{before:%Y-%m-%d}", "--to", end)

    # The day may turn while the command runs, but no later day is ever covered.
    if datetime.now(timezone.utc).date() == before.date():
        assert lines[-1] == f"Total, {before.day} {before:%b %Y}\t$97.48"


def test_usage_without_any_prints_the_total_alone(arena: FakeArena) -> None:
    arena.routes[("GET", "billing/usage")] = []

    assert printed(arena, "usage", *PERIOD) == [
        "Agent\tSpend",
        "Total, 1-22 Dec 2025\t$0.00",
    ]


# Secrets, keys and harnesses


def test_secrets_list_prints_names_alone(arena: FakeArena) -> None:
    assert printed(arena, "secrets", "list") == ["Name", "OPENAI_API_KEY"]


def test_cli_keys_list_prints_label_last_four_and_dates_and_an_unlabelled_keys_id(
    arena: FakeArena,
) -> None:
    arena.routes[("GET", "users/me/cli-keys")] = [
        {
            **KEY_ROWS[0],
            "createdAt": "2026-12-22T09:25:41Z",
            # 02:00 at +03:00 is 23:00 UTC the day before.
            "expiresAt": "2027-01-01T02:00:00+03:00",
            "lastUsedAt": "2026-12-23T08:05:09Z",
        },
        {
            **KEY_ROWS[0],
            "id": "01JK0000000000000000000009",
            "label": None,
            "revokedAt": "2026-12-02T10:00:00.123456Z",
        },
    ]

    assert printed(arena, "cli-keys", "list") == [
        "Label\tLast four\tLast used\tCreated\tExpires\tRevoked",
        "laptop\twxyz\t2026-12-23 08:05\t2026-12-22 09:25\t2026-12-31 23:00\t",
        "01JK0000000000000000000009\twxyz\t\t2026-12-01 10:00\t\t2026-12-02 10:00",
    ]


def test_agent_keys_list_prints_label_last_four_and_dates_and_an_unlabelled_keys_id(
    arena: FakeArena,
) -> None:
    unlabelled = {
        **KEY_ROWS[0],
        "id": "01JK0000000000000000000009",
        "label": None,
        "secretLastFour": None,
        "revokedAt": "2026-12-02T10:00:00Z",
    }
    arena.routes[("GET", AGENT_KEYS)] = [*KEY_ROWS, unlabelled]

    assert printed(arena, "agent", "keys", "list", "--agent", AGENT) == [
        "Label\tLast four\tCreated\tRevoked",
        "laptop\twxyz\t2026-12-01 10:00\t",
        "01JK0000000000000000000009\t\t2026-12-01 10:00\t2026-12-02 10:00",
    ]


# compute


def test_compute_list_prints_status_the_work_it_runs_and_the_training_default(
    arena: FakeArena,
) -> None:
    assert printed(arena, "compute", "list") == [
        "Name\tStatus\tRuns\tDefault for training",
        "hosted\tonline\ttraining, deploy\tyes",
        "lab\toffline\tdeploy\t",
    ]


def test_compute_show_prints_each_class_price_and_capacity(arena: FakeArena) -> None:
    assert printed(arena, "compute", "show", "hosted") == [
        "Class\tHardware\t$/h\tCapacity",
        "l40sx4\t4\u00d7 L40S\t26.24\tunknown",
        "l4x1\t1\u00d7 L4\t1.20\tlow",
        "a100-80x1\t1\u00d7 A100 80GB\t5.00\tunavailable",
        "b300x8\t8\u00d7 B300\t152.00\tnone",
    ]


def test_compute_show_leaves_a_missing_price_blank(arena: FakeArena) -> None:
    assert printed(arena, "compute", "show", "lab")[1:] == [
        "l40sx4\t4\u00d7 L40S\t\tfree"
    ]


def test_serving_fit_notes_why_not_or_which_class_is_picked(arena: FakeArena) -> None:
    assert printed(arena, *SERVING_FIT_ARGS) == [
        "Compute\tClass\tHardware\tFits\t$/h\tCapacity\tNote",
        "hosted\tl4x1\t1\u00d7 L4\t\t0.90\tfree\tThe weights need 40 GB a GPU.",
        "hosted\tl4x2\t2\u00d7 L4\tyes\t1.80\tfree\tcheapest, smallest for its GPU type",
        "hosted\tl4x4\t4\u00d7 L4\tyes\t3.60\tfree\t",
        "edge-serve\t\t\t\t\t\tThree GPUs don't split this model.",
    ]


@pytest.mark.parametrize(
    ("shape", "note"),
    [("l4x4", "cheapest"), ("l4x2", "smallest for its GPU type")],
)
def test_serving_fit_notes_the_cheapest_and_the_smallest_apart(
    arena: FakeArena, shape: str, note: str
) -> None:
    hosted = SERVING_FIT[0]
    classes = [{**c, "cheapest": c["shape"] == "l4x4"} for c in hosted["classes"]]
    arena.routes[("POST", "compute/serving-fit")] = [{**hosted, "classes": classes}]

    [row] = [
        line.split("\t") for line in printed(arena, *SERVING_FIT_ARGS) if shape in line
    ]

    assert row[-1] == note


# Failures


@pytest.mark.parametrize(
    ("args", "route"),
    [
        (("whoami",), ("GET", "users/me")),
        (("org", "list"), ("GET", "users/me/orgs")),
        (("credits",), ("GET", "billing/balance")),
        (("usage",), ("GET", "billing/usage")),
        (("secrets", "list"), ("GET", "organizations/current/secrets")),
        (("cli-keys", "list"), ("GET", "users/me/cli-keys")),
        (("agent", "keys", "list", "--agent", AGENT), ("GET", AGENT_KEYS)),
        (("harnesses", "list"), ("GET", "harnesses")),
        (("compute", "list"), ("GET", "compute")),
        (("compute", "show", "hosted"), ("GET", "compute")),
        (SERVING_FIT_ARGS, ("POST", "compute/serving-fit")),
    ],
    ids=lambda value: " ".join(value[:2]),
)
def test_a_failed_request_prints_arenas_error_and_nothing_on_stdout(
    arena: FakeArena, args: tuple[str, ...], route: tuple[str, str]
) -> None:
    arena.routes[route] = refused

    result = arena.cli(*args)

    assert result.exit_code == 1, result.output
    assert "Not allowed here." in result.stderr
    assert result.stdout == ""


# --json


@pytest.mark.parametrize(
    ("args", "reply", "requests"),
    [
        (("whoami",), USER, [("GET", "users/me")]),
        (("org", "list"), ORGS, [("GET", "users/me/orgs")]),
        (("credits",), BALANCE, [("GET", "billing/balance")]),
        (("usage",), USAGE, [("GET", "billing/usage")]),
        (
            ("secrets", "list"),
            [SECRET],
            [("GET", "organizations/current/secrets")],
        ),
        (("cli-keys", "list"), KEY_ROWS, [("GET", "users/me/cli-keys")]),
        (
            ("agent", "keys", "list", "--agent", AGENT),
            KEY_ROWS,
            [("GET", AGENT_KEYS)],
        ),
        (
            ("harnesses", "list"),
            [{"name": "aider", "description": "Edits code."}],
            [("GET", "harnesses")],
        ),
        (("compute", "list"), COMPUTE, [("GET", "compute")]),
    ],
    ids=lambda value: (
        " ".join(value[:2])
        if isinstance(value, tuple) and isinstance(value[0], str)
        else ""
    ),
)
def test_json_is_arenas_reply_from_one_request(
    arena: FakeArena,
    args: tuple[str, ...],
    reply: Any,
    requests: list[tuple[str, str]],
) -> None:
    result = arena.cli("--json", *args)

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == reply
    assert arena.paths() == requests


def test_compute_show_as_json_keeps_its_flat_capacity_and_why(
    arena: FakeArena,
) -> None:
    result = arena.cli("--json", "compute", "show", "hosted")

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)[3] == {
        "shape": "b300x8",
        "displayName": "8\u00d7 B300",
        "gpuType": "l40s",
        "gpusPerNode": 4,
        "pricePerHour": 152.0,
        "available": False,
        "capacity": "none",
        "fit": None,
        "why": "None free.",
    }


def test_serving_fit_as_json_keeps_its_rows(arena: FakeArena) -> None:
    result = arena.cli("--json", *SERVING_FIT_ARGS)

    assert result.exit_code == 0, result.output
    rows = json.loads(result.stdout)
    assert rows[1] == {
        "compute": "hosted",
        "class": "l4x2",
        "hardware": "2\u00d7 L4",
        "gpuType": "l4",
        "fits": True,
        "cheapest": True,
        "smallest": True,
        "capacity": "free",
        "reason": None,
        "pricePerHour": 1.8,
    }
    assert [row.get("smallest") for row in rows[:3]] == [False, True, False]
    assert rows[3] == {
        "compute": "edge-serve",
        "reason": "Three GPUs don't split this model.",
    }
