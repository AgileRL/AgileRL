# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""AF14.1260 customer copy, separate from the amount available for work."""

import json
from collections.abc import Iterator

import pytest

from agilerl.client import ArenaClient
from agilerl.exceptions import ArenaAPIError
from tests.test_cli_account_output import BALANCE, credits_with, printed
from tests.test_cli_agent_summary import SUMMARY, shown
from tests.test_cli_command_cleanup import FakeArena, serve

PENDING = (
    "We're checking your $100 signup credit. This usually takes one working day. "
    "You can add paid credit now in Settings → Billing → Add credits."
)
DECLINED = (
    "Signup credit isn't available. You can add paid credit in Settings → Billing "
    "or contact support."
)


@pytest.fixture(params=["pending", "declined"])
def notice(request: pytest.FixtureRequest) -> dict[str, str]:
    return {
        "status": request.param,
        "message": PENDING if request.param == "pending" else DECLINED,
        "organizationId": "01M9GAHVHDQZVN1M3XCMH0259N",
        "billingUrl": "/settings?tab=billing",
    }


@pytest.fixture
def arena() -> Iterator[FakeArena]:
    yield from serve(FakeArena())


def test_credits_after_a_purchase_show_the_notice_separately(
    arena: FakeArena, notice: dict[str, str]
) -> None:
    balance = {**BALANCE, "balanceUsd": 25.0, "signupCredit": notice}
    arena.routes[("GET", "billing/balance")] = balance
    assert json.loads("\n".join(printed(arena, "--json", "credits"))) == balance
    lines = printed(arena, "credits")
    assert "balance: $25.00" in lines
    assert notice["message"] in "\n".join(lines)


def test_credits_hide_the_signup_notice_for_a_snowflake_buyer(
    arena: FakeArena, notice: dict[str, str]
) -> None:
    lines = credits_with(arena, billingMode="snowflake", signupCredit=notice)
    assert "billing: Snowflake Marketplace" in lines
    assert notice["message"] not in "\n".join(lines)


def test_agent_summary_explains_unavailable_signup_credit(
    arena: FakeArena, notice: dict[str, str]
) -> None:
    tiles = SUMMARY["tiles"]
    tile = {**tiles["credits"], "signupCredit": notice}
    arena.routes[("GET", "agents/summary")] = {
        **SUMMARY,
        "tiles": {**tiles, "credits": tile},
    }
    assert notice["message"] in "\n".join(printed(arena, "agent", "summary"))


def test_agent_summary_hides_the_signup_notice_for_an_invoiced_buyer(
    arena: FakeArena, notice: dict[str, str]
) -> None:
    tiles = SUMMARY["tiles"]
    tile = {**tiles["credits"], "invoiced": True, "signupCredit": notice}
    lines = shown(arena, tiles={**tiles, "credits": tile})
    assert "runway: invoiced (not paid from credits)" in lines
    assert notice["message"] not in "\n".join(lines)


@pytest.mark.usefixtures("arena_home")
def test_sdk_insufficient_credit_keeps_the_error_and_explains_the_award(
    arena: FakeArena,
    notice: dict[str, str],
) -> None:
    body = {
        "error": "insufficient_credit",
        "description": "Out of credit.",
        "signupCredit": notice,
    }
    balance = {
        **BALANCE,
        "balanceUsd": 0.0,
        "creditState": "never_funded",
        "neverFundedReason": "no_grant",
        "signupCredit": notice,
    }
    arena.routes[("GET", "billing/balance")] = balance
    arena.routes[("POST", "agents/a/training-runs")] = lambda query: (402, body)
    with ArenaClient(base_url=arena.url, api_key="test") as client:
        assert client.request("GET", "billing/balance") == balance
        with pytest.raises(ArenaAPIError, match="Out of credit") as error:
            client.request("POST", "agents/a/training-runs", json={})
    assert notice["message"] in str(error.value)
