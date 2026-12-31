# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""AF14.1260 customer copy, separate from the amount available for work."""

import json
from collections.abc import Callable, Iterator
from typing import Any

import httpx
import pytest

from agilerl.client import ArenaClient
from agilerl.exceptions import ArenaAPIError
from tests.test_cli_account_output import BALANCE, credits_with, printed
from tests.test_cli_agent_summary import SUMMARY, shown
from tests.test_cli_command_cleanup import AGENT, FakeArena, serve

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


def summary_with(arena: FakeArena, notice: dict[str, str]) -> str:
    """What ``arena agent summary`` prints when the credits tile carries ``notice``."""
    tiles = SUMMARY["tiles"]
    tile = {**tiles["credits"], "signupCredit": notice}
    return "\n".join(shown(arena, tiles={**tiles, "credits": tile}))


def refusal_with(arena: FakeArena, notice: dict[str, str]) -> str:
    """What a command prints when Arena refuses it for credit with ``notice``."""
    body = {
        "error": "insufficient_credit",
        "description": "Out of credit.",
        "signupCredit": notice,
    }
    arena.routes[("POST", f"agents/{AGENT}/deployments/current/start")] = lambda query: (
        402,
        body,
    )
    result = arena.agent("start")
    assert result.exit_code == 1, result.output
    assert "Out of credit." in result.output
    return result.output


NOTICED = pytest.mark.parametrize(
    "output", [summary_with, refusal_with], ids=["summary", "402"]
)
Output = Callable[[FakeArena, dict[str, str]], str]


@NOTICED
def test_a_suspended_marketplace_buyer_is_offered_no_paid_credit(
    arena: FakeArena, notice: dict[str, str], output: Output
) -> None:
    """MKT39z review, finding 3."""
    arena.routes[("GET", "billing/balance")] = {
        **BALANCE,
        "billingMode": "aws",
        "subscriptionSuspended": True,
    }

    assert "paid credit" not in output(arena, notice)


def test_a_summary_that_says_the_buyer_is_suspended_offers_no_paid_credit(
    arena: FakeArena, notice: dict[str, str]
) -> None:
    """MKT39z part 3 gate. The credits tile itself says so, with no balance to read."""
    tiles = SUMMARY["tiles"]
    tile = {
        **tiles["credits"],
        "signupCredit": notice,
        "billingMode": "aws",
        "subscriptionSuspended": True,
    }

    lines = shown(arena, tiles={**tiles, "credits": tile})

    assert "paid credit" not in "\n".join(lines)


@NOTICED
def test_a_prepaid_buyer_still_sees_the_signup_notice(
    arena: FakeArena, notice: dict[str, str], output: Output
) -> None:
    """MKT39z review, finding 3."""
    arena.routes[("GET", "billing/balance")] = BALANCE

    assert notice["message"] in output(arena, notice)


@NOTICED
@pytest.mark.parametrize("status", [429, 500])
def test_a_failed_balance_read_keeps_the_signup_notice_without_a_retry(
    arena: FakeArena,
    notice: dict[str, str],
    output: Output,
    status: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MKT39z review, findings 1 and 4."""
    monkeypatch.setattr("agilerl.client.time.sleep", lambda seconds: None)
    body = {"error": "unavailable", "description": "Down."}
    arena.routes[("GET", "billing/balance")] = lambda query: (status, body)

    assert notice["message"] in output(arena, notice)
    assert [path for _, path, _, _ in arena.calls].count("billing/balance") == 1


@pytest.fixture
def balance_limits(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """The timeouts of each balance read, none of which gets an answer."""
    limits: list[dict[str, Any]] = []
    real_handle = httpx.HTTPTransport.handle_request

    def slow_balance(
        transport: httpx.HTTPTransport, request: httpx.Request
    ) -> httpx.Response:
        if request.url.path.endswith("/billing/balance"):
            limits.append(request.extensions["timeout"])
            message = "timed out"
            raise httpx.ReadTimeout(message, request=request)
        return real_handle(transport, request)

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", slow_balance)
    return limits


@NOTICED
def test_a_slow_balance_read_gives_up_within_five_seconds(
    arena: FakeArena,
    notice: dict[str, str],
    output: Output,
    balance_limits: list[dict[str, Any]],
) -> None:
    """MKT39z review, finding 4. The balance route can itself wait 2 seconds for Stripe."""
    assert notice["message"] in output(arena, notice)
    [limit] = balance_limits
    assert (limit["connect"], limit["read"]) == (1, 4)


def test_a_slow_balance_read_keeps_a_shorter_client_timeout(
    arena: FakeArena, notice: dict[str, str], balance_limits: list[dict[str, Any]]
) -> None:
    """MKT39z review, finding 4."""
    tiles = SUMMARY["tiles"]
    tile = {**tiles["credits"], "signupCredit": notice}
    arena.routes[("GET", "agents/summary")] = {
        **SUMMARY,
        "tiles": {**tiles, "credits": tile},
    }
    lines = printed(arena, "--timeout", "2", "agent", "summary")
    assert notice["message"] in "\n".join(lines)
    [limit] = balance_limits
    assert (limit["connect"], limit["read"]) == (1, 2)
