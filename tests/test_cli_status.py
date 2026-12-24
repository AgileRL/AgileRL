# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""The status box's live row and next step say whether callers reach the live deployment, as Arena says."""

from __future__ import annotations

import httpx

from agilerl.cli_status import live_row, read_status
from agilerl.client import ArenaClient
from agilerl.config import save_agent
from agilerl.journey import next_step

DEPLOYMENT = {
    "modelVersionId": "01M9GAHVHDQZVN1M3XCMH0259N",
    "compute": "lab-gcp",
    "phase": "Serving",
    "reachable": True,
    "unreachableReason": None,
}


def test_a_reachable_deployment_shows_its_phase() -> None:
    assert live_row(DEPLOYMENT) == "01M9GAHVHDQZVN1M3XCMH0259N · lab-gcp · Serving"


def test_an_unreachable_deployment_shows_why() -> None:
    unreachable = {
        **DEPLOYMENT,
        "reachable": False,
        "unreachableReason": "The cluster's edge has no public address.",
    }

    assert live_row(unreachable) == (
        "01M9GAHVHDQZVN1M3XCMH0259N · lab-gcp · Serving, not reachable: "
        "The cluster's edge has no public address."
    )


def test_the_status_box_next_step_does_not_invite_calls_it_cannot_reach() -> None:
    agent = "01M9GAHVHDQZVN1M3XCMH0259P"
    unreachable = {
        **DEPLOYMENT,
        "reachable": False,
        "unreachableReason": "The cluster's edge has no public address.",
    }
    answers = {
        "/api/users/me": {"username": "dana"},
        "/api/users/me/orgs": [{"name": "Acme", "isCurrent": True}],
        f"/api/agents/{agent}": {"name": "support-bot", "deployment": unreachable},
    }

    def answer(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=answers[request.url.path])

    client = ArenaClient(api_key="cli-key", base_url="https://arena.test")
    client.http = httpx.Client(
        base_url="https://arena.test/api", transport=httpx.MockTransport(answer)
    )
    save_agent(agent)

    rows, state = read_status(client, online=True)

    assert rows["live"].endswith(
        "Serving, not reachable: The cluster's edge has no public address."
    )
    assert state is not None
    step = next_step(state)
    assert step.commands == ("arena agent show",)
    assert "The cluster's edge has no public address." in step.title
