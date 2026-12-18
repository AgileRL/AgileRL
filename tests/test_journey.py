# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""Bare ``arena`` names the next command for each stage of the journey, and the welcome shows when it should."""

from __future__ import annotations

from agilerl.journey import JourneyState, next_step, show_welcome


def test_signed_out_next_step_is_login() -> None:
    assert next_step(JourneyState(signed_in=False)).commands == ("arena login",)


def test_signed_out_wins_over_a_running_agent() -> None:
    state = JourneyState(signed_in=False, agent="support-bot", serving="Serving")
    assert next_step(state).commands == ("arena login",)


def test_no_current_agent_next_step_is_create_or_use() -> None:
    assert next_step(JourneyState(signed_in=True)).commands == (
        "arena agent create -f agent.yaml",
        "arena agent use NAME",
    )


def test_never_deployed_next_step_is_deploy() -> None:
    state = JourneyState(signed_in=True, agent="support-bot")
    assert next_step(state).commands == ("arena agent deploy",)


def test_stopped_next_step_is_start() -> None:
    state = JourneyState(signed_in=True, agent="support-bot", serving="Stopped")
    assert next_step(state).commands == ("arena agent start",)


def test_running_next_steps_are_endpoint_live_traces_and_quote_train() -> None:
    state = JourneyState(signed_in=True, agent="support-bot", serving="Serving")
    assert next_step(state).commands == (
        "arena agent endpoint",
        "arena agent datasets preview traffic",
        "arena agent train -f run.yaml --quote",
    )


def test_serving_but_unreachable_next_step_is_show_with_why() -> None:
    state = JourneyState(
        signed_in=True,
        agent="support-bot",
        serving="Serving",
        unreachable_reason="The cluster's edge has no public address.",
    )
    step = next_step(state)
    assert step.commands == ("arena agent show",)
    assert "The cluster's edge has no public address." in step.title


def test_pending_next_step_is_show() -> None:
    state = JourneyState(signed_in=True, agent="support-bot", serving="pending")
    assert next_step(state).commands == ("arena agent show",)


def test_failed_next_step_is_show() -> None:
    state = JourneyState(signed_in=True, agent="support-bot", serving="failed")
    assert next_step(state).commands == ("arena agent show",)


def test_welcome_shows_on_first_run() -> None:
    assert (
        show_welcome(
            welcomed=False, logged_in_now=False, interactive=True, as_json=False
        )
        is True
    )


def test_welcome_shows_after_login_when_already_welcomed() -> None:
    assert (
        show_welcome(welcomed=True, logged_in_now=True, interactive=True, as_json=False)
        is True
    )


def test_welcome_does_not_show_once_welcomed() -> None:
    assert (
        show_welcome(
            welcomed=True, logged_in_now=False, interactive=True, as_json=False
        )
        is False
    )


def test_welcome_never_shows_with_json() -> None:
    assert (
        show_welcome(welcomed=False, logged_in_now=True, interactive=True, as_json=True)
        is False
    )


def test_welcome_never_shows_without_a_terminal() -> None:
    assert (
        show_welcome(
            welcomed=False, logged_in_now=True, interactive=False, as_json=False
        )
        is False
    )
