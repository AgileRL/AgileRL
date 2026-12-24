# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""Where a user is in the agent journey, the command that comes next, and when to welcome them."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class JourneyState:
    """What bare ``arena`` knows about the user's progress."""

    signed_in: bool
    # The current agent's id.
    agent: str | None = None
    # The live deployment's phase (Serving, Stopped, ...); None means never deployed.
    serving: str | None = None
    # Why callers can't reach the live deployment though it serves, as Arena says; None when they can.
    unreachable_reason: str | None = None


@dataclass(frozen=True)
class NextStep:
    """The next thing to do: one line of copy and the commands to run, in order."""

    title: str
    commands: tuple[str, ...]


def next_step(state: JourneyState) -> NextStep:
    """The commands that move the user on from *state*.

    :param state: Where the user is.
    :return: The next step.
    """
    if not state.signed_in:
        return NextStep("sign in", ("arena login",))
    if state.agent is None:
        return NextStep(
            "create or select an agent",
            ("arena agent create -f agent.yaml", "arena agent use NAME"),
        )
    if state.serving is None:
        return NextStep("deploy the agent", ("arena agent deploy",))
    if state.serving == "Stopped":
        return NextStep("start the stopped deployment", ("arena agent start",))
    if state.serving == "Serving" and state.unreachable_reason:
        return NextStep(
            f"requests cannot reach the deployment yet. {state.unreachable_reason} Fix the cluster edge, then check status",
            ("arena agent show",),
        )
    if state.serving == "Serving":
        return NextStep(
            "call the agent using an agent key from the UI, then inspect its live traces",
            (
                "arena agent endpoint",
                "arena agent datasets preview traffic",
                "arena agent train -f run.yaml --quote",
            ),
        )
    return NextStep(
        f"deployment is {state.serving}; check status", ("arena agent show",)
    )


def show_welcome(
    welcomed: bool, logged_in_now: bool, interactive: bool, as_json: bool
) -> bool:
    """Whether to show the welcome screen.

    :param welcomed: The welcome was already shown on this machine.
    :param logged_in_now: ``arena login`` just succeeded.
    :param interactive: Stdout is a terminal.
    :param as_json: The command prints for a program: JSON or compact text.
    :return: ``True`` to show it.
    """
    if as_json or not interactive:
        return False
    return logged_in_now or not welcomed
