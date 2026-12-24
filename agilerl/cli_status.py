# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""The status box bare ``arena`` prints, and the welcome screen built from it."""

from __future__ import annotations

import sys
from typing import Any
from urllib.parse import urlsplit

import click
from rich import box
from rich.console import Group
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table

from agilerl import console
from agilerl.cli_common import (
    Settings,
    agent_id,
    agent_path,
    arena,
    current_organization,
)
from agilerl.client import ArenaClient
from agilerl.client_version import __version__
from agilerl.config import current_agent, mark_welcomed, welcomed
from agilerl.exceptions import (
    ArenaConfigError,
    ArenaNotFoundError,
    ArenaRouteMissingError,
    ArenaValidationError,
)
from agilerl.journey import JourneyState, next_step, show_welcome
from agilerl.output import emit_result, json_output_enabled, output_mode, print_lines

BOX_WIDTH = 62


def phase_text(deployment: dict[str, Any]) -> str:
    """The deployment's phase, with why callers can't reach it when Arena says they can't.

    :param deployment: A deployment view.
    :return: ``Serving``, or ``Serving, not reachable. <reason>``.
    """
    reason = deployment.get("unreachableReason")
    phase = deployment["phase"]
    return f"{phase}, not reachable: {reason}" if reason else phase


def live_row(deployment: dict[str, Any]) -> str:
    """The live deployment as ``version · compute · phase``.

    :param deployment: The agent's live deployment.
    :return: Its row.
    """
    parts = (
        deployment.get("modelVersionId"),
        deployment.get("compute"),
        phase_text(deployment),
    )
    return " · ".join(str(part) for part in parts if part)


def read_status(
    client: ArenaClient, online: bool
) -> tuple[dict[str, str], JourneyState | None]:
    """The box's rows and the journey state, from Arena when signed in and *online*.

    :param client: The client.
    :param online: Ask Arena; else only what is stored on this machine.
    :return: The rows, and the state, or ``None`` when it isn't known.
    """
    server = urlsplit(client.base_url).netloc
    if not client.api_key:
        return {"server": server}, JourneyState(signed_in=False)
    agent = current_agent()
    rows: dict[str, str] = {}
    state: JourneyState | None = None if agent else JourneyState(signed_in=True)
    if online:
        rows["signed in"] = client.request("GET", "users/me")["username"]
        rows["org"] = (current_organization(client) or {}).get("name", "")
    rows["agent"] = agent or ""
    if online and agent:
        try:
            agent = agent_id(client, agent)
            view = client.request("GET", agent_path(agent))
        except ArenaRouteMissingError:
            pass
        except ArenaConfigError as exc:
            # A name this server can't look up yet is shown as given.
            if not isinstance(exc.__cause__, ArenaRouteMissingError):
                rows["agent"] = f"{agent} (not found)"
                state = JourneyState(signed_in=True)
        except (ArenaNotFoundError, ArenaValidationError):
            # Deleted, archived, in another org, or a name no agent has.
            rows["agent"] = f"{agent} (not found)"
            state = JourneyState(signed_in=True)
        else:
            deployment = view.get("deployment")
            rows["agent"] = view["name"]
            rows["live"] = live_row(deployment) if deployment else ""
            state = JourneyState(
                signed_in=True,
                agent=agent,
                serving=deployment["phase"] if deployment else None,
                unreachable_reason=(deployment or {}).get("unreachableReason"),
            )
    rows["server"] = server
    return {k: v for k, v in rows.items() if v}, state


def print_status(settings: Settings, welcome: bool, online: bool = True) -> None:
    """Print the status box and the next step; compact output has no box, and JSON is one document of both.

    :param settings: The root options.
    :param welcome: Head the box with the welcome line.
    :param online: Ask Arena for the rows; else only what is stored here.
    """
    with arena(settings) as client:
        rows, state = read_status(client, online)
    step = next_step(state) if state else None
    if json_output_enabled():
        emit_result({**rows, "next": list(step.commands) if step else []})
        return
    heading = "Next:"
    if output_mode() == "compact":
        print_lines(rows.items())
    else:
        print_box(rows, welcome)
        heading = click.style(heading, bold=True)
    if step:
        click.echo(f"\n{heading} {step.title}")
        for command in step.commands:
            click.echo(f"  {command}")
    click.echo("\nRun 'arena agent --help' for all agent commands.")


def print_box(rows: dict[str, str], welcome: bool) -> None:
    """Print the status box.

    :param rows: Its rows.
    :param welcome: Head it with the welcome line.
    """
    heading = Table.grid(expand=True)
    heading.add_column()
    heading.add_column(justify="right", style="dim")
    title = "✻ Welcome to AgileRL Arena" if welcome else "AgileRL Arena"
    heading.add_row(f"[bold]{title}[/bold]", f"agilerl {__version__}")
    fields = Table.grid(padding=(0, 2))
    fields.add_column(style="dim")
    fields.add_column()
    for name, value in rows.items():
        fields.add_row(f"  {name}", escape(value))
    console.print(
        Panel(
            Group(heading, "", fields),
            box=box.ROUNDED,
            width=min(BOX_WIDTH, console.width),
        )
    )


def welcome(settings: Settings, logged_in_now: bool, online: bool) -> bool:
    """Show the welcome screen when it is due, and record that it was shown.

    :param settings: The root options.
    :param logged_in_now: ``arena login`` just succeeded.
    :param online: Ask Arena for the rows; else only what is stored here.
    :return: ``True`` when it was shown.
    """
    if not show_welcome(
        welcomed(), logged_in_now, sys.stdout.isatty(), output_mode() != "table"
    ):
        return False
    print_status(settings, welcome=True, online=online)
    mark_welcomed()
    return True
