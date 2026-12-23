# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""``arena agent keys``: agent keys, and the browser sign-in that mints them."""

from __future__ import annotations

import socket
from datetime import datetime, timedelta, timezone

import click
import httpx

from agilerl import error_console
from agilerl.auth import browser_sign_in, login_server
from agilerl.choices import find_row, is_ulid
from agilerl.cli_common import (
    Settings,
    agent_command,
    agent_path,
    arena,
    confirm,
    yes_option,
)
from agilerl.client import ArenaClient, http_timeout, response_error
from agilerl.exceptions import (
    ArenaAPIError,
    ArenaAuthError,
    ArenaConfigError,
    ArenaNotFoundError,
)
from agilerl.formatting import moment
from agilerl.harness_connect import AGENT_KEY_ENV
from agilerl.output import emit_done, emit_result, emit_rows, json_output_enabled

timeout_option = click.option(
    "--timeout",
    "wait",
    type=click.IntRange(1),
    default=300,
    show_default=True,
    help="Seconds to wait for the browser sign-in.",
)


def check_agent_key(url: str, key: str, harness: str, timeout: float | None) -> None:
    """Ask the agent's ``/v1/models`` whether it takes *key*.

    :param url: The agent's URL.
    :param key: The agent key.
    :param harness: The harness, named in the fix for a refused key.
    :param timeout: Seconds to wait, or ``None`` for the defaults.
    :raises ArenaAuthError: The key is refused (401) or not this agent's (403).
    :raises ArenaAPIError: The agent can't be reached or isn't serving.
    """
    try:
        response = httpx.get(
            f"{url}/v1/models",
            headers={"Authorization": f"Bearer {key}"},
            timeout=http_timeout(timeout),
        )
    except httpx.HTTPError as exc:
        msg = f"Could not reach the agent at {url}: {exc}. An agent on your own cluster answers only inside your network."
        raise ArenaAPIError(msg) from exc
    if response.status_code == httpx.codes.UNAUTHORIZED:
        msg = (
            "The agent key was refused: it is revoked, expired or not this agent's. "
            f"Make one with 'arena agent connect {harness} --new-key'."
        )
        raise ArenaAuthError(msg)
    if response.status_code == httpx.codes.FORBIDDEN:
        msg = "The key belongs to another agent, or is a CLI key."
        raise ArenaAuthError(msg)
    if response.is_error:
        raise response_error(response.status_code, response.text)


@click.group("keys")
def keys_group() -> None:
    """Agent keys, for calling the agent's URL. Rotate them in the Arena UI."""


@keys_group.command("create")
@click.option(
    "--label",
    default=None,
    help="The key's label; default: cli and this machine's name.",
)
@click.option(
    "--expires-in",
    type=click.IntRange(1),
    default=None,
    help="Days until the key expires; default: never.",
)
@timeout_option
@agent_command
@click.pass_obj
def keys_create(
    settings: Settings,
    agent: str,
    label: str | None,
    expires_in: int | None,
    wait: int,
) -> None:
    """Make an agent key through a browser sign-in and print it once, on stdout. Nothing is stored."""
    with arena(settings) as client:
        created = create_agent_key(
            client,
            settings,
            agent,
            label or f"cli {socket.gethostname()}",
            expires_in,
            wait,
        )
    if json_output_enabled():
        emit_result(created)
    else:
        show_created_key(created)


def create_agent_key(
    client: ArenaClient,
    settings: Settings,
    agent: str,
    label: str,
    expires_in: int | None,
    wait: int,
) -> dict:
    """Make one of the agent's keys with a browser sign-in's token, never the CLI key, which can't mint keys.

    :param client: The client.
    :param settings: The root options, for ``--keycloak-url``.
    :param agent: The agent's id.
    :param label: The key's label.
    :param expires_in: Days until it expires, or ``None`` for never.
    :param wait: Seconds to wait for the sign-in.
    :return: The created key, with its ``token``.
    :raises ArenaConfigError: When the sign-in's organization isn't the agent's (404).
    """
    body = {"label": label}
    if expires_in is not None:
        expires = datetime.now(timezone.utc) + timedelta(days=expires_in)
        body["expiresAt"] = expires.isoformat(timespec="seconds")
    base_url = login_server(client.base_url)
    with browser_sign_in(base_url, settings.keycloak_url, wait) as token:
        try:
            return client.request(
                "POST", agent_path(agent, "keys"), json=body, bearer=token
            )
        except ArenaNotFoundError as exc:
            msg = (
                f"{exc.detail} The browser sign-in acts in your account's current organization, "
                "which isn't this agent's. Switch with 'arena org use' or in the web app."
            )
            raise ArenaConfigError(msg) from exc


def show_created_key(created: dict) -> None:
    """Print a new key's token alone on stdout, and what it is on stderr.

    :param created: The created key.
    """
    click.echo(created["token"])
    error_console.print(
        f"Made agent key {created['label']} (ending {created['secretLastFour']}, id {created['id']}).",
        markup=False,
        soft_wrap=True,
    )
    error_console.print(
        f"Set it with: export {AGENT_KEY_ENV}=<the key above>",
        markup=False,
        soft_wrap=True,
    )


@keys_group.command("list")
@agent_command
@click.pass_obj
def keys_list(settings: Settings, agent: str) -> None:
    """List the agent's keys (never their secrets)."""
    with arena(settings) as client:
        keys = client.request("GET", agent_path(agent, "keys"))
    emit_rows(
        keys,
        keys,
        {
            "Label": lambda key: key["label"] or key["id"],
            "Last four": lambda key: key["secretLastFour"],
            "Created": lambda key: moment(key["createdAt"]),
            "Revoked": lambda key: moment(key["revokedAt"]),
        },
    )


@keys_group.command("revoke")
@click.argument("key")
@yes_option
@agent_command
@click.pass_obj
def keys_revoke(settings: Settings, agent: str, key: str, yes: bool) -> None:
    """Revoke KEY (its label or id); callers using it are refused at once."""
    with arena(settings) as client:
        path = agent_path(agent, "keys", key_id(client, agent, key))
        confirm(f"Revoke key {key}?", yes)
        client.request("DELETE", path)
    emit_done(f"Revoked {key}.", revoked=key)


def key_id(client: ArenaClient, agent: str, key: str) -> str:
    """The id of one of the agent's live keys, from its id or label.

    A rotated key keeps its label, so revoked and expired keys are left out.

    :param client: The client.
    :param agent: The agent's id.
    :param key: The key's id or label.
    :return: The id.
    :raises ArenaConfigError: No live key has the label, or several do.
    """
    if is_ulid(key):
        return key
    now = datetime.now(timezone.utc)
    live = [
        row
        for row in client.request("GET", agent_path(agent, "keys"))
        if row["revokedAt"] is None
        and (
            row["expiresAt"] is None
            # Python 3.10's fromisoformat doesn't read a trailing Z.
            or datetime.fromisoformat(row["expiresAt"].replace("Z", "+00:00")) > now
        )
    ]
    return find_row(key, live, "label", "key")["id"]
