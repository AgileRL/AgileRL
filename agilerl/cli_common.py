# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""What every command shares: the root options, the client and the current agent."""

from __future__ import annotations

import functools
import os
import shlex
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TypeVar, cast

import click
import httpx
import yaml
from click.core import ParameterSource
from rich.markup import escape

from agilerl import error_console
from agilerl.choices import (
    default_target_choice,
    find_row,
    is_ulid,
    live_keys,
    must_confirm,
    pick_target,
    target_choices,
    trace_window,
)
from agilerl.cli_data_views import shared_with
from agilerl.client import ArenaClient, auth_header, segment
from agilerl.config import AGENT_ENV, resolve_agent, saved_agent, saved_agent_name
from agilerl.exceptions import (
    ArenaAPIError,
    ArenaConfigError,
    ArenaError,
    ArenaRouteMissingError,
    ArenaValidationError,
    error_message,
)
from agilerl.formatting import money, printable
from agilerl.manifest_flags import (
    bundled_schema,
    cached_schema,
    click_option,
    field_options,
    is_schema,
    store_schema,
)
from agilerl.output import (
    Columns,
    emit_done,
    emit_result,
    emit_rows,
    handle_error,
    json_output_enabled,
    print_text,
)
from agilerl.web_links import print_open

F = TypeVar("F", bound=Callable[..., Any])
# What date flags such as --from and --to take; read as UTC.
DATE_FORMATS = ["%Y-%m-%d", "%Y-%m-%dT%H:%M", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%dT%H:%M:%SZ"]


class SectionedGroup(click.Group):
    """A group whose help lists its commands under journey-ordered headings, then any others."""

    def __init__(
        self,
        *args: Any,
        sections: tuple[tuple[str, tuple[str, ...]], ...],
        **kwargs: Any,
    ) -> None:
        """Build the group.

        :param sections: Each heading with its command names, in order. A
            command added under another name shows as that name's alias.
        """
        super().__init__(*args, **kwargs)
        self.sections = sections
        self.listed = {name for _, names in sections for name in names}

    def format_commands(
        self, ctx: click.Context, formatter: click.HelpFormatter
    ) -> None:
        """Write each section's commands with their short help.

        :param ctx: Click's context.
        :param formatter: Where help is written.
        """
        others = [
            name
            for name, command in self.commands.items()
            if name not in self.listed and not command.hidden
        ]
        sections = [
            (title, [name for name in names if not self.commands[name].hidden])
            for title, names in self.sections
        ]
        if others:
            sections.append(("Other", others))
        widest = max((len(name) for _, names in sections for name in names), default=0)
        limit = formatter.width - 6 - widest
        for title, names in sections:
            if not names:
                continue
            rows = [
                (
                    name,
                    f"Alias for '{self.commands[name].name}'."
                    if self.commands[name].name != name
                    else self.commands[name].get_short_help_str(limit),
                )
                for name in names
            ]
            with formatter.section(title):
                formatter.write_dl(rows)


class RootGroup(SectionedGroup):
    """The ``arena`` group: any Arena error a command lets out is printed, and a root option given too late is named."""

    def invoke(self, ctx: click.Context) -> object:
        """Run the command.

        :param ctx: Click's context.
        :return: What the command returned.
        :raises click.UsageError: For a root option given after the command.
        """
        try:
            return super().invoke(ctx)
        except ArenaError as exc:
            handle_error(exc)
        except click.NoSuchOption as exc:
            # An eager option, --version, stops there, so it goes before no command.
            misplaced = next(
                (
                    param
                    for param in self.params
                    if not param.is_eager and exc.option_name in param.opts
                ),
                None,
            )
            if misplaced is None or exc.ctx is None:
                raise
            _, _, command = exc.ctx.command_path.partition(" ")
            takes_value = isinstance(misplaced, click.Option) and not misplaced.is_flag
            shown = exc.option_name + (" VALUE" if takes_value else "")
            msg = f"{exc.option_name} must be placed before the command: arena {shown} {command}"
            raise click.UsageError(msg, exc.ctx) from exc


@dataclass(frozen=True)
class Settings:
    """The root command's options."""

    api_key: str | None
    base_url: str | None
    keycloak_url: str | None
    # Pass it to httpx through http_timeout: a bare None there means no limit.
    timeout: float | None


def hide_summary_signup_credit(client: ArenaClient, tile: dict) -> bool:
    """Let the shared credit formatter filter pending notices even during suspension.

    :param client: The command's client.
    :param tile: The summary's credits tile.
    :return: Whether to omit the signup notice before formatting.
    """
    return (
        not tile["invoiced"]
        and not tile.get("pendingSubscription")
        and hide_signup_credit(client, tile)
    )


def hide_signup_credit(client: ArenaClient, reply: dict) -> bool:
    """Check suspension only for a signup notice that would offer paid credit.

    :param client: The command's client.
    :param reply: A summary credit tile or a work refusal.
    :return: Whether to omit the notice.
    """
    if not reply.get("signupCredit"):
        return False
    if "subscriptionSuspended" in reply:
        return reply["subscriptionSuspended"] is True
    try:
        # Allow up to 1s to connect and 4s to read, without the SDK's 429 retries.
        response = client.http.get(
            "billing/balance",
            headers=auth_header(client.api_key),
            timeout=httpx.Timeout(
                min(client.timeout, 4), connect=min(client.timeout, 1)
            ),
            follow_redirects=False,
        )
        response.raise_for_status()
        balance = response.json()
    except (ArenaError, httpx.HTTPError, ValueError):
        return False
    return isinstance(balance, dict) and balance.get("subscriptionSuspended") is True


@contextmanager
def arena(settings: Settings) -> Iterator[ArenaClient]:
    """A client for one command; an Arena error is printed and the command exits 1.

    :param settings: The root options.
    :return: The client.
    """
    client = ArenaClient(
        api_key=settings.api_key, base_url=settings.base_url, timeout=settings.timeout
    )
    try:
        yield client
    except ArenaAPIError as exc:
        if exc.status_code == 402 and exc.body and hide_signup_credit(client, exc.body):
            handle_error(
                ArenaAPIError(error_message(exc.body), exc.status_code, exc.body)
            )
        handle_error(exc)
    except Exception as exc:
        handle_error(exc)
    finally:
        client.close()


def call(settings: Settings, method: str, path: str, **kwargs: Any) -> None:
    """Send one request and print its result.

    :param settings: The root options.
    :param method: HTTP method.
    :param path: Path under ``/api``.
    :param kwargs: Forwarded to :meth:`ArenaClient.request`.
    """
    with arena(settings) as client:
        emit_result(client.request(method, path, **kwargs))


def current_organization(client: ArenaClient) -> dict | None:
    """Return the organization the client's CLI key acts in: its user's current one (not so for a partner key).

    :param client: The client.
    :return: That organization's row of ``users/me/orgs``, or ``None``.
    """
    orgs = client.request("GET", "users/me/orgs")
    return next((org for org in orgs if org["isCurrent"]), None)


def agent_path(agent: str, *parts: str) -> str:
    """The path of the agent's route *parts*, each part one segment.

    :param agent: The agent's id.
    :param parts: The route's segments, e.g. ``"deployments", "current", "stop"``.
    :return: ``agents/{agent}/{part}/...``, percent-encoded.
    """
    return "/".join(segment(part) for part in ("agents", agent, *parts))


def is_interactive() -> bool:
    """Whether a person is at a terminal to answer.

    :return: ``True`` when stdin and stdout are terminals.
    """
    return sys.stdin.isatty() and sys.stdout.isatty()


def yes_option(func: F) -> F:
    """Add ``--yes/-y``, to skip confirmation.

    :param func: The command callback; it takes ``yes: bool``.
    :return: The decorated callback.
    """
    return click.option("--yes", "-y", is_flag=True, help="Skip confirmation prompts.")(
        func
    )


def yes_unneeded_option(func: F) -> F:
    """Accept ``--yes/-y`` on a command that never asks, so a script can pass it everywhere.

    :param func: The command callback.
    :return: The decorated callback.
    """
    return click.option(
        "--yes",
        "-y",
        is_flag=True,
        expose_value=False,
        help="Accepted for script compatibility; this command does not prompt for confirmation.",
    )(func)


def window_options(end_flag: str) -> Callable[[F], F]:
    """Add ``--from`` and *end_flag*, a time range of a traces dataset in whole hours, and pass it as ``window``.

    :param end_flag: The flag for the range's end: ``--to``, or another where ``--to`` names something else.
    :return: A decorator; its callback takes ``window: TraceWindow | None``.
    """
    hour = click.DateTime(DATE_FORMATS)

    def decorate(func: F) -> F:
        @functools.wraps(func)
        def wrapper(
            *args: object,
            start: datetime | None,
            end: datetime | None,
            **kwargs: object,
        ) -> object:
            return func(*args, window=trace_window(start, end), **kwargs)

        end_option = click.option(
            end_flag,
            "end",
            type=hour,
            default=None,
            help="Include only conversations that started before this whole hour (UTC).",
        )
        start_option = click.option(
            "--from",
            "start",
            type=hour,
            default=None,
            help="Include only conversations that started at or after this whole hour (UTC), "
            f"e.g. 2026-12-01T09:00. Must be paired with {end_flag}.",
        )
        return cast("F", start_option(end_option(wrapper)))

    return decorate


def must_ask(yes: bool, question: str) -> bool:
    """Whether to ask before acting; with neither ``--yes`` nor a terminal, the command stops.

    :param yes: ``--yes`` was given.
    :param question: What it would ask.
    :return: ``True`` to ask.
    """
    try:
        return must_confirm(yes, is_interactive(), question)
    except ArenaConfigError as exc:
        handle_error(exc)


def confirm(question: str, yes: bool) -> None:
    """Ask *question* unless ``--yes``; stop the command on no, or with no terminal.

    :param question: What to ask.
    :param yes: ``--yes`` was given.
    """
    if must_ask(yes, question):
        click.confirm(question, abort=True)


def confirmed(body: dict, price: float) -> dict:
    """*body* confirming the hourly price Arena named.

    :param body: The request body.
    :param price: The 409's ``pricePerHourUsd``.
    :return: A new body with ``confirmPricePerHourUsd``.
    """
    return {**body, "confirmPricePerHourUsd": price}


def unconfirmed_price(exc: ArenaValidationError) -> float | None:
    """The hourly price a 409 ``PriceNotConfirmed`` asks to confirm, else ``None``.

    :param exc: The refusal.
    :return: ``pricePerHourUsd``, or ``None`` for any other refusal.
    """
    body = exc.body or {}
    if (
        exc.status_code != httpx.codes.CONFLICT
        or body.get("error") != "PriceNotConfirmed"
    ):
        return None
    return body.get("pricePerHourUsd")


def unconfirmed_url_change(
    exc: ArenaValidationError,
) -> tuple[str | None, str | None] | None:
    """The URLs a 409 ``UrlChangeNotConfirmed`` names, else ``None``.

    :param exc: The refusal.
    :return: ``(currentUrl, newUrl)``, either ``None`` where nothing answers, or ``None`` for any other refusal.
    """
    body = exc.body or {}
    if (
        exc.status_code != httpx.codes.CONFLICT
        or body.get("error") != "UrlChangeNotConfirmed"
    ):
        return None
    return body.get("currentUrl"), body.get("newUrl")


def url_change_line(current: str | None, new: str | None) -> str:
    """What a swap that moves the agent's URL does to its callers.

    :param current: The URL callers use now, if any.
    :param new: The URL after the swap, if its new compute has one.
    :return: The line to print before asking.
    """
    if new is None:
        moved = (
            "The agent will move to a cluster with no published address, so it will "
            "have no URL until that cluster's edge is published."
        )
        return (
            f"{moved} Callers using {current} will no longer be able to reach it."
            if current
            else moved
        )
    if current is None:
        return f"The agent's URL will become {new}."
    return (
        f"The agent's URL will change from {current} to {new}. "
        f"Callers using {current} will no longer be able to reach it once {new} is active."
    )


def shorter_context_line(check: dict | None) -> str | None:
    """What a deploy's feature check says when the new version serves a shorter context.

    :param check: The reply's ``featureCheck``; ``None`` when Arena ran none.
    :return: The line to print, or ``None`` when the context is not shorter.
    """
    if check is None or "context" not in check["warnings"]:
        return None
    candidate = check["candidate"]["contextTokens"]
    current = check["current"]["contextTokens"]
    return (
        f"Requests over {candidate:,} tokens will be refused "
        f"(the live model takes {current:,}). "
        "To allow longer requests, deploy with --max-context-length and either "
        "--resource-class or --gpu-type (up to the base model's context limit). "
        "Otherwise, Arena may reuse the live engine, which rejects context overrides."
    )


def resend_confirming_price(
    client: ArenaClient,
    path: str,
    body: dict,
    refusal: ArenaValidationError,
    yes: bool,
) -> dict:
    """Ask for the price *refusal* names and POST *body* again confirming it.

    :param client: The client.
    :param path: The route.
    :param body: The request body.
    :param refusal: The 409 that answered *body*; any other than ``PriceNotConfirmed`` is raised.
    :param yes: Skip the question, not the price line.
    :return: The reply.
    """
    price = unconfirmed_price(refusal)
    if price is None:
        raise refusal
    print_text(f"This GPU deployment is billed at {money(price)} per hour.", err=True)
    confirm(f"Start billing at {money(price)} per hour?", yes)
    try:
        return client.request("POST", path, json=confirmed(body, price))
    except ArenaValidationError as moved:
        new_price = unconfirmed_price(moved)
        if new_price is None:
            raise
        msg = f"The hourly price changed to {money(new_price)} per hour. Run the command again to confirm."
        raise ArenaConfigError(msg) from moved


def post_confirming_price(
    client: ArenaClient, path: str, body: dict, yes: bool
) -> dict:
    """POST *body*, confirming a URL move and a GPU price as asked; print the reply's warnings and what callers lose.

    :param client: The client.
    :param path: The route.
    :param body: The request body.
    :param yes: Skip the questions, not the URL and price lines.
    :return: The reply.
    """
    try:
        reply = client.request("POST", path, json=body)
    except ArenaValidationError as exc:
        urls = unconfirmed_url_change(exc)
        if urls is None:
            reply = resend_confirming_price(client, path, body, exc, yes)
        else:
            print_text(url_change_line(*urls), err=True)
            confirm("Continue with this URL change?", yes)
            body = {**body, "confirmUrlChange": True}
            try:
                reply = client.request("POST", path, json=body)
            except ArenaValidationError as priced:
                reply = resend_confirming_price(client, path, body, priced, yes)
    for warning in reply.get("warnings", []):
        print_text(warning, err=True)
    check = reply.get("featureCheck")
    if check is not None and "images" in check["warnings"]:
        print_text(
            "This version does not support image inputs; the current deployment does.",
            err=True,
        )
    context = shorter_context_line(check)
    if context is not None:
        print_text(context, err=True)
    return reply


def follow_deployment(deployment_id: str) -> str:
    """How to see when a deployment serves.

    :param deployment_id: The deployment's id.
    :return: The sentence that names the command.
    """
    command = suggested("deployments", "show", deployment_id)
    return f"Run '{command}' to check when it is serving."


def emit_deployment(
    client: ArenaClient, agent: str, reply: dict, follow: str | None = None
) -> None:
    """Print the deployment revision a deploy, rollback or prompt change started, how to follow it and the agent's link; ``--json`` prints the reply.

    :param client: The client.
    :param agent: The agent's id.
    :param reply: The new deployment, or a swap that holds it as ``deployment``.
    :param follow: What to say after it; by default, how to see when it serves.
    """
    # A first deploy is the deployment itself; a swap holds it.
    deployment = reply.get("deployment", reply)
    if follow is None:
        follow = follow_deployment(deployment["id"])
    emit_done(
        f"Revision {deployment['revision']} is {deployment['phase']} on {deployment['compute']}. {follow}",
        **reply,
    )
    print_open(client, agent)


def choose_target(
    client: ArenaClient,
    flag: str | None,
    workload: str,
    agent_id: str | None = None,
) -> str:
    """The compute to run *workload* on: ``--compute``, else the only one, else the user's pick.

    :param client: The client, to read Arena's compute.
    :param flag: ``--compute``.
    :param workload: ``deploy`` or ``training``.
    :param agent_id: The agent's id, so Arena marks that agent's default compute.
    :return: The compute's name.
    """
    if flag:
        return flag
    compute = client.request("GET", "compute", params={"agentId": agent_id})
    name = pick_target(None, compute, workload, is_interactive())
    if name is None:
        choices = target_choices(compute, workload)
        default = (
            default_target_choice(compute, choices) if workload == "training" else None
        )
        name = click.prompt(
            "Compute",
            type=click.Choice(choices),
            default=default,
        )
    return name


# --help asks Arena for the current flags, but must not hang when it is unreachable.
HELP_SCHEMA_TIMEOUT_S = 3.0


def served_schema(
    settings: Settings | None, name: str, offline_ok: bool
) -> dict[str, Any]:
    """The manifest schema Arena serves, kept for next time; Arena is the one source of fields.

    :param settings: The root options, or ``None`` outside the ``arena`` group.
    :param name: ``agent`` or ``training``.
    :param offline_ok: For ``--help``: ask briefly, then fall back to the last served schema, else the bundled one.
    :return: The schema.
    """
    if settings is None:
        return cached_schema(name)
    try:
        with ArenaClient(
            api_key=settings.api_key,
            base_url=settings.base_url,
            timeout=HELP_SCHEMA_TIMEOUT_S if offline_ok else settings.timeout,
        ) as client:
            schema = client.request("GET", f"schemas/{name}")
    except ArenaError as exc:
        if offline_ok:
            return cached_schema(name)
        handle_error(exc)
    if not is_schema(schema):
        # A proxy's page or a broken reply; build the flags from what this CLI knows.
        return cached_schema(name)
    store_schema(name, schema)
    return schema


class ServedSchemaCommand(click.Command):
    """A command with one option per field of the training manifest schema Arena serves."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.own_params = list(self.params)
        self.params = self.schema_params(bundled_schema("training"))

    def parse_args(self, ctx: click.Context, args: list[str]) -> list[str]:
        """Rebuild the field options from Arena's schema, then parse.

        :param ctx: The command's context.
        :param args: The command line.
        :return: What is left unparsed.
        """
        offline_ok = any(arg in ctx.help_option_names for arg in args)
        schema = served_schema(ctx.find_object(Settings), "training", offline_ok)
        self.params = self.schema_params(schema)
        return super().parse_args(ctx, args)

    def schema_params(self, schema: dict[str, Any]) -> list[click.Parameter]:
        """The command's own options, then one per field of *schema* that doesn't reuse their names.

        :param schema: A manifest's JSON Schema.
        :return: The options.
        """
        # The callback's own arguments and --help can't be manifest fields.
        taken = {"settings", "agent", "help", "--help"}
        taken |= {p.name for p in self.own_params}
        taken |= {opt for p in self.own_params for opt in p.opts}
        params = list(self.own_params)
        for option in field_options(schema):
            if option.field in taken or option.flag in taken:
                continue
            taken |= {option.field, option.flag}
            params.append(click_option(option))
        return params


class CallbackWithoutSubcommand(click.Command):
    """Runs the command's callback only when no subcommand is named."""

    def invoke(self, ctx: click.Context) -> object:
        """Run the callback unless a subcommand was named.

        :param ctx: The command's context.
        :return: What the callback returned, or ``None``.
        :raises click.UsageError: If the command's own options precede a subcommand.
        """
        if ctx.invoked_subcommand is None:
            return super().invoke(ctx)
        # The callback doesn't run, so options given before the subcommand would be lost.
        given = [
            param.opts[0]
            for param in self.get_params(ctx)
            if param.name
            and ctx.get_parameter_source(param.name) is ParameterSource.COMMANDLINE
        ]
        if given:
            msg = f"Pass {', '.join(given)} after {ctx.invoked_subcommand}."
            raise click.UsageError(msg, ctx)
        return None


class ServedSchemaGroup(ServedSchemaCommand, click.Group, CallbackWithoutSubcommand):
    """A :class:`ServedSchemaCommand` with subcommands, which take none of its options."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, invoke_without_command=True, **kwargs)

    def parse_args(self, ctx: click.Context, args: list[str]) -> list[str]:
        """Parse without asking Arena for its schema when a subcommand is named.

        :param ctx: The command's context.
        :param args: The command line.
        :return: What is left unparsed.
        """
        if args and args[0] in self.commands:
            return click.Group.parse_args(self, ctx, args)
        return super().parse_args(ctx, args)


def page_options(command: Callable[..., None]) -> Callable[..., None]:
    """Add ``--cursor`` and ``--page-size`` to a list command.

    :param command: The command.
    :return: The command with both options.
    """
    page_size = click.option(
        "--page-size", type=click.IntRange(1, 200), default=None, help="Rows per page."
    )
    cursor = click.option(
        "--cursor", default=None, help="Pagination cursor returned by a previous page."
    )
    return cursor(page_size(command))


def emit_page(page: dict, rows_key: str) -> None:
    """Print one page of a list, then its next cursor when there is more; ``--json`` prints the page as Arena sent it.

    :param page: The list route's reply.
    :param rows_key: The field that holds the rows.
    """
    if json_output_enabled():
        emit_result(page)
        return
    emit_result(page[rows_key])
    print_next_cursor(page)


def emit_page_rows(page: dict, columns: Columns) -> None:
    """Print one page of a list in *columns*, then its next cursor when there is more; ``--json`` prints the page as Arena sent it.

    :param page: The list route's reply, its rows under ``items``.
    :param columns: The headings, and what each shows.
    """
    emit_rows(page, page["items"], columns)
    if not json_output_enabled():
        print_next_cursor(page)


def print_next_cursor(page: dict) -> None:
    """Say on stderr how to print the next page, when there is one.

    :param page: The list route's reply.
    """
    if page.get("hasMore"):
        print_text(f"More: --cursor {page['nextCursor']}", err=True)


def agent_names(client: ArenaClient) -> dict[str, str]:
    """The name of each of the organization's agents by id, archived ones included.

    :param client: The client.
    :return: The names; none when Arena can't list the agents.
    """
    # An id stands in for a name that can't be read.
    with suppress(ArenaError):
        agents = every_row(client, "agents", {"includeArchived": "true"})
        return {agent["id"]: agent["name"] for agent in agents}
    return {}


def every_row(
    client: ArenaClient, path: str, params: dict[str, str | int] | None = None
) -> list[dict]:
    """Every row of a paged list route.

    :param client: The client.
    :param path: The list route.
    :param params: The list route's filters, if any.
    :return: The rows.
    """
    rows: list[dict] = []
    params = {**(params or {}), "pageSize": 200}
    seen: set[str] = set()
    while True:
        page = client.request("GET", path, params=params)
        rows.extend(page["items"])
        cursor = page.get("nextCursor")
        # A null or repeated cursor would page forever; what was read is all there is.
        if not page.get("hasMore") or cursor is None or cursor in seen:
            return rows
        seen.add(cursor)
        params["cursor"] = cursor


def paged_id(
    client: ArenaClient,
    path: str,
    ref: str,
    name_key: str,
    noun: str,
    params: dict[str, str | int] | None = None,
) -> str:
    """The id of the row ``ref`` names on a paged list route; an id is used as given.

    :param client: The client.
    :param path: The list route.
    :param ref: A name or an id.
    :param name_key: The field that holds a row's name.
    :param noun: What a row is, for the error.
    :param params: The list route's filters, if any.
    :return: The id.
    :raises ArenaConfigError: No row has the name, or several do.
    """
    if is_ulid(ref):
        return ref
    rows = every_row(client, path, params)
    return find_row(ref, rows, name_key, noun)["id"]


def live_key_id(client: ArenaClient, path: str, key: str, noun: str) -> str:
    """The id of a live key, from its id or label: a rotated key keeps its label, so revoked and expired keys are left out.

    :param client: The client.
    :param path: The route that lists the keys.
    :param key: The key's id or label.
    :param noun: What a key is, for the error.
    :return: The id.
    :raises ArenaConfigError: No live key has the label, or several do.
    """
    if is_ulid(key):
        return key
    live = live_keys(client.request("GET", path), datetime.now(timezone.utc))
    return find_row(key, live, "label", noun)["id"]


def agent_id(client: ArenaClient, ref: str) -> str:
    """The id of agent *ref*: an id as given, a name or slug looked up once in the agent list.

    :param client: The client.
    :param ref: An agent id, name or slug.
    :return: The agent's id.
    """
    return ref if is_ulid(ref) else agent_row(client, ref)["id"]


def agent_row(client: ArenaClient, ref: str) -> dict:
    """Look up an agent row by name or slug from the agents list.

    :param client: Arena API client.
    :param ref: Agent name or slug.
    :return: Matching agent row.
    :raises ArenaConfigError: No match, ambiguous match, or server cannot list agents.
    """
    try:
        rows = every_row(client, "agents")
        return find_row(ref, rows, "name", "agent", alias_key="slug")
    except ArenaRouteMissingError as exc:
        msg = f"This Arena server does not support agent lookup by name yet; pass the agent ID instead of {ref!r}."
        raise ArenaConfigError(msg) from exc


agent_option = click.option(
    "--agent",
    "agent_flag",
    default=None,
    help=f"Agent ID, name, or slug (names and slugs are resolved via lookup). Falls back to {AGENT_ENV}, then the saved agent.",
)


def print_chosen(noun: str, ref: str, found: str) -> None:
    """Say on stderr which one a command acts on; nothing under ``--json``.

    :param noun: What it is.
    :param ref: What the user named it.
    :param found: Its id.
    """
    if not json_output_enabled():
        shown = found if found == ref else f"{escape(printable(ref))} ({found})"
        error_console.print(f"{noun}: {shown}")


# ``ctx.meta`` key that holds the agent as the user knows it.
AGENT_REF_META_KEY = "agilerl.agent_ref"


def chosen_agent(flag: str | None) -> str:
    """The id of the agent a command acts on, printed on stderr so the user sees which.

    :param flag: The agent the command line names, if any.
    :return: The agent's id.
    """
    ref = resolve_agent(flag, os.environ.get(AGENT_ENV), saved_agent())
    agent = ref
    if not is_ulid(ref):
        settings = click.get_current_context().find_object(Settings)
        with arena(settings) as client:
            agent = agent_id(client, ref)
    if agent == ref == saved_agent():
        ref = saved_agent_name() or ref
    print_chosen("agent", ref, agent)
    click.get_current_context().meta[AGENT_REF_META_KEY] = ref
    return agent


def agent_shown() -> str:
    """The agent this command acts on as the user knows it, for a question about it.

    :return: What ``chosen_agent`` called it: a name, or the id when that is all it has.
    """
    return click.get_current_context().meta[AGENT_REF_META_KEY]


def agent_command(func: F) -> F:
    """Add ``--agent`` to a command and pass the resolved agent as ``agent``.

    :param func: The command callback; it takes ``agent: str``.
    :return: The wrapped callback.
    """

    @agent_option
    @functools.wraps(func)
    def wrapper(*args: object, agent_flag: str | None, **kwargs: object) -> object:
        return func(*args, agent=chosen_agent(agent_flag), **kwargs)

    return cast("F", wrapper)


def suggested(*words: str, agent: str | None = None) -> str:
    """An ``arena agent`` command for the user to run next, on the agent this command acts on.

    :param words: The command's words after ``arena agent``.
    :param agent: Another agent for it to act on.
    :return: The command, naming the agent when the command line did.
    """
    named = agent or click.get_current_context().params.get("agent_flag")
    return shlex.join(
        ["arena", "agent", *words, *(["--agent", named] if named else [])]
    )


# ``ctx.meta`` key that holds the cluster as the user named it.
CLUSTER_REF_META_KEY = "agilerl.cluster_ref"


def cluster_id_of(
    ctx: click.Context, _param: click.Parameter, ref: str | None
) -> str | None:
    """The id of the cluster an argument or option names: an id as given, a name or slug looked up once.

    :param ctx: The command's context.
    :param _param: The parameter.
    :param ref: What the user gave, if anything.
    :return: The id.
    """
    ctx.meta[CLUSTER_REF_META_KEY] = ref
    if ref is None or is_ulid(ref):
        return ref
    with arena(ctx.find_object(Settings)) as client:
        found = find_row(
            ref,
            client.request("GET", "clusters"),
            "name",
            "cluster",
            alias_key="slug",
            list_command="arena clusters list",
        )["id"]
    print_chosen("cluster", ref, found)
    return found


cluster_argument = click.argument(
    "cluster_id", metavar="CLUSTER", callback=cluster_id_of
)


class ManifestLoader(yaml.SafeLoader):
    """YAML's safe loader that keeps times as text, since Arena reads them as RFC 3339 strings."""


ManifestLoader.yaml_implicit_resolvers = {
    first: [
        (tag, regex) for tag, regex in resolvers if tag != "tag:yaml.org,2002:timestamp"
    ]
    for first, resolvers in yaml.SafeLoader.yaml_implicit_resolvers.items()
}


def read_manifest(path: Path) -> dict[str, Any]:
    """A YAML or JSON manifest file as a mapping.

    :param path: The file.
    :return: Its mapping.
    :raises click.BadParameter: If the file is not valid YAML or its top level is not a mapping.
    """
    try:
        document = yaml.load(path.read_text(encoding="utf-8"), Loader=ManifestLoader)
    except yaml.YAMLError as exc:
        mark = getattr(exc, "problem_mark", None)
        where = f" at line {mark.line + 1}, column {mark.column + 1}" if mark else ""
        msg = f"{path} is not valid YAML or JSON{where}: {getattr(exc, 'problem', None) or exc}"
        raise click.BadParameter(msg, param_hint="-f") from exc
    if not isinstance(document, dict):
        msg = f"{path} must be a mapping of fields, not {type(document).__name__}."
        raise click.BadParameter(msg, param_hint="-f")
    return document


def unshare(
    client: ArenaClient,
    agent: str,
    kind: str,
    item_id: str,
    name: str,
    from_agent: str | None,
    yes: bool,
) -> None:
    """Stop sharing an item with *from_agent*, else with *agent*, after asking.

    :param client: The client.
    :param agent: The agent's id.
    :param kind: ``datasets`` or ``environments``.
    :param item_id: The item's id.
    :param name: The item, as the user named it.
    :param from_agent: The agent that loses the item, by id or name.
    :param yes: ``--yes``.
    :raises click.UsageError: No *from_agent*, and *agent* owns the item, so it has no link to remove.
    """
    if from_agent is None:
        item = client.request("GET", agent_path(agent, kind, item_id))
        if item["ownerAgentId"] == agent:
            names = agent_names(client) if item["sharedWith"] else {}
            linked = shared_with(item, names)
            msg = f"This agent owns {name}. " + (
                f"Pass --from AGENT to revoke access; currently shared with: {linked}."
                if linked
                else "It is not shared with any other agent."
            )
            raise click.UsageError(msg)
        loser = agent
    else:
        loser = agent_id(client, from_agent)
    confirm(
        f"Stop sharing {name} with {from_agent or agent_shown()}? That agent will lose access.",
        yes,
    )
    client.request("DELETE", agent_path(loser, kind, item_id, "link"))
    emit_done(f"Unshared {name}.", unshared=name)


def file_option(func: F) -> F:
    """Add a required ``-f/--file``, a YAML or JSON body.

    :param func: The command callback; it takes ``file: Path``.
    :return: The decorated callback.
    """
    return click.option(
        "-f",
        "--file",
        "file",
        type=click.Path(exists=True, dir_okay=False, path_type=Path),
        required=True,
        help="The request body, YAML or JSON.",
    )(func)


def manifest_file_option(func: F) -> F:
    """Add ``-f/--file``, a YAML or JSON manifest.

    :param func: The command callback; it takes ``file: Path | None``.
    :return: The decorated callback.
    """
    return click.option(
        "-f",
        "--file",
        "file",
        type=click.Path(exists=True, dir_okay=False, path_type=Path),
        default=None,
        help="Manifest file, YAML or JSON.",
    )(func)


def check_one_model(model_version: str | None, base_model: str | None) -> None:
    """Refuse ``--version`` and ``--base-model`` when both or neither are given.

    :param model_version: ``--version``.
    :param base_model: ``--base-model``.
    :raises click.UsageError: Both or neither are given.
    """
    if (model_version is None) == (base_model is None):
        msg = "Specify --version or --base-model" + (
            "." if model_version is None else ", not both."
        )
        raise click.UsageError(msg)


def model_version_id(client: ArenaClient, agent: str, version: str) -> str:
    """The id of one of the agent's model versions, from its id, label or the name lists show.

    :param client: The client.
    :param agent: The agent's id.
    :param version: The version's id, label or display name.
    :return: The id.
    :raises ArenaConfigError: No version has the name, or several do.
    """
    if is_ulid(version):
        return version
    path = agent_path(agent, "model-versions")
    everything: dict[str, str | int] = {"include": "all"}
    # q narrows the pages to versions whose label holds it, but doesn't look at display names.
    rows = every_row(client, path, {**everything, "q": version})
    if not any(row.get("label") == version for row in rows):
        rows = every_row(client, path, everything)
    return find_row(
        version,
        rows,
        "label",
        "model version",
        alias_key="displayName",
        list_command="arena agent model-versions list",
    )["id"]


def confirmed_model_version(
    client: ArenaClient, agent: str, version: str, question: str, yes: bool
) -> str:
    """The id of one of the agent's model versions, once the user has confirmed.

    :param client: The client.
    :param agent: The agent's id.
    :param version: The version's id, label or display name.
    :param question: What to ask, with ``{}`` where the version's name and id go.
    :param yes: ``--yes`` was given.
    :return: The id.
    """
    found = model_version_id(client, agent, version)
    if not yes:
        shown = client.request("GET", agent_path(agent, "model-versions", found))
        confirm(question.format(f"{shown.get('displayName', version)} ({found})"), yes)
    return found


def print_warnings(reply: dict) -> None:
    """Print each warning a quote or a run carries, on stderr.

    :param reply: Arena's reply.
    """
    for warning in reply.get("warnings", []):
        print_text(f"Warning: {warning}", err=True)


def quoted_harness(quote: dict) -> str | None:
    """The harness a quoted run's episodes go through, and its config.

    :param quote: A training or eval quote.
    :return: Such as ``codex@0.98.0, config codex:v2``; ``None`` when no harness plays.
    """
    harness, config = quote.get("harness"), quote.get("harnessConfig")
    return f"{harness}, config {config}" if harness and config else harness
