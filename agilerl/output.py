# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""How commands print: one JSON document under ``--json``, otherwise Rich tables."""

from __future__ import annotations

import json
from typing import Any, NoReturn, cast

import click
from rich.markup import escape
from rich.table import Table

from agilerl import console, error_console
from agilerl.exceptions import (
    ArenaAPIError,
    ArenaClientUpgradeRequiredError,
    ArenaError,
    field_error_line,
)
from agilerl.upgrade import offer_upgrade

# ``ctx.meta`` key set by the root ``--json`` flag.
JSON_OUTPUT_META_KEY = "agilerl.json_output"
# Rich's default of 80 columns would cut table cells when piped.
PIPED_TABLE_WIDTH = 100_000


def json_output_enabled() -> bool:
    """Whether the running command was asked for JSON.

    :return: ``True`` under ``--json`` or ``ARENA_JSON``.
    """
    ctx = click.get_current_context(silent=True)
    return ctx is not None and bool(ctx.meta.get(JSON_OUTPUT_META_KEY))


def print_rich(renderable: object) -> None:
    """Print to stdout without cutting piped tables.

    :param renderable: What to print.
    """
    if not console.is_terminal:
        console.width = PIPED_TABLE_WIDTH
    console.print(renderable)


def held_out_shown(view: dict[str, Any]) -> dict[str, Any]:
    """``view`` with its held-out rows as a table shows them: "about N" when Arena estimated them.

    :param view: A dataset version or an eval quote line, with ``heldOutRows``
        and ``heldOutRowsEstimated``.
    :return: The view without ``heldOutRowsEstimated``.
    """
    shown = dict(view)
    estimated = shown.pop("heldOutRowsEstimated", False)
    if estimated and shown.get("heldOutRows") is not None:
        shown["heldOutRows"] = f"about {shown['heldOutRows']}"
    return shown


def cell(value: object) -> str:
    """One table cell: JSON for structures, empty for ``None``, else ``str``.

    :param value: The value.
    :return: Its text, escaped for Rich.
    """
    if value is None:
        return ""
    if isinstance(value, (dict, list)):
        return escape(json.dumps(value, default=str, ensure_ascii=False))
    return escape(str(value))


def emit_result(
    result: object,
    *,
    columns: list[str] | None = None,
) -> None:
    """Print a command's result: JSON under ``--json``, otherwise a table.

    :param result: The result.
    :param columns: For a list of objects, the fields to show, in order.
    """
    if json_output_enabled():
        click.echo(json.dumps(result, default=str))
        return
    if isinstance(result, (dict, list)) and not result:
        console.print("No results.")
        return
    if isinstance(result, list) and all(isinstance(row, dict) for row in result):
        rows = cast("list[dict[str, Any]]", result)
        keys = columns or list(dict.fromkeys(k for row in rows for k in row))
        table = Table(show_header=True, header_style="bold")
        for key in keys:
            table.add_column(key)
        for row in rows:
            table.add_row(*(cell(row.get(key)) for key in keys))
        print_rich(table)
        return
    if isinstance(result, dict):
        table = Table(show_header=True, header_style="bold")
        table.add_column("Field")
        table.add_column("Value")
        for key, value in result.items():
            table.add_row(cell(key), cell(value))
        print_rich(table)
        return
    print_rich(cell(result))


def emit_done(message: str, /, **fields: object) -> None:
    """Print what a command that shows no record did: *fields* under ``--json``, otherwise *message*.

    :param message: The line for a person.
    :param fields: The same outcome as JSON fields, e.g. ``deleted="NAME"``.
    """
    if json_output_enabled():
        emit_result(fields)
        return
    console.print(message, markup=False, soft_wrap=True)


def emit_validation(view: dict[str, Any]) -> None:
    """Print Arena's verdict on a manifest: ``ok``, or each error with its field, then each warning.

    :param view: Arena's ``ValidationView``.
    :raises click.exceptions.Exit: With status 1 when the manifest is invalid.
    """
    if json_output_enabled():
        click.echo(json.dumps(view))
    elif view["ok"]:
        console.print("[green]ok[/green]: the manifest makes a run.")
    else:
        error_console.print("[red bold]The manifest is invalid.[/red bold]")
        for error in view["errors"]:
            error_console.print(f"  {escape(field_error_line(error))}", soft_wrap=True)
    if not json_output_enabled():
        for warning in view.get("warnings", []):
            error_console.print(
                f"[yellow]warning[/yellow]: {escape(field_error_line(warning))}",
                soft_wrap=True,
            )
    if not view["ok"]:
        raise click.exceptions.Exit(1)


def handle_error(exc: Exception) -> NoReturn:
    """Print an Arena error and exit 1; re-raise anything else.

    :param exc: The error.
    :raises click.exceptions.Exit: For an :class:`ArenaError`.
    """
    if isinstance(exc, ArenaClientUpgradeRequiredError):
        offer_upgrade(exc.detail)
    if not isinstance(exc, ArenaError):
        raise exc
    if json_output_enabled():
        report: dict[str, Any] = {"error": str(exc), "type": type(exc).__name__}
        if isinstance(exc, ArenaAPIError) and exc.errors:
            report["errors"] = exc.errors
        click.echo(json.dumps(report), err=True)
    else:
        error_console.print(f"[red bold]Error:[/red bold] {escape(str(exc))}")
    raise click.exceptions.Exit(1) from exc
