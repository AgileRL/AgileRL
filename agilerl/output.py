# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""How commands print: a table on a terminal, tab-separated text elsewhere, or one JSON document."""

from __future__ import annotations

import json
import re
import sys
from collections.abc import Callable, Iterable
from typing import Any, NoReturn, cast

import click
from rich.cells import cell_len, set_cell_size
from rich.console import Console
from rich.markup import escape
from rich.table import Table
from rich.text import Text

from agilerl import console, error_console
from agilerl.exceptions import (
    ArenaAPIError,
    ArenaClientUpgradeRequiredError,
    ArenaError,
    field_error_line,
)
from agilerl.formatting import printable
from agilerl.upgrade import offer_upgrade

# ``ctx.meta`` keys: whether the command prints JSON, and else the output asked for, if any.
JSON_OUTPUT_META_KEY = "agilerl.json_output"
OUTPUT_META_KEY = "agilerl.output"
OUTPUTS = ("table", "compact", "json")
# Rich's default of 80 columns would wrap a table written to a file.
PIPED_TABLE_WIDTH = 100_000
COLUMN_GAP = 2
NUMBER = re.compile(r"<?-?\$?[\d,]+(\.\d+)?[KMB]?")

# A list's columns: each heading, and what it shows of a row.
Columns = dict[str, Callable[[dict[str, Any]], object]]
# One object's labels and values; an empty value is left out.
Lines = list[tuple[str, object]]


def output_mode() -> str:
    """How the running command prints.

    :return: What was asked for, else ``table`` on a terminal and ``compact`` anywhere else.
    """
    ctx = click.get_current_context(silent=True)
    meta = ctx.meta if ctx else {}
    if meta.get(JSON_OUTPUT_META_KEY):
        return "json"
    return meta.get(OUTPUT_META_KEY) or ("table" if sys.stdout.isatty() else "compact")


def json_output_enabled() -> bool:
    """Whether the running command prints JSON.

    :return: ``True`` for the ``json`` output.
    """
    return output_mode() == "json"


def cell(value: object) -> str:
    """One value as printable text: JSON for structures, empty for ``None``, else ``str``.

    :param value: The value.
    :return: Its text.
    """
    if value is None:
        return ""
    if isinstance(value, (dict, list)):
        return printable(json.dumps(value, default=str, ensure_ascii=False))
    return printable(str(value))


def one_line(text: str) -> str:
    """*text* with each run of tabs and line breaks as one space, so it can't split a compact row.

    :param text: The text.
    :return: One line.
    """
    return re.sub(r"[\t\r\n]+", " ", text)


def short(text: str) -> str:
    """*text* on one line, cut to fit a table cell.

    :param text: The text.
    :return: At most 80 characters, ending in ``…`` when cut.
    """
    text = one_line(text)
    return text if len(text) <= 80 else f"{text[:79]}…"


def column_widths(columns: list[list[str]], available: int) -> list[int]:
    """How wide each column prints: whole words, and as much of each line as fits.

    The first column holds the names, to copy, so it never wraps. When whole
    words need more than *available*, the table is wider than that.

    :param columns: Each column's cells.
    :param available: The width all of them share.
    :return: A width for each column.
    """
    full = [
        max((cell_len(line) for text in cells for line in text.splitlines()), default=0)
        for cells in columns
    ]
    words = [
        max((cell_len(word) for text in cells for word in text.split()), default=0)
        for cells in columns
    ]
    widths = [*full[:1], *words[1:]]
    spare = max(0, available - sum(widths))
    # The columns that need the least more go first; what they leave goes to the rest.
    growing = sorted(range(len(columns)), key=lambda i: full[i] - widths[i])
    for done, index in enumerate(growing):
        more = min(full[index] - widths[index], spare // (len(growing) - done))
        widths[index] += more
        spare -= more
    return widths


def table_width() -> int:
    """How wide a table may print.

    :return: The terminal's width, or a fixed one when stdout isn't a terminal.
    """
    return console.width if sys.stdout.isatty() else PIPED_TABLE_WIDTH


def print_table(rows: list[list[str]], headings: list[str]) -> None:
    """Print aligned columns to stdout, wrapped to the terminal when there is one.

    :param rows: Each row's cells.
    :param headings: The headings; columns of numbers go to the right.
    """
    columns = [list(cells) for cells in zip(*rows, strict=True)] or [
        [] for _ in headings
    ]
    available = table_width()
    widths = column_widths(
        [[heading, *cells] for heading, cells in zip(headings, columns, strict=True)],
        available - COLUMN_GAP * (len(columns) - 1),
    )
    table = Table(
        box=None,
        pad_edge=False,
        padding=(0, COLUMN_GAP, 0, 0),
        header_style="bold",
    )
    for index, (cells, width) in enumerate(zip(columns, widths, strict=True)):
        filled = [text for text in cells if text]
        numeric = bool(filled) and all(NUMBER.fullmatch(text) for text in filled)
        table.add_column(
            Text(headings[index]),
            justify="right" if numeric else "left",
            width=width,
        )
    for row in rows:
        table.add_row(*(Text(text) for text in row))
    Console(width=max(available, sum(widths) + COLUMN_GAP * len(widths))).print(table)


def print_rows(headings: list[str], rows: Iterable[Iterable[object]]) -> None:
    """Print a list's rows under its headings.

    :param headings: The headings.
    :param rows: Each row's values.
    """
    texts = [[cell(value) for value in row] for row in rows]
    headings = [cell(heading) for heading in headings]
    if output_mode() == "compact":
        for line in (headings, *texts):
            click.echo("\t".join(one_line(text) for text in line))
        return
    print_table(texts, headings)


def print_lines(lines: Iterable[tuple[str, object]]) -> None:
    """Print one object, a line for each label.

    :param lines: The labels and values, at least one.
    """
    if output_mode() == "compact":
        for label, value in lines:
            click.echo(f"{cell(label)}: {cell(value)}".rstrip())
        return
    texts = [(cell(label), cell(value)) for label, value in lines]
    label_width = max(cell_len(label) for label, _ in texts)
    value_width = table_width() - label_width - COLUMN_GAP
    for label, value in texts:
        # A word wider than the terminal, such as a link, prints whole.
        width = max(value_width, *(cell_len(word) for word in value.split()), 1)
        for index, line in enumerate(Text(value).wrap(console, width) or [Text()]):
            start = set_cell_size("" if index else label, label_width + COLUMN_GAP)
            click.echo(f"{start}{line.plain}".rstrip())


def print_json(reply: object) -> None:
    """Print one JSON document.

    :param reply: What to print.
    """
    click.echo(json.dumps(reply, default=str))


def without_empty(
    columns: Columns, rows: list[dict[str, Any]], heading: str
) -> Columns:
    """*columns*, without *heading* when no row has anything under it.

    :param columns: The headings, and what each shows.
    :param rows: The rows.
    :param heading: The column that may be empty.
    :return: The columns to print.
    """
    if not rows or any(cell(columns[heading](row)) for row in rows):
        return columns
    return {name: show for name, show in columns.items() if name != heading}


def emit_rows(reply: object, rows: list[dict[str, Any]], columns: Columns) -> None:
    """Print a list: *reply* as JSON, otherwise *columns* of *rows*.

    :param reply: What ``json`` prints.
    :param rows: The rows.
    :param columns: The headings, and what each shows.
    """
    if json_output_enabled():
        print_json(reply)
    elif rows:
        print_rows(
            list(columns), ([show(row) for show in columns.values()] for row in rows)
        )
    else:
        click.echo("No results.")


def emit_lines(reply: object, lines: Callable[[], Lines]) -> None:
    """Print one object: *reply* as JSON, otherwise its *lines* that hold something.

    :param reply: What ``json`` prints.
    :param lines: Gives the labels and values; not called for ``json``.
    """
    if json_output_enabled():
        print_json(reply)
        return
    shown = [(label, text) for label, value in lines() if (text := cell(value))]
    if output_mode() == "compact":
        shown = [(label.lower(), one_line(text)) for label, text in shown]
    print_lines(shown)


def print_text(text: str, err: bool = False) -> None:
    """Print a line of text that Arena or a user wrote, its control characters as escapes.

    :param text: The text.
    :param err: Print it on stderr.
    """
    click.echo(printable(text), err=err)


def print_sent(sent: str | bytes) -> None:
    """Print text as Arena or a model sent it; on a terminal, its control characters as escapes.

    :param sent: The text, with the line break it ends on, if any; bytes reach a file unchanged.
    """
    if sys.stdout.isatty():
        text = sent if isinstance(sent, str) else sent.decode(errors="replace")
        sent = printable(text)
    click.echo(sent, nl=False)


def emit_change(reply: object, message: str) -> None:
    """Print what a command changed: *reply* as JSON, otherwise *message*.

    :param reply: What ``json`` prints.
    :param message: What a person reads: one line or more.
    """
    if json_output_enabled():
        print_json(reply)
        return
    print_text(message)


def emit_result(
    result: object,
    *,
    columns: list[str] | None = None,
) -> None:
    """Print a reply under Arena's own field names.

    :param result: The result.
    :param columns: For a list of objects, the fields to show, in order.
    """
    if json_output_enabled():
        print_json(result)
    elif isinstance(result, (dict, list)) and not result:
        click.echo("No results.")
    elif isinstance(result, list) and all(isinstance(row, dict) for row in result):
        rows = cast("list[dict[str, Any]]", result)
        keys = columns or list(dict.fromkeys(k for row in rows for k in row))
        print_rows(keys, ([row.get(key) for key in keys] for row in rows))
    elif isinstance(result, dict):
        print_lines(result.items())
    else:
        click.echo(cell(result))


def emit_done(message: str, /, **fields: object) -> None:
    """Print what a command that shows no record did: *fields* under ``--json``, otherwise *message*.

    :param message: The line for a person.
    :param fields: The same outcome as JSON fields, e.g. ``deleted="NAME"``.
    """
    emit_change(fields, message)


def emit_validation(view: dict[str, Any]) -> None:
    """Print Arena's verdict on a manifest: ``ok``, or each error with its field, then each warning.

    :param view: Arena's ``ValidationView``.
    :raises click.exceptions.Exit: With status 1 when the manifest is invalid.
    """
    if json_output_enabled():
        click.echo(json.dumps(view))
    elif view["ok"]:
        verdict = "ok"
        if output_mode() == "table":
            verdict = click.style(verdict, fg="green")
        click.echo(f"{verdict}: manifest is valid.")
    else:
        error_console.print("[red bold]The manifest is invalid.[/red bold]")
        for error in view["errors"]:
            print_text(f"  {field_error_line(error)}", err=True)
    if not json_output_enabled():
        for warning in view.get("warnings", []):
            print_text(f"warning: {field_error_line(warning)}", err=True)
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
        error_console.print(
            f"[red bold]Error:[/red bold] {escape(printable(str(exc)))}"
        )
    raise click.exceptions.Exit(1) from exc
