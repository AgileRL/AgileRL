# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""A traces dataset's ``datasets preview`` and ``datasets rows`` print the display columns Arena gives (AF14.386)."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from click.testing import Result

from agilerl.cli_datasets import display_cell
from tests.test_cli_command_cleanup import FakeArena, serve

AGENT = "01JA0000000000000000000001"
DATASET = "01JD0000000000000000000001"
DATASETS = f"agents/{AGENT}/datasets"

COLUMNS = [
    {"key": "received", "heading": "Received"},
    {"key": "conversation", "heading": "Conversation"},
    {"key": "response", "heading": "Response"},
    {"key": "model", "heading": "Model"},
    {"key": "session", "heading": "Session"},
    {"key": "split", "heading": "Split"},
]

ROW = {
    "received": "2026-12-14T09:30:00Z",
    "conversation": [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Where is A12?"},
        {"role": "assistant", "content": None},
    ],
    "response": 'lookup_asset(asset_id="A12")',
    "model": "support-v7 (Qwen/Qwen3-8B)",
    "session": "01JSESSION0000000000000001",
    "split": "Held out",
}


@pytest.fixture
def arena() -> Iterator[FakeArena]:
    """Lists one dataset, named ``calls``."""
    fake = FakeArena()
    fake.routes[("GET", DATASETS)] = [{"id": DATASET, "name": "calls"}]
    yield from serve(fake)


def run(
    arena: FakeArena,
    route: str,
    body: dict,
    *flags: str,
    args: tuple[str, ...] = (),
) -> Result:
    """Run ``agent datasets ARGS`` (``ROUTE calls`` without them) once Arena answers the dataset's ``route`` with ``body``."""
    arena.routes[("GET", f"{DATASETS}/{DATASET}/{route}")] = body
    command = args or (route, "calls")
    return arena.cli(*flags, "agent", "datasets", *command, "--agent", AGENT)


def header(output: str) -> list[str]:
    """The list's headings, from its header line."""
    line = next(line for line in output.splitlines() if "Received" in line)
    return line.split("\t")


def test_the_preview_prints_the_display_columns_in_order(
    arena: FakeArena,
) -> None:
    preview = {"columns": COLUMNS, "file": "live", "rows": [ROW], "split": []}

    result = run(arena, "preview", preview)

    assert result.exit_code == 0, result.output
    assert header(result.output) == [column["heading"] for column in COLUMNS]
    assert "Where is A12? (3 turns)" in result.output
    assert "Be brief." not in result.output
    assert 'lookup_asset(asset_id="A12")' in result.output
    assert "support-v7 (Qwen/Qwen3-8B)" in result.output


def test_rows_print_the_display_columns_then_each_rows_key(
    arena: FakeArena,
) -> None:
    page = {
        "columns": COLUMNS,
        "rows": [
            {
                "file": "unsealed",
                "rowInFile": 0,
                "row": ROW,
                "rowKey": "key-1",
                "side": "held_out",
                "pinned": False,
                "state": "open",
            }
        ],
        "total": 1,
        "scanned": 1,
        "nextCursor": None,
    }

    result = run(arena, "rows", page)

    assert result.exit_code == 0, result.output
    assert header(result.output) == [
        *(column["heading"] for column in COLUMNS),
        "Row key",
        "Pinned",
        "State",
    ]
    assert "key-1" in result.output
    assert "Held out" in result.output


def test_show_row_prints_a_traces_rows_display_columns(
    arena: FakeArena,
) -> None:
    page = {
        "columns": COLUMNS,
        "rows": [
            {
                "file": "segments.parquet",
                "rowInFile": 0,
                "row": ROW,
                "rowKey": "key-1",
                "side": "held_out",
                "pinned": True,
            }
        ],
        "total": 1,
        "scanned": 1,
        "nextCursor": None,
    }

    result = run(arena, "rows", page, args=("show-row", "calls", "key-1"))

    assert result.exit_code == 0, result.output
    assert header(result.output) == [
        *(column["heading"] for column in COLUMNS),
        "Pinned",
    ]
    assert "Where is A12? (3 turns)" in result.output


def test_json_output_is_the_reply_as_given(arena: FakeArena) -> None:
    preview = {"columns": COLUMNS, "file": "live", "rows": [ROW], "split": []}

    result = run(arena, "preview", preview, "--json")

    assert result.exit_code == 0, result.output
    assert '"conversation": [{"role": "system"' in result.output


def test_a_conversation_cell_is_its_first_user_message_and_turn_count() -> None:
    assert display_cell([{"role": "user", "content": "hi"}]) == "hi (1 turn)"
    assert (
        display_cell(
            [{"role": "user", "content": [{"type": "text", "text": "look"}, "x"]}]
        )
        == "look (1 turn)"
    )
    assert display_cell([{"role": "assistant", "content": None}]) == " (1 turn)"
    assert (
        display_cell(
            [{"role": "user", "content": [{"type": "image_url", "text": None}]}]
        )
        == " (1 turn)"
    )
    assert display_cell("Held out") == "Held out"
    assert display_cell([]) == []
