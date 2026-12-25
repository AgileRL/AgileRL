# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""``arena agent traces list`` and the SDK's ``traces`` page the agent's sessions as the UI does."""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

import httpx
import pytest

from tests.arena_views import AGENT, SESSION_VIEW
from tests.test_cli_command_cleanup import (
    CHANGED,
    CLUSTER,
    ROOT,
    FakeArena,
    Stream,
    page,
    serve,
)
from tests.test_sdk import arena_recording

SESSION = SESSION_VIEW["id"]
TRACE = f"{ROOT}/traces/{SESSION}"
PAGE = page(SESSION_VIEW, next_cursor="c2")
HEADER = "ID\tLast turn\tTurns\tState\tFirst message"
# The row's columns before its first message.
ROW = f"{SESSION}\t2026-12-22 09:25\t1,200\tClosed"


@pytest.fixture
def arena() -> Iterator[FakeArena]:
    fake = FakeArena()
    fake.routes[("GET", f"{ROOT}/traces")] = PAGE
    yield from serve(fake)


def test_traces_list_pages_the_agents_sessions(arena: FakeArena) -> None:
    result = arena.agent("traces", "list", "--page-size", "5", "--cursor", "c1")

    assert result.exit_code == 0, result.output
    assert arena.gets(f"{ROOT}/traces") == [{"pageSize": "5", "cursor": "c1"}]


def listed_lines(arena: FakeArena, session: dict[str, Any]) -> list[str]:
    """The lines ``traces list`` prints of a page holding ``session``."""
    arena.routes[("GET", f"{ROOT}/traces")] = page(session)
    result = arena.agent("traces", "list")
    assert result.exit_code == 0, result.output
    return result.stdout.splitlines()


def test_traces_list_prints_each_sessions_last_turn_turns_state_and_first_message(
    arena: FakeArena,
) -> None:
    result = arena.agent("traces", "list")

    assert result.exit_code == 0, result.output
    assert result.stdout.splitlines() == [HEADER, f"{ROW}\tWhere is A12?"]


def test_traces_list_prints_a_first_message_on_one_line(arena: FakeArena) -> None:
    session = {**SESSION_VIEW, "first_message": "Where is\r\n\n  A12?\tAnd B7?"}

    assert listed_lines(arena, session) == [HEADER, f"{ROW}\tWhere is A12? And B7?"]


def test_traces_list_cuts_a_first_message_to_80_characters_on_one_line(
    arena: FakeArena,
) -> None:
    # Longer than 80 before its whitespace runs collapse and after.
    session = {**SESSION_VIEW, "first_message": "ab \n\t" * 40}

    assert listed_lines(arena, session) == [HEADER, f"{ROW}\t{'ab ' * 26}ab"]


@pytest.mark.parametrize(
    "session",
    [
        {**SESSION_VIEW, "first_message": None},
        {k: v for k, v in SESSION_VIEW.items() if k != "first_message"},
    ],
    ids=["null", "no such field"],
)
def test_traces_list_leaves_a_missing_first_message_blank(
    arena: FakeArena, session: dict[str, Any]
) -> None:
    lines = listed_lines(arena, session)

    # A blank last cell may or may not keep its tab.
    assert [line.rstrip("\t") for line in lines] == [HEADER, ROW]


def test_traces_list_follow_prints_the_first_message_column_each_time(
    arena: FakeArena,
) -> None:
    # One change, then the stream closes: the page is printed twice.
    arena.routes[("GET", f"{ROOT}/traces/stream")] = Stream([CHANGED], f"{ROOT}/traces")

    result = arena.agent("traces", "list", "--follow")

    lines = result.stdout.splitlines()
    assert lines.count(HEADER) == 2, result.output
    assert lines.count(f"{ROW}\tWhere is A12?") == 2, result.output


def test_traces_list_prints_the_whole_page_as_json(arena: FakeArena) -> None:
    session = {**SESSION_VIEW, "first_message": "Where is\n\n  A12?\t" + "x" * 100}
    reply = page(session, next_cursor="c2")
    arena.routes[("GET", f"{ROOT}/traces")] = reply

    result = arena.agent("traces", "list", json_output=True)

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == reply


def test_traces_list_says_on_stderr_when_the_cluster_that_holds_them_is_offline(
    arena: FakeArena,
) -> None:
    arena.routes[("GET", f"{ROOT}/traces")] = {
        **page(),
        "unreadableCluster": {
            "id": CLUSTER,
            "name": "lab-a100",
            "reason": "offline",
            "lastPollAt": "2026-12-22T09:25:41Z",
        },
    }

    result = arena.agent("traces", "list")

    assert result.exit_code == 0, result.output
    assert "lab-a100" in result.stderr
    assert "offline" in result.stderr


def conversation(arena: FakeArena, *messages: Any) -> list[str]:
    """The lines ``traces show`` prints of ``messages``."""
    arena.routes[("GET", TRACE)] = {"messages": list(messages)}
    result = arena.agent("traces", "show", SESSION)
    assert result.exit_code == 0, result.output
    return result.stdout.splitlines()


def tool_call(name: str, arguments: str) -> dict[str, Any]:
    return {
        "id": f"call-{name}",
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }


def test_traces_show_prints_each_message_with_its_line_breaks(
    arena: FakeArena,
) -> None:
    assert conversation(
        arena,
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Where is A12?\nAnd B7?"},
        {"role": "assistant", "content": "In bay 4."},
    ) == [
        "system: Be brief.",
        "",
        "user: Where is A12?",
        "And B7?",
        "",
        "assistant: In bay 4.",
    ]


def test_traces_show_prints_a_tool_call_as_its_name_and_arguments(
    arena: FakeArena,
) -> None:
    call = tool_call("lookup", '{"asset": "A12"}')

    assert conversation(
        arena,
        {"role": "assistant", "content": None, "tool_calls": [call]},
        {"role": "tool", "tool_call_id": call["id"], "content": "Bay 4"},
    ) == ['assistant: lookup({"asset": "A12"})', "", "tool: Bay 4"]


def test_traces_show_prints_each_tool_call_on_a_line_after_the_text(
    arena: FakeArena,
) -> None:
    calls = [tool_call("lookup", '{"asset": "A12"}'), tool_call("clock", "{}")]

    assert conversation(
        arena, {"role": "assistant", "content": "Let me look.", "tool_calls": calls}
    ) == ["assistant: Let me look.", 'lookup({"asset": "A12"})', "clock({})"]


def test_traces_show_prints_only_the_role_of_a_message_with_no_text(
    arena: FakeArena,
) -> None:
    assert conversation(
        arena,
        {"role": "user", "content": ""},
        {"role": "assistant", "content": "Hello."},
    ) == ["user:", "", "assistant: Hello."]


def test_traces_show_prints_a_part_that_is_not_text_as_its_type(
    arena: FakeArena,
) -> None:
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
    text = {"type": "text", "text": "Read this."}

    assert conversation(arena, {"role": "user", "content": [text, image]}) == [
        "user: Read this.",
        "[image_url]",
    ]


def test_traces_show_prints_a_custom_tool_call_as_its_name_and_input(
    arena: FakeArena,
) -> None:
    call = {
        "id": "call-shell",
        "type": "custom",
        "custom": {"name": "shell", "input": "ls -la"},
    }

    assert conversation(
        arena, {"role": "assistant", "content": None, "tool_calls": [call]}
    ) == ["assistant: shell(ls -la)"]


NULL_TEXT = {"type": "text", "text": None}


@pytest.mark.parametrize(
    ("parts", "shown"),
    [
        ([NULL_TEXT], ["user:"]),
        ([NULL_TEXT, {"type": "text", "text": "Hi"}], ["user: Hi"]),
        ([{"data": "AAAA"}], ["user: [unknown]"]),
    ],
    ids=["null text", "null text then text", "no type"],
)
def test_traces_show_prints_nothing_for_null_text_and_unknown_for_no_type(
    arena: FakeArena, parts: list[dict[str, Any]], shown: list[str]
) -> None:
    assert conversation(arena, {"role": "user", "content": parts}) == shown


def called(call: Any) -> dict[str, Any]:
    """An assistant's message of one tool call."""
    return {"role": "assistant", "content": None, "tool_calls": [call]}


@pytest.mark.parametrize(
    ("message", "shown"),
    [
        ({"role": "user", "content": ["Hi"]}, "user: Hi"),
        ({"role": "user", "content": [7]}, "user: [unknown]"),
        ({"role": "user", "content": {"data": "AAAA"}}, "user: [unknown]"),
        (called({"id": "call-1", "type": "function"}), "assistant: [unknown]"),
        (called(7), "assistant: [unknown]"),
        ({"content": "Hi"}, "unknown: Hi"),
        ("Hi", "unknown: Hi"),
        (7, "[unknown]"),
    ],
    ids=[
        "bare text part",
        "part not an object",
        "object content",
        "call without a function",
        "call not an object",
        "no role",
        "text-only message",
        "message not an object",
    ],
)
def test_traces_show_prints_an_odd_message_and_the_ones_after_it(
    arena: FakeArena, message: Any, shown: str
) -> None:
    after = {"role": "assistant", "content": "Hello."}

    assert conversation(arena, message, after) == [shown, "", "assistant: Hello."]


def test_traces_show_prints_nothing_for_a_text_part_without_text(
    arena: FakeArena,
) -> None:
    message = {"role": "user", "content": [{"type": "text"}]}

    # A text part whose text is missing prints nothing, as one whose text is null.
    assert conversation(arena, message) == ["user:"]


@pytest.mark.parametrize("output", ["compact", "table"])
def test_traces_show_prints_control_characters_as_escapes(
    arena: FakeArena, output: str
) -> None:
    text = "Hi\x00\x07\x08\x1b[2J\x7f\x9b"
    arena.routes[("GET", TRACE)] = {"messages": [{"role": "user", "content": text}]}

    result = arena.cli(
        "--output", output, "agent", "traces", "show", SESSION, "--agent", AGENT
    )

    assert result.exit_code == 0, result.output
    assert result.stdout.rstrip() == r"user: Hi\x00\x07\x08\x1b[2J\x7f\x9b"


def test_traces_show_keeps_tabs_and_line_breaks_beside_an_escape(
    arena: FakeArena,
) -> None:
    message = {"role": "user", "content": "a\tb\nc\x1b[2J"}

    assert conversation(arena, message) == ["user: a\tb", r"c\x1b[2J"]


def test_traces_show_as_json_keeps_control_characters(arena: FakeArena) -> None:
    trace = {"messages": [{"role": "user", "content": "Hi\x1b[2J"}]}
    arena.routes[("GET", TRACE)] = trace

    result = arena.agent("traces", "show", SESSION, json_output=True)

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == trace


def test_the_sdk_pages_the_agents_sessions_and_reads_one() -> None:
    sent: list[httpx.Request] = []
    arena = arena_recording(sent)

    arena.traces.list(AGENT, cursor="c1", page_size=5)
    arena.traces.get(AGENT, SESSION)

    assert [(request.url.path, dict(request.url.params)) for request in sent] == [
        (f"/api/agents/{AGENT}/traces", {"cursor": "c1", "pageSize": "5"}),
        (f"/api/agents/{AGENT}/traces/{SESSION}", {}),
    ]
