# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""What ``agent eval-runs answers`` asks for and prints (docs/design/af7-33-eval-run-answers.md, "CLI"; promises 5 and 11; docs/design/af7-54-hidden-test-rows.md, "What people see")."""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

import pytest
from click.testing import Result

from tests.arena_views import (
    AGENT,
    EVAL_ANSWER,
    EVAL_ANSWERS,
    EVAL_REPORT,
    EVAL_RUN,
    EVAL_RUN_VIEW,
    SUITE_EVAL,
    SUITE_RUN,
    SUITE_RUN_VIEW,
)
from tests.test_cli_command_cleanup import ROOT, FakeArena, serve

SUITE_RUN_ROUTE = f"{ROOT}/eval-suite-runs/{SUITE_RUN}"
EVAL_RUN_ROUTE = f"{ROOT}/eval-runs/{EVAL_RUN}"
ANSWERS_ROUTE = f"{EVAL_RUN_ROUTE}/answers"
ANSWERS = ("eval-runs", "answers", SUITE_RUN, "--eval", "triage-gold")
LEFT_OUT = "Conversations are left out. Add --conversations to include them."
FAILED_ROW: dict[str, Any] = {
    **EVAL_ANSWER,
    "rowKey": "c07e11",
    "score": None,
    "reason": None,
    "error": "model: no reply",
    "checks": None,
    "answer": None,
}
QUESTION = {"role": "user", "content": "How long do refunds take?"}


@pytest.fixture
def arena() -> Iterator[FakeArena]:
    fake = FakeArena()
    fake.routes |= {
        ("GET", SUITE_RUN_ROUTE): SUITE_RUN_VIEW,
        ("GET", EVAL_RUN_ROUTE): EVAL_RUN_VIEW,
        ("GET", ANSWERS_ROUTE): EVAL_ANSWERS,
    }
    yield from serve(fake)


def answered(
    arena: FakeArena, *rows: dict[str, Any], flags: tuple[str, ...] = (), **page: Any
) -> Result:
    """``eval-runs answers`` with ``flags``, once Arena answers ``rows`` and ``page``."""
    arena.routes[("GET", ANSWERS_ROUTE)] = {
        **EVAL_ANSWERS,
        "items": list(rows),
        "total": len(rows),
        **page,
    }
    result = arena.agent(*ANSWERS, *flags)
    assert result.exit_code == 0, result.output
    return result


def cells(result: Result) -> list[dict[str, str]]:
    """The printed rows, by column heading."""
    headings, *rows = (line.split("\t") for line in result.stdout.splitlines())
    return [dict(zip(headings, row, strict=True)) for row in rows]


# The request


def test_the_options_reach_arena_as_its_filters_and_page(arena: FakeArena) -> None:
    result = arena.agent(
        *ANSWERS,
        *("--failed-check", "polite", "--max-score", "0.5", "--conversations"),
        *("--cursor", "abc", "--page-size", "7"),
    )

    assert result.exit_code == 0, result.output
    assert arena.gets(ANSWERS_ROUTE) == [
        {
            "failedCheck": "polite",
            "maxScore": "0.5",
            "conversations": "true",
            "cursor": "abc",
            "pageSize": "7",
        }
    ]


def test_a_max_score_of_zero_is_sent(arena: FakeArena) -> None:
    arena.agent(*ANSWERS, "--max-score", "0")

    [query] = arena.gets(ANSWERS_ROUTE)
    assert float(query["maxScore"]) == 0


# The table


def test_the_table_has_a_row_per_answer_with_its_failed_checks(
    arena: FakeArena,
) -> None:
    one_failed = {
        **EVAL_ANSWER,
        "rowKey": "41ab07",
        "score": 0.25,
        "reason": "Correct, but no source",
        "checks": {
            "cites_source": {"result": "fail", "reason": "Names none."},
            "polite": {"result": "not_applicable", "reason": "No."},
        },
        "answer": {"role": "assistant", "content": "Refunds take 5 days."},
    }

    result = answered(arena, EVAL_ANSWER, one_failed, FAILED_ROW)

    assert result.stdout.splitlines() == [
        "Score\tFailed checks\tReason\tReply\tRow",
        (
            "0.00\tcites_source, polite\tGives no source and blames the customer.\t"
            "You should have read the policy.\t9f2c4e"
        ),
        "0.25\tcites_source\tCorrect, but no source\tRefunds take 5 days.\t41ab07",
        "\t\tError: model: no reply\t\tc07e11",
    ]


def test_the_table_cuts_a_long_reason_and_reply_but_not_the_row_key(
    arena: FakeArena,
) -> None:
    long = {
        **EVAL_ANSWER,
        "rowKey": "k" * 120,
        "reason": "r" * 81,
        "answer": {"role": "assistant", "content": "a" * 200},
    }
    fits = {**EVAL_ANSWER, "reason": "r" * 80}

    cut, whole = cells(answered(arena, long, fits))

    assert (cut["Reason"], cut["Reply"], cut["Row"]) == (
        "r" * 79 + "…",
        "a" * 79 + "…",
        "k" * 120,
    )
    assert whole["Reason"] == "r" * 80


def test_the_table_has_an_end_column_once_a_row_has_an_end_reason(
    arena: FakeArena,
) -> None:
    ended = {**EVAL_ANSWER, "endReason": "max_turns", "turns": 4}

    rows = cells(answered(arena, ended, EVAL_ANSWER))

    assert [row["End"] for row in rows] == ["max_turns", ""]


def test_a_page_with_more_after_it_says_how_to_ask_for_them(arena: FakeArena) -> None:
    result = answered(arena, EVAL_ANSWER, nextCursor="abc", hasMore=True, total=9)

    assert "More: --cursor abc" in result.stderr.splitlines()
    assert "abc" not in result.stdout


def test_no_rows_print_no_results_and_no_note(arena: FakeArena) -> None:
    result = answered(arena)

    assert result.stdout == "No results.\n"
    assert [
        line for line in result.stderr.splitlines() if not line.startswith("agent: ")
    ] == []


# The note on conversations


@pytest.mark.parametrize("json_output", [False, True], ids=["table", "json"])
def test_both_outputs_say_once_that_conversations_are_left_out(
    arena: FakeArena, json_output: bool
) -> None:
    arena.routes[("GET", ANSWERS_ROUTE)] = {
        **EVAL_ANSWERS,
        "items": [EVAL_ANSWER, FAILED_ROW],
    }

    result = arena.agent(*ANSWERS, json_output=json_output)

    assert result.exit_code == 0, result.output
    assert [
        line for line in result.stderr.splitlines() if not line.startswith("agent: ")
    ] == [LEFT_OUT]


# Hidden rows


def serve_hidden(arena: FakeArena, conversations: int, errored: int) -> None:
    """The eval run scored ``conversations`` of its hidden rows and failed on ``errored``."""
    score = {"point": "0.7400", "lower": "0.6300", "upper": "0.8500"}
    summary = {
        **EVAL_REPORT["summary"],
        "visible": {"score": score, "conversations": 140, "errored": 0},
        "hidden": {
            "score": score if conversations else None,
            "conversations": conversations,
            "errored": errored,
        },
    }
    arena.routes[("GET", EVAL_RUN_ROUTE)] = {
        **EVAL_RUN_VIEW,
        "report": {**EVAL_REPORT, "summary": summary},
    }


def test_answers_end_with_how_many_hidden_rows_are_not_listed(
    arena: FakeArena,
) -> None:
    serve_hidden(arena, conversations=57, errored=3)

    result = arena.agent(*ANSWERS)

    assert result.exit_code == 0, result.output
    assert result.output.splitlines()[-1] == "60 hidden rows aren't listed."


def test_answers_of_an_eval_that_hides_nothing_say_nothing_of_hidden_rows(
    arena: FakeArena,
) -> None:
    result = arena.agent(*ANSWERS)

    assert result.exit_code == 0, result.output
    assert "hidden" not in result.output


def test_answers_say_nothing_of_hidden_rows_when_the_share_left_none(
    arena: FakeArena,
) -> None:
    serve_hidden(arena, conversations=0, errored=0)

    result = arena.agent(*ANSWERS)

    assert result.exit_code == 0, result.output
    assert "hidden" not in result.output


def test_json_of_an_eval_that_hides_rows_is_arenas_reply(
    arena: FakeArena,
) -> None:
    serve_hidden(arena, conversations=57, errored=3)

    result = arena.agent(*ANSWERS, json_output=True)

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == EVAL_ANSWERS


# --json


def test_json_is_arenas_reply(arena: FakeArena) -> None:
    result = arena.agent(*ANSWERS, json_output=True)

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == EVAL_ANSWERS


def test_json_with_conversations_is_arenas_reply_with_no_note(arena: FakeArena) -> None:
    reply = {
        **EVAL_ANSWERS,
        "items": [{**EVAL_ANSWER, "trajectory": [QUESTION, EVAL_ANSWER["answer"]]}],
        "conversations": True,
    }
    arena.routes[("GET", ANSWERS_ROUTE)] = reply

    result = arena.agent(*ANSWERS, "--conversations", json_output=True)

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == reply
    assert result.stderr == ""


# --conversations


def conversation_lines(arena: FakeArena, **fields: Any) -> list[str]:
    """What ``--conversations`` prints of one row with ``fields``, as the design lays it out."""
    row = {**EVAL_ANSWER, **fields}
    arena.routes[("GET", ANSWERS_ROUTE)] = {
        **EVAL_ANSWERS,
        "items": [row],
        "conversations": True,
    }
    result = arena.cli(
        *("--output", "table", "agent", *ANSWERS, "--conversations"),
        *("--agent", AGENT),
    )
    assert result.exit_code == 0, result.output
    assert LEFT_OUT not in result.stderr
    return [line.rstrip() for line in result.stdout.splitlines() if line.strip()]


def test_a_conversation_prints_as_its_rows_own_lines(arena: FakeArena) -> None:
    lines = conversation_lines(
        arena, endReason="completed", trajectory=[QUESTION, EVAL_ANSWER["answer"]]
    )

    assert lines == [
        "Score          0.00",
        "Failed checks  cites_source, polite",
        "Reason         Gives no source and blames the customer.",
        "Reply          You should have read the policy.",
        "End            completed",
        "Row            9f2c4e",
        "Conversation   user: How long do refunds take?",
        "               assistant: You should have read the policy.",
    ]


def test_piped_output_keeps_a_conversation_on_one_line(arena: FakeArena) -> None:
    row = {**EVAL_ANSWER, "trajectory": [QUESTION, EVAL_ANSWER["answer"]]}

    result = answered(arena, row, flags=("--conversations",), conversations=True)

    assert [line for line in result.stdout.splitlines() if "user: " in line] == [
        (
            "conversation: user: How long do refunds take? "
            "assistant: You should have read the policy."
        )
    ]


def test_a_conversation_and_its_rows_lines_are_not_cut(arena: FakeArena) -> None:
    long = "word " * 60 + "end."
    reply = {"role": "assistant", "content": long}

    lines = conversation_lines(
        arena, reason=long, answer=reply, trajectory=[QUESTION, reply]
    )

    assert [line.split(maxsplit=1)[0] for line in lines if line.endswith(long)] == [
        "Reason",
        "Reply",
        "assistant:",
    ]


def test_a_tool_call_prints_its_tool_and_arguments(arena: FakeArena) -> None:
    call = {
        "id": "c0",
        "type": "function",
        "function": {"name": "lookup", "arguments": '{"q": "refunds"}'},
    }

    lines = conversation_lines(
        arena,
        trajectory=[
            QUESTION,
            {"role": "assistant", "content": "", "tool_calls": [call]},
            {"role": "tool", "tool_call_id": "c0", "content": "5 days"},
        ],
    )

    assert [line.strip() for line in lines[-2:]] == [
        'assistant: lookup({"q": "refunds"})',
        "tool: 5 days",
    ]


@pytest.mark.parametrize(
    ("omitted", "said"), [("not_stored", "not stored"), ("too_large", "too large")]
)
def test_a_conversation_arena_left_out_says_why(
    arena: FakeArena, omitted: str, said: str
) -> None:
    lines = conversation_lines(arena, conversationOmitted=omitted)

    assert lines[-1].split(maxsplit=1) == ["Conversation", said]


def test_a_row_with_an_error_has_an_error_line_in_place_of_its_score(
    arena: FakeArena,
) -> None:
    lines = conversation_lines(arena, **{**FAILED_ROW, "trajectory": [QUESTION]})

    assert lines[0].split(maxsplit=1) == ["Error", "model: no reply"]
    assert not [line for line in lines if line.startswith("Score")]


# Errors


@pytest.mark.parametrize(
    ("line", "name", "said"),
    [
        (SUITE_EVAL, "faq", "has no eval 'faq'. Available evals: triage-gold."),
        (
            {**SUITE_EVAL, "evalRunId": None},
            "triage-gold",
            "has no result: it was skipped or has not started.",
        ),
    ],
    ids=["unknown", "no result"],
)
def test_an_eval_without_answers_gives_shows_error(
    arena: FakeArena, line: dict[str, Any], name: str, said: str
) -> None:
    arena.routes[("GET", SUITE_RUN_ROUTE)] = {**SUITE_RUN_VIEW, "evals": [line]}

    result = arena.agent("eval-runs", "answers", SUITE_RUN, "--eval", name)

    assert result.exit_code == 1, result.output
    assert said in " ".join(result.stderr.split())
    assert arena.gets(ANSWERS_ROUTE) == []


def test_arenas_refusal_is_an_error_and_prints_no_rows(arena: FakeArena) -> None:
    refusal = "This eval is still running. Its answers can be read once it succeeds."
    arena.routes[("GET", ANSWERS_ROUTE)] = lambda _query: (
        409,
        {"error": "eval_not_finished", "description": refusal},
    )

    result = arena.agent(*ANSWERS)

    assert (result.exit_code, result.stdout) == (1, "")
    assert refusal in " ".join(result.stderr.split())
