# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""What ``agent eval``, ``eval-runs`` and ``eval-suites resolve`` print (docs/design/af14-760-cli-output.md, "MR 3 in detail", Evals; docs/design/af7-33-eval-run-answers.md, promise 12; docs/design/af7-54-hidden-test-rows.md)."""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

import pytest

from tests.arena_views import (
    AGENT,
    COMPARISON,
    EVAL_QUOTE,
    EVAL_QUOTE_GPU,
    EVAL_QUOTE_LINE,
    EVAL_REPORT,
    EVAL_RESULT,
    EVAL_RUN,
    EVAL_RUN_VIEW,
    LIVE_MODEL,
    MODEL_VERSION,
    OTHER_VERSION,
    SUITE_EVAL,
    SUITE_RUN,
    SUITE_RUN_VIEW,
)
from tests.test_cli_account_output import printed
from tests.test_cli_command_cleanup import ROOT, FakeArena, page, refused, serve

ON_AGENT = ("--agent", AGENT)
SUITE_RUNS = f"{ROOT}/eval-suite-runs"
SUITE_RUN_ROUTE = f"{SUITE_RUNS}/{SUITE_RUN}"
EVAL_RUN_ROUTE = f"{ROOT}/eval-runs/{EVAL_RUN}"
RESOLVED = f"{ROOT}/eval-suites/release/resolved"
EVAL = ("eval", "--version", MODEL_VERSION)
SKIP = {"reason": "DatasetMissing", "message": "No dataset is named faq."}
SKIPPED_LINE = {
    **EVAL_QUOTE_LINE,
    "name": "faq",
    "skipped": SKIP,
    "heldOutRows": None,
    "gpuHours": 0.0,
    "gpuUsd": 0.0,
    "judge": None,
    "judgeUsd": 0.0,
    "estimateUsd": 0.0,
    "prompt": None,
    "takesPrompt": False,
    "sourceKind": None,
}
JUDGE = "zai-org/GLM-5.3-Flash"
# What an Arena from before an eval had a system prompt and its own judge leaves out.
NEW_FIELDS = ("prompt", "takesPrompt", "sourceKind", "judge")


def rubric(name: str, judge: str | None) -> dict[str, Any]:
    """A ResolvedRubricView of ``name``:v1."""
    return {
        "versionId": "01JB0000000000000000000001",
        "reference": f"{name}:v1",
        "judge": None if judge is None else {"kind": "managed", "model": judge},
    }


# A ResolvedEvalSuiteView of a dataset eval and an environment eval.
RESOLVED_SUITE: dict[str, Any] = {
    "name": "release",
    "version": 1,
    "reference": "release:v1",
    "compareWith": "live",
    "evals": [
        {
            "name": "triage-gold",
            "versionId": "01JT0000000000000000000001",
            "reference": "triage-gold:v1",
            "passIf": "not-degraded",
            "source": {
                "kind": "datasetVersion",
                "datasetVersionId": "01JW0000000000000000000002",
                "reference": "faq:v2",
                "heldOutFraction": 0.2,
            },
            "rubric": rubric("quality", "zai-org/GLM-5.3-Flash"),
            "compareRubric": None,
            "showReference": True,
        },
        {
            "name": "gsm-play",
            "versionId": "01JT0000000000000000000002",
            "reference": "gsm-play:v1",
            "passIf": None,
            "source": {
                "kind": "environmentVersion",
                "environmentVersionId": "01JE0000000000000000000002",
                "reference": "gsm:v1",
                "episodes": 50,
                "evalTasks": 200,
            },
            "rubric": rubric("exact", None),
            "compareRubric": None,
        },
    ],
}


@pytest.fixture
def arena() -> Iterator[FakeArena]:
    fake = FakeArena()
    fake.routes |= {
        ("POST", f"{SUITE_RUNS}/quote"): EVAL_QUOTE,
        ("POST", SUITE_RUNS): {**SUITE_RUN_VIEW, "state": "running"},
        ("GET", SUITE_RUNS): page(SUITE_RUN_VIEW),
        ("GET", SUITE_RUN_ROUTE): SUITE_RUN_VIEW,
        ("GET", f"{SUITE_RUNS}/latest"): SUITE_RUN_VIEW,
        ("POST", f"{SUITE_RUN_ROUTE}/stop"): SUITE_RUN_VIEW,
        ("GET", EVAL_RUN_ROUTE): EVAL_RUN_VIEW,
        ("GET", RESOLVED): RESOLVED_SUITE,
    }
    yield from serve(fake)


# eval


def test_eval_says_what_it_started_and_how_to_follow_it(arena: FakeArena) -> None:
    assert printed(arena, "agent", *EVAL, "--yes", *ON_AGENT) == [
        f"Started eval run {SUITE_RUN} (~$3.31).",
        f"Check status: arena agent eval-runs show {SUITE_RUN} --agent {AGENT}",
        f"Open: {arena.open_url(AGENT, 'eval-run', SUITE_RUN)}",
    ]


def test_eval_follows_the_run_without_an_agent_nobody_passed(arena: FakeArena) -> None:
    result = arena.cli("agent", *EVAL, "--yes", env={"ARENA_AGENT": AGENT})

    assert result.exit_code == 0, result.output
    assert (
        result.stdout.splitlines()[-2]
        == f"Check status: arena agent eval-runs show {SUITE_RUN}"
    )


def test_evals_notes_go_to_stderr(arena: FakeArena) -> None:
    offline = "The cluster lab is offline."
    arena.routes[("POST", f"{SUITE_RUNS}/quote")] = {
        **EVAL_QUOTE,
        "complete": False,
        "gpus": [{**EVAL_QUOTE_GPU, "reason": offline}],
        "evals": [EVAL_QUOTE_LINE, SKIPPED_LINE],
    }

    result = arena.agent(*EVAL, "--yes")

    assert result.exit_code == 0, result.output
    assert offline in result.stderr
    assert "faq is skipped: No dataset is named faq." in result.stderr
    assert len(result.stdout.splitlines()) == 3


# eval --quote


def without(view: dict[str, Any], names: tuple[str, ...]) -> dict[str, Any]:
    """``view`` less the fields ``names``."""
    return {name: value for name, value in view.items() if name not in names}


def quoted(arena: FakeArena, *lines: dict[str, Any], **changes: Any) -> list[str]:
    """The rows ``eval --quote`` prints for ``lines``."""
    arena.routes[("POST", f"{SUITE_RUNS}/quote")] = {
        **EVAL_QUOTE,
        "evals": list(lines),
        **changes,
    }
    return printed(arena, "agent", *EVAL, "--quote", *ON_AGENT)


def test_eval_quote_prints_a_row_per_eval_then_the_total(arena: FakeArena) -> None:
    assert printed(arena, "agent", *EVAL, "--quote", *ON_AGENT) == [
        "Eval\tRows\tSystem prompt\tJudge\tEstimate\tNote",
        f"triage-gold\t248\tsupport:v4\t{JUDGE}\t$1.92\t",
        f"triage-traffic\tabout 81\t\t{JUDGE}\t$1.39\t",
        "Total\t\t\t\t$3.31\t",
    ]


@pytest.mark.parametrize("output", ["table", "compact"])
@pytest.mark.parametrize(
    "comparison", ["pair-judge", JUDGE, None], ids=["two", "same", "older"]
)
def test_eval_quote_names_each_judge_once(
    arena: FakeArena, output: str, comparison: str | None
) -> None:
    """MKT39p P21. Show both distinct judges and accept an older API with just the scorer."""
    line = dict(EVAL_QUOTE_LINE)
    if comparison is not None:
        line["compareJudge"] = {**line["judge"], "model": comparison}
    arena.routes[("POST", f"{SUITE_RUNS}/quote")] = {**EVAL_QUOTE, "evals": [line]}

    row = printed(arena, "--output", output, "agent", *EVAL, "--quote", *ON_AGENT)[1]

    assert row.count(JUDGE) == 1
    assert row.count("pair-judge") == int(comparison == "pair-judge")


def test_eval_quote_json_keeps_both_judges(arena: FakeArena) -> None:
    """MKT39p P21. JSON preserves the whole reply including both judges and prices."""
    judge = {"model": "pair-judge", "inputUsdPerMtok": 2, "outputUsdPerMtok": 7}
    reply = {**EVAL_QUOTE, "evals": [{**EVAL_QUOTE_LINE, "compareJudge": judge}]}
    arena.routes[("POST", f"{SUITE_RUNS}/quote")] = reply

    result = arena.agent(*EVAL, "--quote", json_output=True)

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == reply


def test_eval_quote_says_none_for_an_eval_sent_with_no_system_prompt(
    arena: FakeArena,
) -> None:
    row = quoted(arena, {**EVAL_QUOTE_LINE, "prompt": None})[1]

    assert row == f"triage-gold\t248\tnone\t{JUDGE}\t$1.92\t"


def test_eval_quote_names_no_judge_when_nothing_is_judged(arena: FakeArena) -> None:
    row = quoted(arena, {**EVAL_QUOTE_LINE, "judge": None, "judgeUsd": 0.0})[1]

    assert row == "triage-gold\t248\tsupport:v4\t\t$1.92\t"


def test_eval_quote_with_a_judge_says_what_its_price_assumes(arena: FakeArena) -> None:
    lines = notes(arena, "--quote")

    assert any("Judge prices assume the judge scores every row." in n for n in lines)


def test_eval_quote_of_an_older_arena_leaves_the_prompt_and_judge_blank(
    arena: FakeArena,
) -> None:
    older = without(EVAL_QUOTE_LINE, NEW_FIELDS)

    assert quoted(arena, older, totalUsd=1.92) == [
        "Eval\tRows\tSystem prompt\tJudge\tEstimate\tNote",
        "triage-gold\t248\t\t\t$1.92\t",
        "Total\t\t\t\t$1.92\t",
    ]


def test_eval_quote_counts_thousands_of_rows(arena: FakeArena) -> None:
    exact = {**EVAL_QUOTE_LINE, "heldOutRows": 12000}
    estimated = {**exact, "heldOutRowsEstimated": True}

    rows = quoted(arena, exact, estimated)

    assert [row.split("\t")[1] for row in rows[1:3]] == ["12,000", "about 12,000"]


def test_eval_quote_says_why_an_eval_is_skipped_and_gives_it_no_estimate(
    arena: FakeArena,
) -> None:
    assert (
        quoted(arena, EVAL_QUOTE_LINE, SKIPPED_LINE)[2]
        == "faq\t\t\t\t\tskipped: No dataset is named faq."
    )


@pytest.mark.parametrize(
    ("changes", "estimate", "note"),
    [
        ({"forComparison": True}, "$1.92", "scores the compared version"),
        (
            {"reusedEvalRunId": EVAL_RUN, "estimateUsd": 0.0},
            "$0.00",
            "reuses an earlier run",
        ),
        ({"estimateUsd": None}, "", "not yet priced"),
        (
            {"window": {"from": "2026-12-01T09:00:00Z", "to": "2026-12-08T00:00:00Z"}},
            "$1.92",
            "2026-12-01 09:00 to 2026-12-08 00:00",
        ),
        (
            {
                "forComparison": True,
                "reusedEvalRunId": EVAL_RUN,
                "estimateUsd": None,
                "window": {
                    "from": "2026-12-01T09:00:00Z",
                    "to": "2026-12-08T00:00:00Z",
                },
            },
            "",
            (
                "scores the compared version, reuses an earlier run, not yet priced, "
                "2026-12-01 09:00 to 2026-12-08 00:00"
            ),
        ),
    ],
    ids=["compared", "reused", "unpriced", "window", "all"],
)
def test_eval_quote_notes_what_an_eval_does(
    arena: FakeArena, changes: dict[str, Any], estimate: str, note: str
) -> None:
    row = quoted(arena, {**EVAL_QUOTE_LINE, **changes})[1]

    assert row == f"triage-gold\t248\tsupport:v4\t{JUDGE}\t{estimate}\t{note}"


def test_an_incomplete_quotes_total_is_at_least_that(arena: FakeArena) -> None:
    lines = quoted(
        arena,
        EVAL_QUOTE_LINE,
        {**EVAL_QUOTE_LINE, "name": "faq", "estimateUsd": None},
        totalUsd=1.92,
        complete=False,
    )

    assert lines[-1] == "Total\t\t\t\tat least $1.92\t"


@pytest.mark.parametrize(
    "machines",
    [
        {"gpus": [{**EVAL_QUOTE_GPU, "hourlyUsd": None, "reason": "No class fits."}]},
        {
            "gpus": [],
            "cpuNode": {"shape": None, "hourlyUsd": None, "reason": "No class fits."},
        },
    ],
    ids=["gpu", "cpu node"],
)
def test_the_machines_reasons_go_to_stderr(
    arena: FakeArena, machines: dict[str, Any]
) -> None:
    arena.routes[("POST", f"{SUITE_RUNS}/quote")] = {
        **EVAL_QUOTE,
        "complete": False,
        **machines,
    }

    result = arena.agent(*EVAL, "--quote")

    assert result.exit_code == 0, result.output
    assert "No class fits." in result.stderr
    assert "No class fits." not in result.stdout


def test_eval_quote_as_a_table_aligns_the_estimates(arena: FakeArena) -> None:
    lines = printed(arena, "--output", "table", "agent", *EVAL, "--quote", *ON_AGENT)

    assert lines[0].split() == [
        "Eval",
        "Rows",
        "System",
        "prompt",
        "Judge",
        "Estimate",
        "Note",
    ]
    ends = {line.rstrip().index("$") + len("$1.92") for line in lines[1:]}
    assert len(ends) == 1


# eval-runs list


def test_eval_runs_list_prints_the_five_columns(arena: FakeArena) -> None:
    running = {**SUITE_RUN_VIEW, "model": LIVE_MODEL, "state": "running"}
    arena.routes[("GET", SUITE_RUNS)] = page(SUITE_RUN_VIEW, running)

    assert printed(arena, "agent", "eval-runs", "list", *ON_AGENT) == [
        "ID\tModel\tSuite\tStatus\tCreated",
        f"{SUITE_RUN}\tsupport-cispo, best\trelease:v1\tSucceeded\t2026-12-17 07:19",
        f"{SUITE_RUN}\tv2\trelease:v1\tRunning\t2026-12-17 07:19",
    ]


# eval-runs show and latest


def shown(arena: FakeArena, *command: str, **changes: Any) -> list[str]:
    """The lines ``eval-runs show`` or ``latest`` prints once the run has ``changes``."""
    view = {**SUITE_RUN_VIEW, **changes}
    arena.routes[("GET", SUITE_RUN_ROUTE)] = view
    arena.routes[("GET", f"{SUITE_RUNS}/latest")] = view
    lines = printed(arena, "agent", "eval-runs", *command, *ON_AGENT)
    return [line for line in lines if line]


def without_prompts(lines: list[str]) -> list[str]:
    """``lines`` with the evals table's ``System prompt`` column, if any, taken out."""
    top = next(i for i, line in enumerate(lines) if line.startswith("Eval\t"))
    header = lines[top].split("\t")
    if "System prompt" not in header:
        return lines
    column = header.index("System prompt")
    table = [line.split("\t") for line in lines[top:]]
    return lines[:top] + [
        "\t".join(cells[:column] + cells[column + 1 :]) for cells in table
    ]


@pytest.mark.parametrize("command", [("show", SUITE_RUN), ("latest",)])
def test_an_eval_run_prints_its_lines_then_its_evals(
    arena: FakeArena, command: tuple[str, ...]
) -> None:
    assert without_prompts(shown(arena, *command)) == [
        "model: support-cispo, best",
        "suite: release:v1",
        "status: Succeeded",
        "created: 2026-12-17 07:19",
        f"id: {SUITE_RUN}",
        f"open: {arena.open_url(AGENT, 'eval-run', SUITE_RUN)}",
        "Eval\tStatus\tScore\tRows scored\tNote",
        "triage-gold\tSucceeded\t0.82 (0.79 to 0.85)\t248\t",
    ]


def test_an_eval_run_names_the_model_it_compares_with(arena: FakeArena) -> None:
    lines = shown(
        arena,
        *("show", SUITE_RUN),
        compareWith={"model": LIVE_MODEL, "suiteRunId": None, "managedBase": False},
    )

    assert lines[2:5] == [
        "status: Succeeded",
        "compared with: v2",
        "created: 2026-12-17 07:19",
    ]


def test_an_eval_run_says_what_each_eval_must_show_and_what_became_of_it(
    arena: FakeArena,
) -> None:
    lines = shown(
        arena,
        *("show", SUITE_RUN),
        state="partial",
        evals=[
            {**SUITE_EVAL, "passIf": "not-degraded", "reused": True},
            {
                **SUITE_EVAL,
                "name": "gsm-play",
                "passIf": "improved",
                "phase": "Failed",
                "message": "The judge refused.",
                "result": None,
            },
            {
                **SUITE_EVAL,
                "name": "faq",
                "evalVersionId": None,
                "evalRunId": None,
                "phase": None,
                "skipped": SKIP,
                "result": None,
            },
        ],
    )

    assert without_prompts(lines)[6:] == [
        "Eval\tStatus\tScore\tRows scored\tPass if\tNote",
        "triage-gold\tSucceeded\t0.82 (0.79 to 0.85)\t248\tnot degraded\treused",
        "gsm-play\tFailed\t\t\timproved\tThe judge refused.",
        "faq\tSkipped\t\t\t\tNo dataset is named faq.",
    ]


# AF7.34 promises 10 and 11: the system prompts an eval run shows.


def test_an_eval_run_lists_each_evals_system_prompt(arena: FakeArena) -> None:
    lines = shown(
        arena,
        *("show", SUITE_RUN),
        evals=[
            SUITE_EVAL,
            {**SUITE_EVAL, "name": "faq", "prompt": None},
            {**SUITE_EVAL, "name": "gsm-play", "prompt": None, "takesPrompt": False},
        ],
    )

    header, *rows = [line.split("\t") for line in lines if "\t" in line]
    assert "System prompt" in header
    column = header.index("System prompt")
    assert [(row[0], row[column]) for row in rows] == [
        ("triage-gold", "support:v4"),
        ("faq", "none"),
        ("gsm-play", ""),
    ]


def compared(
    arena: FakeArena,
    prompt: str | None,
    suite_run: str | None = SUITE_RUN,
    takes_prompt: bool = True,
) -> list[str]:
    """The ``compared with`` lines of a run whose compared side was sent ``prompt``."""
    lines = shown(
        arena,
        *("show", SUITE_RUN),
        compareWith={
            "model": LIVE_MODEL,
            "suiteRunId": suite_run,
            "managedBase": False,
            "prompt": prompt,
        },
        evals=[
            {
                **SUITE_EVAL,
                "prompt": "support:v4" if takes_prompt else None,
                "takesPrompt": takes_prompt,
            }
        ],
    )
    return [line for line in lines if line.startswith("compared with")]


@pytest.mark.parametrize(
    ("prompt", "line"),
    [
        ("default:v1", "compared with: v2, system prompt default:v1"),
        (None, "compared with: v2, no system prompt"),
    ],
    ids=["a prompt", "no prompt"],
)
def test_an_eval_run_names_the_system_prompt_of_the_side_it_compares_with(
    arena: FakeArena, prompt: str | None, line: str
) -> None:
    assert compared(arena, prompt) == [line]


def test_one_eval_taking_a_prompt_is_enough_to_name_the_compared_sides(
    arena: FakeArena,
) -> None:
    lines = shown(
        arena,
        *("show", SUITE_RUN),
        compareWith={
            "model": LIVE_MODEL,
            "suiteRunId": SUITE_RUN,
            "managedBase": False,
            "prompt": "default:v1",
        },
        evals=[
            {**SUITE_EVAL, "name": "gsm-play", "prompt": None, "takesPrompt": False},
            SUITE_EVAL,
        ],
    )

    assert [line for line in lines if line.startswith("compared with")] == [
        "compared with: v2, system prompt default:v1"
    ]


def test_an_eval_run_taking_no_prompt_names_none_for_the_side_it_compares_with(
    arena: FakeArena,
) -> None:
    assert compared(arena, None, takes_prompt=False) == ["compared with: v2"]


def test_an_eval_run_names_no_prompt_for_a_compared_run_that_cannot_be_read(
    arena: FakeArena,
) -> None:
    assert compared(arena, None, suite_run=None) == ["compared with: v2"]


# eval-runs show --eval

SHOW_EVAL = ("eval-runs", "show", SUITE_RUN, "--eval", "triage-gold")


def serve_line(arena: FakeArena, line: dict[str, Any]) -> None:
    """The suite run compares with the live model, and its one eval reads ``line``."""
    arena.routes[("GET", SUITE_RUN_ROUTE)] = {
        **SUITE_RUN_VIEW,
        "compareWith": {
            "model": LIVE_MODEL,
            "suiteRunId": None,
            "managedBase": False,
        },
        "evals": [line],
    }


def show_eval(arena: FakeArena, **changes: Any) -> list[str]:
    """The lines ``eval-runs show --eval`` prints once the eval run has ``changes``."""
    arena.routes[("GET", EVAL_RUN_ROUTE)] = {**EVAL_RUN_VIEW, **changes}
    return printed(arena, "agent", *SHOW_EVAL, *ON_AGENT)


def test_an_eval_prints_its_score_judge_and_costs_with_its_run_id_last(
    arena: FakeArena,
) -> None:
    assert show_eval(arena) == [
        "status: Succeeded",
        "score: 0.82 (0.79 to 0.85)",
        "rows scored: 248",
        "judge: zai-org/GLM-5.3-Flash",
        "time to first token: p50 336 ms, p95 480 ms",
        "model cost: $1.23",
        "system prompt: support:v4",
        "created: 2026-12-17 07:19",
        f"id: {EVAL_RUN}",
    ]


# Hidden rows (docs/design/af7-54-hidden-test-rows.md, "What people see")

VISIBLE_ROWS = {
    "score": {"point": "0.8200", "lower": "0.7600", "upper": "0.8800"},
    "conversations": 140,
    "errored": 0,
}
HIDDEN_ROWS = {
    "score": {"point": "0.7400", "lower": "0.6300", "upper": "0.8500"},
    "conversations": 60,
    "errored": 3,
}
NO_ROWS = {"score": None, "conversations": 0, "errored": 0}


def hiding(hidden: dict[str, Any]) -> dict[str, Any]:
    """The result and report of an eval of 140 visible rows and ``hidden`` ones, 0.80 over all."""
    score = {"point": "0.7960", "lower": "0.7400", "upper": "0.8500"}
    scored = 140 + hidden["conversations"]
    summary = {
        **EVAL_REPORT["summary"],
        "score": score,
        "conversations": scored,
        "errored": hidden["errored"],
        "heldOut": scored + hidden["errored"],
        "visible": VISIBLE_ROWS,
        "hidden": hidden,
    }
    return {
        "result": {**EVAL_RESULT, "score": score, "judged": scored},
        "report": {**EVAL_REPORT, "summary": summary},
    }


def test_an_eval_that_hides_rows_gains_one_line_with_both_scores(
    arena: FakeArena,
) -> None:
    lines = show_eval(arena, **hiding(HIDDEN_ROWS))

    both = (
        "score split: 0.82 (0.76 to 0.88) on 140 rows you can read, "
        "0.74 (0.63 to 0.85) on 60 hidden rows"
    )
    assert both in lines
    assert [line for line in lines if line != both] == [
        "status: Succeeded",
        "score: 0.80 (0.74 to 0.85)",
        "rows scored: 200",
        "rows failed: 3",
        "judge: zai-org/GLM-5.3-Flash",
        "time to first token: p50 336 ms, p95 480 ms",
        "model cost: $1.23",
        "system prompt: support:v4",
        "created: 2026-12-17 07:19",
        f"id: {EVAL_RUN}",
    ]


def test_an_eval_whose_hidden_rows_all_failed_says_none_could_be_scored(
    arena: FakeArena,
) -> None:
    hidden = {"score": None, "conversations": 0, "errored": 60}

    lines = show_eval(arena, **hiding(hidden))

    assert (
        "score split: 0.82 (0.76 to 0.88) on 140 rows you can read, "
        "none of the 60 hidden rows could be scored" in lines
    )


def test_an_eval_whose_share_left_no_hidden_row_says_no_rows_were_hidden(
    arena: FakeArena,
) -> None:
    lines = show_eval(arena, **hiding(NO_ROWS))

    assert (
        "score split: 0.82 (0.76 to 0.88) on 140 rows you can read, "
        "no rows were hidden" in lines
    )


def test_json_of_an_eval_that_hides_rows_is_arenas_reply(arena: FakeArena) -> None:
    view = {**EVAL_RUN_VIEW, **hiding(HIDDEN_ROWS)}
    arena.routes[("GET", EVAL_RUN_ROUTE)] = view

    result = arena.agent(*SHOW_EVAL, json_output=True)

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == view
    assert result.stderr == ""


def test_an_eval_leaves_out_a_time_and_a_cost_arena_did_not_measure(
    arena: FakeArena,
) -> None:
    summary = {
        **EVAL_REPORT["summary"],
        "ttftP50Ms": None,
        "ttftP95Ms": None,
        "costUsd": None,
    }

    assert show_eval(arena, report={**EVAL_REPORT, "summary": summary}) == [
        "status: Succeeded",
        "score: 0.82 (0.79 to 0.85)",
        "rows scored: 248",
        "judge: zai-org/GLM-5.3-Flash",
        "system prompt: support:v4",
        "created: 2026-12-17 07:19",
        f"id: {EVAL_RUN}",
    ]


def test_an_eval_says_how_many_conversations_were_left_out_for_their_prompt(
    arena: FakeArena,
) -> None:
    """docs/design/prompt-aware-evals.md, S23: 188 held out and 12 left out are 200."""
    summary = {
        **EVAL_REPORT["summary"],
        "conversations": 188,
        "heldOut": 188,
        "promptUnknown": 12,
    }

    assert (
        "12 of 200 conversations left out: "
        "Arena can't tell which prompt they were recorded with"
    ) in show_eval(arena, report={**EVAL_REPORT, "summary": summary})


def test_an_eval_prints_its_failed_rows_comparison_and_harness(
    arena: FakeArena,
) -> None:
    summary = {**EVAL_REPORT["summary"], "errored": 3}
    serve_line(arena, {**SUITE_EVAL, "comparison": COMPARISON})

    lines = show_eval(
        arena,
        harness="codex@0.177.4",
        harnessConfig={"name": "codex", "version": 2},
        report={**EVAL_REPORT, "summary": summary},
    )

    assert lines == [
        "status: Succeeded",
        "score: 0.82 (0.79 to 0.85)",
        "rows scored: 248",
        "rows failed: 3",
        "against live: improved by 0.05 (0.01 to 0.09), wins or ties 62%",
        "judge: zai-org/GLM-5.3-Flash",
        "time to first token: p50 336 ms, p95 480 ms",
        "model cost: $1.23",
        "system prompt: support:v4",
        "harness: codex@0.177.4, codex:v2",
        "created: 2026-12-17 07:19",
        f"id: {EVAL_RUN}",
    ]


@pytest.mark.parametrize(
    ("phase", "message", "status"),
    [
        ("Running", None, "status: Running"),
        ("Failed", "The judge refused.", "status: Failed: The judge refused."),
        ("Pending", "Waiting for machines.", "status: Pending: Waiting for machines."),
    ],
)
def test_an_eval_without_a_result_prints_its_status_and_why(
    arena: FakeArena, phase: str, message: str | None, status: str
) -> None:
    lines = show_eval(arena, phase=phase, message=message, report=None, result=None)

    assert lines == [
        status,
        "system prompt: support:v4",
        "created: 2026-12-17 07:19",
        f"id: {EVAL_RUN}",
    ]


def test_an_eval_sent_with_no_system_prompt_says_none(arena: FakeArena) -> None:
    assert "system prompt: none" in show_eval(arena, prompt=None)


def test_an_eval_that_takes_no_system_prompt_has_no_line_for_it(
    arena: FakeArena,
) -> None:
    lines = show_eval(arena, prompt=None, takesPrompt=False)

    assert [line.partition(": ")[0] for line in lines] == [
        "status",
        "score",
        "rows scored",
        "judge",
        "time to first token",
        "model cost",
        "created",
        "id",
    ]


def test_an_eval_of_an_older_arena_has_no_line_for_its_system_prompt(
    arena: FakeArena,
) -> None:
    arena.routes[("GET", EVAL_RUN_ROUTE)] = without(EVAL_RUN_VIEW, NEW_FIELDS)

    lines = printed(arena, "agent", *SHOW_EVAL, *ON_AGENT)

    assert lines[-3:] == [
        "model cost: $1.23",
        "created: 2026-12-17 07:19",
        f"id: {EVAL_RUN}",
    ]


NO_ANSWER_KEY = "No answer key: the judge's opinion, not accuracy"


@pytest.mark.parametrize(
    ("reused", "note"), [(False, NO_ANSWER_KEY), (True, f"reused. {NO_ANSWER_KEY}")]
)
def test_an_eval_run_notes_a_score_with_no_answer_key(
    arena: FakeArena, reused: bool, note: str
) -> None:
    line = {**SUITE_EVAL, "noAnswerKey": True, "reused": reused}

    lines = shown(arena, "show", SUITE_RUN, evals=[line])

    assert without_prompts(lines)[-1] == (
        f"triage-gold\tSucceeded\t0.82 (0.79 to 0.85)\t248\t{note}"
    )


def test_an_eval_run_notes_no_answer_key_only_beside_a_score(
    arena: FakeArena,
) -> None:
    line = {
        **SUITE_EVAL,
        "noAnswerKey": True,
        "phase": "Failed",
        "message": "The judge refused.",
        "result": None,
    }

    lines = shown(arena, "show", SUITE_RUN, evals=[line])

    assert without_prompts(lines)[-1].split("\t")[-1] == "The judge refused."


def test_an_eval_with_no_answer_key_says_so_under_its_score(arena: FakeArena) -> None:
    serve_line(arena, {**SUITE_EVAL, "noAnswerKey": True})

    assert show_eval(arena)[1:3] == [
        "score: 0.82 (0.79 to 0.85)",
        f"note: {NO_ANSWER_KEY}",
    ]


def against(arena: FakeArena, **changes: Any) -> str:
    """The line ``show --eval`` prints for a comparison with ``changes``."""
    serve_line(arena, {**SUITE_EVAL, "comparison": {**COMPARISON, **changes}})
    lines = show_eval(arena)
    [line] = [line for line in lines if line.startswith("against live: ")]
    return line.removeprefix("against live: ")


@pytest.mark.parametrize(
    ("outcome", "change", "said"),
    [
        (
            "degraded",
            {"point": "-0.0500", "lower": "-0.0900", "upper": "-0.0100"},
            "degraded by 0.05 (-0.09 to -0.01), wins or ties 62%",
        ),
        (
            "uncertain",
            {"point": "0.0100", "lower": "-0.0200", "upper": "0.0400"},
            "no clear change: 0.01 (-0.02 to 0.04), wins or ties 62%",
        ),
        (
            "uncertain",
            {"point": "-0.0100", "lower": "-0.0400", "upper": "0.0200"},
            "no clear change: -0.01 (-0.04 to 0.02), wins or ties 62%",
        ),
    ],
    ids=["degraded", "uncertain", "uncertain down"],
)
def test_against_live_says_how_the_score_changed(
    arena: FakeArena, outcome: str, change: dict[str, str], said: str
) -> None:
    assert against(arena, outcome=outcome, scoreChange=change) == said


@pytest.mark.parametrize("judged", [1, 0], ids=["one verdict", "older job"])
def test_too_few_verdicts_explain_the_missing_preference_after_the_change(
    arena: FakeArena, judged: int
) -> None:
    """MKT39ag 4. The score change survives too few verdicts, including old zero-verdict results."""
    line = against(
        arena,
        winOrTieRate=None,
        outcomes=None,
        notJudged="too_few_judged",
        judgedPairs=judged,
    )

    assert line == (
        "improved by 0.05 (0.01 to 0.09), answers not compared: "
        "the judge failed on too many rows"
    )


@pytest.mark.parametrize(
    ("reason", "explanation"),
    [
        ("no_criteria", "the rubric gives the judge nothing to compare on"),
        ("no_judge", "the rubric has no judge"),
        ("environment", "environment evals aren't judged head to head"),
        ("something_new", "not judged head to head"),
    ],
)
def test_against_live_explains_why_the_answers_were_not_compared(
    arena: FakeArena, reason: str, explanation: str
) -> None:
    """MKT39ag 6. The CLI gives the web's reason in place of a win rate."""
    line = against(
        arena,
        winOrTieRate=None,
        outcomes=None,
        notJudged=reason,
        judgedPairs=0,
    )

    assert (
        line == f"improved by 0.05 (0.01 to 0.09), answers not compared: {explanation}"
    )


FAILED = {
    "versusModelVersionId": OTHER_VERSION,
    "reason": "failed",
    "message": "The live eval failed.",
}
PENDING = {
    "versusModelVersionId": OTHER_VERSION,
    "reason": "pending",
    "message": "The live eval is still running.",
}


def test_a_failed_judge_keeps_the_reason_and_advice_instead_of_a_change(
    arena: FakeArena,
) -> None:
    """MKT39ag 2. A failed comparison shows the API's reason and message."""
    message = (
        "JudgeFailedError: The rubric's judge failed on all 2 rows: it could not be reached, "
        "refused the call or gave no verdict Arena could read. If it runs on your own key or "
        "cluster, check its address, key and model, then run the eval again."
    )
    serve_line(arena, {**SUITE_EVAL, "notCompared": {**FAILED, "message": message}})

    assert against_lines(show_eval(arena)) == [f"against live: not compared: {message}"]


# How the eval compared in the suite run that first made it, before this one reused it.
ANOTHER_RUNS = {
    **COMPARISON,
    "comparisonId": "01JM0000000000000000000002",
    "outcome": "degraded",
    "scoreChange": {"point": "-0.0500", "lower": "-0.0900", "upper": "-0.0100"},
}
IMPROVED = "against live: improved by 0.05 (0.01 to 0.09), wins or ties 62%"
NOT_COMPARED = [
    pytest.param(
        {"notCompared": FAILED},
        ["against live: not compared: The live eval failed."],
        id="failed",
    ),
    pytest.param(
        {"notCompared": PENDING}, ["against live: not compared yet"], id="pending"
    ),
]


def against_lines(lines: list[str]) -> list[str]:
    """The lines about a comparison."""
    return [line for line in lines if line.startswith("against")]


@pytest.mark.parametrize(
    ("line", "said"),
    [
        pytest.param({"comparison": COMPARISON}, [IMPROVED], id="compared"),
        *NOT_COMPARED,
        pytest.param({}, [], id="nothing to compare"),
    ],
)
def test_against_live_is_this_suite_runs_comparison_not_another_runs(
    arena: FakeArena, line: dict[str, Any], said: list[str]
) -> None:
    serve_line(arena, {**SUITE_EVAL, "reused": True, **line})

    lines = show_eval(arena, result={**EVAL_RESULT, "comparison": ANOTHER_RUNS})

    assert against_lines(lines) == said


@pytest.mark.parametrize(
    ("result", "said"),
    [
        pytest.param({"comparison": COMPARISON}, [IMPROVED], id="compared"),
        *NOT_COMPARED,
        pytest.param({}, [], id="nothing to compare"),
    ],
)
def test_against_live_of_an_older_arena_is_the_eval_runs_comparison(
    arena: FakeArena, result: dict[str, Any], said: list[str]
) -> None:
    serve_line(arena, without(SUITE_EVAL, ("comparison", "notCompared")))

    lines = show_eval(arena, result={**EVAL_RESULT, **result})

    assert against_lines(lines) == said


def test_a_comparison_with_a_version_no_longer_live_puts_its_id_first(
    arena: FakeArena,
) -> None:
    serve_line(
        arena, {**SUITE_EVAL, "comparison": {**COMPARISON, "versusIsLive": False}}
    )

    lines = show_eval(arena)

    assert (
        f"against: {OTHER_VERSION}: improved by 0.05 (0.01 to 0.09), wins or ties 62%"
        in lines
    )


def test_an_evals_warning_goes_to_stderr(arena: FakeArena) -> None:
    warning = "Only 12 rows were judged, so the score is noisy."
    arena.routes[("GET", EVAL_RUN_ROUTE)] = {
        **EVAL_RUN_VIEW,
        "result": {**EVAL_RESULT, "warning": warning},
    }

    result = arena.agent(*SHOW_EVAL)

    assert result.exit_code == 0, result.output
    assert warning in " ".join(result.stderr.split())
    assert "noisy" not in result.stdout


def check_table(arena: FakeArena, *checks: dict[str, Any]) -> list[str]:
    """What ``show --eval`` prints after its lines for an eval with ``checks``."""
    summary = {**EVAL_REPORT["summary"], "checks": list(checks)}
    lines = show_eval(arena, report={**EVAL_REPORT, "summary": summary})
    return [line for line in lines[lines.index(f"id: {EVAL_RUN}") + 1 :] if line]


def check_rate(name: str, passed: int, failed: int, **fields: Any) -> dict[str, Any]:
    """An EvalCheckRate of a check that applied to every row."""
    return {
        "name": name,
        "question": f"Is it {name}?",
        "passed": passed,
        "failed": failed,
        "notApplicable": 0,
        **fields,
    }


def test_an_eval_prints_each_checks_pass_rate_in_the_rubrics_order(
    arena: FakeArena,
) -> None:
    polite = check_rate(
        "polite",
        8,
        1,
        notApplicable=1,
        notAnswered=2,
        rate={"point": "0.8889", "lower": "0.5712", "upper": "0.9801"},
    )
    cites_source = check_rate(
        "cites_source",
        4,
        6,
        rate={"point": "0.4000", "lower": "0.1682", "upper": "0.6873"},
    )

    assert check_table(arena, polite, cites_source) == [
        "Check\tPass rate\tPassed\tFailed\tDidn't apply\tNot answered",
        "polite\t0.89 (0.57 to 0.98)\t8\t1\t1\t2",
        "cites_source\t0.40 (0.17 to 0.69)\t4\t6\t0\t0",
    ]


def test_the_checks_of_an_eval_that_hides_rows_say_they_cover_the_rows_you_can_read(
    arena: FakeArena,
) -> None:
    never = check_rate("polite", 0, 0, notApplicable=140)
    scored = hiding(HIDDEN_ROWS)
    scored["report"]["summary"]["checks"] = [never]

    lines = show_eval(arena, **scored)

    after = [line for line in lines[lines.index(f"id: {EVAL_RUN}") + 1 :] if line]
    assert after == [
        "Checks cover the rows you can read.",
        "Check\tPass rate\tPassed\tFailed\tDidn't apply\tNot answered",
        "polite\t\t0\t0\t140\t0",
    ]


def test_a_check_that_applied_to_no_row_has_no_pass_rate(arena: FakeArena) -> None:
    never = check_rate("polite", 0, 0, notApplicable=10)

    assert check_table(arena, never)[1:] == ["polite\t\t0\t0\t10\t0"]


# eval-runs stop


def test_stopping_an_eval_run_says_so(arena: FakeArena) -> None:
    assert printed(arena, "agent", "eval-runs", "stop", SUITE_RUN, *ON_AGENT) == [
        f"Stopping eval run {SUITE_RUN}."
    ]


# eval-suites resolve


def test_resolve_prints_the_suite_then_what_each_eval_scores(arena: FakeArena) -> None:
    lines = printed(arena, "agent", "eval-suites", "resolve", "release", *ON_AGENT)

    assert [line for line in lines if line] == [
        "suite: release:v1",
        "compared with: live",
        "Eval\tScores on\tRows\tRubric\tJudge\tPass if",
        (
            "triage-gold\tfaq:v2\t20% held out\tquality:v1\t"
            "zai-org/GLM-5.3-Flash\tnot degraded"
        ),
        "gsm-play\tgsm:v1\t50 episodes\texact:v1\t\t",
    ]


@pytest.mark.parametrize(
    ("compare_with", "line"), [("v2", ["compared with: v2"]), ("none", [])]
)
def test_resolve_says_what_the_suite_compares_with(
    arena: FakeArena, compare_with: str, line: list[str]
) -> None:
    arena.routes[("GET", RESOLVED)] = {**RESOLVED_SUITE, "compareWith": compare_with}

    lines = printed(arena, "agent", "eval-suites", "resolve", "release", *ON_AGENT)

    assert lines[0] == "suite: release:v1"
    assert [line for line in lines if line.startswith("compared with")] == line


# --json


@pytest.mark.parametrize(
    ("args", "route", "reply"),
    [
        (
            ("eval-runs", "stop", SUITE_RUN),
            ("POST", f"{SUITE_RUN_ROUTE}/stop"),
            SUITE_RUN_VIEW,
        ),
        (("eval-suites", "resolve", "release"), ("GET", RESOLVED), RESOLVED_SUITE),
        ((*EVAL, "--quote"), ("POST", f"{SUITE_RUNS}/quote"), EVAL_QUOTE),
        (("eval-runs", "show", SUITE_RUN), ("GET", SUITE_RUN_ROUTE), SUITE_RUN_VIEW),
        (("eval-runs", "latest"), ("GET", f"{SUITE_RUNS}/latest"), SUITE_RUN_VIEW),
        (("eval-runs", "list"), ("GET", SUITE_RUNS), page(SUITE_RUN_VIEW)),
    ],
    ids=["stop", "resolve", "quote", "show", "latest", "list"],
)
def test_json_is_arenas_reply_from_one_request(
    arena: FakeArena, args: tuple[str, ...], route: tuple[str, str], reply: Any
) -> None:
    result = arena.agent(*args, json_output=True)

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == reply
    assert result.stderr == ""
    assert arena.paths() == [route]


def test_json_of_an_eval_is_its_run_with_the_report(arena: FakeArena) -> None:
    result = arena.agent(*SHOW_EVAL, json_output=True)

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == EVAL_RUN_VIEW
    assert result.stderr == ""


# The quote's harness and warnings (docs/design/af14-1050b-harness-output.md, promises 2, 3 and 5)

PLAYED = {"harness": "codex@0.98.0", "harnessConfig": "codex:v2"}
HARNESS_LINE = "Harness: codex@0.98.0, config codex:v2"
ARCHIVED = (
    "harness_config codex:v2 is archived; the run would still use it. Name a version "
    "that isn't archived, or leave the version off for the current one."
)
OTHER_WARNING = "The harness is slow to start."
# With --quote, and with neither --quote nor --yes, where it asks to start.
QUOTED_OR_ASKED = pytest.mark.parametrize(
    "flags", [("--quote",), ()], ids=["--quote", "asks to start"]
)


def notes(arena: FakeArena, *flags: str, **changes: Any) -> list[str]:
    """The lines ``eval`` prints on stderr once its quote has ``changes``."""
    arena.routes[("POST", f"{SUITE_RUNS}/quote")] = {**EVAL_QUOTE, **changes}
    return arena.agent(*EVAL, *flags).stderr.splitlines()


@QUOTED_OR_ASKED
def test_eval_names_the_quotes_harness_and_its_config_on_stderr(
    arena: FakeArena, flags: tuple[str, ...]
) -> None:
    lines = notes(arena, *flags, **PLAYED)

    assert [line for line in lines if "arness" in line] == [HARNESS_LINE]


@QUOTED_OR_ASKED
def test_eval_names_a_harness_with_no_config_alone(
    arena: FakeArena, flags: tuple[str, ...]
) -> None:
    lines = notes(arena, *flags, harness="codex@0.98.0")

    assert [line for line in lines if "arness" in line] == ["Harness: codex@0.98.0"]


@QUOTED_OR_ASKED
def test_eval_says_nothing_of_a_harness_or_a_warning_when_arena_sends_none(
    arena: FakeArena, flags: tuple[str, ...]
) -> None:
    lines = notes(arena, *flags)

    assert [line for line in lines if "arness" in line or "Warning" in line] == []


@QUOTED_OR_ASKED
def test_eval_prints_each_of_the_quotes_warnings_on_stderr(
    arena: FakeArena, flags: tuple[str, ...]
) -> None:
    lines = notes(arena, *flags, warnings=[ARCHIVED, OTHER_WARNING])

    assert [line for line in lines if line.startswith("Warning: ")] == [
        f"Warning: {ARCHIVED}",
        f"Warning: {OTHER_WARNING}",
    ]


def test_eval_names_the_harness_and_warns_before_it_asks_to_start(
    arena: FakeArena,
) -> None:
    lines = notes(arena, **PLAYED, warnings=[ARCHIVED])

    # The question is the one line with the quote's total.
    [question] = [n for n, line in enumerate(lines) if "$3.31" in line]
    assert {HARNESS_LINE, f"Warning: {ARCHIVED}"} <= set(lines[:question])


def test_eval_quotes_table_is_the_same_with_a_harness_and_a_warning(
    arena: FakeArena,
) -> None:
    before = printed(arena, "agent", *EVAL, "--quote", *ON_AGENT)
    arena.routes[("POST", f"{SUITE_RUNS}/quote")] = {
        **EVAL_QUOTE,
        **PLAYED,
        "warnings": [ARCHIVED],
    }

    assert printed(arena, "agent", *EVAL, "--quote", *ON_AGENT) == before


def test_eval_quote_as_json_is_arenas_reply_alone_with_a_harness_and_warnings(
    arena: FakeArena,
) -> None:
    reply = {**EVAL_QUOTE, **PLAYED, "warnings": [ARCHIVED]}
    arena.routes[("POST", f"{SUITE_RUNS}/quote")] = reply

    result = arena.agent(*EVAL, "--quote", json_output=True)

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == reply
    assert result.stderr == ""


def test_eval_as_json_names_the_harness_and_warns_on_stderr(arena: FakeArena) -> None:
    arena.routes[("POST", f"{SUITE_RUNS}/quote")] = {
        **EVAL_QUOTE,
        **PLAYED,
        "warnings": [ARCHIVED],
    }

    result = arena.agent(*EVAL, "--yes", json_output=True)

    assert result.exit_code == 0, result.output
    assert {HARNESS_LINE, f"Warning: {ARCHIVED}"} <= set(result.stderr.splitlines())
    assert json.loads(result.stdout) == {**SUITE_RUN_VIEW, "state": "running"}


def test_eval_as_json_names_the_harness_and_warns_before_it_starts(
    arena: FakeArena,
) -> None:
    """A refused start still has both lines, ahead of Arena's refusal."""
    arena.routes |= {
        ("POST", f"{SUITE_RUNS}/quote"): {
            **EVAL_QUOTE,
            **PLAYED,
            "warnings": [ARCHIVED],
        },
        ("POST", SUITE_RUNS): refused,
    }

    result = arena.agent(*EVAL, "--yes", json_output=True)

    assert result.exit_code == 1, result.output
    before, refusal, _ = result.stderr.partition("Not allowed here.")
    assert refusal
    assert {HARNESS_LINE, f"Warning: {ARCHIVED}"} <= set(before.splitlines())


# AF14.1390: an after-run eval scored on the training dataset

TRAINING_RUN = "01JR0000000000000000000001"
TRAINING_ROWS = {
    "evalRunId": EVAL_RUN,
    "heldOut": {"source": "trainingDataset", "dataset": "faq:v2"},
}


@pytest.mark.parametrize(
    ("answer", "says"),
    [
        ((200, {"afterRunEval": TRAINING_ROWS}), True),
        ((404, {"error": "not_found", "description": "No training run."}), False),
    ],
    ids=["training run kept", "training run archived"],
)
def test_an_after_run_eval_says_it_scored_the_training_datasets_rows(
    arena: FakeArena, answer: tuple[int, dict], says: bool
) -> None:
    arena.routes[("GET", f"{ROOT}/training-runs/{TRAINING_RUN}")] = lambda _: answer

    lines = shown(
        arena, "show", SUITE_RUN, trigger="after_run", trainingRunId=TRAINING_RUN
    )

    assert any("faq:v2" in line for line in lines) is says
