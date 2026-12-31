# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""The lines and rows the eval commands print, from Arena's replies."""

from __future__ import annotations

from agilerl.cli_agent_views import message_body, message_text
from agilerl.cli_run_views import answer_key_note, harness_text, with_reason
from agilerl.formatting import (
    count,
    first_token,
    interval,
    moment,
    money,
    status,
    window,
)
from agilerl.output import Columns, Lines, short, without_empty

PASS_IF = {"not-degraded": "not degraded"}

# Why the judge didn't compare the answers, by the API's reason, in the web's words.
NOT_JUDGED = {
    "no_criteria": "the rubric gives the judge nothing to compare on",
    "no_judge": "the rubric has no judge",
    "too_few_judged": "the judge failed on too many rows",
    "environment": "environment evals aren't judged head to head",
}

EVAL_RUN_COLUMNS: Columns = {
    "ID": lambda run: run["id"],
    "Model": lambda run: run["model"]["displayName"],
    "Suite": lambda run: run["suite"]["reference"],
    "Status": lambda run: status(run["state"]),
    "Created": lambda run: moment(run["createdAt"]),
}


def eval_run_lines(run: dict) -> Lines:
    """What ``arena agent eval-runs show`` says of a run, above its evals.

    :param run: Arena's ``EvalSuiteRunView``.
    :return: The lines.
    """
    return [
        ("Model", run["model"]["displayName"]),
        ("Suite", run["suite"]["reference"]),
        ("Status", status(run["state"])),
        ("Compared with", compared_with(run)),
        ("Created", moment(run["createdAt"])),
        ("ID", run["id"]),
    ]


def sent_prompt(prompt: str | None) -> str:
    """The system prompt one side is sent, in words.

    :param prompt: ``NAME:vN``, or ``None`` for none.
    :return: Such as ``system prompt support:v1``, or ``no system prompt``.
    """
    return f"system prompt {prompt}" if prompt else "no system prompt"


def compared_with(run: dict) -> str | None:
    """The model a run is compared with, and the system prompt that side is sent.

    :param run: Arena's ``EvalSuiteRunView``.
    :return: Such as ``v2, system prompt support:v1``, or ``None`` when it compares with none.
    """
    against = run["compareWith"]
    if not against:
        return None
    model = against["model"]["displayName"]
    # A compared run that can't be read has no prompt to name; older APIs send no takesPrompt.
    if against["suiteRunId"] is None or not any(
        line.get("takesPrompt") for line in run["evals"]
    ):
        return model
    return f"{model}, {sent_prompt(against['prompt'])}"


def pass_if(line: dict) -> str | None:
    """What an eval must show to pass.

    :param line: A reply with ``passIf``.
    :return: The words, or ``None`` when its suite asks for nothing.
    """
    return PASS_IF.get(line["passIf"], line["passIf"])


def with_pass_if(columns: Columns, evals: list[dict]) -> Columns:
    """*columns* without "Pass if" when no eval has one.

    :param columns: The columns.
    :param evals: The evals.
    :return: The columns to print.
    """
    return without_empty(columns, evals, "Pass if")


def eval_note(line: dict) -> str | None:
    """Why an eval was skipped or failed; else that its result is an earlier run's, or has no answer key.

    :param line: Arena's ``SuiteRunEvalView``.
    :return: The words, or ``None`` when there is nothing to say.
    """
    if line["skipped"]:
        return line["skipped"]["message"]
    notes = ["reused" if line["reused"] else None, answer_key_note(line)]
    return line["message"] or ". ".join(filter(None, notes)) or None


EVAL_COLUMNS: Columns = {
    "Eval": lambda line: line["name"],
    "Status": lambda line: "Skipped" if line["skipped"] else status(line["phase"]),
    "Score": lambda line: interval((line["result"] or {}).get("score")),
    "Rows scored": lambda line: count((line["result"] or {}).get("conversations")),
    "System prompt": lambda line: prompt_text(line),
    "Pass if": pass_if,
    "Note": eval_note,
}


def eval_lines(view: dict, line: dict) -> Lines:
    """What ``arena agent eval-runs show --eval`` shows.

    :param view: Arena's ``EvalRunView``.
    :param line: The suite run's ``SuiteRunEvalView`` of the same eval.
    :return: The lines.
    """
    result = view["result"] or {}
    # A reused result may hold another run's comparison; older APIs send none on the line.
    source = line if "comparison" in line else result
    summary = view["report"]["summary"] if view["report"] else None
    return [
        ("Status", with_reason(view["phase"], view["message"])),
        ("Score", interval(result.get("score"))),
        *(score_split(summary) if summary else []),
        ("Note", answer_key_note(line)),
        *(rows_scored(summary) if summary else []),
        comparison_line(source),
        *(run_cost(summary) if summary else []),
        ("System prompt", prompt_text(view)),
        ("Harness", harness_text(view)),
        ("Created", moment(view["createdAt"])),
        ("ID", view["id"]),
    ]


def hidden_rows(summary: dict) -> int:
    """How many rows an eval hid, errored ones included.

    :param summary: Arena's ``EvalSummary``.
    :return: The count, 0 for an eval that hides none.
    """
    hidden = summary.get("hidden")
    return hidden["conversations"] + hidden["errored"] if hidden else 0


def score_split(summary: dict) -> Lines:
    """The scores of the rows people can read and of the hidden ones.

    :param summary: Arena's ``EvalSummary``.
    :return: One line, or none for an eval that hides no rows.
    """
    visible, hidden = summary.get("visible"), summary.get("hidden")
    if visible is None or hidden is None:
        return []
    read = rows_score(visible, "rows you can read")
    unread = (
        rows_score(hidden, "hidden rows")
        if hidden_rows(summary)
        else "no rows were hidden"
    )
    return [("Score split", f"{read}, {unread}")]


def rows_score(rows: dict, kind: str) -> str:
    """The score of an eval's visible or hidden rows, in words.

    :param rows: Arena's ``EvalRowsScore``.
    :param kind: What to call the rows.
    :return: The score and its row count, or that none could be scored.
    """
    if rows["score"] is None:
        return f"none of the {count(rows['errored'])} {kind} could be scored"
    return f"{interval(rows['score'])} on {count(rows['conversations'])} {kind}"


CHECK_COLUMNS: Columns = {
    "Check": lambda check: check["name"],
    "Pass rate": lambda check: interval(check.get("rate")),
    "Passed": lambda check: count(check["passed"]),
    "Failed": lambda check: count(check["failed"]),
    "Didn't apply": lambda check: count(check["notApplicable"]),
    "Not answered": lambda check: count(check.get("notAnswered", 0)),
}

OMITTED = {"not_stored": "not stored", "too_large": "too large"}


def answer_score(answer: dict) -> str:
    """A row's score, or empty when it has none.

    :param answer: Arena's ``EvalAnswer``.
    :return: ``0.25``, or empty.
    """
    return "" if answer["score"] is None else f"{answer['score']:.2f}"


def failed_checks(answer: dict) -> str:
    """The names of the checks a row failed.

    :param answer: Arena's ``EvalAnswer``.
    :return: ``cites_source, polite``, or empty.
    """
    checks = answer["checks"] or {}
    return ", ".join(
        name for name, verdict in checks.items() if verdict["result"] == "fail"
    )


def answer_reason(answer: dict) -> str:
    """The judge's reason for a row's score, or the error that left it without one.

    :param answer: Arena's ``EvalAnswer``.
    :return: The words, or empty.
    """
    return f"Error: {answer['error']}" if answer["error"] else answer["reason"] or ""


def reply_text(answer: dict) -> str:
    """The model's reply to a row.

    :param answer: Arena's ``EvalAnswer``.
    :return: Its text, or empty without a reply.
    """
    return message_body(answer["answer"] or {})


ANSWER_COLUMNS: Columns = {
    "Score": answer_score,
    "Failed checks": failed_checks,
    "Reason": lambda answer: short(answer_reason(answer)),
    "Reply": lambda answer: short(reply_text(answer)),
    "End": lambda answer: answer["endReason"],
    "Row": lambda answer: answer["rowKey"],
}


def answer_columns(answers: list[dict]) -> Columns:
    """``ANSWER_COLUMNS`` without "End" when no row has an end reason.

    :param answers: Arena's ``EvalAnswer`` rows.
    :return: The columns to print.
    """
    return without_empty(ANSWER_COLUMNS, answers, "End")


def answer_lines(answer: dict) -> Lines:
    """What ``arena agent eval-runs answers --conversations`` shows of a row.

    :param answer: Arena's ``EvalAnswer``, its conversation asked for.
    :return: The lines.
    """
    omitted = answer.get("conversationOmitted")
    conversation = "\n".join(map(message_text, answer["trajectory"] or []))
    return [
        ("Error", answer["error"]),
        ("Score", answer_score(answer)),
        ("Failed checks", failed_checks(answer)),
        ("Reason", answer["reason"]),
        ("Reply", reply_text(answer)),
        ("End", answer["endReason"]),
        ("Row", answer["rowKey"]),
        ("Conversation", OMITTED.get(omitted, omitted) if omitted else conversation),
    ]


def rows_scored(summary: dict) -> Lines:
    """How many rows an eval scored, and how many failed when some did.

    :param summary: Arena's ``EvalSummary``.
    :return: The lines.
    """
    return [
        ("Rows scored", count(summary["conversations"])),
        ("Rows failed", count(summary["errored"] or None)),
    ]


def left_out(summary: dict) -> str | None:
    """How many conversations an eval left out for their recorded prompt.

    :param summary: Arena's ``EvalSummary``.
    :return: The sentence, or ``None`` when it left out none.
    """
    # Absent when none was left out.
    unknown = summary.get("promptUnknown")
    if not unknown:
        return None
    return (
        f"{count(unknown)} of {count(summary['heldOut'] + unknown)} conversations left out: "
        "Arena can't tell which prompt they were recorded with"
    )


def run_cost(summary: dict) -> Lines:
    """An eval's judge, and how fast and at what cost the model answered.

    :param summary: Arena's ``EvalSummary``.
    :return: The lines.
    """
    cost = summary["costUsd"]
    return [
        ("Judge", summary["judgeModel"]),
        (
            "Time to first token",
            first_token(summary["ttftP50Ms"], summary["ttftP95Ms"]),
        ),
        ("Model cost", None if cost is None else money(float(cost))),
    ]


def comparison_line(source: dict) -> tuple[str, str]:
    """How a result compares with the version live when the eval was planned.

    :param source: Arena's ``SuiteRunEvalView`` or ``EvalResult``, or empty without one.
    :return: The label and the words; no words when nothing compares them.
    """
    compared = source.get("comparison")
    if compared is None:
        missing = source.get("notCompared")
        if missing is None:
            return "Against live", ""
        if missing["reason"] == "pending":
            return "Against live", "not compared yet"
        return "Against live", f"not compared: {missing['message']}"
    text = comparison_text(compared)
    if compared["versusIsLive"]:
        return "Against live", text
    return "Against", f"{compared['versusModelVersionId']}: {text}"


def comparison_text(compared: dict) -> str:
    """A version's change of score, and how often the judge preferred it or saw a tie, or why it didn't compare.

    :param compared: Arena's ``VersionComparison``.
    :return: ``improved by 0.05 (0.01 to 0.09), wins or ties 62%``.
    """
    change = compared["scoreChange"]
    if compared["outcome"] == "uncertain":
        text = f"no clear change: {interval(change)}"
    else:
        size = {**change, "point": change["point"].removeprefix("-")}
        text = f"{compared['outcome']} by {interval(size)}"
    rate = compared["winOrTieRate"]
    if rate is None:
        why = NOT_JUDGED.get(compared["notJudged"], "not judged head to head")
        return f"{text}, answers not compared: {why}"
    return f"{text}, wins or ties {float(rate):.0%}"


def prompt_text(line: dict) -> str:
    """The system prompt an eval sends its rows with.

    :param line: Arena's ``EvalSuiteRunQuoteEval`` or ``EvalRunView``.
    :return: ``support:v4``, ``none``, or empty for an eval that takes none.
    """
    # Older APIs send no takesPrompt.
    return (line["prompt"] or "none") if line.get("takesPrompt") else ""


def quote_rows(quote: dict) -> list[dict]:
    """The rows of ``arena agent eval --quote``: an eval each, then the total.

    :param quote: Arena's ``EvalSuiteRunQuote``.
    :return: Each row's ``name``, ``rows``, ``prompt``, ``judge``, ``estimate`` and ``note``.
    """
    total = money(quote["totalUsd"])
    return [
        *map(quote_row, quote["evals"]),
        {
            "name": "Total",
            "rows": "",
            "prompt": "",
            "judge": "",
            "estimate": total if quote["complete"] else f"at least {total}",
            "note": "",
        },
    ]


def quote_row(line: dict) -> dict:
    """One eval's row of the quote.

    :param line: Arena's ``EvalSuiteRunQuoteEval``.
    :return: The row.
    """
    rows = count(line["heldOutRows"])
    if rows and line["heldOutRowsEstimated"]:
        rows = f"about {rows}"
    priced = line["estimateUsd"] is not None and not line["skipped"]
    return {
        "name": line["name"],
        "rows": rows,
        "prompt": prompt_text(line),
        "judge": (line.get("judge") or {}).get("model", ""),
        "estimate": money(line["estimateUsd"]) if priced else "",
        "note": quote_note(line),
    }


def quote_note(line: dict) -> str:
    """What to know of an eval's price.

    :param line: Arena's ``EvalSuiteRunQuoteEval``.
    :return: The words, or empty.
    """
    if line["skipped"]:
        return f"skipped: {line['skipped']['message']}"
    scored = line["window"]
    judge = line.get("judge")
    compare_judge = line.get("compareJudge")
    notes = [
        "scores the compared version" if line["forComparison"] else "",
        "reuses an earlier run" if line["reusedEvalRunId"] else "",
        f"compared by {compare_judge['model']}"
        if compare_judge and compare_judge["model"] != judge["model"]
        else "",
        "not yet priced" if line["estimateUsd"] is None else "",
        window(scored["from"], scored["to"]) if scored else "",
    ]
    return ", ".join(filter(None, notes))


QUOTE_COLUMNS: Columns = {
    "Eval": lambda row: row["name"],
    "Rows": lambda row: row["rows"],
    "System prompt": lambda row: row["prompt"],
    "Judge": lambda row: row["judge"],
    "Estimate": lambda row: row["estimate"],
    "Note": lambda row: row["note"],
}


def suite_lines(suite: dict) -> Lines:
    """What ``arena agent eval-suites resolve`` says of a suite, above its evals.

    :param suite: Arena's ``ResolvedEvalSuiteView``.
    :return: The lines.
    """
    against = suite["compareWith"]
    return [
        ("Suite", suite["reference"]),
        ("Compared with", None if against == "none" else against),
    ]


def source_rows(source: dict) -> str:
    """How much an eval scores of its dataset or environment.

    :param source: Arena's ``ResolvedSourceView``.
    :return: ``20% held out`` or ``50 episodes``.
    """
    if source["kind"] == "environmentVersion":
        return f"{count(source['episodes'])} episodes"
    return f"{100 * source['heldOutFraction']:.3g}% held out"


RESOLVED_EVAL_COLUMNS: Columns = {
    "Eval": lambda line: line["name"],
    "Scores on": lambda line: line["source"]["reference"],
    "Rows": lambda line: source_rows(line["source"]),
    "Rubric": lambda line: line["rubric"]["reference"],
    "Judge": lambda line: (line["rubric"]["judge"] or {}).get("model"),
    "Pass if": pass_if,
}
