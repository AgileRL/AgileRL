# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""``arena agent eval``, ``eval-runs``, ``evals`` and ``eval-suites``: evals and running suites of them on model versions."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import Any

import click

from agilerl.choices import TraceWindow
from agilerl.cli_common import (
    Settings,
    agent_command,
    agent_path,
    arena,
    check_one_model,
    confirm,
    emit_page_rows,
    model_version_id,
    page_options,
    print_next_cursor,
    print_warnings,
    quoted_harness,
    suggested,
    window_options,
    yes_option,
    yes_unneeded_option,
)
from agilerl.cli_data import versioned_file_group
from agilerl.cli_eval_views import (
    CHECK_COLUMNS,
    EVAL_COLUMNS,
    EVAL_RUN_COLUMNS,
    QUOTE_COLUMNS,
    RESOLVED_EVAL_COLUMNS,
    answer_columns,
    answer_lines,
    eval_lines,
    eval_run_lines,
    hidden_rows,
    left_out,
    quote_rows,
    sent_prompt,
    suite_lines,
    with_pass_if,
)
from agilerl.cli_run_views import training_rows
from agilerl.client import ArenaClient
from agilerl.exceptions import ArenaConfigError, ArenaNotFoundError
from agilerl.formatting import count, money
from agilerl.output import (
    Columns,
    Lines,
    emit_change,
    emit_done,
    emit_lines,
    emit_rows,
    json_output_enabled,
    print_json,
    print_text,
)
from agilerl.sdk import EvalSuiteRuns
from agilerl.web_links import open_url, print_open

eval_group = versioned_file_group("evals", "eval", archive_whole=True)
eval_suite_group = versioned_file_group("eval-suites", "eval suite", archive_whole=True)


@eval_suite_group.command("resolve")
@click.argument("reference")
@agent_command
@click.pass_obj
def eval_suite_resolve(settings: Settings, agent: str, reference: str) -> None:
    """Show suite NAME (or NAME:vN) with each eval pinned to the versions a run started now would use."""
    name, _, number = reference.partition(":v")
    params = {"version": number} if number else None
    path = agent_path(agent, "eval-suites", name, "resolved")
    with arena(settings) as client:
        suite = client.request("GET", path, params=params)
    emit_with_evals(suite, suite_lines, RESOLVED_EVAL_COLUMNS)


def prompt_line(line: dict[str, Any]) -> str | None:
    """What a quoted eval sends the model as its system prompt, as one line; ``None`` when Arena names no kind this CLI knows."""
    prompt = sent_prompt(line.get("prompt"))
    sent = {
        "promptAndAnswer": prompt,
        "environment": "system prompt not used (environment)",
        "traces": prompt
        if line.get("takesPrompt")
        else "rows sent as recorded (traces)",
    }.get(line.get("sourceKind"))
    if sent is None:
        return None
    live = " (live)" if line["forComparison"] else ""
    return f"{line['name']}: {sent}{live}"


@click.command("eval")
@click.option(
    "--version",
    "model_version",
    default=None,
    help="Model version to score (label or ID). Specify this or --base-model.",
)
@click.option(
    "--base-model",
    default=None,
    help="Score a catalog model instead, before any training, specified by Hugging Face ID (e.g., Qwen/Qwen3.5-4B).",
)
@click.option(
    "--suite",
    default=None,
    help="Eval suite (NAME or NAME:vN). Default: the agent's default suite.",
)
@click.option(
    "--compute",
    default=None,
    help="hosted, or one of your organization's clusters; default: hosted.",
)
@click.option(
    "--rerun",
    is_flag=True,
    help="Re-run every eval without reusing results from earlier eval runs.",
)
@click.option(
    "--quote",
    "quote_only",
    is_flag=True,
    help="Show the cost quote without starting the run (even with --yes).",
)
@window_options("--to")
@click.option(
    "--harness",
    default=None,
    metavar="NAME[@VERSION]",
    help="Harness used for eval episodes. Default: the harness of --harness-config, or none.",
)
@click.option(
    "--harness-config",
    default=None,
    metavar="NAME[:vN]",
    help="Harness configuration (use NAME:v0 for the built-in default). Default: with --harness, the agent's current config for that harness, or v0.",
)
@click.option(
    "--prompt",
    default=None,
    metavar="NAME[:vN]|none",
    help="System prompt for evals on prompt-and-answer datasets and live traffic, or none. Default: the live deployment's prompt, or none if unset; live traffic is sent as recorded.",
)
@yes_option
@agent_command
@click.pass_obj
def eval_start(
    settings: Settings,
    agent: str,
    model_version: str | None,
    base_model: str | None,
    suite: str | None,
    compute: str | None,
    rerun: bool,
    quote_only: bool,
    window: TraceWindow | None,
    harness: str | None,
    harness_config: str | None,
    prompt: str | None,
    yes: bool,
) -> None:
    """Run an eval suite on a model version or a catalog model. Displays the cost quote and each eval's system prompt, then asks for confirmation before starting. New evals are billed.

    --from and --to restrict evals on traces datasets to held-out conversations
    started in that range. Without them, evals on live traces (traffic) score
    the last 7 days, while other evals score all held-out rows. Each quote line
    shows the range it scores.

    Specify both flags or neither. For an open-ended range or rolling window on
    traffic, configure the eval file: omitting source.to runs through the
    present, omitting source.from starts at the beginning, and source.last
    (e.g. 7d, 12h) defines a rolling window ending now.
    """
    check_one_model(model_version, base_model)
    with arena(settings) as client:
        version = model_version and model_version_id(client, agent, model_version)
        suite_runs = EvalSuiteRuns(client)
        run = (version, suite, compute, rerun, window, harness, harness_config, prompt)
        quote = suite_runs.quote(agent, *run, base_model=base_model)
        lines = [*quote["gpus"], *filter(None, [quote.get("cpuNode")])]
        reasons = [line["reason"] for line in lines if line.get("reason")]
        if quote_only:
            if json_output_enabled():
                print_json(quote)
                return
            emit_rows(quote, quote_rows(quote), QUOTE_COLUMNS)
            print_quote_notes(quote, reasons)
            return
        refuse_unpriced(quote, lines)
        print_quote_notes(quote, reasons)
        print_eval_notes(quote["evals"])
        total = money(quote["totalUsd"])
        saved = (
            f" The score is saved under this agent's base version of {base_model}."
            if base_model
            else ""
        )
        confirm(
            f"Run {suite or 'the default suite'} on {base_model or version}: ~{total}. New evals are billed.{saved} Start this run?",
            yes,
        )
        created = suite_runs.create(agent, *run, base_model=base_model)
    follow = suggested("eval-runs", "show", created["id"])
    emit_change(
        created,
        f"Started eval run {created['id']} (~{total}).\nCheck status: {follow}",
    )
    print_open(client, agent, "eval-run", created["id"])


def refuse_unpriced(quote: dict[str, Any], lines: list[dict[str, Any]]) -> None:
    """Refuse a quote that has no price for part of its run.

    :param quote: Arena's quote.
    :param lines: Its machines: the GPU lines and the CPU node.
    :raises click.ClickException: A machine or an eval has no price; it says Arena's reasons.
    """
    unpriced = [line for line in lines if line["hourlyUsd"] is None]
    priced = not unpriced and all(
        eval_line["estimateUsd"] is not None for eval_line in quote["evals"]
    )
    # Everything priced yet a reason given is the cluster's offline note: the run waits, so go on.
    noted = priced and any(line.get("reason") for line in lines)
    if quote["complete"] or noted:
        return
    # Versions on one job share its reason: say it once.
    why = " ".join(
        dict.fromkeys(line["reason"] for line in unpriced if line.get("reason"))
    )
    message = (
        f"Arena cannot price this run, so it cannot start: {why}"
        if why
        else "Arena cannot price every eval in this suite yet, so the run cannot start: "
        "an eval's rows have not been counted yet, or its GPUs have no price."
    )
    raise click.ClickException(message)


def print_eval_notes(evals: list[dict[str, Any]]) -> None:
    """Print why each skipped eval is skipped and the system prompt each other one sends, on stderr.

    :param evals: The quote's eval lines.
    """
    for eval_line in evals:
        if skip := eval_line["skipped"]:
            said = f"{eval_line['name']} is skipped: {skip['message']}"
            print_text(said if said.endswith(".") else f"{said}.", err=True)
        elif said := prompt_line(eval_line):
            print_text(said, err=True)


def print_quote_notes(quote: dict, reasons: list[str]) -> None:
    """Print a quote's harness, its warnings and what Arena says of the machines it prices, on stderr.

    :param quote: Arena's ``EvalSuiteRunQuote``.
    :param reasons: Arena's words, one for each machine it says something of.
    """
    if harness := quoted_harness(quote):
        print_text(f"Harness: {harness}", err=True)
    if any(line.get("judge") for line in quote["evals"]):
        note = (
            "Judge prices assume the judge scores every row. A rubric of plain Python "
            "that takes no judge doesn't call it to score, and one with no criteria "
            "doesn't call it to compare two versions, so those parts aren't billed. "
            "Simulating a user or a tool still calls it."
        )
        print_text(note, err=True)
    print_warnings(quote)
    for reason in reasons:
        print_text(reason, err=True)


def emit_with_evals(
    reply: dict, lines: Callable[[dict], Lines], columns: Columns
) -> None:
    """Print an eval run or a suite: its *lines*, then a row for each eval; ``--json`` prints the reply.

    :param reply: Arena's reply, its evals under ``evals``.
    :param lines: The labels and values, from the reply; not called for ``--json``.
    :param columns: The evals' columns; "Pass if" is left out when no eval has one.
    """
    emit_lines(reply, lambda: lines(reply))
    if not json_output_enabled():
        click.echo()
        evals = reply["evals"]
        emit_rows(reply, evals, with_pass_if(columns, evals))


def emit_eval_run(client: ArenaClient, agent: str, run: dict) -> None:
    """Print an eval run, its link and its evals.

    :param client: The client.
    :param agent: The agent's id.
    :param run: Arena's ``EvalSuiteRunView``.
    """
    link = open_url(client, agent, "eval-run", run["id"])
    emit_with_evals(
        run,
        lambda run: [
            *eval_run_lines(run),
            ("Scored", training_rows_note(client, agent, run)),
            ("Open", link),
        ],
        EVAL_COLUMNS,
    )


def training_rows_note(client: ArenaClient, agent: str, run: dict) -> str | None:
    """Which eval of an after-run eval run scored rows of the training dataset, not live traffic.

    :param client: The client.
    :param agent: The agent's id.
    :param run: Arena's ``EvalSuiteRunView``.
    :return: Such as ``traffic: the rows of support:v1 held out from training``, or ``None``.
    """
    if run["trigger"] != "after_run" or run["trainingRunId"] is None:
        return None
    path = agent_path(agent, "training-runs", run["trainingRunId"])
    # Only the training run says where its eval's rows came from, and an archived one is not found.
    try:
        evaluation = client.request("GET", path)["afterRunEval"]
    except ArenaNotFoundError:
        return None
    rows = training_rows(evaluation)
    if rows is None:
        return None
    return next(
        (
            f"{line['name']}: {rows}"
            for line in run["evals"]
            if line["evalRunId"] == evaluation["evalRunId"]
        ),
        None,
    )


@click.group("eval-runs")
def eval_runs_group() -> None:
    """Inspect and stop eval suite runs on model versions, including run state and per-eval results. Use 'arena agent eval' to start one."""


VERSION_FILTER = click.option(
    "--version",
    "model_version",
    default=None,
    help="Filter to runs for this model version (label or ID).",
)


@eval_runs_group.command("list")
@click.option("--suite", default=None, help="Filter to runs of this suite (by name).")
@VERSION_FILTER
@click.option(
    "--trigger",
    type=click.Choice(["after_run", "user"]),
    default=None,
    help="Filter by trigger: runs started after training (after_run) or manually by a user (user).",
)
@click.option(
    "--include-comparison-runs",
    is_flag=True,
    help="Include comparison runs created to compare against another run.",
)
@page_options
@agent_command
@click.pass_obj
def eval_runs_list(
    settings: Settings,
    agent: str,
    suite: str | None,
    model_version: str | None,
    trigger: str | None,
    include_comparison_runs: bool,
    cursor: str | None,
    page_size: int | None,
) -> None:
    """List the agent's eval runs, newest first."""
    with arena(settings) as client:
        params = {
            "suite": suite,
            "trigger": trigger,
            "cursor": cursor,
            # Always sent: without pageSize or cursor Arena answers a bare array.
            "pageSize": page_size or 50,
            "includeComparisonRuns": "true" if include_comparison_runs else None,
            "modelVersionId": model_version
            and model_version_id(client, agent, model_version),
        }
        page = client.request(
            "GET", agent_path(agent, "eval-suite-runs"), params=params
        )
    emit_page_rows(page, EVAL_RUN_COLUMNS)


@eval_runs_group.command("latest")
@VERSION_FILTER
@agent_command
@click.pass_obj
def eval_runs_latest(settings: Settings, agent: str, model_version: str | None) -> None:
    """Show the most recent eval run with a result (as shown on the Overview page)."""
    with arena(settings) as client:
        params = {
            "modelVersionId": model_version
            and model_version_id(client, agent, model_version)
        }
        path = agent_path(agent, "eval-suite-runs", "latest")
        latest = client.request("GET", path, params=params)
        if latest is not None:
            emit_eval_run(client, agent, latest)
            return
        if json_output_enabled():
            print_json(latest)
            return
        # Like latest, count comparison runs only once a version is named.
        runs = EvalSuiteRuns(client).list(
            agent,
            model_version_id=params["modelVersionId"],
            include_comparison_runs=bool(model_version),
        )
    of_version = f" for model version {model_version}" if model_version else ""
    message = (
        f"No eval run{of_version} has finished with a result yet."
        if runs
        else f"No eval runs{of_version} yet."
    )
    going = next((run for run in runs if run["state"] == "running"), None)
    if going:
        message += (
            f" In progress: {going['id']} ({going['suite']['reference']})."
            f" Inspect with 'arena agent eval-runs show {going['id']}'."
        )
    print_text(message)


@eval_runs_group.command("show")
@click.argument("eval_run_id")
@click.option(
    "--eval",
    "eval_name",
    default=None,
    help="Show the result and report for a single eval in the run (by name).",
)
@agent_command
@click.pass_obj
def eval_runs_show(
    settings: Settings, agent: str, eval_run_id: str, eval_name: str | None
) -> None:
    """Show an eval run's state and each eval's phase and result, or a single eval's result and report with --eval."""
    with arena(settings) as client:
        run = client.request("GET", agent_path(agent, "eval-suite-runs", eval_run_id))
        if eval_name is None:
            emit_eval_run(client, agent, run)
            return
        line = named_eval(run, eval_name)
        path = agent_path(agent, "eval-runs", line["evalRunId"])
        shown = client.request("GET", path)
    emit_lines(shown, lambda: eval_lines(shown, line))
    if json_output_enabled():
        return
    summary = shown["report"]["summary"] if shown["report"] else {}
    unknown = left_out(summary)
    if unknown:
        print_text(unknown)
    checks = summary.get("checks")
    if checks:
        click.echo()
        if summary.get("hidden"):
            click.echo("Checks cover the rows you can read.")
        emit_rows(shown, checks, CHECK_COLUMNS)
    warning = (shown["result"] or {}).get("warning")
    if warning:
        print_text(warning, err=True)


@eval_runs_group.command("answers")
@click.argument("eval_run_id")
@click.option(
    "--eval",
    "eval_name",
    required=True,
    help="The eval in the run whose rows to show (by name).",
)
@click.option(
    "--failed-check",
    metavar="CHECK",
    default=None,
    help="Only rows that failed this check of the rubric.",
)
@click.option(
    "--max-score",
    type=click.FloatRange(0, 1),
    default=None,
    help="Only rows with this score or a lower one. Leaves out rows with no score.",
)
@click.option(
    "--conversations", is_flag=True, help="Include each row's whole conversation."
)
@page_options
@agent_command
@click.pass_obj
def eval_runs_answers(
    settings: Settings,
    agent: str,
    eval_run_id: str,
    eval_name: str,
    failed_check: str | None,
    max_score: float | None,
    conversations: bool,
    cursor: str | None,
    page_size: int | None,
) -> None:
    """Show every row an eval scored, lowest score first, with the checks it failed. Rows with no score come last, with their error. Hidden rows aren't listed."""
    with arena(settings) as client:
        run = client.request("GET", agent_path(agent, "eval-suite-runs", eval_run_id))
        eval_run = named_eval(run, eval_name)["evalRunId"]
        page = client.request(
            "GET",
            agent_path(agent, "eval-runs", eval_run, "answers"),
            params={
                "failedCheck": failed_check,
                "maxScore": max_score,
                "conversations": "true" if conversations else None,
                "cursor": cursor,
                "pageSize": page_size,
            },
        )
        emit_answers(page)
        if json_output_enabled():
            return
        shown = client.request("GET", agent_path(agent, "eval-runs", eval_run))
    hidden = hidden_rows(shown["report"]["summary"]) if shown["report"] else 0
    if hidden:
        click.echo(f"{count(hidden)} hidden rows aren't listed.")


def named_eval(run: dict, name: str) -> dict:
    """The eval called *name* in a suite run, which must have started.

    :param run: Arena's ``EvalSuiteRunView``.
    :param name: The eval's name.
    :return: Its ``SuiteRunEvalView``.
    :raises ArenaConfigError: When the run has no such eval, or it has no eval run.
    """
    line = next((line for line in run["evals"] if line["name"] == name), None)
    if line is None:
        names = ", ".join(line["name"] for line in run["evals"]) or "none"
        msg = f"Eval run {run['id']} has no eval {name!r}. Available evals: {names}."
        raise ArenaConfigError(msg)
    if line["evalRunId"] is None:
        msg = f"Eval {name!r} in eval run {run['id']} has no result: it was skipped or has not started."
        raise ArenaConfigError(msg)
    return line


def emit_answers(page: dict) -> None:
    """Print a page of an eval's rows, and say when their conversations are left out.

    :param page: Arena's ``EvalAnswers``.
    """
    answers = page["items"]
    if json_output_enabled() or not page["conversations"] or not answers:
        emit_rows(page, answers, answer_columns(answers))
    else:
        for index, answer in enumerate(answers):
            if index:
                click.echo()
            emit_lines(answer, partial(answer_lines, answer))
    if answers and not page["conversations"]:
        message = "Conversations are left out. Add --conversations to include them."
        print_text(message, err=True)
    if not json_output_enabled():
        print_next_cursor(page)


@eval_runs_group.command("stop")
@click.argument("eval_run_id")
@yes_unneeded_option
@agent_command
@click.pass_obj
def eval_runs_stop(settings: Settings, agent: str, eval_run_id: str) -> None:
    """Stop an eval run, stopping all of its in-progress evals that are not shared by another run."""
    with arena(settings) as client:
        path = agent_path(agent, "eval-suite-runs", eval_run_id, "stop")
        stopped = client.request("POST", path)
    emit_change(stopped, f"Stopping eval run {stopped['id']}.")


@eval_runs_group.command("delete")
@click.argument("eval_run_id")
@yes_option
@agent_command
@click.pass_obj
def eval_runs_delete(
    settings: Settings, agent: str, eval_run_id: str, yes: bool
) -> None:
    """Delete an ended eval run, its comparison run, and the evals and files no other run or promotion keeps."""
    with arena(settings) as client:
        confirm(f"Delete eval run {eval_run_id}? Its files can't be recovered.", yes)
        client.request("DELETE", agent_path(agent, "eval-suite-runs", eval_run_id))
    emit_done(f"Deleted {eval_run_id}.", deleted=eval_run_id)
