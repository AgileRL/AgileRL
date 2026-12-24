# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""``arena agent eval``, ``eval-runs``, ``evals`` and ``eval-suites``: evals and running suites of them on model versions."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import click

from agilerl.choices import TraceWindow
from agilerl.cli_common import (
    Settings,
    agent_command,
    agent_path,
    arena,
    confirm,
    emit_page_rows,
    model_version_id,
    page_options,
    print_warnings,
    quoted_harness,
    suggested,
    window_options,
    yes_option,
    yes_unneeded_option,
)
from agilerl.cli_data import versioned_file_group
from agilerl.cli_eval_views import (
    EVAL_COLUMNS,
    EVAL_RUN_COLUMNS,
    QUOTE_COLUMNS,
    RESOLVED_EVAL_COLUMNS,
    eval_lines,
    eval_run_lines,
    quote_rows,
    suite_lines,
    with_pass_if,
)
from agilerl.exceptions import ArenaConfigError
from agilerl.formatting import money
from agilerl.output import (
    Columns,
    Lines,
    emit_change,
    emit_lines,
    emit_rows,
    json_output_enabled,
    print_json,
    print_text,
)
from agilerl.sdk import EvalSuiteRuns

eval_group = versioned_file_group("evals", "eval", archive_whole=True)
eval_suite_group = versioned_file_group("eval-suites", "eval suite", archive_whole=True)


@eval_suite_group.command("resolve")
@click.argument("reference")
@agent_command
@click.pass_obj
def eval_suite_resolve(settings: Settings, agent: str, reference: str) -> None:
    """Show suite NAME, or NAME:vN, with each eval pinned as a run would pin it now."""
    name, _, number = reference.partition(":v")
    params = {"version": number} if number else None
    path = agent_path(agent, "eval-suites", name, "resolved")
    with arena(settings) as client:
        suite = client.request("GET", path, params=params)
    emit_with_evals(suite, suite_lines, RESOLVED_EVAL_COLUMNS)


def prompt_line(line: dict[str, Any]) -> str | None:
    """What a quoted eval sends the model as its system prompt, as one line; ``None`` when Arena names no kind this CLI knows."""
    prompt = line.get("prompt")
    sent = {
        "promptAndAnswer": f"system prompt {prompt}" if prompt else "no system prompt",
        "environment": "takes no prompt (environment)",
        "traces": "rows sent as recorded (traces)",
    }.get(line.get("sourceKind"))
    if sent is None:
        return None
    live = " (live)" if line["forComparison"] else ""
    return f"{line['name']}: {sent}{live}"


@click.command("eval")
@click.option(
    "--version",
    "model_version",
    required=True,
    help="The model version to score (its label or id).",
)
@click.option(
    "--suite",
    default=None,
    help="The suite: NAME or NAME:vN; default: the agent's default suite.",
)
@click.option(
    "--compute",
    default=None,
    help="hosted, or one of your organization's clusters; default: hosted.",
)
@click.option(
    "--rerun", is_flag=True, help="Run every eval anew, reusing no earlier eval run."
)
@click.option(
    "--quote",
    "quote_only",
    is_flag=True,
    help="Print what the run costs; never starts it, also with --yes.",
)
@window_options("--to")
@click.option(
    "--harness",
    default=None,
    metavar="NAME[@VERSION]",
    help="The harness the evals' episodes go through; default: harness-config's harness, else none.",
)
@click.option(
    "--harness-config",
    default=None,
    metavar="NAME[:vN]",
    help="The harness config, NAME:v0 for the built-in; default: with --harness, the agent's current config for it, else v0.",
)
@click.option(
    "--prompt",
    default=None,
    metavar="NAME[:vN]|none",
    help="The system prompt evals on prompt-and-answer datasets send, or none; default: the live deployment's, none when it has none.",
)
@yes_option
@agent_command
@click.pass_obj
def eval_start(
    settings: Settings,
    agent: str,
    model_version: str,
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
    """Run an eval suite on a model version: shows what it costs, asks, then starts it. New evals run on GPUs and are billed.

    --from and --to limit each eval on a traces dataset to the held-out
    conversations that started in that range. Without them, evals on the live
    traces (traffic) score the last 7 days and other evals all their held-out
    rows. Each quote line shows the range it scores.

    Give both flags or neither. For an open end or a rolling window, set it in
    the eval file for traffic: without source.to the range runs up to the
    present, without source.from it starts at the beginning, and source.last
    (7d, 12h) is a window ending now.

    Before it asks, it prints the system prompt each eval sends.
    """
    with arena(settings) as client:
        version = model_version_id(client, agent, model_version)
        suite_runs = EvalSuiteRuns(client)
        run = (version, suite, compute, rerun, window, harness, harness_config, prompt)
        quote = suite_runs.quote(agent, *run)
        lines = [*quote["gpus"], *filter(None, [quote.get("cpuNode")])]
        reasons = [line["reason"] for line in lines if line.get("reason")]
        if quote_only:
            if json_output_enabled():
                print_json(quote)
                return
            emit_rows(quote, quote_rows(quote), QUOTE_COLUMNS)
            print_quote_notes(quote, reasons)
            return
        priced = all(line["hourlyUsd"] is not None for line in lines) and all(
            eval_line["estimateUsd"] is not None for eval_line in quote["evals"]
        )
        # Everything priced yet a reason given is the cluster's offline note: the run waits, so go on.
        noted = bool(reasons) and priced
        if not quote["complete"] and not noted:
            message = (
                "Arena can't price every eval of this suite yet, so it can't start: "
                "an eval's rows aren't counted yet, or its GPUs have no price."
            )
            raise click.ClickException(message)
        print_quote_notes(quote, reasons)
        for eval_line in quote["evals"]:
            if skip := eval_line["skipped"]:
                said = f"{eval_line['name']} is skipped: {skip['message']}"
                print_text(said if said.endswith(".") else f"{said}.", err=True)
            elif said := prompt_line(eval_line):
                print_text(said, err=True)
        total = money(quote["totalUsd"])
        confirm(
            f"Run {suite or 'the default suite'} on {version}: ~{total}. New evals run on GPUs and are billed. Start it?",
            yes,
        )
        created = suite_runs.create(agent, *run)
    follow = suggested("eval-runs", "show", created["id"])
    emit_change(
        created,
        f"Started eval run {created['id']} (about {total}).\nFollow it: {follow}",
    )


def print_quote_notes(quote: dict, reasons: list[str]) -> None:
    """Print a quote's harness, its warnings and what Arena says of the machines it prices, on stderr.

    :param quote: Arena's ``EvalSuiteRunQuote``.
    :param reasons: Arena's words, one for each machine it says something of.
    """
    if harness := quoted_harness(quote):
        print_text(f"Harness: {harness}", err=True)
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


def emit_eval_run(run: dict) -> None:
    """Print an eval run and its evals.

    :param run: Arena's ``EvalSuiteRunView``.
    """
    emit_with_evals(run, eval_run_lines, EVAL_COLUMNS)


@click.group("eval-runs")
def eval_runs_group() -> None:
    """Eval suites run on model versions: their state, each eval's result, and stopping them. 'arena agent eval' starts one."""


VERSION_FILTER = click.option(
    "--version",
    "model_version",
    default=None,
    help="Only runs of this model version (its label or id).",
)


@eval_runs_group.command("list")
@click.option("--suite", default=None, help="Only runs of this suite, by name.")
@VERSION_FILTER
@click.option(
    "--trigger",
    type=click.Choice(["after_run", "user"]),
    default=None,
    help="Only runs started after training, or by a person.",
)
@click.option(
    "--include-comparison-runs",
    is_flag=True,
    help="Also list the runs made to compare with another.",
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
    """Show the newest eval run with a result: what the Overview shows."""
    with arena(settings) as client:
        params = {
            "modelVersionId": model_version
            and model_version_id(client, agent, model_version)
        }
        path = agent_path(agent, "eval-suite-runs", "latest")
        latest = client.request("GET", path, params=params)
        if latest is not None:
            emit_eval_run(latest)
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
    of_version = f" of model version {model_version}" if model_version else ""
    message = (
        f"No eval run{of_version} has finished with a result yet."
        if runs
        else f"No eval runs{of_version} yet."
    )
    going = next((run for run in runs if run["state"] == "running"), None)
    if going:
        message += (
            f" Still going: {going['id']} ({going['suite']['reference']})."
            f" See it with 'arena agent eval-runs show {going['id']}'."
        )
    print_text(message)


@eval_runs_group.command("show")
@click.argument("eval_run_id")
@click.option(
    "--eval",
    "eval_name",
    default=None,
    help="Show only this eval of the run, by name: its result and report.",
)
@agent_command
@click.pass_obj
def eval_runs_show(
    settings: Settings, agent: str, eval_run_id: str, eval_name: str | None
) -> None:
    """Show an eval run: its state and each eval's phase and result; with --eval, one eval's result and report."""
    with arena(settings) as client:
        run = client.request("GET", agent_path(agent, "eval-suite-runs", eval_run_id))
        if eval_name is None:
            emit_eval_run(run)
            return
        named = [line for line in run["evals"] if line["name"] == eval_name]
        if not named:
            names = ", ".join(line["name"] for line in run["evals"]) or "none"
            msg = (
                f"Eval run {eval_run_id} has no eval {eval_name!r}. Its evals: {names}."
            )
            raise ArenaConfigError(msg)
        if named[0]["evalRunId"] is None:
            msg = f"Eval {eval_name!r} of eval run {eval_run_id} has no result: it was skipped or hasn't started."
            raise ArenaConfigError(msg)
        path = agent_path(agent, "eval-runs", named[0]["evalRunId"])
        shown = client.request("GET", path)
    emit_lines(shown, lambda: eval_lines(shown, named[0]))
    warning = (shown["result"] or {}).get("warning")
    if warning and not json_output_enabled():
        print_text(warning, err=True)


@eval_runs_group.command("stop")
@click.argument("eval_run_id")
@yes_unneeded_option
@agent_command
@click.pass_obj
def eval_runs_stop(settings: Settings, agent: str, eval_run_id: str) -> None:
    """Stop an eval run: each of its evals still going that no other run shares."""
    with arena(settings) as client:
        path = agent_path(agent, "eval-suite-runs", eval_run_id, "stop")
        stopped = client.request("POST", path)
    emit_change(stopped, f"Stopping eval run {stopped['id']}.")
