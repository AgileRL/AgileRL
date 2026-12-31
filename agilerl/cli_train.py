# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""``arena agent train`` starts a run from a training manifest, as a file, flags, or both; ``arena agent runs`` inspects runs."""

from __future__ import annotations

import functools
import re
import uuid
from collections.abc import Iterable
from decimal import Decimal
from pathlib import Path
from typing import Any, cast

import click

from agilerl.choices import HOSTED, TraceWindow, dataset_in_range
from agilerl.cli_common import (
    F,
    ServedSchemaGroup,
    Settings,
    agent_command,
    agent_path,
    arena,
    choose_target,
    confirm,
    emit_page_rows,
    manifest_file_option,
    page_options,
    paged_id,
    print_warnings,
    quoted_harness,
    read_manifest,
    suggested,
    window_options,
    yes_option,
    yes_unneeded_option,
)
from agilerl.cli_run_views import (
    CHECKPOINT_COLUMNS,
    METRIC_COLUMNS,
    RUN_COLUMNS,
    fit_columns,
    metric_rows,
    run_lines,
    step_rows,
)
from agilerl.cli_views import HOSTED_PRICE_NOTE
from agilerl.client import ArenaClient, JsonValue
from agilerl.exceptions import ArenaResumeNotConfirmedError
from agilerl.formatting import money, printable
from agilerl.manifest_flags import merge
from agilerl.output import (
    emit_change,
    emit_done,
    emit_lines,
    emit_result,
    emit_rows,
    emit_validation,
    json_output_enabled,
    output_mode,
    print_json,
    print_text,
    without_empty,
)
from agilerl.web_links import open_url, print_open

ENDED_PHASES = ("Succeeded", "Stopped", "Failed")
COLOUR = re.compile(r"\x1b\[[0-9;]*m")


def training_manifest(
    client: ArenaClient,
    file: Path | None,
    fields: dict[str, Any],
    agent_id: str | None = None,
) -> dict[str, Any]:
    """The run's manifest: -f's fields, then the field flags over them, then its compute.

    :param client: The client, to read Arena's compute.
    :param file: ``-f``, a YAML or JSON manifest.
    :param fields: The field flags given.
    :param agent_id: The agent's id, so Arena marks that agent's default compute.
    :return: The manifest, with ``compute`` set unless ``gpus`` leaves it to Arena.
    """
    manifest = merge(read_manifest(file) if file else {}, fields)
    # Arena puts --gpus on the cheapest compute that has them when none is named;
    # otherwise it wants compute whenever the organization has a cluster, so a quote picks it too.
    if manifest.get("gpus") is None or manifest.get("compute") is not None:
        manifest["compute"] = choose_target(
            client, manifest.get("compute"), "training", agent_id=agent_id
        )
    return manifest


quote_option = click.option(
    "--quote",
    "quote_only",
    is_flag=True,
    help="Validate the manifest and show its quote and fitting compute classes without starting a run (even with --yes).",
)
idempotency_key_option = click.option(
    "--idempotency-key",
    default=None,
    help="Start at most one run for this key. Default: a generated key, printed if starting the run fails.",
)
replaces_option = click.option(
    "--replaces",
    default=None,
    metavar="RUN_ID",
    help="Stop the specified run of this agent once the new run starts (e.g., a run waiting for capacity on another class).",
)
eval_option = click.option(
    "--eval",
    "eval_suite",
    default=None,
    metavar="SUITE[:vN]|none",
    help="Eval suite to run after training, or none to skip after-run evaluation. Default: the agent's default suite.",
)


def eval_field(eval_suite: str) -> str | dict[str, str]:
    """The manifest's ``eval`` for ``--eval``.

    :param eval_suite: ``SUITE``, ``SUITE:vN`` or ``none``.
    :return: ``"none"``, or ``{"suite": eval_suite}``.
    """
    return "none" if eval_suite == "none" else {"suite": eval_suite}


@click.group("train", cls=ServedSchemaGroup)
@manifest_file_option
@quote_option
@idempotency_key_option
@replaces_option
@eval_option
@window_options("--to")
@yes_option
@agent_command
@click.pass_obj
def train(
    settings: Settings,
    agent: str,
    file: Path | None,
    quote_only: bool,
    idempotency_key: str | None,
    replaces: str | None,
    eval_suite: str | None,
    window: TraceWindow | None,
    yes: bool,
    **fields: Any,
) -> None:
    """Start a training run from -f run.yaml, CLI flags (matching Arena's served manifest fields), or both; flags override values from the file. Displays the quote and asks for confirmation before starting.

    --from and --to restrict live traces (traffic) to conversations started in
    that range, setting dataset.from and dataset.to (replacing any range in the
    manifest file). Specify both flags or neither. For an open-ended range or
    rolling window, omit the flags and configure the -f file: omitting
    dataset.to runs through the present, omitting dataset.from starts at the
    beginning, and dataset.last (e.g. 7d, 12h) defines a rolling window ending
    now.
    """
    if eval_suite is not None:
        fields["eval"] = eval_field(eval_suite)
    with arena(settings) as client:
        manifest = training_manifest(client, file, fields, agent_id=agent)
        if window is not None:
            manifest["dataset"] = dataset_in_range(manifest.get("dataset"), window)
        if quote_only:
            dry_run_report(client, agent, manifest)
            return
        quote_and_confirm(client, agent, manifest, yes)
        run = start_run(client, agent, manifest, idempotency_key, replaces=replaces)
    emit_started(run)
    print_open(client, agent, "run", run["id"])


def emit_started(run: dict) -> None:
    """Print the run a command started and how to follow it; ``--json`` prints the run.

    :param run: Arena's ``CreatedTrainingRunView``.
    """
    follow = f"Check status: {suggested('runs', 'show', run['name'])}"
    if run.get("alreadyStarted"):
        said = f"Run {run['name']} was already started with this idempotency key; no new run was created."
        emit_change(run, f"{said}\n{follow}")
        return
    quote = run["quote"]
    on = f" on {quote['resourceClass']}" if quote else ""
    cost = "" if run["estimateUsd"] is None else f" (~{money(run['estimateUsd'])})"
    emit_change(run, f"Started run {run['name']}{on}{cost}.\n{follow}")


def one_input(func: F) -> F:
    """Refuse a methods call that names no input or both, before the agent is looked up.

    :param func: The command callback; it takes ``dataset`` and ``environment``.
    :return: The wrapped callback.
    """

    @functools.wraps(func)
    def wrapper(
        *args: object, dataset: str | None, environment: str | None, **kwargs: object
    ) -> object:
        if (dataset is None) == (environment is None):
            msg = "Specify exactly one of --dataset or --environment."
            raise click.UsageError(msg)
        return func(*args, dataset=dataset, environment=environment, **kwargs)

    return cast("F", wrapper)


@train.command("methods")
@click.option("--dataset", default=None, help="Dataset name or ID.")
@click.option("--environment", default=None, help="Environment name, name:vN, or ID.")
@one_input
@agent_command
@click.pass_obj
def train_methods(
    settings: Settings, agent: str, dataset: str | None, environment: str | None
) -> None:
    """List supported training types for a dataset or environment, followed by unsupported types and why each is unavailable."""
    params = (
        {"dataset": dataset} if dataset is not None else {"environment": environment}
    )
    with arena(settings) as client:
        reply = client.request(
            "GET", agent_path(agent, "training-runs", "methods"), params=params
        )
    if json_output_enabled():
        emit_result(reply)
        return
    methods = reply["methods"]
    for method in [m for m in methods if m["offered"]]:
        print_text(method["trainingType"])
    for method in [m for m in methods if not m["offered"]]:
        said = printable(f"{method['trainingType']}  {method['reason']}")
        click.echo(click.style(said, dim=True) if output_mode() == "table" else said)


def quote_and_confirm(
    client: ArenaClient, agent: str, manifest: dict, yes: bool
) -> None:
    """Print the run's quote, then ask before it starts; the command stops on no.

    :param client: The client.
    :param agent: The agent's id.
    :param manifest: The manifest, with its compute.
    :param yes: ``--yes`` was given.
    """
    quote = client.request(
        "POST", agent_path(agent, "training-runs", "quote"), json=manifest
    )
    print_quote(quote)
    confirm("Start this run?", yes)


def start_run(
    client: ArenaClient,
    agent: str,
    manifest: dict,
    idempotency_key: str | None,
    bearer: str | None = None,
    replaces: str | None = None,
) -> dict:
    """Start the run under an Idempotency-Key, so a retry with the same key starts no second run.

    :param client: The client.
    :param agent: The agent's id.
    :param manifest: The manifest, with its compute.
    :param idempotency_key: ``--idempotency-key``; else a new key for this command.
    :param bearer: A staff bearer to send instead of the CLI key (``arena dev train``).
    :param replaces: ``--replaces``: a run Arena stops once this one is created.
    :return: The run Arena started.
    """
    key = idempotency_key or str(uuid.uuid4())
    try:
        return client.request(
            "POST",
            agent_path(agent, "training-runs"),
            json=manifest,
            params={"replaces": replaces},
            headers={"Idempotency-Key": key},
            bearer=bearer,
        )
    except BaseException:
        # Arena may have started the run; a retry with this key finds it.
        print_text(f"Idempotency key: {key}", err=True)
        raise


def dry_run_report(client: ArenaClient, agent: str, manifest: dict) -> None:
    """Print the manifest's validation, then its quote and fit when it is valid.

    :param client: The client.
    :param agent: The agent's id.
    :param manifest: The manifest, with its compute unless ``gpus`` leaves it to Arena.
    """
    validation = client.request(
        "POST", agent_path(agent, "training-runs", "validate"), json=manifest
    )
    if not validation.get("ok"):
        if json_output_enabled():
            emit_result({"validation": validation, "quote": None, "fit": None})
        else:
            emit_validation(validation)
        raise click.exceptions.Exit(1)
    # Fit first: the quote route refuses a manifest no class fits, and the fit says why.
    fit = client.request(
        "POST",
        "compute/fit",
        json={
            "agentId": agent,
            "manifest": manifest,
            "compute": manifest.get("compute"),
        },
    )
    refused = not fitting_classes(cls for entry in fit for cls in entry["classes"])
    if refused and not json_output_enabled():
        emit_validation(validation)
        print_fit(fit)
    quote = client.request(
        "POST", agent_path(agent, "training-runs", "quote"), json=manifest
    )
    if json_output_enabled():
        emit_result({"validation": validation, "quote": quote, "fit": fit})
        return
    if not refused:
        emit_validation(validation)
        print_fit(fit)
    print_quote(quote)


def dollars(amount: float | str) -> str:
    """An estimate to the cent, e.g. ``~$7.05``.

    :param amount: Dollars, as the API sends them: a number or a decimal string.
    :return: The amount as printed.
    """
    return f"~${Decimal(str(amount)):.2f}"


def quote_line(quote: dict) -> str:
    """Where a quoted run trains, on what, and its hourly price.

    :param quote: ``POST …/training-runs/quote``'s reply.
    :return: Such as ``Quote: hosted, l4x4 (1 x 4 x l4), $13.69/h, head node included``.
    """
    # BYOC quotes reflect Arena's fee only and do not include a head node.
    head = ", head node included" if quote["compute"] == HOSTED else ""
    gpus = f"{quote['numNodes']} x {quote['gpusPerNode']} x {quote['gpuType']}"
    return (
        f"Quote: {quote['compute']}, {quote['resourceClass']} ({gpus}), "
        f"{money(quote['hourlyUsd'])}/h{head}"
    )


def setting_lines(quote: dict) -> list[str]:
    """What a quote says the run trains with.

    :param quote: ``POST …/training-runs/quote``'s reply.
    :return: The context, harness and system prompt, each when the quote has one.
    """
    lines = []
    if quote.get("contextLength") is not None:
        lines.append(f"context {quote['contextLength']:,} tokens")
    if harness := quoted_harness(quote):
        lines.append(f"harness {harness}")
    if prompt := quote.get("prompt"):
        lines.append(f"system prompt {prompt}")
    return lines


def print_quote(quote: dict) -> None:
    """Print where a run trains, on what, for how long and what it costs.

    :param quote: ``POST …/training-runs/quote``'s reply.
    """
    # Under --json the quote goes to stderr, so it is still seen before the question.
    say = functools.partial(print_text, err=json_output_enabled())
    say(quote_line(quote))
    for line in setting_lines(quote):
        say(f"  {line}")
    if quote.get("steps") is not None:
        step_seconds = quote.get("stepSeconds")
        timing = "" if step_seconds is None else f", about {step_seconds:.1f} s/step"
        say(f"  steps {quote['steps']}{timing}")
    if quote.get("hours") is not None:
        say(f"  about {quote['hours']:.1f} h")
    judge = quote.get("judge")
    evaluation = quote.get("eval")
    no_eval = evaluation is not None and evaluation["allSkipped"]
    total_label = "Train" if no_eval else "Train and evaluate"
    if judge is not None:
        episodes = judge["episodes"]
        detail = (
            judge["model"]
            if episodes is None
            else f"{judge['model']}, about {episodes:,} episodes"
        )
        usd = judge["usd"]
        amount = "as used" if usd is None else dollars(usd)
        say(f"  Judge: {detail}: {amount}")
        if usd is not None:
            total_label = "Train and judge" if no_eval else "Train, evaluate and judge"
    say(f"  {total_label}: {dollars(quote['estimateUsd'])}")
    if no_eval:
        say(f"  No eval will run. {evaluation['noEvalReason']}")
    if evaluation is not None and evaluation["skipped"]:
        for skipped in evaluation["skipped"]:
            said = f"  Eval {skipped['eval']} skipped: {skipped['message']}"
            say(f"{said.removesuffix('.')}.")
        say("  Arena resolves the suite again when the run ends.")
    say("  Step time, hours and cost are estimates.")
    if judge is not None:
        say(
            "  Judge tokens are billed as used."
            if no_eval
            else "  Judge tokens are billed as used, including for after-run evaluation."
        )
    print_warnings(quote)
    if quote.get("fullLengthRows"):
        say(
            "  The estimate assumes full-length rows because dataset row lengths "
            "have not been measured yet."
        )


def fitting_classes(classes: Iterable[dict]) -> list[dict]:
    """The classes the run fits.

    :param classes: ``ClassView`` rows of ``POST compute/fit``'s reply.
    :return: Those rows.
    """
    return [cls for cls in classes if (cls["fit"] or {}).get("fits")]


def print_fit(compute: list[dict]) -> None:
    """Print the classes the run fits, and how many it doesn't; when it fits none, why not.

    :param compute: ``POST compute/fit``'s reply.
    """
    classes = [
        {**cls, "compute": entry["name"]}
        for entry in compute
        for cls in entry["classes"]
    ]
    fitting = fitting_classes(classes)
    emit_rows(
        compute, fitting or classes, fit_columns(len(compute), fitting=bool(fitting))
    )
    others = len(classes) - len(fitting)
    if fitting and others:
        said = "class does not" if others == 1 else "classes do not"
        print_text(f"{others} other {said} fit this run.")
    if any(cls["compute"] == HOSTED for cls in fitting):
        print_text(HOSTED_PRICE_NOTE, err=True)


@click.group("runs")
def runs_group() -> None:
    """The agent's training runs. RUN is a name or ID."""


@runs_group.command("list")
@click.option(
    "--model", default=None, help="Filter to runs using this base model (Hub ID)."
)
@click.option(
    "--dataset",
    default=None,
    help="Filter to runs on this dataset (name or ID).",
)
@page_options
@agent_command
@click.pass_obj
def runs_list(
    settings: Settings,
    agent: str,
    model: str | None,
    dataset: str | None,
    cursor: str | None,
    page_size: int | None,
) -> None:
    """List the agent's training runs: base model, training progress, and the model version each produced."""
    params = {
        "model": model,
        "dataset": dataset,
        "cursor": cursor,
        "pageSize": page_size,
    }
    with arena(settings) as client:
        page = client.request("GET", agent_path(agent, "training-runs"), params=params)
    emit_page_rows(page, RUN_COLUMNS)


def run_path(client: ArenaClient, agent: str, run: str, *parts: str) -> str:
    """The route of one of the agent's runs, or of its *parts*, from its id or name.

    :param client: The client.
    :param agent: The agent's id.
    :param run: The run's id or name.
    :param parts: The route's segments under the run, if any.
    :return: The path.
    :raises ArenaConfigError: No run has the name, or several do.
    """
    runs = agent_path(agent, "training-runs")
    return agent_path(
        agent, "training-runs", paged_id(client, runs, run, "name", "run"), *parts
    )


def call_run(
    settings: Settings, method: str, agent: str, run: str, *parts: str, **kwargs: Any
) -> JsonValue:
    """Send one request to run ``run``'s route *parts*.

    :param settings: The root options.
    :param method: HTTP method.
    :param agent: The agent's id.
    :param run: The run's id or name.
    :param parts: The route's segments under the run, if any.
    :param kwargs: ``json`` or ``params`` for :meth:`ArenaClient.request`.
    :return: Arena's reply.
    """
    with arena(settings) as client:
        path = run_path(client, agent, run, *parts)
        return client.request(method, path, **kwargs)


@runs_group.command("show")
@click.argument("run")
@agent_command
@click.pass_obj
def runs_show(settings: Settings, agent: str, run: str) -> None:
    """Show details for RUN: status, training input, progress, cost and refunds, produced model version, after-run eval and its eval run, and warnings."""
    with arena(settings) as client:
        shown = client.request("GET", run_path(client, agent, run))
        link = open_url(client, agent, "run", shown["id"])
        # --json skips the lambda, and so the eval run lookup.
        emit_lines(
            shown,
            lambda: [
                *run_lines(shown, after_run_eval_run(client, agent, shown)),
                ("Open", link),
            ],
        )
    if not json_output_enabled():
        print_warnings(shown)


def after_run_eval_run(client: ArenaClient, agent: str, run: dict) -> str | None:
    """The eval run of *run*'s after-run eval: the id ``eval-runs show`` and ``stop`` take.

    :param client: The client.
    :param agent: The agent's id.
    :param run: Arena's ``TrainingRunDetailView``.
    :return: The id, or ``None`` when the run has no eval run.
    """
    evaluation = run["afterRunEval"]
    if evaluation is None or evaluation["evalRunId"] is None:
        return None
    # ``evalRunId`` names one eval in an eval run, which a later run's can reuse.
    holding = client.request(
        "GET",
        agent_path(agent, "eval-suite-runs"),
        params={"evalRunId": evaluation["evalRunId"], "trigger": "after_run"},
    )
    return next(
        (made["id"] for made in holding if made["trainingRunId"] == run["id"]), None
    )


class ListByDefault(click.Group):
    """A group that runs ``list`` when the first word names none of its subcommands."""

    def parse_args(self, ctx: click.Context, args: list[str]) -> list[str]:
        """Put ``list`` first unless a subcommand or ``--help`` is.

        :param ctx: The group's context.
        :param args: The command line.
        :return: What is left unparsed.
        """
        if (
            args
            and args[0] not in self.commands
            and args[0] not in ctx.help_option_names
        ):
            args = ["list", *args]
        return super().parse_args(ctx, args)


@runs_group.group("checkpoints", cls=ListByDefault)
def checkpoints_group() -> None:
    """Manage a run's checkpoints. Run 'checkpoints RUN' to list them."""


@checkpoints_group.command("list")
@click.argument("run")
@agent_command
@click.pass_obj
def runs_checkpoints(settings: Settings, agent: str, run: str) -> None:
    """List checkpoints for RUN, newest first, with each checkpoint's eval loss and the run's best.

    Eval loss is computed on 256 held-out rows taken from the start of each
    GPU's partition (so the exact rows depend on the GPU count), measured when
    a supervised run (SFT, SFT on traces, or DPO) saves each checkpoint.
    """
    with arena(settings) as client:
        shown = client.request("GET", run_path(client, agent, run))
    checkpoints = shown["checkpoints"]
    reply = {"bestEvalLoss": shown.get("bestEvalLoss"), "checkpoints": checkpoints}
    # Only supervised runs measure an eval loss.
    columns = without_empty(CHECKPOINT_COLUMNS, checkpoints, "Eval loss")
    emit_rows(reply, checkpoints, columns)


@checkpoints_group.command("delete")
@click.argument("run")
@click.argument("checkpoint_id")
@yes_option
@agent_command
@click.pass_obj
def checkpoints_delete(
    settings: Settings, agent: str, run: str, checkpoint_id: str, yes: bool
) -> None:
    """Delete checkpoint CHECKPOINT_ID of RUN and its files."""
    with arena(settings) as client:
        path = run_path(client, agent, run, "checkpoints", checkpoint_id)
        confirm(
            f"Delete checkpoint {checkpoint_id} of run {run}? Its files will be permanently deleted.",
            yes,
        )
        client.request("DELETE", path)
    emit_done(f"Deleted {checkpoint_id}.", deleted=checkpoint_id)


@runs_group.command("logs")
@click.argument("run")
@click.option(
    "--tail",
    type=click.IntRange(min=1),
    default=None,
    help="Only the last N lines.",
)
@agent_command
@click.pass_obj
def runs_logs(settings: Settings, agent: str, run: str, tail: int | None) -> None:
    """Print RUN's logs."""
    reply = call_run(settings, "GET", agent, run, "logs", params={"tail": tail})
    if json_output_enabled():
        print_json(reply)
        return
    if reply["truncated"]:
        print_text("Log output is truncated; showing only the latest lines.", err=True)
    if reply["logs"]:
        print_text(COLOUR.sub("", reply["logs"]).removesuffix("\n"))
    else:
        print_text("No logs yet.", err=True)


@runs_group.command("metrics")
@click.argument("run")
@click.option(
    "--metric",
    "names",
    multiple=True,
    help="Print per-step values for this metric instead of a summary. Repeat for multiple metrics.",
)
@agent_command
@click.pass_obj
def runs_metrics(
    settings: Settings, agent: str, run: str, names: tuple[str, ...]
) -> None:
    """Print summary statistics (first, last, lowest, and highest values) for each metric of RUN, or per-step values with --metric."""
    metrics = call_run(settings, "GET", agent, run, "metrics")
    # Arena reports no metric until a step finishes, so there is no name to check.
    if names and metrics:
        metrics = named_metrics(metrics, names, run)
    if json_output_enabled():
        print_json(metrics)
    elif names:
        emit_rows(metrics, *step_rows(metrics))
    else:
        emit_rows(metrics, metric_rows(metrics), METRIC_COLUMNS)


def named_metrics(metrics: list[dict], names: tuple[str, ...], run: str) -> list[dict]:
    """The metrics ``--metric`` names, in that order, each once.

    :param metrics: The run's metrics.
    :param names: Each a series, or a metric, which names all of its series.
    :param run: The run as typed.
    :return: The metrics.
    :raises click.UsageError: The run reports no metric of a name.
    """
    found = {}
    for name in names:
        matches = [m for m in metrics if name in (m["series"], m["name"])]
        if not matches:
            msg = f"Run {run} has no metric '{name}'. Run '{suggested('runs', 'metrics', run)}' to list available metrics."
            raise click.UsageError(msg)
        found |= {metric["series"]: metric for metric in matches}
    return list(found.values())


@runs_group.command("stop")
@click.argument("run")
@click.option(
    "--no-eval",
    is_flag=True,
    help="Make no eval after the run stops, so none is billed. Only while the eval has not started.",
)
@yes_unneeded_option
@agent_command
@click.pass_obj
def runs_stop(settings: Settings, agent: str, run: str, no_eval: bool) -> None:
    """Stop RUN, saving a final checkpoint. Unless skipped, an eval of its best checkpoint follows and is billed; skip it with --no-eval while it has not started, or stop it with 'eval-runs stop'. On an ended run, cancels its pending resume."""
    body = {"noEval": True} if no_eval else None
    stopped = call_run(settings, "POST", agent, run, "stop", json=body)
    # Arena takes the stop of an ended run only to withdraw its pending resume.
    ended = stopped["phase"] in ENDED_PHASES
    # True too for a run started with --eval none.
    skipped = stopped.get("noEval", False)
    stop_eval = (
        f"run '{suggested('runs', 'show', run)}' for its eval run ID once it starts, "
        f"then '{suggested('eval-runs', 'stop', 'EVAL_RUN_ID')}'."
    )
    said = "Canceled pending resume for" if ended else "Stopping"
    message = f"{said} {stopped['name']}."
    if no_eval:
        if ended:
            message += "\n--no-eval changed nothing: the run had already ended."
        elif skipped:
            message += "\nNo eval will follow."
    # A run stopped before it has machines has nothing to evaluate.
    elif not (
        ended or skipped or stopped["phase"] in ("Pending", "Admitted", "Allocating")
    ):
        message += (
            "\nArena then evaluates its best checkpoint and charges you for the eval, "
            "unless it skips the eval, as when there is no checkpoint or the run was "
            "started with --eval none."
            f"\nTo skip the eval while it has not started, run '{suggested('runs', 'stop', run, '--no-eval')}'."
            f"\nTo stop the eval, {stop_eval}"
        )
    emit_change(stopped, message)
    # An older Arena ignores --no-eval and answers without noEval.
    if no_eval and not ended and not skipped:
        print_text(
            "Warning: Arena did not take --no-eval, so the eval will still run and be "
            f"billed. To stop it, {stop_eval}",
            err=True,
        )
        raise click.exceptions.Exit(1)


@runs_group.command("archive")
@click.argument("run")
@yes_option
@agent_command
@click.pass_obj
def runs_archive(settings: Settings, agent: str, run: str, yes: bool) -> None:
    """Archive RUN and its checkpoints, evals, and model versions (except those in Models or deployed). Cannot be undone."""
    with arena(settings) as client:
        path = run_path(client, agent, run, "archive")
        confirm(
            f"Archive run {run}? Also archives its checkpoints, evals, and model "
            "versions (except those in Models or deployed). Cannot be undone.",
            yes,
        )
        archived = client.request("POST", path)
    emit_change(archived, f"Archived {archived['name']}.")


@runs_group.command("rename")
@click.argument("run")
@click.argument("name")
@agent_command
@click.pass_obj
def runs_rename(settings: Settings, agent: str, run: str, name: str) -> None:
    """Rename RUN to NAME."""
    renamed = call_run(settings, "PATCH", agent, run, json={"name": name})
    emit_change(renamed, f"Renamed to {renamed['name']}.")


def print_resume(unconfirmed: dict) -> None:
    """Print what a resume deletes and what the run is estimated at.

    :param unconfirmed: A 409 ``resume_not_confirmed``'s body.
    """
    start = unconfirmed.get("fromCheckpoint")
    say = functools.partial(print_text, err=True)
    say(
        f"Resuming from step {start['step']}."
        if start
        else "Restarting from the beginning."
    )
    for checkpoint in unconfirmed["deletedCheckpoints"]:
        archived = " (archived)" if checkpoint["archived"] else ""
        say(f"Will delete checkpoint at step {checkpoint['step']}{archived}.")
    say(
        "Any unfinished checkpoint files after that step will also be deleted. Cannot be undone."
    )
    say(f"Estimated run cost: {money(unconfirmed['estimateUsd'])}.")


@runs_group.command("resume")
@click.argument("run")
@click.option(
    "--checkpoint",
    "checkpoint",
    required=True,
    help=(
        "Checkpoint to resume from: a checkpoint ID, best (the run's best "
        "checkpoint), or last (its last checkpoint). Resuming from an earlier "
        "checkpoint is rejected once a later checkpoint is a model version (Arena "
        "creates model versions for every run's best and last checkpoints). To train "
        "from an earlier checkpoint, start a new run instead: keep it in Models with "
        "`arena agent model-versions add --checkpoint` or from the run's Checkpoints "
        "tab, then pass its model version to `arena agent train --start-model`."
    ),
)
@yes_option
@agent_command
@click.pass_obj
def runs_resume(
    settings: Settings,
    agent: str,
    run: str,
    checkpoint: str,
    yes: bool,
) -> None:
    """Resume a failed or stopped RUN from --checkpoint, deleting any checkpoints after it."""
    with arena(settings) as client:
        path = run_path(client, agent, run)
        body: dict[str, Any] = {
            "checkpointId": marked_checkpoint(client, path, checkpoint)
        }
        while True:
            try:
                reply = client.request("POST", f"{path}/resume", json=body)
                break
            except ArenaResumeNotConfirmedError as exc:
                print_resume(exc.body)
                confirm("Resume this run?", yes)
                # The list can change between answers; each confirm echoes the one just shown.
                body["confirmDeletedSteps"] = exc.deleted_steps
    emit_change(
        reply,
        f"Resuming {reply['run']['name']} from step {reply['fromCheckpoint']['step']} "
        f"(attempt {reply['attempt']}).",
    )
    print_open(client, agent, "run", reply["run"]["id"])


def marked_checkpoint(client: ArenaClient, path: str, checkpoint: str) -> str:
    """The id of the run's checkpoint ``checkpoint`` names: best, last, or an id as given.

    :param client: The client.
    :param path: The run's route.
    :param checkpoint: ``best``, ``last`` or a checkpoint id.
    :return: The checkpoint's id.
    :raises click.UsageError: The run has no best or last checkpoint.
    """
    marks = {"best": "isBest", "last": "isLast"}
    if checkpoint not in marks:
        return checkpoint
    run = client.request("GET", path)
    marked = [row["id"] for row in run["checkpoints"] if row[marks[checkpoint]]]
    if not marked:
        msg = f"This run has no {checkpoint} checkpoint."
        if run["phase"] not in ENDED_PHASES:
            msg = f"Run {printable(run['name'])} has not finished; no {checkpoint} checkpoint yet."
        raise click.UsageError(msg)
    return marked[0]
