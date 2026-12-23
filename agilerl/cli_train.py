# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""``arena agent train`` starts a run from a training manifest, as a file, flags, or both; ``arena agent runs`` inspects runs."""

from __future__ import annotations

import functools
import uuid
from decimal import Decimal
from pathlib import Path
from typing import Any, cast

import click
from rich.console import Console
from rich.markup import escape

from agilerl import console, error_console
from agilerl.choices import TraceWindow
from agilerl.cli_common import (
    F,
    ServedSchemaGroup,
    Settings,
    agent_command,
    agent_path,
    arena,
    choose_target,
    confirm,
    emit_page,
    manifest_file_option,
    page_options,
    paged_id,
    read_manifest,
    window_options,
    yes_option,
    yes_unneeded_option,
)
from agilerl.client import ArenaClient
from agilerl.exceptions import ArenaResumeNotConfirmedError
from agilerl.manifest_flags import merge
from agilerl.output import (
    emit_done,
    emit_result,
    emit_validation,
    json_output_enabled,
)


def training_manifest(
    client: ArenaClient, file: Path | None, fields: dict[str, Any]
) -> dict[str, Any]:
    """The run's manifest: -f's fields, then the field flags over them, then its compute.

    :param client: The client, to read Arena's compute.
    :param file: ``-f``, a YAML or JSON manifest.
    :param fields: The field flags given.
    :return: The manifest, with ``compute`` set unless ``gpus`` leaves it to Arena.
    """
    manifest = merge(read_manifest(file) if file else {}, fields)
    # Arena puts --gpus on the cheapest compute that has them when none is named;
    # otherwise it wants compute whenever the organization has a cluster, so a quote picks it too.
    if manifest.get("gpus") is None or manifest.get("compute") is not None:
        manifest["compute"] = choose_target(client, manifest.get("compute"), "training")
    return manifest


quote_option = click.option(
    "--quote",
    "quote_only",
    is_flag=True,
    help="Check the manifest, its quote and where it fits; never starts a run, also with --yes.",
)
idempotency_key_option = click.option(
    "--idempotency-key",
    default=None,
    help="Starts at most one run for this key; default: a new key, printed.",
)
replaces_option = click.option(
    "--replaces",
    default=None,
    metavar="RUN_ID",
    help="Stop this run of the agent once the new one starts, e.g. one waiting for capacity on another class.",
)
eval_option = click.option(
    "--eval",
    "eval_suite",
    default=None,
    metavar="SUITE[:vN]|none",
    help="The eval suite the run's after-run eval runs, or none to skip it; default: the agent's default suite.",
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
    """Start a training run from -f run.yaml and/or flags (the manifest fields Arena serves); flags override the file's fields. Shows the run's quote and asks first.

    --from and --to train on the conversations of the manifest's traces
    dataset, such as the live traces (traffic), that started in that range
    (the manifest's window); without them, on all of it.
    """
    if eval_suite is not None:
        fields["eval"] = eval_field(eval_suite)
    fields["window"] = window
    with arena(settings) as client:
        manifest = training_manifest(client, file, fields)
        if quote_only:
            dry_run_report(client, agent, manifest)
            return
        quote_and_confirm(client, agent, manifest, yes)
        emit_result(
            start_run(client, agent, manifest, idempotency_key, replaces=replaces)
        )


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
            msg = "Name one input: --dataset or --environment."
            raise click.UsageError(msg)
        return func(*args, dataset=dataset, environment=environment, **kwargs)

    return cast("F", wrapper)


@train.command("methods")
@click.option("--dataset", default=None, help="Dataset name or id.")
@click.option("--environment", default=None, help="Environment name, name:vN or id.")
@one_input
@agent_command
@click.pass_obj
def train_methods(
    settings: Settings, agent: str, dataset: str | None, environment: str | None
) -> None:
    """List the kinds of training a dataset or environment takes, then the rest with why not."""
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
        console.print(method["trainingType"])
    for method in [m for m in methods if not m["offered"]]:
        console.print(f"{method['trainingType']}  {method['reason']}", style="dim")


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
    # stderr, so --json output stays one document and a retry can reuse the key.
    error_console.print(f"Idempotency key: {key}")
    return client.request(
        "POST",
        agent_path(agent, "training-runs"),
        json=manifest,
        params={"replaces": replaces},
        headers={"Idempotency-Key": key},
        bearer=bearer,
    )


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
    if not json_output_enabled():
        emit_validation(validation)
        print_fit(fit)
    quote = client.request(
        "POST", agent_path(agent, "training-runs", "quote"), json=manifest
    )
    if json_output_enabled():
        emit_result({"validation": validation, "quote": quote, "fit": fit})
        return
    print_quote(quote)


def dollars(amount: float | str) -> str:
    """An estimate to the cent, e.g. ``~$7.05``.

    :param amount: Dollars, as the API sends them: a number or a decimal string.
    :return: The amount as printed.
    """
    return f"~${Decimal(str(amount)):.2f}"


def print_warnings(out: Console, reply: dict) -> None:
    """Print each warning a quote or a run carries.

    :param out: The console the reply prints to.
    :param reply: ``POST …/training-runs/quote``'s reply, or a run.
    """
    for warning in reply.get("warnings", []):
        # Arena's warning text, never Rich markup.
        out.print(f"  [yellow]Warning[/yellow]: {escape(warning)}", soft_wrap=True)


def print_quote(quote: dict) -> None:
    """Print where a run trains, on what, for how long and what it costs.

    :param quote: ``POST …/training-runs/quote``'s reply.
    """
    # Under --json the quote goes to stderr, so it is still seen before the question.
    out = error_console if json_output_enabled() else console
    gpus = f"{quote['numNodes']} x {quote['gpusPerNode']} x {quote['gpuType']}"
    out.print(
        f"Quote: {quote['compute']}, {quote['resourceClass']} ({gpus}), "
        f"${quote['hourlyUsd']}/h"
    )
    if quote.get("contextLength") is not None:
        out.print(f"  context {quote['contextLength']:,} tokens")
    if quote.get("steps") is not None:
        step_seconds = quote.get("stepSeconds")
        timing = "" if step_seconds is None else f", about {step_seconds:.1f} s/step"
        out.print(f"  steps {quote['steps']}{timing}")
    if quote.get("hours") is not None:
        out.print(f"  about {quote['hours']:.1f} h")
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
        out.print(f"  Judge: {detail}: {amount}")
        if usd is not None:
            total_label = "Train and judge" if no_eval else "Train, evaluate and judge"
    out.print(f"  {total_label}: {dollars(quote['estimateUsd'])}")
    if no_eval:
        out.print(f"  No eval will run. {evaluation['noEvalReason']}")
    if evaluation is not None and evaluation["skipped"]:
        for skipped in evaluation["skipped"]:
            # Eval names and messages are the user's own text, never Rich markup.
            said = f"  Eval {escape(skipped['eval'])} skipped: {escape(skipped['message'])}"
            out.print(f"{said.removesuffix('.')}.")
        out.print("  Arena resolves the suite again when the run ends.")
    out.print("  Step time, hours and cost are estimates.")
    if judge is not None:
        out.print(
            "  Judge tokens bill as used."
            if no_eval
            else "  Judge tokens bill as used, the eval's too."
        )
    print_warnings(out, quote)
    if quote.get("fullLengthRows"):
        out.print(
            "  The estimate assumes full-length rows: the dataset's row lengths "
            "are not measured yet."
        )


def print_fit(compute: list[dict]) -> None:
    """Print each compute's classes: whether the run fits and at how many nodes, its capacity, why not, and the price.

    :param compute: ``POST compute/fit``'s reply.
    """
    rows = [
        {
            "compute": entry["name"],
            "class": cls["shape"],
            "hardware": cls["displayName"],
            "fits": (cls.get("fit") or {}).get("fits"),
            "cheapest": (cls.get("fit") or {}).get("cheapest"),
            "nodes": (cls.get("fit") or {}).get("numNodes"),
            "capacity": (cls.get("capacity") or {}).get("room"),
            "reason": (cls.get("fit") or {}).get("reason"),
            "pricePerHour": cls.get("pricePerHour"),
        }
        for entry in compute
        for cls in entry.get("classes", [])
    ]
    emit_result(rows)


@click.group("runs")
def runs_group() -> None:
    """The agent's training runs. RUN is a name or an id."""


@runs_group.command("list")
@click.option(
    "--model", default=None, help="Only runs that train this base model (its Hub id)."
)
@click.option(
    "--dataset",
    default=None,
    help="Only runs that train on this dataset (its name or id).",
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
    """List the agent's training runs: base model, progress while training, and the version each made."""
    params = {
        "model": model,
        "dataset": dataset,
        "cursor": cursor,
        "pageSize": page_size,
    }
    with arena(settings) as client:
        page = client.request("GET", agent_path(agent, "training-runs"), params=params)
    emit_page(page, "items")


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
) -> None:
    """Send one request to run ``run``'s route *parts* and print its result.

    :param settings: The root options.
    :param method: HTTP method.
    :param agent: The agent's id.
    :param run: The run's id or name.
    :param parts: The route's segments under the run, if any.
    :param kwargs: ``json`` or ``params`` for :meth:`ArenaClient.request`.
    """
    with arena(settings) as client:
        path = run_path(client, agent, run, *parts)
        emit_result(client.request(method, path, **kwargs))


@runs_group.command("show")
@click.argument("run")
@agent_command
@click.pass_obj
def runs_show(settings: Settings, agent: str, run: str) -> None:
    """Show RUN: its manifest as sent, status, cost and refunds, checkpoints, and any warnings."""
    with arena(settings) as client:
        shown = client.request("GET", run_path(client, agent, run))
    if json_output_enabled():
        emit_result(shown)
        return
    warnings = shown.pop("warnings", [])
    emit_result(shown)
    print_warnings(console, {"warnings": warnings})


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
    """A run's checkpoints: ``checkpoints RUN`` lists them."""


@checkpoints_group.command("list")
@click.argument("run")
@agent_command
@click.pass_obj
def runs_checkpoints(settings: Settings, agent: str, run: str) -> None:
    """List RUN's checkpoints, newest first, with each one's eval loss and the run's best.

    Eval loss is the loss on 256 held-out rows, the first of each GPU's share
    (so which rows depends on the GPU count), measured as a supervised run
    (SFT, SFT on traces, DPO) saves each checkpoint.
    """
    with arena(settings) as client:
        shown = client.request("GET", run_path(client, agent, run))
    checkpoints = shown["checkpoints"]
    best_eval_loss = shown.get("bestEvalLoss")
    if json_output_enabled():
        emit_result({"bestEvalLoss": best_eval_loss, "checkpoints": checkpoints})
        return
    columns = ["step", "evalLoss", "isBest", "isLast", "modelVersionId", "createdAt"]
    emit_result(checkpoints, columns=columns)
    console.print(
        "Best eval loss: "
        + ("not measured" if best_eval_loss is None else f"{best_eval_loss:.4g}")
    )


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
            f"Delete checkpoint {checkpoint_id} of run {run}? Its files go for good.",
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
    call_run(settings, "GET", agent, run, "logs", params={"tail": tail})


@runs_group.command("metrics")
@click.argument("run")
@agent_command
@click.pass_obj
def runs_metrics(settings: Settings, agent: str, run: str) -> None:
    """Print RUN's metrics."""
    call_run(settings, "GET", agent, run, "metrics")


@runs_group.command("stop")
@click.argument("run")
@yes_unneeded_option
@agent_command
@click.pass_obj
def runs_stop(settings: Settings, agent: str, run: str) -> None:
    """Stop RUN. It saves a final checkpoint, which is evaluated. Stopping an ended run withdraws its pending resume."""
    call_run(settings, "POST", agent, run, "stop")


@runs_group.command("archive")
@click.argument("run")
@yes_option
@agent_command
@click.pass_obj
def runs_archive(settings: Settings, agent: str, run: str, yes: bool) -> None:
    """Archive RUN: it leaves the run list."""
    with arena(settings) as client:
        path = run_path(client, agent, run, "archive")
        confirm(f"Archive run {run}?", yes)
        emit_result(client.request("POST", path))


@runs_group.command("rename")
@click.argument("run")
@click.argument("name")
@agent_command
@click.pass_obj
def runs_rename(settings: Settings, agent: str, run: str, name: str) -> None:
    """Rename RUN to NAME."""
    call_run(settings, "PATCH", agent, run, json={"name": name})


def print_resume(unconfirmed: dict) -> None:
    """Print what a resume deletes and what the run is estimated at.

    :param unconfirmed: A 409 ``resume_not_confirmed``'s body.
    """
    # Under --json the warning goes to stderr, keeping stdout the result.
    out = error_console if json_output_enabled() else console
    start = unconfirmed.get("fromCheckpoint")
    out.print(
        f"Resuming from step {start['step']}." if start else "Restarting from scratch."
    )
    for checkpoint in unconfirmed["deletedCheckpoints"]:
        archived = " (archived)" if checkpoint["archived"] else ""
        out.print(f"Deletes the checkpoint at step {checkpoint['step']}{archived}.")
    out.print(
        "Any unfinished checkpoint files after it are deleted too. You can't undo this."
    )
    out.print(f"This run is estimated at ${unconfirmed['estimateUsd']:.2f}.")


@runs_group.command("resume")
@click.argument("run")
@click.option(
    "--checkpoint",
    "checkpoint",
    required=True,
    help=(
        "The checkpoint to resume from: its id, or best or last for the run's best "
        "or last checkpoint. An earlier one is refused once a later one is a model "
        "version, which Arena makes of every run's best and last. To go back to it, "
        "start a new run instead: keep it in Models from the run's Checkpoints tab, "
        "then pass its model version to `arena agent train --start-model`."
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
    """Run failed or stopped RUN again from CHECKPOINT, deleting the checkpoints after it."""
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
    if json_output_enabled():
        emit_result(reply)
        return
    console.print(
        f"Resuming {reply['run']['name']} from step {reply['fromCheckpoint']['step']} "
        f"(attempt {reply['attempt']})."
    )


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
    checkpoints = client.request("GET", path)["checkpoints"]
    marked = [row["id"] for row in checkpoints if row[marks[checkpoint]]]
    if not marked:
        msg = f"This run has no {checkpoint} checkpoint."
        raise click.UsageError(msg)
    return marked[0]
