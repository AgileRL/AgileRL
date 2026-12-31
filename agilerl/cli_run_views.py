# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""The lines and rows the training commands print, from Arena's replies."""

from __future__ import annotations

import re

from agilerl.cli_views import CLASS_COLUMNS
from agilerl.formatting import (
    count,
    interval,
    measured,
    moment,
    money,
    status,
    time_left,
    yes,
)
from agilerl.output import Columns, Lines

RUN_COLUMNS: Columns = {
    "Name": lambda run: run["name"],
    "Kind": lambda run: run["trainingType"],
    "Status": lambda run: status(run["phase"]),
    "Compute": lambda run: run["compute"],
    "Cost": lambda run: "" if run["costUsd"] is None else money(run["costUsd"]),
    "Created": lambda run: moment(run["createdAt"]),
}
CHECKPOINT_COLUMNS: Columns = {
    "Step": lambda checkpoint: count(checkpoint["step"]),
    "Eval loss": lambda checkpoint: measured(checkpoint["evalLoss"]),
    "Best": lambda checkpoint: yes(checkpoint["isBest"]),
    "Last": lambda checkpoint: yes(checkpoint["isLast"]),
    "Model version": lambda checkpoint: checkpoint["modelVersionId"],
    "ID": lambda checkpoint: checkpoint["id"],
}
METRIC_COLUMNS: Columns = {
    "Metric": lambda row: row["series"],
    "Steps": lambda row: count(len(row["values"])),
    "First": lambda row: measured(row["values"][0] if row["values"] else None),
    "Last": lambda row: measured(row["values"][-1] if row["values"] else None),
    "Lowest": lambda row: measured(min(row["values"], default=None)),
    "Highest": lambda row: measured(max(row["values"], default=None)),
}


def run_lines(run: dict, eval_run: str | None) -> Lines:
    """What ``arena agent runs show`` shows.

    :param run: Arena's ``TrainingRunDetailView``.
    :param eval_run: The id of the eval run of its after-run eval, if it has one.
    :return: The lines.
    """
    compute = [run["compute"], (run["quote"] or {}).get("resourceClass")]
    return [
        ("Name", run["name"]),
        ("Status", run_status(run)),
        ("Kind", run["trainingType"]),
        ("Model", run["baseModel"]),
        ("Dataset", run["datasetReference"]),
        ("Environment", run["manifest"].get("environment")),
        ("System prompt", run["promptReference"]),
        ("Harness", harness_text(run)),
        ("Progress", progress_text(run["progress"])),
        ("Compute", ", ".join(filter(None, compute))),
        ("Cost", cost_text(run)),
        ("Model version", result_text(run["result"])),
        (
            "Eval",
            after_run_eval_text(run["afterRunEval"])
            or ("none" if run.get("noEval") else ""),
        ),
        ("Eval run", eval_run),
        ("Created", moment(run["createdAt"])),
        ("ID", run["id"]),
    ]


# Translates the operator's pod blocker lines into plain CLI status text.
def blocker_text(blocker: str) -> str | None:
    """What keeps a pod from starting, in words.

    :param blocker: The operator's message about the pod.
    :return: The words, or ``None`` for a message this CLI doesn't know.
    """
    # Who a blocker is about, as the operator names a pod, and an init container in it.
    pod = r"(?:the Ray head|a trainer worker|the inference server)(?:'s init container \"[^\"]*\")?"
    # Matched right after the pod's name; Kubernetes' own text follows the lead-in.
    pod_blockers = (
        (
            " can't be scheduled",
            "The cluster cannot schedule the run on a machine yet.",
        ),
        (
            " can't pull its container image",
            "The cluster cannot download the trainer image yet.",
        ),
        (
            " runs out of memory",
            "The trainer ran out of memory during startup. Use more GPUs or a shorter context.",
        ),
        (" keeps crashing", "The trainer keeps crashing during startup."),
        (" can't start its container", "The cluster cannot start the trainer."),
        (
            " is missing a Secret or ConfigMap",
            "The trainer is missing required cluster configuration.",
        ),
        (" can't mount its volume", "The cluster cannot attach storage for the run."),
        (" is waiting in init container", "Waiting for trainer initialization."),
    )
    if blocker.startswith("Kubernetes refused a pod"):
        return "The cluster's security policy rejected the trainer pod."
    who = re.match(pod, blocker)
    if who is None:
        return None
    rest = blocker[who.end() :]
    download = re.match(
        r" is downloading the trainer: (\d+\.\d of \d+\.\d GB|unpacking \d+\.\d GB)$",
        rest,
    )
    if download:
        return f"Downloading the trainer: {download[1]}."
    if re.match(r"'s \w+ probe is failing", rest):
        return "The trainer is not passing health checks yet."
    return next((said for lead, said in pod_blockers if rest.startswith(lead)), None)


def starting_text(message: str) -> str:
    """Why a starting run hasn't started, in words.

    :param message: What the run's cluster says.
    :return: Its blocker, else the workers it waits for, else a plain line.
    """
    # Shorten the operator's unreachable-machines status line for CLI output.
    if message == "The machines for this job are not answering. Arena keeps trying.":
        return "No response from servers - retrying."
    if message.startswith(
        "the cluster's operator failed to install it and is retrying"
    ):
        return "The cluster could not create the training job yet; retrying."
    workers = re.match(r"waiting for (\d+) trainer workers? to join(?:: )?", message)
    known = blocker_text(message[workers.end() :] if workers else message)
    if known is not None:
        return known
    if workers:
        noun = "worker" if workers[1] == "1" else "workers"
        return f"Waiting for {workers[1]} trainer {noun} to join."
    return "Starting run. Cluster setup may take a few minutes."


def run_status(run: dict) -> str:
    """A run's phase, and why it failed or what it waits for.

    :param run: Arena's ``TrainingRunView``.
    :return: The words.
    """
    # A run that starts or finishes as it should has its phase as the reason.
    reason = None if run["waitingReason"] == run["phase"] else run["waitingReason"]
    # The run still has its ended phase until the resume starts.
    if reason == "ResumeQueued":
        return (
            f"Queued to resume: {run['waitingMessage'].removeprefix('Resume queued. ')}"
        )
    # The ``waitingReason`` values whose ``waitingMessage`` Arena already writes for people.
    named_waits = (
        "InsufficientCredits",
        "NoClusterAvailable",
        "ClusterDraining",
        "WaitingForCapacity",
        "WaitingForDataset",
        "WaitingForTrainerImage",
        "ClusterDisabled",
        "Restarting",
        "ClearingCheckpoints",
    )
    message = run["waitingMessage"]
    if message and run["phase"] == "Starting" and reason not in named_waits:
        message = starting_text(message)
    why = run["failureReason"] or message or status(reason).lower()
    return with_reason(run["phase"], why)


def with_reason(phase: str, why: str | None) -> str:
    """A phase, then why when there is a reason.

    :param phase: Arena's phase.
    :param why: The reason.
    :return: ``Failed: the machines were lost``.
    """
    return f"{status(phase)}: {why}" if why else status(phase)


def harness_text(view: dict) -> str | None:
    """The harness a run or an eval plays its episodes with, and its config.

    :param view: A reply with ``harness`` and ``harnessConfig``.
    :return: ``codex@0.5.0, codex:v2``, or ``None`` without a harness.
    """
    config = view["harnessConfig"]
    if config is None:
        return view["harness"]
    return f"{view['harness']}, {config['name']}:v{config['version']}"


def progress_text(progress: dict | None) -> str:
    """How far a run has trained.

    :param progress: Arena's ``TrainingRunProgress``, or ``None`` before the first step.
    :return: ``3 of 12 steps, about 40 minutes left``, or empty.
    """
    if progress is None:
        return ""
    done = f"step {count(progress['step'])}"
    if progress["steps"] is not None:
        done = f"{count(progress['step'])} of {count(progress['steps'])} steps"
    if progress["secondsLeft"] is None:
        return done
    return f"{done}, about {time_left(progress['secondsLeft'])} left"


def cost_text(run: dict) -> str:
    """What a run has cost, of what it was estimated at.

    :param run: Arena's ``TrainingRunView``.
    :return: ``$111.63 of ~$133.88``, or empty when neither is known.
    """
    billed = money(run["costUsd"]) if run["costUsd"] else ""
    estimate = "" if run["estimateUsd"] is None else f"~{money(run['estimateUsd'])}"
    cost = " of ".join(filter(None, [billed, estimate]))
    refund = f"{money(run['refundUsd'])} refunded" if run["refundUsd"] else ""
    return ", ".join(filter(None, [cost, refund]))


def result_text(result: dict | None) -> str:
    """The model version a run made.

    :param result: Arena's ``TrainingRunResult``, or ``None`` before there is one.
    :return: ``v3, from step 2`` (``deleted, from step 2`` once the version is deleted), or empty.
    """
    if result is None:
        return ""
    version = result["label"] or result["modelVersionId"] or "deleted"
    return f"{version}, from step {count(result['step'])}"


def after_run_eval_text(evaluation: dict | None) -> str:
    """The eval after a run: its score, or where it is.

    :param evaluation: Arena's ``AfterRunEval``, or ``None`` before there is one.
    :return: ``Succeeded: 0.82 (0.79 to 0.85)``, or empty.
    """
    if evaluation is None:
        return ""
    score = interval((evaluation["result"] or {}).get("score"))
    message = evaluation["message"]
    # A running eval's message only names Arena's job.
    if evaluation["phase"] == "Running" and (message or "").startswith(
        "runs in suite run "
    ):
        message = None
    text = with_reason(evaluation["phase"], score or message)
    rows = training_rows(evaluation)
    text = f"{text}, on {rows}" if rows else text
    return ". ".join(filter(None, (text, answer_key_note(evaluation))))


def answer_key_note(line: dict) -> str | None:
    """What a score with no answer key says beside it.

    :param line: Arena's ``AfterRunEval`` or ``SuiteRunEvalView``.
    :return: The words, or ``None`` without such a score.
    """
    # Arena leaves ``noAnswerKey`` out when false, and older versions never send it.
    if line.get("noAnswerKey") and line["result"]:
        return "No answer key: the judge's opinion, not accuracy"
    return None


def training_rows(evaluation: dict | None) -> str | None:
    """The rows an after-run eval scored in place of live traffic.

    :param evaluation: Arena's ``AfterRunEval``, or ``None``.
    :return: Such as ``the rows of support:v1 held out from training``, or ``None``.
    """
    held = evaluation and evaluation.get("heldOut")
    if not held or held["source"] != "trainingDataset":
        return None
    return f"the rows of {held['dataset']} held out from training"


def metric_rows(metrics: list[dict]) -> list[dict]:
    """A row per metric: training metrics first, machine usage last, each in Arena's order.

    :param metrics: Arena's ``RunMetricView`` list.
    :return: Each metric's ``series``, and its ``values`` that are numbers.
    """
    ranks = {"training": 0, "resource": 2}
    ordered = sorted(metrics, key=lambda metric: ranks.get(metric["category"], 1))
    return [
        {
            "series": metric["series"],
            "values": [
                point["value"]
                for point in metric["points"]
                if point["value"] is not None
            ],
        }
        for metric in ordered
    ]


def step_rows(metrics: list[dict]) -> tuple[list[dict], Columns]:
    """A row per step of *metrics*, with a column for each.

    :param metrics: Arena's ``RunMetricView`` list.
    :return: The rows, and their columns.
    """
    values = {
        metric["series"]: {
            point["step"]: point["value"]
            for point in metric["points"]
            if point["value"] is not None
        }
        for metric in metrics
    }
    steps = sorted({p["step"] for metric in metrics for p in metric["points"]})
    columns: Columns = {"Step": lambda row: count(row["step"])}
    for series, by_step in values.items():
        columns[series] = lambda row, by_step=by_step: measured(
            by_step.get(row["step"])
        )
    return [{"step": step} for step in steps], columns


def fit_columns(computes: int, fitting: bool) -> Columns:
    """The columns of ``train --quote``'s classes.

    :param computes: How many computes the classes are on; with more than one, a column names it.
    :param fitting: The rows are classes the run fits, not ones it doesn't.
    :return: The columns of a ``ClassView`` with its ``compute``.
    """
    named: Columns = {"Compute": lambda cls: cls["compute"]} if computes > 1 else {}
    if fitting:
        return {**named, **CLASS_COLUMNS, "Note": fit_note}
    columns = {name: CLASS_COLUMNS[name] for name in ("Class", "Hardware")}
    return {**named, **columns, "Why": lambda cls: (cls["fit"] or {}).get("reason")}


def fit_note(cls: dict) -> str:
    """What to know of a class the run fits.

    :param cls: Arena's ``ClassView``.
    :return: ``cheapest that fits, 2 nodes``, or empty.
    """
    nodes = cls["fit"]["numNodes"]
    notes = [
        "cheapest that fits" if cls["fit"]["cheapest"] else "",
        f"{nodes} nodes" if nodes > 1 else "",
    ]
    return ", ".join(filter(None, notes))
