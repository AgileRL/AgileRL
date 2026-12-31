# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""The lines and rows the model version and deployment commands print, from Arena's replies."""

from __future__ import annotations

from collections.abc import Callable

from agilerl.cli_agent_views import with_reach
from agilerl.formatting import (
    count,
    first_token,
    interval,
    moment,
    small_money,
    status,
    yes,
)
from agilerl.output import Columns, Lines, without_empty

SERVING = {
    "managed": "managed",
    "dedicated": "dedicated",
    "byoc": "on your cluster",
}


def score_text(result: dict | None) -> str:
    """The score of an eval's result.

    :param result: Arena's ``EvalResult``, or ``None`` without one.
    :return: ``0.82 (0.79 to 0.85)``, or empty.
    """
    return interval(result and result["score"])


MODEL_VERSION_COLUMNS: Columns = {
    "Version": lambda version: version["displayName"],
    "Kind": lambda version: version["kind"],
    "Base model": lambda version: version["baseModel"],
    "Live": lambda version: yes(version["live"]),
    "Latest eval": lambda version: score_text(version["latestEval"]),
    "From suite": lambda version: suite_text(version["latestEval"]),
    "ID": lambda version: "" if version["label"] else version["id"],
}


def listed_columns(versions: list[dict]) -> Columns:
    """The columns of ``model-versions list``: a suite's when a result has one, and registry membership when a version is outside it.

    :param versions: Arena's ``ModelVersionListItem`` list.
    :return: The columns.
    """
    columns = without_empty(MODEL_VERSION_COLUMNS, versions, "From suite")
    if all(version["inRegistry"] for version in versions):
        return columns
    registry: Columns = {
        "In registry": lambda version: "yes" if version["inRegistry"] else "no"
    }
    return {**columns, **registry}


def model_version_lines(version: dict) -> Lines:
    """What ``arena agent model-versions show`` shows.

    :param version: Arena's ``ModelVersionView``.
    :return: The lines.
    """
    return [
        ("Version", version["displayName"]),
        ("Base model", version["baseModel"]),
        ("Kept as", version["registryReason"]),
        ("Created", moment(version["createdAt"])),
        ("ID", version["id"]),
    ]


def feature_check_text(check: dict) -> str:
    """A feature check: ok, or what callers lose.

    :param check: Arena's ``FeatureCheck``.
    :return: ``ok``, or such as ``loses context (8,192 tokens, was 262,144)``.
    """
    if check["ok"]:
        return "ok"
    lost = [
        f"context ({count(check['candidate']['contextTokens'])} tokens, "
        f"was {count(check['current']['contextTokens'])})"
        if warning == "context"
        else warning
        for warning in check["warnings"]
    ]
    return f"loses {', '.join(lost)}"


def compared_check(compared: dict) -> str | None:
    """What callers would lose if a version were deployed now, or why Arena can't say.

    :param compared: Arena's ``ComparedVersion``.
    :return: The words.
    """
    check = compared["featureCheck"]
    if check is None:
        return compared["featureCheckUnavailable"]
    return feature_check_text(check)


def last_served(compared: dict) -> str:
    """Whether a version serves now, the state of a deployment that hasn't stopped, or when it last served.

    :param compared: Arena's ``ComparedVersion``.
    :return: ``now``, a phase such as ``Idle``, a time, or empty when it never served.
    """
    history = compared["servingHistory"]
    if any(span["live"] for span in history):
        return "now"
    for span in history:
        if span["stoppedAt"] is None:
            return status(span["phase"])
    return moment(max((span["stoppedAt"] for span in history), default=None))


def suite_text(result: dict | None) -> str:
    """The suite whose run made a result.

    :param result: Arena's ``EvalResult``, or ``None`` without one.
    :return: ``support:v2``, or empty.
    """
    suite = (result or {}).get("suite")
    return f"{suite['name']}:v{suite['version']}" if suite else ""


def of_eval(show: Callable[[dict], str]) -> Callable[[dict], str]:
    """A fact of a version's latest eval, empty without one.

    :param show: The fact, of Arena's ``EvalDetails``.
    :return: The same fact of a ``ComparedVersion``.
    """

    def fact(compared: dict) -> str:
        details = compared["latestEvalDetails"]
        return show(details) if details else ""

    return fact


def call_cost(details: dict) -> str:
    """What one call of a version cost in its eval.

    :param details: Arena's ``EvalDetails``.
    :return: The cost, or empty for a model with no token price.
    """
    cost = details["costPerCallUsd"]
    return "" if cost is None else small_money(cost)


COMPARED_FACTS: dict[str, Callable[[dict], str | None]] = {
    "Latest eval": lambda compared: score_text(compared["version"]["latestEval"]),
    "From suite": lambda compared: suite_text(compared["version"]["latestEval"]),
    "Rows scored": of_eval(lambda details: count(details["conversations"])),
    "Judge": of_eval(lambda details: details["judgeModel"]),
    "Time to first token": of_eval(
        lambda details: first_token(details["ttftP50Ms"], details["ttftP95Ms"])
    ),
    "Cost per call": of_eval(call_cost),
    "Environment eval": lambda compared: score_text(compared["latestEnvironmentEval"]),
    "Feature check": compared_check,
    "Serving": last_served,
    "Calls in 24 h": lambda compared: count(
        (compared["recentCalls"] or {}).get("calls")
    ),
}


def compared_rows(versions: list[dict]) -> list[list[str | None]]:
    """The rows of ``arena agent model-versions compare``: a fact each, for every version.

    :param versions: Arena's ``ComparedVersion`` list.
    :return: Each fact that some version has: its name, then its value for each version.
    """
    rows = ([fact, *map(show, versions)] for fact, show in COMPARED_FACTS.items())
    return [row for row in rows if any(row[1:])]


def deployed_model(deployment: dict) -> str:
    """The name of what a deployment serves.

    :param deployment: Arena's ``DeploymentRevisionView``, or the reply for one
        deployment, which doesn't name its managed model.
    :return: The managed model, else the version's label or id.
    """
    return (
        deployment.get("managedModel")
        or deployment["modelVersionLabel"]
        or deployment["modelVersionId"]
    )


def started_by(deployment: dict) -> str:
    """How a deployment started, and who started it.

    :param deployment: Arena's ``DeploymentRevisionView``.
    :return: ``first deploy``, or such as ``rollback, by ada@example.com``.
    """
    change = deployment["change"]
    if change is None:
        return "first deploy"
    started = change["action"]
    if started == "prompt":
        started = f"prompt {deployment['promptReference'] or 'removed'}"
    return f"{started}, by {change['by']['email']}" if change["by"] else started


DEPLOYMENT_COLUMNS: Columns = {
    "Revision": lambda deployment: deployment["revision"],
    "Model": deployed_model,
    "Status": lambda deployment: status(deployment["phase"]),
    "Compute": lambda deployment: deployment["compute"],
    "Started by": started_by,
    "Created": lambda deployment: moment(deployment["createdAt"]),
    "ID": lambda deployment: deployment["id"],
}


def not_ready_reason(deployment: dict) -> str | None:
    """Return the non-serving reason for a deployment, or ``None``.

    :param deployment: Arena deployment response.
    :return: ``Ready`` condition message, or ``None`` if serving, user-stopped, or absent.
    """
    # User-initiated stops are reflected in status; ignore stale billing messages.
    if deployment["suspendedBy"] == "user":
        return None
    for condition in deployment.get("conditions") or []:
        if condition["type"] == "Ready" and condition["status"] != "True":
            message = condition["message"]
            # Restarting clears ``suspendedBy`` before the ``Ready`` message is updated.
            user_stop = message == "serving stopped: stopped_by_user"
            return None if user_stop or not message else starting_reason(message)
    return None


def starting_reason(message: str) -> str:
    """What a starting inference server is doing, where the operator's words read as a fault.

    :param message: The ``Ready`` condition's message.
    :return: Plain words, else *message* as it is.
    """
    server = "the inference server"
    prefetches = ("prefetch-model", "prefetch-checkpoint")
    if message in {
        f'{server} is waiting in init container "{name}"' for name in prefetches
    }:
        return "Downloading the model."
    # A server still loading its model refuses the probe's connection.
    if message.startswith(
        f"{server}'s readiness probe is failing"
    ) and message.endswith("connection refused"):
        return "Loading the model."
    # The operator calls every image a job VM downloads "the trainer".
    download = f"{server} is downloading the trainer: "
    if message.startswith(download):
        return f"Downloading the server image: {message.removeprefix(download)}."
    return message


def serving_text(deployment: dict) -> str:
    """How a deployment is served.

    :param deployment: Arena's reply for one deployment.
    :return: The words.
    """
    if deployment.get("servedBy") == "clusterLlm":
        return "on your cluster's provider account"
    return SERVING[deployment["servingMode"]]


def deployment_lines(deployment: dict) -> Lines:
    """What ``arena agent deployments show`` shows.

    :param deployment: Arena's reply for one deployment.
    :return: The lines.
    """
    replicas, idle = deployment["replicas"], deployment["scaleToZero"]
    change = deployment["change"] or {}
    check = change.get("featureCheck")
    return [
        ("Revision", deployment["revision"]),
        ("Model", deployed_model(deployment)),
        ("Status", with_reach(status(deployment["phase"]), deployment)),
        ("Reason", not_ready_reason(deployment)),
        ("Serving", serving_text(deployment)),
        ("Compute", deployment["compute"]),
        ("System prompt", deployment["promptReference"]),
        (
            "Replicas",
            replicas and f"{replicas['ready']} of {replicas['desired']} ready",
        ),
        ("Scales to zero", idle and f"after {idle_time(idle['idleMinutes'])}"),
        ("Wake error", deployment["wakeError"]),
        ("Started by", started_by(deployment)),
        (
            "Replaced",
            change.get("fromModelVersionLabel") or change.get("fromModelVersionId"),
        ),
        ("Eval run", change.get("evalRunId")),
        ("Feature check", check and feature_check_text(check)),
        ("Created", moment(deployment["createdAt"])),
        ("ID", deployment["id"]),
    ]


def idle_time(minutes: int) -> str:
    """How long a deployment is idle before it scales to zero.

    :param minutes: The minutes.
    :return: ``10 minutes idle``.
    """
    return "1 minute idle" if minutes == 1 else f"{minutes} minutes idle"


def gpu_count_note(target: dict, gpu_type: str, picked: str) -> str | None:
    """Say why ``--gpu-type`` got a class with several GPUs.

    :param target: The deploy's compute, from ``POST compute/serving-fit``.
    :param gpu_type: ``--gpu-type``.
    :param picked: The class the quote names.
    :return: The line; ``None`` for one GPU.
    """
    classes = [cls for cls in target["classes"] if cls["gpuType"] == gpu_type]
    chosen = next((cls for cls in classes if cls["shape"] == picked), None)
    picks = {row["shape"] for row in target["gpuTypes"]}
    if chosen is None or picked not in picks or chosen["gpusPerNode"] == 1:
        return None
    smallest = min(classes, key=lambda cls: cls["gpusPerNode"])
    if smallest["gpusPerNode"] == chosen["gpusPerNode"]:
        return f"{picked} is the smallest {gpu_type} class on {target['name']}."
    reason = (smallest["reason"] or "Arena gives no reason").rstrip(".")
    note = f"{smallest['shape']} doesn't fit: {reason}."
    # Only the sizer's KV cache refusal depends on the context.
    if "KV cache" in reason:
        note += " A lower --max-context-length may let it fit."
    return note
