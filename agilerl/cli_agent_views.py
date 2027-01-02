# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""The lines and rows the agent and trace commands print, from Arena's replies."""

from __future__ import annotations

from agilerl.cli_views import GRACE_CHARGE, credit_notices, credit_state
from agilerl.formatting import (
    count,
    first_token,
    moment,
    money,
    one_decimal,
    status,
    whole,
    window,
)
from agilerl.output import Columns, Lines, cell

CREDIT_HOLD = "Your deployment is waiting for credit. It starts automatically when credit is available."

ATTENTION = {
    "evalReadyToPromote": "eval ready to promote",
    "trainingDataReady": "training data ready",
    "runWaitingForGpus": "run waiting for GPUs",
    "draftWithoutModel": "nothing deployed",
    "deployFailed": "deploy failed",
    "deployStarting": "deploy starting",
    "creditSuspended": "suspended for lack of credit, starts automatically when credit is available",
    "creditGrace": "out of credit",
}


def agent_status(agent: dict) -> str:
    """Whether an agent is a draft, archived, or its deployment's phase.

    :param agent: Arena's ``AgentView``.
    :return: The words.
    """
    if agent["archivedAt"]:
        return "Archived"
    return status(agent["deploymentPhase"] or "draft")


AGENT_COLUMNS: Columns = {
    "Name": lambda agent: agent["name"],
    "Status": agent_status,
    "Created": lambda agent: moment(agent["createdAt"]),
    "URL": lambda agent: agent["url"],
}


def agent_lines(agent: dict, version: str | None) -> Lines:
    """What ``arena agent show`` shows.

    :param agent: Arena's ``AgentDetailView``.
    :param version: The name of the model version its deployment serves; ``None`` for a managed model or no deployment.
    :return: The lines.
    """
    deployment = agent["deployment"]
    state = agent_status(agent)
    if deployment and deployment.get("creditHoldMessage"):
        state = deployment["creditHoldMessage"]
    elif deployment and deployment["unreachableReason"]:
        state = with_reach(state, deployment)
    elif agent["suspendedBy"] == "credits" and agent["deploymentPhase"] in (
        "Pending",
        "Provisioning",
        "Starting",
    ):
        state = CREDIT_HOLD
    elif agent["suspendedBy"] == "credits":
        state = f"{state}, out of credit"
    saves = "no"
    if agent["recordTraces"]:
        saves = "yes, PII redacted" if agent["piiRedaction"] else "yes"
    return [
        ("Name", agent["name"]),
        ("Status", state),
        ("Model", served_model(deployment, version) if deployment else None),
        ("System prompt", deployment["promptReference"] if deployment else None),
        ("URL", agent["url"]),
        ("Saves traces", saves),
        ("Created", moment(agent["createdAt"])),
        ("ID", agent["id"]),
    ]


def with_reach(state: str, deployment: dict) -> str:
    """A state, and why callers can't reach the deployment when they can't.

    :param state: The state's words.
    :param deployment: Arena's ``DeploymentView``.
    :return: The words.
    """
    why = deployment["unreachableReason"]
    return f"{state}, not reachable: {why}" if why else state


def served_model(deployment: dict, version: str | None) -> str:
    """What a deployment serves, and where.

    :param deployment: Arena's ``DeploymentView``.
    :param version: The model version's name, for one that isn't managed.
    :return: The words.
    """
    if deployment["servingMode"] == "managed":
        return f"{deployment['managedModel']}, managed"
    where = {"dedicated": "dedicated on", "byoc": "on your cluster"}
    place = f"{where[deployment['servingMode']]} {deployment['compute']}"
    if deployment.get("servedBy") == "clusterLlm":
        place = f"{place} (provider account)"
    return f"{version}, {place}"


def settings_lines(settings: dict) -> Lines:
    """What ``arena agent settings`` shows.

    :param settings: Arena's ``AgentSettingsView``.
    :return: The lines.
    """
    limit, cap = settings["rateLimitRpm"], settings["spendCapUsdMonth"]
    types, idle = settings["piiEntityTypes"], settings["sessionIdleMinutes"]
    redaction = "off"
    if settings["piiRedaction"]:
        redaction = "on, all types" if types is None else f"on: {', '.join(types)}"
    return [
        ("Rate limit", "none" if limit is None else f"{limit:,} calls per minute"),
        ("Spend cap", "none" if cap is None else f"{money(cap)} per month"),
        ("Saves traces", "yes" if settings["recordTraces"] else "no"),
        ("PII redaction", redaction),
        ("Harness", settings["harness"]),
        ("Session idle", "default" if idle is None else f"{idle:,} minutes"),
    ]


def calls_text(calls: int | None) -> str:
    """Calls as the UI shows them: a count, or that they aren't counted, never 0.

    :param calls: The calls, or ``None`` when Arena hasn't counted them.
    :return: The words.
    """
    return "not counted yet" if calls is None else count(calls)


def tiles_lines(tiles: dict) -> Lines:
    """The summary's tiles, one line each.

    :param tiles: The summary's ``tiles``.
    :return: The lines.
    """
    agents = tiles["agents"]
    states = ", ".join(
        f"{number} {state}"
        for state, number in agents.items()
        if state not in ("total", "training", "queued") and number
    )
    training = str(agents["training"])
    if queued := agents.get("queued"):
        training += f", {queued} queued"
    balance = tiles["credits"]
    credit = filter(None, (money(balance["balanceUsd"]), credit_state(balance)))
    rows: Lines = [
        ("Agents", f"{agents['total']} ({states})" if states else agents["total"]),
        ("Training", training),
        ("Calls today", calls_text(tiles["callsToday"])),
        ("Spend this month", money(tiles["spendThisMonthUsd"])),
    ]
    if not balance["invoiced"]:
        rows.append(("Credits", ", ".join(credit)))
        rows.extend(credit_notices(balance))
    rows.append(("Runway", runway_text(balance)))
    return rows


def runway_text(balance: dict) -> str:
    """The credits' runway as the UI words it: days, or why there are none.

    :param balance: The summary's ``tiles.credits``.
    :return: The words.
    """
    if balance["invoiced"]:
        return "invoiced (not paid from credits)"
    if balance["runwayDays"] is None:
        return "no credit spend in the last 7 days"
    return f"{one_decimal(balance['runwayDays'])} days"


def summary_status(row: dict) -> str:
    """An agent's state in the summary, and whether callers reach it.

    :param row: A row of the summary's ``agents``.
    :return: The words.
    """
    if (row["deployment"] or {}).get("creditHoldMessage"):
        return "Waiting for credit"
    if (row["deployment"] or {}).get("unreachableReason"):
        return f"{status(row['status'])}, not reachable"
    if row["status"] == "draft" and row["trainingRunsInProgress"] > 0:
        return "Training"
    return status(row["status"])


def calls_last_7_days(row: dict) -> str:
    """An agent's calls over the last 7 days.

    :param row: A row of the summary's ``agents``.
    :return: The total, or that they aren't counted.
    """
    days = row["callsLast7Days"]
    return calls_text(None if days is None else sum(days))


SUMMARY_COLUMNS: Columns = {
    "Name": lambda row: row["name"],
    "Status": summary_status,
    "Calls today": lambda row: calls_text(row["callsToday"]),
    "Calls 7 days": calls_last_7_days,
    "Spend this month": lambda row: money(row["spendThisMonthUsd"]),
    "Last active": lambda row: moment(row["lastActiveAt"]),
}


def attention_overflow(attention: dict) -> str:
    """Older servers flag overflow without giving a total."""
    if (total := attention.get("total")) is None:
        return "More items need attention than shown."
    return f"and {total - len(attention['items'])} more"


def attention_text(item: dict) -> str:
    """Why this agent needs attention, including any serving deadline."""
    kind = item["kind"]
    if kind == "creditWaiting":
        return item.get("creditHoldMessage") or CREDIT_HOLD
    if kind == "creditGrace" and (deadline := item.get("servingStopsAt")):
        charge = item.get("graceCharge", GRACE_CHARGE)
        return f"out of credit, serving stops at {moment(deadline)}. {charge}"
    return ATTENTION.get(kind, kind)


ATTENTION_COLUMNS: Columns = {
    "Agent": lambda item: item["agentName"],
    "What": attention_text,
    "Since": lambda item: moment(item["since"]),
}


def managed_usage_lines(usage: dict) -> Lines:
    """What ``arena agent managed-usage`` shows.

    :param usage: Arena's ``ManagedUsageView``.
    :return: The lines.
    """
    return [
        ("Window", window(usage["from"], usage["to"])),
        ("Calls", count(usage["calls"])),
        ("Tokens in", count(usage["inputTokens"])),
        ("Tokens out", count(usage["outputTokens"])),
        ("Spend", money(usage["spendUsd"])),
    ]


def metrics_lines(view: dict) -> Lines:
    """The window's figures of ``arena agent metrics``.

    :param view: Arena's ``AgentMetricsView``.
    :return: The lines.
    """
    totals = view["totals"]
    ttft = first_token(totals["p50TtftMs"], totals["p95TtftMs"])
    silent = [d["deploymentId"] for d in view["deployments"] if not d["reporting"]]
    return [
        ("Window", window(view["from"], view["to"])),
        ("Requests", count(totals["requests"])),
        ("Errors", count(totals["errors"])),
        ("Time to first token", ttft),
        ("Tokens in", count(totals["inputTokens"])),
        ("Tokens out", count(totals["outputTokens"])),
        ("Mean response tokens", whole(totals["responseTokens"])),
        # Unlike ``managed-usage``, all of the agent's work.
        ("Spend today (serving, training, evals)", money(view["spend"]["todayUsd"])),
        (
            "Spend this month (serving, training, evals)",
            money(view["spend"]["thisMonthUsd"]),
        ),
        ("Not reporting", ", ".join(silent)),
    ]


BUCKET_COLUMNS: Columns = {
    "Start": lambda bucket: moment(bucket["start"]),
    "Requests": lambda bucket: count(bucket["requests"]),
    "Errors": lambda bucket: count(bucket["errors"]),
    "TTFT p50 ms": lambda bucket: whole(bucket["p50TtftMs"]),
    "TTFT p95 ms": lambda bucket: whole(bucket["p95TtftMs"]),
    "Tokens in": lambda bucket: count(bucket["inputTokens"]),
    "Tokens out": lambda bucket: count(bucket["outputTokens"]),
    "Mean response tokens": lambda bucket: whole(bucket["responseTokens"]),
}
TRACE_COLUMNS: Columns = {
    "ID": lambda session: session["id"],
    "Last turn": lambda session: moment(session["last_turn_at"]),
    "Turns": lambda session: count(session["turns"]),
    "State": lambda session: status(session["state"]),
    # An older arena-service on a customer cluster sends none.
    "First message": lambda session: " ".join(
        (session.get("first_message") or "").split()
    )[:80],
}


def message_text(message: object) -> str:
    """A chat message as ``ROLE: TEXT``, then a line for each tool call.

    :param message: An OpenAI chat message; traces keep whatever shape the caller sent.
    :return: Its text.
    """
    if not isinstance(message, dict):
        return f"unknown: {message}" if isinstance(message, str) else "[unknown]"
    return f"{message.get('role') or 'unknown'}: {message_body(message)}".rstrip()


def message_body(message: dict) -> str:
    """A chat message's text, then a line for each tool call.

    :param message: An OpenAI chat message.
    :return: Its text, without its role.
    """
    parts = map(part_text, listed(message.get("content")))
    calls = map(call_text, listed(message.get("tool_calls")))
    return "\n".join(filter(None, [*parts, *calls]))


def listed(value: object) -> list:
    """A message's field that should hold a list, as one.

    :param value: The field, in whatever shape the caller sent.
    :return: The list; one item for a bare value, none for an empty one.
    """
    if isinstance(value, list):
        return value
    return [value] if value else []


def part_text(part: object) -> str:
    """One part of a message's content; traces keep whatever shape the caller sent.

    :param part: An OpenAI content part, or bare text.
    :return: Its text, or ``[TYPE]`` for a part that isn't text.
    """
    if isinstance(part, str):
        return part
    if not isinstance(part, dict):
        return "[unknown]"
    if part.get("type") == "text":
        return cell(part.get("text"))
    return f"[{part.get('type') or 'unknown'}]"


def call_text(call: object) -> str:
    """A tool call as ``NAME(ARGUMENTS)``; traces keep whatever shape the caller sent.

    :param call: An OpenAI tool call: a function's, or a custom tool's.
    :return: Its text.
    """
    custom = isinstance(call, dict) and call.get("type") == "custom"
    kind, given = ("custom", "input") if custom else ("function", "arguments")
    tool = call.get(kind) if isinstance(call, dict) else None
    if not isinstance(tool, dict):
        return "[unknown]"
    return f"{tool.get('name') or 'unknown'}({cell(tool.get(given))})"
