# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""The lines and rows the account, compute and base-model commands print, from Arena's replies."""

from __future__ import annotations

from datetime import date, timedelta

from agilerl.formatting import (
    context_length,
    day_range,
    hourly,
    model_size,
    moment,
    money,
    parse_time,
    per_mtok,
    yes,
)
from agilerl.output import Columns, Lines

GRACE_CHARGE = "Usage until then is still charged."
PLANS = {"Enterprise": "Enterprise", "Payg": "Pay as you go"}
BILLING = {
    "payg": "pay as you go",
    "invoice": "invoice",
    "aws": "AWS Marketplace",
    "gcp": "Google Cloud Marketplace",
    "snowflake": "Snowflake Marketplace",
    "azure": "Azure Marketplace",
}
# A model's uses in the order they are listed, as they are shown.
USES = {
    "managed": "managed",
    "train": "train",
    "dedicated": "dedicated",
    "byoc": "own cluster",
}


def subscription_advice(billing: dict) -> str:
    """How a marketplace subscription affects credit usage.

    :param billing: The balance or the summary's credits tile.
    :return: The advice, empty for other buyers and older summaries.
    """
    if pending := billing.get("pendingSubscription"):
        return pending["message"]
    mode = billing.get("billingMode")
    if not billing.get("subscriptionSuspended") or mode in (None, "invoice", "payg"):
        return ""
    return (
        f"Your {BILLING.get(mode, 'marketplace')} subscription is suspended. "
        "Restore the subscription to keep your agents running."
    )


def credit_advice(billing: dict, advice: str = "") -> str:
    """Show charging advice only while the server reports a serving deadline."""
    if billing.get("creditState") == "grace" and billing.get("servingStopsAt"):
        charge = billing.get("graceCharge", GRACE_CHARGE)
        return f"{charge} {advice}".rstrip()
    return advice


def credit_notices(billing: dict) -> Lines:
    """Signup, subscription and grace notices for the balance and summary.

    :param billing: The balance or the summary's credits tile.
    :return: Notices that apply to the current billing state.
    """
    signup = (billing.get("signupCredit") or {}).get("message", "")
    advice = subscription_advice(billing)
    if billing.get("pendingSubscription") and advice in signup:
        advice = ""
    elif billing.get("billingMode") not in (None, "payg"):
        # Older marketplace notices can offer paid credit.
        signup = ""
    lines: Lines = []
    if signup:
        lines.append(("Signup credit", signup))
    if message := credit_advice(billing, advice):
        lines.append(("Subscription" if advice else "Grace period", message))
    return lines


def credits_lines(billing: dict) -> Lines:
    """What ``arena credits`` shows.

    :param billing: Arena's ``BillingView``.
    :return: The lines.
    """
    mode = billing["billingMode"]
    name, email = billing["billedToName"], billing["billedToEmail"]
    billed_to = " ".join(filter(None, (name, f"<{email}>" if email else None)))
    billing_line = (
        "Billing",
        BILLING.get(mode, mode) + (f"; invoices to {billed_to}" if billed_to else ""),
    )
    if mode != "payg":
        notices = credit_notices(billing)
        if mode == "invoice" or not notices:
            return [billing_line]
        return [
            ("Balance", money(billing["balanceUsd"])),
            billing_line,
            ("State", credit_state(billing)),
            *notices,
        ]
    top_up = billing["autoTopUp"]
    if top_up["enabled"]:
        auto = f"{money(top_up['amountUsd'])} when the balance falls below {money(top_up['thresholdUsd'])}"
    else:
        reason = top_up["disabledReason"]
        auto = f"off ({reason})" if reason else "off"
    return [
        ("Balance", money(billing["balanceUsd"])),
        billing_line,
        ("Auto top-up", auto),
        ("State", credit_state(billing)),
        ("Grace period", credit_advice(billing)),
        ("Signup credit", (billing.get("signupCredit") or {}).get("message", "")),
    ]


def credit_state(billing: dict) -> str:
    """Why the balance can't pay for work, in words.

    :param billing: Arena's ``BillingView``.
    :return: Its text, or empty while the organization has credit.
    """
    if billing["creditState"] == "grace":
        since = moment(billing["outOfCreditSince"])
        state = f"out of credit since {since}"
        if stops_at := billing.get("servingStopsAt"):
            return f"{state}, serving stops at {moment(stops_at)}"
        return state
    if billing["neverFundedReason"] == "email_not_verified":
        return "no credit yet: verify your email"
    return {
        "ok": "",
        "exhausted": "out of credit",
        "never_funded": "no credit yet",
    }[billing["creditState"]]


def usage_rows(
    usage: list[dict], names: dict[str, str], period: dict[str, str], today: date
) -> list[tuple[str, str]]:
    """What ``arena usage`` shows: each agent's spend, then the total.

    :param usage: Arena's usage by agent.
    :param names: Agent names by id.
    :param period: The ``from`` and ``to`` asked for, as RFC 3339 times in UTC.
    :param today: Today, in UTC; later days have no usage yet.
    :return: The rows.
    """
    first = parse_time(period["from"]).date()
    # ``to`` is not included.
    end = parse_time(period["to"]) - timedelta(microseconds=1)
    last = max(first, min(end.date(), today))
    rows = [
        (
            names.get(row["agentId"], row["agentId"]) or "Not associated with an agent",
            money(row["amountUsd"]),
        )
        for row in usage
    ]
    total = sum(row["amountUsd"] for row in usage)
    return [*rows, (f"Total, {day_range(first, last)}", money(total))]


COMPUTE_COLUMNS: Columns = {
    "Name": lambda target: target["name"],
    "Status": lambda target: target["availability"]["status"],
    "Runs": lambda target: ", ".join(target["workloads"]),
    "Default for training": lambda target: yes(target["trainingDefault"]),
}


def class_capacity(cls: dict) -> str:
    """Whether a class has machines free now.

    :param cls: Arena's ``ClassView``.
    :return: ``free``, ``low``, ``none``, ``unknown``, or ``unavailable`` when its compute takes no work.
    """
    room = cls["capacity"]["room"]
    return room if cls["available"] or room == "none" else "unavailable"


# A training quote's price on Hosted adds the head node, which no class table's "$/h" does.
HOSTED_PRICE_NOTE = "Hosted $/h leaves out the head node; a training quote includes it."
CLASS_COLUMNS: Columns = {
    "Class": lambda cls: cls["shape"],
    "Hardware": lambda cls: cls["displayName"],
    "$/h": lambda cls: hourly(cls["pricePerHour"]),
    "Capacity": class_capacity,
}


def fit_note(row: dict) -> str:
    """Why a class doesn't fit a model, or what makes one that does stand out.

    :param row: One row of ``compute serving-fit``.
    :return: Its text.
    """
    if row["reason"]:
        return row["reason"]
    marks = {"cheapest": "cheapest", "smallest": "smallest for its GPU type"}
    return ", ".join(text for key, text in marks.items() if row.get(key))


SERVING_FIT_COLUMNS: Columns = {
    "Compute": lambda row: row["compute"],
    "Class": lambda row: row.get("class"),
    "Hardware": lambda row: row.get("hardware"),
    "Fits": lambda row: yes(row.get("fits")),
    "$/h": lambda row: hourly(row.get("pricePerHour")),
    "Capacity": lambda row: row.get("capacity"),
    "Note": fit_note,
}


def base_model_rows(compatible: list[dict], served: list[dict]) -> list[dict]:
    """Every base model an agent can use, highest score first, then by id; one with no score goes last.

    :param compatible: Arena's compatible models: base models and checkpoints, with their uses.
    :param served: The base models Arena serves per token, with their prices.
    :return: Each as a ``BaseModelView`` with its ``uses`` and ``artificialAnalysis``.
    """
    by_id = {model["hubId"]: model for model in served}
    rows = []
    for model in compatible:
        if model["modelVersion"] is not None:
            continue
        hub_id = model["baseModel"]
        unserved = {
            "servingModes": [use for use in model["uses"] if use != "train"],
            "dedicated": model["dedicated"],
            "default": model["default"],
            "hubId": hub_id,
            "displayName": model["displayName"],
            "provider": None,
            "contextTokens": model["contextTokens"],
            "parameters": model["parameters"],
            "inputUsdPerMtok": None,
            "outputUsdPerMtok": None,
            "tags": [],
        }
        rows.append(
            {
                **by_id.get(hub_id, unserved),
                "uses": model["uses"],
                "artificialAnalysis": model["artificialAnalysis"],
            }
        )
    return sorted(rows, key=lambda row: (-(score(row) or 0), row["hubId"].casefold()))


def score(model: dict) -> int | None:
    """A model's Artificial Analysis Progress Index.

    :param model: One of :func:`base_model_rows`.
    :return: The score, or ``None``.
    """
    analysis = model["artificialAnalysis"]
    return analysis and analysis["progressIndex"]


def model_name(model: dict) -> str:
    """A base model's id, marked when new agents start on it.

    :param model: One of :func:`base_model_rows`.
    :return: Its text.
    """
    return model["hubId"] + (" (default)" if model["default"] else "")


def dedicated_price(model: dict) -> str:
    """What a dedicated deploy of the model costs an hour.

    :param model: One of :func:`base_model_rows`.
    :return: Its text, or empty when it gets no class.
    """
    cls = (model["dedicated"] or {}).get("class")
    return hourly(cls["pricePerHour"]) if cls else ""


def dedicated_class(model: dict) -> str:
    """The class a dedicated deploy of the model gets, or why none.

    :param model: One of :func:`base_model_rows`.
    :return: Its text, or empty when it can't be dedicated.
    """
    dedicated = model["dedicated"]
    if dedicated is None:
        return ""
    cls = dedicated["class"]
    if cls is None:
        return dedicated["reason"]
    return f"{cls['shape']}, {cls['displayName']}, {money(cls['pricePerHour'])}/h"


MODEL_COLUMNS: Columns = {
    "Model": model_name,
    "Score": score,
    "Params": lambda model: model_size(model["parameters"]),
    "Context": lambda model: context_length(model["contextTokens"]),
    "Use": lambda model: ", ".join(
        shown for use, shown in USES.items() if use in model["uses"]
    ),
    "$/M in": lambda model: per_mtok(model["inputUsdPerMtok"]),
    "$/M out": lambda model: per_mtok(model["outputUsdPerMtok"]),
}


def base_model_lines(model: dict) -> Lines:
    """What ``arena base-models show`` shows.

    :param model: One of :func:`base_model_rows`.
    :return: The lines.
    """
    return [
        ("Name", model["displayName"]),
        ("Provider", model["provider"]),
        *((label, show(model)) for label, show in MODEL_COLUMNS.items()),
        ("Tags", ", ".join(model["tags"])),
        ("Dedicated", dedicated_class(model)),
    ]


def machine_text(machine: dict | None) -> str:
    """One machine of a cluster's class: its GPUs, or its CPUs when it has none.

    :param machine: Arena's ``ClusterClassMachine``, or ``None`` when unknown.
    :return: Its text.
    """
    if machine is None:
        return ""
    if machine["numGpus"]:
        return f"{machine['numGpus']}\u00d7 {machine['gpuType']}"
    return f"{machine['numCpus']} CPUs"


CLUSTER_CLASS_COLUMNS: Columns = {
    "Class": lambda cls: cls["name"],
    "Hardware": lambda cls: machine_text(cls["machine"]),
    "Nodes": lambda cls: cls["numNodes"],
    # A suggestion that leaves ``enabled`` out is one Arena would turn on.
    "Enabled": lambda cls: yes(cls.get("enabled") is not False),
}


def cluster_lines(cluster: dict, checks: list[dict]) -> Lines:
    """What ``arena clusters show`` shows.

    :param cluster: Arena's ``ClusterView``.
    :param checks: Its latest health checks.
    :return: The lines.
    """
    holds = " (stores your organization's data)" if cluster["orgStorage"] else ""
    operator = cluster["operator"]
    version, target = operator["version"], operator["targetVersion"]
    update = f" (update to {target} available)" if target not in (None, version) else ""
    return [
        ("Name", cluster["name"]),
        ("Status", cluster["status"]),
        ("Role", cluster["role"]),
        ("Cloud", cluster["provider"]),
        ("Error", cluster["lastError"]),
        ("Storage", cluster["storage"]["bucket"] + holds),
        ("Operator", version and version + update),
        ("Sandbox registry", cluster.get("sandboxRegistry")),
        *(
            (
                "Check",
                " ".join(filter(None, (f"{c['title']}: {c['message']}", c["fix"]))),
            )
            for c in checks
            if c["status"] != "ok"
        ),
        ("ID", cluster["id"]),
    ]
