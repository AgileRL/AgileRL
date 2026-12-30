# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""Decisions a command makes before acting: whether to confirm, where work runs, and what a request body holds."""

from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from typing import Any, TypedDict

import click

from agilerl.exceptions import ArenaConfigError

HOSTED = "hosted"
# Whole hours, RFC 3339, by when each conversation started: [from, to).
TraceWindow = TypedDict("TraceWindow", {"from": str, "to": str})


def must_confirm(yes: bool, interactive: bool, question: str) -> bool:
    """Whether a command that spends money or can't be undone asks first.

    :param yes: ``--yes`` was given.
    :param interactive: There is a terminal to ask on.
    :param question: What it would ask; the error repeats it, so an agent can ask its user.
    :return: ``True`` to ask.
    :raises ArenaConfigError: With neither ``--yes`` nor a terminal.
    """
    if yes:
        return False
    if interactive:
        return True
    msg = f"No interactive terminal. Rerun with --yes to confirm:\n{question}"
    raise ArenaConfigError(msg)


def target_choices(compute: list[dict[str, Any]], workload: str) -> list[str]:
    """The names of the online compute that runs *workload*, ``hosted`` first; compute of any other status is not offered.

    :param compute: Arena's compute.
    :param workload: ``deploy`` or ``training``.
    :return: The names.
    """
    names = [
        c["name"]
        for c in compute
        if workload in c["workloads"] and c["availability"]["status"] == "online"
    ]
    return sorted(names, key=lambda name: name != HOSTED)


def default_target_choice(
    compute: list[dict[str, Any]], choices: list[str]
) -> str | None:
    """The online choice Arena marks ``trainingDefault``, or ``None``.

    :param compute: Arena's compute.
    :param choices: The offered choices from :func:`target_choices`.
    :return: The marked choice, or ``None``.
    """
    return next(
        (
            entry["name"]
            for entry in compute
            if entry.get("trainingDefault") and entry["name"] in choices
        ),
        None,
    )


def pick_target(
    flag: str | None, compute: list[dict[str, Any]], workload: str, interactive: bool
) -> str | None:
    """The compute a command runs on, or ``None`` when the caller must ask.

    :param flag: ``--compute``; used unchecked, since the server validates it.
    :param compute: Arena's compute.
    :param workload: ``deploy`` or ``training``.
    :param interactive: There is a terminal to ask on.
    :return: The compute's name, or ``None`` to ask among :func:`target_choices`.
    :raises ArenaConfigError: When nothing runs *workload*, or a cluster could
        be meant and there is no terminal.
    """
    if flag:
        return flag
    choices = target_choices(compute, workload)
    if not choices:
        msg = f"No available compute target supports {workload} workloads."
        raise ArenaConfigError(msg)
    if choices == [HOSTED]:
        return HOSTED
    if interactive:
        return None
    msg = f"Specify --compute with one of: {', '.join(choices)}."
    raise ArenaConfigError(msg)


def is_ulid(value: str) -> bool:
    """Whether *value* is a ULID, the form of every Arena id.

    :param value: A name or an id.
    :return: ``True`` for 26 Crockford base-32 characters whose first is 0 to 7 (a 128-bit value).
    """
    return (
        re.fullmatch(r"[0-7][0-9A-HJKMNP-TV-Z]{25}", value, re.IGNORECASE) is not None
    )


def usage_period(
    start: datetime | None, end: datetime | None, now: datetime
) -> dict[str, str]:
    """``arena usage``'s ``from`` and ``to``, this month in UTC when not given.

    :param start: ``--from``, read as UTC.
    :param end: ``--to``, read as UTC.
    :param now: The current time, in UTC.
    :return: Both as RFC 3339 times.
    """
    month = now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    next_month = (month + timedelta(days=32)).replace(day=1)
    return {"from": rfc3339(start or month), "to": rfc3339(end or next_month)}


def rfc3339(moment: datetime) -> str:
    """*moment*, a naive time read as UTC, as an RFC 3339 time ending in ``Z``.

    :param moment: A naive time, such as a ``click.DateTime`` value.
    :return: The RFC 3339 text.
    """
    return moment.replace(tzinfo=timezone.utc).isoformat().replace("+00:00", "Z")


def given(**fields: Any) -> dict[str, Any]:
    """*fields* without the ones left out (``None``), for a body whose missing fields keep Arena's values.

    :param fields: The body's fields.
    :return: The fields that are set.
    """
    return {key: value for key, value in fields.items() if value is not None}


def trace_window(start: datetime | None, end: datetime | None) -> TraceWindow | None:
    """A time range of a traces dataset for a run, eval or copy, by the hour each conversation started.

    :param start: ``--from``, read as UTC.
    :param end: The range's end flag, read as UTC.
    :return: ``{"from", "to"}`` as RFC 3339 times, or ``None`` with neither given.
    :raises click.UsageError: Only one end of the range was given.
    """
    if start is None and end is None:
        return None
    if start is None or end is None:
        msg = "Specify both the start and end of the time range, or neither."
        raise click.UsageError(msg)
    return {"from": rfc3339(start), "to": rfc3339(end)}


def dataset_in_range(
    dataset: str | dict[str, Any] | None, window: TraceWindow
) -> dict[str, Any]:
    """A training manifest's ``dataset`` on ``--from`` and ``--to``, which replace its own time range.

    :param dataset: The manifest's ``dataset``: a name or id, an object, or ``None``.
    :param window: The flags' range.
    :return: The object form, keeping its other filters.
    :raises click.UsageError: The manifest names no dataset.
    """
    if dataset is None:
        msg = "--from and --to require a dataset."
        raise click.UsageError(msg)
    named = {"name": dataset} if isinstance(dataset, str) else dataset
    kept = {key: value for key, value in named.items() if key != "last"}
    return {**kept, **window}


def live_keys(rows: list[dict], now: datetime) -> list[dict]:
    """The keys that are neither revoked nor expired, so a rotated key's label names only its live one.

    :param rows: Key rows, each with ``revokedAt`` and ``expiresAt``.
    :param now: The time to judge expiry by.
    :return: The live rows.
    """
    return [
        row
        for row in rows
        if row["revokedAt"] is None
        and (
            row["expiresAt"] is None
            # Python 3.10's fromisoformat doesn't read a trailing Z.
            or datetime.fromisoformat(row["expiresAt"].replace("Z", "+00:00")) > now
        )
    ]


def find_row(
    ref: str,
    rows: list[dict],
    name_key: str,
    noun: str,
    alias_key: str | None = None,
    list_command: str | None = None,
) -> dict:
    """The row whose id, else whose one ``name_key`` field, else whose one ``alias_key`` field, is ``ref``.

    :param ref: A name or an id.
    :param rows: Rows from a list route.
    :param name_key: The field that holds a row's name.
    :param noun: What a row is, for the error.
    :param alias_key: A second field that names a row, when no row has the name.
    :param list_command: The command that lists the rows, for the error.
    :return: The matching row.
    :raises ArenaConfigError: No row matches, or several rows share the name.
    """
    for row in rows:
        if row["id"] == ref:
            return row
    named = [row for row in rows if row.get(name_key) == ref]
    if not named and alias_key is not None:
        named = [row for row in rows if row.get(alias_key) == ref]
    if not named:
        msg = f"No {noun} found with ID or name {ref!r}."
        if list_command is not None:
            msg += f" Run '{list_command}' to list them."
        raise ArenaConfigError(msg)
    if len(named) > 1:
        ids = ", ".join(row["id"] for row in named)
        msg = f"Multiple {noun}s match {ref!r}; specify an ID: {ids}."
        raise ArenaConfigError(msg)
    return named[0]


# The agent manifest's settings, by block and field, and the settings route's field for each.
MANIFEST_SETTINGS = {
    ("limits", "spend_cap_usd_month"): "spendCapUsdMonth",
    ("limits", "rate_limit_rpm"): "rateLimitRpm",
    ("traces", "pii_redaction"): "piiRedaction",
    ("traces", "pii_entity_types"): "piiEntityTypes",
    ("traces", "session_idle_minutes"): "sessionIdleMinutes",
    ("traces", "record"): "recordTraces",
}
MANIFEST_SETTING_NAMES = ", ".join(
    f"{block}.{field}" for block, field in MANIFEST_SETTINGS
)


def parse_pii_entity_types(values: tuple[str, ...]) -> list[str]:
    """Split repeated or comma-separated ``--pii-entity-type`` values.

    :param values: Raw option values from Click.
    :return: Non-empty stripped entity type names.
    :raises click.UsageError: When no non-empty type name is given.
    """
    parsed = [item.strip() for raw in values for item in raw.split(",") if item.strip()]
    if not parsed:
        msg = "Specify at least one entity type with --pii-entity-type, or pass --all-pii-entity-types."
        raise click.UsageError(msg)
    return parsed


def _add_clearable(
    body: dict[str, Any],
    field: str,
    value: object,
    clear: bool,
    flag: str,
    clear_flag: str,
) -> None:
    """Set ``body[field]`` from a value option paired with a clearing flag."""
    if value is not None and clear:
        msg = f"Pass {flag} or {clear_flag}, not both."
        raise click.UsageError(msg)
    if value is not None or clear:
        body[field] = value


def settings_patch(
    spend_cap: float | None,
    no_spend_cap: bool,
    rate_limit: int | None,
    no_rate_limit: bool,
    pii_redaction: bool | None,
    harness: str | None = None,
    no_harness: bool = False,
    session_idle_minutes: int | None = None,
    default_session_idle: bool = False,
    record_traces: bool | None = None,
    pii_entity_types: tuple[str, ...] = (),
    all_pii_entity_types: bool = False,
) -> dict[str, Any] | None:
    """``arena agent settings``'s PATCH body, or ``None`` when no flag asks for a change.

    :param spend_cap: ``--spend-cap``, USD per month.
    :param no_spend_cap: ``--no-spend-cap``.
    :param rate_limit: ``--rate-limit``, requests per minute.
    :param no_rate_limit: ``--no-rate-limit``.
    :param pii_redaction: ``--pii-redaction`` (True), ``--no-pii-redaction`` (False), or neither.
    :param harness: ``--harness``, the harness that labels the served agent's traffic and traces.
    :param no_harness: ``--no-harness``.
    :param session_idle_minutes: ``--session-idle-minutes``, the trace session idle timeout.
    :param default_session_idle: ``--default-session-idle``.
    :param record_traces: ``--record-traces`` (True), ``--no-record-traces`` (False), or neither.
    :param pii_entity_types: ``--pii-entity-type`` values (repeatable or comma-separated).
    :param all_pii_entity_types: ``--all-pii-entity-types`` (sends ``null`` for all types).
    :return: The body, or ``None``.
    :raises click.UsageError: For a value and its clearing flag together.
    """
    body: dict[str, Any] = {}
    _add_clearable(
        body,
        "spendCapUsdMonth",
        spend_cap,
        no_spend_cap,
        "--spend-cap",
        "--no-spend-cap",
    )
    _add_clearable(
        body,
        "rateLimitRpm",
        rate_limit,
        no_rate_limit,
        "--rate-limit",
        "--no-rate-limit",
    )
    _add_clearable(body, "harness", harness, no_harness, "--harness", "--no-harness")
    _add_clearable(
        body,
        "sessionIdleMinutes",
        session_idle_minutes,
        default_session_idle,
        "--session-idle-minutes",
        "--default-session-idle",
    )
    if pii_entity_types and all_pii_entity_types:
        msg = "Pass --pii-entity-type or --all-pii-entity-types, not both."
        raise click.UsageError(msg)
    if all_pii_entity_types:
        body["piiEntityTypes"] = None
    elif pii_entity_types:
        body["piiEntityTypes"] = parse_pii_entity_types(pii_entity_types)
    if pii_redaction is not None:
        body["piiRedaction"] = pii_redaction
    if record_traces is not None:
        body["recordTraces"] = record_traces
    return body or None


def settings_patch_from_cli(options: dict[str, object]) -> dict[str, Any] | None:
    """Build ``arena agent settings``'s PATCH body from Click keyword options.

    :param options: Keyword arguments passed by Click to ``agent_settings``.
    :return: The PATCH body, or ``None`` when no flag asks for a change.
    """
    spend_cap = options["spend_cap"]
    rate_limit = options["rate_limit"]
    pii_redaction = options["pii_redaction"]
    harness = options["harness"]
    session_idle = options["session_idle_minutes"]
    record_traces = options["record_traces"]
    raw_types = options["pii_entity_types"]
    return settings_patch(
        spend_cap if isinstance(spend_cap, (int, float)) else None,
        bool(options["no_spend_cap"]),
        rate_limit if isinstance(rate_limit, int) else None,
        bool(options["no_rate_limit"]),
        pii_redaction if isinstance(pii_redaction, bool) else None,
        harness=harness if isinstance(harness, str) else None,
        no_harness=bool(options["no_harness"]),
        session_idle_minutes=session_idle if isinstance(session_idle, int) else None,
        default_session_idle=bool(options["default_session_idle"]),
        record_traces=record_traces if isinstance(record_traces, bool) else None,
        pii_entity_types=tuple(str(t) for t in raw_types)
        if isinstance(raw_types, tuple)
        else (),
        all_pii_entity_types=bool(options["all_pii_entity_types"]),
    )


def manifest_settings(manifest: dict[str, Any], command: str) -> dict[str, Any]:
    """The settings PATCH body from an agent manifest's ``limits`` and ``traces``.

    :param manifest: The parsed agent manifest.
    :param command: The command reading it, which its messages name: ``settings`` or ``create``.
    :return: The body.
    :raises click.UsageError: For a field the settings route can't change, or no setting at all.
    """
    body: dict[str, Any] = {}
    for key, value in manifest.items():
        if key in ("name", "slug"):
            msg = f"{key} cannot be changed by {command}; use 'arena agent rename'."
            raise click.UsageError(msg)
        if key == "model":
            msg = f"model cannot be changed by {command}; change model, prompt, and harness via deploy or rollback."
            raise click.UsageError(msg)
        if key not in {block for block, _ in MANIFEST_SETTINGS}:
            msg = f"{key} cannot be changed by {command}; supported fields: {MANIFEST_SETTING_NAMES}."
            raise click.UsageError(msg)
        if not isinstance(value, dict):
            msg = f"{key} must be a mapping of fields."
            raise click.UsageError(msg)
        for field, field_value in value.items():
            route_field = MANIFEST_SETTINGS.get((key, field))
            if route_field is None:
                msg = f"{key}.{field} cannot be set by {command}; supported fields: {MANIFEST_SETTING_NAMES}."
                raise click.UsageError(msg)
            body[route_field] = field_value
    if not body:
        msg = f"Manifest does not set any supported fields ({MANIFEST_SETTING_NAMES})."
        raise click.UsageError(msg)
    return body


# Where to set each model field create refuses.
MODEL_FIELDS_SET_ELSEWHERE = {
    "context_length": "set on a GPU deployment with 'arena agent deploy --max-context-length', or per training run via context_length in the training manifest",
    "prompt": "save with 'arena agent prompts create' and reference it in the training manifest's prompt field",
    "harness": "specify per training run with 'arena agent train --harness NAME'",
    "harness_config": "specify per training run with 'arena agent train --harness-config NAME[:vN]'",
}


def serving_fields(serving: object, checkpoint: bool) -> dict[str, Any]:
    """The create route's deployment fields for a manifest's ``serving`` block.

    Compute on a cluster is ``byoc``; the command looks up its ``clusterId`` by name.

    :param serving: The block. Left out, an agent on a model only trains, and one on a checkpoint gets Arena's default.
    :param checkpoint: The agent starts from a checkpoint (``--version``).
    :return: The fields.
    :raises click.UsageError: For serving create can't start.
    """
    if serving is None:
        return {} if checkpoint else {"deploymentType": "none"}
    if not isinstance(serving, dict):
        msg = "serving must be a mapping of fields."
        raise click.UsageError(msg)
    gpu_fields = {"mode", "resource_class", "gpu_type"}
    unknown = sorted(set(serving) - gpu_fields - {"compute", "cluster_llm"})
    if unknown:
        msg = f"serving.{unknown[0]} cannot be set by create; serving accepts compute, mode, resource_class, gpu_type, and cluster_llm."
        raise click.UsageError(msg)
    on_hosted = serving.get("compute") in (None, HOSTED)
    cluster_llm = serving.get("cluster_llm", False)
    if not isinstance(cluster_llm, bool):
        msg = "serving.cluster_llm must be true or false."
        raise click.UsageError(msg)
    if cluster_llm:
        if on_hosted or gpu_fields & set(serving):
            msg = "serving.cluster_llm requires compute (set to one of your cluster names) and cannot be combined with mode, resource_class, or gpu_type."
            raise click.UsageError(msg)
        return {"deploymentType": "byoc", "clusterLlm": True}
    mode = serving.get("mode")
    if mode == "managed":
        if not on_hosted or "resource_class" in serving or "gpu_type" in serving:
            msg = "serving mode managed runs on hosted and cannot be combined with resource_class or gpu_type."
            raise click.UsageError(msg)
        return {"deploymentType": "managed"}
    if mode is None and not on_hosted:
        mode = "dedicated"
    if mode != "dedicated":
        msg = "serving.mode must be managed or dedicated on hosted, and dedicated or omitted on a cluster."
        raise click.UsageError(msg)
    return given(
        deploymentType="dedicated" if on_hosted else "byoc",
        resourceClassName=serving.get("resource_class"),
        gpuType=serving.get("gpu_type"),
    )


def manifest_create(
    manifest: dict[str, Any], model_version: str | None = None
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """``arena agent create -f``'s create body and settings body, from an agent manifest.

    :param manifest: The parsed agent manifest.
    :param model_version: ``--version``: a checkpoint version the agent starts from, in place of a model.
    :return: The create body, and the settings body or ``None`` when the manifest sets none.
    :raises click.UsageError: For a field no route takes, or more than one model. With none, Arena's default model.
    """
    settings = {key: manifest[key] for key in ("limits", "traces") if key in manifest}
    rest = {key: value for key, value in manifest.items() if key not in settings}
    model = rest.pop("model", {})
    if not isinstance(model, dict):
        msg = "model must be a mapping of fields."
        raise click.UsageError(msg)
    for field in model:
        if field == "base":
            continue
        where = MODEL_FIELDS_SET_ELSEWHERE.get(field, "this field is not supported")
        msg = f"model.{field} cannot be set by create; {where}."
        raise click.UsageError(msg)
    serving_block = rest.pop("serving", None)
    models = [
        name
        for name, value in (
            ("model.base", model.get("base")),
            ("managedModel", rest.get("managedModel")),
            ("--version", model_version),
        )
        if value is not None
    ]
    if len(models) > 1:
        msg = f"Specify only one of: {', '.join(models)}."
        raise click.UsageError(msg)
    # No model and no serving block: no deploymentType, so Arena serves its default model managed or says why not.
    serving = (
        {}
        if not models and serving_block is None
        else serving_fields(serving_block, model_version is not None)
    )
    unknown = sorted(set(rest) - {"name", "slug", "description", "managedModel"})
    if unknown:
        msg = f"{', '.join(unknown)} cannot be set by create."
        raise click.UsageError(msg)
    body = given(
        name=rest.get("name"),
        slug=rest.get("slug"),
        description=rest.get("description"),
        baseModel=model.get("base"),
        managedModel=rest.get("managedModel"),
        modelVersionId=model_version,
        **serving,
    )
    return body, manifest_settings(settings, "create") if settings else None


def rename_body(name: str, slug: str | None) -> dict[str, str]:
    """``arena agent rename``'s body.

    :param name: The new name.
    :param slug: ``--slug``.
    :return: The body.
    """
    return given(name=name, slug=slug)


def name_description_patch(name: str | None, description: str | None) -> dict[str, str]:
    """A rename-or-describe body, as ``datasets update`` and ``environments update`` send it.

    :param name: ``--name``.
    :param description: ``--description``; a blank one clears it.
    :return: The body.
    :raises click.UsageError: For no flag.
    """
    body = given(name=name, description=description)
    if not body:
        msg = "Pass --name or --description."
        raise click.UsageError(msg)
    return body
