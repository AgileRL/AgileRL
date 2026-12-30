# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""The ``arena`` command: the root options, sign-in, organizations and account commands."""

from __future__ import annotations

import json
import os
import socket
import sys
from contextlib import suppress
from dataclasses import replace
from datetime import datetime, timezone
from importlib.metadata import entry_points
from urllib.parse import urlsplit

import click
import yaml
from click.core import ParameterSource

from agilerl import console, error_console
from agilerl.auth import KEYCLOAK_URL_ENV, browser_sign_in, login_server
from agilerl.choices import HOSTED, find_row, given, usage_period
from agilerl.cli_agent import agent_group, base_model_option, served_model
from agilerl.cli_cluster import clusters_group
from agilerl.cli_common import (
    DATE_FORMATS,
    RootGroup,
    SectionedGroup,
    Settings,
    agent_names,
    agent_option,
    arena,
    chosen_agent,
    cluster_id_of,
    confirm,
    current_organization,
    live_key_id,
    served_schema,
    yes_option,
)
from agilerl.cli_status import print_status, welcome
from agilerl.cli_views import (
    CLASS_COLUMNS,
    COMPUTE_COLUMNS,
    HOSTED_PRICE_NOTE,
    MODEL_COLUMNS,
    PLANS,
    SERVING_FIT_COLUMNS,
    USES,
    base_model_lines,
    base_model_rows,
    credits_lines,
    dedicated_price,
    usage_rows,
)
from agilerl.client import (
    BASE_URL_ENV,
    DEFAULT_CONNECT_TIMEOUT_SECONDS,
    DEFAULT_TIMEOUT_SECONDS,
    segment,
)
from agilerl.client_version import __version__
from agilerl.config import BASE_URL, forget_key, save_agent, store_key, stored_key
from agilerl.exceptions import (
    ArenaAPIError,
    ArenaConfigError,
    ArenaError,
)
from agilerl.formatting import moment, yes
from agilerl.manifest_flags import field_options
from agilerl.output import (
    JSON_OUTPUT_META_KEY,
    OUTPUT_META_KEY,
    OUTPUTS,
    emit_done,
    emit_lines,
    emit_result,
    emit_rows,
    handle_error,
    json_output_enabled,
    print_rows,
    print_text,
)

ArenaError.enable_cli_mode()

# Installed packages add commands through this entry-point group.
CLI_PLUGIN_GROUP = "agilerl.cli"
SCHEMA_NAMES = ("agent", "training")
CLI_KEYS_PATH = "users/me/cli-keys"
STORAGE_PATH = "organizations/current/storage"
ROOT_SECTIONS = (
    ("Get started", ("login", "logout", "whoami", "org")),
    ("Agents", ("agent",)),
    ("Compute", ("compute", "clusters")),
    ("Reference", ("schema", "template", "base-models", "harnesses")),
    ("Account", ("secrets", "cli-keys", "credits", "usage")),
)


@click.group(
    cls=RootGroup,
    sections=ROOT_SECTIONS,
    invoke_without_command=True,
    context_settings={"help_option_names": ["-h", "--help"]},
)
@click.version_option(__version__, prog_name="agilerl")
@click.option(
    "--json",
    "as_json",
    is_flag=True,
    envvar="ARENA_JSON",
    help="Print results as JSON with all fields (shorthand for --output json).",
)
@click.option(
    "--output",
    type=click.Choice(OUTPUTS),
    default=None,
    envvar="ARENA_OUTPUT",
    help="Output format (default: table on a terminal, otherwise compact tab-separated).",
)
@click.option(
    "--api-key",
    default=None,
    help="CLI key to use. Falls back to ARENA_API_KEY, then the stored key.",
)
@click.option(
    "--base-url",
    default=None,
    help="Arena server URL. Falls back to ARENA_BASE_URL, then the stored key's server URL.",
)
@click.option(
    "--keycloak-url",
    default=None,
    help=f"Keycloak server URL for --base-url, used by 'arena login'. Falls back to {KEYCLOAK_URL_ENV}; optional for the default Arena server.",
)
@click.option(
    "--timeout",
    type=click.FloatRange(min=1),
    default=None,
    help=f"Timeout in seconds for connecting and waiting for a response (defaults: {DEFAULT_CONNECT_TIMEOUT_SECONDS}s connect, {DEFAULT_TIMEOUT_SECONDS}s response).",
)
@click.pass_context
def main(
    ctx: click.Context,
    as_json: bool,
    output: str | None,
    api_key: str | None,
    base_url: str | None,
    keycloak_url: str | None,
    timeout: float | None,
) -> None:
    """Arena CLI: serve, train, and evaluate agents from the command line. Run without a subcommand to show current status and next steps."""
    json_flag, output_flag = (
        ctx.get_parameter_source(name) is ParameterSource.COMMANDLINE
        for name in ("as_json", "output")
    )
    if json_flag and output_flag and output != "json":
        msg = f"--json and --output {output} specify conflicting output formats; pass only one."
        raise click.UsageError(msg)
    # A flag beats either environment variable, and ARENA_JSON beats ARENA_OUTPUT.
    ctx.meta[JSON_OUTPUT_META_KEY] = output == "json" or (as_json and not output_flag)
    ctx.meta[OUTPUT_META_KEY] = output
    ctx.obj = Settings(api_key, base_url, keycloak_url, timeout)
    bare = ctx.invoked_subcommand is None
    # Login shows the welcome itself, once signed in. Before another command it
    # makes no request, so it can't fail that command.
    shown = ctx.invoked_subcommand != "login" and welcome(
        ctx.obj, logged_in_now=False, online=bare
    )
    if bare and not shown:
        print_status(ctx.obj, welcome=False)


@main.command()
@click.option(
    "--timeout",
    "wait",
    type=click.IntRange(1),
    default=300,
    show_default=True,
    help="Seconds to wait for the browser sign-in.",
)
@click.option(
    "--label",
    default=None,
    help="Label for the new CLI key (default: this machine's hostname).",
)
@click.option(
    "--yes",
    "-y",
    is_flag=True,
    help="Create a new CLI key without prompting if one is already stored.",
)
@click.pass_obj
def login(settings: Settings, wait: int, label: str | None, yes: bool) -> None:
    """Sign in through the browser and store a new CLI key. Uses --base-url, then ARENA_BASE_URL, then the default Arena server."""
    existing = stored_key()
    if (
        existing
        and not yes
        and not click.confirm(
            f"A CLI key ({existing.get('label') or existing['id']}) is already stored. "
            "Create another key? The existing key remains valid; revoke it with "
            "'arena cli-keys revoke'.",
            default=True,
        )
    ):
        return
    try:
        base_url = login_server(
            settings.base_url or os.environ.get(BASE_URL_ENV) or BASE_URL
        )
    except ArenaConfigError as exc:
        handle_error(exc)
    login_settings = replace(settings, base_url=base_url)
    with (
        arena(login_settings) as client,
        browser_sign_in(base_url, settings.keycloak_url, wait) as token,
    ):
        key = client.request(
            "POST",
            "users/me/cli-keys",
            json={"label": label or socket.gethostname()},
            bearer=token,
        )
        store_key(key, client.base_url)
    console.print(f"Signed in. CLI key {key['publicId']} is stored in ~/.arena.")
    welcome(settings, logged_in_now=True, online=True)


@main.command()
@click.pass_obj
def logout(settings: Settings) -> None:
    """Revoke the stored CLI key on the server that issued it and remove it locally."""
    key = stored_key()
    if not key:
        emit_done("No CLI key is stored.", signedOut=False)
        return
    # Only the stored key, at the server that issued it, can revoke itself.
    own = Settings(key["token"], key["base_url"], None, settings.timeout)
    with arena(own) as client:
        try:
            client.request("DELETE", f"users/me/cli-keys/{segment(key['id'])}")
        except ArenaAPIError as exc:
            # 401 or 404: Arena holds no live key with this id; 403: its org is archived.
            if exc.status_code not in (401, 403, 404):
                raise
    forget_key()
    save_agent(None)
    emit_done("Signed out.", signedOut=True)


@main.command()
@click.pass_obj
def whoami(settings: Settings) -> None:
    """Show the signed-in user."""
    with arena(settings) as client:
        user = client.request("GET", "users/me")
        org = None
        if not json_output_enabled():
            # The person is worth showing without their organization.
            with suppress(ArenaError):
                org = current_organization(client)
        names = filter(None, (user.get("firstName"), user.get("lastName")))
        emit_lines(
            user,
            lambda: [
                ("Name", " ".join(names)),
                ("Email", user["email"]),
                ("Organization", org and f"{org['name']} ({org['role']})"),
                ("Server", urlsplit(client.base_url).netloc),
            ],
        )


@main.group("org")
def org_group() -> None:
    """Manage organizations. A CLI key acts in your current organization."""


@org_group.command("list")
@click.pass_obj
def org_list(settings: Settings) -> None:
    """List your organizations, marking the current and any archived organizations."""
    with arena(settings) as client:
        orgs = client.request("GET", "users/me/orgs")
    emit_rows(
        orgs,
        orgs,
        {
            "Name": lambda org: (
                org["name"] + (" (archived)" if org["archivedAt"] else "")
            ),
            "Role": lambda org: org["role"],
            "Plan": lambda org: PLANS.get(
                org["organizationType"], org["organizationType"]
            ),
            "Current": lambda org: yes(org["isCurrent"]),
        },
    )


@org_group.command("use")
@click.argument("org")
@click.pass_obj
def org_use(settings: Settings, org: str) -> None:
    """Set ORG (name or ID from 'arena --json org list') as the current organization in the CLI and browser, and clear the saved agent."""
    with arena(settings) as client:
        found = find_row(
            org, client.request("GET", "users/me/orgs"), "name", "organization"
        )
        client.request(
            "PUT", "users/me/current-org", json={"organizationId": found["id"]}
        )
    save_agent(None)
    emit_done(
        f"Current organization: {found['name']}. Select an agent with 'arena agent use'.",
        currentOrganizationId=found["id"],
    )


@org_group.command("storage")
@click.option(
    "--cluster",
    "cluster_id",
    default=None,
    callback=cluster_id_of,
    help="Store new data in this cluster's bucket (name or ID).",
)
@click.option(
    "--arena",
    "arena_storage",
    is_flag=True,
    help="Store new data in Arena storage instead of a cluster bucket.",
)
@click.pass_obj
def org_storage(
    settings: Settings, cluster_id: str | None, arena_storage: bool
) -> None:
    """Show where your organization stores new data; pass --cluster or --arena to change it.

    Applies only to new datasets, training runs, and models; existing data is not moved.
    """
    if cluster_id is not None and arena_storage:
        msg = "Pass --cluster or --arena, not both."
        raise click.UsageError(msg)
    with arena(settings) as client:
        if cluster_id is None and not arena_storage:
            storage = client.request("GET", STORAGE_PATH)
        else:
            storage = client.request(
                "PUT", STORAGE_PATH, json={"clusterId": cluster_id}
            )
    if json_output_enabled():
        emit_result(storage)
        return
    cluster = storage["cluster"]
    where = f"cluster {cluster['name']}'s bucket" if cluster else "Arena storage"
    # Cluster names and reasons are plain text, not markup; escape control characters too.
    print_text(f"New data is stored in {where}.")
    if cluster and cluster.get("offCloudReason"):
        print_text(
            f"{cluster['offCloudReason']} If the cluster runs on that cloud, Arena cannot read "
            "its nodes; check the cluster's health. Move storage to Arena ('arena org storage --arena') "
            "or to a cluster on that cloud ('arena org storage --cluster <cluster-id>')."
        )


@main.group("compute", invoke_without_command=True)
@click.pass_context
def compute_group(ctx: click.Context) -> None:
    """Inspect available compute targets: Hosted and your organization's clusters."""
    if ctx.invoked_subcommand is None:
        ctx.invoke(compute_list)


@compute_group.command("list")
@click.pass_obj
def compute_list(settings: Settings) -> None:
    """List available compute targets: Hosted and your organization's clusters.

    'Default for training' marks the target used when a training run does not specify compute (matching your organization's storage location).
    """
    with arena(settings) as client:
        compute = client.request("GET", "compute")
    emit_rows(compute, compute, COMPUTE_COLUMNS)


@compute_group.command("show")
@click.argument("name")
@click.pass_obj
def compute_show(settings: Settings, name: str) -> None:
    """Show resource classes for compute target NAME (hosted or a cluster)."""
    with arena(settings) as client:
        entry = find_row(name, client.request("GET", "compute"), "name", "compute")
    emit_rows(
        [class_row(cls) for cls in entry["classes"]], entry["classes"], CLASS_COLUMNS
    )
    if entry["name"] == HOSTED:
        print_text(HOSTED_PRICE_NOTE, err=True)


def class_row(cls: dict) -> dict:
    """One class of ``GET compute`` as ``compute show`` prints it as JSON: its capacity and why, as Arena words them.

    :param cls: A ``ClassView``.
    :return: The class with ``capacity`` (``free``, ``low`` or ``none``) and ``why`` flattened.
    """
    capacity = cls.get("capacity") or {}
    return {**cls, "capacity": capacity.get("room"), "why": capacity.get("reason")}


@compute_group.command("serving-fit")
@click.option(
    "--version",
    "model_version",
    default=None,
    help="Model version to size (label or ID). Pass either --version or --base-model.",
)
@base_model_option
@click.option(
    "--compute",
    default=None,
    help="Restrict to this compute target (default: all compute targets).",
)
@click.option(
    "--max-context-length",
    type=click.IntRange(min=1),
    default=None,
    help="Context length to size the model for (default and maximum: the base model's context length).",
)
@agent_option
@click.pass_obj
def compute_serving_fit(
    settings: Settings,
    agent_flag: str | None,
    model_version: str | None,
    base_model: str | None,
    compute: str | None,
    max_context_length: int | None,
) -> None:
    """Show serving compatibility across compute classes: fit status, incompatibility reason, hourly price, and the class selected by 'arena agent deploy --gpu-type' per GPU type."""
    # A catalog model belongs to no agent.
    agent = None if model_version is None else chosen_agent(agent_flag)
    with arena(settings) as client:
        body = {
            **given(agentId=agent),
            **served_model(client, agent, model_version, base_model),
            **given(compute=compute, maxModelLen=max_context_length),
        }
        rows = serving_fit_rows(
            client.request("POST", "compute/serving-fit", json=body)
        )
    emit_rows(rows, rows, SERVING_FIT_COLUMNS)


def serving_fit_rows(compute: list[dict]) -> list[dict]:
    """One row per class of ``POST compute/serving-fit``'s reply, and one with the reason for compute Arena couldn't size.

    :param compute: The reply.
    :return: The rows; ``smallest`` marks the class a deploy naming its GPU type gets.
    """
    rows = []
    for entry in compute:
        if entry.get("reason"):
            rows.append({"compute": entry["name"], "reason": entry["reason"]})
        picks = {row["shape"] for row in entry["gpuTypes"]}
        rows.extend(
            {
                "compute": entry["name"],
                "class": cls["shape"],
                "hardware": cls["displayName"],
                "gpuType": cls["gpuType"],
                "fits": cls["fits"],
                "cheapest": cls["cheapest"],
                "smallest": cls["shape"] in picks,
                "capacity": cls["room"],
                "reason": cls["reason"],
                "pricePerHour": cls["pricePerHour"],
            }
            for cls in entry["classes"]
        )
    return rows


@main.group("secrets")
def secrets_group() -> None:
    """Your organization's secrets, such as judge API keys."""


@secrets_group.command("list")
@click.pass_obj
def secrets_list(settings: Settings) -> None:
    """List secret names."""
    with arena(settings) as client:
        secrets = client.request("GET", "organizations/current/secrets")
    emit_rows(secrets, secrets, {"Name": lambda secret: secret["name"]})


@secrets_group.command("set")
@click.argument("name")
@click.option(
    "--value",
    default=None,
    help="Secret value. If omitted, reads from stdin when piped or prompts without echoing on a terminal.",
)
@yes_option
@click.pass_obj
def secrets_set(settings: Settings, name: str, value: str | None, yes: bool) -> None:
    """Create or replace secret NAME. Prompts for confirmation before overwriting an existing secret."""
    if value is None:
        if sys.stdin.isatty():
            value = click.prompt("Value", hide_input=True)
        else:
            value = sys.stdin.read().rstrip("\r\n")
        if not value:
            msg = "No interactive terminal; pipe the value via stdin or pass --value."
            raise click.UsageError(msg)
    with arena(settings) as client:
        # The list only words the question, which --yes skips.
        if not yes and any(
            secret["name"] == name
            for secret in client.request("GET", "organizations/current/secrets")
        ):
            confirm(
                f"Replace secret {name}? The previous value will be permanently overwritten.",
                yes,
            )
        client.request(
            "PUT",
            f"organizations/current/secrets/{segment(name)}",
            json={"value": value},
        )
    emit_done(f"Saved {name}.", saved=name)


@secrets_group.command("delete")
@click.argument("name")
@yes_option
@click.pass_obj
def secrets_delete(settings: Settings, name: str, yes: bool) -> None:
    """Delete secret NAME."""
    confirm(f"Delete secret {name}?", yes)
    with arena(settings) as client:
        client.request("DELETE", f"organizations/current/secrets/{segment(name)}")
    emit_done(f"Deleted {name}.", deleted=name)


@main.group("cli-keys")
def cli_keys_group() -> None:
    """Manage your CLI keys across all signed-in machines."""


@cli_keys_group.command("list")
@click.pass_obj
def cli_keys_list(settings: Settings) -> None:
    """List your CLI keys (secret values are never shown)."""
    with arena(settings) as client:
        keys = client.request("GET", CLI_KEYS_PATH)
    emit_rows(
        keys,
        keys,
        {
            "Label": lambda key: key["label"] or key["id"],
            "Last four": lambda key: key["secretLastFour"],
            "Last used": lambda key: moment(key["lastUsedAt"]),
            "Created": lambda key: moment(key["createdAt"]),
            "Expires": lambda key: moment(key["expiresAt"]),
            "Revoked": lambda key: moment(key["revokedAt"]),
        },
    )


@cli_keys_group.command("revoke")
@click.argument("key")
@yes_option
@click.pass_obj
def cli_keys_revoke(settings: Settings, key: str, yes: bool) -> None:
    """Revoke CLI key KEY (active key label or key ID). Any machine using this key will need to sign in again."""
    with arena(settings) as client:
        found = live_key_id(client, CLI_KEYS_PATH, key, "CLI key")
        confirm(f"Revoke CLI key {key}?", yes)
        client.request("DELETE", f"{CLI_KEYS_PATH}/{segment(found)}")
    emit_done(f"Revoked {key}.", revoked=found)
    if found == stored_key().get("id"):
        forget_key()
        save_agent(None)
        error_console.print(
            "Removed this machine's stored CLI key. Run 'arena login' to sign in again."
        )


@main.command("credits")
@click.pass_obj
def show_credits(settings: Settings) -> None:
    """Show your organization's credit balance."""
    with arena(settings) as client:
        billing = client.request("GET", "billing/balance")
    emit_lines(billing, lambda: credits_lines(billing))


@main.command()
@click.option(
    "--from",
    "start",
    type=click.DateTime(DATE_FORMATS),
    default=None,
    help="Start time in UTC (default: first day of the current month).",
)
@click.option(
    "--to",
    "end",
    type=click.DateTime(DATE_FORMATS),
    default=None,
    help="Exclusive end time in UTC (default: first day of next month).",
)
@click.pass_obj
def usage(settings: Settings, start: datetime | None, end: datetime | None) -> None:
    """Show spend by agent over a date range (default: current month)."""
    now = datetime.now(timezone.utc)
    period = usage_period(start, end, now)
    names: dict[str, str] = {}
    with arena(settings) as client:
        spent = client.request("GET", "billing/usage", params=period)
        if json_output_enabled():
            emit_result(spent)
            return
        if any(row["agentId"] for row in spent):
            names = agent_names(client)
    print_rows(["Agent", "Spend"], usage_rows(spent, names, period, now.date()))


@main.command()
@click.argument("name", type=click.Choice(SCHEMA_NAMES))
@click.pass_obj
def schema(settings: Settings, name: str) -> None:
    """Print the JSON Schema for the agent manifest model block or the training manifest."""
    with arena(settings) as client:
        click.echo(
            json.dumps(client.request("GET", f"schemas/{segment(name)}"), indent=2)
        )


@main.command()
@click.argument("training_type")
@click.pass_obj
def template(settings: Settings, training_type: str) -> None:
    """Print a starter training manifest with TRAINING_TYPE (supervised, preference, reinforcement, or distillation) set and its applicable fields commented out, required fields first."""
    schema = served_schema(settings, "training", offline_ok=True)
    kinds = schema["properties"]["training_type"]["enum"]
    if training_type not in kinds:
        msg = f"Invalid training type {training_type!r}. Choose one of: {', '.join(kinds)}."
        raise click.BadParameter(msg, param_hint="TRAINING_TYPE")
    # What a kind that plays no episodes leaves out.
    no_episodes = ("environment", "harness", "harness_config")
    # Per kind: the fields of which it sets one, those it sets, those it doesn't take.
    template_fields = {
        "supervised": ((), ("dataset",), (*no_episodes, "rubric", "teacher")),
        "preference": ((), ("dataset",), (*no_episodes, "rubric", "teacher")),
        "reinforcement": (("dataset", "environment"), ("rubric",), ("teacher",)),
        "distillation": ((), ("dataset", "teacher"), no_episodes),
    }
    # A kind Arena added after this release lists every field as optional.
    one_of, must, not_taken = template_fields.get(training_type, ((), (), ()))
    either = " Set this or environment, not both." if "environment" in not_taken else ""
    options = {option.field: option for option in field_options(schema)}
    optional = [
        field
        for field in options
        if field not in (*one_of, *must, *not_taken, "training_type")
    ]
    lines = [yaml.safe_dump({"training_type": training_type}).strip()]
    for heading, fields in (
        ("Set one of", one_of),
        ("Set", must),
        ("Optional", optional),
    ):
        said = [
            f"# {f}:   # {options[f].help.replace(either, '')}"
            for f in fields
            if f in options
        ]
        if said:
            lines.extend([f"# {heading}:", *said])
    click.echo("\n".join(lines))


@main.group("base-models")
def base_models_group() -> None:
    """The base models Arena serves and trains."""


@base_models_group.command("list")
@click.pass_obj
@click.option(
    "--use",
    type=click.Choice(tuple(USES)),
    default=None,
    help="Filter by supported usage: managed (per-token), train, dedicated (Arena GPUs), or byoc (your own cluster).",
)
def base_models_list(settings: Settings, use: str | None) -> None:
    """List all base models ordered by Artificial Analysis Progress Index (highest first), showing supported uses, per-million-token pricing, and dedicated hourly pricing."""
    models = [
        model for model in read_base_models(settings) if use in (None, *model["uses"])
    ]
    emit_rows(models, models, {**MODEL_COLUMNS, "Dedicated $/h": dedicated_price})


@base_models_group.command("show")
@click.argument("hub_id")
@click.pass_obj
def base_models_show(settings: Settings, hub_id: str) -> None:
    """Show details for base model HUB_ID (e.g., Qwen/Qwen3.5-9B), including supported uses and dedicated deployment configuration."""
    model = next((m for m in read_base_models(settings) if m["hubId"] == hub_id), None)
    if model is None:
        msg = f"Base model {hub_id!r} not found. Run 'arena base-models list' to see available models."
        raise ArenaConfigError(msg)
    emit_lines(model, lambda: base_model_lines(model))


def read_base_models(settings: Settings) -> list[dict]:
    """Every base model an agent can use, as :func:`base_model_rows` orders them.

    :param settings: The root options.
    :return: The models.
    """
    with arena(settings) as client:
        return base_model_rows(
            client.request("GET", "compatible-models"),
            client.request("GET", "base-models"),
        )


@main.group("harnesses")
def harnesses_group() -> None:
    """The harnesses in Arena's catalog."""


@harnesses_group.command("list")
@click.pass_obj
def harnesses_list(settings: Settings) -> None:
    """List catalog harnesses available for use in a manifest's harness field."""
    with arena(settings) as client:
        harnesses = client.request("GET", "harnesses")
    emit_rows(
        harnesses,
        harnesses,
        {
            "Name": lambda harness: harness["name"],
            # Arena sends the versions oldest first.
            "Version": lambda harness: (harness.get("versions") or [""])[-1],
            "Description": lambda harness: harness["description"],
        },
    )


def load_cli_plugins(group: SectionedGroup) -> None:
    """Let installed packages add commands to *group*.

    Each entry point in ``agilerl.cli`` names a callable that takes the group.

    :param group: The group plugins register commands on.
    """
    for plugin in entry_points(group=CLI_PLUGIN_GROUP):
        plugin.load()(group)
    # Plugins are staff tools: they run but stay out of help.
    for name, command in group.commands.items():
        if name not in group.listed:
            command.hidden = True


main.add_command(agent_group)
main.add_command(clusters_group)

if __name__ == "__main__":
    # Plugins import agilerl.cli, a second copy of this module under ``-m``;
    # run that copy's group, which loads them once.
    from agilerl.cli import main as package_main

    package_main()
else:
    load_cli_plugins(main)
