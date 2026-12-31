# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""``arena agent``: agents and everything done to one, from serving to rollback."""

from __future__ import annotations

import os
import shutil
import socket
from contextlib import suppress
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

import click
import httpx

from agilerl import console, error_console
from agilerl.choices import (
    HOSTED,
    given,
    is_ulid,
    manifest_create,
    manifest_settings,
    rename_body,
    rfc3339,
    settings_patch_from_cli,
)
from agilerl.cli_agent_keys import (
    check_agent_key,
    create_agent_key,
    keys_group,
    show_created_key,
    timeout_option,
)
from agilerl.cli_agent_metrics import emit_metrics
from agilerl.cli_agent_views import (
    AGENT_COLUMNS,
    ATTENTION_COLUMNS,
    SUMMARY_COLUMNS,
    TRACE_COLUMNS,
    agent_lines,
    managed_usage_lines,
    message_text,
    settings_lines,
    tiles_lines,
)
from agilerl.cli_common import (
    DATE_FORMATS,
    SectionedGroup,
    Settings,
    agent_command,
    agent_id,
    agent_option,
    agent_path,
    agent_row,
    agent_shown,
    arena,
    check_one_model,
    chosen_agent,
    confirm,
    confirmed,
    confirmed_model_version,
    emit_deployment,
    emit_page_rows,
    every_row,
    file_option,
    follow_deployment,
    hide_signup_credit,
    model_version_id,
    page_options,
    post_confirming_price,
    read_manifest,
    suggested,
    yes_option,
    yes_unneeded_option,
)
from agilerl.cli_data import (
    EXISTING_FILE,
    environments_group,
    harness_config_group,
    prompt_group,
    rubric_group,
)
from agilerl.cli_datasets import datasets_group
from agilerl.cli_eval import (
    eval_group,
    eval_runs_group,
    eval_start,
    eval_suite_group,
)
from agilerl.cli_serving_views import (
    DEPLOYMENT_COLUMNS,
    compared_rows,
    deployment_lines,
    gpu_count_note,
    idle_time,
    listed_columns,
    model_version_lines,
)
from agilerl.cli_train import runs_group, train
from agilerl.client import ArenaClient, http_timeout, response_error
from agilerl.config import (
    AGENT_ENV,
    current_agent,
    save_agent,
    saved_agent,
    write_private_text,
)
from agilerl.exceptions import (
    ArenaAPIError,
    ArenaAuthError,
    ArenaConfigError,
    ArenaError,
    ArenaRouteMissingError,
)
from agilerl.formatting import money
from agilerl.harness_connect import (
    AGENT_KEY_ENV,
    HARNESSES,
    OWN_CLUSTER,
    env_lines,
    harness_setup,
    valid_context,
)
from agilerl.output import (
    emit_change,
    emit_done,
    emit_lines,
    emit_result,
    emit_rows,
    json_output_enabled,
    print_json,
    print_rows,
    print_sent,
    print_text,
)
from agilerl.web_links import print_open

if TYPE_CHECKING:
    from collections.abc import Callable

AGENT_KEY_PREFIX = "arena_agt_"


AGENT_SECTIONS = (
    (
        "Set up",
        (
            "create",
            "list",
            "summary",
            "show",
            "use",
            "rename",
            "settings",
            "archive",
        ),
    ),
    (
        "Serve",
        (
            "deploy",
            "rollback",
            "stop",
            "start",
            "deployments",
            "endpoint",
            "chat",
            "connect",
            "keys",
            "metrics",
            "managed-usage",
        ),
    ),
    ("Data", ("traces", "datasets", "environments")),
    ("Train", ("train", "runs", "rubrics", "prompts", "harness-configs")),
    (
        "Evaluate",
        ("eval", "eval-runs", "evals", "eval-suites", "model-versions"),
    ),
)


@click.group(
    "agent",
    cls=SectionedGroup,
    sections=AGENT_SECTIONS,
)
def agent_group() -> None:
    """Manage agents. Each agent has one URL and stores its data, runs, checkpoints, and evals."""


@agent_group.command("create")
@file_option
@click.option(
    "--system-prompt",
    "system_prompt",
    type=EXISTING_FILE,
    default=None,
    help="File containing the agent's system prompt (saved as prompt 'default').",
)
@click.option(
    "--version",
    "model_version",
    default=None,
    help="Checkpoint model version ID or label (from the current agent) to use instead of model.base. Defaults to Arena's default model if neither is set.",
)
@yes_option
@click.pass_obj
def agent_create(
    settings: Settings,
    file: Path,
    system_prompt: Path | None,
    model_version: str | None,
    yes: bool,
) -> None:
    """Create an agent from a manifest (-f) using model.base or --version.

    A serving block configures where the agent is deployed. With model.base and no serving block, the agent is created as an undeployed draft.
    With neither model.base nor a serving block, the agent immediately serves Arena's default model on managed inference, billed per token.
    """
    manifest = read_manifest(file)
    with arena(settings) as client:
        version = model_version and creation_version_id(client, model_version)
        body, settings_body = manifest_create(manifest, version)
        if settings_body is not None:
            body["settings"] = settings_body
        if system_prompt is not None:
            body["systemPrompt"] = system_prompt.read_text(encoding="utf-8")
        if body.get("deploymentType") == "byoc":
            compute = client.request("GET", "compute")
            cluster = cluster_target(manifest["serving"]["compute"], compute)
            body["clusterId"] = cluster["clusterId"]
        created = post_confirming_price(client, "agents", body, yes)
    save_agent(created["id"], created["name"])
    # ARENA_AGENT wins over the agent just saved.
    acting = os.environ.get(AGENT_ENV)
    now = (
        f"Current agent remains {acting} because {AGENT_ENV} is set."
        if acting
        else "It is now the current agent."
    )
    lines = [f"Created {created['name']}. {now}"]
    if created["url"]:
        lines.append(f"URL: {created['url']}")
    if created["firstDeployment"]:
        other = created["name"] if acting else None
        lines.append(f"Next: {suggested('keys', 'create', agent=other)}")
    emit_change(created, "\n".join(lines))
    print_open(client, created["id"])


def creation_version_id(client: ArenaClient, version: str) -> str:
    """The id of the model version ``agent create --version`` names: an id as given, else a label of the current agent's.

    :param client: The client.
    :param version: ``--version``.
    :return: The id.
    :raises ArenaConfigError: A label with no current agent to look it up in.
    """
    if is_ulid(version):
        return version
    current = current_agent()
    if current is None:
        msg = f"{version!r} is not a model version ID, and no current agent is set to resolve labels."
        raise ArenaConfigError(
            msg,
            cli_hint="Specify the version ID, or select an agent with 'arena agent use'.",
        )
    return model_version_id(client, agent_id(client, current), version)


@agent_group.command("list")
@click.option("--include-archived", is_flag=True, help="Also list archived agents.")
@page_options
@click.pass_obj
def agent_list(
    settings: Settings,
    include_archived: bool,
    cursor: str | None,
    page_size: int | None,
) -> None:
    """List agents in your organization. Run 'arena agent summary' to include call counts and spend."""
    params = {
        "cursor": cursor,
        "pageSize": page_size,
        "includeArchived": "true" if include_archived else None,
    }
    with arena(settings) as client:
        page = client.request("GET", "agents", params=params)
    emit_page_rows(page, AGENT_COLUMNS)


@agent_group.command("summary")
@page_options
@click.option(
    "--sort",
    type=click.Choice(["name", "lastActiveAt"]),
    default=None,
    help="Sort order: by name (default) or most recently active first.",
)
@click.pass_obj
def agent_summary(
    settings: Settings, cursor: str | None, page_size: int | None, sort: str | None
) -> None:
    """Show your organization's agents as displayed on the Overview and Agents pages: calls today, 7-day calls, monthly spend, and items needing attention."""
    with arena(settings) as client:
        summary = client.request(
            "GET",
            "agents/summary",
            params={"cursor": cursor, "pageSize": page_size, "sort": sort},
        )
        if json_output_enabled():
            emit_result(summary)
            return
        credit_tile = summary["tiles"]["credits"]
        if not credit_tile["invoiced"] and hide_signup_credit(client, credit_tile):
            del credit_tile["signupCredit"]
    emit_lines(summary, lambda: tiles_lines(summary["tiles"]))
    click.echo()
    emit_page_rows(summary["agents"], SUMMARY_COLUMNS)
    attention = summary["attention"]
    if attention["items"]:
        click.echo("\nNeeds attention:")
        emit_rows(attention, attention["items"], ATTENTION_COLUMNS)
    if attention["hasMore"]:
        console.print("More items need attention than shown.")


@agent_group.command("show")
@click.argument("agent", required=False)
@agent_option
@click.pass_obj
def agent_show(settings: Settings, agent: str | None, agent_flag: str | None) -> None:
    """Show AGENT (or the current agent) and its live deployment: version, compute, and state."""
    if agent is not None and agent_flag is not None:
        msg = "Specify either AGENT or --agent, not both."
        raise click.UsageError(msg)
    path = agent_path(chosen_agent(agent or agent_flag))
    with arena(settings) as client:
        view = client.request("GET", path)
        emit_lines(view, lambda: agent_lines(view, served_version(client, view)))


def served_version(client: ArenaClient, view: dict) -> str | None:
    """The name of the model version an agent's deployment serves.

    :param client: The client.
    :param view: ``GET agents/{id}``.
    :return: Its name, its id when Arena can't be asked, or ``None`` for a managed model or no deployment.
    """
    deployment = view["deployment"]
    if deployment is None or deployment["servingMode"] == "managed":
        return None
    version = deployment["modelVersionId"]
    with suppress(ArenaError):
        path = agent_path(view["id"], "model-versions", version)
        return client.request("GET", path)["displayName"]
    return version


@agent_group.command("settings")
@click.option(
    "-f",
    "--file",
    "file",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Manifest file containing only limits and traces blocks (traces.pii_redaction, traces.pii_entity_types, traces.session_idle_minutes, traces.record). CLI flags override matching fields.",
)
@click.option(
    "--spend-cap",
    type=click.FloatRange(min=0),
    default=None,
    help="Maximum spend in USD for the agent's calls per calendar month (UTC).",
)
@click.option("--no-spend-cap", is_flag=True, help="Clear the spend cap.")
@click.option(
    "--rate-limit",
    type=click.IntRange(min=1),
    default=None,
    help="Maximum calls per minute.",
)
@click.option("--no-rate-limit", is_flag=True, help="Clear the rate limit.")
@click.option(
    "--pii-redaction/--no-pii-redaction",
    default=None,
    help="Enable or disable redacting personal data from saved traces.",
)
@click.option(
    "--pii-entity-type",
    "pii_entity_types",
    multiple=True,
    help="Entity type to redact when PII redaction is enabled (repeatable or comma-separated, e.g. EMAIL,PHONE).",
)
@click.option(
    "--all-pii-entity-types",
    is_flag=True,
    help="Redact all PII entity types (the default).",
)
@click.option(
    "--harness",
    default=None,
    help="Harness label for the served agent's traffic and traces (see 'arena harnesses list'). Training and evals ignore this setting; pass --harness per run instead.",
)
@click.option("--no-harness", is_flag=True, help="Clear the serving harness label.")
@click.option(
    "--session-idle-minutes",
    type=click.IntRange(1, 1440),
    default=None,
    help="Idle minutes without a new call before a trace session ends. Applies to new sessions.",
)
@click.option(
    "--default-session-idle",
    is_flag=True,
    help="Use the trace service's default session idle timeout (30 minutes unless overridden for the lane).",
)
@click.option(
    "--record-traces/--no-record-traces",
    default=None,
    help="Enable or disable saving new calls as traces. Existing saved traces are kept and can still be copied.",
)
@yes_option
@agent_command
@click.pass_obj
def agent_settings(
    settings: Settings,
    agent: str,
    file: Path | None,
    yes: bool,
    **options: object,
) -> None:
    """Show or update agent settings (spend cap, rate limit, PII redaction, serving harness label, session idle timeout, and trace recording) via flags or -f. Only owners and admins can modify the spend cap and rate limit."""
    flags = settings_patch_from_cli(options)
    path = agent_path(agent, "settings")
    if file is None and flags is None:
        with arena(settings) as client:
            shown = client.request("GET", path)
        emit_lines(shown, lambda: settings_lines(shown))
        return
    from_file = manifest_settings(read_manifest(file), "settings") if file else {}
    body = {**from_file, **(flags or {})}
    with arena(settings) as client:
        # The current cap only words the question, which --yes skips.
        if "spendCapUsdMonth" in body and not yes:
            current = client.request("GET", path)["spendCapUsdMonth"]
            question = spend_cap_question(current, body["spendCapUsdMonth"])
            if question is not None:
                confirm(question, yes)
        if body.get("piiRedaction") is False:
            confirm("Disable PII redaction? New traces will retain personal data.", yes)
        changed = client.request("PATCH", path, json=body)
    emit_lines(changed, lambda: settings_lines(changed))


def spend_cap_question(current: float | None, new: float | None) -> str | None:
    """What ``settings`` asks before it removes or raises the spend cap.

    :param current: The agent's cap now, ``None`` for none.
    :param new: The cap asked for, ``None`` to remove it.
    :return: The question, or ``None`` when the change lowers or keeps the guard.
    """
    if current is None:
        return None
    if new is None:
        return "Remove the agent's spend cap?"
    if new > current:
        return f"Raise the spend cap from ${current:g} to ${new:g} per month?"
    return None


@agent_group.command("rename")
@click.argument("name")
@click.option(
    "--slug",
    default=None,
    help="Short name for the agent in lists and the CLI. Does not change the URL.",
)
@agent_command
@click.pass_obj
def agent_rename(settings: Settings, agent: str, name: str, slug: str | None) -> None:
    """Rename the agent to NAME."""
    with arena(settings) as client:
        renamed = client.request(
            "PATCH", agent_path(agent), json=rename_body(name, slug)
        )
    if renamed["id"] == saved_agent():
        save_agent(renamed["id"], renamed["name"])
    emit_change(renamed, f"Renamed to {renamed['name']}.")


@agent_group.command("archive")
@yes_option
@agent_command
@click.pass_obj
def agent_archive(settings: Settings, agent: str, yes: bool) -> None:
    """Archive the agent. Stops serving, hides it and deletes its runs and data. Cannot be undone."""
    confirm(
        f"Archive agent {agent_shown()}? It stops serving, its agent keys are revoked "
        "and it is hidden. Its training runs, checkpoints, evals, datasets and "
        "environments are deleted for good, except those another agent uses. "
        "Recorded traces are kept.",
        yes,
    )
    with arena(settings) as client:
        archived = client.request("POST", agent_path(agent, "archive"))
    emit_change(archived, f"Archived {archived['name']}.")


@agent_group.command("use")
@click.argument("agent")
@click.pass_obj
def agent_use(settings: Settings, agent: str) -> None:
    """Set AGENT as the current agent for subsequent commands. Accepts an ID or a name (resolved and saved as its ID)."""
    found, name = agent, None
    if not is_ulid(agent):
        with arena(settings) as client:
            row = agent_row(client, agent)
        found, name = row["id"], row["name"]
    save_agent(found, name)
    emit_done(
        f"Current agent: {agent if found == agent else f'{agent} ({found})'}.",
        currentAgentId=found,
    )


@agent_group.command("endpoint")
@agent_command
@click.pass_obj
def agent_endpoint(settings: Settings, agent: str) -> None:
    """Print the agent's endpoint URL and an OpenAI client example using an agent key."""
    with arena(settings) as client:
        url = serving_url(client, client.request("GET", agent_path(agent)))
    emit_done(
        f"Base URL: {url}/v1\n"
        "from openai import OpenAI\n"
        f'client = OpenAI(base_url="{url}/v1", api_key="<agent key>")\n'
        'client.chat.completions.create(model="agent", messages=[{"role": "user", "content": "Hi"}])',
        baseUrl=f"{url}/v1",
    )


def serving_url(client: ArenaClient, view: dict) -> str:
    """Where the agent answers: its own URL, else the API host, whose managed ``/v1`` picks the agent by its key.

    :param client: The client.
    :param view: ``GET agents/{id}``.
    :return: The URL ``/v1/chat/completions`` hangs off.
    :raises ArenaConfigError: The agent has no deployment, so nothing answers for it.
    """
    # currentDeploymentId stays null until a first deployment serves; the phase is null only without one.
    if view["deploymentPhase"] is None:
        msg = "This agent has no deployment and cannot serve requests. Run 'arena agent deploy' first."
        raise ArenaConfigError(msg)
    return view.get("url") or client.base_url


@agent_group.command("chat")
@click.argument("message")
@click.option(
    "--key",
    default=None,
    help=f"Agent key (defaults to {AGENT_KEY_ENV}). Create one with 'arena agent keys create' or on the agent's Agent keys tab in the Arena UI. CLI keys are not accepted.",
)
@agent_command
@click.pass_obj
def agent_chat(settings: Settings, agent: str, message: str, key: str | None) -> None:
    """Send MESSAGE to the agent using an agent key and print the response."""
    token = key or os.environ.get(AGENT_KEY_ENV)
    if not token:
        msg = (
            f"Specify --key or set {AGENT_KEY_ENV} to an agent key. Create one with "
            "'arena agent keys create' or on the agent's Agent keys tab in the Arena UI."
        )
        raise click.UsageError(msg)
    with arena(settings) as client:
        url = serving_url(client, client.request("GET", agent_path(agent)))
        try:
            response = httpx.post(
                f"{url}/v1/chat/completions",
                json={
                    "model": "agent",
                    "messages": [{"role": "user", "content": message}],
                },
                headers={"Authorization": f"Bearer {token}"},
                timeout=http_timeout(settings.timeout),
            )
        except httpx.HTTPError as exc:
            msg = f"Could not reach the agent at {url}: {exc}"
            raise ArenaAPIError(msg) from exc
        if response.status_code == httpx.codes.UNAUTHORIZED:
            msg = f"Agent key rejected. Check --key or {AGENT_KEY_ENV}; it must be a key for this agent, not a CLI key."
            raise ArenaAuthError(msg)
        if response.is_error:
            raise response_error(response.status_code, response.text)
    print_sent(f"{response.json()['choices'][0]['message']['content']}\n")


@agent_group.command("connect")
@click.argument("harness", type=click.Choice(sorted(HARNESSES)))
@click.option(
    "--key", default=None, help=f"Agent key to use (defaults to {AGENT_KEY_ENV})."
)
@click.option(
    "--new-key",
    is_flag=True,
    help="Create a new agent key via browser sign-in (equivalent to 'arena agent keys create') and use it.",
)
@click.option(
    "--write",
    is_flag=True,
    help="Write the files under ~/.arena/harnesses instead of printing them.",
)
@click.option(
    "--shell",
    type=click.Choice(["sh", "powershell"]),
    default="powershell" if os.name == "nt" else "sh",
    show_default="powershell on Windows, sh otherwise",
    help="Target shell format for the generated environment file.",
)
@timeout_option
@agent_command
@click.pass_obj
def agent_connect(
    settings: Settings,
    agent: str,
    harness: str,
    key: str | None,
    new_key: bool,
    write: bool,
    shell: str,
    wait: int,
) -> None:
    """Configure HARNESS (a local coding agent) to call the agent. Prints environment lines and config files, or writes them with --write."""
    if new_key and key:
        msg = "Specify either --key or --new-key, not both."
        raise click.UsageError(msg)
    key = key or os.environ.get(AGENT_KEY_ENV)
    if key and not new_key and not key.startswith(AGENT_KEY_PREFIX):
        msg = f"Invalid agent key: keys must start with {AGENT_KEY_PREFIX} (CLI keys are not accepted)."
        raise click.BadParameter(msg, param_hint="--key")
    with arena(settings) as client:
        view = client.request("GET", agent_path(agent))
        url = serving_url(client, view)
        if new_key:
            created = create_agent_key(
                client,
                settings,
                agent,
                f"{harness} {socket.gethostname()}",
                None,
                wait,
            )
            show_created_key(created)
            key = created["token"]
        context = managed_context(client, view)
        if key:
            served = check_agent_key(url, key, harness, settings.timeout)
            context = context or served
    folder = Path.home() / ".arena" / "harnesses" / view["slug"] / harness
    setup = harness_setup(harness, url, folder, key, context)
    lines = env_lines(setup.env, shell)
    env_file = folder / ("env.sh" if shell == "sh" else "env.ps1")
    shown = f"~/{env_file.relative_to(Path.home()).as_posix()}"
    if write:
        try:
            for name, text in setup.files.items():
                write_private_text(folder / name, text)
            write_private_text(env_file, "\n".join(lines) + "\n")
        except OSError as exc:
            msg = f"Could not write {exc.filename}: {exc.strerror}"
            raise click.ClickException(msg) from exc
        click.echo(f"{'source' if shell == 'sh' else '.'} {shown}")
    else:
        click.echo(f"# {shown}")
        for line in lines:
            click.echo(line)
        for name, text in setup.files.items():
            click.echo(f"\n# {folder / name}")
            click.echo(text.rstrip("\n"))
    for note in connect_notes(harness, view, key, context):
        error_console.print(note, markup=False)


def managed_context(client: ArenaClient, view: dict) -> int | None:
    """Return the context window (tokens) of the agent's managed model, or ``None``.

    :param client: Arena API client.
    :param view: Response from ``GET agents/{id}``.
    :return: Context window in tokens, or ``None`` if not a managed model or unavailable.
    """
    model = (view.get("deployment") or {}).get("managedModel")
    if model is None:
        return None
    try:
        offers = client.request("GET", "managed-models")
        raw = next((o["contextTokens"] for o in offers if o["hubId"] == model), None)
    except (ArenaError, KeyError, TypeError, AttributeError):
        # The window is optional: connect goes on, and connect_notes says when none is set.
        return None
    return valid_context(raw)


def connect_notes(
    harness: str, view: dict, key: str | None, context: int | None
) -> list[str]:
    """What connect tells the user on stderr after its output.

    :param harness: A name in :data:`HARNESSES`.
    :param view: ``GET agents/{id}``.
    :param key: The agent key given or made, or ``None``.
    :param context: The context window given to the harness, or ``None``.
    :return: The notes, in order.
    """
    notes = []
    if not key:
        notes.append(
            f"No agent key provided; key validation was skipped. Set {AGENT_KEY_ENV} "
            "to an agent key ('arena agent keys create') before sourcing the environment lines."
        )
    deployment = view.get("deployment") or {}
    model = deployment.get("managedModel")
    if context is None and model is not None:
        notes.append(
            f"Warning: Arena gave no context window for {model}, so none is set and "
            f"{harness} uses its default. Run connect again to set it."
        )
    variable = HARNESSES[harness].home_variable
    if variable:
        notes.append(
            f"While {variable} is set, {harness} does not access your existing history or settings."
        )
    if deployment.get("servingMode") == "byoc":
        notes.append(f"Warning: {OWN_CLUSTER}")
    if shutil.which(HARNESSES[harness].command) is None:
        notes.append(
            f"Warning: {HARNESSES[harness].command} is not on PATH. Install it: {HARNESSES[harness].install}"
        )
    return notes


def deploy_target(name: str | None, compute: list[dict]) -> dict | None:
    """The deploy body's ``compute`` for ``--compute``.

    :param name: ``--compute``: ``hosted`` or a cluster's name.
    :param compute: ``GET compute``.
    :return: ``None`` without the flag, else hosted or the cluster.
    :raises ArenaConfigError: The name is no compute that takes deploys.
    """
    if name is None:
        return None
    if name == HOSTED:
        return {"kind": HOSTED}
    return cluster_target(name, compute)


def cluster_target(name: str, compute: list[dict]) -> dict:
    """The deploy body's ``compute`` for the organization's cluster *name*.

    :param name: The cluster's name.
    :param compute: ``GET compute``.
    :return: The cluster, with its ``clusterId``.
    :raises ArenaConfigError: The name is no compute that takes deploys.
    """
    deploys = [entry for entry in compute if "deploy" in entry["workloads"]]
    for entry in deploys:
        if entry["kind"] == "cluster" and entry["name"] == name:
            return {"kind": "cluster", "clusterId": entry["id"]}
    names = ", ".join(entry["name"] for entry in deploys) or "none"
    msg = f"{name} does not support deployments. Available deployment targets: {names}."
    raise ArenaConfigError(
        msg, cli_hint="Run 'arena compute' to list available compute."
    )


def deploy_body(
    model: dict,
    compute: dict | None,
    resource_class: str | None,
    max_context_length: int | None,
    gpu_type: str | None = None,
) -> dict:
    """The deployments route's body; unset options are left out.

    :param model: From :func:`served_model`.
    :param compute: From :func:`deploy_target`.
    :param resource_class: ``--resource-class``.
    :param max_context_length: ``--max-context-length``.
    :param gpu_type: ``--gpu-type``: Arena picks the fewest GPUs of that type that fit.
    :return: The body.
    """
    options = {
        "compute": compute,
        "resourceClassName": resource_class,
        "gpuType": gpu_type,
        "maxModelLen": max_context_length,
    }
    return {
        **model,
        **{key: value for key, value in options.items() if value is not None},
    }


def serving_fit_body(
    model: dict, agent: str | None, compute: str | None, max_context_length: int | None
) -> dict:
    """``POST compute/serving-fit``'s body.

    :param model: From :func:`served_model`.
    :param agent: The agent's id; sent only with a model version.
    :param compute: The compute target's name, or ``None`` for all.
    :param max_context_length: ``--max-context-length``.
    :return: The body.
    """
    return {
        **model,
        **given(
            agentId=agent if "modelVersionId" in model else None,
            compute=compute,
            maxModelLen=max_context_length,
        ),
    }


def served_model(
    client: ArenaClient, agent: str, model_version: str | None, base_model: str | None
) -> dict:
    """The model a deploy serves: a model version, or a catalog model by Hub id.

    :param client: The client.
    :param agent: The agent's id.
    :param model_version: The version's id or label.
    :param base_model: ``--base-model``.
    :return: ``modelVersionId`` or ``baseModel``.
    :raises click.UsageError: Both or neither are given.
    """
    check_one_model(model_version, base_model)
    if base_model is not None:
        return {"baseModel": base_model}
    return {"modelVersionId": model_version_id(client, agent, model_version)}


base_model_option = click.option(
    "--base-model",
    default=None,
    help="Serve a catalog model instead, specified by Hugging Face ID (e.g., Qwen/Qwen3.6-35B-A3B).",
)

prompt_option = click.option(
    "--prompt",
    default=None,
    help="System prompt to serve (NAME or NAME:vN). Defaults to the live deployment's prompt, or none on an initial deployment.",
)


@agent_group.command("deploy")
@prompt_option
@click.option(
    "--version",
    "model_version",
    default=None,
    help="Model version to serve (label or ID). Specify either --version or --base-model.",
)
@base_model_option
@click.option(
    "--compute",
    default=None,
    help="Target compute: 'hosted' or one of your organization's clusters. Defaults to managed inference when available for the base model, otherwise hosted.",
)
@click.option(
    "--resource-class",
    default=None,
    help=(
        "Optional for GPU deployments. Without --gpu-type or --resource-class, "
        "Arena reuses the live deployment's class on the same compute or selects "
        "the cheapest class that fits. Run 'arena compute show hosted' to list hosted classes."
    ),
)
@click.option(
    "--gpu-type",
    default=None,
    help="GPU type to serve on (e.g., l4) instead of a resource class. Arena selects the fewest GPUs of this type that fit.",
)
@click.option(
    "--max-context-length",
    type=click.IntRange(min=1),
    default=None,
    help=(
        "Optional context limit in tokens. On an initial GPU deployment, Arena sizes "
        "the engine for the base model's full context unless a smaller limit is set. "
        "Replacing a live deployment can reuse the running engine."
    ),
)
@click.option(
    "--eval-run",
    "eval_run_id",
    default=None,
    help="Eval run associated with a deployment replacement. Defaults to the version's latest finished eval.",
)
@click.option(
    "--scale-to-zero",
    "scale_to_zero",
    type=click.IntRange(1, 60),
    default=None,
    help="Idle timeout in minutes (1 to 60) before releasing compute; the next call wakes the agent. Dedicated GPUs only.",
)
@click.option(
    "--quote",
    "quote_only",
    is_flag=True,
    help="Print the estimated hourly rate without starting the deployment (even with --yes).",
)
@yes_option
@agent_command
@click.pass_obj
def deploy(
    settings: Settings,
    agent: str,
    model_version: str | None,
    base_model: str | None,
    compute: str | None,
    resource_class: str | None,
    gpu_type: str | None,
    max_context_length: int | None,
    eval_run_id: str | None,
    prompt: str | None,
    scale_to_zero: int | None,
    quote_only: bool,
    yes: bool,
) -> None:
    """Deploy a model version or catalog model behind the agent's URL as an initial deployment or replacement of the live deployment."""
    with arena(settings) as client:
        # Only a cluster's name needs the compute list, to find its id.
        listed = [] if compute in (None, HOSTED) else client.request("GET", "compute")
        served = served_model(client, agent, model_version, base_model)
        body = deploy_body(
            served,
            deploy_target(compute, listed),
            resource_class,
            max_context_length,
            gpu_type,
        )
        if prompt is not None:
            body["prompt"] = prompt
        if eval_run_id is not None:
            body["evalRunId"] = eval_run_id
        if scale_to_zero is not None:
            body["scaleToZero"] = {"idleMinutes": scale_to_zero}
        path = agent_path(agent, "deployments")

        def explain_gpus(quote: dict) -> None:
            if gpu_type is None or quote["resourceClassName"] is None:
                return
            # The note is extra: a failed read must not stop the quote or the question.
            with suppress(ArenaError):
                where = compute
                if where is None:
                    view = client.request("GET", agent_path(agent))
                    # A deploy stays on the compute it swaps: current, not user-stopped.
                    swaps = view.get("currentDeploymentId") is not None
                    swaps = swaps and view.get("suspendedBy") != "user"
                    where = view["deployment"]["compute"] if swaps else HOSTED
                sized = serving_fit_body(served, agent, where, max_context_length)
                [target] = client.request("POST", "compute/serving-fit", json=sized)
                note = gpu_count_note(target, gpu_type, quote["resourceClassName"])
                if note is not None:
                    print_text(note, err=True)

        if quote_only:
            quote = client.request("POST", f"{path}/quote", json=body)
            emit_done(f"Estimated deployment cost: {billed(quote)}.", **quote)
            explain_gpus(quote)
            return
        if not yes:
            deploy = f"Deploy {model_version or base_model} on {agent_shown()}"
            body = confirm_deploy(client, path, body, deploy, explain_gpus)
        reply = post_confirming_price(client, path, body, yes)
    emit_deployment(client, agent, reply)


def billed(quote: dict) -> str:
    """A deploy's price as a sentence ends with it.

    :param quote: ``POST deployments/quote``.
    :return: Such as ``$3.60 an hour on l4x1``.
    """
    price = quote["pricePerHourUsd"]
    if price is None:
        return "no hourly charge"
    return f"{money(price)}/hour on {quote['resourceClassName']}"


def confirm_deploy(
    client: ArenaClient,
    path: str,
    body: dict,
    deploy: str,
    explain: Callable[[dict], None],
) -> dict:
    """Ask to go ahead with a deploy, naming its hourly price when Arena can quote it.

    :param client: The client.
    :param path: The agent's ``deployments`` route.
    :param body: The deploy's body.
    :param deploy: What it does, for the question.
    :param explain: Prints what the quoted class needs saying, before the question.
    :return: The body, confirming the price the user agreed to.
    """
    try:
        quote = client.request("POST", f"{path}/quote", json=body)
    except ArenaRouteMissingError:
        # An Arena server without the route names the price when the deploy is sent.
        confirm(f"{deploy}?", yes=False)
        return body
    explain(quote)
    confirm(f"{deploy}? Estimated cost: {billed(quote)}.", yes=False)
    price = quote["pricePerHourUsd"]
    return body if price is None else confirmed(body, price)


@agent_group.command("stop")
@yes_option
@agent_command
@click.pass_obj
def stop(settings: Settings, agent: str, yes: bool) -> None:
    """Stop serving the agent. Run 'arena agent start' to resume serving."""
    confirm(f"Stop serving agent {agent_shown()}?", yes)
    with arena(settings) as client:
        stopping = client.request(
            "POST", agent_path(agent, "deployments", "current", "stop")
        )
    emit_done(
        f"Stopping revision {stopping['revision']}. Run '{suggested('start')}' to resume serving.",
        **stopping,
    )


def start_text(client: ArenaClient, agent: str, deployment: dict) -> str:
    """What a start set off, which a drain that has not ended changes.

    :param client: The client.
    :param agent: The agent's id.
    :param deployment: The start's reply, Arena's ``DeploymentView``.
    :return: The sentence.
    """
    revision = deployment["revision"]
    starting = f"Starting revision {revision}."
    if deployment["phase"] != "Draining":
        return starting
    serves_again = (
        f"Revision {revision} is still draining; it serves again, on new machines "
        "if its own can't be kept."
    )
    if not deployment["scaleToZero"]:
        return serves_again
    # A start does not undo a scale to zero, and only the revision's own view says why it drains.
    path = agent_path(agent, "deployments", deployment["id"])
    # Arena has taken the start, so a failed read must not fail the command.
    with suppress(ArenaError):
        view = client.request("GET", path)
        # The drain can end before this read, and only an idle one leaves the revision Idle.
        if view["phase"] not in ("Draining", "Idle"):
            return starting
        # A scale to zero's drain doesn't read "serving stopped".
        if any(
            condition["type"] == "Ready"
            and not condition["message"].startswith("serving stopped: ")
            for condition in view["conditions"]
        ):
            return f"Revision {revision} is scaling to zero; the next call wakes it."
        return serves_again
    return f"Revision {revision} is still draining."


@agent_group.command("start")
@yes_option
@agent_command
@click.pass_obj
def start(settings: Settings, agent: str, yes: bool) -> None:
    """Restart the stopped deployment. For GPU deployments, prompts to confirm the hourly rate."""
    path = agent_path(agent, "deployments", "current", "start")
    with arena(settings) as client:
        starting = post_confirming_price(client, path, {}, yes)
        said = start_text(client, agent, starting)
    emit_done(f"{said} {follow_deployment(starting['id'])}", **starting)
    print_open(client, agent)


@agent_group.group("deployments")
def deployments_group() -> None:
    """The agent's deployment revisions."""


@deployments_group.command("list")
@page_options
@agent_command
@click.pass_obj
def deployments_list(
    settings: Settings, agent: str, cursor: str | None, page_size: int | None
) -> None:
    """List the agent's deployment revisions (newest first), including model, trigger, and initiator."""
    with arena(settings) as client:
        page = client.request(
            "GET",
            agent_path(agent, "deployments"),
            params={"cursor": cursor, "pageSize": page_size},
        )
    emit_page_rows(page, DEPLOYMENT_COLUMNS)


def deployment_path(client: ArenaClient, agent: str, deployment: str) -> str:
    """Resolve a deployment ID or revision number to its API route.

    :param client: Arena API client.
    :param agent: Agent ID.
    :param deployment: Deployment ID or revision number.
    :return: Deployment API route.
    :raises ArenaConfigError: No deployment matches the revision number.
    """
    if not is_ulid(deployment) and deployment.isdecimal():
        revision = int(deployment)
        rows = every_row(client, agent_path(agent, "deployments"))
        found = next((row["id"] for row in rows if row["revision"] == revision), None)
        if found is None:
            msg = f"Deployment revision {revision} not found."
            raise ArenaConfigError(msg)
        deployment = found
    return agent_path(agent, "deployments", deployment)


@deployments_group.command("show")
@click.argument("deployment")
@agent_command
@click.pass_obj
def deployments_show(settings: Settings, agent: str, deployment: str) -> None:
    """Show DEPLOYMENT (revision number or ID) and the change that started it."""
    with arena(settings) as client:
        shown = client.request("GET", deployment_path(client, agent, deployment))
    emit_lines(shown, lambda: deployment_lines(shown))


def scale_to_zero_setting(
    _ctx: click.Context, _param: click.Parameter, value: str
) -> dict | None:
    """Turn ``--scale-to-zero`` into the body's setting: ``off`` is null, else 1 to 60 minutes.

    :param value: ``off`` or a number of minutes.
    :return: ``None`` for off, else ``{"idleMinutes": N}``.
    :raises click.BadParameter: Not ``off`` or 1 to 60.
    """
    if value == "off":
        return None
    if value.isdigit() and 1 <= int(value) <= 60:
        return {"idleMinutes": int(value)}
    msg = (
        f"Invalid value {value!r}: expected 'off' or an integer from 1 to 60 (minutes)."
    )
    raise click.BadParameter(msg)


@deployments_group.command("update")
@click.argument("deployment")
@click.option(
    "--scale-to-zero",
    "scale_to_zero",
    required=True,
    callback=scale_to_zero_setting,
    help="Idle timeout in minutes (1 to 60) before releasing compute, or 'off' to disable.",
)
@yes_unneeded_option
@agent_command
@click.pass_obj
def deployments_update(
    settings: Settings, agent: str, deployment: str, scale_to_zero: dict | None
) -> None:
    """Update settings on live DEPLOYMENT (revision number or ID) without creating a new revision."""
    with arena(settings) as client:
        path = deployment_path(client, agent, deployment)
        updated = client.request("PATCH", path, json={"scaleToZero": scale_to_zero})
    said = "Scale to zero is off."
    if scale_to_zero:
        said = f"Scales to zero after {idle_time(scale_to_zero['idleMinutes'])}."
    emit_change(updated, said)


@agent_group.command("metrics")
@click.option(
    "--from",
    "start",
    type=click.DateTime(DATE_FORMATS),
    default=None,
    help="Start time (UTC). Defaults to 24 hours before --to.",
)
@click.option(
    "--to",
    "end",
    type=click.DateTime(DATE_FORMATS),
    default=None,
    help="End time (UTC). Defaults to now.",
)
@click.option(
    "--deployment",
    "deployment_id",
    default=None,
    help="Filter to a single deployment ID. Defaults to all deployments of the agent.",
)
@agent_command
@click.pass_obj
def agent_metrics(
    settings: Settings,
    agent: str,
    start: datetime | None,
    end: datetime | None,
    deployment_id: str | None,
) -> None:
    """Show agent calls, errors, time to first token, and token counts over a time window, along with daily and monthly spend."""
    params = {
        "from": start and rfc3339(start),
        "to": end and rfc3339(end),
        "deploymentId": deployment_id,
    }
    with arena(settings) as client:
        emit_metrics(client.request("GET", agent_path(agent, "metrics"), params=params))


@agent_group.command("managed-usage")
@click.option(
    "--window",
    type=click.Choice(["today", "7d", "30d"]),
    default=None,
    help="Time window to query. Defaults to 7d.",
)
@agent_command
@click.pass_obj
def managed_usage(settings: Settings, agent: str, window: str | None) -> None:
    """Show managed inference calls, tokens, and usage for the agent over a time window."""
    with arena(settings) as client:
        path = agent_path(agent, "managed-usage")
        spent = client.request("GET", path, params={"window": window})
    emit_lines(spent, lambda: managed_usage_lines(spent))


@agent_group.command("rollback", context_settings={"allow_extra_args": True})
@yes_option
@agent_command
@click.pass_obj
def rollback(settings: Settings, agent: str, yes: bool) -> None:
    """Roll back to the previous deployment revision, restoring its model and system prompt."""
    if click.get_current_context().args:
        msg = (
            "rollback takes no revision: it restores the previous one. To serve a "
            "given model version, run 'arena agent deploy --version VERSION'."
        )
        raise click.UsageError(msg)
    confirm(f"Roll back agent {agent_shown()}?", yes)
    with arena(settings) as client:
        path = agent_path(agent, "rollback")
        emit_deployment(client, agent, post_confirming_price(client, path, {}, yes))


@agent_group.group("traces")
def traces_group() -> None:
    """The agent's saved sessions."""


@traces_group.command("list")
@page_options
@click.option(
    "--follow",
    is_flag=True,
    help="Refresh the newest page whenever the agent's traces change, until Ctrl-C.",
)
@agent_command
@click.pass_obj
def traces_list(
    settings: Settings,
    agent: str,
    cursor: str | None,
    page_size: int | None,
    follow: bool,
) -> None:
    """List the agent's trace sessions, ordered by most recent turn first."""
    path = agent_path(agent, "traces")
    with arena(settings) as client:
        page = client.request(
            "GET", path, params={"cursor": cursor, "pageSize": page_size}
        )
        emit_traces(page)
        if not follow:
            return
        try:
            for event in client.events(agent_path(agent, "traces", "stream")):
                if event == "changed":
                    emit_traces(
                        client.request("GET", path, params={"pageSize": page_size})
                    )
        except KeyboardInterrupt:
            return
        msg = "The trace stream closed. Run the command again to reconnect."
        raise ArenaAPIError(msg)


@traces_group.command("show")
@click.argument("session")
@agent_command
@click.pass_obj
def traces_show(settings: Settings, agent: str, session: str) -> None:
    """Show the turns for SESSION."""
    with arena(settings) as client:
        trace = client.request("GET", agent_path(agent, "traces", session))
    if json_output_enabled():
        print_json(trace)
        return
    print_text("\n\n".join(map(message_text, trace["messages"])))


def emit_traces(page: dict) -> None:
    """Print a page of the agent's sessions, and say when the cluster that stores them can't be read.

    :param page: The list route's reply.
    """
    offline = page.get("unreadableCluster")
    if offline and not json_output_enabled():
        print_text(
            f"Cluster {offline['name']} is offline; its stored traces cannot be read.",
            err=True,
        )
        return
    emit_page_rows(page, TRACE_COLUMNS)


@agent_group.group("model-versions")
def model_versions_group() -> None:
    """The agent's model registry: its base model and each run's best and last checkpoints."""


@model_versions_group.command("list")
@click.option(
    "--all",
    "every_kind",
    is_flag=True,
    help="Include all model versions, not only those in the registry.",
)
@page_options
@agent_command
@click.pass_obj
def model_versions_list(
    settings: Settings,
    agent: str,
    every_kind: bool,
    cursor: str | None,
    page_size: int | None,
) -> None:
    """List the agent's registered model versions, or all versions with --all."""
    params = {
        "include": "all" if every_kind else None,
        "cursor": cursor,
        "pageSize": page_size,
    }
    with arena(settings) as client:
        page = client.request("GET", agent_path(agent, "model-versions"), params=params)
    emit_page_rows(page, listed_columns(page["items"]))


@model_versions_group.command("add")
@click.option(
    "--checkpoint",
    "checkpoint_id",
    required=True,
    help="Checkpoint ID to add (from 'arena agent runs checkpoints').",
)
@agent_command
@click.pass_obj
def model_versions_add(settings: Settings, agent: str, checkpoint_id: str) -> None:
    """Add a run's checkpoint to the agent's model registry as a model version."""
    with arena(settings) as client:
        path = agent_path(agent, "checkpoints", checkpoint_id, "registry")
        added = client.request("POST", path)
    emit_change(added, f"Added {added['displayName']} ({added['id']}).")
    print_open(client, agent, "model-version", added["id"])


@model_versions_group.command("show")
@click.argument("model_version")
@agent_command
@click.pass_obj
def model_versions_show(settings: Settings, agent: str, model_version: str) -> None:
    """Show MODEL_VERSION (label or ID), whether in the registry or not."""
    with arena(settings) as client:
        version = model_version_id(client, agent, model_version)
        shown = client.request("GET", agent_path(agent, "model-versions", version))
    emit_lines(shown, lambda: model_version_lines(shown))


@model_versions_group.command("label")
@click.argument("model_version")
@click.argument("label", required=False)
@click.option("--clear", is_flag=True, help="Remove the version's label.")
@agent_command
@click.pass_obj
def model_versions_label(
    settings: Settings,
    agent: str,
    model_version: str,
    label: str | None,
    clear: bool,
) -> None:
    """Assign LABEL (usable in manifests) to MODEL_VERSION (label or ID), or remove its label with --clear."""
    if clear == (label is not None):
        msg = "Specify either LABEL or --clear."
        raise click.UsageError(msg)
    with arena(settings) as client:
        version = model_version_id(client, agent, model_version)
        path = agent_path(agent, "model-versions", version)
        labelled = client.request("PATCH", path, json={"label": label})
    said = f"Labelled {labelled['id']} as {label}."
    if clear:
        said = f"Removed label from {labelled['id']}."
    emit_change(labelled, said)


@model_versions_group.command("remove")
@click.argument("model_version")
@yes_option
@agent_command
@click.pass_obj
def model_versions_remove(
    settings: Settings, agent: str, model_version: str, yes: bool
) -> None:
    """Remove MODEL_VERSION (label or ID) from the registry. It remains visible with 'list --all'."""
    with arena(settings) as client:
        question = "Remove model version {} from the registry?"
        version = confirmed_model_version(client, agent, model_version, question, yes)
        path = agent_path(agent, "model-versions", version)
        removed = client.request("PATCH", path, json={"inRegistry": False})
    emit_change(removed, f"Removed {model_version} from the registry.")


@model_versions_group.command("delete")
@click.argument("model_version")
@yes_option
@agent_command
@click.pass_obj
def model_versions_delete(
    settings: Settings, agent: str, model_version: str, yes: bool
) -> None:
    """Delete MODEL_VERSION (a label or id), and its checkpoint's files once no other version uses them."""
    with arena(settings) as client:
        question = "Delete model version {}? Its files can't be recovered, and a stopped deployment of it can't be started again."
        version = confirmed_model_version(client, agent, model_version, question, yes)
        client.request("DELETE", agent_path(agent, "model-versions", version))
    emit_done(f"Deleted {version}.", deleted=version)


@model_versions_group.command("compare")
@click.argument("model_versions", nargs=-1, required=True)
@click.option(
    "--suite",
    default=None,
    help="Use each version's latest eval from this suite (name only, without :vN).",
)
@agent_command
@click.pass_obj
def model_versions_compare(
    settings: Settings,
    agent: str,
    model_versions: tuple[str, ...],
    suite: str | None,
) -> None:
    """Compare up to three MODEL_VERSIONS (labels or IDs): latest eval, feature check, and serving history."""
    with arena(settings) as client:
        ids = [model_version_id(client, agent, version) for version in model_versions]
        path = agent_path(agent, "model-versions", "compare")
        params = {"ids": ",".join(ids), **given(suite=suite)}
        compared = client.request("GET", path, params=params)
    if json_output_enabled():
        print_json(compared)
        return
    versions = compared["versions"]
    names = [version["version"]["displayName"] for version in versions]
    print_rows(["Fact", *names], compared_rows(versions))


for command in (
    keys_group,
    datasets_group,
    environments_group,
    train,
    runs_group,
    rubric_group,
    prompt_group,
    harness_config_group,
    eval_start,
    eval_group,
    eval_suite_group,
    eval_runs_group,
):
    agent_group.add_command(command)
