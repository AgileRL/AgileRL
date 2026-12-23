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

import click
import httpx

from agilerl import console, error_console
from agilerl.choices import (
    HOSTED,
    is_ulid,
    manifest_create,
    manifest_settings,
    rename_body,
    rfc3339,
    settings_patch_from_cli,
)
from agilerl.cli_agent_evals import emit_eval_view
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
    arena,
    call,
    chosen_agent,
    confirm,
    confirmed,
    emit_deployment,
    emit_page,
    emit_page_rows,
    file_option,
    follow_deployment,
    model_version_id,
    page_options,
    post_confirming_price,
    read_manifest,
    yes_option,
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
from agilerl.cli_train import runs_group, train
from agilerl.client import ArenaClient, http_timeout, response_error
from agilerl.config import current_agent, save_agent, write_private_text
from agilerl.exceptions import (
    ArenaAPIError,
    ArenaAuthError,
    ArenaConfigError,
    ArenaError,
    ArenaRouteMissingError,
)
from agilerl.harness_connect import (
    AGENT_KEY_ENV,
    HARNESSES,
    OWN_CLUSTER,
    env_lines,
    harness_setup,
)
from agilerl.output import (
    emit_change,
    emit_done,
    emit_lines,
    emit_result,
    emit_rows,
    json_output_enabled,
    print_json,
    print_text,
)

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
    """Agents: each has one URL and holds its data, runs, checkpoints and evals."""


@agent_group.command("create")
@file_option
@click.option(
    "--system-prompt",
    "system_prompt",
    type=EXISTING_FILE,
    default=None,
    help="File whose text is the agent's system prompt, its prompt 'default'.",
)
@click.option(
    "--version",
    "model_version",
    default=None,
    help="Start from this checkpoint model version, in place of model.base: its id, or a label of the current agent's. With neither, Arena's default model.",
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
    """Create an agent from an agent manifest (-f), on model.base or --version.

    A serving block says where it serves. With model.base and no serving block, the agent is a draft that nothing answers.
    With neither, it serves Arena's default model on managed inference at once, billed per token.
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
    save_agent(created["id"])
    lines = [f"Created {created['name']}. It is now the current agent."]
    if created["url"]:
        lines.append(f"URL: {created['url']}")
    if created["firstDeployment"]:
        lines.append("Next: arena agent keys create")
    emit_change(created, "\n".join(lines))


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
        msg = f"{version!r} is not a model version id, and there is no current agent whose labels to look it up in."
        raise ArenaConfigError(
            msg,
            cli_hint="Give the version's id, or pick its agent with 'arena agent use'.",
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
    """List your organization's agents; `arena agent summary` adds their calls and spend."""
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
    help="Rows by name (the default) or most recently active first.",
)
@click.pass_obj
def agent_summary(
    settings: Settings, cursor: str | None, page_size: int | None, sort: str | None
) -> None:
    """Your organization's agents as the Overview and Agents pages show them: calls today, the last 7 days' calls, spend this month and what needs attention."""
    with arena(settings) as client:
        summary = client.request(
            "GET",
            "agents/summary",
            params={"cursor": cursor, "pageSize": page_size, "sort": sort},
        )
    if json_output_enabled():
        emit_result(summary)
        return
    emit_lines(summary, lambda: tiles_lines(summary["tiles"]))
    click.echo()
    emit_page_rows(summary["agents"], SUMMARY_COLUMNS)
    attention = summary["attention"]
    if attention["items"]:
        click.echo("\nNeeds attention:")
        emit_rows(attention, attention["items"], ATTENTION_COLUMNS)
    if attention["hasMore"]:
        console.print("More items need attention than these.")


@agent_group.command("show")
@click.argument("agent", required=False)
@agent_option
@click.pass_obj
def agent_show(settings: Settings, agent: str | None, agent_flag: str | None) -> None:
    """Show AGENT, else the current agent, and its live deployment: version, compute and state."""
    if agent is not None and agent_flag is not None:
        msg = "Give AGENT or --agent, not both."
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
    help="A file of only limits and traces blocks (traces.pii_redaction, traces.pii_entity_types, traces.session_idle_minutes, traces.record); a flag wins over it for the same field.",
)
@click.option(
    "--spend-cap",
    type=click.FloatRange(min=0),
    default=None,
    help="Most USD the agent's calls may cost per calendar month (UTC).",
)
@click.option("--no-spend-cap", is_flag=True, help="Clear the spend cap.")
@click.option(
    "--rate-limit",
    type=click.IntRange(min=1),
    default=None,
    help="Most calls per minute.",
)
@click.option("--no-rate-limit", is_flag=True, help="Clear the rate limit.")
@click.option(
    "--pii-redaction/--no-pii-redaction",
    default=None,
    help="Redact personal data from saved traces, or stop.",
)
@click.option(
    "--pii-entity-type",
    "pii_entity_types",
    multiple=True,
    help="Entity type to redact when PII redaction is on (repeat or comma-separate, e.g. EMAIL,PHONE).",
)
@click.option(
    "--all-pii-entity-types",
    is_flag=True,
    help="Redact all PII entity types (the default).",
)
@click.option(
    "--harness",
    default=None,
    help="The harness that labels the served agent's traffic and traces (see 'arena harnesses list'); training and evals don't use it: name theirs per run with --harness.",
)
@click.option("--no-harness", is_flag=True, help="Clear the serving harness label.")
@click.option(
    "--session-idle-minutes",
    type=click.IntRange(1, 1440),
    default=None,
    help="Minutes with no new call before a trace session ends; applies to new sessions.",
)
@click.option(
    "--default-session-idle",
    is_flag=True,
    help="Use the trace service's default session idle timeout (30 minutes unless the lane sets its own).",
)
@click.option(
    "--record-traces/--no-record-traces",
    default=None,
    help="Save new calls as traces, or stop; traces already saved stay and can still be copied.",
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
    """Show the agent's spend cap, rate limit, PII redaction, serving harness label, session idle timeout and trace recording; with flags or -f, change them. Owners and admins change the cap and limit."""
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
            confirm("Turn off PII redaction? New traces keep personal data.", yes)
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
        return f"Raise the spend cap from ${current:g} to ${new:g} a month?"
    return None


@agent_group.command("rename")
@click.argument("name")
@click.option(
    "--slug",
    default=None,
    help="The agent's short name in lists and the CLI. The URL doesn't change.",
)
@agent_command
@click.pass_obj
def agent_rename(settings: Settings, agent: str, name: str, slug: str | None) -> None:
    """Rename the agent to NAME."""
    with arena(settings) as client:
        renamed = client.request(
            "PATCH", agent_path(agent), json=rename_body(name, slug)
        )
    emit_change(renamed, f"Renamed to {renamed['name']}.")


@agent_group.command("archive")
@yes_option
@agent_command
@click.pass_obj
def agent_archive(settings: Settings, agent: str, yes: bool) -> None:
    """Archive the agent: it stops serving and is hidden."""
    confirm(f"Archive agent {agent}?", yes)
    with arena(settings) as client:
        archived = client.request("POST", agent_path(agent, "archive"))
    emit_change(archived, f"Archived {archived['name']}.")


@agent_group.command("use")
@click.argument("agent")
@click.pass_obj
def agent_use(settings: Settings, agent: str) -> None:
    """Make AGENT the agent later commands act on: an id, or a name looked up now and saved as its id."""
    with arena(settings) as client:
        found = agent_id(client, agent)
    save_agent(found)
    emit_done(
        f"Current agent: {agent if found == agent else f'{agent} ({found})'}.",
        currentAgentId=found,
    )


@agent_group.command("endpoint")
@agent_command
@click.pass_obj
def agent_endpoint(settings: Settings, agent: str) -> None:
    """Print the agent's URL and how to call it with an OpenAI client and an agent key."""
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
        msg = "This agent has no deployment, so nothing answers its calls. Run 'arena agent deploy' first."
        raise ArenaConfigError(msg)
    return view.get("url") or client.base_url


@agent_group.command("chat")
@click.argument("message")
@click.option(
    "--key",
    default=None,
    help=f"An agent key; else {AGENT_KEY_ENV}. Make one with 'arena agent keys create' or on the agent's Agent keys tab in the Arena UI; a CLI key won't work.",
)
@agent_command
@click.pass_obj
def agent_chat(settings: Settings, agent: str, message: str, key: str | None) -> None:
    """Send MESSAGE to the agent with an agent key, and print its reply."""
    token = key or os.environ.get(AGENT_KEY_ENV)
    if not token:
        msg = (
            f"Pass --key or set {AGENT_KEY_ENV} to an agent key. Make one with "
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
            msg = f"The agent key was refused. Check --key or {AGENT_KEY_ENV}; it must be this agent's key, not a CLI key."
            raise ArenaAuthError(msg)
        if response.is_error:
            raise response_error(response.status_code, response.text)
    console.print(response.json()["choices"][0]["message"]["content"], markup=False)


@agent_group.command("connect")
@click.argument("harness", type=click.Choice(sorted(HARNESSES)))
@click.option(
    "--key", default=None, help=f"The agent key to use; else {AGENT_KEY_ENV}."
)
@click.option(
    "--new-key",
    is_flag=True,
    help="Make a key through a browser sign-in, as 'arena agent keys create' does, and use it.",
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
    show_default="powershell on Windows, else sh",
    help="The shell the env file is for.",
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
    """Set HARNESS, a local coding agent, up to call the agent: print its env lines and config files, or --write them."""
    if new_key and key:
        msg = "Give --key or --new-key, not both."
        raise click.UsageError(msg)
    key = key or os.environ.get(AGENT_KEY_ENV)
    if key and not new_key and not key.startswith(AGENT_KEY_PREFIX):
        msg = f"An agent key starts {AGENT_KEY_PREFIX}; this isn't one (a CLI key won't work)."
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
        if key:
            check_agent_key(url, key, harness, settings.timeout)
    folder = Path.home() / ".arena" / "harnesses" / view["slug"] / harness
    setup = harness_setup(harness, url, folder, key)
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
    for note in connect_notes(harness, view, key):
        error_console.print(note, markup=False, soft_wrap=True)


def connect_notes(harness: str, view: dict, key: str | None) -> list[str]:
    """What connect tells the user on stderr after its output.

    :param harness: A name in :data:`HARNESSES`.
    :param view: ``GET agents/{id}``.
    :param key: The agent key given or made, or ``None``.
    :return: The notes, in order.
    """
    notes = []
    if not key:
        notes.append(
            f"No key given, so it is unchecked: set {AGENT_KEY_ENV} to an agent key "
            "('arena agent keys create') before sourcing the env lines."
        )
    variable = HARNESSES[harness].home_variable
    if variable:
        notes.append(
            f"While {variable} is set, {harness} doesn't see your own history and settings."
        )
    if (view.get("deployment") or {}).get("servingMode") == "byoc":
        notes.append(f"Warning: {OWN_CLUSTER}")
    if shutil.which(HARNESSES[harness].command) is None:
        notes.append(
            f"Warning: {HARNESSES[harness].command} isn't on PATH. Install it: {HARNESSES[harness].install}"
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
    msg = f"{name} can't take deploys. Compute that can: {names}."
    raise ArenaConfigError(msg, cli_hint="Run 'arena compute' to see it.")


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
    if (model_version is None) == (base_model is None):
        msg = "Give --version or --base-model" + (
            "." if model_version is None else ", not both."
        )
        raise click.UsageError(msg)
    if base_model is not None:
        return {"baseModel": base_model}
    return {"modelVersionId": model_version_id(client, agent, model_version)}


base_model_option = click.option(
    "--base-model",
    default=None,
    help="Serve a catalog model instead, by Hugging Face id, e.g. Qwen/Qwen3.6-35B-A3B.",
)

prompt_option = click.option(
    "--prompt",
    default=None,
    help="System prompt to serve, NAME or NAME:vN; default: the live deployment's, none on a first one.",
)


@agent_group.command("deploy")
@prompt_option
@click.option(
    "--version",
    "model_version",
    default=None,
    help="The model version to serve (its label or id); give this or --base-model.",
)
@base_model_option
@click.option(
    "--compute",
    default=None,
    help="hosted, or one of your organization's clusters; default: managed for a base model offered so, else hosted.",
)
@click.option(
    "--resource-class",
    default=None,
    help=(
        "Optional on GPUs. Without --gpu-type or --resource-class, Arena keeps "
        "the live class on the same compute or picks the cheapest one that fits. "
        "Run 'arena compute show hosted' to list hosted classes."
    ),
)
@click.option(
    "--gpu-type",
    default=None,
    help="Serve on this GPU type, e.g. l4, instead of a class: Arena picks the fewest GPUs of it that fit.",
)
@click.option(
    "--max-context-length",
    type=click.IntRange(min=1),
    default=None,
    help=(
        "Optional context limit in tokens. On a first GPU deployment, Arena sizes "
        "the engine for the base model's full context unless you set a smaller limit. "
        "A swap can reuse the live engine."
    ),
)
@click.option(
    "--eval-run",
    "eval_run_id",
    default=None,
    help="On a swap, the eval run it comes from. Default: the version's latest finished eval.",
)
@click.option(
    "--scale-to-zero",
    "scale_to_zero",
    type=click.IntRange(1, 60),
    default=None,
    help="Release the machines after this many idle minutes (1 to 60); the next call wakes the agent. Dedicated GPUs only.",
)
@click.option(
    "--quote",
    "quote_only",
    is_flag=True,
    help="Print what the deploy bills an hour; never starts it, also with --yes.",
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
    """Serve a model version or a catalog model behind the agent's URL: its first deployment, or a swap of the live one."""
    with arena(settings) as client:
        # Only a cluster's name needs the compute list, to find its id.
        listed = [] if compute in (None, HOSTED) else client.request("GET", "compute")
        body = deploy_body(
            served_model(client, agent, model_version, base_model),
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
        if quote_only:
            quote = client.request("POST", f"{path}/quote", json=body)
            emit_done(f"This deploy bills {billed(quote)}.", **quote)
            return
        if not yes:
            body = confirm_deploy(
                client, path, body, f"Deploy {model_version or base_model} on {agent}"
            )
        reply = post_confirming_price(client, path, body, yes)
    emit_deployment(agent, reply)


def billed(quote: dict) -> str:
    """A deploy's price as a sentence ends with it.

    :param quote: ``POST deployments/quote``.
    :return: Such as ``$3.6 an hour on l4x1``.
    """
    price = quote["pricePerHourUsd"]
    if price is None:
        return "no hourly price"
    return f"${price:g} an hour on {quote['resourceClassName']}"


def confirm_deploy(client: ArenaClient, path: str, body: dict, deploy: str) -> dict:
    """Ask to go ahead with a deploy, naming its hourly price when Arena can quote it.

    :param client: The client.
    :param path: The agent's ``deployments`` route.
    :param body: The deploy's body.
    :param deploy: What it does, for the question.
    :return: The body, confirming the price the user agreed to.
    """
    try:
        quote = client.request("POST", f"{path}/quote", json=body)
    except ArenaRouteMissingError:
        # An Arena server without the route names the price when the deploy is sent.
        confirm(f"{deploy}?", yes=False)
        return body
    confirm(f"{deploy}? It bills {billed(quote)}.", yes=False)
    price = quote["pricePerHourUsd"]
    return body if price is None else confirmed(body, price)


@agent_group.command("stop")
@yes_option
@agent_command
@click.pass_obj
def stop(settings: Settings, agent: str, yes: bool) -> None:
    """Stop serving. The URL answers again after 'arena agent start'."""
    confirm(f"Stop serving agent {agent}?", yes)
    with arena(settings) as client:
        stopping = client.request(
            "POST", agent_path(agent, "deployments", "current", "stop")
        )
    emit_done(
        f"Stopping revision {stopping['revision']}. 'arena agent start --agent {agent}' serves it again.",
        **stopping,
    )


@agent_group.command("start")
@yes_option
@agent_command
@click.pass_obj
def start(settings: Settings, agent: str, yes: bool) -> None:
    """Serve the stopped deployment again. On GPUs, confirm the hourly price it bills."""
    path = agent_path(agent, "deployments", "current", "start")
    with arena(settings) as client:
        starting = post_confirming_price(client, path, {}, yes)
    emit_done(
        f"Starting revision {starting['revision']}. {follow_deployment(agent, starting['id'])}",
        **starting,
    )


@agent_group.group("deployments")
def deployments_group() -> None:
    """The agent's deployment revisions."""


DEPLOYMENT_COLUMNS = [
    "revision",
    "phase",
    "version",
    "servingMode",
    "compute",
    "served",
    "started",
    "by",
    "replaced",
    "evalRun",
    "featureCheck",
    "id",
]


def change_fields(deployment: dict) -> dict:
    """How a deployment revision started, as its row shows it: first deploy, deploy, rollback or prompt change, who, what it replaced, its eval and feature check.

    :param deployment: The revision; its ``change`` is ``None`` for a first deploy.
    :return: ``started``, and for a change ``by``, ``replaced``, ``evalRun`` and ``featureCheck``.
    """
    change = deployment["change"]
    if change is None:
        return {"started": "first deploy"}
    check = change["featureCheck"]
    started = change["action"]
    if started == "prompt":
        started = f"prompt {deployment['promptReference'] or 'removed'}"
    return {
        "started": started,
        "by": (change["by"] or {}).get("email"),
        "replaced": change["fromModelVersionLabel"] or change["fromModelVersionId"],
        "evalRun": change["evalRunId"],
        "featureCheck": None if check is None else feature_check_text(check),
    }


def feature_check_text(check: dict) -> str:
    """A deployment change's feature check as one cell: ok, or what callers lost.

    :param check: The change's ``featureCheck``.
    :return: ``ok``, or the features callers lose, such as ``loses images``.
    """
    if check["ok"]:
        return "ok"
    return f"loses {', '.join(check['warnings'])}"


def deployment_row(deployment: dict) -> dict:
    """One revision of ``deployments list``: what it serves, where, and the change that started it.

    :param deployment: A ``DeploymentRevisionView``.
    :return: The row.
    """
    return {
        "revision": deployment["revision"],
        "phase": deployment["phase"],
        "version": deployment["managedModel"] or deployment["modelVersionId"],
        "servingMode": deployment["servingMode"],
        "compute": deployment["compute"],
        "served": deployment["served"],
        "id": deployment["id"],
        **change_fields(deployment),
    }


@deployments_group.command("list")
@page_options
@agent_command
@click.pass_obj
def deployments_list(
    settings: Settings, agent: str, cursor: str | None, page_size: int | None
) -> None:
    """List the agent's deployment revisions, newest first: what each serves, and how it started, who started it, the version it replaced, its eval and feature check."""
    with arena(settings) as client:
        page = client.request(
            "GET",
            agent_path(agent, "deployments"),
            params={"cursor": cursor, "pageSize": page_size},
        )
    emit_page(page, "items", deployment_row, DEPLOYMENT_COLUMNS)


@deployments_group.command("show")
@click.argument("deployment_id")
@agent_command
@click.pass_obj
def deployments_show(settings: Settings, agent: str, deployment_id: str) -> None:
    """Show one deployment revision and the change that started it."""
    with arena(settings) as client:
        deployment = client.request(
            "GET", agent_path(agent, "deployments", deployment_id)
        )
    if json_output_enabled():
        emit_result(deployment)
        return
    shown = {key: value for key, value in deployment.items() if key != "change"}
    emit_result({**shown, **change_fields(deployment)})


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
    msg = f"{value!r} is not 'off' or a number of minutes from 1 to 60."
    raise click.BadParameter(msg)


@deployments_group.command("update")
@click.argument("deployment_id")
@click.option(
    "--scale-to-zero",
    "scale_to_zero",
    required=True,
    callback=scale_to_zero_setting,
    help="Idle minutes (1 to 60) before the machines are released, or 'off'.",
)
@agent_command
@click.pass_obj
def deployments_update(
    settings: Settings, agent: str, deployment_id: str, scale_to_zero: dict | None
) -> None:
    """Change a live deployment's settings without a new revision."""
    call(
        settings,
        "PATCH",
        agent_path(agent, "deployments", deployment_id),
        json={"scaleToZero": scale_to_zero},
    )


@agent_group.command("metrics")
@click.option(
    "--from",
    "start",
    type=click.DateTime(DATE_FORMATS),
    default=None,
    help="Start, UTC. Default: 24 h before --to.",
)
@click.option(
    "--to",
    "end",
    type=click.DateTime(DATE_FORMATS),
    default=None,
    help="End, UTC. Default: now.",
)
@click.option(
    "--deployment",
    "deployment_id",
    default=None,
    help="One deployment's id. Default: every deployment of the agent.",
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
    """Show the agent's calls, errors, time to first token and tokens over a window, and its spend today and this month."""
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
    help="How far back to look. Default: 7d.",
)
@agent_command
@click.pass_obj
def managed_usage(settings: Settings, agent: str, window: str | None) -> None:
    """Show the calls, tokens and usage of the agent's managed inference over a window."""
    with arena(settings) as client:
        path = agent_path(agent, "managed-usage")
        spent = client.request("GET", path, params={"window": window})
    emit_lines(spent, lambda: managed_usage_lines(spent))


@agent_group.command("rollback")
@yes_option
@agent_command
@click.pass_obj
def rollback(settings: Settings, agent: str, yes: bool) -> None:
    """Serve the previous deployment revision again, with its model and prompt."""
    confirm(f"Roll agent {agent} back?", yes)
    with arena(settings) as client:
        emit_deployment(
            agent, post_confirming_price(client, agent_path(agent, "rollback"), {}, yes)
        )


@agent_group.group("traces")
def traces_group() -> None:
    """The agent's saved sessions."""


@traces_group.command("list")
@page_options
@click.option(
    "--follow",
    is_flag=True,
    help="Then list the newest page again each time the agent's traces change, until Ctrl-C.",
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
    """List the agent's sessions, newest last turn first."""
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
        msg = "The trace stream closed; run it again."
        raise ArenaAPIError(msg)


@traces_group.command("show")
@click.argument("session")
@agent_command
@click.pass_obj
def traces_show(settings: Settings, agent: str, session: str) -> None:
    """Show one session's turns."""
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
            f"Cluster {offline['name']} is offline, so the traces it stores can't be read now.",
            err=True,
        )
        return
    emit_page_rows(page, TRACE_COLUMNS)


# displayName first: the name the web app gives each version too.
MODEL_VERSION_COLUMNS = [
    "displayName",
    "id",
    "kind",
    "baseModel",
    "checkpoint",
    "trainedOn",
    "live",
    "latestEval",
]


@agent_group.group("model-versions")
def model_versions_group() -> None:
    """The agent's model registry: its base model and each run's best and last checkpoints."""


@model_versions_group.command("list")
@click.option(
    "--all",
    "every_kind",
    is_flag=True,
    help="Every kind of version, not only the registry's.",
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
    """List the agent's model versions: the registry's, or with --all every one."""
    params = {
        "include": "all" if every_kind else None,
        "cursor": cursor,
        "pageSize": page_size,
    }
    with arena(settings) as client:
        page = client.request("GET", agent_path(agent, "model-versions"), params=params)
    emit_page(page, "items", columns=MODEL_VERSION_COLUMNS)


@model_versions_group.command("add")
@click.option(
    "--checkpoint",
    "checkpoint_id",
    required=True,
    help="The checkpoint to add (its id, from 'runs checkpoints').",
)
@agent_command
@click.pass_obj
def model_versions_add(settings: Settings, agent: str, checkpoint_id: str) -> None:
    """Add a run's checkpoint to the agent's model registry as a model version."""
    call(settings, "POST", agent_path(agent, "checkpoints", checkpoint_id, "registry"))


@model_versions_group.command("show")
@click.argument("model_version")
@agent_command
@click.pass_obj
def model_versions_show(settings: Settings, agent: str, model_version: str) -> None:
    """Show MODEL_VERSION (a label or id), in or out of the registry."""
    with arena(settings) as client:
        version = model_version_id(client, agent, model_version)
        emit_result(client.request("GET", agent_path(agent, "model-versions", version)))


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
    """Give MODEL_VERSION (a label or id) the label LABEL, which manifests can name, or remove its label with --clear."""
    if clear == (label is not None):
        msg = "Give either LABEL or --clear."
        raise click.UsageError(msg)
    with arena(settings) as client:
        version = model_version_id(client, agent, model_version)
        path = agent_path(agent, "model-versions", version)
        emit_result(client.request("PATCH", path, json={"label": label}))


@model_versions_group.command("remove")
@click.argument("model_version")
@yes_option
@agent_command
@click.pass_obj
def model_versions_remove(
    settings: Settings, agent: str, model_version: str, yes: bool
) -> None:
    """Take MODEL_VERSION (a label or id) out of the registry; 'list --all' still shows it."""
    with arena(settings) as client:
        version = model_version_id(client, agent, model_version)
        confirm(f"Remove model version {model_version} from the registry?", yes)
        path = agent_path(agent, "model-versions", version)
        emit_result(client.request("PATCH", path, json={"inRegistry": False}))


@model_versions_group.command("compare")
@click.argument("model_versions", nargs=-1, required=True)
@agent_command
@click.pass_obj
def model_versions_compare(
    settings: Settings, agent: str, model_versions: tuple[str, ...]
) -> None:
    """Compare up to three MODEL_VERSIONS (labels or ids): latest eval, feature check and serving history."""
    with arena(settings) as client:
        ids = [model_version_id(client, agent, version) for version in model_versions]
        path = agent_path(agent, "model-versions", "compare")
        emit_eval_view(client.request("GET", path, params={"ids": ",".join(ids)}))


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
