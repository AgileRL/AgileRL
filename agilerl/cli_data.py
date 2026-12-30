# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""What an agent trains and is scored with: environments, rubrics, prompts and harness configs; datasets are in ``cli_datasets``."""

from __future__ import annotations

import json
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import click

from agilerl.choices import name_description_patch
from agilerl.cli_common import (
    Settings,
    agent_command,
    agent_id,
    agent_names,
    agent_path,
    arena,
    confirm,
    emit_deployment,
    emit_page_rows,
    page_options,
    paged_id,
    post_confirming_price,
    suggested,
    unshare,
    yes_option,
)
from agilerl.cli_data_views import (
    FILE_VERSION_COLUMNS,
    JUDGE_COLUMNS,
    check_failure,
    environment_columns,
    environment_lines,
    environment_version_columns,
    environment_version_lines,
    file_columns,
    file_heading,
    refusal,
)
from agilerl.client import ArenaClient, segment
from agilerl.env_versions import image_command, upload_files, version_body
from agilerl.exceptions import ArenaError
from agilerl.output import (
    JSON_OUTPUT_META_KEY,
    Lines,
    emit_change,
    emit_done,
    emit_lines,
    emit_rows,
    json_output_enabled,
    print_json,
    print_text,
)
from agilerl.web_links import print_open

EXISTING_FILE = click.Path(exists=True, dir_okay=False, path_type=Path)


@click.group("environments")
def environments_group() -> None:
    """Manage the agent's versioned environments. ENV and VERSION accept a name or ID."""


def environment_path(client: ArenaClient, agent: str, env: str) -> str:
    """One environment's route, from its name or id.

    :param client: The client.
    :param agent: The agent's id.
    :param env: The environment's name or id.
    :return: The path.
    """
    return agent_path(agent, "environments", environment_id(client, agent, env))


def environment_id(client: ArenaClient, agent: str, env: str) -> str:
    """One environment's id, from its name or id.

    :param client: The client.
    :param agent: The agent's id.
    :param env: The environment's name or id.
    :return: The id.
    """
    root = agent_path(agent, "environments")
    # Archived environments stay readable, so the lookup includes them.
    return paged_id(
        client, root, env, "name", "environment", {"includeArchived": "true"}
    )


def version_id(client: ArenaClient, env_path: str, version: str) -> str:
    """A version's id, from its name or id.

    :param client: The client.
    :param env_path: The environment's route.
    :param version: The version's name or id.
    :return: The id.
    """
    path = f"{env_path}/versions"
    # Archived and Failed versions stay readable, so the lookup includes them.
    params = {"includeArchived": "true", "includeFailed": "true"}
    return paged_id(client, path, version, "versionName", "version", params)


def env_version_path(
    client: ArenaClient, agent: str, env: str, version: str, *parts: str
) -> str:
    """One environment version's route, or its *parts*, from the names or ids of both.

    :param client: The client.
    :param agent: The agent's id.
    :param env: The environment's name or id.
    :param version: The version's name or id.
    :param parts: The route's segments under the version, if any.
    :return: The path.
    """
    env_id = environment_id(client, agent, env)
    found = version_id(client, agent_path(agent, "environments", env_id), version)
    return agent_path(agent, "environments", env_id, "versions", found, *parts)


@environments_group.command("list")
@click.option("--include-archived", is_flag=True, help="Include archived environments.")
@page_options
@agent_command
@click.pass_obj
def env_list(
    settings: Settings,
    agent: str,
    include_archived: bool,
    cursor: str | None,
    page_size: int | None,
) -> None:
    """List the agent's environments."""
    params = {
        "includeArchived": str(include_archived).lower(),
        "cursor": cursor,
        "pageSize": page_size,
    }
    with arena(settings) as client:
        page = client.request(
            "GET",
            agent_path(agent, "environments"),
            params=params,
        )
    emit_page_rows(page, environment_columns(page["items"]))


@environments_group.command("show")
@click.argument("env")
@agent_command
@click.pass_obj
def env_show(settings: Settings, agent: str, env: str) -> None:
    """Show environment ENV."""
    with arena(settings) as client:
        path = environment_path(client, agent, env)
        view = client.request("GET", path)
        emit_lines(view, lambda: shown_environment_lines(client, path, view))


def shown_environment_lines(client: ArenaClient, path: str, view: dict) -> Lines:
    """What ``arena agent environments show`` shows.

    :param client: The client.
    :param path: The environment's route.
    :param view: Arena's ``EnvironmentView``.
    :return: The lines, with the names of its current version and of the agents it is shared with.
    """
    version = view["currentVersionId"]
    if version:
        # The id stands in for a name that can't be read.
        with suppress(ArenaError):
            current = client.request("GET", f"{path}/versions/{version}")
            version = current["versionName"]
    names = agent_names(client) if view["sharedWith"] else {}
    return environment_lines(view, version, names)


@environments_group.command("create")
@click.argument("name")
@click.option("--description", default=None, help="Environment description.")
@click.option(
    "--multi-agent", is_flag=True, help="Multiple agents act in this environment."
)
@agent_command
@click.pass_obj
def env_create(
    settings: Settings,
    agent: str,
    name: str,
    description: str | None,
    multi_agent: bool,
) -> None:
    """Create environment NAME with no initial versions."""
    body = {"name": name, "description": description, "multiAgent": multi_agent}
    with arena(settings) as client:
        created = client.request("POST", agent_path(agent, "environments"), json=body)
    add = suggested("environments", "versions", "add", created["name"], "VERSION")
    emit_change(created, f"Created {created['name']}.\nNext: {add}")
    print_open(client, agent, "environment", created["id"])


@environments_group.command("update")
@click.argument("env")
@click.option("--name", default=None, help="The environment's new name.")
@click.option("--description", default=None, help="Its new description.")
@agent_command
@click.pass_obj
def env_update(
    settings: Settings,
    agent: str,
    env: str,
    name: str | None,
    description: str | None,
) -> None:
    """Rename environment ENV or change its description."""
    body = name_description_patch(name, description)
    with arena(settings) as client:
        path = environment_path(client, agent, env)
        updated = client.request("PATCH", path, json=body)
    emit_change(updated, f"Updated {updated['name']}.")


@environments_group.command("archive")
@click.argument("env")
@yes_option
@agent_command
@click.pass_obj
def env_archive(settings: Settings, agent: str, env: str, yes: bool) -> None:
    """Archive environment ENV. Cannot be restored; the name cannot be reused."""
    confirm(
        f"Archive environment {env}? Cannot be restored; the name cannot be reused.",
        yes,
    )
    with arena(settings) as client:
        client.request("POST", f"{environment_path(client, agent, env)}/archive")
    emit_done(f"Archived {env}.", archived=env)


@environments_group.command("share")
@click.argument("env")
@click.option("--to", "to_agent", required=True, help="The agent to share it with.")
@click.option(
    "--as",
    "as_name",
    default=None,
    help="Name for the environment in the target agent.",
)
@agent_command
@click.pass_obj
def env_share(
    settings: Settings, agent: str, env: str, to_agent: str, as_name: str | None
) -> None:
    """Share environment ENV (all versions) by link with another agent in your organization."""
    with arena(settings) as client:
        path = f"{environment_path(client, agent, env)}/share"
        body = {"toAgentId": agent_id(client, to_agent), "name": as_name}
        shared = client.request("POST", path, json=body)
    emit_change(shared, f"Shared {env}.")
    print_open(client, body["toAgentId"], "environment", shared["id"])


@environments_group.command("unshare")
@click.argument("env")
@click.option(
    "--from",
    "from_agent",
    default=None,
    help="Agent to stop sharing the environment with (default: current agent).",
)
@yes_option
@agent_command
@click.pass_obj
def env_unshare(
    settings: Settings, agent: str, env: str, from_agent: str | None, yes: bool
) -> None:
    """Stop sharing environment ENV with an agent; the owning agent retains it."""
    with arena(settings) as client:
        item_id = environment_id(client, agent, env)
        unshare(client, agent, "environments", item_id, env, from_agent, yes)


@environments_group.command("set-current")
@click.argument("env")
@click.argument("version")
@agent_command
@click.pass_obj
def env_set_current(settings: Settings, agent: str, env: str, version: str) -> None:
    """Set VERSION as the current version of environment ENV."""
    with arena(settings) as client:
        path = environment_path(client, agent, env)
        body = {"versionId": version_id(client, path, version)}
        changed = client.request("PUT", f"{path}/current-version", json=body)
    emit_change(changed, f"{version} is now the current version of {env}.")


@environments_group.group("versions")
def env_versions_group() -> None:
    """Manage environment versions."""


@env_versions_group.command("list")
@click.argument("env")
@click.option("--include-archived", is_flag=True, help="Include archived versions.")
@click.option(
    "--include-failed/--hide-failed",
    default=True,
    help="Include or hide versions whose check failed (default: include).",
)
@page_options
@agent_command
@click.pass_obj
def env_versions_list(
    settings: Settings,
    agent: str,
    env: str,
    include_archived: bool,
    include_failed: bool,
    cursor: str | None,
    page_size: int | None,
) -> None:
    """List versions of environment ENV, including those whose check failed, with each version's check state (checkState) and training refusal reason (trainingRefusal)."""
    params = {
        "cursor": cursor,
        "pageSize": page_size,
        "includeArchived": "true" if include_archived else None,
        "includeFailed": "true" if include_failed else None,
    }
    with arena(settings) as client:
        path = environment_path(client, agent, env)
        page = client.request("GET", f"{path}/versions", params=params)
        # Only the table marks the current version.
        current = (
            None
            if json_output_enabled()
            else client.request("GET", path)["currentVersionId"]
        )
    emit_page_rows(page, environment_version_columns(current))


@env_versions_group.command("show")
@click.argument("env")
@click.argument("version")
@agent_command
@click.pass_obj
def env_versions_show(settings: Settings, agent: str, env: str, version: str) -> None:
    """Show version VERSION of environment ENV."""
    with arena(settings) as client:
        path = env_version_path(client, agent, env, version)
        view = client.request("GET", path)
    emit_lines(view, lambda: environment_version_lines(view))


@env_versions_group.command("rebuild-image")
@click.argument("env")
@click.argument("version")
@click.option(
    "--compute",
    default=None,
    help="Target compute ('hosted' or a cluster name); default: all unbuilt targets.",
)
@yes_option
@agent_command
@click.pass_obj
def env_versions_rebuild_image(
    settings: Settings,
    agent: str,
    env: str,
    version: str,
    compute: str | None,
    yes: bool,
) -> None:
    """Rebuild the sandbox image for pip or upload version VERSION where it failed or is missing."""
    with arena(settings) as client:
        path = env_version_path(client, agent, env, version, "sandbox-image")
        confirm(f"Rebuild the sandbox image for version {version}?", yes)
        rebuilt = client.request("POST", path, params={"compute": compute})
    emit_change(rebuilt, f"Rebuilding the sandbox image for version {version}.")
    print_open(client, agent, "environment", rebuilt["environmentId"])


@env_versions_group.command("delete")
@click.argument("env")
@click.argument("version")
@yes_option
@agent_command
@click.pass_obj
def env_versions_delete(
    settings: Settings, agent: str, env: str, version: str, yes: bool
) -> None:
    """Delete version VERSION of environment ENV."""
    confirm(f"Delete version {version} of environment {env}?", yes)
    with arena(settings) as client:
        client.request("DELETE", env_version_path(client, agent, env, version))
    emit_done(f"Deleted {version}.", deleted=version)


@env_versions_group.command("archive")
@click.argument("env")
@click.argument("version")
@yes_option
@agent_command
@click.pass_obj
def env_versions_archive(
    settings: Settings, agent: str, env: str, version: str, yes: bool
) -> None:
    """Archive version VERSION of environment ENV. It cannot be used for training but remains readable."""
    with arena(settings) as client:
        path = env_version_path(client, agent, env, version, "archive")
        confirm(
            f"Archive version {version} of {env}? It cannot be used for training.",
            yes,
        )
        archived = client.request("POST", path)
    emit_change(archived, f"Archived {version}.")


def emit_new_version(
    client: ArenaClient, agent: str, created: dict, said: str, env: str
) -> None:
    """Print the environment version a command made, the command that shows it and its environment's link.

    :param client: The client.
    :param agent: The agent's id.
    :param created: Arena's ``VersionView``.
    :param said: What the command did, before the version's name.
    :param env: The version's environment, as the user named it.
    """
    name = created["versionName"]
    show = suggested("environments", "versions", "show", env, name)
    emit_change(created, f"{said} {name}.\nNext: {show}")
    print_open(client, agent, "environment", created["environmentId"])
    if created.get("checkRefusal") and not json_output_enabled():
        print_text(created["checkRefusal"], err=True)


@env_versions_group.command("add")
@click.argument("env")
@click.argument("name")
@click.option(
    "--files",
    "files_dir",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    default=None,
    help="Directory containing the environment code to upload.",
)
@click.option(
    "--package",
    "packages",
    multiple=True,
    help="Pip package specification to install (repeatable). With --files, specifies dependencies required by the uploaded code.",
)
@click.option("--image", default=None, help="Container image serving the environment.")
@click.option(
    "--url",
    "urls",
    multiple=True,
    help="URL where the environment is running (repeatable).",
)
@click.option("--port", type=int, default=None, help="The image's port; default: 8000.")
@click.option(
    "--command",
    default=None,
    help="Container command as a JSON array of strings (only valid with --image).",
)
@click.option(
    "--entrypoint", default=None, help="Environment entrypoint in module:Class format."
)
@click.option("--factory", default=None, help="Callable that receives the entrypoint.")
@click.option(
    "--max-turns", type=click.IntRange(1), default=None, help="Turns per episode."
)
@click.option("--action-field", default=None, help="The field that holds the action.")
@click.option(
    "--env-config",
    type=EXISTING_FILE,
    default=None,
    help="YAML file defining environment arguments and eval tasks.",
)
@agent_command
@click.pass_obj
def env_versions_add(
    settings: Settings,
    agent: str,
    env: str,
    name: str,
    files_dir: Path | None,
    packages: tuple[str, ...],
    image: str | None,
    urls: tuple[str, ...],
    port: int | None,
    command: str | None,
    entrypoint: str | None,
    factory: str | None,
    max_turns: int | None,
    action_field: str | None,
    env_config: Path | None,
) -> None:
    """Add version NAME of environment ENV from one source: --files, --package, --image or --url."""
    argv = None if command is None else image_command(command, image)
    config = None if env_config is None else env_config.read_text(encoding="utf-8")
    body = version_body(
        name,
        None if files_dir is None else str(files_dir),
        packages,
        image,
        urls,
        port=port,
        command=argv,
        entrypoint=entrypoint,
        factory=factory,
        maxTurns=max_turns,
        actionField=action_field,
        envConfig=config,
    )
    with arena(settings) as client:
        path = environment_path(client, agent, env)
        if files_dir is None:
            created = client.request("POST", f"{path}/versions", json=body)
            emit_new_version(client, agent, created, "Added", env)
            return
        # The upload route sets sourceKind itself and reads JSON-valued fields as JSON text.
        del body["sourceKind"]
        form = {
            key: value if isinstance(value, str) else json.dumps(value)
            for key, value in body.items()
        }
        files = [
            ("files", (relative, file.read_bytes()))
            for relative, file in upload_files(files_dir)
        ]
        created = client.request(
            "POST", f"{path}/versions/upload", data=form, files=files
        )
    emit_new_version(client, agent, created, "Added", env)


@env_versions_group.command("copy")
@click.argument("env")
@click.argument("version")
@click.option("--name", required=True, help="The copy's version name.")
@click.option(
    "--to-environment",
    default=None,
    help="Target environment on the same agent to copy to (default: ENV).",
)
@agent_command
@click.pass_obj
def env_versions_copy(
    settings: Settings,
    agent: str,
    env: str,
    version: str,
    name: str,
    to_environment: str | None,
) -> None:
    """Copy version VERSION of environment ENV as a new version NAME."""
    with arena(settings) as client:
        body: dict[str, str] = {"versionName": name}
        if to_environment is not None:
            body["toEnvironmentId"] = environment_id(client, agent, to_environment)
        copy_path = env_version_path(client, agent, env, version, "copy")
        copied = client.request("POST", copy_path, json=body)
    emit_new_version(client, agent, copied, "Copied to", to_environment or env)


def file_reference(reference: str) -> tuple[str, ...]:
    """The route segments of a file ``NAME`` or ``NAME:vN``.

    :param reference: The command-line value.
    :return: ``(NAME,)`` or ``(NAME, "versions", N)``.
    :raises click.BadParameter: If ``:v`` is followed by anything but a number.
    """
    name, pinned, number = reference.partition(":v")
    if not pinned:
        return (name,)
    if not number.isdigit():
        msg = f"{reference!r} is not NAME or NAME:vN."
        raise click.BadParameter(msg, param_hint="REFERENCE")
    return (name, "versions", number)


def version_number(value: str) -> int:
    """A version given as ``vN`` or ``N``.

    :param value: The command-line value.
    :return: ``N``.
    :raises click.BadParameter: If it is neither.
    """
    digits = value.removeprefix("v")
    if not digits.isdigit():
        msg = f"{value!r} is not a valid version; expected vN or N."
        raise click.BadParameter(msg)
    return int(digits)


FILE_OPTION = click.option(
    "-f",
    "--file",
    "path",
    type=EXISTING_FILE,
    required=True,
    help="The file to save, read as UTF-8.",
)


def as_json(ctx: click.Context, _param: click.Parameter, value: bool) -> None:
    """Turn on JSON output for the command, as the root ``--json`` does.

    :param ctx: The command's context.
    :param _param: The option.
    :param value: Whether the flag was given.
    """
    if value:
        ctx.meta[JSON_OUTPUT_META_KEY] = True


JSON_OPTION = click.option(
    "--json",
    is_flag=True,
    expose_value=False,
    callback=as_json,
    help="Output the full version as JSON.",
)
TITLE_OPTION = click.option("--title", default=None, help="A display title.")
TAG_OPTION = click.option(
    "--tag", "tags", multiple=True, help="Tag to apply (repeatable)."
)


@dataclass(frozen=True)
class MetadataFlags:
    """A kind's version metadata as flags of ``create`` and ``push``.

    :param options: The click options, outermost first.
    :param build: Takes the options' values by name; returns the ``metadata`` to send,
        empty to send none.
    :param push_help: What ``push`` does with the metadata, for its help.
    """

    options: tuple[Callable[[Callable[..., None]], Callable[..., None]], ...]
    build: Callable[..., dict[str, object]]
    push_help: str


def save(settings: Settings, path: str, body: dict[str, object]) -> None:
    """POST a file version and print it; the save stands even when a refusal follows.

    :param settings: The CLI settings.
    :param path: The route to POST to.
    :param body: The request body.
    """
    with arena(settings) as client:
        response = client.send("POST", path, json=body)
    saved = response.json()
    entrypoint = saved["metadata"].get("entrypoint")
    scorer = f", scoring with {entrypoint}" if entrypoint else ""
    # Arena answers 200, not 201, when the body matches the current version.
    if response.status_code == 200:
        said = f"No change: {file_heading(saved)} already holds this{scorer}."
    else:
        said = f"Saved {file_heading(saved)}{scorer}."
    if awaits_check(saved):
        watch = suggested("rubrics", "versions", saved["name"])
        said += f"\nNext: {watch}"
    emit_change(saved, said)
    if refusal(saved):
        print_text(refusal(saved), err=True)


def awaits_check(saved: dict) -> bool:
    """Say whether runs refuse a saved version only until its check has run.

    :param saved: Arena's view of the version; only rubrics have refusals.
    :return: ``True`` when a check still to run can lift the refusal.
    """
    if not saved.get("trainingRefusal") or saved.get("checkRefusal"):
        return False
    return saved["check"]["state"] in ("notChecked", "checking")


def add_contract_commands(
    group: click.Group, route: str, noun: str, archive_whole: bool
) -> None:
    """Add ``set-current``, ``label`` and ``archive``, the routes on the agent files contract.

    :param group: The group to add to.
    :param route: The agent-scoped route, e.g. ``prompts``.
    :param noun: What the file is, for help text.
    :param archive_whole: Whether ``archive`` without VERSION archives the whole file.
    """

    @group.command(
        "set-current",
        help=f"Set VERSION (vN or N) as the current version of {noun} NAME (used when referencing NAME without a version).",
    )
    @click.argument("name")
    @click.argument("version")
    @agent_command
    @click.pass_obj
    def set_current(settings: Settings, agent: str, name: str, version: str) -> None:
        number = version_number(version)
        with arena(settings) as client:
            path = agent_path(agent, route, name, "current")
            changed = client.request("PUT", path, json={"version": number})
        emit_change(changed, f"{name}:v{number} is now the current version.")

    @group.command(
        "label",
        help=f"Update the title or tags of {noun} NAME; omitted fields remain unchanged. Passing --tag replaces all existing tags.",
    )
    @click.argument("name")
    @TITLE_OPTION
    @TAG_OPTION
    @click.option("--clear-title", is_flag=True, help="Remove the title.")
    @click.option("--no-tags", is_flag=True, help="Remove all tags.")
    @agent_command
    @click.pass_obj
    def label(
        settings: Settings,
        agent: str,
        name: str,
        title: str | None,
        tags: tuple[str, ...],
        clear_title: bool,
        no_tags: bool,
    ) -> None:
        if title is not None and clear_title:
            msg = "Pass --title or --clear-title, not both."
            raise click.UsageError(msg)
        if tags and no_tags:
            msg = "Pass --tag or --no-tags, not both."
            raise click.UsageError(msg)
        body: dict[str, object] = {}
        if title is not None or clear_title:
            body["title"] = title
        if tags or no_tags:
            body["tags"] = list(tags)
        if not body:
            msg = "Pass --title, --tag, --clear-title or --no-tags."
            raise click.UsageError(msg)
        with arena(settings) as client:
            path = agent_path(agent, route, name)
            changed = client.request("PATCH", path, json=body)
        emit_change(changed, f"Updated {name}.")

    version_help = (
        f"Archive VERSION (vN or N) of {noun} NAME. It remains readable as NAME:vN "
        "but cannot be set as current."
    )
    whole_help = (
        f" Without VERSION, archives {noun} NAME itself: it is removed from listings, "
        "can no longer be referenced, and its name cannot be reused."
    )

    @group.command("archive", help=version_help + (whole_help if archive_whole else ""))
    @click.argument("name")
    @click.argument("version", required=not archive_whole)
    @yes_option
    @agent_command
    @click.pass_obj
    def archive(
        settings: Settings, agent: str, name: str, version: str | None, yes: bool
    ) -> None:
        if version is None:
            confirm(f"Archive {noun} {name}?", yes)
            parts, said = (name, "archive"), name
        else:
            number = version_number(version)
            confirm(
                f"Archive {name}:v{number}? It cannot be set as current again.", yes
            )
            parts = (name, "versions", str(number), "archive")
            said = f"{name}:v{number}"
        with arena(settings) as client:
            archived = client.request("POST", agent_path(agent, route, *parts))
        emit_change(archived, f"Archived {said}.")


def versioned_file_group(
    route: str,
    noun: str,
    metadata: MetadataFlags | None = None,
    archive_whole: bool = False,
    builtin_route: Callable[[str], str] | None = None,
) -> click.Group:
    """A command group for one kind of agent file, on the agent files contract.

    :param route: The command name and agent-scoped route, e.g. ``prompts``.
    :param noun: What the file is, for help text.
    :param metadata: The kind's metadata flags; ``None`` for a kind with no metadata.
    :param archive_whole: Whether ``archive NAME`` without a version archives the whole file.
    :param builtin_route: The route of NAME's built-in ``NAME:v0``, for a kind that has one.
    :return: The group.
    """

    def metadata_options(command: Callable[..., None]) -> Callable[..., None]:
        for option in reversed(metadata.options if metadata else ()):
            command = option(command)
        return command

    def add_metadata(body: dict[str, object], flags: dict[str, Any]) -> None:
        sent = metadata.build(**flags) if metadata else {}
        if sent:
            body["metadata"] = sent

    @click.group(
        route,
        help=f"Manage the agent's versioned {noun}s. Each push creates a new version.",
    )
    def group() -> None:
        pass

    @group.command("list", help=f"List the agent's {noun}s.")
    @agent_command
    @click.pass_obj
    def list_files(settings: Settings, agent: str) -> None:
        with arena(settings) as client:
            files = client.request("GET", agent_path(agent, route))
        emit_rows(files, files, file_columns(files))

    @group.command("create", help=f"Create {noun} NAME from --file (version 1).")
    @click.argument("name")
    @FILE_OPTION
    @TITLE_OPTION
    @TAG_OPTION
    @metadata_options
    @agent_command
    @click.pass_obj
    def create(
        settings: Settings,
        agent: str,
        name: str,
        path: Path,
        title: str | None,
        tags: tuple[str, ...],
        **flags: Any,
    ) -> None:
        body: dict[str, object] = {
            "name": name,
            "body": path.read_text(encoding="utf-8"),
        }
        if title is not None:
            body["title"] = title
        if tags:
            body["tags"] = list(tags)
        add_metadata(body, flags)
        save(settings, agent_path(agent, route), body)

    @group.command(
        "push",
        help=f"Save --file as a new version of {noun} NAME."
        + (f" {metadata.push_help}" if metadata else ""),
    )
    @click.argument("name")
    @FILE_OPTION
    @metadata_options
    @agent_command
    @click.pass_obj
    def push(
        settings: Settings, agent: str, name: str, path: Path, **flags: Any
    ) -> None:
        body: dict[str, object] = {"body": path.read_text(encoding="utf-8")}
        add_metadata(body, flags)
        save(settings, agent_path(agent, route, name, "versions"), body)

    @group.command("versions", help=f"List versions of {noun} NAME.")
    @click.argument("name")
    @agent_command
    @click.pass_obj
    def versions(settings: Settings, agent: str, name: str) -> None:
        with arena(settings) as client:
            path = agent_path(agent, route, name, "versions")
            saved = client.request("GET", path)
        emit_rows(saved, saved, FILE_VERSION_COLUMNS)

    show_help = f"Print {noun} NAME, or NAME:vN" + (
        f"; NAME:v0 is the built-in {noun}." if builtin_route is not None else "."
    )

    @group.command("show", help=show_help)
    @click.argument("reference")
    # Not ``--output``, the root option for the format: ``show NAME --output json`` stays an error.
    @click.option(
        "-o",
        "--output-file",
        type=click.Path(dir_okay=False, writable=True, path_type=Path),
        default=None,
        help="File to write; default: stdout.",
    )
    @JSON_OPTION
    @agent_command
    @click.pass_obj
    def show(
        settings: Settings, agent: str, reference: str, output_file: Path | None
    ) -> None:
        parts = file_reference(reference)
        with arena(settings) as client:
            if builtin_route is not None and parts[1:] == ("versions", "0"):
                # The built-in v0 is the catalog's YAML text, not a stored version.
                version = {"body": client.request("GET", builtin_route(parts[0]))}
            else:
                version = client.request("GET", agent_path(agent, route, *parts))
        if output_file is not None:
            output_file.write_bytes(version["body"].encode())
        if json_output_enabled():
            print_json(version)
            return
        if "reference" in version:
            # On stderr, so ``show NAME > FILE`` saves the file alone.
            print_text(file_heading(version), err=True)
            check = version["check"] or {}
            if check.get("state") == "failed":
                why = check_failure(check.get("details"))
                print_text(f"Check failed {why}".rstrip(), err=True)
        if output_file is None:
            click.echo(version["body"])
        else:
            print_text(f"Wrote {output_file}.")

    add_contract_commands(group, route, noun, archive_whole)
    return group


prompt_group = versioned_file_group("prompts", "system prompt")


@prompt_group.command("serve")
@click.argument("reference", required=False)
@click.option("--none", "no_prompt", is_flag=True, help="Serve no system prompt.")
@yes_option
@agent_command
@click.pass_obj
def serve_prompt(
    settings: Settings, agent: str, reference: str | None, no_prompt: bool, yes: bool
) -> None:
    """Serve system prompt NAME or NAME:vN. Creates a new revision on a live agent, or applies on next start for a stopped agent."""
    if (reference is None) != no_prompt:
        msg = "Specify a prompt reference or pass --none, not both."
        raise click.UsageError(msg)
    path = agent_path(agent, "deployments", "current", "prompt")
    with arena(settings) as client:
        served = post_confirming_price(client, path, {"prompt": reference}, yes)
        stopped = served["suspendedBy"] == "user"
        # Arena answers with the live deployment when it already serves the prompt.
        if served["live"] and not stopped:
            said = reference or "no system prompt"
            phase = served["phase"]
            # The live deployment may also be starting, failed or out of credits.
            has = (
                f"already serves {said}"
                if phase in ("Serving", "Idle")
                else f"is {phase} and already has {said}"
            )
            emit_done(f"No change: revision {served['revision']} {has}.", **served)
            print_open(client, agent)
        else:
            # A prompt change starts nothing on a deployment the user stopped.
            follow = f"Run '{suggested('start')}' to serve it." if stopped else None
            emit_deployment(client, agent, served, follow)


harness_config_group = versioned_file_group(
    "harness-configs",
    "harness config",
    builtin_route=lambda name: f"harnesses/{segment(name)}/builtin-config",
)

JUDGE_PROVIDERS = ("openai", "anthropic", "bedrock", "vertex")
# Providers called with the cluster's own cloud identity: a region, no key or URL.
CLOUD_JUDGE_PROVIDERS = ("bedrock", "vertex")


def judge_choice(
    model: str | None,
    provider: str | None,
    base_url: str | None,
    key_secret: str | None,
    limits: dict[str, float | int | None],
    region: str | None = None,
) -> dict[str, object] | None:
    """Build a rubric version's ``judge``: managed without ``--judge-provider``, else on the organization's own key.

    :param model: ``--judge-model``.
    :param provider: ``--judge-provider``, ``openai``, ``anthropic``, ``bedrock`` or ``vertex``.
    :param base_url: ``--judge-base-url``; ``None`` is the provider's hosted API.
    :param key_secret: ``--judge-key-secret``, the name of an organization secret.
    :param limits: ``max_concurrency`` and ``max_output_tokens``; ``None`` keeps the default.
    :param region: ``--judge-region``: a ``bedrock`` judge's AWS region, or a ``vertex`` judge's location.
    :return: The ``JudgeChoice``, or ``None`` when no judge flag is given.
    :raises click.UsageError: If the flags cannot describe one judge.
    """
    given_limits = {key: value for key, value in limits.items() if value is not None}
    if model is None:
        if any((provider, base_url, key_secret, region, given_limits)):
            msg = "--judge-* options require --judge-model."
            raise click.UsageError(msg)
        return None
    if provider is None:
        if any((base_url, key_secret, region)):
            msg = "--judge-base-url, --judge-key-secret, and --judge-region require --judge-provider; managed judges do not accept them."
            raise click.UsageError(msg)
        if "max_concurrency" in given_limits:
            msg = "--judge-max-concurrency cannot be used with a managed judge because Arena manages concurrency limits; it applies only to own-key judges."
            raise click.UsageError(msg)
        return {"kind": "managed", "model": model, **given_limits}
    if provider in CLOUD_JUDGE_PROVIDERS:
        if not region or any((base_url, key_secret)):
            msg = f"A {provider} judge requires --judge-region and does not accept --judge-base-url or --judge-key-secret; it runs on your cluster using the cluster's cloud identity."
            raise click.UsageError(msg)
        return {
            "kind": "own_key",
            "provider": provider,
            "model": model,
            "region": region,
            **given_limits,
        }
    return key_judge(provider, model, base_url, key_secret, region, given_limits)


def key_judge(
    provider: str,
    model: str,
    base_url: str | None,
    key_secret: str | None,
    region: str | None,
    limits: dict[str, float | int],
) -> dict[str, object]:
    """Build an own-key judge called with an organization secret: ``openai`` or ``anthropic``.

    :param provider: ``--judge-provider``.
    :param model: ``--judge-model``.
    :param base_url: ``--judge-base-url``; ``None`` is the provider's hosted API.
    :param key_secret: ``--judge-key-secret``.
    :param region: ``--judge-region``, which these providers take none of.
    :param limits: The limits given.
    :return: The ``JudgeChoice``.
    :raises click.UsageError: If the flags cannot describe the judge.
    """
    if region:
        msg = "--judge-region is only valid for bedrock or vertex judges."
        raise click.UsageError(msg)
    if key_secret is None:
        msg = "--judge-provider requires --judge-key-secret (the secret containing the API key)."
        raise click.UsageError(msg)
    return {
        "kind": "own_key",
        "provider": provider,
        "model": model,
        "base_url": base_url,
        "api_key_secret": key_secret,
        **limits,
    }


def rubric_metadata(
    entrypoint: str | None,
    judge_model: str | None,
    judge_provider: str | None,
    judge_base_url: str | None,
    judge_key_secret: str | None,
    judge_region: str | None,
    judge_max_concurrency: int | None,
    judge_max_output_tokens: int | None,
) -> dict[str, object]:
    """A rubric version's ``metadata`` from its flags: only the fields given.

    :param entrypoint: ``--entrypoint``.
    :param judge_model: ``--judge-model``; the other ``judge_*`` are its ``--judge-*`` flags.
    :return: The metadata; empty when no flag is given.
    """
    judge = judge_choice(
        judge_model,
        judge_provider,
        judge_base_url,
        judge_key_secret,
        {
            "max_concurrency": judge_max_concurrency,
            "max_output_tokens": judge_max_output_tokens,
        },
        judge_region,
    )
    given = {
        "entrypoint": entrypoint,
        "judge": judge,
    }
    return {key: value for key, value in given.items() if value is not None}


RUBRIC_METADATA_OPTIONS = (
    click.option(
        "--entrypoint",
        default=None,
        help="Rubric, class, or function in the file that scores a row (default: auto-detected by Arena).",
    ),
    click.option(
        "--judge-model",
        default=None,
        help=(
            "Judge model. Used alone, configures a managed (Arena-paid) judge "
            "supported by training runs; with --judge-provider, configures an own-key judge."
        ),
    ),
    click.option(
        "--judge-provider",
        type=click.Choice(JUDGE_PROVIDERS),
        default=None,
        help="Provider for running an own-key judge.",
    ),
    click.option(
        "--judge-base-url",
        default=None,
        help="Custom base URL for the judge provider (default: the provider's hosted API).",
    ),
    click.option(
        "--judge-key-secret",
        default=None,
        help="The organization secret that holds the provider's API key.",
    ),
    click.option(
        "--judge-region",
        default=None,
        help="Cloud region for a bedrock or vertex judge: an AWS region (e.g., us-east-1) or Vertex AI location (e.g., global).",
    ),
    click.option(
        "--judge-max-concurrency",
        type=click.IntRange(min=1),
        default=None,
        help="Maximum concurrent judge requests to stay within your provider's rate limit (own-key judges only).",
    ),
    click.option(
        "--judge-max-output-tokens",
        type=click.IntRange(min=1),
        default=None,
        help="Maximum output tokens per judge response, including thinking tokens (default: 8192). Setting this too low truncates the verdict and scores 0.",
    ),
)

rubric_group = versioned_file_group(
    "rubrics",
    "rubric",
    metadata=MetadataFlags(
        options=RUBRIC_METADATA_OPTIONS,
        build=rubric_metadata,
        push_help="Without --entrypoint, Arena auto-detects the scorer in the new file. "
        "Without judge flags, preserves the current version's judge if the new scorer uses one.",
    ),
    archive_whole=True,
)


@rubric_group.command("judge-options")
@agent_command
@click.pass_obj
def rubric_judge_options(settings: Settings, agent: str) -> None:
    """List the judges a rubric can use: managed models, own-key providers and secrets."""
    with arena(settings) as client:
        options = client.request("GET", agent_path(agent, "rubrics", "judge-options"))
    emit_rows(options, options["managed"], JUDGE_COLUMNS)
    if json_output_enabled():
        return
    if options["own_key_providers"]:
        print_text(f"Own key: {', '.join(options['own_key_providers'])}")
    if options["secrets"]:
        secrets = ", ".join(secret["name"] for secret in options["secrets"])
        print_text(f"Secrets: {secrets}")
    if options["judge_blocked_reason"]:
        print_text(options["judge_blocked_reason"])
