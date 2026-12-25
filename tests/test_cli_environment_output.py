# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""What ``arena agent environments`` prints (docs/design/af14-760-cli-output.md, "MR 2 in detail", Environments)."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from typing import Any

import pytest

from tests.arena_views import (
    AGENT,
    AGENT_VIEW,
    ENV,
    ENV_VERSION,
    ENV_VERSION_VIEW,
    ENVIRONMENT_VIEW,
    ESCAPED,
    FAILED_CHECK,
    OTHER_AGENT,
    RAW,
)
from tests.test_cli_account_output import FAULTS, Fault, printed
from tests.test_cli_command_cleanup import ROOT, FakeArena, page, refused, serve

ENVIRONMENTS = f"{ROOT}/environments"
ONE = f"{ENVIRONMENTS}/{ENV}"
VERSIONS = f"{ONE}/versions"
VERSION = f"{VERSIONS}/{ENV_VERSION}"
V2 = {**ENV_VERSION_VIEW, "id": "01JE0000000000000000000003", "versionName": "v2"}
OTHER_ENV = "01JE0000000000000000000009"
REFUSAL = "This version failed its check, so runs can't use it."
CHECK_REFUSAL = "No cluster on Google Cloud can check it."
ARCHIVED_AT = "2026-12-20T10:00:00Z"


@pytest.fixture
def arena() -> Iterator[FakeArena]:
    fake = FakeArena()
    fake.routes |= {
        ("GET", ENVIRONMENTS): page(ENVIRONMENT_VIEW),
        ("POST", ENVIRONMENTS): ENVIRONMENT_VIEW,
        ("GET", ONE): ENVIRONMENT_VIEW,
        ("PATCH", ONE): {**ENVIRONMENT_VIEW, "name": "gsm-2"},
        # Arena answers a share with the environment as the other agent sees it.
        ("POST", f"{ONE}/share"): {**ENVIRONMENT_VIEW, "agentId": OTHER_AGENT},
        ("PUT", f"{ONE}/current-version"): ENVIRONMENT_VIEW,
        ("GET", VERSIONS): page(ENV_VERSION_VIEW),
        ("POST", VERSIONS): V2,
        ("GET", VERSION): ENV_VERSION_VIEW,
        ("POST", f"{VERSION}/copy"): V2,
        ("POST", f"{VERSION}/sandbox-image"): ENV_VERSION_VIEW,
        ("POST", f"{VERSION}/archive"): ENV_VERSION_VIEW,
    }
    yield from serve(fake)


def environments(arena: FakeArena, *args: str) -> list[str]:
    """The lines ``agent environments ARGS`` prints on stdout, once it exits 0."""
    return printed(arena, "agent", "environments", *args, "--agent", AGENT)


@pytest.fixture(params=["ARENA_AGENT", "saved agent"])
def without_agent_option(
    request: pytest.FixtureRequest, arena: FakeArena
) -> Callable[..., list[str]]:
    """Runs ``agent ARGS`` with the agent set by ``ARENA_AGENT`` or ``agent use``; the lines on stdout."""
    env = {"ARENA_AGENT": AGENT} if request.param == "ARENA_AGENT" else {}
    if not env:
        printed(arena, "agent", "use", AGENT)

    def run(*args: str) -> list[str]:
        result = arena.cli("agent", *args, env=env)
        assert result.exit_code == 0, result.output
        return result.stdout.splitlines()

    return run


# Environments


def test_environments_list_prints_agents_owner_and_updated(arena: FakeArena) -> None:
    built_in = {
        **ENVIRONMENT_VIEW,
        "name": "echo",
        "ownerAgentId": None,
        "multiAgent": True,
    }
    shared = {**ENVIRONMENT_VIEW, "name": "maze", "ownerAgentId": OTHER_AGENT}
    arena.routes[("GET", ENVIRONMENTS)] = page(ENVIRONMENT_VIEW, built_in, shared)

    assert environments(arena, "list") == [
        "Name\tAgents\tOwner\tUpdated",
        "gsm\t\t\t2026-12-22 09:25",
        "echo\tmultiple\tArena\t2026-12-22 09:25",
        "maze\t\tshared\t2026-12-22 09:25",
    ]


def test_environments_list_marks_the_archived_ones(arena: FakeArena) -> None:
    archived = {**ENVIRONMENT_VIEW, "name": "old", "archivedAt": ARCHIVED_AT}
    arena.routes[("GET", ENVIRONMENTS)] = page(ENVIRONMENT_VIEW, archived)

    assert environments(arena, "list", "--include-archived") == [
        "Name\tAgents\tOwner\tUpdated\tArchived",
        "gsm\t\t\t2026-12-22 09:25\t",
        "old\t\t\t2026-12-22 09:25\tyes",
    ]


def test_environments_show_says_when_it_was_archived(arena: FakeArena) -> None:
    arena.routes[("GET", ONE)] = {**ENVIRONMENT_VIEW, "archivedAt": ARCHIVED_AT}

    assert environments(arena, "show", ENV) == [
        "name: gsm",
        "current version: v1",
        "archived: 2026-12-20 10:00",
        f"id: {ENV}",
    ]


def test_environments_show_names_the_current_version(arena: FakeArena) -> None:
    arena.routes[("GET", ONE)] = {
        **ENVIRONMENT_VIEW,
        "description": "Grade school maths",
        "ownerAgentId": OTHER_AGENT,
        "multiAgent": True,
    }

    assert environments(arena, "show", ENV) == [
        "name: gsm",
        "description: Grade school maths",
        "owner: shared",
        "agents: multiple",
        "current version: v1",
        f"id: {ENV}",
    ]


def test_environments_show_without_a_version_leaves_empty_fields_out(
    arena: FakeArena,
) -> None:
    arena.routes[("GET", ONE)] = {**ENVIRONMENT_VIEW, "currentVersionId": None}

    assert environments(arena, "show", ENV) == ["name: gsm", f"id: {ENV}"]


@FAULTS
def test_environments_show_prints_the_versions_id_when_its_name_cannot_be_read(
    arena: FakeArena, fault: Fault
) -> None:
    arena.routes[("GET", VERSION)] = fault

    assert f"current version: {ENV_VERSION}" in environments(arena, "show", ENV)


def share_gsm(arena: FakeArena) -> None:
    """``gsm`` is shared with another agent, which has it as ``team-gsm``."""
    link = {
        "agentId": OTHER_AGENT,
        "name": "team-gsm",
        "createdAt": "2026-12-22T09:25:41Z",
    }
    arena.routes[("GET", ONE)] = {**ENVIRONMENT_VIEW, "sharedWith": [link]}


def test_environments_show_names_the_agents_it_is_shared_with(
    arena: FakeArena,
) -> None:
    share_gsm(arena)
    arena.routes[("GET", "agents")] = page(
        {**AGENT_VIEW, "id": OTHER_AGENT, "name": "sales"}
    )

    assert environments(arena, "show", ENV) == [
        "name: gsm",
        "current version: v1",
        "shared with: sales",
        f"id: {ENV}",
    ]


@FAULTS
def test_environments_show_prints_agent_ids_when_their_names_cannot_be_read(
    arena: FakeArena, fault: Fault
) -> None:
    share_gsm(arena)
    arena.routes[("GET", "agents")] = fault

    assert f"shared with: {OTHER_AGENT}" in environments(arena, "show", ENV)


def test_environments_show_as_json_does_not_read_the_agents(arena: FakeArena) -> None:
    share_gsm(arena)

    result = arena.agent("environments", "show", ENV, json_output=True)

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == arena.routes[("GET", ONE)]
    assert arena.paths() == [("GET", ONE)]


def test_environments_create_prints_the_command_that_adds_a_version(
    arena: FakeArena,
) -> None:
    assert environments(arena, "create", "gsm") == [
        "Created gsm.",
        f"Next: arena agent environments versions add gsm VERSION --agent {AGENT}",
        f"Open: {arena.open_url(AGENT, 'environment', ENV)}",
    ]


@pytest.mark.parametrize(
    ("args", "suggested"),
    [
        (("create", "gsm"), "versions add gsm VERSION"),
        (
            ("versions", "add", "gsm", "v2", "--url", "https://env.example.com"),
            "versions show gsm v2",
        ),
        (("versions", "copy", "gsm", "v1", "--name", "v2"), "versions show gsm v2"),
    ],
    ids=["create", "add", "copy"],
)
def test_a_suggested_command_leaves_out_an_agent_nobody_passed(
    without_agent_option: Callable[..., list[str]],
    args: tuple[str, ...],
    suggested: str,
) -> None:
    lines = without_agent_option("environments", *args)

    assert lines[-2] == f"Next: arena agent environments {suggested}"


@pytest.mark.parametrize(
    ("args", "said"),
    [
        (("update", "gsm", "--name", "gsm-2"), "Updated gsm-2."),
        (("set-current", "gsm", "v1"), "v1 is now the current version of gsm."),
        (("versions", "archive", "gsm", "v1", "--yes"), "Archived v1."),
    ],
    ids=["update", "set-current", "archive"],
)
def test_a_change_prints_one_line(
    arena: FakeArena, args: tuple[str, ...], said: str
) -> None:
    assert environments(arena, *args) == [said]


@pytest.mark.parametrize("to", [OTHER_AGENT, "sales"], ids=["id", "name"])
def test_sharing_an_environment_links_to_it_on_the_other_agent(
    arena: FakeArena, to: str
) -> None:
    arena.routes[("GET", "agents")] = page(
        {**AGENT_VIEW, "id": OTHER_AGENT, "name": "sales"}
    )

    assert environments(arena, "share", "gsm", "--to", to) == [
        "Shared gsm.",
        f"Open: {arena.open_url(OTHER_AGENT, 'environment', ENV)}",
    ]


def test_rebuilding_an_image_says_so_and_links_to_the_environment(
    arena: FakeArena,
) -> None:
    lines = environments(arena, "versions", "rebuild-image", "gsm", "v1", "--yes")

    assert lines == [
        "Rebuilding the sandbox image for version v1.",
        f"Open: {arena.open_url(AGENT, 'environment', ENV)}",
    ]


def test_a_change_prints_control_characters_as_escapes(arena: FakeArena) -> None:
    arena.routes[("PATCH", ONE)] = {**ENVIRONMENT_VIEW, "name": "gsm\x1b[2J"}

    assert environments(arena, "update", ENV, "--description", "Maths") == [
        r"Updated gsm\x1b[2J."
    ]


# Versions


def test_versions_list_notes_why_a_version_is_not_used(arena: FakeArena) -> None:
    failed = {
        **V2,
        "sourceKind": "pip",
        "checkState": "failed",
        "sourceCheck": FAILED_CHECK,
        "trainingRefusal": REFUSAL,
    }
    archived = {
        **failed,
        "versionName": "v3",
        "checkState": "waiting_for_upgrade",
        "archivedAt": ARCHIVED_AT,
    }
    arena.routes[("GET", VERSIONS)] = page(ENV_VERSION_VIEW, failed, archived)

    assert environments(arena, "versions", "list", ENV) == [
        "Version\tCurrent\tSource\tCheck\tCreated\tNote",
        "v1\tyes\timage\tPassed\t2026-12-17 07:19\t",
        "v2\t\tpip\tFailed\t2026-12-17 07:19\tcheck failed at step",
        "v3\t\tpip\tWaiting for upgrade\t2026-12-17 07:19\tarchived",
    ]


@pytest.mark.parametrize(
    ("current", "marks"),
    [(V2["id"], ["", "yes"]), (None, ["", ""])],
    ids=["the current version", "no current version"],
)
def test_versions_list_marks_only_the_environments_current_version(
    arena: FakeArena, current: str | None, marks: list[str]
) -> None:
    arena.routes[("GET", ONE)] = {**ENVIRONMENT_VIEW, "currentVersionId": current}
    arena.routes[("GET", VERSIONS)] = page(ENV_VERSION_VIEW, V2)

    header, *rows = environments(arena, "versions", "list", ENV)

    assert header.split("\t")[:2] == ["Version", "Current"]
    assert [row.split("\t")[:2] for row in rows] == [
        ["v1", marks[0]],
        ["v2", marks[1]],
    ]


def test_versions_list_fails_when_the_environment_cannot_be_read(
    arena: FakeArena,
) -> None:
    arena.routes[("GET", ONE)] = refused

    result = arena.agent("environments", "versions", "list", ENV)

    assert result.exit_code == 1, result.output
    assert "Not allowed here." in result.stderr
    assert result.stdout == ""


@pytest.mark.parametrize(
    ("changes", "note"),
    [
        (
            {
                "checkState": "failed",
                "sourceCheck": FAILED_CHECK,
                "checkRefusal": CHECK_REFUSAL,
                "trainingRefusal": REFUSAL,
            },
            "check failed at step",
        ),
        (
            {
                "checkState": "failed",
                "checkRefusal": CHECK_REFUSAL,
                "trainingRefusal": REFUSAL,
            },
            "check failed",
        ),
        (
            {
                "checkState": "not_checked",
                "checkRefusal": CHECK_REFUSAL,
                "trainingRefusal": REFUSAL,
            },
            CHECK_REFUSAL,
        ),
        ({"checkState": "not_checked", "trainingRefusal": REFUSAL}, REFUSAL),
    ],
    ids=["failed at a stage", "failed", "check refused", "training refused"],
)
def test_versions_list_notes_the_first_reason_a_version_is_not_used(
    arena: FakeArena, changes: dict[str, Any], note: str
) -> None:
    arena.routes[("GET", VERSIONS)] = page({**ENV_VERSION_VIEW, **changes})

    [_, version] = environments(arena, "versions", "list", ENV)

    assert version.split("\t")[-1] == note


def test_versions_list_with_more_to_come_says_so_on_stderr(arena: FakeArena) -> None:
    arena.routes[("GET", VERSIONS)] = page(ENV_VERSION_VIEW, next_cursor="c2")

    result = arena.agent("environments", "versions", "list", ENV)

    assert result.exit_code == 0, result.output
    assert "More: --cursor c2" in result.stderr.splitlines()
    assert "c2" not in result.stdout


def test_versions_show_prints_the_version_its_images_and_id_last(
    arena: FakeArena,
) -> None:
    def image(compute: str, state: str, message: str | None) -> dict[str, Any]:
        return {
            "compute": compute,
            "state": state,
            "reason": None,
            "message": message,
            "image": None,
        }

    arena.routes[("GET", VERSION)] = {
        **ENV_VERSION_VIEW,
        "sourceKind": "pip",
        "image": None,
        "port": None,
        "packages": {"pip": ["acme-env==1.2"]},
        "entrypoint": "acme:Env",
        "checkState": "not_checked",
        "trainingRefusal": REFUSAL,
        "sandboxImages": [
            image("hosted", "built", None),
            image("lab-a100", "failed", "The registry refused the login."),
        ],
    }

    assert environments(arena, "versions", "show", ENV, ENV_VERSION) == [
        "version: v1",
        "source: pip",
        "from: acme-env==1.2",
        "check: Not checked",
        f"training: {REFUSAL}",
        "entrypoint: acme:Env",
        "turns: 5",
        "image: hosted: Built",
        "image: lab-a100: Failed, The registry refused the login.",
        "created: 2026-12-17 07:19",
        f"id: {ENV_VERSION}",
    ]


@pytest.mark.parametrize(
    ("changes", "check"),
    [
        (
            {"checkState": "failed", "sourceCheck": FAILED_CHECK},
            "Failed at step: KeyError: 'action'",
        ),
        ({"checkState": "failed"}, "Failed"),
        (
            {"checkState": "not_checked", "checkRefusal": CHECK_REFUSAL},
            f"Not checked, {CHECK_REFUSAL}",
        ),
    ],
    ids=["failed at a stage", "failed", "refused"],
)
def test_versions_show_says_why_a_version_has_not_passed_its_check(
    arena: FakeArena, changes: dict[str, Any], check: str
) -> None:
    arena.routes[("GET", VERSION)] = {**ENV_VERSION_VIEW, **changes}

    lines = environments(arena, "versions", "show", ENV, ENV_VERSION)

    assert [line for line in lines if line.startswith("check")] == [f"check: {check}"]


def test_versions_show_says_when_it_was_archived(arena: FakeArena) -> None:
    arena.routes[("GET", VERSION)] = {**ENV_VERSION_VIEW, "archivedAt": ARCHIVED_AT}

    lines = environments(arena, "versions", "show", ENV, ENV_VERSION)

    assert lines[-3:] == [
        "created: 2026-12-17 07:19",
        "archived: 2026-12-20 10:00",
        f"id: {ENV_VERSION}",
    ]


@pytest.mark.parametrize(
    ("source", "origin"),
    [
        ({"sourceKind": "image"}, "ghcr.io/acme/env:1"),
        (
            {"sourceKind": "url", "image": None, "url": "https://env.example.com"},
            "https://env.example.com",
        ),
        (
            {"sourceKind": "url", "image": None, "url": ["http://a:1", "http://b:1"]},
            "http://a:1, http://b:1",
        ),
        (
            {
                "sourceKind": "pip",
                "image": None,
                "packages": {"pip": ["acme-env==1.2", "numpy"]},
            },
            "acme-env==1.2, numpy",
        ),
    ],
    ids=["image", "url", "urls", "packages"],
)
def test_versions_show_says_where_the_version_is_from(
    arena: FakeArena, source: dict[str, Any], origin: str
) -> None:
    arena.routes[("GET", VERSION)] = {**ENV_VERSION_VIEW, **source}

    lines = environments(arena, "versions", "show", ENV, ENV_VERSION)

    assert lines == [
        "version: v1",
        f"source: {source['sourceKind']}",
        f"from: {origin}",
        "check: Passed",
        "turns: 5",
        "created: 2026-12-17 07:19",
        f"id: {ENV_VERSION}",
    ]


@pytest.mark.parametrize(
    ("args", "said"),
    [
        (("add", "gsm", "v2", "--url", "https://env.example.com"), "Added v2."),
        (("copy", "gsm", "v1", "--name", "v2"), "Copied to v2."),
    ],
    ids=["add", "copy"],
)
def test_a_new_version_prints_the_command_that_shows_it(
    arena: FakeArena, args: tuple[str, ...], said: str
) -> None:
    lines = environments(arena, "versions", *args)

    assert lines == [
        said,
        f"Next: arena agent environments versions show gsm v2 --agent {AGENT}",
        f"Open: {arena.open_url(AGENT, 'environment', ENV)}",
    ]


def test_a_version_copied_to_another_environment_links_to_that_environment(
    arena: FakeArena,
) -> None:
    arena.routes[("POST", f"{VERSION}/copy")] = {**V2, "environmentId": OTHER_ENV}

    lines = environments(
        *(arena, "versions", "copy", "gsm", "v1", "--name", "v2"),
        *("--to-environment", OTHER_ENV),
    )

    assert lines[-1] == f"Open: {arena.open_url(AGENT, 'environment', OTHER_ENV)}"


NEW_VERSION = pytest.mark.parametrize(
    ("route", "args"),
    [
        (
            ("POST", VERSIONS),
            ("add", "gsm", "v2", "--url", "https://env.example.com"),
        ),
        (("POST", f"{VERSION}/copy"), ("copy", "gsm", "v1", "--name", "v2")),
    ],
    ids=["add", "copy"],
)


@NEW_VERSION
def test_a_new_version_says_on_stderr_why_no_cluster_may_check_it(
    arena: FakeArena, route: tuple[str, str], args: tuple[str, ...]
) -> None:
    arena.routes[route] = {**V2, "checkRefusal": CHECK_REFUSAL}

    result = arena.agent("environments", "versions", *args)

    assert result.exit_code == 0, result.output
    assert CHECK_REFUSAL in result.stderr
    assert CHECK_REFUSAL not in result.stdout


@NEW_VERSION
def test_a_new_version_as_json_is_the_reply_with_no_refusal_on_stderr(
    arena: FakeArena, route: tuple[str, str], args: tuple[str, ...]
) -> None:
    reply = {**V2, "checkRefusal": CHECK_REFUSAL}
    arena.routes[route] = reply

    result = arena.agent("environments", "versions", *args, json_output=True)

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == reply
    assert CHECK_REFUSAL not in result.stderr


@pytest.mark.parametrize("output", ["compact", "table"])
@NEW_VERSION
def test_control_characters_in_a_refusal_print_as_escapes_on_stderr(
    arena: FakeArena, route: tuple[str, str], args: tuple[str, ...], output: str
) -> None:
    arena.routes[route] = {**V2, "checkRefusal": RAW}
    command = ("agent", "environments", "versions", *args, "--agent", AGENT)

    result = arena.cli("--output", output, *command)

    assert result.exit_code == 0, result.output
    assert ESCAPED in result.stderr


# Failures


@pytest.mark.parametrize(
    ("args", "route"),
    [
        (("list",), ("GET", ENVIRONMENTS)),
        (("show", ENV), ("GET", ONE)),
        (("create", "gsm"), ("POST", ENVIRONMENTS)),
        (("update", ENV, "--name", "b"), ("PATCH", ONE)),
        (("share", ENV, "--to", OTHER_AGENT), ("POST", f"{ONE}/share")),
        (("set-current", ENV, ENV_VERSION), ("PUT", f"{ONE}/current-version")),
        (("versions", "list", ENV), ("GET", VERSIONS)),
        (("versions", "show", ENV, ENV_VERSION), ("GET", VERSION)),
        (("versions", "add", ENV, "v2", "--url", "https://e"), ("POST", VERSIONS)),
        (
            ("versions", "copy", ENV, ENV_VERSION, "--name", "v2"),
            ("POST", f"{VERSION}/copy"),
        ),
        (
            ("versions", "rebuild-image", ENV, ENV_VERSION, "--yes"),
            ("POST", f"{VERSION}/sandbox-image"),
        ),
        (
            ("versions", "archive", ENV, ENV_VERSION, "--yes"),
            ("POST", f"{VERSION}/archive"),
        ),
    ],
    ids=lambda value: " ".join(value[:2]) if value[0].islower() else "",
)
def test_a_failed_request_prints_arenas_error_and_nothing_on_stdout(
    arena: FakeArena, args: tuple[str, ...], route: tuple[str, str]
) -> None:
    arena.routes[route] = refused

    result = arena.agent("environments", *args)

    assert result.exit_code == 1, result.output
    assert "Not allowed here." in result.stderr
    assert result.stdout == ""


# --json


@pytest.mark.parametrize(
    ("args", "route"),
    [
        (("list",), ("GET", ENVIRONMENTS)),
        (("show", ENV), ("GET", ONE)),
        (("create", "gsm"), ("POST", ENVIRONMENTS)),
        (("update", ENV, "--name", "b"), ("PATCH", ONE)),
        (("share", ENV, "--to", OTHER_AGENT), ("POST", f"{ONE}/share")),
        (("set-current", ENV, ENV_VERSION), ("PUT", f"{ONE}/current-version")),
        (("versions", "list", ENV), ("GET", VERSIONS)),
        (("versions", "show", ENV, ENV_VERSION), ("GET", VERSION)),
        (("versions", "add", ENV, "v2", "--url", "https://e"), ("POST", VERSIONS)),
        (
            ("versions", "copy", ENV, ENV_VERSION, "--name", "v2"),
            ("POST", f"{VERSION}/copy"),
        ),
        (
            ("versions", "rebuild-image", ENV, ENV_VERSION, "--yes"),
            ("POST", f"{VERSION}/sandbox-image"),
        ),
    ],
    ids=lambda value: " ".join(value[:2]) if value[0].islower() else "",
)
def test_json_is_arenas_reply_from_one_request(
    arena: FakeArena, args: tuple[str, ...], route: tuple[str, str]
) -> None:
    result = arena.agent("environments", *args, json_output=True)

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == arena.routes[route]
    assert arena.paths() == [route]
