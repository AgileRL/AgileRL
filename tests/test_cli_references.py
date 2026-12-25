# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""Commands take the names lists show, and say what a deployment change started or that there is no deployment."""

from __future__ import annotations

import json
from collections.abc import Iterator

import pytest

from agilerl.client import ArenaClient
from agilerl.sdk import Arena
from tests.arena_views import AGENT_DETAIL, DEPLOYED_VIEW, VERSION_VIEW
from tests.test_cli_command_cleanup import (
    AGENT,
    CLUSTER,
    DEPLOYMENT,
    ROOT,
    VERSION,
    FakeArena,
    page,
    serve,
)

CURRENT = f"{ROOT}/deployments/current"


@pytest.fixture
def arena() -> Iterator[FakeArena]:
    server = FakeArena()
    server.routes[("GET", "agents")] = page(
        {"id": AGENT, "name": "MD support", "slug": "md-support"}
    )
    server.routes[("GET", ROOT)] = {
        **AGENT_DETAIL,
        "deployment": None,
        "id": AGENT,
        "slug": "md-support",
        "url": None,
        "currentDeploymentId": None,
        "deploymentPhase": None,
    }
    yield from serve(server)


@pytest.mark.parametrize("ref", ["MD support", "md-support"], ids=["name", "slug"])
def test_the_agent_option_takes_a_name_or_a_slug(arena: FakeArena, ref: str) -> None:
    result = arena.cli("agent", "runs", "list", "--agent", ref)

    assert result.exit_code == 0, result.output
    assert arena.calls[-1][1] == f"{ROOT}/training-runs"


def test_the_archive_question_names_the_agent(arena: FakeArena) -> None:
    result = arena.cli("agent", "archive", "--agent", "md-support")

    assert "Archive agent md-support?" in result.output
    assert arena.writes() == []


def test_agent_show_takes_the_agent_as_an_argument(arena: FakeArena) -> None:
    result = arena.cli("agent", "show", "md-support")

    assert result.exit_code == 0, result.output
    assert arena.calls[-1][1] == ROOT


def test_agent_show_refuses_an_argument_and_the_option(arena: FakeArena) -> None:
    result = arena.agent("show", "md-support")

    assert result.exit_code == 2
    assert "not both" in result.output
    assert arena.calls == []


@pytest.mark.parametrize("ref", ["MD support", "md-support", AGENT])
def test_the_sdk_gets_an_agent_by_name_slug_or_id(arena: FakeArena, ref: str) -> None:
    client = ArenaClient(api_key="cli-key", base_url=arena.url)

    assert Arena(client).agents.get(ref)["id"] == AGENT


def test_a_model_version_is_found_by_the_name_the_list_shows(arena: FakeArena) -> None:
    # Arena's q filter looks at labels, not display names.
    shown = {"id": VERSION, "label": None, "displayName": "Qwen3.6 35B A3B"}
    arena.routes[("GET", f"{ROOT}/model-versions")] = lambda query: (
        200,
        page() if "q" in query else page(shown),
    )
    arena.routes[("GET", f"{ROOT}/model-versions/{VERSION}")] = VERSION_VIEW

    result = arena.agent("model-versions", "show", "Qwen3.6 35B A3B")

    assert result.exit_code == 0, result.output
    assert arena.calls[-1][1].endswith(VERSION)


def test_an_unknown_model_version_names_the_command_that_lists_them(
    arena: FakeArena,
) -> None:
    result = arena.agent("model-versions", "show", "missing")

    assert result.exit_code == 1
    assert "arena agent model-versions list" in " ".join(result.output.split())


def test_org_storage_takes_a_clusters_name(arena: FakeArena) -> None:
    arena.routes[("GET", "clusters")] = [
        {"id": CLUSTER, "name": "GPU east", "slug": "gpu-east"}
    ]
    storage = "organizations/current/storage"
    arena.routes[("PUT", storage)] = {"cluster": {"name": "GPU east"}}

    result = arena.cli("org", "storage", "--cluster", "GPU east")

    assert result.exit_code == 0, result.output
    assert arena.writes() == [("PUT", storage, {"clusterId": CLUSTER})]


@pytest.mark.parametrize(
    "args",
    [
        ("endpoint",),
        ("chat", "hello", "--key", "ar_agent_test"),
        ("connect", "codex"),
    ],
    ids=lambda args: args[0],
)
def test_an_agent_with_no_deployment_says_to_deploy_it(
    arena: FakeArena, args: tuple[str, ...]
) -> None:
    result = arena.agent(*args)

    assert result.exit_code == 1
    assert "no deployment" in result.output
    assert "arena agent deploy" in " ".join(result.output.split())
    assert arena.writes() == []


def test_an_agent_whose_first_deployment_is_starting_has_an_endpoint(
    arena: FakeArena,
) -> None:
    arena.routes[("GET", ROOT)] = {
        "id": AGENT,
        "slug": "md-support",
        "url": "https://md-support.agents.test",
        "currentDeploymentId": None,
        "deploymentPhase": "Provisioning",
    }

    result = arena.agent("endpoint")

    assert result.exit_code == 0, result.output
    assert "https://md-support.agents.test/v1" in result.stdout


def deployment(
    phase: str, live: bool = False, suspended_by: str | None = None
) -> dict[str, object]:
    return {
        **DEPLOYED_VIEW,
        "id": DEPLOYMENT,
        "phase": phase,
        "live": live,
        "suspendedBy": suspended_by,
    }


@pytest.mark.parametrize("swap", [False, True], ids=["first", "swap"])
def test_deploy_says_the_revision_its_phase_and_how_to_follow_it(
    arena: FakeArena, swap: bool
) -> None:
    started = deployment("Pending")
    arena.routes[("POST", f"{ROOT}/deployments")] = (
        {"changeId": "01JC0000000000000000000001", "deployment": started}
        if swap
        else started
    )

    result = arena.agent("deploy", "--version", VERSION, "--yes")

    assert result.exit_code == 0, result.output
    assert result.stdout == (
        "Revision 3 is Pending on hosted. "
        f"Run 'arena agent deployments show {DEPLOYMENT} --agent {AGENT}' to check when it is serving.\n"
        f"Open: {arena.open_url(AGENT)}\n"
    )


@pytest.mark.parametrize(
    ("phase", "suspended_by", "said"),
    [
        ("Serving", None, "No change: revision 3 already serves support:v2."),
        ("Idle", None, "No change: revision 3 already serves support:v2."),
        (
            "Suspended",
            None,
            "No change: revision 3 is Suspended and already has support:v2.",
        ),
        (
            "Stopped",
            "user",
            f"Revision 3 is Stopped on hosted. Run 'arena agent start --agent {AGENT}' to serve it.",
        ),
        (
            "Serving",
            "user",
            f"Revision 3 is Serving on hosted. Run 'arena agent start --agent {AGENT}' to serve it.",
        ),
    ],
    ids=["serving", "idle", "suspended", "stopped", "stopping"],
)
def test_a_prompt_change_that_starts_nothing_does_not_say_to_wait_for_it(
    arena: FakeArena, phase: str, suspended_by: str | None, said: str
) -> None:
    arena.routes[("POST", f"{CURRENT}/prompt")] = deployment(phase, True, suspended_by)

    result = arena.agent("prompts", "serve", "support:v2", "--yes")

    assert result.exit_code == 0, result.output
    assert result.stdout == f"{said}\nOpen: {arena.open_url(AGENT)}\n"


@pytest.mark.parametrize(
    ("command", "next_command"),
    [
        ("stop", f"arena agent start --agent {AGENT}"),
        ("start", f"arena agent deployments show {DEPLOYMENT} --agent {AGENT}"),
    ],
)
def test_stop_and_start_name_the_agent_in_the_command_to_run_next(
    arena: FakeArena, command: str, next_command: str
) -> None:
    arena.routes[("POST", f"{CURRENT}/{command}")] = deployment("Serving")

    result = arena.agent(command, "--yes")

    assert f"'{next_command}'" in result.stdout


@pytest.mark.parametrize(
    ("command", "phase", "said"),
    [
        ("stop", "Serving", "Stopping revision 3."),
        ("start", "Stopped", "Starting revision 3."),
    ],
)
def test_stop_and_start_say_what_they_began_not_the_phase_before_it(
    arena: FakeArena, command: str, phase: str, said: str
) -> None:
    arena.routes[("POST", f"{CURRENT}/{command}")] = deployment(phase)

    result = arena.agent(command, "--yes")

    assert result.exit_code == 0, result.output
    assert said in result.stdout
    assert phase not in result.stdout


@pytest.mark.parametrize("command", ["stop", "start"])
def test_stop_and_start_print_arenas_reply_under_json(
    arena: FakeArena, command: str
) -> None:
    arena.routes[("POST", f"{CURRENT}/{command}")] = deployment("Serving")

    result = arena.agent(command, "--yes", json_output=True)

    assert json.loads(result.stdout) == deployment("Serving")
