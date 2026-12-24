# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""What the commands about one agent print (docs/design/af14-760-cli-output.md, "MR 2 in detail", Agents).

``agent summary``, ``metrics``, ``managed-usage`` and ``traces`` are in
``test_cli_agent_summary``, ``test_cli_agent_usage`` and ``test_cli_traces``.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from tests.arena_views import (
    AGENT,
    AGENT_DETAIL,
    AGENT_VIEW,
    DEPLOYMENT_VIEW,
    ESCAPED,
    MODEL_VERSION,
    OTHER_AGENT,
    RAW,
    SETTINGS_VIEW,
)
from tests.test_cli_account_output import FAULTS, Fault, printed
from tests.test_cli_agent_summary import SUMMARY
from tests.test_cli_command_cleanup import ROOT, FakeArena, page, refused, serve
from tests.test_cli_output import ORGS

SETTINGS = f"{ROOT}/settings"
VERSION_ROUTE = f"{ROOT}/model-versions/{MODEL_VERSION}"
ON_AGENT = ("--agent", AGENT)
SHOW = ("agent", "show", *ON_AGENT)
DEDICATED = {
    **DEPLOYMENT_VIEW,
    "servingMode": "dedicated",
    "managedModel": None,
}
ON_PROVIDER_ACCOUNT = {
    **DEDICATED,
    "servingMode": "byoc",
    "servedBy": "clusterLlm",
    "compute": "lab-a100",
}


@pytest.fixture
def arena() -> Iterator[FakeArena]:
    fake = FakeArena()
    fake.routes |= {
        ("GET", "agents"): page(AGENT_VIEW),
        ("GET", ROOT): AGENT_DETAIL,
        ("GET", SETTINGS): SETTINGS_VIEW,
        ("PATCH", SETTINGS): SETTINGS_VIEW,
        ("PATCH", ROOT): {**AGENT_VIEW, "name": "helpdesk"},
        ("POST", f"{ROOT}/archive"): AGENT_VIEW,
        ("GET", VERSION_ROUTE): {
            "id": MODEL_VERSION,
            "displayName": "sft, best",
            "agentId": AGENT,
            "checkpointId": "01JC0000000000000000000001",
            "baseModel": "Qwen/Qwen3.6-35B-A3B",
            "inRegistry": True,
            "registryReason": "best",
            "createdAt": "2026-12-17T07:19:41Z",
        },
    }
    yield from serve(fake)


def show(arena: FakeArena, **changes: Any) -> list[str]:
    """The lines ``agent show`` prints once Arena's reply has ``changes``."""
    arena.routes[("GET", ROOT)] = {**AGENT_DETAIL, **changes}
    return printed(arena, *SHOW)


# agent list


def test_agent_list_prints_name_status_created_and_url(arena: FakeArena) -> None:
    draft = {
        **AGENT_VIEW,
        "name": "faq",
        "deploymentPhase": None,
        "url": None,
    }
    archived = {
        **AGENT_VIEW,
        "name": "old-bot",
        "archivedAt": "2026-12-20T10:00:00Z",
        "url": None,
    }
    arena.routes[("GET", "agents")] = page(AGENT_VIEW, draft, archived)

    assert printed(arena, "agent", "list") == [
        "Name\tStatus\tCreated\tURL",
        "support\tServing\t2026-12-17 07:19\thttps://support.agents.test",
        "faq\tDraft\t2026-12-17 07:19\t",
        "old-bot\tArchived\t2026-12-17 07:19\t",
    ]


# agent show


def test_agent_show_prints_a_managed_agent_with_its_id_last(arena: FakeArena) -> None:
    assert printed(arena, *SHOW) == [
        "name: support",
        "status: Serving",
        "model: Qwen/Qwen3.6-35B-A3B, managed",
        "url: https://support.agents.test",
        "saves traces: yes, PII redacted",
        "created: 2026-12-17 07:19",
        f"id: {AGENT}",
    ]


def test_agent_show_of_a_draft_has_no_model_or_url(arena: FakeArena) -> None:
    draft = show(
        arena, deployment=None, currentDeploymentId=None, deploymentPhase=None, url=None
    )

    assert draft == [
        "name: support",
        "status: Draft",
        "saves traces: yes, PII redacted",
        "created: 2026-12-17 07:19",
        f"id: {AGENT}",
    ]


@pytest.mark.parametrize(
    ("changes", "status"),
    [
        ({"archivedAt": "2026-12-20T10:00:00Z"}, "Archived"),
        (
            {
                "deployment": {
                    **DEDICATED,
                    "reachable": False,
                    "unreachableReason": "The cluster's edge has no public address.",
                }
            },
            "Serving, not reachable: The cluster's edge has no public address.",
        ),
        (
            {"deploymentPhase": "Suspended", "suspendedBy": "credits"},
            "Suspended, out of credit",
        ),
        ({"deploymentPhase": "Stopped", "suspendedBy": "user"}, "Stopped"),
    ],
    ids=["archived", "not reachable", "out of credit", "stopped by a user"],
)
def test_agent_show_status_says_why_it_does_not_answer(
    arena: FakeArena, changes: dict[str, Any], status: str
) -> None:
    assert show(arena, **changes)[1] == f"status: {status}"


@pytest.mark.parametrize(
    ("deployment", "where"),
    [
        (DEDICATED, "dedicated on hosted"),
        ({**DEDICATED, "servedBy": "hostedGpu"}, "dedicated on hosted"),
        (
            {**DEDICATED, "servingMode": "byoc", "compute": "lab-a100"},
            "on your cluster lab-a100",
        ),
        (
            {**ON_PROVIDER_ACCOUNT, "servedBy": "clusterGpu"},
            "on your cluster lab-a100",
        ),
        (ON_PROVIDER_ACCOUNT, "on your cluster lab-a100 (provider account)"),
    ],
    ids=[
        "dedicated, older Arena",
        "dedicated",
        "cluster, older Arena",
        "cluster GPUs",
        "provider account",
    ],
)
def test_agent_show_names_the_model_version_and_where_it_runs(
    arena: FakeArena, deployment: dict[str, Any], where: str
) -> None:
    """The ``Model`` line tells a cluster's provider account from its GPUs."""
    assert show(arena, deployment=deployment)[2] == f"model: sft, best, {where}"


def test_agent_show_names_the_system_prompt_after_the_model(arena: FakeArena) -> None:
    lines = show(arena, deployment={**DEPLOYMENT_VIEW, "promptReference": "default:v1"})

    assert lines[2:5] == [
        "model: Qwen/Qwen3.6-35B-A3B, managed",
        "system prompt: default:v1",
        "url: https://support.agents.test",
    ]


@FAULTS
def test_agent_show_prints_the_model_versions_id_when_its_name_cannot_be_read(
    arena: FakeArena, fault: Fault
) -> None:
    arena.routes[("GET", VERSION_ROUTE)] = fault

    assert show(arena, deployment=DEDICATED)[2] == (
        f"model: {MODEL_VERSION}, dedicated on hosted"
    )


@pytest.mark.parametrize(
    ("record", "redact", "saves"),
    [(True, True, "yes, PII redacted"), (True, False, "yes"), (False, True, "no")],
)
def test_agent_show_says_whether_traces_are_saved_and_redacted(
    arena: FakeArena, record: bool, redact: bool, saves: str
) -> None:
    lines = show(arena, recordTraces=record, piiRedaction=redact)

    assert f"saves traces: {saves}" in lines


# create, rename and archive


@pytest.mark.parametrize(
    ("changes", "after"),
    [
        (
            {"firstDeployment": {**DEPLOYMENT_VIEW, "phase": "Pending"}},
            ["URL: https://support.agents.test", "Next: arena agent keys create"],
        ),
        (
            {"firstDeployment": {**DEDICATED, "phase": "Pending"}, "url": None},
            ["Next: arena agent keys create"],
        ),
        ({"firstDeployment": None, "url": None}, []),
    ],
    ids=["served", "served without a url", "draft"],
)
def test_agent_create_says_the_agent_is_current_its_url_and_the_next_command(
    arena: FakeArena, tmp_path: Path, changes: dict[str, Any], after: list[str]
) -> None:
    arena.routes[("POST", "agents")] = {
        **AGENT_VIEW,
        "currentDeploymentId": None,
        "orgFirstDeployment": False,
        **changes,
    }
    manifest = tmp_path / "agent.yaml"
    manifest.write_text("name: support\n", encoding="utf-8")

    lines = printed(arena, "agent", "create", "-f", str(manifest), "--yes")

    assert lines == [
        "Created support. It is now the current agent.",
        *after,
        f"Open: {arena.open_url(AGENT)}",
    ]


@pytest.mark.parametrize(
    ("name", "value", "changes", "lines"),
    [
        (
            "support",
            "triage",
            {},
            [
                "Created support. Current agent remains triage because ARENA_AGENT is set.",
                "URL: https://support.agents.test",
                "Next: arena agent keys create --agent support",
            ],
        ),
        (
            "support bot",
            "triage",
            {"url": None},
            [
                "Created support bot. Current agent remains triage because ARENA_AGENT is set.",
                "Next: arena agent keys create --agent 'support bot'",
            ],
        ),
        (
            "support",
            "tri\x1b[2Jage",
            {"firstDeployment": None, "url": None},
            [
                r"Created support. Current agent remains tri\x1b[2Jage because ARENA_AGENT is set."
            ],
        ),
    ],
    ids=["served", "a name to quote", "draft, with control characters"],
)
def test_agent_create_says_commands_still_act_on_arena_agent_while_it_is_set(
    arena: FakeArena,
    tmp_path: Path,
    name: str,
    value: str,
    changes: dict[str, Any],
    lines: list[str],
) -> None:
    arena.routes[("POST", "agents")] = {
        **AGENT_VIEW,
        "name": name,
        "firstDeployment": {**DEPLOYMENT_VIEW, "phase": "Pending"},
        "orgFirstDeployment": False,
        **changes,
    }
    manifest = tmp_path / "agent.yaml"
    manifest.write_text(f"name: {name}\n", encoding="utf-8")

    result = arena.cli(
        *("agent", "create", "-f", str(manifest), "--yes"), env={"ARENA_AGENT": value}
    )

    assert result.exit_code == 0, result.output
    assert result.stdout.splitlines() == [*lines, f"Open: {arena.open_url(AGENT)}"]


def test_agent_create_as_json_is_arenas_reply(arena: FakeArena, tmp_path: Path) -> None:
    created = {
        **AGENT_VIEW,
        "firstDeployment": {**DEPLOYMENT_VIEW, "phase": "Pending"},
        "orgFirstDeployment": False,
    }
    arena.routes[("POST", "agents")] = created
    manifest = tmp_path / "agent.yaml"
    manifest.write_text("name: support\n", encoding="utf-8")

    result = arena.cli("--json", "agent", "create", "-f", str(manifest), "--yes")

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == created


@pytest.mark.parametrize("output", ["compact", "table", "json"])
def test_control_characters_in_a_warning_of_agent_create_print_as_escapes(
    arena: FakeArena, tmp_path: Path, output: str
) -> None:
    arena.routes[("POST", "agents")] = {
        **AGENT_VIEW,
        "firstDeployment": {**DEPLOYMENT_VIEW, "phase": "Pending"},
        "orgFirstDeployment": False,
        "warnings": [RAW],
    }
    manifest = tmp_path / "agent.yaml"
    manifest.write_text("name: support\n", encoding="utf-8")

    result = arena.cli(
        "--output", output, "agent", "create", "-f", str(manifest), "--yes"
    )

    assert result.exit_code == 0, result.output
    assert ESCAPED in result.stderr


@pytest.mark.parametrize(
    ("args", "said"),
    [
        (("rename", "helpdesk"), "Renamed to helpdesk."),
        (("archive", "--yes"), "Archived support."),
    ],
    ids=["rename", "archive"],
)
def test_rename_and_archive_print_one_line(
    arena: FakeArena, args: tuple[str, ...], said: str
) -> None:
    assert printed(arena, "agent", *args, *ON_AGENT) == [said]


# The agent: line on stderr (docs/design/af14-1050-cli-wording.md promise 8)

RUNS = ("GET", f"{ROOT}/training-runs")
NAMED = f"agent: support ({AGENT})"


def agent_line(arena: FakeArena, *args: str, env: dict[str, str] | None = None) -> str:
    """The ``agent:`` line of ``agent runs list ARGS``."""
    result = arena.cli("agent", "runs", "list", *args, env=env)
    assert result.exit_code == 0, result.output
    [line] = result.stderr.splitlines()
    return line


@pytest.mark.parametrize(
    ("args", "env"),
    [((), {}), (ON_AGENT, {}), ((), {"ARENA_AGENT": AGENT})],
    ids=["saved", "--agent", "ARENA_AGENT"],
)
def test_the_agent_line_names_the_saved_agent_without_a_request(
    arena: FakeArena, args: tuple[str, ...], env: dict[str, str]
) -> None:
    printed(arena, "agent", "use", "support")
    arena.calls.clear()

    assert agent_line(arena, *args, env=env) == NAMED
    assert arena.paths() == [RUNS]


def test_the_agent_line_names_the_agent_just_created(
    arena: FakeArena, tmp_path: Path
) -> None:
    arena.routes[("POST", "agents")] = {
        **AGENT_VIEW,
        "firstDeployment": None,
        "orgFirstDeployment": False,
    }
    manifest = tmp_path / "agent.yaml"
    manifest.write_text("name: support\n", encoding="utf-8")
    printed(arena, "agent", "create", "-f", str(manifest), "--yes")

    assert agent_line(arena) == NAMED


def test_the_agent_line_has_the_new_name_of_the_saved_agent_once_renamed(
    arena: FakeArena,
) -> None:
    printed(arena, "agent", "use", "support")
    printed(arena, "agent", "rename", "helpdesk")

    assert agent_line(arena) == f"agent: helpdesk ({AGENT})"


def test_renaming_another_agent_keeps_the_saved_agents_name(arena: FakeArena) -> None:
    arena.routes[("PATCH", f"agents/{OTHER_AGENT}")] = {
        **AGENT_VIEW,
        "id": OTHER_AGENT,
        "name": "helpdesk",
    }
    printed(arena, "agent", "use", "support")
    printed(arena, "agent", "rename", "helpdesk", "--agent", OTHER_AGENT)

    assert agent_line(arena) == NAMED


def test_the_agent_line_of_another_agent_given_by_id_is_its_id(
    arena: FakeArena,
) -> None:
    printed(arena, "agent", "use", "support")

    assert agent_line(arena, "--agent", OTHER_AGENT) == f"agent: {OTHER_AGENT}"


def test_saving_another_agent_by_id_drops_the_name_of_the_last(
    arena: FakeArena,
) -> None:
    printed(arena, "agent", "use", "support")
    assert agent_line(arena) == NAMED

    printed(arena, "agent", "use", OTHER_AGENT)

    assert agent_line(arena) == f"agent: {OTHER_AGENT}"


def test_clearing_the_saved_agent_clears_its_name(arena: FakeArena) -> None:
    arena.routes[("GET", "users/me/orgs")] = ORGS
    printed(arena, "agent", "use", "support")
    assert agent_line(arena, *ON_AGENT) == NAMED

    printed(arena, "org", "use", "michael@agilerl.com")

    assert agent_line(arena, *ON_AGENT) == f"agent: {AGENT}"


def test_an_agent_saved_by_an_older_cli_shows_its_id_alone(
    arena: FakeArena, arena_home: Path
) -> None:
    settings = arena_home / ".arena" / "config.json"
    settings.parent.mkdir()
    settings.write_text(json.dumps({"agent": AGENT}), encoding="utf-8")

    assert agent_line(arena) == f"agent: {AGENT}"


def test_a_saved_name_that_is_not_text_shows_the_id_alone(
    arena: FakeArena, arena_home: Path
) -> None:
    printed(arena, "agent", "use", "support")
    path = arena_home / ".arena" / "config.json"
    settings = json.loads(path.read_text(encoding="utf-8"))
    assert "support" in settings.values()
    broken = {k: 7 if v == "support" else v for k, v in settings.items()}
    path.write_text(json.dumps(broken), encoding="utf-8")

    assert agent_line(arena) == f"agent: {AGENT}"


def test_the_agent_line_prints_control_characters_of_the_name_as_escapes(
    arena: FakeArena,
) -> None:
    arena.routes[("GET", "agents")] = page({**AGENT_VIEW, "name": RAW})
    printed(arena, "agent", "use", AGENT_VIEW["slug"])

    assert agent_line(arena) == f"agent: {ESCAPED} ({AGENT})"


# agent settings


@pytest.mark.parametrize("change", [(), ("--rate-limit", "60")], ids=["shown", "set"])
def test_agent_settings_print_the_same_lines_shown_or_changed(
    arena: FakeArena, change: tuple[str, ...]
) -> None:
    assert printed(arena, "agent", "settings", *change, *ON_AGENT) == [
        "rate limit: 60 calls per minute",
        "spend cap: $50.00 per month",
        "saves traces: yes",
        "pii redaction: on, all types",
        "harness: codex",
        "session idle: 30 minutes",
    ]


def test_agent_settings_that_are_not_set_say_none_or_default(arena: FakeArena) -> None:
    arena.routes[("GET", SETTINGS)] = {
        **SETTINGS_VIEW,
        "rateLimitRpm": None,
        "spendCapUsdMonth": None,
        "harness": None,
        "sessionIdleMinutes": None,
    }

    assert printed(arena, "agent", "settings", *ON_AGENT) == [
        "rate limit: none",
        "spend cap: none",
        "saves traces: yes",
        "pii redaction: on, all types",
        "session idle: default",
    ]


def test_agent_settings_say_no_when_traces_are_not_saved(arena: FakeArena) -> None:
    arena.routes[("GET", SETTINGS)] = {**SETTINGS_VIEW, "recordTraces": False}

    assert "saves traces: no" in printed(arena, "agent", "settings", *ON_AGENT)


@pytest.mark.parametrize(
    ("redact", "types", "shown"),
    [
        (True, ["EMAIL", "PHONE"], "on: EMAIL, PHONE"),
        (False, None, "off"),
        (False, ["EMAIL"], "off"),
    ],
    ids=["some types", "off", "off with types kept"],
)
def test_agent_settings_say_what_is_redacted(
    arena: FakeArena, redact: bool, types: list[str] | None, shown: str
) -> None:
    arena.routes[("GET", SETTINGS)] = {
        **SETTINGS_VIEW,
        "piiRedaction": redact,
        "piiEntityTypes": types,
    }

    lines = printed(arena, "agent", "settings", *ON_AGENT)

    assert f"pii redaction: {shown}" in lines


# Paging


@pytest.mark.parametrize(
    ("args", "path"),
    [
        (("agent", "list"), "agents"),
        (("agent", "traces", "list", *ON_AGENT), f"{ROOT}/traces"),
        (("agent", "environments", "list", *ON_AGENT), f"{ROOT}/environments"),
    ],
    ids=["agents", "traces", "environments"],
)
def test_a_list_with_more_to_come_says_so_on_stderr(
    arena: FakeArena, args: tuple[str, ...], path: str
) -> None:
    arena.routes[("GET", path)] = page(next_cursor="c2")

    result = arena.cli(*args)

    assert result.exit_code == 0, result.output
    assert "More: --cursor c2" in result.stderr.splitlines()
    assert "c2" not in result.stdout


def test_a_summary_with_more_agents_says_so_on_stderr(arena: FakeArena) -> None:
    arena.routes[("GET", "agents/summary")] = SUMMARY

    result = arena.cli("agent", "summary")

    assert result.exit_code == 0, result.output
    assert "More: --cursor next-page" in result.stderr.splitlines()
    assert "next-page" not in result.stdout


# Failures


@pytest.mark.parametrize(
    ("args", "route"),
    [
        (("list",), ("GET", "agents")),
        (("summary",), ("GET", "agents/summary")),
        (("show", *ON_AGENT), ("GET", ROOT)),
        (("rename", "helpdesk", *ON_AGENT), ("PATCH", ROOT)),
        (("archive", "--yes", *ON_AGENT), ("POST", f"{ROOT}/archive")),
        (("settings", *ON_AGENT), ("GET", SETTINGS)),
        (("settings", "--rate-limit", "60", *ON_AGENT), ("PATCH", SETTINGS)),
        (("metrics", *ON_AGENT), ("GET", f"{ROOT}/metrics")),
        (("managed-usage", *ON_AGENT), ("GET", f"{ROOT}/managed-usage")),
        (("traces", "list", *ON_AGENT), ("GET", f"{ROOT}/traces")),
        (("traces", "show", "01JS1", *ON_AGENT), ("GET", f"{ROOT}/traces/01JS1")),
    ],
    ids=lambda value: " ".join(value[:2]),
)
def test_a_failed_request_prints_arenas_error_and_nothing_on_stdout(
    arena: FakeArena, args: tuple[str, ...], route: tuple[str, str]
) -> None:
    arena.routes[route] = refused

    result = arena.cli("agent", *args)

    assert result.exit_code == 1, result.output
    assert "Not allowed here." in result.stderr
    assert result.stdout == ""


# --json


@pytest.mark.parametrize(
    ("args", "route", "reply"),
    [
        (("list",), ("GET", "agents"), page(AGENT_VIEW)),
        (
            ("show", *ON_AGENT),
            ("GET", ROOT),
            {**AGENT_DETAIL, "deployment": DEDICATED},
        ),
        (
            ("show", *ON_AGENT),
            ("GET", ROOT),
            {**AGENT_DETAIL, "deployment": ON_PROVIDER_ACCOUNT},
        ),
        (("rename", "helpdesk", *ON_AGENT), ("PATCH", ROOT), AGENT_VIEW),
        (("archive", "--yes", *ON_AGENT), ("POST", f"{ROOT}/archive"), AGENT_VIEW),
        (("settings", *ON_AGENT), ("GET", SETTINGS), SETTINGS_VIEW),
        (
            ("settings", "--rate-limit", "60", *ON_AGENT),
            ("PATCH", SETTINGS),
            SETTINGS_VIEW,
        ),
        (
            ("traces", "show", "01JS1", *ON_AGENT),
            ("GET", f"{ROOT}/traces/01JS1"),
            {"messages": [{"role": "user", "content": "hi"}]},
        ),
    ],
    ids=lambda value: " ".join(value[:2]) if isinstance(value, tuple) else "",
)
def test_json_is_arenas_reply_from_one_request(
    arena: FakeArena, args: tuple[str, ...], route: tuple[str, str], reply: Any
) -> None:
    arena.routes[route] = reply

    result = arena.cli("--json", "agent", *args)

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == reply
    assert arena.paths() == [route]
