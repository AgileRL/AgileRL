# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""A mistake on the command line gets one line that says how to fix it, and ``--json`` always prints JSON."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator

import click
import httpx
import pytest
from click.testing import CliRunner, Result

from agilerl.cli import main
from agilerl.cli_common import Settings
from agilerl.cli_common import arena as arena_client
from tests.arena_views import ENVIRONMENT_VIEW
from tests.test_cli_command_cleanup import (
    AGENT,
    ENV,
    ENV_VERSION,
    ROOT,
    SECRET_ROW,
    FakeArena,
    serve,
)

ENV_VERSIONS = f"{ROOT}/environments/{ENV}/versions"


@pytest.fixture
def arena() -> Iterator[FakeArena]:
    yield from serve(FakeArena())


def test_json_after_the_command_says_where_it_goes(arena: FakeArena) -> None:
    result = arena.cli("agent", "runs", "list", "--json")

    assert result.exit_code == 2
    assert (
        "--json must be placed before the command: arena --json agent runs list"
        in result.output
    )
    assert arena.calls == []


def test_a_root_option_that_takes_a_value_is_shown_with_one(arena: FakeArena) -> None:
    result = arena.cli("agent", "runs", "list", "--timeout", "5")

    assert result.exit_code == 2
    assert "arena --timeout VALUE agent runs list" in result.output


def test_version_after_a_command_is_no_such_option(arena: FakeArena) -> None:
    result = arena.cli("credits", "--version")

    assert result.exit_code == 2
    assert "No such option" in result.output


def test_an_option_no_command_has_is_still_no_such_option(arena: FakeArena) -> None:
    result = arena.cli("credits", "--jsn")

    assert result.exit_code == 2
    assert "No such option" in result.output


def test_an_environment_version_with_two_sources_is_one_line_without_a_traceback(
    arena: FakeArena,
) -> None:
    result = arena.agent(
        *("environments", "versions", "add", ENV, "v1"),
        *("--url", "http://env:1", "--image", "ghcr.io/acme/env:1", "--port", "80"),
    )

    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit)
    assert (
        "Specify exactly one of --files, --package, --image, or --url." in result.output
    )
    assert arena.writes() == []


def test_an_image_version_without_a_port_leaves_the_port_to_arena(
    arena: FakeArena,
) -> None:
    arena.routes[("POST", ENV_VERSIONS)] = {
        "id": ENV_VERSION,
        "environmentId": ENV,
        "versionName": "v1",
    }

    result = arena.agent(
        *("environments", "versions", "add", ENV, "v1"),
        *("--image", "ghcr.io/acme/env:1"),
    )

    assert result.exit_code == 0, result.output
    [(_, path, sent)] = arena.writes()
    assert path == ENV_VERSIONS
    assert sent.get("port") is None


@pytest.mark.parametrize(
    ("flags", "sent"), [((), True), (("--hide-failed",), False)], ids=["bare", "hide"]
)
def test_environment_versions_list_shows_failed_versions_unless_hidden(
    arena: FakeArena, flags: tuple[str, ...], sent: bool
) -> None:
    arena.routes[("GET", f"{ROOT}/environments/{ENV}")] = ENVIRONMENT_VIEW

    result = arena.agent("environments", "versions", "list", ENV, *flags)

    assert result.exit_code == 0, result.output
    [query] = arena.gets(ENV_VERSIONS)
    assert (query.get("includeFailed") == "true") is sent


def test_secrets_set_without_a_terminal_names_value(arena: FakeArena) -> None:
    result = arena.cli("secrets", "set", "OPENAI_API_KEY")

    assert result.exit_code == 2
    assert (
        "No interactive terminal; pipe the value via stdin or pass --value."
        in " ".join(result.output.split())
    )
    assert arena.calls == []


def test_secrets_set_reads_a_piped_value(arena: FakeArena) -> None:
    result = CliRunner().invoke(
        main,
        ["secrets", "set", "OPENAI_API_KEY", "--yes"],
        env=arena.env("cli-key"),
        input="sk-piped\n",
    )

    assert result.exit_code == 0, result.output
    path = "organizations/current/secrets/OPENAI_API_KEY"
    assert arena.writes() == [("PUT", path, {"value": "sk-piped"})]


def test_chat_without_a_key_names_the_command_that_makes_one(arena: FakeArena) -> None:
    result = arena.agent("chat", "hello")

    assert result.exit_code == 2
    assert "arena agent keys create" in " ".join(result.output.split())
    assert arena.calls == []


@pytest.mark.parametrize(
    ("args", "printed"),
    [
        (
            ("secrets", "set", "OPENAI_API_KEY", "--value", "sk-test", "--yes"),
            {"saved": "OPENAI_API_KEY"},
        ),
        (
            ("secrets", "delete", "OPENAI_API_KEY", "--yes"),
            {"deleted": "OPENAI_API_KEY"},
        ),
        (
            ("agent", "environments", "archive", ENV, "--yes", "--agent", AGENT),
            {"archived": ENV},
        ),
        (
            (
                *("agent", "environments", "versions", "delete", ENV, ENV_VERSION),
                *("--yes", "--agent", AGENT),
            ),
            {"deleted": ENV_VERSION},
        ),
    ],
    ids=lambda value: " ".join(value[:4]) if isinstance(value, tuple) else "",
)
def test_a_command_that_shows_no_record_prints_its_outcome_as_json(
    arena: FakeArena, args: tuple[str, ...], printed: dict[str, str]
) -> None:
    arena.routes[("GET", "organizations/current/secrets")] = [SECRET_ROW]

    result = arena.cli(*args, json_output=True)

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == printed


@pytest.mark.parametrize("command", [("eval-runs", "stop"), ("runs", "stop")])
def test_stopping_a_run_accepts_yes(arena: FakeArena, command: tuple[str, str]) -> None:
    run = "01JR0000000000000000000001"

    result = arena.agent(*command, run, "--yes")

    assert result.exit_code == 0, result.output
    [(method, path, _)] = arena.writes()
    assert (method, path.endswith(f"{run}/stop")) == ("POST", True)


def run_cli_with_transport(
    arena: FakeArena,
    args: tuple[str, ...],
    handler: Callable[[httpx.Request], httpx.Response],
) -> Result:
    """Invoke the CLI with ``args`` and run one request through ``arena`` using ``handler``."""

    @click.command("timeout-probe")
    @click.pass_obj
    def probe(settings: Settings) -> None:
        with arena_client(settings) as client:
            old = client.http
            client.http = httpx.Client(
                base_url=old.base_url,
                timeout=old.timeout,
                headers=old.headers,
                follow_redirects=old.follow_redirects,
                transport=httpx.MockTransport(handler),
            )
            old.close()
            client.request("GET", "users/me")

    main.add_command(probe)
    try:
        return arena.cli(*args, "timeout-probe")
    finally:
        main.commands.pop("timeout-probe", None)


def cli_request_limits(arena: FakeArena, *args: str) -> dict[str, float | None]:
    """Run one CLI request with ``args`` and return its ``httpx`` timeout limits."""
    seen: list[dict[str, float | None]] = []

    def record(request: httpx.Request) -> httpx.Response:
        seen.append(dict(request.extensions["timeout"]))
        return httpx.Response(200, json={})

    result = run_cli_with_transport(arena, args, record)
    assert result.exit_code == 0, result.output
    [limits] = seen
    return limits


def test_cli_waits_75_seconds_for_an_answer_and_30_seconds_to_connect_by_default(
    arena: FakeArena,
) -> None:
    limits = cli_request_limits(arena)

    assert limits["read"] == 75
    assert limits["connect"] == 30


def test_cli_timeout_flag_applies_to_both_connecting_and_answering(
    arena: FakeArena,
) -> None:
    limits = cli_request_limits(arena, "--timeout", "5")

    assert limits["read"] == 5
    assert limits["connect"] == 5


def test_cli_explicit_timeout_75_sets_both_connecting_and_answering(
    arena: FakeArena,
) -> None:
    limits = cli_request_limits(arena, "--timeout", "75")

    assert limits["connect"] == 75
    assert limits["read"] == 75


def test_cli_read_timeout_exits_1_and_keeps_arena_api_error_in_json(
    arena: FakeArena,
) -> None:
    def fail(request: httpx.Request) -> httpx.Response:
        msg = "timed out"
        raise httpx.ReadTimeout(msg, request=request)

    result = run_cli_with_transport(arena, ("--json",), fail)

    assert result.exit_code == 1
    payload = json.loads(result.stderr)
    assert payload["type"] == "ArenaAPIError"
    assert f"Arena at {arena.url} did not respond within 75s." in payload["error"]
    assert "Could not reach" not in payload["error"]
