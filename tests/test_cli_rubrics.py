# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""``arena agent rubrics`` sends the agent files contract's requests (AF7.5 L-R1)."""

from __future__ import annotations

import json
import threading
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import click.testing
import pytest
from click.testing import CliRunner

from agilerl.cli import main
from tests.arena_views import FILE_DETAIL
from tests.test_cli_prompts import AGENT, FakeArena, run

RUBRICS = f"/api/agents/{AGENT}/rubrics"
RUBRIC_TEXT = "def reward_fn(sample):\n    return 1.0\n"
OWN_KEY_JUDGE = {
    "kind": "own_key",
    "provider": "openai",
    "model": "gpt-5-mini",
    "base_url": None,
    "api_key_secret": "OPENAI_API_KEY",
}


@pytest.fixture
def arena_server() -> Iterator[FakeArena]:
    server = FakeArena()
    threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
    ).start()
    yield server
    server.shutdown()
    server.server_close()


@pytest.fixture
def rubric_file(tmp_path: Path) -> Path:
    path = tmp_path / "rubric.py"
    path.write_text(RUBRIC_TEXT, encoding="utf-8")
    return path


def sent(arena: FakeArena) -> tuple[str, str, Any]:
    """The one request ``arena`` got, with null metadata fields dropped."""
    [(method, path, body)] = arena.requests
    if isinstance(body, dict) and isinstance(body.get("metadata"), dict):
        metadata = {k: v for k, v in body["metadata"].items() if v is not None}
        body = {**body, "metadata": metadata}
    if isinstance(body, dict):
        body = {k: v for k, v in body.items() if v not in (None, [])}
    return method, path, body


def test_create_posts_name_and_body_to_the_rubrics_route(
    arena_server: FakeArena, rubric_file: Path
) -> None:
    """L-R1: create sends the contract's body, no ``source`` and no snake_case fields."""
    result = run(arena_server, "rubrics", "create", "quality", "-f", str(rubric_file))

    assert result.exit_code == 0, result.output
    assert sent(arena_server) == (
        "POST",
        RUBRICS,
        {"name": "quality", "body": RUBRIC_TEXT},
    )


def test_create_sends_title_tags_and_the_metadata_flags_as_metadata(
    arena_server: FakeArena, rubric_file: Path
) -> None:
    """L-R1: ``--entrypoint`` becomes ``metadata`` (cli-command-cleanup: was ``--rubric-name``)."""
    result = run(
        arena_server,
        "rubrics",
        "create",
        "quality",
        "-f",
        str(rubric_file),
        "--title",
        "Quality",
        "--tag",
        "prod",
        "--entrypoint",
        "SupportRubric",
    )

    assert result.exit_code == 0, result.output
    assert sent(arena_server) == (
        "POST",
        RUBRICS,
        {
            "name": "quality",
            "body": RUBRIC_TEXT,
            "title": "Quality",
            "tags": ["prod"],
            "metadata": {"entrypoint": "SupportRubric"},
        },
    )


@pytest.mark.parametrize("command", ["create", "push"])
def test_group_rubric_name_is_no_longer_an_option(
    arena_server: FakeArena, rubric_file: Path, command: str
) -> None:
    """AF7.2b G1: ``--group-rubric-name`` is refused and nothing is sent."""
    result = run(
        arena_server,
        "rubrics",
        command,
        "quality",
        "-f",
        str(rubric_file),
        "--group-rubric-name",
        "Group",
    )

    assert result.exit_code == 2, result.output
    assert "--group-rubric-name" in result.output
    assert arena_server.requests == []


def test_the_judge_flags_become_the_metadata_judge(
    arena_server: FakeArena, rubric_file: Path
) -> None:
    """L-R1: ``--judge-*`` build ``metadata.judge`` with ``JudgeChoice``'s JSON."""
    result = run(
        arena_server,
        "rubrics",
        "create",
        "quality",
        "-f",
        str(rubric_file),
        "--judge-model",
        "gpt-5-mini",
        "--judge-provider",
        "openai",
        "--judge-key-secret",
        "OPENAI_API_KEY",
    )

    assert result.exit_code == 0, result.output
    _, _, body = sent(arena_server)
    assert body["metadata"] == {"judge": OWN_KEY_JUDGE}


def test_push_posts_the_body_and_metadata_to_the_versions_route(
    arena_server: FakeArena, rubric_file: Path
) -> None:
    """L-R1: a push with a metadata flag sends that metadata."""
    result = run(
        arena_server,
        "rubrics",
        "push",
        "quality",
        "-f",
        str(rubric_file),
        "--entrypoint",
        "Mine",
    )

    assert result.exit_code == 0, result.output
    assert sent(arena_server) == (
        "POST",
        f"{RUBRICS}/quality/versions",
        {"body": RUBRIC_TEXT, "metadata": {"entrypoint": "Mine"}},
    )


def test_push_without_metadata_flags_sends_only_the_body(
    arena_server: FakeArena, rubric_file: Path
) -> None:
    """L-R1: no ``metadata`` key, so the current version's metadata is kept."""
    result = run(arena_server, "rubrics", "push", "quality", "-f", str(rubric_file))

    assert result.exit_code == 0, result.output
    assert arena_server.requests == [
        ("POST", f"{RUBRICS}/quality/versions", {"body": RUBRIC_TEXT})
    ]


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        (["list"], ("GET", RUBRICS, None)),
        (["versions", "quality"], ("GET", f"{RUBRICS}/quality/versions", None)),
        (["show", "quality"], ("GET", f"{RUBRICS}/quality", None)),
        (["show", "quality:v2"], ("GET", f"{RUBRICS}/quality/versions/2", None)),
        (
            ["set-current", "quality", "v1"],
            ("PUT", f"{RUBRICS}/quality/current", {"version": 1}),
        ),
        (
            ["label", "quality", "--title", "Quality", "--tag", "prod"],
            ("PATCH", f"{RUBRICS}/quality", {"title": "Quality", "tags": ["prod"]}),
        ),
        (
            ["archive", "quality", "v1", "--yes"],
            ("POST", f"{RUBRICS}/quality/versions/1/archive", None),
        ),
        (
            ["archive", "quality", "--yes"],
            ("POST", f"{RUBRICS}/quality/archive", None),
        ),
        (["judge-options"], ("GET", f"{RUBRICS}/judge-options", None)),
    ],
)
def test_each_verb_sends_the_contracts_route_and_body(
    arena_server: FakeArena, args: list[str], expected: tuple[str, str, Any]
) -> None:
    """L-R1: the factory's verbs, plus ``judge-options``."""
    result = run(arena_server, "rubrics", *args)

    assert result.exit_code == 0, result.output
    assert arena_server.requests == [expected]


def test_archive_without_a_version_or_yes_asks_and_sends_nothing_on_no(
    arena_server: FakeArena,
) -> None:
    """AF14.378: archiving a whole rubric asks first, as ``environments archive`` does."""
    result = CliRunner().invoke(
        main,
        ["agent", "rubrics", "archive", "quality", "--agent", AGENT],
        env={"ARENA_API_KEY": "cli-key", "ARENA_BASE_URL": arena_server.url},
        input="n\n",
    )

    assert result.exit_code != 0, result.output
    assert arena_server.requests == []


def test_a_prompt_archive_still_needs_a_version(arena_server: FakeArena) -> None:
    """AF14.378, AF7.26: rubrics, evals and eval suites archive as a whole; prompts don't."""
    result = run(arena_server, "prompts", "archive", "support-system")

    assert result.exit_code == 2, result.output
    assert arena_server.requests == []


def test_show_json_prints_the_version_as_json(arena_server: FakeArena) -> None:
    """L-R1: the factory's ``--json`` prints the answer."""
    result = run(arena_server, "rubrics", "show", "quality", "--json")

    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["name"] == "support-system"


def test_a_positional_path_is_a_usage_error_naming_f(
    arena_server: FakeArena, rubric_file: Path
) -> None:
    """L-R1: the factory's ``-f FILE`` rule."""
    result = run(arena_server, "rubrics", "create", "quality", str(rubric_file))

    assert result.exit_code == 2, result.output
    assert "-f" in result.output
    assert arena_server.requests == []


REFUSAL = "No cluster on Google Cloud can check it."


@pytest.fixture
def refusing_arena() -> Iterator[Callable[[str | None], str]]:
    """Starts Arena on loopback answering every save with ``checkRefusal``; returns its URL."""
    servers: list[ThreadingHTTPServer] = []

    def start(refusal: str | None) -> str:
        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                self.rfile.read(int(self.headers.get("Content-Length", 0)))
                payload = json.dumps(
                    {
                        **FILE_DETAIL,
                        "name": "quality",
                        "version": 1,
                        "reference": "quality:v1",
                        "checkRefusal": refusal,
                        "trainingRefusal": None,
                    }
                ).encode()
                self.send_response(201 if self.path.endswith("/rubrics") else 200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *_args: object) -> None:
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
        ).start()
        servers.append(server)
        return f"http://127.0.0.1:{server.server_address[1]}"

    yield start
    for server in servers:
        server.shutdown()
        server.server_close()


def save_rubric(url: str, verb: str, rubric_file: Path) -> click.testing.Result:
    return CliRunner().invoke(
        main,
        ["agent", "rubrics", verb, "quality", "-f", str(rubric_file), "--agent", AGENT],
        env={"ARENA_API_KEY": "cli-key", "ARENA_BASE_URL": url},
    )


@pytest.mark.parametrize("verb", ["create", "push"])
def test_a_saved_version_says_why_no_cluster_may_check_it(
    refusing_arena: Callable[[str | None], str], rubric_file: Path, verb: str
) -> None:
    """R9, L-R1: ``checkRefusal`` goes to stderr and the save still succeeds."""
    result = save_rubric(refusing_arena(REFUSAL), verb, rubric_file)

    assert result.exit_code == 0, result.output
    assert REFUSAL in result.stderr
    assert REFUSAL not in result.stdout


@pytest.mark.parametrize("verb", ["create", "push"])
def test_a_saved_version_with_a_null_refusal_prints_nothing_extra(
    refusing_arena: Callable[[str | None], str], rubric_file: Path, verb: str
) -> None:
    """R9, L-R1: a null ``checkRefusal`` adds no line."""
    result = save_rubric(refusing_arena(None), verb, rubric_file)

    assert result.exit_code == 0, result.output
    assert [
        line for line in result.stderr.splitlines() if not line.startswith("agent:")
    ] == []


VERTEX_ONLY = (
    "Your organisation buys Arena through Google Cloud Marketplace, "
    "so judges must run on Vertex AI."
)


@pytest.fixture
def invalid_rubric_arena() -> Iterator[str]:
    """Starts Arena on loopback answering every save with a 422 field error; yields its URL."""
    invalid = {
        "error": "invalid_rubric_version",
        "description": "The rubric version has invalid fields; nothing was saved.",
        "errors": [{"path": "metadata.judge.provider", "message": VERTEX_ONLY}],
    }

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            self.rfile.read(int(self.headers.get("Content-Length", 0)))
            payload = json.dumps(invalid).encode()
            self.send_response(422)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *_args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
    ).start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


def test_a_422_shows_each_field_error_with_its_path(
    invalid_rubric_arena: str, rubric_file: Path
) -> None:
    """L-R1: a refused save names each field and why, as the contract's 422 carries them."""
    result = save_rubric(invalid_rubric_arena, "create", rubric_file)

    # Rich wraps long lines; the checks read the words, not the breaks.
    shown = " ".join(result.stderr.split())
    assert result.exit_code == 1
    assert "invalid fields; nothing was saved." in shown
    assert f"metadata.judge.provider: {VERTEX_ONLY}" in shown
