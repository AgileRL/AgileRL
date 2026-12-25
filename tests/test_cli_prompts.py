# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""The agent files verbs of ``agent prompts``, ``evals``, ``eval-suites`` and ``harness-configs`` send the contract's requests."""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import click.testing
import pytest
from click.testing import CliRunner

from agilerl.cli import main
from tests.arena_views import JUDGE_OPTIONS
from tests.test_cli_eval_output import RESOLVED_SUITE

AGENT = "01JF8Z5R2M3N4P5Q6R7S8T9V0W"
USER_REF = {
    "id": "01JF8Z5R2M3N4P5Q6R7S8T9V0Z",
    "email": "ada@example.com",
    "name": "Ada",
}
VERSION_VIEW = {
    "id": "01JF8Z5R2M3N4P5Q6R7S8T9V0Y",
    "version": 1,
    "reference": "support-system:v1",
    "sha256": "a68b5c8217a9e8ddc40b9a09c2850bc4fb37978642e1f74396762d926a3c06a5",
    "sizeBytes": 61,
    "isCurrent": True,
    "createdBy": USER_REF,
    "createdAt": "2026-12-09T10:00:00Z",
    "archivedAt": None,
    "check": None,
    "metadata": {},
}
DETAIL_VIEW = {**VERSION_VIEW, "name": "support-system", "body": "You are terse.\n"}
FILE_VIEW = {
    "id": "01JF8Z5R2M3N4P5Q6R7S8T9V0X",
    "name": "support-system",
    "title": None,
    "tags": [],
    "createdAt": "2026-12-09T10:00:00Z",
    "updatedAt": "2026-12-09T10:00:00Z",
    "currentVersion": VERSION_VIEW,
}
# The catalog's built-in v0 of the codex harness, as its route serves it.
CODEX_V0 = "harness: codex\n# model_reasoning_effort: medium\n"


def answer(method: str, path: str) -> tuple[int, Any]:
    """The contract's answer to ``method path``; a string is served as YAML."""
    if path == "/api/harnesses/codex/builtin-config":
        return 200, CODEX_V0
    rest = path.split("/")[5:]  # after /api/agents/{agentId}/{kind}
    if rest == ["judge-options"]:
        return 200, JUDGE_OPTIONS
    if method == "GET" and not rest:
        return 200, [FILE_VIEW]
    if method == "GET" and rest[1:] == ["versions"]:
        return 200, [VERSION_VIEW]
    if rest[1:] == ["resolved"]:
        return 200, RESOLVED_SUITE
    if method in ("PUT", "PATCH"):
        return 200, FILE_VIEW
    if method == "POST" and rest[1:] == ["archive"]:
        return 200, {
            **FILE_VIEW,
            "currentVersion": {**VERSION_VIEW, "archivedAt": "2026-12-09T11:00:00Z"},
        }
    if method == "POST" and rest[-1:] == ["archive"]:
        return 200, {**VERSION_VIEW, "archivedAt": "2026-12-09T11:00:00Z"}
    return (201 if method == "POST" else 200), DETAIL_VIEW


class FakeArena(ThreadingHTTPServer):
    """Arena on loopback: answers each request as the contract does and records it."""

    def __init__(self) -> None:
        self.requests: list[tuple[str, str, Any]] = []
        arena = self

        class Handler(BaseHTTPRequestHandler):
            def handle_any(self) -> None:
                length = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(length)) if length else None
                arena.requests.append((self.command, self.path, body))
                status, data = answer(self.command, self.path.split("?")[0])
                text = isinstance(data, str)
                payload = (data if text else json.dumps(data)).encode()
                self.send_response(status)
                kind = "application/yaml" if text else "application/json"
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            do_GET = do_POST = do_PUT = do_PATCH = handle_any

            def log_message(self, *_args: object) -> None:
                pass

        super().__init__(("127.0.0.1", 0), Handler)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}"


@pytest.fixture
def fake_arena() -> Iterator[FakeArena]:
    server = FakeArena()
    thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
    )
    thread.start()
    yield server
    server.shutdown()
    server.server_close()


@pytest.fixture
def prompt_file(tmp_path: Path) -> Path:
    path = tmp_path / "system.md"
    path.write_text(PROMPT_TEXT, encoding="utf-8")
    return path


# Not ASCII, so a file read in another encoding would differ.
PROMPT_TEXT = "Réponds en français, sans détour. 日本語も可。\n"
PROMPTS = f"/api/agents/{AGENT}/prompts"


def run(arena: FakeArena, *args: str) -> click.testing.Result:
    """Run ``arena agent ARGS --agent AGENT`` against ``arena``."""
    return CliRunner().invoke(
        main,
        ["agent", *args, "--agent", AGENT],
        env={"ARENA_API_KEY": "cli-key", "ARENA_BASE_URL": arena.url},
    )


def without_empty(body: dict[str, Any]) -> dict[str, Any]:
    """``body`` without the optional fields sent as null or empty."""
    return {key: value for key, value in body.items() if value not in (None, [])}


@pytest.mark.parametrize("version", ["v1", "1"])
def test_set_current_sets_the_prompts_current_version(
    fake_arena: FakeArena, version: str
) -> None:
    """AF6.1d promise 46."""
    result = run(fake_arena, "prompts", "set-current", "support-system", version)

    assert result.exit_code == 0, result.output
    assert fake_arena.requests == [
        ("PUT", f"{PROMPTS}/support-system/current", {"version": 1})
    ]


def test_list_gets_the_prompts(fake_arena: FakeArena) -> None:
    """AF6.1e L1."""
    result = run(fake_arena, "prompts", "list")

    assert result.exit_code == 0, result.output
    assert fake_arena.requests == [("GET", PROMPTS, None)]


def test_create_posts_the_name_and_the_files_text(
    fake_arena: FakeArena, prompt_file: Path
) -> None:
    """AF6.1e L1: ``-f FILE`` is read as UTF-8."""
    result = run(
        fake_arena, "prompts", "create", "support-system", "-f", str(prompt_file)
    )

    assert result.exit_code == 0, result.output
    [(method, path, body)] = fake_arena.requests
    assert (method, path) == ("POST", PROMPTS)
    assert without_empty(body) == {"name": "support-system", "body": PROMPT_TEXT}


def test_create_sends_the_title_and_each_tag(
    fake_arena: FakeArena, prompt_file: Path
) -> None:
    """AF6.1e L1."""
    result = run(
        fake_arena,
        "prompts",
        "create",
        "support-system",
        "--file",
        str(prompt_file),
        "--title",
        "Support agent",
        "--tag",
        "prod",
        "--tag",
        "v2-beta",
    )

    assert result.exit_code == 0, result.output
    [(method, path, body)] = fake_arena.requests
    assert (method, path) == ("POST", PROMPTS)
    assert without_empty(body) == {
        "name": "support-system",
        "body": PROMPT_TEXT,
        "title": "Support agent",
        "tags": ["prod", "v2-beta"],
    }


def test_push_posts_only_the_files_text_to_the_versions(
    fake_arena: FakeArena, prompt_file: Path
) -> None:
    """AF6.1e L1: no ``metadata``, so the current version's metadata is kept."""
    result = run(
        fake_arena, "prompts", "push", "support-system", "-f", str(prompt_file)
    )

    assert result.exit_code == 0, result.output
    assert fake_arena.requests == [
        ("POST", f"{PROMPTS}/support-system/versions", {"body": PROMPT_TEXT})
    ]


def test_versions_gets_the_prompts_versions(fake_arena: FakeArena) -> None:
    """AF6.1e L1."""
    result = run(fake_arena, "prompts", "versions", "support-system")

    assert result.exit_code == 0, result.output
    assert fake_arena.requests == [("GET", f"{PROMPTS}/support-system/versions", None)]


@pytest.mark.parametrize(
    ("reference", "path"),
    [
        ("support-system", "/support-system"),
        ("support-system:v2", "/support-system/versions/2"),
    ],
)
def test_show_gets_the_current_version_or_the_one_named(
    fake_arena: FakeArena, reference: str, path: str
) -> None:
    """AF6.1e L1."""
    result = run(fake_arena, "prompts", "show", reference)

    assert result.exit_code == 0, result.output
    assert fake_arena.requests == [("GET", f"{PROMPTS}{path}", None)]


def test_show_json_prints_the_version_as_json(fake_arena: FakeArena) -> None:
    """AF6.1e L1."""
    result = run(fake_arena, "prompts", "show", "support-system", "--json")

    assert result.exit_code == 0, result.output
    assert json.loads(result.output) == DETAIL_VIEW


def test_label_patches_the_title_and_tags(fake_arena: FakeArena) -> None:
    """AF6.1e L1."""
    result = run(
        fake_arena,
        "prompts",
        "label",
        "support-system",
        "--title",
        "Support agent",
        "--tag",
        "prod",
        "--tag",
        "v2-beta",
    )

    assert result.exit_code == 0, result.output
    assert fake_arena.requests == [
        (
            "PATCH",
            f"{PROMPTS}/support-system",
            {"title": "Support agent", "tags": ["prod", "v2-beta"]},
        )
    ]


def test_label_with_only_tags_leaves_the_title_out(fake_arena: FakeArena) -> None:
    """AF6.1e L1: an omitted field is unchanged, ``title: null`` would clear it."""
    result = run(fake_arena, "prompts", "label", "support-system", "--tag", "prod")

    assert result.exit_code == 0, result.output
    assert fake_arena.requests == [
        ("PATCH", f"{PROMPTS}/support-system", {"tags": ["prod"]})
    ]


def test_label_clear_title_sends_a_null_title(fake_arena: FakeArena) -> None:
    """AF6.1e L1."""
    result = run(fake_arena, "prompts", "label", "support-system", "--clear-title")

    assert result.exit_code == 0, result.output
    assert fake_arena.requests == [
        ("PATCH", f"{PROMPTS}/support-system", {"title": None})
    ]


def test_archive_posts_to_the_versions_archive_route(fake_arena: FakeArena) -> None:
    """AF6.1e L1."""
    result = run(fake_arena, "prompts", "archive", "support-system", "v1", "--yes")

    assert result.exit_code == 0, result.output
    assert [(m, p) for m, p, _ in fake_arena.requests] == [
        ("POST", f"{PROMPTS}/support-system/versions/1/archive")
    ]


def test_archiving_a_whole_eval_asks_and_sends_nothing_on_no(
    fake_arena: FakeArena,
) -> None:
    """AF7.26, "What the user sees"."""
    result = CliRunner().invoke(
        main,
        ["agent", "evals", "archive", "refunds-tset", "--agent", AGENT],
        env={"ARENA_API_KEY": "cli-key", "ARENA_BASE_URL": fake_arena.url},
        input="n\n",
    )

    assert result.exit_code != 0, result.output
    assert "Archive eval refunds-tset?" in result.output
    assert fake_arena.requests == []


@pytest.mark.parametrize("kind", ["evals", "eval-suites"])
def test_archiving_a_whole_file_names_it(fake_arena: FakeArena, kind: str) -> None:
    """docs/design/af14-760-cli-output.md, "MR 2 in detail"."""
    result = run(fake_arena, kind, "archive", "support-system", "--yes")

    assert result.exit_code == 0, result.output
    assert result.stdout == "Archived support-system.\n"


@pytest.mark.parametrize("kind", ["evals", "eval-suites"])
def test_json_of_archiving_a_whole_file_is_arenas_reply(
    fake_arena: FakeArena, kind: str
) -> None:
    result = CliRunner().invoke(
        main,
        ["--json", "agent", kind, "archive", "support-system", "--yes"],
        env={
            "ARENA_API_KEY": "cli-key",
            "ARENA_BASE_URL": fake_arena.url,
            "ARENA_AGENT": AGENT,
        },
    )

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == {
        **FILE_VIEW,
        "currentVersion": {**VERSION_VIEW, "archivedAt": "2026-12-09T11:00:00Z"},
    }


@pytest.mark.parametrize("kind", ["prompts", "harness-configs"])
@pytest.mark.parametrize("verb", ["create", "push"])
def test_a_positional_path_is_a_usage_error_naming_f(
    fake_arena: FakeArena, prompt_file: Path, kind: str, verb: str
) -> None:
    """AF6.1e L2."""
    result = run(fake_arena, kind, verb, "support-system", str(prompt_file))

    assert result.exit_code == 2, result.output
    assert "-f" in result.output
    assert fake_arena.requests == []


HARNESS_CONFIGS = f"/api/agents/{AGENT}/harness-configs"


@pytest.mark.parametrize(
    ("args", "request_sent"),
    [
        (["list"], ("GET", HARNESS_CONFIGS, None)),
        (
            ["create", "codex", "-f", "FILE", "--title", "Codex", "--tag", "prod"],
            (
                "POST",
                HARNESS_CONFIGS,
                {
                    "name": "codex",
                    "body": PROMPT_TEXT,
                    "title": "Codex",
                    "tags": ["prod"],
                },
            ),
        ),
        (
            ["push", "codex", "-f", "FILE"],
            ("POST", f"{HARNESS_CONFIGS}/codex/versions", {"body": PROMPT_TEXT}),
        ),
        (["versions", "codex"], ("GET", f"{HARNESS_CONFIGS}/codex/versions", None)),
        (["show", "codex"], ("GET", f"{HARNESS_CONFIGS}/codex", None)),
        (["show", "codex:v2"], ("GET", f"{HARNESS_CONFIGS}/codex/versions/2", None)),
        (
            ["label", "codex", "--title", "Codex"],
            ("PATCH", f"{HARNESS_CONFIGS}/codex", {"title": "Codex"}),
        ),
        (
            ["set-current", "codex", "v2"],
            ("PUT", f"{HARNESS_CONFIGS}/codex/current", {"version": 2}),
        ),
        (
            ["archive", "codex", "v1", "--yes"],
            ("POST", f"{HARNESS_CONFIGS}/codex/versions/1/archive", None),
        ),
    ],
)
def test_harness_config_verbs_use_the_agent_files_contract(
    fake_arena: FakeArena,
    prompt_file: Path,
    args: list[str],
    request_sent: tuple[str, str, Any],
) -> None:
    """AF13.4q CLI: harness configs take the AF6.1e contract's verbs, as evals do."""
    args = [str(prompt_file) if arg == "FILE" else arg for arg in args]

    result = run(fake_arena, "harness-configs", *args)

    assert result.exit_code == 0, result.output
    assert fake_arena.requests == [request_sent]


def test_harness_config_show_v0_prints_the_harness_builtin_config(
    fake_arena: FakeArena,
) -> None:
    """AF13.4q CLI: ``NAME:v0`` is the catalog's built-in, not a stored version; AF14.760: it has no heading."""
    result = run(fake_arena, "harness-configs", "show", "codex:v0")

    assert result.exit_code == 0, result.output
    assert fake_arena.requests == [("GET", "/api/harnesses/codex/builtin-config", None)]
    assert result.stdout == CODEX_V0 + "\n"
    assert [
        line for line in result.stderr.splitlines() if not line.startswith("agent:")
    ] == []


def test_harness_config_show_v0_o_saves_the_harness_builtin_config(
    fake_arena: FakeArena, tmp_path: Path
) -> None:
    saved = tmp_path / "codex.yaml"

    result = run(fake_arena, "harness-configs", "show", "codex:v0", "-o", str(saved))

    assert result.exit_code == 0, result.output
    assert saved.read_bytes() == CODEX_V0.encode()


EVALS = f"/api/agents/{AGENT}/evals"
SUITES = f"/api/agents/{AGENT}/eval-suites"


def test_evals_create_posts_the_eval_file_to_the_evals_route(
    fake_arena: FakeArena, tmp_path: Path
) -> None:
    eval_file = tmp_path / "eval.yaml"
    eval_file.write_text("source:\n  dataset: traffic\nrubric: default\n")

    result = run(fake_arena, "evals", "create", "refunds", "-f", str(eval_file))

    assert result.exit_code == 0, result.output
    [(method, path, body)] = fake_arena.requests
    assert (method, path) == ("POST", EVALS)
    assert without_empty(body) == {
        "name": "refunds",
        "body": "source:\n  dataset: traffic\nrubric: default\n",
    }


def test_evals_list_lists_the_eval_files(fake_arena: FakeArena) -> None:
    result = run(fake_arena, "evals", "list")

    assert result.exit_code == 0, result.output
    assert fake_arena.requests == [("GET", EVALS, None)]


@pytest.mark.parametrize(
    ("reference", "path"),
    [
        ("release", f"{SUITES}/release/resolved"),
        ("release:v2", f"{SUITES}/release/resolved?version=2"),
    ],
)
def test_eval_suites_resolve_gets_the_resolved_suite(
    fake_arena: FakeArena, reference: str, path: str
) -> None:
    result = run(fake_arena, "eval-suites", "resolve", reference)

    assert result.exit_code == 0, result.output
    assert fake_arena.requests == [("GET", path, None)]
