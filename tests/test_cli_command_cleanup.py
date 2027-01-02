# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""The ``arena`` command set after the cleanup (docs/design/cli-command-cleanup.md).

Arena is a loopback HTTP server that answers each ``(method, path)`` with a
canned body and records every request.
"""

from __future__ import annotations

import json
import re
import signal
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlsplit

import httpx
import pytest
from click.testing import CliRunner, Result

from agilerl.cli import main
from agilerl.config import store_key, stored_key
from agilerl.manifest_flags import bundled_schema
from tests.arena_views import (
    ANY_WRITE,
    DATASET_VERSION_VIEW,
    DATASET_VIEW,
    DEPLOYED_VIEW,
    ENV_VERSION_VIEW,
    ENVIRONMENT_VIEW,
    EVAL_QUOTE,
    REVISION_VIEW,
    SESSION_VIEW,
    SUITE_RUN_VIEW,
    VERSION_ITEM,
)
from tests.test_cli_train import QUOTE as TRAINING_QUOTE

AGENT = "01JA0000000000000000000001"
VERSION = "01JV0000000000000000000001"
OTHER_VERSION = "01JV0000000000000000000002"
DATASET = "01JD0000000000000000000001"
RUN = "01JR0000000000000000000001"
CHECKPOINT = "01JC0000000000000000000001"
ENV = "01JE0000000000000000000001"
ENV_VERSION = "01JE0000000000000000000002"
DEPLOYMENT = "01JP0000000000000000000001"
EVAL_RUN = "01JX0000000000000000000001"
CLUSTER = "01JF0000000000000000000001"
CLI_KEY = "01JK0000000000000000000001"
ROOT = f"agents/{AGENT}"
# Seconds a stream waits for the CLI's re-lists before it gives up on them.
STREAM_WAIT_S = 5
# Seconds between a stream's keep-alive comments.
KEEP_ALIVE_S = 0.05


def page(*rows: dict[str, Any], next_cursor: str | None = None) -> dict[str, Any]:
    """One page of a paged list route."""
    return {
        "items": list(rows),
        "nextCursor": next_cursor,
        "hasMore": next_cursor is not None,
    }


@dataclass
class Stream:
    """A server-sent event stream: ``events``, then Ctrl-C once ``path`` has answered ``interrupt_after`` GETs, else the stream closes."""

    events: list[bytes]
    path: str
    interrupt_after: int | None = None


class FakeArena(ThreadingHTTPServer):
    """Arena on loopback: answers each ``(method, path)`` from ``routes`` and records the calls.

    A route is a body (200), ``204``, a :class:`Stream`, or a function of the
    query returning ``(status, body)``. A path without a route gets
    every view's fields for a write and an empty page for a read.
    """

    def __init__(self) -> None:
        self.routes: dict[tuple[str, str], Any] = {}
        self.calls: list[tuple[str, str, dict[str, str], Any]] = []
        # The Idempotency-Key header of each call that sent one.
        self.keys: list[str] = []
        # The (method, path) of each reply sent in full.
        self.answered: list[tuple[str, str]] = []
        self.got = threading.Condition()
        arena = self

        class Handler(BaseHTTPRequestHandler):
            def handle_any(self) -> None:
                url = urlsplit(self.path)
                path = url.path.removeprefix("/api/")
                query = dict(parse_qsl(url.query))
                length = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(length)) if length else None
                arena.calls.append((self.command, path, query, body))
                if key := self.headers.get("Idempotency-Key"):
                    arena.keys.append(key)
                answer = arena.routes.get((self.command, path))
                if isinstance(answer, Stream):
                    self.stream(answer)
                    return
                if callable(answer):
                    status, reply = answer(query)
                elif answer == 204:
                    status, reply = 204, None
                elif answer is not None:
                    status, reply = 200, answer
                elif self.command == "GET":
                    status, reply = 200, page()
                else:
                    status, reply = (
                        200,
                        {
                            **ANY_WRITE,
                            "id": "01JZ0000000000000000000001",
                            "revision": 3,
                            "phase": "Pending",
                            "compute": "hosted",
                        },
                    )
                self.send_response(status)
                if reply is None:
                    self.end_headers()
                else:
                    payload = json.dumps(reply).encode()
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                self.wfile.flush()
                with arena.got:
                    arena.answered.append((self.command, path))
                    arena.got.notify_all()

            def stream(self, stream: Stream) -> None:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for event in stream.events:
                    self.wfile.write(event)
                    self.wfile.flush()
                if stream.interrupt_after is None:
                    return
                answered = ("GET", stream.path)
                if self.keep_alive(
                    lambda: arena.answered.count(answered) >= stream.interrupt_after
                ):
                    # Ctrl-C reaches the CLI as from a terminal: SIGINT to the thread running it.
                    signal.pthread_kill(threading.main_thread().ident, signal.SIGINT)
                    # The stream stays open until the CLI hangs up, so the Ctrl-C ends it, not a close.
                    self.keep_alive(lambda: False)

            def keep_alive(self, done: Callable[[], bool]) -> bool:
                """Send keep-alive comments, as Arena's stream does, so a reader by lines sees the last event.

                :param done: When to stop; checked as each answer is recorded.
                :return: False once the client has hung up, else True when ``done`` or STREAM_WAIT_S.
                """
                deadline = time.monotonic() + STREAM_WAIT_S
                while time.monotonic() < deadline:
                    with arena.got:
                        if done():
                            return True
                        arena.got.wait(timeout=KEEP_ALIVE_S)
                    try:
                        self.wfile.write(b": keep-alive\n\n")
                        self.wfile.flush()
                    except OSError:
                        return False
                return True

            do_GET = do_POST = do_PUT = do_PATCH = do_DELETE = handle_any

            def log_message(self, *_args: object) -> None:
                pass

        super().__init__(("127.0.0.1", 0), Handler)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}"

    def open_url(self, *what: str) -> str:
        """The web app address that opens ``what``: an agent's id, then a kind and its id."""
        return "/".join([self.url, "open", *what])

    def env(self, api_key: str | None = "cli-key") -> dict[str, str | None]:
        """The environment that points the CLI here; ``api_key=None`` leaves the stored key to sign in."""
        return {
            "ARENA_API_KEY": api_key,
            "ARENA_BASE_URL": self.url,
            "ARENA_OUTPUT": None,
        }

    def cli(
        self,
        *args: str,
        json_output: bool = False,
        api_key: str | None = "cli-key",
        env: dict[str, str] | None = None,
        terminal_input: str | None = None,
    ) -> Result:
        """Run ``arena [--json] ARGS`` against this Arena, typing ``terminal_input`` at any prompt."""
        options = ["--json"] if json_output else []
        return CliRunner().invoke(
            main,
            [*options, *args],
            input=terminal_input,
            env={**self.env(api_key), **(env or {})},
        )

    def agent(
        self, *args: str, json_output: bool = False, terminal_input: str | None = None
    ) -> Result:
        """Run ``arena [--json] agent ARGS --agent AGENT``."""
        return self.cli(
            "agent",
            *args,
            "--agent",
            AGENT,
            json_output=json_output,
            terminal_input=terminal_input,
        )

    def writes(self) -> list[tuple[str, str, Any]]:
        """Each request that is not a GET: method, path and body."""
        return [(m, p, b) for m, p, _, b in self.calls if m != "GET"]

    def paths(self) -> list[tuple[str, str]]:
        """The method and path of each request."""
        return [(m, p) for m, p, _, _ in self.calls]

    def gets(self, path: str) -> list[dict[str, str]]:
        """The query of each GET of ``path``."""
        return [q for m, p, q, _ in self.calls if (m, p) == ("GET", path)]


def refused(_query: dict[str, str]) -> tuple[int, Any]:
    """A route that answers 403."""
    return 403, {"error": "forbidden", "description": "Not allowed here."}


def dropped(_query: dict[str, str]) -> tuple[int, Any]:
    """A route that closes the connection without an answer."""
    raise ConnectionAbortedError


def serve(server: FakeArena) -> Iterator[FakeArena]:
    """Run ``server`` while a test uses it."""
    # A short poll, so shutdown returns at once.
    thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
    )
    thread.start()
    yield server
    server.shutdown()
    server.server_close()


@pytest.fixture
def arena() -> Iterator[FakeArena]:
    yield from serve(FakeArena())


def warm_cli() -> None:
    """Run one command: the first in a process loads the CLI's commands and its HTTP client.

    Called at import, so collection pays for it and no test's timing does.
    """
    server = FakeArena()
    thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
    )
    thread.start()
    server.agent("deployments", "list")
    server.shutdown()
    server.server_close()


warm_cli()


def serve_versions(arena: FakeArena) -> None:
    """The agent's model versions: ``VERSION`` is labelled "best"."""
    arena.routes[("GET", f"{ROOT}/model-versions")] = page(
        {"id": VERSION, "label": "best"}
    )


def write_yaml(tmp_path: Path, text: str, name: str = "body.yaml") -> str:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return str(path)


# Promise 1: removed and merged commands.


@pytest.mark.parametrize(
    "args",
    [
        ("agent", "promotions"),
        ("agent", "update", "-f", "settings.yaml"),
        ("agent", "versions", "get", VERSION),
        ("agent", "rubrics", "update", "quality", "--title", "Q"),
        ("agent", "datasets", "exclude", "calls", "k1"),
        ("agent", "datasets", "hold-out", "calls", "k1"),
        ("agent", "datasets", "train", "calls", "k1"),
        ("agent", "datasets", "clear", "calls", "k1"),
        ("agent", "datasets", "edit", "calls", "-f", "split.yaml"),
        ("targets", "fit", "-f", "train.yaml"),
        ("clusters", "token", CLUSTER),
        ("clusters", "revoke-token", CLUSTER, "tok-1"),
        ("clusters", "status"),
        ("clusters", "storage", CLUSTER),
        ("agent", "environments", "versions", "rebuild", ENV, ENV_VERSION, "--yes"),
    ],
    ids=lambda args: " ".join(args[:4]),
)
def test_a_removed_command_is_no_such_command_and_sends_nothing(
    arena: FakeArena, args: tuple[str, ...]
) -> None:
    """Promise 1."""
    on_agent = ("--agent", AGENT) if args[0] == "agent" else ()
    result = arena.cli(*args, *on_agent)

    assert result.exit_code == 2, result.output
    assert "No such command" in result.output
    assert arena.calls == []


@pytest.mark.parametrize("flag", ["--enable", "--disable"])
def test_regions_no_longer_switches_a_region_by_flag(
    arena: FakeArena, flag: str
) -> None:
    """Promise 1: ``regions ID --enable R`` became ``regions enable ID R``."""
    result = arena.cli("clusters", "regions", CLUSTER, flag, "r")

    assert result.exit_code == 2, result.output
    assert not [call for call in arena.calls if call[0] != "GET"]


# Promise 2: one deploy request.


@pytest.mark.parametrize("serving", [None, DEPLOYMENT], ids=["first", "swap"])
def test_deploy_sends_one_post_to_deployments_whether_or_not_the_agent_serves(
    arena: FakeArena, serving: str | None
) -> None:
    """Promise 2: the CLI sends one POST without reading the agent to choose a route."""
    arena.routes[("GET", ROOT)] = {"id": AGENT, "currentDeploymentId": serving}

    result = arena.agent("deploy", "--version", VERSION, "--yes")

    assert result.exit_code == 0, result.output
    assert [(m, p) for m, p, _, _ in arena.calls] == [("POST", f"{ROOT}/deployments")]


def test_deploy_sends_the_eval_run_it_names(arena: FakeArena) -> None:
    """Changed, ``agent deploy``: ``--eval-run`` names the eval a swap links."""
    result = arena.agent(
        "deploy", "--version", VERSION, "--eval-run", EVAL_RUN, "--yes"
    )

    assert result.exit_code == 0, result.output
    [(_, _, body)] = arena.writes()
    assert body["evalRunId"] == EVAL_RUN


def test_deploy_prints_the_servers_warning(arena: FakeArena) -> None:
    """Changed, ``agent deploy``: a swap with no finished eval warns, and the CLI prints it."""
    warning = "No finished eval found for this version."
    arena.routes[("POST", f"{ROOT}/deployments")] = {
        **DEPLOYED_VIEW,
        "warnings": [warning],
    }

    result = arena.agent("deploy", "--version", VERSION, "--yes")

    assert result.exit_code == 0, result.output
    assert warning in result.stderr


def test_deploy_help_says_a_model_version_or_a_catalog_model(arena: FakeArena) -> None:
    """Changed, ``agent deploy``: the help names both things it serves."""
    result = arena.cli("agent", "deploy", "--help")

    assert result.exit_code == 0, result.output
    assert "a model version or catalog model" in " ".join(result.output.split())


# Promise 4: the serving history.

# A deploy whose candidate reads no images: callers lose images.
FEATURE_CHECK = {
    "ok": False,
    "checkedAt": "2026-12-14T09:59:00Z",
    "candidateModelVersionId": VERSION,
    "current": {"readsImages": True, "contextTokens": 32768},
    "candidate": {"readsImages": False, "contextTokens": 32768},
    "warnings": ["images"],
}
DEPLOYED = {
    **REVISION_VIEW,
    "id": DEPLOYMENT,
    "revision": 2,
    "phase": "Serving",
    "change": {
        "action": "deploy",
        "createdAt": "2026-12-14T10:00:00Z",
        "eval": None,
        "by": {
            "id": "01JU0000000000000000000001",
            "email": "ada@example.com",
            "name": "Ada Lovelace",
        },
        "fromModelVersionId": OTHER_VERSION,
        "fromModelVersionLabel": "older",
        "evalRunId": EVAL_RUN,
        "featureCheck": FEATURE_CHECK,
    },
}
FIRST_DEPLOY = {
    **REVISION_VIEW,
    "id": "01JP0000000000000000000002",
    "modelVersionId": OTHER_VERSION,
    "revision": 1,
    "phase": "Stopped",
    "change": None,
}
# What promise 4 shows of DEPLOYED's change.
CHANGE_SHOWN = ("deploy", "ada@example.com", "older", EVAL_RUN, "images")


def test_deployments_list_shows_each_revisions_change(arena: FakeArena) -> None:
    """Promise 4: how it started and who."""
    arena.routes[("GET", f"{ROOT}/deployments")] = page(DEPLOYED, FIRST_DEPLOY)

    result = arena.agent("deployments", "list")

    assert result.exit_code == 0, result.output
    shown = " ".join(result.output.split())
    for value in CHANGE_SHOWN[:2]:
        assert value in shown, value


def test_deployments_list_shows_no_change_for_a_first_deploy(
    arena: FakeArena,
) -> None:
    """Promise 4: a first deploy shows none of the change fields."""
    arena.routes[("GET", f"{ROOT}/deployments")] = page(FIRST_DEPLOY)

    result = arena.agent("deployments", "list")

    assert result.exit_code == 0, result.output
    # The action word, deploy, may name a column, so only the change's values count.
    for value in CHANGE_SHOWN[1:]:
        assert value not in result.output, value


def test_deployments_show_prints_the_revisions_change(arena: FakeArena) -> None:
    """Promise 4: ``deployments show`` has the same change fields for one revision."""
    arena.routes[("GET", f"{ROOT}/deployments/{DEPLOYMENT}")] = {
        **DEPLOYED_VIEW,
        "change": DEPLOYED["change"],
    }

    result = arena.agent("deployments", "show", DEPLOYMENT)

    assert result.exit_code == 0, result.output
    shown = " ".join(result.output.split())
    for value in CHANGE_SHOWN:
        assert value in shown, value


def test_a_revision_made_by_a_prompt_change_shows_the_prompt(
    arena: FakeArena,
) -> None:
    """Walkthrough row 39 (22 Dec regression): ``prompts serve`` made a revision that read ``first deploy``."""
    revision = {
        **DEPLOYED,
        "promptReference": "triage-notes:v3",
        "change": {
            **DEPLOYED["change"],
            "action": "prompt",
            "fromModelVersionId": None,
            "fromModelVersionLabel": None,
            "evalRunId": None,
            "featureCheck": None,
        },
    }
    arena.routes[("GET", f"{ROOT}/deployments")] = page(revision)

    result = arena.agent("deployments", "list")

    assert result.exit_code == 0, result.output
    assert "prompt triage-notes:v3" in result.output
    assert "ada@example.com" in result.output
    assert "first deploy" not in result.output


def test_org_list_marks_an_archived_organization(arena: FakeArena) -> None:
    """Walkthrough row 54 (22 Dec regression): an archived organization read as a normal one."""
    live = {
        "id": "01JZ0000000000000000000001",
        "name": "Acme",
        "role": "owner",
        "organizationType": "byoc",
        "isCurrent": True,
        "archivedAt": None,
    }
    archived = {
        **live,
        "id": "01JZ0000000000000000000002",
        "name": "Old Acme",
        "isCurrent": False,
        "archivedAt": "2026-12-20T10:00:00Z",
    }
    arena.routes[("GET", "users/me/orgs")] = [live, archived]

    result = arena.cli("org", "list")
    as_json = arena.cli("org", "list", json_output=True)

    assert result.exit_code == 0, result.output
    assert "Old Acme (archived)" in result.output
    assert result.output.count("(archived)") == 1
    assert json.loads(as_json.stdout) == [live, archived]


def test_datasets_list_shows_how_far_a_validating_import_is(arena: FakeArena) -> None:
    """Walkthrough row 75 (22 Dec regression): an import redacted for hours read only ``Validating``."""
    ready = {
        **DATASET_VIEW,
        "name": "helpdesk",
        "kind": "traces",
        "rowCount": 12,
        "conditions": [
            {"type": "Ready", "status": "True", "reason": "Ready", "message": "Done."}
        ],
    }
    progress = "Replacing personal data with tags: 1,015 of 15,806 rows"
    validating = {
        **ready,
        "name": "capybara",
        "phase": "Validating",
        "conditions": [
            {
                "type": "Ready",
                "status": "False",
                "reason": "Redacting",
                "message": progress,
            }
        ],
    }
    arena.routes[("GET", f"{ROOT}/datasets")] = [validating, ready]

    result = arena.agent("datasets", "list")
    as_json = arena.agent("datasets", "list", json_output=True)

    assert result.exit_code == 0, result.output
    assert f"Validating: {progress}" in result.output
    assert "Done." not in result.output
    assert json.loads(as_json.stdout) == [validating, ready]


# Promise 6: secrets set is one write, a PUT.

# A SecretView, as GET organizations/current/secrets lists it.
SECRET_ROW = {
    "name": "OPENAI_API_KEY",
    "lastFour": "abcd",
    "createdAt": "2026-12-01T10:00:00Z",
    "updatedAt": "2026-12-01T10:00:00Z",
    "updatedBy": None,
}


@pytest.mark.parametrize(
    ("listed", "status", "confirm"),
    [([], 201, ()), ([SECRET_ROW], 200, ("--yes",))],
    ids=["new", "existing"],
)
def test_secrets_set_sends_one_put_and_succeeds(
    arena: FakeArena,
    listed: list[dict[str, str]],
    status: int,
    confirm: tuple[str, ...],
) -> None:
    """Promise 6: it may read the list first (promise 42), then writes once, with a PUT and no POST."""
    path = "organizations/current/secrets/OPENAI_API_KEY"
    arena.routes[("GET", "organizations/current/secrets")] = listed
    arena.routes[("PUT", path)] = lambda _query: (status, {"name": "OPENAI_API_KEY"})

    result = arena.cli(
        "secrets", "set", "OPENAI_API_KEY", "--value", "sk-test", *confirm
    )

    assert result.exit_code == 0, result.output
    assert [(m, p) for m, p, _ in arena.writes()] == [("PUT", path)]


# Promise 7: paging.

PAGED = [
    (("runs", "list"), f"{ROOT}/training-runs"),
    (("model-versions", "list"), f"{ROOT}/model-versions"),
    (("deployments", "list"), f"{ROOT}/deployments"),
    (("eval-runs", "list"), f"{ROOT}/eval-suite-runs"),
]


@pytest.mark.parametrize(("args", "path"), PAGED, ids=lambda v: str(v))
def test_a_paged_list_sends_the_page_size_and_cursor(
    arena: FakeArena, args: tuple[str, ...], path: str
) -> None:
    """Promise 7."""
    result = arena.agent(*args, "--page-size", "5", "--cursor", "c1")

    assert result.exit_code == 0, result.output
    [query] = arena.gets(path)
    assert query["pageSize"] == "5"
    assert query["cursor"] == "c1"


@pytest.mark.parametrize(("args", "path"), PAGED, ids=lambda v: str(v))
def test_a_paged_list_prints_the_next_cursor(
    arena: FakeArena, args: tuple[str, ...], path: str
) -> None:
    """Promise 7."""
    arena.routes[("GET", path)] = page(next_cursor="next-c2")

    result = arena.agent(*args)

    assert result.exit_code == 0, result.output
    assert "next-c2" in result.output


def test_model_versions_list_all_asks_for_every_kind(arena: FakeArena) -> None:
    """Paging: ``model-versions list --all`` lists every kind of version."""
    result = arena.agent("model-versions", "list", "--all")

    assert result.exit_code == 0, result.output
    [query] = arena.gets(f"{ROOT}/model-versions")
    assert query.get("kind") in (None, "all")
    assert query != {}


def test_model_versions_list_names_each_version_by_its_display_name_first(
    arena: FakeArena,
) -> None:
    """``model-versions list`` leads with the name the web app shows."""
    arena.routes[("GET", f"{ROOT}/model-versions")] = page(
        {**VERSION_ITEM, "displayName": "sft, best"}
    )

    result = arena.agent("model-versions", "list")

    assert result.exit_code == 0, result.output
    [header, row] = result.stdout.splitlines()
    assert header.startswith("Version\t")
    assert row.startswith("sft, best\t")


# Promise 8: an environment version lookup sees Failed and archived versions.

ENV_VERSIONS = f"{ROOT}/environments/{ENV}/versions"


def serve_hidden_env_version(arena: FakeArena) -> None:
    """``broken`` is a Failed, archived version, listed only when asked for both."""
    broken = {
        **ENV_VERSION_VIEW,
        "id": ENV_VERSION,
        "versionName": "broken",
        "phase": "Failed",
        "archivedAt": "2026-12-10T10:00:00Z",
    }

    def versions(query: dict[str, str]) -> tuple[int, dict[str, Any]]:
        both = (
            query.get("includeArchived") == "true"
            and query.get("includeFailed") == "true"
        )
        return 200, page(broken) if both else page()

    arena.routes[("GET", ENV_VERSIONS)] = versions
    arena.routes[("GET", f"{ROOT}/environments")] = page({"id": ENV, "name": "gsm"})
    arena.routes[("GET", f"{ROOT}/environments/{ENV}")] = {"id": ENV, "name": "gsm"}
    arena.routes[("GET", f"{ENV_VERSIONS}/{ENV_VERSION}")] = broken


@pytest.mark.parametrize(
    "args",
    [
        ("environments", "versions", "show", ENV, "broken"),
        ("environments", "versions", "delete", ENV, "broken", "--yes"),
        ("environments", "set-current", ENV, "broken"),
        ("environments", "versions", "copy", ENV, "broken", "--name", "fixed"),
    ],
    ids=["show", "delete", "set-current", "copy"],
)
def test_an_env_version_name_finds_a_failed_or_archived_version(
    arena: FakeArena, args: tuple[str, ...]
) -> None:
    """Promise 8."""
    serve_hidden_env_version(arena)

    result = arena.agent(*args)

    assert result.exit_code == 0, result.output
    named = [
        (m, p)
        for m, p, _, b in arena.calls
        if ENV_VERSION in p or ENV_VERSION in json.dumps(b)
    ]
    assert named, arena.calls


def test_env_versions_list_sends_include_archived_and_include_failed(
    arena: FakeArena,
) -> None:
    """Promise 36."""
    arena.routes[("GET", f"{ROOT}/environments/{ENV}")] = ENVIRONMENT_VIEW

    result = arena.agent(
        "environments",
        "versions",
        "list",
        ENV,
        "--include-archived",
        "--include-failed",
    )

    assert result.exit_code == 0, result.output
    [query] = arena.gets(ENV_VERSIONS)
    assert query["includeArchived"] == "true"
    assert query["includeFailed"] == "true"


# Promises 9 and 10: dataset pins and splits.

DATASETS = f"{ROOT}/datasets"
DATASET_VERSIONS = f"{DATASETS}/{DATASET}/versions"


def serve_dataset(arena: FakeArena) -> None:
    arena.routes[("GET", DATASETS)] = [{"id": DATASET, "name": "calls"}]
    arena.routes[("POST", DATASET_VERSIONS)] = {
        **DATASET_VERSION_VIEW,
        "reference": "calls:v2",
    }
    arena.routes[("GET", f"{DATASETS}/{DATASET}/rows")] = {
        "rows": [{"key": "k1"}],
        "nextCursor": None,
    }


@pytest.mark.parametrize(
    ("state", "sent"),
    [("exclude", "exclude"), ("held-out", "held_out"), ("train", "train")],
)
def test_pin_sends_one_version_with_an_override_per_key(
    arena: FakeArena, state: str, sent: str
) -> None:
    """Promise 9."""
    serve_dataset(arena)

    result = arena.agent(
        "datasets", "pin", "calls", "k1", "k2", "--state", state, "--reason", "dup"
    )

    assert result.exit_code == 0, result.output
    assert arena.writes() == [
        (
            "POST",
            DATASET_VERSIONS,
            {
                "overrides": [
                    {"rowKey": "k1", "state": sent, "reason": "dup"},
                    {"rowKey": "k2", "state": sent, "reason": "dup"},
                ]
            },
        )
    ]


def test_pin_state_none_clears_the_pin(arena: FakeArena) -> None:
    """Promise 9."""
    serve_dataset(arena)

    result = arena.agent("datasets", "pin", "calls", "k1", "--state", "none")

    assert result.exit_code == 0, result.output
    [(_, path, body)] = arena.writes()
    assert path == DATASET_VERSIONS
    assert [(o["rowKey"], o["state"]) for o in body["overrides"]] == [("k1", None)]


def test_split_with_no_flags_is_a_usage_error_without_a_request(
    arena: FakeArena,
) -> None:
    """Promise 10."""
    serve_dataset(arena)

    result = arena.agent("datasets", "split", "calls")

    assert result.exit_code == 2, result.output
    assert arena.calls == []


def test_split_with_a_file_sends_the_files_split_and_overrides(
    arena: FakeArena, tmp_path: Path
) -> None:
    """Removed or merged: ``datasets edit -f`` is ``datasets split NAME -f FILE``."""
    serve_dataset(arena)
    path = write_yaml(
        tmp_path,
        "held_out_fraction: 0.25\n"
        "overrides:\n"
        "  'chat-1': {state: exclude, reason: test traffic}\n",
    )

    result = arena.agent("datasets", "split", "calls", "-f", path)

    assert result.exit_code == 0, result.output
    [(_, sent_to, body)] = arena.writes()
    assert sent_to == DATASET_VERSIONS
    assert body["heldOutFraction"] == 0.25
    assert body["overrides"] == [
        {"rowKey": "chat-1", "state": "exclude", "reason": "test traffic"}
    ]


# Promise 13: following traces.

TRACES = f"{ROOT}/traces"
CHANGED = b"event: changed\ndata: " + AGENT.encode() + b"\n\n"


def serve_stream(arena: FakeArena, stream: Stream) -> None:
    arena.routes[("GET", TRACES)] = page(SESSION_VIEW)
    arena.routes[("GET", f"{TRACES}/stream")] = stream


@pytest.fixture
def ctrl_c() -> Iterator[None]:
    """Ctrl-C raises KeyboardInterrupt, as in a terminal; a CI runner may start the tests with SIGINT ignored."""
    before = signal.signal(signal.SIGINT, signal.default_int_handler)
    yield
    signal.signal(signal.SIGINT, before)


@pytest.mark.usefixtures("ctrl_c")
def test_follow_prints_the_newest_page_then_again_after_each_change_until_interrupted(
    arena: FakeArena,
) -> None:
    """Promise 13; failure spec: Ctrl-C exits 0."""
    # The newest page, then once per change: three lists before the Ctrl-C.
    serve_stream(arena, Stream([CHANGED, CHANGED], TRACES, interrupt_after=3))

    result = arena.agent("traces", "list", "--follow")

    assert result.exit_code == 0, result.output
    assert len(arena.gets(TRACES)) == 3
    assert len(arena.gets(f"{TRACES}/stream")) == 1


def test_follow_ends_with_exit_1_when_the_stream_closes(arena: FakeArena) -> None:
    """Failure spec: a dropped stream ends the command; no reconnect loop."""
    serve_stream(arena, Stream([CHANGED], TRACES))

    result = arena.agent("traces", "list", "--follow")

    assert result.exit_code == 1, result.output
    assert "The trace stream closed. Run the command again to reconnect." in " ".join(
        result.output.split()
    )
    assert len(arena.gets(f"{TRACES}/stream")) == 1
    assert len(arena.gets(TRACES)) == 2


# Promise 14: each new command sends the route in its row.

NEW_COMMANDS = [
    (
        ("runs", "archive", RUN, "--yes"),
        "POST",
        f"{ROOT}/training-runs/{RUN}/archive",
    ),
    (
        ("runs", "checkpoints", "delete", RUN, CHECKPOINT, "--yes"),
        "DELETE",
        f"{ROOT}/training-runs/{RUN}/checkpoints/{CHECKPOINT}",
    ),
    (
        ("model-versions", "add", "--checkpoint", CHECKPOINT),
        "POST",
        f"{ROOT}/checkpoints/{CHECKPOINT}/registry",
    ),
    (("datasets", "retry", DATASET), "POST", f"{DATASETS}/{DATASET}/retry"),
    (
        ("environments", "update", ENV, "--name", "gsm-2", "--description", "Maths"),
        "PATCH",
        f"{ROOT}/environments/{ENV}",
    ),
    (
        ("environments", "versions", "archive", ENV, ENV_VERSION, "--yes"),
        "POST",
        f"{ENV_VERSIONS}/{ENV_VERSION}/archive",
    ),
    (
        ("environments", "versions", "rebuild-image", ENV, ENV_VERSION, "--yes"),
        "POST",
        f"{ENV_VERSIONS}/{ENV_VERSION}/sandbox-image",
    ),
]


def serve_named_items(arena: FakeArena) -> None:
    """List routes a name lookup may read, each holding the item the test names by id."""
    arena.routes[("GET", DATASETS)] = [{"id": DATASET, "name": "calls"}]
    arena.routes[("GET", f"{ROOT}/training-runs")] = page({"id": RUN, "name": "sft"})
    arena.routes[("GET", f"{ROOT}/environments")] = page({"id": ENV, "name": "gsm"})
    arena.routes[("GET", ENV_VERSIONS)] = page(
        {"id": ENV_VERSION, "versionName": "v1", "phase": "Ready"}
    )


@pytest.mark.parametrize(("args", "method", "path"), NEW_COMMANDS, ids=lambda v: str(v))
def test_a_new_agent_command_sends_its_route(
    arena: FakeArena, args: tuple[str, ...], method: str, path: str
) -> None:
    """Promise 14."""
    serve_named_items(arena)

    result = arena.agent(*args)

    assert result.exit_code == 0, result.output
    assert [(m, p) for m, p, _ in arena.writes()] == [(method, path)]


def test_environments_update_sends_the_name_and_description(arena: FakeArena) -> None:
    """Promise 14: ``environments update ENV [--name] [--description]``."""
    serve_named_items(arena)

    result = arena.agent(
        "environments", "update", ENV, "--name", "gsm-2", "--description", "Maths"
    )

    assert result.exit_code == 0, result.output
    assert arena.writes() == [
        (
            "PATCH",
            f"{ROOT}/environments/{ENV}",
            {"name": "gsm-2", "description": "Maths"},
        )
    ]


@pytest.mark.parametrize(
    ("args", "method", "path"),
    [row for row in NEW_COMMANDS if row[1] != "DELETE"],
    ids=lambda v: str(v),
)
def test_a_new_agent_command_prints_the_reply_as_json(
    arena: FakeArena, args: tuple[str, ...], method: str, path: str
) -> None:
    """Promise 14: ``--json`` prints the reply, as the group's siblings do."""
    serve_named_items(arena)
    reply = {**ANY_WRITE, "id": "01JZ0000000000000000000009", "name": "reply"}
    arena.routes[(method, path)] = reply

    result = arena.agent(*args, json_output=True)

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == reply


CLI_KEYS = "users/me/cli-keys"
KEY_ROWS = [
    {
        "id": CLI_KEY,
        "kind": "user_cli",
        "agentId": None,
        "publicId": "ak_laptop",
        "label": "laptop",
        "secretLastFour": "wxyz",
        "createdAt": "2026-12-01T10:00:00Z",
        "expiresAt": None,
        "lastUsedAt": None,
        "revokedAt": None,
        "rotatedFromId": None,
    }
]


def test_cli_keys_list_reads_the_users_cli_keys(arena: FakeArena) -> None:
    """Promise 14."""
    arena.routes[("GET", CLI_KEYS)] = KEY_ROWS

    result = arena.cli("cli-keys", "list")

    assert result.exit_code == 0, result.output
    assert [(m, p) for m, p, _, _ in arena.calls] == [("GET", CLI_KEYS)]
    assert "laptop" in result.output


def test_cli_keys_list_prints_the_reply_as_json(arena: FakeArena) -> None:
    """Promise 14."""
    arena.routes[("GET", CLI_KEYS)] = KEY_ROWS

    result = arena.cli("cli-keys", "list", json_output=True)

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == KEY_ROWS


def test_cli_keys_revoke_deletes_the_key(arena: FakeArena) -> None:
    """Promise 14."""
    arena.routes[("GET", CLI_KEYS)] = KEY_ROWS
    arena.routes[("DELETE", f"{CLI_KEYS}/{CLI_KEY}")] = 204

    result = arena.cli("cli-keys", "revoke", CLI_KEY, "--yes")

    assert result.exit_code == 0, result.output
    assert [(m, p) for m, p, _ in arena.writes()] == [
        ("DELETE", f"{CLI_KEYS}/{CLI_KEY}")
    ]


def test_cli_keys_revoke_of_the_key_in_use_says_to_log_in_again(
    arena: FakeArena,
) -> None:
    """Promise 30."""
    store_key({"token": "secret", "id": CLI_KEY}, arena.url)
    arena.routes[("GET", CLI_KEYS)] = KEY_ROWS
    arena.routes[("DELETE", f"{CLI_KEYS}/{CLI_KEY}")] = 204

    result = arena.cli("cli-keys", "revoke", CLI_KEY, "--yes", api_key=None)

    assert result.exit_code == 0, result.output
    assert ("DELETE", f"{CLI_KEYS}/{CLI_KEY}", None) in arena.writes()
    assert "arena login" in result.output


def test_cli_keys_revoke_by_label_revokes_the_live_key(arena: FakeArena) -> None:
    """Promise 50: a revoked or expired key with the same label is not looked at."""
    stale = {**KEY_ROWS[0], "createdAt": "2026-11-01T10:00:00Z"}
    arena.routes[("GET", CLI_KEYS)] = [
        {
            **stale,
            "id": "01JK0000000000000000000008",
            "expiresAt": None,
            "revokedAt": "2026-11-02T10:00:00Z",
        },
        {
            **stale,
            "id": "01JK0000000000000000000009",
            "expiresAt": "2026-11-03T10:00:00Z",
            "revokedAt": None,
        },
        *KEY_ROWS,
    ]
    arena.routes[("DELETE", f"{CLI_KEYS}/{CLI_KEY}")] = 204

    result = arena.cli("cli-keys", "revoke", "laptop", "--yes")

    assert result.exit_code == 0, result.output
    assert [(m, p) for m, p, _ in arena.writes()] == [
        ("DELETE", f"{CLI_KEYS}/{CLI_KEY}")
    ]


def test_cli_keys_revoke_of_the_stored_key_forgets_it(arena: FakeArena) -> None:
    """Promise 51: as ``logout`` does."""
    store_key({"token": "secret", "id": CLI_KEY}, arena.url)
    arena.routes[("GET", CLI_KEYS)] = KEY_ROWS
    arena.routes[("DELETE", f"{CLI_KEYS}/{CLI_KEY}")] = 204

    result = arena.cli("cli-keys", "revoke", CLI_KEY, "--yes", api_key=None)

    assert result.exit_code == 0, result.output
    assert stored_key() == {}


# Promise 15: --version takes a label or id.


@pytest.mark.parametrize("given", ["best", VERSION], ids=["label", "id"])
def test_deploy_version_takes_a_label_or_id(arena: FakeArena, given: str) -> None:
    """Promise 15."""
    serve_versions(arena)

    result = arena.agent("deploy", "--version", given, "--yes")

    assert result.exit_code == 0, result.output
    assert arena.writes() == [
        ("POST", f"{ROOT}/deployments", {"modelVersionId": VERSION})
    ]


SUITE_RUNS = f"{ROOT}/eval-suite-runs"


@pytest.mark.parametrize("given", ["best", VERSION], ids=["label", "id"])
@pytest.mark.parametrize("mode", ["--quote", "--yes"])
def test_eval_version_takes_a_label_or_id(
    arena: FakeArena, given: str, mode: str
) -> None:
    """Promise 15: ``--version`` replaces ``--model`` and sends the id as ``model``."""
    serve_versions(arena)
    arena.routes[("POST", f"{SUITE_RUNS}/quote")] = EVAL_QUOTE

    result = arena.agent("eval", "--suite", "release", "--version", given, mode)

    assert result.exit_code == 0, result.output
    assert arena.writes()
    for _, _, body in arena.writes():
        assert body["model"] == VERSION


@pytest.mark.parametrize("given", ["best", VERSION], ids=["label", "id"])
@pytest.mark.parametrize("verb", ["list", "latest"])
def test_eval_runs_reads_filter_by_a_version_label_or_id(
    arena: FakeArena, given: str, verb: str
) -> None:
    """Promise 15."""
    serve_versions(arena)
    arena.routes[("GET", f"{SUITE_RUNS}/latest")] = SUITE_RUN_VIEW

    result = arena.agent("eval-runs", verb, "--version", given)

    assert result.exit_code == 0, result.output
    reads = [q for m, p, q, _ in arena.calls if m == "GET" and p.startswith(SUITE_RUNS)]
    assert reads
    assert all(VERSION in q.values() for q in reads), reads


@pytest.mark.parametrize(
    "command",
    [
        ("eval-runs", "list"),
        ("eval-runs", "latest"),
        ("eval", "--quote"),
        ("eval", "--yes"),
    ],
    ids=lambda v: " ".join(v),
)
def test_eval_model_flag_is_gone(arena: FakeArena, command: tuple[str, ...]) -> None:
    """One flag for a model version: ``--model`` became ``--version``."""
    arena.routes[("POST", f"{SUITE_RUNS}/quote")] = EVAL_QUOTE
    result = arena.agent(*command, "--model", VERSION)

    assert result.exit_code == 2, result.output
    assert "No such option" in result.output
    assert arena.writes() == []


# A CreatedAgentView.
CREATED = {
    "id": AGENT,
    "name": "support-b",
    "slug": "support-b",
    "description": None,
    "urlHost": "support-b.arena.test",
    "piiRedaction": True,
    "recordTraces": True,
    "currentDeploymentId": None,
    "deploymentPhase": None,
    "archivedAt": None,
    "createdAt": "2026-12-14T10:00:00Z",
    "url": None,
    "firstDeployment": None,
    "orgFirstDeployment": False,
}


def test_create_version_sends_the_model_version(
    arena: FakeArena, tmp_path: Path
) -> None:
    """Promise 15: ``agent create --version`` (was ``--model-version``)."""
    arena.routes[("POST", "agents")] = CREATED
    manifest = write_yaml(tmp_path, "name: support-b\n", "agent.yaml")

    result = arena.cli("agent", "create", "-f", manifest, "--version", VERSION, "--yes")

    assert result.exit_code == 0, result.output
    [created] = [b for m, p, b in arena.writes() if (m, p) == ("POST", "agents")]
    assert created["modelVersionId"] == VERSION


def test_create_model_version_flag_is_gone(arena: FakeArena, tmp_path: Path) -> None:
    """One flag for a model version."""
    arena.routes[("POST", "agents")] = CREATED
    manifest = write_yaml(tmp_path, "name: support-b\n", "agent.yaml")

    result = arena.cli(
        "agent", "create", "-f", manifest, "--model-version", VERSION, "--yes"
    )

    assert result.exit_code == 2, result.output
    assert "No such option" in result.output
    assert arena.calls == []


def test_create_sends_the_settings_in_the_create_request(
    arena: FakeArena, tmp_path: Path
) -> None:
    """Changed, ``agent create`` (API change A3): one request, so a refused setting leaves no agent."""
    arena.routes[("POST", "agents")] = CREATED
    manifest = write_yaml(
        tmp_path,
        "name: support-agent\n"
        "model: {base: Qwen/Qwen3.5-9B}\n"
        "limits: {spend_cap_usd_month: 500, rate_limit_rpm: 600}\n"
        "traces: {pii_redaction: true}\n",
        "agent.yaml",
    )

    result = arena.cli("agent", "create", "-f", manifest, "--yes")

    assert result.exit_code == 0, result.output
    [(method, path, body)] = arena.writes()
    assert (method, path) == ("POST", "agents")
    assert body["settings"] == {
        "spendCapUsdMonth": 500,
        "rateLimitRpm": 600,
        "piiRedaction": True,
    }


# Promises 21, 23, 24 and 25: rubric entrypoint and judge flags.

RUBRICS = f"{ROOT}/rubrics"
RUBRIC_TEXT = "def score(sample):\n    return 1.0\n"


@pytest.fixture
def rubric_file(tmp_path: Path) -> str:
    return write_yaml(tmp_path, RUBRIC_TEXT, "rubric.py")


@pytest.mark.parametrize("verb", ["create", "push"])
def test_entrypoint_is_sent_as_the_metadata_entrypoint(
    arena: FakeArena, rubric_file: str, verb: str
) -> None:
    """Rubric entrypoint: ``--entrypoint`` replaces ``--rubric-name``."""
    result = arena.agent(
        "rubrics", verb, "quality", "-f", rubric_file, "--entrypoint", "Total"
    )

    assert result.exit_code == 0, result.output
    [(_, _, body)] = arena.writes()
    assert body["metadata"]["entrypoint"] == "Total"
    assert "rubricName" not in body["metadata"]


def test_push_without_entrypoint_sends_none_so_arena_detects_again(
    arena: FakeArena, rubric_file: str
) -> None:
    """Promise 21: the old version's entrypoint is not carried over."""
    result = arena.agent("rubrics", "push", "quality", "-f", rubric_file)

    assert result.exit_code == 0, result.output
    [(_, path, body)] = arena.writes()
    assert path == f"{RUBRICS}/quality/versions"
    assert "entrypoint" not in json.dumps(body)
    assert "rubricName" not in json.dumps(body)


@pytest.mark.parametrize("verb", ["create", "push"])
@pytest.mark.parametrize(
    "flag",
    [
        ("--rubric-name", "Total"),
        ("--judge-timeout", "30"),
        ("--judge-temperature", "0.5"),
    ],
    ids=lambda f: f[0] if isinstance(f, tuple) else f,
)
def test_a_removed_rubric_flag_is_no_such_option(
    arena: FakeArena, rubric_file: str, verb: str, flag: tuple[str, str]
) -> None:
    """Promises 23 and 24."""
    result = arena.agent(
        "rubrics", verb, "quality", "-f", rubric_file, "--judge-model", "m", *flag
    )

    assert result.exit_code == 2, result.output
    assert "No such option" in result.output
    assert arena.calls == []


@pytest.mark.parametrize("verb", ["create", "push"])
def test_a_managed_judge_with_max_concurrency_is_refused_without_a_request(
    arena: FakeArena, rubric_file: str, verb: str
) -> None:
    """Promise 25: the managed judge route's cap decides."""
    result = arena.agent(
        "rubrics",
        verb,
        "quality",
        "-f",
        rubric_file,
        "--judge-model",
        "Qwen/Qwen3.5-9B",
        "--judge-max-concurrency",
        "8",
    )

    assert result.exit_code == 2, result.output
    assert arena.calls == []


def test_an_own_key_judge_sends_max_concurrency(
    arena: FakeArena, rubric_file: str
) -> None:
    """Promise 25."""
    result = arena.agent(
        "rubrics",
        "create",
        "quality",
        "-f",
        rubric_file,
        "--judge-model",
        "gpt-5-mini",
        "--judge-provider",
        "openai",
        "--judge-key-secret",
        "OPENAI_API_KEY",
        "--judge-max-concurrency",
        "8",
    )

    assert result.exit_code == 0, result.output
    [(_, _, body)] = arena.writes()
    judge = body["metadata"]["judge"]
    assert judge["max_concurrency"] == 8


@pytest.mark.parametrize("verb", ["create", "push"])
def test_judge_max_output_tokens_sends_the_judges_max_output_tokens(
    arena: FakeArena, rubric_file: str, verb: str
) -> None:
    """Promise 40."""
    result = arena.agent(
        "rubrics",
        verb,
        "quality",
        "-f",
        rubric_file,
        "--judge-model",
        "Qwen/Qwen3.5-9B",
        "--judge-max-output-tokens",
        "8192",
    )

    assert result.exit_code == 0, result.output
    [(_, _, body)] = arena.writes()
    judge = body["metadata"]["judge"]
    assert judge["max_output_tokens"] == 8192
    assert "max_tokens" not in judge


@pytest.mark.parametrize("verb", ["create", "push"])
def test_judge_max_tokens_is_no_such_option(
    arena: FakeArena, rubric_file: str, verb: str
) -> None:
    """Promise 40."""
    result = arena.agent(
        "rubrics",
        verb,
        "quality",
        "-f",
        rubric_file,
        "--judge-model",
        "Qwen/Qwen3.5-9B",
        "--judge-max-tokens",
        "8192",
    )

    assert result.exit_code == 2, result.output
    assert "No such option" in result.output
    assert arena.calls == []


def test_rubrics_label_no_tags_clears_the_tags(arena: FakeArena) -> None:
    """Removed or merged: ``rubrics label`` gains ``--no-tags`` from ``update``."""
    result = arena.agent("rubrics", "label", "quality", "--no-tags")

    assert result.exit_code == 0, result.output
    assert arena.writes() == [("PATCH", f"{RUBRICS}/quality", {"tags": []})]


# Promises 34 to 39.


def test_settings_file_with_a_flag_takes_the_flag_and_the_files_other_fields(
    arena: FakeArena, tmp_path: Path
) -> None:
    """Promise 34."""
    path = write_yaml(
        tmp_path,
        "limits: {spend_cap_usd_month: 250.0, rate_limit_rpm: 30}\n"
        "traces: {pii_redaction: true}\n",
    )

    # The file lowers the cap and turns redaction on, so promise 42 doesn't ask.
    arena.routes[("GET", f"{ROOT}/settings")] = {
        "spendCapUsdMonth": 500.0,
        "rateLimitRpm": None,
        "piiRedaction": False,
        "harness": None,
    }

    result = arena.agent("settings", "-f", path, "--rate-limit", "90")

    assert result.exit_code == 0, result.output
    assert arena.writes() == [
        (
            "PATCH",
            f"{ROOT}/settings",
            {"spendCapUsdMonth": 250.0, "rateLimitRpm": 90, "piiRedaction": True},
        )
    ]


def test_settings_file_alone_sends_the_file(arena: FakeArena, tmp_path: Path) -> None:
    """Changed, ``agent settings -f FILE``: what ``update -f`` took."""
    path = write_yaml(tmp_path, "limits: {rate_limit_rpm: 30}\n")

    result = arena.agent("settings", "-f", path)

    assert result.exit_code == 0, result.output
    assert arena.writes() == [("PATCH", f"{ROOT}/settings", {"rateLimitRpm": 30})]


def test_settings_pii_entity_types_flags_and_all_reset(arena: FakeArena) -> None:
    """AF14.382: ``--pii-entity-type`` sends the list and ``--all-pii-entity-types`` sends null."""
    result = arena.agent(
        "settings",
        "--pii-entity-type",
        "EMAIL,PHONE",
        "--pii-entity-type",
        "PERSON",
    )
    assert result.exit_code == 0, result.output

    reset = arena.agent("settings", "--all-pii-entity-types")
    assert reset.exit_code == 0, reset.output

    assert arena.writes() == [
        (
            "PATCH",
            f"{ROOT}/settings",
            {"piiEntityTypes": ["EMAIL", "PHONE", "PERSON"]},
        ),
        ("PATCH", f"{ROOT}/settings", {"piiEntityTypes": None}),
    ]


def test_settings_pii_entity_types_and_all_is_refused(arena: FakeArena) -> None:
    """AF14.382: giving both entity-type flags fails before any request."""
    result = arena.agent(
        "settings", "--pii-entity-type", "EMAIL", "--all-pii-entity-types"
    )

    assert result.exit_code == 2, result.output
    assert "--all-pii-entity-types" in result.output
    assert arena.writes() == []


def test_agent_list_include_archived_sends_include_archived(arena: FakeArena) -> None:
    """Promise 35."""
    result = arena.cli("agent", "list", "--include-archived")

    assert result.exit_code == 0, result.output
    [query] = arena.gets("agents")
    assert query["includeArchived"] == "true"


def test_datasets_copy_as_sends_the_name(arena: FakeArena) -> None:
    """Promise 37."""
    other = "01JA0000000000000000000002"

    result = arena.agent("datasets", "copy", DATASET, "--to", other, "--as", "faq-copy")

    assert result.exit_code == 0, result.output
    assert arena.writes() == [
        (
            "POST",
            f"{DATASETS}/{DATASET}/copy",
            {"toAgentId": other, "name": "faq-copy"},
        )
    ]


def test_datasets_import_description_sends_the_description(arena: FakeArena) -> None:
    """Promise 37."""
    result = arena.agent(
        "datasets",
        "import",
        "openai/gsm8k",
        "--name",
        "gsm8k",
        "--kind",
        "sft",
        "--description",
        "Grade school maths",
    )

    assert result.exit_code == 0, result.output
    bodies = [b for _, _, b in arena.writes() if isinstance(b, dict)]
    assert any(b.get("description") == "Grade school maths" for b in bodies), bodies


@pytest.mark.parametrize("reference", ["quality:vX", "quality:v", "quality:v1a"])
def test_show_with_a_non_number_after_v_is_a_usage_error_without_a_request(
    arena: FakeArena, reference: str
) -> None:
    """Promise 38."""
    result = arena.agent("rubrics", "show", reference)

    assert arena.calls == []
    assert result.exit_code == 2, result.output


def test_metrics_dates_are_click_datetimes(arena: FakeArena) -> None:
    """Changed, ``agent metrics --from/--to``: a date that isn't one is a usage error."""
    result = arena.agent("metrics", "--from", "not-a-date")

    assert result.exit_code == 2, result.output
    assert arena.calls == []


# AF14.156 (docs/design/af14-156-label-registry-parity.md): clear a label, take a version out of the registry.

VERSION_ROUTE = f"{ROOT}/model-versions/{VERSION}"
IN_USE = (
    "The model version is in use, so it can't be taken out of the registry: "
    f"deployment {DEPLOYMENT}."
)
BASE_VERSION = "A base model version can't be taken out of the registry."


def test_model_versions_label_clear_sends_a_null_label(arena: FakeArena) -> None:
    """Promise 1: ``label VERSION --clear`` sends ``{"label": null}``."""
    result = arena.agent("model-versions", "label", VERSION, "--clear")

    assert result.exit_code == 0, result.output
    assert arena.writes() == [("PATCH", VERSION_ROUTE, {"label": None})]


def test_model_versions_label_with_a_label_and_clear_is_a_usage_error_without_a_request(
    arena: FakeArena,
) -> None:
    """Promise 1: a LABEL and ``--clear`` together exit 2 and send nothing."""
    result = arena.agent("model-versions", "label", VERSION, "keeper", "--clear")

    assert result.exit_code == 2, result.output
    # Refused because the two conflict, not because ``label`` lacks ``--clear``.
    assert "No such option" not in result.output
    assert arena.writes() == []


def test_model_versions_remove_yes_takes_the_version_out_of_the_registry(
    arena: FakeArena,
) -> None:
    """Promises 2 and 44 require one PATCH without a prompt or a lookup."""
    result = arena.agent("model-versions", "remove", VERSION, "--yes")

    assert result.exit_code == 0, result.output
    assert arena.paths() == [("PATCH", VERSION_ROUTE)]
    assert arena.writes() == [("PATCH", VERSION_ROUTE, {"inRegistry": False})]


@pytest.fixture
def terminal(monkeypatch: pytest.MonkeyPatch) -> None:
    """A person at a terminal, so a command without --yes asks."""
    monkeypatch.setattr("agilerl.cli_common.is_interactive", lambda: True)


@pytest.mark.usefixtures("terminal")
@pytest.mark.parametrize(
    ("answer", "sent"),
    [("y\n", [("PATCH", VERSION_ROUTE, {"inRegistry": False})]), ("n\n", [])],
    ids=["confirmed", "declined"],
)
def test_model_versions_remove_asks_first_and_sends_only_when_confirmed(
    arena: FakeArena, answer: str, sent: list[tuple[str, str, Any]]
) -> None:
    """Promise 2: without ``--yes``, ``remove`` asks; declining sends nothing."""
    result = arena.agent("model-versions", "remove", VERSION, terminal_input=answer)

    assert "[y/N]" in result.output
    assert arena.writes() == sent, result.output


def test_model_versions_remove_without_a_terminal_or_yes_sends_nothing(
    arena: FakeArena,
) -> None:
    """Promise 2: with no terminal to ask on, ``remove`` stops, says to rerun with ``--yes`` and sends nothing."""
    result = arena.agent("model-versions", "remove", VERSION)

    assert result.exit_code != 0
    assert "--yes" in result.output
    assert arena.writes() == []


@pytest.mark.parametrize(
    ("args", "status", "text"),
    [
        (("model-versions", "remove", VERSION, "--yes"), 409, IN_USE),
        (("model-versions", "remove", VERSION, "--yes"), 422, BASE_VERSION),
    ],
    ids=["in-use", "base-version"],
)
def test_model_versions_remove_prints_arenas_refusal_unchanged(
    arena: FakeArena, args: tuple[str, ...], status: int, text: str
) -> None:
    """Promise 5: the API's 409 and 422 text reaches the user as Arena wrote it."""
    arena.routes[("PATCH", VERSION_ROUTE)] = lambda _query: (
        status,
        {"error": "refused", "description": text},
    )

    result = arena.agent(*args)

    assert result.exit_code != 0
    # The console wraps at 80 columns.
    assert text in " ".join(result.output.split())


def test_a_change_to_a_moving_agent_prints_arenas_description_alone(
    arena: FakeArena,
) -> None:
    """AF4.8c part 0c, P1: the CLI's words are the API's, without its code or the move's id."""
    description = "This agent is currently moving to another location."
    move = "01KC000000E0080000000019Q7"
    arena.routes[("PATCH", VERSION_ROUTE)] = lambda _query: (
        409,
        {"error": "agent_moving", "description": description, "moveId": move},
    )

    result = arena.agent("model-versions", "remove", VERSION, "--yes")

    assert result.exit_code != 0
    printed = " ".join(result.output.split())
    assert description in printed
    assert "agent_moving" not in printed
    assert move not in printed


@pytest.mark.usefixtures("terminal")
def test_model_versions_remove_of_an_unknown_name_is_refused_without_asking(
    arena: FakeArena,
) -> None:
    """Promise 2: a name no version has fails with the CLI's lookup error before the question."""
    serve_versions(arena)

    result = arena.agent("model-versions", "remove", "missing", terminal_input="y\n")

    assert result.exit_code != 0
    assert "No model version found with ID or name 'missing'" in " ".join(
        result.output.split()
    )
    assert "[y/N]" not in result.output
    assert arena.writes() == []


@pytest.mark.parametrize(
    ("args", "endpoint"),
    [
        (("chat", "hello", "--key", "arena_agt_test"), "/agent/v1/chat/completions"),
        (
            ("connect", "opencode", "--key", "arena_agt_test", "--shell", "sh"),
            "/agent/v1/models",
        ),
    ],
    ids=["chat", "connect"],
)
def test_agent_chat_and_connect_keep_default_connect_and_read_limits(
    arena: FakeArena,
    monkeypatch: pytest.MonkeyPatch,
    args: tuple[str, ...],
    endpoint: str,
) -> None:
    arena.routes[("GET", ROOT)] = {
        "id": AGENT,
        "name": "Support",
        "slug": "support",
        "url": f"{arena.url}/agent",
        "currentDeploymentId": DEPLOYMENT,
        "deploymentPhase": "Running",
        "deployment": {
            "id": DEPLOYMENT,
            "servingMode": "managed",
            "phase": "Running",
        },
    }
    arena.routes[("GET", "harnesses")] = [
        {"name": "opencode", "description": "opencode"}
    ]
    arena.routes[("POST", "/agent/v1/chat/completions")] = {
        "choices": [{"message": {"content": "hello"}}]
    }
    arena.routes[("GET", "/agent/v1/models")] = {
        "object": "list",
        "data": [{"id": "agent"}],
    }
    seen: list[tuple[str, dict[str, float | None]]] = []
    real_handle = httpx.HTTPTransport.handle_request

    def record(
        transport: httpx.HTTPTransport, request: httpx.Request
    ) -> httpx.Response:
        seen.append((request.url.path, dict(request.extensions["timeout"])))
        return real_handle(transport, request)

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", record)

    result = arena.agent(*args)

    assert result.exit_code == 0, result.output
    [endpoint_limits] = [limits for path, limits in seen if path == endpoint]
    assert endpoint_limits["connect"] == 30
    assert endpoint_limits["read"] == 75
    assert all(
        limits["connect"] == 30 and limits["read"] == 75 for _, limits in seen
    ), seen


@pytest.mark.usefixtures("terminal")
@pytest.mark.parametrize(
    ("agents", "organizations"), [("lab", "hosted"), ("hosted", "lab")]
)
def test_train_offers_the_compute_arena_marks_for_the_agent(
    arena: FakeArena, tmp_path: Path, agents: str, organizations: str
) -> None:
    """AF4.8b: Enter at the Compute prompt takes the place the web starts on."""

    def compute(query: dict[str, str]) -> tuple[int, Any]:
        default = agents if query.get("agentId") == AGENT else organizations
        return 200, [
            {
                "name": name,
                "workloads": ["training"],
                "availability": {"status": "online", "reason": None},
                "trainingDefault": name == default,
            }
            for name in ("hosted", "lab")
        ]

    arena.routes[("GET", "schemas/training")] = bundled_schema("training")
    arena.routes[("GET", "compute")] = compute
    arena.routes[("POST", f"{ROOT}/training-runs/quote")] = TRAINING_QUOTE
    run = tmp_path / "run.yaml"
    run.write_text(
        "training_type: reinforcement\nenvironment: support-env\n", encoding="utf-8"
    )

    result = arena.agent("train", "-f", str(run), "--yes", terminal_input="\n")

    assert result.exit_code == 0, result.output
    [started] = [b for _, path, b in arena.writes() if path == f"{ROOT}/training-runs"]
    assert started["compute"] == agents


# AF14.156 B1 (docs/design/af14-156-delete-versions-and-suite-runs.md): delete a version or a suite run.

SUITE_RUN = "01JS0000000000000000000001"
DELETE_COMMANDS = [
    (("model-versions", "delete", VERSION), VERSION_ROUTE),
    (("eval-runs", "delete", SUITE_RUN), f"{SUITE_RUNS}/{SUITE_RUN}"),
]
DELETE_COMMAND_IDS = ["model-version", "suite-run"]


@pytest.mark.parametrize(("args", "route"), DELETE_COMMANDS, ids=DELETE_COMMAND_IDS)
def test_delete_json_reports_the_deleted_id(
    arena: FakeArena, args: tuple[str, ...], route: str
) -> None:
    """Both deletes report the id in JSON like checkpoint delete."""
    arena.routes[("DELETE", route)] = 204

    result = arena.agent(*args, "--yes", json_output=True)

    assert result.exit_code == 0, result.output
    assert arena.writes() == [("DELETE", route, None)]
    assert json.loads(result.stdout) == {"deleted": args[-1]}


@pytest.mark.parametrize(("args", "route"), DELETE_COMMANDS, ids=DELETE_COMMAND_IDS)
def test_delete_yes_sends_one_delete_without_asking(
    arena: FakeArena, args: tuple[str, ...], route: str
) -> None:
    """Promise 13: with ``--yes`` the delete is sent at once."""
    arena.routes[("DELETE", route)] = 204

    result = arena.agent(*args, "--yes")

    assert result.exit_code == 0, result.output
    assert "[y/N]" not in result.output
    assert arena.writes() == [("DELETE", route, None)]


@pytest.mark.usefixtures("terminal")
@pytest.mark.parametrize(
    ("answer", "sends"), [("y\n", True), ("n\n", False)], ids=["confirmed", "declined"]
)
@pytest.mark.parametrize(("args", "route"), DELETE_COMMANDS, ids=DELETE_COMMAND_IDS)
def test_delete_asks_first_and_sends_only_when_confirmed(
    arena: FakeArena, args: tuple[str, ...], route: str, answer: str, sends: bool
) -> None:
    """Promise 13: without ``--yes`` the delete asks; declining sends nothing."""
    arena.routes[("DELETE", route)] = 204

    result = arena.agent(*args, terminal_input=answer)

    assert "[y/N]" in result.output
    assert arena.writes() == ([("DELETE", route, None)] if sends else []), result.output


@pytest.mark.parametrize(
    ("status", "text"),
    [
        (403, "Only an owner or admin of the organization can do this."),
        (404, "No such item."),
        (409, IN_USE),
        (
            422,
            "An after-run suite run can't be deleted. It goes with its training run.",
        ),
    ],
    ids=["403", "404", "409", "422"],
)
@pytest.mark.parametrize(("args", "route"), DELETE_COMMANDS, ids=DELETE_COMMAND_IDS)
def test_delete_prints_arenas_refusal_unchanged(
    arena: FakeArena, args: tuple[str, ...], route: str, status: int, text: str
) -> None:
    """Promise 13: the API's 403, 404, 409 and 422 text reaches the user as Arena wrote it."""
    arena.routes[("DELETE", route)] = lambda _query: (
        status,
        {"error": "refused", "description": text},
    )

    result = arena.agent(*args, "--yes")

    assert result.exit_code != 0
    # The console wraps at 80 columns.
    assert text in " ".join(result.output.split())


@pytest.mark.usefixtures("terminal")
@pytest.mark.parametrize(
    ("flags", "json_output"),
    [((), False), (("--yes",), False), (("--yes",), True)],
    ids=["confirmed", "yes", "json"],
)
def test_checkpoint_delete_refusal_preserves_the_reason_on_stderr(
    arena: FakeArena, flags: tuple[str, ...], json_output: bool
) -> None:
    """AF14.156 P70. Even a confirmed delete can be refused."""
    reason = (
        "Deleting this checkpoint would also delete its model version. "
        "Ask an owner or admin to delete step 50."
    )
    route = f"{ROOT}/training-runs/{RUN}/checkpoints/{CHECKPOINT}"
    arena.routes[("DELETE", route)] = lambda _query: (
        403,
        {"error": "forbidden", "description": reason},
    )

    result = arena.agent(
        "runs",
        "checkpoints",
        "delete",
        RUN,
        CHECKPOINT,
        *flags,
        json_output=json_output,
        terminal_input=None if flags else "y\n",
    )

    assert result.exit_code == 1, result.output
    assert reason in " ".join(result.stderr.split())
    assert f"Deleted {CHECKPOINT}." not in result.output
    assert '"deleted"' not in result.output
    if flags:
        assert result.stdout == ""


def test_checkpoint_delete_json_reports_the_id_on_success(arena: FakeArena) -> None:
    route = f"{ROOT}/training-runs/{RUN}/checkpoints/{CHECKPOINT}"
    arena.routes[("DELETE", route)] = 204

    result = arena.agent(
        "runs", "checkpoints", "delete", RUN, CHECKPOINT, "--yes", json_output=True
    )

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == {"deleted": CHECKPOINT}


# Promise 15: a version is named the same way wherever the CLI names it.


@pytest.mark.usefixtures("terminal")
@pytest.mark.parametrize("command", ["remove", "delete"])
def test_model_versions_remove_and_delete_ask_naming_the_version_and_its_id(
    arena: FakeArena, command: str
) -> None:
    """Promise 15: the prompt names the version as the list does, and gives its id."""
    version = {"id": VERSION, "displayName": "tm-1782-smoke, last", "label": None}
    arena.routes[("GET", VERSION_ROUTE)] = version
    arena.routes[("GET", f"{ROOT}/model-versions")] = page(version)

    result = arena.agent("model-versions", command, VERSION, terminal_input="n\n")

    assert "[y/N]" in result.output, result.output
    prompt = " ".join(result.output.split()).split("[y/N]")[0]
    assert "tm-1782-smoke, last" in prompt, prompt
    assert VERSION in prompt, prompt
    assert arena.writes() == []


@pytest.mark.usefixtures("terminal")
def test_model_versions_delete_prompt_warns_that_a_stopped_deployment_cannot_be_started_again(
    arena: FakeArena,
) -> None:
    """Amendment 1: the delete prompt says a stopped deployment of this version can't be started again."""
    result = arena.agent("model-versions", "delete", VERSION, terminal_input="n\n")

    assert "[y/N]" in result.output, result.output
    prompt = " ".join(result.output.split()).split("[y/N]")[0]
    assert re.search(
        r"stopped deployment.*(can't|cannot) be started", prompt, re.IGNORECASE
    ), prompt
    assert arena.writes() == []
