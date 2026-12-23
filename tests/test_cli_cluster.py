# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""``arena clusters update -f`` sends a cluster's own llm as written, and says when the cluster needs an upgrade to use it."""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
import yaml
from click.testing import CliRunner, Result

from agilerl.cli import main

CLUSTER = "01JF8Z5R2M3N4P5Q6R7S8T9V0W"
VERTEX_ON_GKE = {
    "service": "vertex",
    "project": "acme-prod-1",
    "location": "global",
}
VERTEX_ELSEWHERE = {
    **VERTEX_ON_GKE,
    "workloadIdentityProvider": "projects/123456789012/locations/global"
    "/workloadIdentityPools/acme-pool/providers/acme-eks",
}
BEDROCK = {
    "service": "bedrock",
    "region": "us-east-1",
    "roleArn": "arn:aws:iam::123456789012:role/acme-llm",
}


class RecordingArena(ThreadingHTTPServer):
    """Arena on loopback: accepts every PATCH, records its path and body, and answers ``reply``."""

    def __init__(self) -> None:
        self.reply: dict[str, object] = {"id": CLUSTER, "name": "acme-gpu"}
        self.patches: list[tuple[str, object]] = []
        arena = self

        class Handler(BaseHTTPRequestHandler):
            def do_PATCH(self) -> None:
                sent = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                arena.patches.append((self.path, sent))
                body = json.dumps(arena.reply).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *_args: object) -> None:
                pass

        super().__init__(("127.0.0.1", 0), Handler)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}"


@contextmanager
def serving() -> Iterator[RecordingArena]:
    server = RecordingArena()
    # A short poll, so shutdown returns at once.
    thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
    )
    thread.start()
    yield server
    server.shutdown()
    server.server_close()


@pytest.fixture
def arena() -> Iterator[RecordingArena]:
    with serving() as server:
        yield server


def update(arena: RecordingArena, changes: Path, *root_options: str) -> Result:
    return CliRunner().invoke(
        main,
        [
            *root_options,
            "--api-key",
            "cli-key",
            "--base-url",
            arena.url,
            "clusters",
            "update",
            CLUSTER,
            "-f",
            str(changes),
        ],
    )


def warm_cli() -> None:
    """Run one command: the first in a process loads the CLI's commands and its HTTP client.

    Called at import, so collection pays for it and no test's timing does.
    """
    with serving() as server, TemporaryDirectory() as directory:
        changes = Path(directory) / "changes.yaml"
        changes.write_text("name: acme-gpu\n")
        update(server, changes)


warm_cli()


@pytest.mark.parametrize(
    "own_llm",
    [
        pytest.param(BEDROCK, id="bedrock"),
        pytest.param(VERTEX_ON_GKE, id="vertex-on-gke"),
        pytest.param(VERTEX_ELSEWHERE, id="vertex-elsewhere"),
        pytest.param(None, id="cleared"),
    ],
)
def test_update_sends_the_own_llm_in_the_file_unchanged(
    arena: RecordingArena, tmp_path: Path, own_llm: dict[str, str] | None
) -> None:
    changes = tmp_path / "changes.yaml"
    changes.write_text(yaml.safe_dump({"ownLlm": own_llm}))

    result = update(arena, changes)

    assert result.exit_code == 0, result.output
    assert arena.patches == [(f"/api/clusters/{CLUSTER}", {"ownLlm": own_llm})]


UPGRADE_LINE = f"Run 'arena clusters upgrade {CLUSTER}' to apply the change to ownLlm."


@pytest.mark.parametrize(
    "own_llm",
    [pytest.param(BEDROCK, id="set"), pytest.param(None, id="cleared")],
)
def test_update_of_the_own_llm_that_waits_for_an_upgrade_names_the_upgrade_command(
    arena: RecordingArena, tmp_path: Path, own_llm: dict[str, str] | None
) -> None:
    arena.reply["operator"] = {"llmUpgradePending": True}
    changes = tmp_path / "changes.yaml"
    changes.write_text(yaml.safe_dump({"ownLlm": own_llm}))

    result = update(arena, changes)

    assert result.exit_code == 0, result.output
    assert result.stderr.splitlines() == [UPGRADE_LINE]
    assert UPGRADE_LINE not in result.stdout


def test_update_that_waits_for_an_upgrade_leaves_the_json_on_stdout_unchanged(
    arena: RecordingArena, tmp_path: Path
) -> None:
    arena.reply["operator"] = {"llmUpgradePending": True}
    changes = tmp_path / "changes.yaml"
    changes.write_text(yaml.safe_dump({"ownLlm": BEDROCK}))

    result = update(arena, changes, "--json")

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == {
        "id": CLUSTER,
        "name": "acme-gpu",
        "operator": {"llmUpgradePending": True},
    }
    assert result.stderr.splitlines() == [UPGRADE_LINE]


@pytest.mark.parametrize(
    ("changed", "reply"),
    [
        pytest.param(
            {"name": "acme-gpu"},
            {"operator": {"llmUpgradePending": True}},
            id="another-field-changed",
        ),
        pytest.param(
            {"ownLlm": BEDROCK},
            {"operator": {"llmUpgradePending": False}},
            id="already-applied",
        ),
        pytest.param(
            {"ownLlm": BEDROCK},
            {"operator": {"llmUpgradePending": None}},
            id="not-reported",
        ),
        pytest.param(
            {"ownLlm": BEDROCK}, {"operator": {}}, id="older-arena-without-the-field"
        ),
        pytest.param({"ownLlm": BEDROCK}, {}, id="older-arena-without-operator"),
    ],
)
def test_update_that_waits_for_no_upgrade_of_the_own_llm_says_nothing_more(
    arena: RecordingArena,
    tmp_path: Path,
    changed: dict[str, object],
    reply: dict[str, object],
) -> None:
    arena.reply |= reply
    changes = tmp_path / "changes.yaml"
    changes.write_text(yaml.safe_dump(changed))

    result = update(arena, changes)

    assert result.exit_code == 0, result.output
    assert result.stderr == ""
