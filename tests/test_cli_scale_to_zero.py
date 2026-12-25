# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""`arena agent deploy --scale-to-zero` and `deployments update --scale-to-zero` (AF4.5 promise 18)."""

from __future__ import annotations

import json
import re
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import NamedTuple

import pytest
from click.testing import CliRunner

from agilerl.cli import main
from tests.arena_views import DEPLOYED_VIEW, REVISION_VIEW

AGENT = "01JA0000000000000000000001"
VERSION = "01JV0000000000000000000001"
DEPLOYMENT = "01JX0000000000000000000001"
ROOT = f"/api/agents/{AGENT}"
VERSIONS = {
    "items": [{"id": VERSION, "label": "best"}],
    "nextCursor": None,
    "hasMore": False,
}


class Server(NamedTuple):
    url: str
    sent: list[tuple[str, str, object]]


class Arena(BaseHTTPRequestHandler):
    """Answers the model version list and records every other request."""

    sent: list[tuple[str, str, object]]

    def do_GET(self) -> None:
        listing = self.path.split("?")[0] == f"{ROOT}/model-versions"
        self.reply(VERSIONS if listing else {})

    def record(self) -> None:
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length)) if length else None
        self.sent.append((self.command, self.path, body))
        self.reply({**REVISION_VIEW, **DEPLOYED_VIEW, **(body or {})})

    do_POST = do_PATCH = record

    def reply(self, body: dict) -> None:
        raw = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def log_message(self, *args: object) -> None:
        pass


@pytest.fixture
def server() -> Iterator[Server]:
    sent: list[tuple[str, str, object]] = []
    http = HTTPServer(("127.0.0.1", 0), type("Handler", (Arena,), {"sent": sent}))
    threading.Thread(
        target=http.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
    ).start()
    yield Server(f"http://127.0.0.1:{http.server_address[1]}", sent)
    http.shutdown()
    http.server_close()


def run_cli(server: Server, *args: str):
    return CliRunner().invoke(
        main,
        ["--api-key", "k", "--base-url", server.url, "agent", *args, "--agent", AGENT],
    )


def deploy(server: Server, *extra: str):
    return run_cli(server, "deploy", "--version", "best", *extra, "--yes")


def update(server: Server, minutes: str):
    return run_cli(
        server, "deployments", "update", DEPLOYMENT, "--scale-to-zero", minutes
    )


def test_deploy_sends_the_idle_minutes_in_scale_to_zero(server) -> None:
    result = deploy(server, "--scale-to-zero", "15")

    assert result.exit_code == 0, result.output
    assert server.sent[-1] == (
        "POST",
        f"{ROOT}/deployments",
        {"modelVersionId": VERSION, "scaleToZero": {"idleMinutes": 15}},
    )


def test_deploy_without_the_option_leaves_scale_to_zero_out(server) -> None:
    result = deploy(server)

    assert result.exit_code == 0, result.output
    assert "scaleToZero" not in server.sent[-1][2]


@pytest.mark.parametrize("minutes", ["0", "61"])
def test_deploy_rejects_idle_minutes_outside_1_to_60(server, minutes) -> None:
    result = deploy(server, "--scale-to-zero", minutes)

    assert result.exit_code == 2, result.output
    assert re.search(r"1\D+60", result.output), result.output  # names the range
    assert server.sent == []


def test_update_sends_the_idle_minutes(server) -> None:
    result = update(server, "20")

    assert result.exit_code == 0, result.output
    assert server.sent == [
        (
            "PATCH",
            f"{ROOT}/deployments/{DEPLOYMENT}",
            {"scaleToZero": {"idleMinutes": 20}},
        )
    ]


@pytest.mark.parametrize("flag", ["--yes", "-y"])
def test_update_accepts_yes(server, flag) -> None:
    """AF14.1050 promise 3."""
    result = run_cli(
        *(server, "deployments", "update", DEPLOYMENT),
        *("--scale-to-zero", "20", flag),
    )

    assert result.exit_code == 0, result.output
    assert [method for method, *_ in server.sent] == ["PATCH"]


def test_update_with_off_sends_null_to_turn_scale_to_zero_off(server) -> None:
    result = update(server, "off")

    assert result.exit_code == 0, result.output
    assert server.sent == [
        ("PATCH", f"{ROOT}/deployments/{DEPLOYMENT}", {"scaleToZero": None})
    ]


@pytest.mark.parametrize("minutes", ["0", "61"])
def test_update_rejects_what_is_not_1_to_60_or_off(server, minutes) -> None:
    result = update(server, minutes)

    assert result.exit_code == 2, result.output
    assert re.search(r"1\D+60", result.output), result.output
    assert server.sent == []
