# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""CLI promote and rollback with --yes confirm a swap that moves the agent's URL (AF4.2j promise 22).

The questions of promise 21 are in test_promote_eval_run.py, beside the price questions.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import NamedTuple

import pytest
from click.testing import CliRunner

from agilerl.cli import main

AGENT = "01JAGENT000000000000000000"
VERSION = "01JVERS0000000000000000000"
CURRENT = "https://support-bot.agents.arena.test"
NEW = "https://support-bot.o7k2qx4.east.byoc.test"
COMMANDS = [("deploy", "--version", VERSION), ("rollback",)]


class Server(NamedTuple):
    url: str
    posted: list[dict]
    refusals: list[dict]


def url_refusal() -> dict:
    return {
        "error": "UrlChangeNotConfirmed",
        "description": "This moves the agent's URL.",
        "currentUrl": CURRENT,
        "newUrl": NEW,
    }


class Swaps(BaseHTTPRequestHandler):
    """Records each POST; answers the queued refusals as 409s, then accepts."""

    posted: list[dict]
    refusals: list[dict]

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", 0))
        self.posted.append(json.loads(self.rfile.read(length) or b"{}"))
        if self.refusals:
            self.reply(self.refusals.pop(0), 409)
        else:
            self.reply(
                {
                    "deployment": {
                        "id": "01JDEPLOYMENT000000000000",
                        "revision": 3,
                        "phase": "Pending",
                        "compute": "hosted",
                    }
                }
            )

    def do_GET(self) -> None:
        self.reply({})

    def reply(self, body: dict, status: int = 202) -> None:
        raw = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def log_message(self, *args: object) -> None:
        pass


@pytest.fixture
def server() -> Iterator[Server]:
    posted: list[dict] = []
    refusals: list[dict] = []
    handler = type("Handler", (Swaps,), {"posted": posted, "refusals": refusals})
    http = HTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(
        target=http.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
    ).start()
    yield Server(f"http://127.0.0.1:{http.server_address[1]}", posted, refusals)
    http.shutdown()
    http.server_close()


def run_cli(base_url: str, *args: str, input: str | None = None):
    return CliRunner().invoke(
        main,
        ["--api-key", "k", "--base-url", base_url, "agent", *args, "--agent", AGENT],
        input=input,
    )


@pytest.mark.parametrize("command", COMMANDS)
def test_yes_resends_the_url_change_confirmed_without_asking(server, command) -> None:
    """Promise 22: no terminal and no input, so any question would abort."""
    server.refusals.append(url_refusal())

    result = run_cli(server.url, *command, "--yes")

    assert result.exit_code == 0, result.output
    assert len(server.posted) == 2
    assert server.posted[1] == {**server.posted[0], "confirmUrlChange": True}
