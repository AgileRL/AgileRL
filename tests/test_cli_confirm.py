# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""Commands that spend money ask first (docs/design/cli-confirm-before-spend.md)."""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from click.testing import CliRunner, Result

from agilerl.choices import must_confirm
from agilerl.cli import main
from agilerl.exceptions import ArenaConfigError

AGENT = "01JF8Z5R2M3N4P5Q6R7S8T9V0W"
VERSION = "01JF8Z5R2M3N4P5Q6R7S8T9V0V"
SUITE_RUNS_PATH = f"/api/agents/{AGENT}/eval-suite-runs"
# Every answer carries this total and is complete, so a suite run's quote prices at it.
TOTAL_USD = 4.65
# docs/design/af14-1050-cli-wording.md promise 2.
NO_TERMINAL = "No interactive terminal. Rerun with --yes to confirm:"

EVAL = [
    "agent",
    "eval",
    "--suite",
    "release",
    "--version",
    VERSION,
    "--compute",
    "hosted",
]
COMMANDS = {
    # It asks after printing the quote's total.
    "eval": (EVAL, "POST", SUITE_RUNS_PATH, str(TOTAL_USD)),
}


class RecordingArena(ThreadingHTTPServer):
    """Arena on loopback: answers every request with an id and a total, and records it.

    With ``price`` set, a POST that doesn't confirm it gets the 409
    ``PriceNotConfirmed`` a change on GPUs gets.
    """

    def __init__(self) -> None:
        self.requests: list[tuple[str, str]] = []
        self.bodies: list[object] = []
        self.price: float | None = None
        arena = self

        class Handler(BaseHTTPRequestHandler):
            def answer(self) -> None:
                length = int(self.headers.get("Content-Length", 0))
                sent = json.loads(self.rfile.read(length)) if length else None
                arena.requests.append((self.command, self.path.rstrip("/")))
                arena.bodies.append(sent)
                status, reply = (
                    200,
                    {
                        "id": "01JF8Z5R2M3N4P5Q6R7S8T9V0E",
                        "totalUsd": TOTAL_USD,
                        "revision": 3,
                        "live": True,
                        "suspendedBy": None,
                        "phase": "Pending",
                        "compute": "hosted",
                        "gpus": [],
                        "evals": [],
                        "complete": True,
                    },
                )
                unconfirmed = not isinstance(sent, dict) or (
                    sent.get("confirmPricePerHourUsd") != arena.price
                )
                if self.command == "POST" and arena.price is not None and unconfirmed:
                    status, reply = (
                        409,
                        {
                            "error": "PriceNotConfirmed",
                            "description": "Confirm the price.",
                            "pricePerHourUsd": arena.price,
                        },
                    )
                body = json.dumps(reply).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:
                self.answer()

            def do_POST(self) -> None:
                self.answer()

            def log_message(self, *_args: object) -> None:
                pass

        super().__init__(("127.0.0.1", 0), Handler)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}"


@pytest.fixture
def arena() -> Iterator[RecordingArena]:
    server = RecordingArena()
    # A short poll, so shutdown returns at once.
    thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
    )
    thread.start()
    yield server
    server.shutdown()
    server.server_close()


def warm_cli() -> None:
    """Run one command: the first in a process loads the CLI's commands and its HTTP client.

    Called at import, so collection pays for it and no test's timing does.
    """
    server = RecordingArena()
    thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
    )
    thread.start()
    run(server, EVAL, "--yes")
    server.shutdown()
    server.server_close()


def run(arena: RecordingArena, args: list[str], *extra: str) -> Result:
    return CliRunner().invoke(
        main,
        [
            "--api-key",
            "cli-key",
            "--base-url",
            arena.url,
            *args,
            "--agent",
            AGENT,
            *extra,
        ],
    )


warm_cli()


@pytest.mark.parametrize("command", sorted(COMMANDS))
def test_with_yes_the_command_sends_its_request(
    arena: RecordingArena, command: str
) -> None:
    """Promise 2."""
    args, method, path, _question = COMMANDS[command]

    result = run(arena, args, "--yes")

    assert result.exit_code == 0, result.output
    assert (method, path) in arena.requests


@pytest.mark.parametrize("command", sorted(COMMANDS))
def test_without_a_terminal_or_yes_the_command_sends_nothing_and_names_yes(
    arena: RecordingArena, command: str
) -> None:
    """Promise 3."""
    args, method, path, question = COMMANDS[command]

    result = run(arena, args)

    assert result.exit_code != 0
    assert (method, path) not in arena.requests
    needs, asked = result.stderr.splitlines()[-2:]
    assert needs == f"Error: {NO_TERMINAL}"
    assert question in asked


def test_must_confirm_without_a_terminal_or_yes_carries_the_question() -> None:
    """Promise 4."""
    with pytest.raises(ArenaConfigError) as raised:
        must_confirm(yes=False, interactive=False, question="Delete it?")

    assert str(raised.value) == f"{NO_TERMINAL}\nDelete it?"


@pytest.mark.parametrize(
    ("args", "path", "sent"),
    [
        (
            ["agent", "rollback"],
            f"/api/agents/{AGENT}/rollback",
            {},
        ),
        (
            ["agent", "prompts", "serve", "support:v2"],
            f"/api/agents/{AGENT}/deployments/current/prompt",
            {"prompt": "support:v2"},
        ),
        (
            ["agent", "start"],
            f"/api/agents/{AGENT}/deployments/current/start",
            {},
        ),
    ],
)
def test_a_change_on_gpus_shows_the_price_and_sends_it_back_confirmed(
    arena: RecordingArena, args: list[str], path: str, sent: dict[str, object]
) -> None:
    """A rollback, a prompt serve and a start start GPUs, so they confirm the price as a deploy does."""
    arena.price = 3.6

    result = run(arena, args, "--yes")

    assert result.exit_code == 0, result.output
    assert "This GPU deployment is billed at $3.60 per hour." in result.output
    assert arena.requests == [("POST", path), ("POST", path)]
    assert arena.bodies == [sent, {**sent, "confirmPricePerHourUsd": 3.6}]


def test_a_prompt_serve_on_a_stopped_agent_sends_once_and_asks_no_price(
    arena: RecordingArena,
) -> None:
    """A stopped agent's prompt serve starts nothing, so Arena answers at once and nothing asks for a price."""
    path = f"/api/agents/{AGENT}/deployments/current/prompt"

    result = run(arena, ["agent", "prompts", "serve", "--none"])

    assert result.exit_code == 0, result.output
    assert "per hour" not in result.output
    assert arena.requests == [("POST", path)]
    assert arena.bodies == [{"prompt": None}]
