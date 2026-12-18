# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""``arena agent model-versions compare`` and ``eval-runs show`` show time to first token in place of latency, as the web app does (AF14.464).

Arena is a loopback HTTP server answering the version list, compare and suite-run routes.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from click.testing import CliRunner, Result

from agilerl.cli import main
from agilerl.cli_agent_evals import ttft_shown

AGENT = "01M9GAHVHDQZVN1M3XCMH0259N"
VERSION = "01M9GAHVHDQZVN1M3XCMH0259P"
SUITE_RUN = "01M9GAHVHDQZVN1M3XCMH0259S"
COMPARED = {
    "versions": [
        {
            "version": {"id": VERSION},
            "latestEvalDetails": {
                "conversations": 64,
                "latencyP50Ms": 820,
                "latencyP95Ms": 2100,
                "ttftP50Ms": 240,
                "ttftP95Ms": 610,
            },
            "recentCalls": {
                "calls": 3,
                "latencyP50Ms": 900,
                "latencyP95Ms": 1500,
                "ttftP50Ms": None,
                "ttftP95Ms": None,
            },
        }
    ]
}
# A suite run whose one eval was scored before evals measured time to first token.
SCORED_BEFORE = {
    "id": SUITE_RUN,
    "evals": [
        {
            "name": "refunds",
            "result": {"conversations": 10, "latencyP50Ms": 900, "ttftP50Ms": None},
        }
    ],
}
ROUTES = {
    f"/api/agents/{AGENT}/model-versions": {
        "items": [{"id": VERSION, "label": None}],
        "hasMore": False,
    },
    f"/api/agents/{AGENT}/model-versions/compare": COMPARED,
    f"/api/agents/{AGENT}/eval-suite-runs/{SUITE_RUN}": SCORED_BEFORE,
}


class FakeArena(ThreadingHTTPServer):
    """Arena on loopback: answers each GET in :data:`ROUTES`, 404 otherwise."""

    def __init__(self) -> None:
        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                data = ROUTES.get(self.path.split("?")[0])
                payload = json.dumps(data or {"error": "NotFound"}).encode()
                self.send_response(200 if data else 404)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *_args: object) -> None:
                pass

        super().__init__(("127.0.0.1", 0), Handler)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}"


@pytest.fixture
def fake_arena() -> Iterator[FakeArena]:
    server = FakeArena()
    # A short poll, so shutdown returns at once.
    thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
    )
    thread.start()
    yield server
    server.shutdown()
    server.server_close()


def run(arena: FakeArena, *args: str, json_output: bool = False) -> Result:
    """Run ``arena agent ARGS --agent AGENT`` against ``arena``."""
    options = ["--json"] if json_output else []
    return CliRunner().invoke(
        main,
        [*options, "agent", *args, "--agent", AGENT],
        env={"ARENA_API_KEY": "cli-key", "ARENA_BASE_URL": arena.url},
    )


def test_compare_shows_time_to_first_token_and_no_latency(
    fake_arena: FakeArena,
) -> None:
    result = run(fake_arena, "model-versions", "compare", VERSION)

    assert result.exit_code == 0, result.output
    assert '"ttftP50Ms"' in result.output
    assert "latency" not in result.output


def test_a_suite_run_scored_before_time_to_first_token_shows_a_dash(
    fake_arena: FakeArena,
) -> None:
    result = run(fake_arena, "eval-runs", "show", SUITE_RUN)

    assert result.exit_code == 0, result.output
    assert "—" in result.output
    assert "latency" not in result.output


def test_json_output_keeps_the_reply_as_it_came(fake_arena: FakeArena) -> None:
    result = run(fake_arena, "model-versions", "compare", VERSION, json_output=True)

    assert result.exit_code == 0, result.output
    assert json.loads(result.output) == COMPARED


def test_ttft_shown_drops_latency_and_dashes_what_nothing_measured() -> None:
    assert ttft_shown(COMPARED) == {
        "versions": [
            {
                "version": {"id": VERSION},
                "latestEvalDetails": {
                    "conversations": 64,
                    "ttftP50Ms": 240,
                    "ttftP95Ms": 610,
                },
                "recentCalls": {"calls": 3, "ttftP50Ms": "—", "ttftP95Ms": "—"},
            }
        ]
    }
