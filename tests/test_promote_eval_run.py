# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""CLI and SDK deploy: name the eval run, print warnings, confirm a GPU price (AF7.4b C3, promises 3a, 3b)."""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import NamedTuple

import pytest
from click.testing import CliRunner

from agilerl.cli import main
from agilerl.client import ArenaClient
from agilerl.exceptions import ArenaConflictError
from agilerl.sdk import Arena

AGENT = "01JAGENT000000000000000000"
VERSION = "01JVERS0000000000000000000"
EVAL = "01JEVA00000000000000000000"
WARNING = "No finished eval found for this version."
OLD_URL = "https://support.agents.old.test"
NEW_URL = "https://support.agents.new.test"


class Server(NamedTuple):
    url: str
    posted: list[dict]
    refusals: list[dict]
    accepted: dict
    quotes: list[dict]


def price_refusal(price: float) -> dict:
    return {"error": "PriceNotConfirmed", "pricePerHourUsd": price}


def url_refusal() -> dict:
    return {
        "error": "UrlChangeNotConfirmed",
        "description": "This moves the agent.",
        "currentUrl": OLD_URL,
        "newUrl": NEW_URL,
    }


class Promotes(BaseHTTPRequestHandler):
    """Records each POST to a deploy route; answers it with one warning and ``accepted``."""

    posted: list[dict]
    refusals: list[dict]
    accepted: dict
    quotes: list[dict]

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", 0))
        if self.path.endswith("/deployments/quote"):
            # With no quote, an Arena server without the route, which names the price in its 409.
            self.rfile.read(length)
            if self.quotes:
                self.reply(self.quotes[0], 200)
            else:
                self.reply({}, 405)
            return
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
                    },
                    "warnings": [WARNING],
                    **self.accepted,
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
    accepted: dict = {}
    quotes: list[dict] = []
    handler = type(
        "Handler",
        (Promotes,),
        {
            "posted": posted,
            "refusals": refusals,
            "accepted": accepted,
            "quotes": quotes,
        },
    )
    http = HTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=http.serve_forever, daemon=True).start()
    yield Server(
        f"http://127.0.0.1:{http.server_address[1]}", posted, refusals, accepted, quotes
    )
    http.shutdown()
    http.server_close()


def run_cli(base_url: str, *args: str, input: str | None = None):
    return CliRunner().invoke(
        main,
        ["--api-key", "k", "--base-url", base_url, *args, "--agent", AGENT],
        input=input,
    )


def run_deploy(base_url: str, *extra: str):
    return run_cli(base_url, "agent", "deploy", "--version", VERSION, "--yes", *extra)


def test_cli_deploy_eval_run_sends_that_eval_run(server) -> None:
    result = run_deploy(server.url, "--eval-run", EVAL)

    assert result.exit_code == 0, result.output
    assert server.posted[-1]["evalRunId"] == EVAL


def test_cli_deploy_without_eval_run_sends_no_eval_key_and_prints_the_warning_on_stderr(
    server,
) -> None:
    result = run_deploy(server.url)

    assert result.exit_code == 0, result.output
    assert "evalRunId" not in server.posted[-1]
    assert WARNING in result.stderr


def test_cli_deploy_json_prints_the_warning_on_stderr_and_keeps_stdout_one_document(
    server,
) -> None:
    result = CliRunner().invoke(
        main,
        [
            "--api-key",
            "k",
            "--base-url",
            server.url,
            "--json",
            "agent",
            "deploy",
            "--version",
            VERSION,
            "--agent",
            AGENT,
            "--yes",
        ],
    )

    assert result.exit_code == 0, result.output
    assert WARNING in result.stderr
    assert json.loads(result.stdout)


def feature_check(current: int, candidate: int, warnings: list[str]) -> dict:
    """A deploy's ``featureCheck`` from contexts of ``current`` to ``candidate`` tokens."""
    return {
        "ok": not warnings,
        "checkedAt": "2026-12-16T12:00:00Z",
        "candidateModelVersionId": VERSION,
        "current": {"readsImages": False, "contextTokens": current},
        "candidate": {"readsImages": False, "contextTokens": candidate},
        "warnings": warnings,
    }


def test_cli_deploy_to_a_shorter_context_prints_both_contexts_and_how_to_serve_longer(
    server,
) -> None:
    server.accepted["featureCheck"] = feature_check(262_144, 2_048, ["context"])

    result = run_deploy(server.url)

    assert result.exit_code == 0, result.output
    # Rich wraps a long line at the runner's 80 columns.
    assert (
        "This version has a 2,048-token context limit (currently 262,144 tokens); "
        "requests exceeding 2,048 tokens will be rejected. "
        "To allow longer requests, deploy with --max-context-length and either "
        "--resource-class or --gpu-type (up to the base model's context limit). "
        "Otherwise, Arena may reuse the live engine, which rejects context overrides."
    ) in " ".join(result.stderr.split())


@pytest.mark.parametrize(
    "check",
    [feature_check(2_048, 262_144, []), feature_check(2_048, 2_048, ["images"])],
    ids=["longer", "images-only"],
)
def test_cli_deploy_to_a_context_no_shorter_prints_no_context_line(
    server, check
) -> None:
    server.accepted["featureCheck"] = check

    result = run_deploy(server.url)

    assert result.exit_code == 0, result.output
    assert "will be rejected" not in " ".join(result.output.split())


def test_cli_deploy_json_prints_the_context_line_on_stderr(server) -> None:
    server.accepted["featureCheck"] = feature_check(262_144, 2_048, ["context"])

    result = CliRunner().invoke(
        main,
        [
            "--api-key",
            "k",
            "--base-url",
            server.url,
            "--json",
            "agent",
            "deploy",
            "--version",
            VERSION,
            "--agent",
            AGENT,
            "--yes",
        ],
    )

    assert result.exit_code == 0, result.output
    assert "requests exceeding 2,048 tokens will be rejected." in " ".join(
        result.stderr.split()
    )
    assert json.loads(result.stdout)["featureCheck"]["warnings"] == ["context"]


@pytest.mark.parametrize("command", [("deploy", "--version", VERSION), ("rollback",)])
def test_cli_gpu_target_prints_the_price_and_resends_with_it_confirmed(
    server, command
) -> None:
    server.refusals.append(price_refusal(2.5))

    result = run_cli(server.url, "agent", *command, "--yes")

    assert result.exit_code == 0, result.output
    assert "billed at $2.50" in result.stderr
    assert "confirmPricePerHourUsd" not in server.posted[0]
    assert server.posted[1] == {**server.posted[0], "confirmPricePerHourUsd": 2.5}


@pytest.mark.parametrize("command", [("deploy", "--version", VERSION), ("rollback",)])
def test_cli_gpu_price_line_goes_to_stderr_under_json(server, command) -> None:
    server.refusals.append(price_refusal(2.5))

    result = CliRunner().invoke(
        main,
        [
            "--api-key",
            "k",
            "--base-url",
            server.url,
            "--json",
            "agent",
            *command,
            "--agent",
            AGENT,
            "--yes",
        ],
    )

    assert result.exit_code == 0, result.output
    assert "billed at $2.50" in result.stderr
    assert "billed" not in result.stdout


@pytest.fixture
def terminal(monkeypatch: pytest.MonkeyPatch) -> None:
    """A person at a terminal, so a command without --yes asks."""
    monkeypatch.setattr("agilerl.cli_common.is_interactive", lambda: True)


@pytest.mark.parametrize("command", [("deploy", "--version", VERSION), ("rollback",)])
def test_cli_gpu_without_yes_asks_and_resends_after_yes(
    server, terminal, command
) -> None:
    server.refusals.append(price_refusal(2.5))

    result = run_cli(server.url, "agent", *command, input="y\ny\n")

    assert result.exit_code == 0, result.output
    assert "Start billing at $2.50" in result.output
    assert server.posted[1]["confirmPricePerHourUsd"] == 2.5


def test_cli_deploy_sends_the_quoted_price_the_user_agreed_to(server, terminal) -> None:
    server.quotes.append({"pricePerHourUsd": 3.6, "resourceClassName": "l4x1"})

    result = run_cli(server.url, "agent", "deploy", "--version", VERSION, input="y\n")

    assert result.exit_code == 0, result.output
    assert [sent["confirmPricePerHourUsd"] for sent in server.posted] == [3.6]


@pytest.mark.parametrize("command", [("deploy", "--version", VERSION), ("rollback",)])
def test_cli_gpu_without_yes_and_a_no_to_the_price_sends_nothing_more(
    server, terminal, command
) -> None:
    server.refusals.append(price_refusal(2.5))

    result = run_cli(server.url, "agent", *command, input="y\nn\n")

    assert result.exit_code != 0
    assert len(server.posted) == 1


@pytest.mark.parametrize("command", [("deploy", "--version", VERSION), ("rollback",)])
def test_cli_gpu_price_that_moved_stops_with_the_new_price(server, command) -> None:
    server.refusals.extend([price_refusal(2.5), price_refusal(3.5)])

    result = run_cli(server.url, "agent", *command, "--yes")

    assert result.exit_code != 0
    assert "The hourly price changed to $3.50 per hour." in result.output
    assert len(server.posted) == 2


@pytest.mark.parametrize("command", [("deploy", "--version", VERSION), ("rollback",)])
def test_cli_managed_target_sends_no_price(server, command) -> None:
    result = run_cli(server.url, "agent", *command, "--yes")

    assert result.exit_code == 0, result.output
    assert len(server.posted) == 1
    assert "confirmPricePerHourUsd" not in server.posted[0]
    assert "billed" not in result.output


def test_sdk_deploy_with_eval_run_id_sends_it(server) -> None:
    with Arena(ArenaClient(api_key="k", base_url=server.url)) as arena:
        arena.deployments.deploy(AGENT, VERSION, eval_run_id=EVAL)

    assert server.posted[-1]["evalRunId"] == EVAL


def test_sdk_deploy_without_eval_run_id_sends_no_eval_key_and_returns_the_warnings(
    server,
) -> None:
    with Arena(ArenaClient(api_key="k", base_url=server.url)) as arena:
        answer = arena.deployments.deploy(AGENT, VERSION)

    assert "evalRunId" not in server.posted[-1]
    assert answer["warnings"] == [WARNING]


def test_sdk_deploy_raises_on_an_unconfirmed_price_without_resending(server) -> None:
    server.refusals.append(price_refusal(2.5))

    with Arena(ArenaClient(api_key="k", base_url=server.url)) as arena:
        with pytest.raises(ArenaConflictError):
            arena.deployments.deploy(AGENT, VERSION)

    assert len(server.posted) == 1


@pytest.mark.parametrize("command", [("deploy", "--version", VERSION), ("rollback",)])
def test_cli_url_change_without_yes_asks_with_both_urls_and_resends_after_yes(
    server, terminal, command
) -> None:
    server.refusals.append(url_refusal())

    result = run_cli(server.url, "agent", *command, input="y\ny\n")

    assert result.exit_code == 0, result.output
    assert OLD_URL in result.stderr
    assert NEW_URL in result.stderr
    assert "confirmUrlChange" not in server.posted[0]
    assert server.posted[1] == {**server.posted[0], "confirmUrlChange": True}


@pytest.mark.parametrize("command", [("deploy", "--version", VERSION), ("rollback",)])
def test_cli_url_change_with_a_no_sends_nothing_more(server, terminal, command) -> None:
    server.refusals.append(url_refusal())

    result = run_cli(server.url, "agent", *command, input="y\nn\n")

    assert result.exit_code != 0
    assert OLD_URL in result.stderr
    assert NEW_URL in result.stderr
    assert len(server.posted) == 1


@pytest.mark.parametrize("command", [("deploy", "--version", VERSION), ("rollback",)])
def test_cli_url_change_with_yes_resends_without_asking(server, command) -> None:
    server.refusals.append(url_refusal())

    result = run_cli(server.url, "agent", *command, "--yes")

    assert result.exit_code == 0, result.output
    assert server.posted[1] == {**server.posted[0], "confirmUrlChange": True}


@pytest.mark.parametrize("command", [("deploy", "--version", VERSION), ("rollback",)])
def test_cli_url_then_price_asks_both_and_resends_with_both_confirmed(
    server, terminal, command
) -> None:
    server.refusals.extend([url_refusal(), price_refusal(2.5)])

    result = run_cli(server.url, "agent", *command, input="y\ny\ny\n")

    assert result.exit_code == 0, result.output
    assert NEW_URL in result.stderr
    assert "Start billing at $2.50" in result.output
    assert len(server.posted) == 3
    assert server.posted[2] == {
        **server.posted[0],
        "confirmUrlChange": True,
        "confirmPricePerHourUsd": 2.5,
    }


@pytest.mark.parametrize("command", [("deploy", "--version", VERSION), ("rollback",)])
def test_cli_url_then_price_with_a_no_to_the_price_sends_nothing_more(
    server, terminal, command
) -> None:
    server.refusals.extend([url_refusal(), price_refusal(2.5)])

    result = run_cli(server.url, "agent", *command, input="y\ny\nn\n")

    assert result.exit_code != 0
    assert len(server.posted) == 2


@pytest.mark.parametrize("command", [("deploy", "--version", VERSION), ("rollback",)])
def test_cli_url_then_price_with_yes_answers_both(server, command) -> None:
    server.refusals.extend([url_refusal(), price_refusal(2.5)])

    result = run_cli(server.url, "agent", *command, "--yes")

    assert result.exit_code == 0, result.output
    assert server.posted[2] == {
        **server.posted[0],
        "confirmUrlChange": True,
        "confirmPricePerHourUsd": 2.5,
    }
