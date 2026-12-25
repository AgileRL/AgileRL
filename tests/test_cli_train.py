# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""The CLI shows a training quote's total as training, its eval and its judge, a quote sizes the manifest for its agent, a run is renamed, and ``arena agent train methods`` prints what the methods route offers (AF6.5 design, promise 18).

Arena is a loopback HTTP server that answers each route and records the call.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, HTTPServer, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlsplit

import pytest
from click.testing import CliRunner, Result

from agilerl.cli import main
from agilerl.cli_train import (
    dry_run_report,
    print_quote,
    start_run,
    training_manifest,
)
from agilerl.manifest_flags import bundled_schema, field_options
from tests.arena_views import RUN_DETAIL

AGENT = "01JA0000000000000000000001"

# The quote reply in AF8.7's design: training 4.05 + eval 3.00.
QUOTE = {
    "compute": "hosted",
    "resourceClass": "h100-80gb-x1",
    "gpuType": "h100-80",
    "gpusPerNode": 1,
    "numNodes": 1,
    "hourlyUsd": 3.0,
    "steps": 100,
    "stepSeconds": 36.0,
    "hours": 1.35,
    "estimateUsd": 7.05,
    "teacher": None,
    "eval": {
        "hours": 1.0,
        "usd": 3.0,
        "skipped": [],
        "allSkipped": False,
        "noEvalReason": None,
    },
}


def test_the_quote_total_reads_train_and_evaluate(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """AF8.7 promise 9."""
    print_quote(QUOTE)

    lines = [line.strip() for line in capsys.readouterr().out.splitlines()]
    assert "Train and evaluate: ~$7.05" in lines
    assert not [line for line in lines if line.startswith("estimate ")]


# AF14.221: the suite's `traffic` eval, skipped for an agent that never served.
NOT_SERVED = {
    "eval": "traffic",
    "reason": "NotServed",
    "message": "the agent has not served yet, so it has no calls to evaluate on",
}
# A suite of `traffic` alone, on an agent that never served: no eval runs.
NO_EVAL_RUNS = {
    "hours": 0.0,
    "usd": 0.0,
    "skipped": [NOT_SERVED],
    "allSkipped": True,
    "noEvalReason": "Every eval of the run's suite will be skipped.",
}


def test_a_quote_that_runs_no_eval_says_so_and_why(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """AF14.221."""
    print_quote(
        {
            **QUOTE,
            "estimateUsd": 4.05,
            "eval": NO_EVAL_RUNS,
        }
    )

    out = capsys.readouterr().out
    lines = [line.strip() for line in out.splitlines()]
    # The console wraps long lines; the words are what the user reads.
    words = " ".join(out.split())
    assert "Train: ~$4.05" in lines
    assert "No eval will run. Every eval of the run's suite will be skipped." in words
    assert (
        "Eval traffic skipped: the agent has not served yet, so it has no calls to evaluate on."
        in words
    )
    assert "Arena resolves the suite again when the run ends." in words


def test_a_quote_with_evaluation_off_says_no_eval_runs(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """AF14.221: ``eval: none`` totals training alone and says why no eval runs."""
    reason = "Evaluation is off for this run (eval: none)."
    print_quote(
        {
            **QUOTE,
            "estimateUsd": 4.05,
            "eval": {
                "hours": 0.0,
                "usd": 0.0,
                "skipped": [],
                "allSkipped": True,
                "noEvalReason": reason,
            },
        }
    )

    out = capsys.readouterr().out
    lines = [line.strip() for line in out.splitlines()]
    assert "Train: ~$4.05" in lines
    assert f"No eval will run. {reason}" in " ".join(out.split())
    assert "resolves the suite" not in out


def test_a_quote_names_a_skipped_eval_while_others_run(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """AF14.221."""
    print_quote({**QUOTE, "eval": {**QUOTE["eval"], "skipped": [NOT_SERVED]}})

    out = capsys.readouterr().out
    words = " ".join(out.split())
    assert "Train and evaluate: ~$7.05" in out
    assert "No eval will run" not in words
    assert (
        "Eval traffic skipped: the agent has not served yet, so it has no calls to evaluate on."
        in words
    )


def test_a_skipped_evals_name_prints_as_written(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """AF14.221: a bracket in an eval's name is text, not Rich markup."""
    skipped = {**NOT_SERVED, "eval": "calls[v2]"}
    print_quote({**QUOTE, "eval": {**QUOTE["eval"], "skipped": [skipped]}})

    assert "Eval calls[v2] skipped:" in capsys.readouterr().out


@pytest.mark.parametrize("message", ["not served", "not served."])
def test_a_skipped_eval_message_ends_with_one_full_stop(
    capsys: pytest.CaptureFixture[str], message: str
) -> None:
    """A skip message gets one full stop, never a doubled ``..``."""
    skipped = {**NOT_SERVED, "message": message}
    print_quote({**QUOTE, "eval": {**QUOTE["eval"], "skipped": [skipped]}})

    out = capsys.readouterr().out
    assert "Eval traffic skipped: not served.\n" in out
    assert ".." not in out


def test_a_judged_quote_that_runs_no_eval_totals_training_and_judge(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """AF14.221."""
    print_quote(
        {
            **QUOTE,
            "estimateUsd": 5.68,
            "judge": {"model": "zai-org/GLM-5.3-Flash", "episodes": 1600, "usd": 1.63},
            "eval": NO_EVAL_RUNS,
        }
    )

    lines = [line.strip() for line in capsys.readouterr().out.splitlines()]
    assert "Train and judge: ~$5.68" in lines
    assert "Judge tokens are billed as used." in lines


def test_a_string_total_from_the_api_prints_to_the_cent(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """AF8.7 promise 9."""
    # The API serialises its Decimal money as a JSON string.
    print_quote({**QUOTE, "estimateUsd": "47.0"})

    lines = [line.strip() for line in capsys.readouterr().out.splitlines()]
    assert "Train and evaluate: ~$47.00" in lines


# AF14.119's judge line: 1,600 episodes at $1.63, in the total.
JUDGE = {"model": "zai-org/GLM-5.3-Flash", "episodes": 1600, "usd": 1.63}


def test_a_quote_with_a_judge_shows_its_line_and_counts_it_in_the_total(
    capsys: pytest.CaptureFixture[str],
) -> None:
    print_quote({**QUOTE, "estimateUsd": 8.68, "judge": JUDGE})

    lines = [line.strip() for line in capsys.readouterr().out.splitlines()]
    assert "Judge: zai-org/GLM-5.3-Flash, about 1,600 episodes: ~$1.63" in lines
    assert "Train, evaluate and judge: ~$8.68" in lines
    assert (
        "Judge tokens are billed as used, including for after-run evaluation." in lines
    )


def test_a_judge_without_episodes_bills_as_used_and_is_not_in_the_total(
    capsys: pytest.CaptureFixture[str],
) -> None:
    print_quote({**QUOTE, "judge": {**JUDGE, "episodes": None, "usd": None}})

    lines = [line.strip() for line in capsys.readouterr().out.splitlines()]
    assert "Judge: zai-org/GLM-5.3-Flash: as used" in lines
    assert "Train and evaluate: ~$7.05" in lines
    assert (
        "Judge tokens are billed as used, including for after-run evaluation." in lines
    )


def test_a_quote_without_a_judge_says_nothing_of_judges(
    capsys: pytest.CaptureFixture[str],
) -> None:
    print_quote({**QUOTE, "judge": None})

    assert "Judge" not in capsys.readouterr().out


def test_the_quote_says_its_times_and_cost_are_estimates(
    capsys: pytest.CaptureFixture[str],
) -> None:
    print_quote({**QUOTE, "stepSeconds": 24.558857604316277})

    lines = [line.strip() for line in capsys.readouterr().out.splitlines()]
    assert "steps 100, about 24.6 s/step" in lines
    assert "Step time, hours and cost are estimates." in lines


def test_a_quote_at_full_length_rows_says_so(
    capsys: pytest.CaptureFixture[str],
) -> None:
    print_quote({**QUOTE, "fullLengthRows": True})

    lines = [line.strip() for line in capsys.readouterr().out.splitlines()]
    assert any(
        line.startswith("The estimate assumes full-length rows") for line in lines
    )


def test_a_quote_at_the_datasets_row_lengths_does_not_mention_them(
    capsys: pytest.CaptureFixture[str],
) -> None:
    print_quote({**QUOTE, "fullLengthRows": False})

    assert "full-length rows" not in capsys.readouterr().out


def test_a_quote_names_the_context_length_the_run_trains_at(
    capsys: pytest.CaptureFixture[str],
) -> None:
    print_quote({**QUOTE, "contextLength": 8192})

    lines = [line.strip() for line in capsys.readouterr().out.splitlines()]
    assert "context 8,192 tokens" in lines


def test_a_quote_without_a_step_time_shows_only_the_steps(
    capsys: pytest.CaptureFixture[str],
) -> None:
    print_quote({**QUOTE, "stepSeconds": None, "hours": None})

    lines = [line.strip() for line in capsys.readouterr().out.splitlines()]
    assert "steps 100" in lines


class RecordingClient:
    """Answers each path with a canned reply, and records each request's path and body."""

    def __init__(self, replies: dict[str, Any]) -> None:
        self.replies = replies
        self.sent: dict[str, Any] = {}

    def request(self, method: str, path: str, *, json: Any = None) -> Any:
        self.sent[path] = json
        return self.replies[path]


def test_a_quote_sizes_the_manifest_for_its_agent() -> None:
    manifest = {
        "training_type": "supervised",
        "dataset": "smoke-sft",
        "compute": "hosted",
    }
    client = RecordingClient(
        {
            f"agents/{AGENT}/training-runs/validate": {"ok": True, "errors": []},
            "compute/fit": [],
            f"agents/{AGENT}/training-runs/quote": QUOTE,
        }
    )

    dry_run_report(client, AGENT, manifest)

    assert client.sent["compute/fit"] == {
        "agentId": AGENT,
        "manifest": manifest,
        "compute": "hosted",
    }


class RenameRecorder(BaseHTTPRequestHandler):
    """Records each PATCH's path and JSON body, and answers with the renamed run."""

    sent: list[tuple[str, Any]]

    def do_PATCH(self) -> None:
        length = int(self.headers["Content-Length"])
        body = json.loads(self.rfile.read(length))
        self.sent.append((self.path, body))
        reply = json.dumps({"id": RUN, "name": body["name"]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(reply)))
        self.end_headers()
        self.wfile.write(reply)

    def log_message(self, *args: object) -> None:
        pass


RUN = "01JA0000000000000000000002"


@pytest.fixture
def arena_server() -> Iterator[tuple[str, list[tuple[str, Any]]]]:
    sent: list[tuple[str, Any]] = []
    handler = type("Handler", (RenameRecorder,), {"sent": sent})
    server = HTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
    ).start()
    yield f"http://127.0.0.1:{server.server_address[1]}", sent
    server.shutdown()


def test_rename_sends_the_new_name_to_the_run(
    arena_server: tuple[str, list[tuple[str, Any]]],
) -> None:
    url, sent = arena_server

    result = CliRunner(env={"ARENA_API_KEY": "cli-key", "ARENA_BASE_URL": url}).invoke(
        main, ["agent", "runs", "rename", "--agent", AGENT, RUN, "baseline v2"]
    )

    assert result.exit_code == 0, result.output
    assert sent == [
        (f"/api/agents/{AGENT}/training-runs/{RUN}", {"name": "baseline v2"})
    ]
    assert "baseline v2" in result.output


SHOWN_RUN = {
    "id": RUN,
    "bestEvalLoss": 0.4,
    "checkpoints": [
        {
            "id": "c2",
            "step": 20,
            "isBest": True,
            "isLast": True,
            "evalLoss": 0.4,
            "modelVersionId": None,
            "createdAt": "2026-12-11T10:00:00Z",
        },
        {
            "id": "c1",
            "step": 10,
            "isBest": False,
            "isLast": False,
            "evalLoss": None,
            "modelVersionId": None,
            "createdAt": "2026-12-11T09:00:00Z",
        },
    ],
}


class RunServer(BaseHTTPRequestHandler):
    """Answers every GET with ``SHOWN_RUN``."""

    def do_GET(self) -> None:
        reply = json.dumps(SHOWN_RUN).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(reply)))
        self.end_headers()
        self.wfile.write(reply)

    def log_message(self, *args: object) -> None:
        pass


@pytest.fixture
def run_server() -> Iterator[str]:
    server = HTTPServer(("127.0.0.1", 0), RunServer)
    threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
    ).start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()


def checkpoints(url: str, *flags: str) -> Result:
    return CliRunner(env={"ARENA_API_KEY": "cli-key", "ARENA_BASE_URL": url}).invoke(
        main, [*flags, "agent", "runs", "checkpoints", "--agent", AGENT, RUN]
    )


def test_checkpoints_without_a_verb_lists_them(run_server: str) -> None:
    result = checkpoints(run_server)

    assert result.exit_code == 0, result.output
    assert result.stdout.splitlines() == [
        "Step\tEval loss\tBest\tLast\tModel version\tID",
        "20\t0.4\tyes\tyes\t\tc2",
        "10\t\t\t\t\tc1",
    ]


def test_checkpoints_as_json_carry_the_best_eval_loss(run_server: str) -> None:
    result = checkpoints(run_server, "--json")

    assert result.exit_code == 0, result.output
    assert json.loads(result.output) == {
        "bestEvalLoss": 0.4,
        "checkpoints": SHOWN_RUN["checkpoints"],
    }


def test_gpus_without_compute_leave_the_compute_to_arena() -> None:
    # No reply is canned: choosing compute would ask Arena for its compute.
    client = RecordingClient({})

    manifest = training_manifest(client, None, {"gpus": "h100-80x8"})

    assert manifest == {"gpus": "h100-80x8"}
    assert client.sent == {}


def test_gpus_keep_the_compute_named_with_them() -> None:
    client = RecordingClient({})

    manifest = training_manifest(client, None, {"gpus": "h100-80x8", "compute": "lab"})

    assert manifest == {"gpus": "h100-80x8", "compute": "lab"}


def test_a_files_checkpoint_export_reaches_the_run_under_the_flags(
    tmp_path: Path,
) -> None:
    run = tmp_path / "run.yaml"
    run.write_text(
        "training_type: supervised\n"
        "dataset: support\n"
        "training:\n"
        "  checkpoint_export:\n"
        "    format: merged\n"
        "    trigger: final\n",
        encoding="utf-8",
    )

    manifest = training_manifest(
        RecordingClient({}), run, {"steps": 50, "compute": "lab"}
    )

    assert manifest == {
        "training_type": "supervised",
        "dataset": "support",
        "training": {"checkpoint_export": {"format": "merged", "trigger": "final"}},
        "steps": 50,
        "compute": "lab",
    }


def test_a_files_dataset_range_times_reach_the_run_as_text(tmp_path: Path) -> None:
    run = tmp_path / "run.yaml"
    run.write_text(
        "dataset:\n"
        "  name: traffic\n"
        "  from: 2026-12-01T00:00:00Z\n"
        "  to: 2026-12-08T00:00:00Z\n",
        encoding="utf-8",
    )

    manifest = training_manifest(RecordingClient({}), run, {"compute": "lab"})

    assert manifest["dataset"] == {
        "name": "traffic",
        "from": "2026-12-01T00:00:00Z",
        "to": "2026-12-08T00:00:00Z",
    }


ROUTE = f"agents/{AGENT}/training-runs/methods"
# A reply the contract would not give for a reasoning dataset (distillation is
# turned off), so the printed set can only have come from the route.
REPLY = {
    "input": {
        "kind": "reasoning",
        "id": "01JF8Z5R2M3N4P5Q6R7S8T9V0X",
        "name": "support",
    },
    "methods": [
        {
            "trainingType": "supervised",
            "offered": False,
            "reason": "A reasoning dataset can't train supervised.",
        },
        {
            "trainingType": "preference",
            "offered": False,
            "reason": "A reasoning dataset can't train preference.",
        },
        {"trainingType": "reinforcement", "offered": True, "reason": None},
        {
            "trainingType": "distillation",
            "offered": False,
            "reason": "Arena has turned distillation off.",
        },
    ],
}


@dataclass
class FakeArena:
    """Arena on a loopback port: answers the methods route with ``REPLY``, records each call.

    It also serves the training schema, which ``agent train`` reads to build its options.
    """

    url: str
    calls: list[tuple[str, str, dict[str, str]]] = field(default_factory=list)


@pytest.fixture
def arena() -> Iterator[FakeArena]:
    fake = FakeArena(url="")

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            url = urlsplit(self.path)
            path = url.path.removeprefix("/api/")
            fake.calls.append(("GET", path, dict(parse_qsl(url.query))))
            body: Any = {"error": "not_found", "description": path}
            status = 404
            if path == ROUTE:
                body, status = REPLY, 200
            elif path == "schemas/training":
                body, status = bundled_schema("training"), 200
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *_args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    fake.url = f"http://127.0.0.1:{server.server_port}"
    thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
    )
    thread.start()
    yield fake
    server.shutdown()
    thread.join()


def methods(arena: FakeArena, *args: str) -> Result:
    return CliRunner().invoke(
        main,
        [
            "--base-url",
            arena.url,
            "--api-key",
            "cli-key",
            "agent",
            "train",
            "methods",
            "--agent",
            AGENT,
            *args,
        ],
    )


@pytest.mark.parametrize(
    ("args", "query"),
    [
        (["--dataset", "support"], {"dataset": "support"}),
        (["--environment", "support-env:v2"], {"environment": "support-env:v2"}),
    ],
    ids=["dataset", "environment"],
)
def test_methods_asks_the_route_about_the_named_input(
    arena: FakeArena, args: list[str], query: dict[str, str]
) -> None:
    result = methods(arena, *args)

    assert result.exit_code == 0, result.output
    assert ("GET", ROUTE, query) in arena.calls


def test_methods_prints_the_routes_offered_set_first_then_the_rest_with_reasons(
    arena: FakeArena,
) -> None:
    result = methods(arena, "--dataset", "support")

    assert result.exit_code == 0, result.output
    lines = {
        line.split()[0]: index
        for index, line in enumerate(result.output.splitlines())
        if line.split()
        and line.split()[0] in {m["trainingType"] for m in REPLY["methods"]}
    }
    offered = [m for m in REPLY["methods"] if m["offered"]]
    refused = [m for m in REPLY["methods"] if not m["offered"]]
    assert set(lines) == {m["trainingType"] for m in REPLY["methods"]}
    assert max(lines[m["trainingType"]] for m in offered) < min(
        lines[m["trainingType"]] for m in refused
    )
    printed = result.output.splitlines()
    for method in refused:
        assert method["reason"] in printed[lines[method["trainingType"]]]


def test_train_options_before_methods_are_a_usage_error_not_dropped(
    arena: FakeArena,
) -> None:
    """Regression: ``agent train --agent X methods`` lost ``--agent X`` and ran for the saved agent."""
    result = CliRunner().invoke(
        main,
        [
            "--base-url",
            arena.url,
            "--api-key",
            "cli-key",
            "agent",
            "train",
            "--agent",
            AGENT,
            "methods",
            "--dataset",
            "support",
        ],
    )

    # Click's exit code for a usage error.
    assert result.exit_code == 2, result.output
    assert "--agent" in result.output
    assert not [call for call in arena.calls if call[1] == ROUTE]


class KeywordClient:
    """Records each request's method, path and keyword arguments."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str, dict[str, Any]]] = []

    def request(self, method: str, path: str, **kwargs: Any) -> Any:
        self.calls.append((method, path, kwargs))
        return {"id": "01JA0000000000000000000002"}


def test_train_replaces_names_the_run_arena_stops_once_the_new_one_starts() -> None:
    client = KeywordClient()

    start_run(
        client,
        AGENT,
        {"training_type": "reinforcement"},
        "key-1",
        replaces="01JA0000000000000000000009",
    )

    method, path, kwargs = client.calls[0]
    assert (method, path) == ("POST", f"agents/{AGENT}/training-runs")
    assert kwargs["params"] == {"replaces": "01JA0000000000000000000009"}


@dataclass
class TrainArena:
    """Arena on a loopback port for ``agent train``: serves the training schema, quotes ``QUOTE`` and records each run it starts."""

    url: str
    started: list[Any] = field(default_factory=list)
    validation: dict[str, Any] = field(
        default_factory=lambda: {"ok": True, "errors": []}
    )
    quote: dict[str, Any] = field(default_factory=lambda: QUOTE)


@pytest.fixture
def train_arena() -> Iterator[TrainArena]:
    fake = TrainArena(url="")

    class Handler(BaseHTTPRequestHandler):
        def reply(self, body: Any, status: int = 200) -> None:
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            path = urlsplit(self.path).path.removeprefix("/api/")
            if path == "schemas/training":
                self.reply(bundled_schema("training"))
            else:
                self.reply({"error": "not_found", "description": path}, 404)

        def do_POST(self) -> None:
            path = urlsplit(self.path).path.removeprefix("/api/")
            length = int(self.headers["Content-Length"])
            body = json.loads(self.rfile.read(length))
            if path == f"agents/{AGENT}/training-runs/quote":
                self.reply(fake.quote)
            elif path == f"agents/{AGENT}/training-runs/validate":
                self.reply(fake.validation)
            elif path.endswith("/fit"):
                self.reply([])
            elif path == f"agents/{AGENT}/training-runs":
                fake.started.append(body)
                self.reply({**RUN_DETAIL, "id": RUN, "name": "run"}, 201)
            else:
                self.reply({"error": "not_found", "description": path}, 404)

        def log_message(self, *_args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    fake.url = f"http://127.0.0.1:{server.server_port}"
    thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
    )
    thread.start()
    yield fake
    server.shutdown()
    thread.join()


def train_with(
    arena: TrainArena, tmp_path: Path, *flags: str, root_flags: tuple[str, ...] = ()
) -> Result:
    run = tmp_path / "run.yaml"
    run.write_text(
        "training_type: reinforcement\nenvironment: support-env\ncompute: hosted\n",
        encoding="utf-8",
    )
    return CliRunner().invoke(
        main,
        [
            "--base-url",
            arena.url,
            "--api-key",
            "cli-key",
            *root_flags,
            "agent",
            "train",
            "--agent",
            AGENT,
            "-f",
            str(run),
            "--yes",
            *flags,
        ],
    )


def test_train_eval_names_the_suite_the_run_pins(
    train_arena: TrainArena, tmp_path: Path
) -> None:
    """AF7.8 L2."""
    result = train_with(train_arena, tmp_path, "--eval", "release:v2")

    assert result.exit_code == 0, result.output
    assert [body["eval"] for body in train_arena.started] == [{"suite": "release:v2"}]


def test_train_eval_none_skips_the_runs_eval(
    train_arena: TrainArena, tmp_path: Path
) -> None:
    """AF7.8 L2."""
    result = train_with(train_arena, tmp_path, "--eval", "none")

    assert result.exit_code == 0, result.output
    assert [body["eval"] for body in train_arena.started] == ["none"]


@pytest.mark.parametrize(
    ("dataset", "kept"),
    [
        ("traffic", {"name": "traffic"}),
        (
            "{name: traffic, last: 7d, model_versions: [v3]}",
            {"name": "traffic", "model_versions": ["v3"]},
        ),
    ],
)
def test_train_from_and_to_set_the_datasets_range(
    train_arena: TrainArena, tmp_path: Path, dataset: str, kept: dict
) -> None:
    run = tmp_path / "run.yaml"
    run.write_text(f"training_type: supervised\ndataset: {dataset}\n", encoding="utf-8")

    result = CliRunner().invoke(
        main,
        [
            *("--base-url", train_arena.url, "--api-key", "cli-key"),
            *("agent", "train", "--agent", AGENT, "-f", str(run), "--yes"),
            *("--compute", "hosted"),
            *("--from", "2026-12-01T09:00", "--to", "2026-12-08"),
        ],
    )

    assert result.exit_code == 0, result.output
    assert [body["dataset"] for body in train_arena.started] == [
        {**kept, "from": "2026-12-01T09:00:00Z", "to": "2026-12-08T00:00:00Z"}
    ]
    assert ["window" in body for body in train_arena.started] == [False]


# --- AF13.4c promise 200: quote and validate warnings are printed ---------------

POD_WARNING = (
    "Rollout batch 62 x group size 4 runs 248 sandbox Pods per node, past 240; "
    "lower training.rollout_batch_size or train on more nodes."
)
OTHER_WARNING = "A second warning the quote carries."


def test_the_quote_prints_each_of_its_warnings(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """AF13.4c promise 200."""
    print_quote({**QUOTE, "warnings": [POD_WARNING, OTHER_WARNING]})

    # Either stream: the design says printed, not where.
    printed = capsys.readouterr()
    out = printed.out + printed.err
    assert POD_WARNING in out
    assert OTHER_WARNING in out


def test_a_quote_prints_each_validate_warning(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """AF13.4c promise 200."""
    client = RecordingClient(
        {
            f"agents/{AGENT}/training-runs/validate": {
                "ok": True,
                "errors": [],
                "warnings": [
                    {"path": "training.rollout_batch_size", "message": POD_WARNING}
                ],
            },
            "compute/fit": [],
            f"agents/{AGENT}/training-runs/quote": QUOTE,
        }
    )

    dry_run_report(
        client,
        AGENT,
        {"training_type": "reinforcement", "environment": "support-env"},
    )

    # Either stream: the design says printed, not where.
    printed = capsys.readouterr()
    assert POD_WARNING in printed.out + printed.err


def test_train_harness_flags_set_the_manifests_harness_and_config(
    train_arena: TrainArena, tmp_path: Path
) -> None:
    """AF13.4q CLI: ``--harness`` and ``--harness-config`` set the manifest's fields."""
    run = tmp_path / "run.yaml"
    run.write_text(
        "training_type: reinforcement\nenvironment: support-env\ncompute: hosted\n",
        encoding="utf-8",
    )

    result = CliRunner().invoke(
        main,
        [
            "--base-url",
            train_arena.url,
            "--api-key",
            "cli-key",
            "agent",
            "train",
            "--agent",
            AGENT,
            "-f",
            str(run),
            "--yes",
            "--harness",
            "codex@0.177.4",
            "--harness-config",
            "codex:v2",
        ],
    )

    assert result.exit_code == 0, result.output
    assert [
        (body["harness"], body["harness_config"]) for body in train_arena.started
    ] == [("codex@0.177.4", "codex:v2")]


# --- AF13.4c promise 200: quote and validate warnings are printed ---------------

POD_WARNING = (
    "Rollout batch 62 x group size 4 runs 248 sandbox Pods per node, past 240; "
    "lower training.rollout_batch_size or train on more nodes."
)
OTHER_WARNING = "A second warning the quote carries."


# docs/design/cli-terminology.md §2 and §3: --compute and --quote.


@pytest.mark.parametrize("mode", [(), ("--yes",)], ids=["ask", "yes"])
def test_train_quote_starts_no_run(
    train_arena: TrainArena, tmp_path: Path, mode: tuple[str, ...]
) -> None:
    """cli-terminology §3 and Errors: ``--quote`` never creates a run, also with ``--yes``."""
    run = tmp_path / "run.yaml"
    run.write_text(
        "training_type: reinforcement\nenvironment: support-env\ncompute: hosted\n",
        encoding="utf-8",
    )

    result = CliRunner().invoke(
        main,
        [
            "--base-url",
            train_arena.url,
            "--api-key",
            "cli-key",
            "agent",
            "train",
            "--agent",
            AGENT,
            "-f",
            str(run),
            "--quote",
            *mode,
        ],
    )

    assert result.exit_code == 0, result.output
    assert train_arena.started == []


# AF7.34 promise 7: the run's system prompt.


@pytest.mark.parametrize("mode", ["--quote", "--yes"], ids=["quote", "start"])
def test_train_prints_the_system_prompt_the_run_would_train_with(
    train_arena: TrainArena, tmp_path: Path, mode: str
) -> None:
    train_arena.quote = {**QUOTE, "prompt": "gsm8k-answer-tags:v1"}

    result = train_with(train_arena, tmp_path, mode)

    assert result.exit_code == 0, result.output
    assert "  system prompt gsm8k-answer-tags:v1" in result.output.splitlines()


@pytest.mark.parametrize("mode", ["--quote", "--yes"], ids=["quote", "start"])
def test_train_prints_no_system_prompt_line_when_the_quote_names_none(
    train_arena: TrainArena, tmp_path: Path, mode: str
) -> None:
    result = train_with(train_arena, tmp_path, mode)

    assert result.exit_code == 0, result.output
    assert "system prompt" not in result.output


def test_train_quote_json_exits_1_on_an_invalid_manifest(
    train_arena: TrainArena, tmp_path: Path
) -> None:
    """coding-agents docs: ``--json ... --quote`` exits 1 when the manifest is invalid."""
    train_arena.validation = {
        "ok": False,
        "errors": [{"path": "environment", "message": "No such environment."}],
    }
    result = train_with(train_arena, tmp_path, "--quote", root_flags=("--json",))

    assert result.exit_code == 1, result.output
    assert json.loads(result.stdout)["validation"] == train_arena.validation


def test_train_compute_flag_sends_the_run_there(
    train_arena: TrainArena, tmp_path: Path
) -> None:
    """cli-terminology §2: ``--compute`` replaces ``--target`` and the manifest says ``compute``."""
    result = train_with(train_arena, tmp_path, "--compute", "lab")

    assert result.exit_code == 0, result.output
    [started] = train_arena.started
    assert started["compute"] == "lab"
    assert "target" not in started


@pytest.mark.parametrize(
    "flags", [("--target", "lab"), ("--dry-run",)], ids=["target", "dry-run"]
)
def test_train_old_flags_are_no_such_option(
    train_arena: TrainArena, tmp_path: Path, flags: tuple[str, ...]
) -> None:
    """cli-terminology Errors: an old CLI name fails as click's unknown option, exit 2."""
    result = train_with(train_arena, tmp_path, *flags)

    assert result.exit_code == 2, result.output
    assert "No such option" in result.output
    assert train_arena.started == []


def test_the_bundled_schema_still_gives_a_dataset_flag() -> None:
    options = {o.field: o.kind for o in field_options(bundled_schema("training"))}

    assert options["dataset"] == "string"
    assert "eval" not in options


def test_train_from_and_to_require_a_dataset(
    train_arena: TrainArena, tmp_path: Path
) -> None:
    run = tmp_path / "run.yaml"
    run.write_text(
        "training_type: reinforcement\nenvironment: calc\n", encoding="utf-8"
    )

    result = CliRunner().invoke(
        main,
        [
            *("--base-url", train_arena.url, "--api-key", "cli-key"),
            *("agent", "train", "--agent", AGENT, "-f", str(run), "--yes"),
            *("--compute", "hosted"),
            *("--from", "2026-12-01T09:00", "--to", "2026-12-08"),
        ],
    )

    assert result.exit_code == 2, result.output
    assert "--from and --to require a dataset." in result.output
    assert train_arena.started == []
