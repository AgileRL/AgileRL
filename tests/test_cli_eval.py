# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""``arena agent eval`` starts a suite run and ``agent eval-runs`` reads and stops them.

Promises: docs/design/af7-8-eval-suites.md L4, and docs/design/cli-command-cleanup.md 43 to 45
(AF14.304: ``eval-suite-runs`` became ``eval`` and ``eval-runs``). The system prompt:
docs/design/af7-22-evals-send-the-system-prompt.md. ``--base-model``:
docs/design/af7-25-eval-base-model.md.

Arena is a loopback HTTP server that answers the suite-run routes and records each call.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs

import click.testing
import pytest
from click.testing import CliRunner

from agilerl.cli import main

AGENT = "01JF8Z5R2M3N4P5Q6R7S8T9V0W"
MODEL = "01JF8Z5R2M3N4P5Q6R7S8T9V0M"
RUN = "01JF8Z5R2M3N4P5Q6R7S8T9V1A"
SUITE_RUNS = f"/api/agents/{AGENT}/eval-suite-runs"

# One new eval at $4.65, one skipped.
QUOTE = {
    "compute": "hosted",
    "gpus": [
        {
            "modelVersionId": MODEL,
            "baseModel": "Qwen/Qwen3-8B",
            "shape": "l4x1",
            "hourlyUsd": 1.0,
            "reason": None,
        }
    ],
    "cpuNode": None,
    "judge": {
        "model": "openai/gpt-4.1",
        "inputUsdPerMtok": 2.0,
        "outputUsdPerMtok": 8.0,
    },
    "evals": [
        {
            "name": "refunds",
            "modelVersionId": MODEL,
            "forComparison": False,
            "reusedEvalRunId": None,
            "skipped": None,
            "prompt": "support:v4",
            "takesPrompt": True,
            "sourceKind": "promptAndAnswer",
            "heldOutRows": 10,
            "heldOutRowsEstimated": True,
            "window": None,
            "cpuHours": 0.0,
            "cpuUsd": 0.0,
            "callsUsd": 0.0,
            "gpuHours": 1.0,
            "gpuUsd": 1.0,
            "judge": {
                "model": "openai/gpt-4.1",
                "inputUsdPerMtok": 2.0,
                "outputUsdPerMtok": 8.0,
            },
            "judgeUsd": 3.65,
            "estimateUsd": 4.65,
        },
        {
            "name": "faq",
            "modelVersionId": MODEL,
            "forComparison": False,
            "reusedEvalRunId": None,
            "skipped": {"reason": "DatasetMissing", "message": "No dataset nowhere."},
            "window": None,
            "prompt": None,
            "takesPrompt": False,
            "sourceKind": None,
            "heldOutRows": None,
            "heldOutRowsEstimated": False,
            "cpuHours": 0.0,
            "cpuUsd": 0.0,
            "callsUsd": 0.0,
            "gpuHours": 0.0,
            "gpuUsd": 0.0,
            "judge": None,
            "judgeUsd": 0.0,
            "estimateUsd": 0.0,
        },
    ],
    "totalUsd": 4.65,
    "complete": True,
}
# An EvalSuiteRunView of suite release v1: refunds pending, faq skipped.
SUITE_RUN = {
    "id": RUN,
    "model": {
        "id": MODEL,
        "displayName": "support, best",
        "label": None,
        "baseModel": "Qwen/Qwen3-8B",
    },
    "suite": {
        "name": "release",
        "versionId": "01JF8Z5R2M3N4P5Q6R7S8T9V0S",
        "version": 1,
        "reference": "release:v1",
    },
    "compareWith": None,
    "forComparisonOf": None,
    "trigger": "user",
    "trainingRunId": None,
    "state": "running",
    "createdAt": "2026-12-12T10:00:00Z",
    "evals": [
        {
            "name": "refunds",
            "evalVersionId": "01JF8Z5R2M3N4P5Q6R7S8T9V0E",
            "evalRunId": "01JF8Z5R2M3N4P5Q6R7S8T9V2B",
            "reused": False,
            "passIf": None,
            "message": None,
            "window": None,
            "phase": "Pending",
            "skipped": None,
            "prompt": "support:v4",
            "takesPrompt": True,
            "result": None,
            "comparison": None,
            "notCompared": None,
        },
        {
            "name": "faq",
            "evalVersionId": None,
            "evalRunId": None,
            "reused": False,
            "passIf": None,
            "message": None,
            "window": None,
            "phase": None,
            "skipped": {"reason": "DatasetMissing", "message": "No dataset nowhere."},
            "prompt": None,
            "takesPrompt": False,
            "result": None,
            "comparison": None,
            "notCompared": None,
        },
    ],
}


def answer(
    method: str,
    path: str,
    query: dict[str, list[str]],
    quote: dict[str, Any],
    unscored: list[dict[str, Any]] | None = None,
) -> tuple[int, Any]:
    """The suite-run routes' answer to ``method path``, quoting ``quote``; any other path is 404.

    Like Arena, the list is a page only when ``pageSize`` or ``cursor`` is sent,
    else a bare array. With ``unscored``, those are the agent's only runs, newest
    first: none has a result, so latest is null, and the list filters them as
    Arena does.
    """
    if unscored is not None and method == "GET":
        if path == f"{SUITE_RUNS}/latest":
            return 200, None
        if path.rstrip("/") == SUITE_RUNS:
            version = query.get("modelVersionId", [None])[0]
            comparisons = query.get("includeComparisonRuns") == ["true"]
            items = [
                item
                for item in unscored
                if version in (None, item["model"]["id"])
                and (comparisons or item["forComparisonOf"] is None)
            ]
            if "pageSize" in query or "cursor" in query:
                return 200, {"items": items, "nextCursor": None}
            return 200, items
    if method == "POST" and path == f"{SUITE_RUNS}/quote":
        return 200, quote
    if method == "POST" and path.rstrip("/") == SUITE_RUNS:
        return 201, SUITE_RUN
    if method == "POST" and path == f"{SUITE_RUNS}/{RUN}/stop":
        return 200, {**SUITE_RUN, "state": "stopped"}
    if method == "GET" and path.rstrip("/") == SUITE_RUNS:
        if "pageSize" in query or "cursor" in query:
            return 200, {"items": [SUITE_RUN], "nextCursor": None}
        return 200, [SUITE_RUN]
    if method == "GET" and path in (f"{SUITE_RUNS}/latest", f"{SUITE_RUNS}/{RUN}"):
        return 200, SUITE_RUN
    return 404, {"error": "NotFound", "description": f"No route {method} {path}."}


class FakeArena(ThreadingHTTPServer):
    """Arena on loopback: answers each suite-run request and records it."""

    def __init__(self, quote: dict[str, Any] = QUOTE) -> None:
        self.requests: list[tuple[str, str, Any]] = []
        self.quote = quote
        self.unscored: list[dict[str, Any]] | None = None
        arena = self

        class Handler(BaseHTTPRequestHandler):
            def handle_any(self) -> None:
                length = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(length)) if length else None
                path, _, query = self.path.partition("?")
                arena.requests.append((self.command, path, body))
                status, data = answer(
                    self.command, path, parse_qs(query), arena.quote, arena.unscored
                )
                payload = json.dumps(data).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            do_GET = do_POST = handle_any

            def log_message(self, *_args: object) -> None:
                pass

        super().__init__(("127.0.0.1", 0), Handler)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}"


def serve(quote: dict[str, Any]) -> Iterator[FakeArena]:
    server = FakeArena(quote)
    # A short poll, so shutdown returns at once.
    thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
    )
    thread.start()
    yield server
    server.shutdown()
    server.server_close()


@pytest.fixture
def fake_arena() -> Iterator[FakeArena]:
    yield from serve(QUOTE)


@pytest.fixture
def unpriced_arena() -> Iterator[FakeArena]:
    """Arena whose quote is incomplete, so it can't be priced."""
    yield from serve({**QUOTE, "complete": False})


@pytest.fixture
def unscored_arena() -> Iterator[FakeArena]:
    """Arena where no eval run has a result; a test sets ``unscored`` to the agent's runs."""
    for server in serve(QUOTE):
        server.unscored = []
        yield server


def run(arena: FakeArena, *args: str) -> click.testing.Result:
    """Run ``arena agent ARGS --agent AGENT`` against ``arena``, with no terminal."""
    return CliRunner().invoke(
        main,
        ["agent", *args, "--agent", AGENT],
        env={"ARENA_API_KEY": "cli-key", "ARENA_BASE_URL": arena.url},
    )


def warm_cli() -> None:
    """Run one command: the first in a process loads the CLI's commands and its HTTP client.

    Called at import, so collection pays for it and no test's timing does.
    """
    for server in serve(QUOTE):
        run(server, "eval-runs", "show", RUN)


warm_cli()


def posts(arena: FakeArena) -> list[tuple[str, Any]]:
    """Each POST's path, without a trailing slash, and its body."""
    return [
        (path.rstrip("/"), body)
        for method, path, body in arena.requests
        if method == "POST"
    ]


# What the CLI says of a run with no price when Arena gives no reason for it.
NO_REASON_GIVEN = (
    "Arena cannot price every eval in this suite yet, so the run cannot start: "
    "an eval's rows have not been counted yet, or its GPUs have no price."
)


def unwrapped(result: click.testing.Result) -> str:
    """All ``result`` printed, on one line: click and the console wrap long text."""
    return " ".join(result.output.split())


def test_run_quotes_then_creates_with_the_same_body(fake_arena: FakeArena) -> None:
    """L4."""
    result = run(
        fake_arena,
        "eval",
        "--suite",
        "release:v1",
        "--version",
        MODEL,
        "--compute",
        "lab",
        "--yes",
    )

    assert result.exit_code == 0, result.output
    body = {"model": MODEL, "suite": "release:v1", "compute": "lab"}
    assert posts(fake_arena) == [(f"{SUITE_RUNS}/quote", body), (SUITE_RUNS, body)]


def test_run_prints_the_quotes_total_and_the_new_suite_runs_id(
    fake_arena: FakeArena,
) -> None:
    """L4."""
    result = run(
        fake_arena,
        "eval",
        "--suite",
        "release",
        "--version",
        MODEL,
        "--yes",
    )

    assert result.exit_code == 0, result.output
    assert "4.65" in result.output
    assert RUN in result.output


def test_run_with_rerun_creates_with_rerun(fake_arena: FakeArena) -> None:
    """L4."""
    result = run(
        fake_arena,
        "eval",
        "--suite",
        "release",
        "--version",
        MODEL,
        "--rerun",
        "--yes",
    )

    assert result.exit_code == 0, result.output
    created = [body for path, body in posts(fake_arena) if path == SUITE_RUNS]
    assert created == [{"model": MODEL, "suite": "release", "rerun": True}]


def test_run_with_rerun_prices_the_rerun(fake_arena: FakeArena) -> None:
    """L4: the quote gets ``rerun`` too, so the price shown is what create charges."""
    result = run(
        fake_arena,
        "eval",
        "--suite",
        "release",
        "--version",
        MODEL,
        "--rerun",
        "--yes",
    )

    assert result.exit_code == 0, result.output
    quoted = [body for path, body in posts(fake_arena) if path == f"{SUITE_RUNS}/quote"]
    assert quoted == [{"model": MODEL, "suite": "release", "rerun": True}]


def test_quote_with_rerun_prices_the_rerun(fake_arena: FakeArena) -> None:
    """Promise 44: the quote takes ``--rerun`` as the API's quote takes ``rerun``."""
    result = run(
        fake_arena,
        "eval",
        "--suite",
        "release",
        "--version",
        MODEL,
        "--rerun",
        "--quote",
    )

    assert result.exit_code == 0, result.output
    assert posts(fake_arena) == [
        (f"{SUITE_RUNS}/quote", {"model": MODEL, "suite": "release", "rerun": True})
    ]


def test_run_from_and_to_quote_and_create_on_the_same_window(
    fake_arena: FakeArena,
) -> None:
    """AF14.358: the window goes in the quote and the create alike."""
    result = run(
        fake_arena,
        "eval",
        "--suite",
        "release",
        "--version",
        MODEL,
        "--from",
        "2026-12-07T15:00",
        "--to",
        "2026-12-14T16:00",
        "--yes",
    )

    assert result.exit_code == 0, result.output
    window = {"from": "2026-12-07T15:00:00Z", "to": "2026-12-14T16:00:00Z"}
    body = {"model": MODEL, "suite": "release", "window": window}
    assert posts(fake_arena) == [(f"{SUITE_RUNS}/quote", body), (SUITE_RUNS, body)]


def test_run_refuses_a_quote_it_cannot_price_before_asking(
    unpriced_arena: FakeArena,
) -> None:
    """L4: an incomplete quote starts nothing."""
    result = run(
        unpriced_arena,
        "eval",
        "--suite",
        "release",
        "--version",
        MODEL,
        "--yes",
    )

    assert result.exit_code != 0
    assert [path for path, _ in posts(unpriced_arena)] == [f"{SUITE_RUNS}/quote"]
    assert NO_REASON_GIVEN in unwrapped(result)


def _assert_refused(fake_arena: FakeArena) -> None:
    result = run(
        fake_arena,
        "eval",
        "--suite",
        "release",
        "--version",
        MODEL,
        "--yes",
    )

    assert result.exit_code != 0
    assert [path for path, _ in posts(fake_arena)] == [f"{SUITE_RUNS}/quote"]


def test_run_refuses_an_unpriced_gpu_line_even_when_it_has_a_reason(
    fake_arena: FakeArena,
) -> None:
    """A reason explains an offline cluster only on a priced line."""
    unpriced = {**QUOTE["gpus"][0], "hourlyUsd": None, "reason": "No class fits."}
    fake_arena.quote = {**QUOTE, "complete": False, "gpus": [unpriced]}

    _assert_refused(fake_arena)


def test_run_refuses_an_unpriced_eval_even_when_a_line_has_a_reason(
    fake_arena: FakeArena,
) -> None:
    """An eval with no estimate is not priced, whatever the GPU line says."""
    unpriced = {**QUOTE["evals"][0], "estimateUsd": None}
    fake_arena.quote = {
        **QUOTE,
        "complete": False,
        "gpus": [{**QUOTE["gpus"][0], "reason": "The cluster is offline."}],
        "evals": [unpriced, QUOTE["evals"][1]],
    }

    _assert_refused(fake_arena)


def test_run_on_an_offline_cluster_warns_with_its_reason_and_starts(
    fake_arena: FakeArena,
) -> None:
    """A priced quote that is incomplete only because its cluster is offline still starts: the run waits."""
    reason = 'The cluster "lab" has not been in touch for over three minutes.'
    fake_arena.quote = {
        **QUOTE,
        "complete": False,
        "gpus": [{**QUOTE["gpus"][0], "reason": reason}],
    }

    result = run(
        fake_arena,
        "eval",
        "--suite",
        "release",
        "--version",
        MODEL,
        "--yes",
    )

    assert result.exit_code == 0, result.output
    assert reason in result.output
    assert [path for path, _ in posts(fake_arena)] == [
        f"{SUITE_RUNS}/quote",
        SUITE_RUNS,
    ]


def test_run_on_an_offline_cluster_with_json_keeps_the_reason_out_of_its_json(
    fake_arena: FakeArena,
) -> None:
    """Under ``--json`` the offline-cluster note goes to stderr, so stdout stays valid JSON."""
    reason = 'The cluster "lab" has not been in touch for over three minutes.'
    fake_arena.quote = {
        **QUOTE,
        "complete": False,
        "gpus": [{**QUOTE["gpus"][0], "reason": reason}],
    }

    result = CliRunner().invoke(
        main,
        [
            "--json",
            "agent",
            "eval",
            "--suite",
            "release",
            "--version",
            MODEL,
            "--yes",
            "--agent",
            AGENT,
        ],
        env={"ARENA_API_KEY": "cli-key", "ARENA_BASE_URL": fake_arena.url},
    )

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["id"] == RUN
    assert reason in result.stderr
    assert reason not in result.stdout


def test_run_without_yes_or_a_terminal_quotes_but_creates_nothing_and_names_yes(
    fake_arena: FakeArena,
) -> None:
    """L4."""
    result = run(
        fake_arena,
        "eval",
        "--suite",
        "release",
        "--version",
        MODEL,
    )

    assert result.exit_code != 0
    assert [path for path, _body in posts(fake_arena)] == [f"{SUITE_RUNS}/quote"]
    assert "--yes" in result.output


def test_run_says_each_skipped_eval_and_why_before_asking(
    fake_arena: FakeArena,
) -> None:
    """Each eval the run skips is named, with why, before the question, as in the web app."""
    result = run(
        fake_arena,
        "eval",
        "--suite",
        "release",
        "--version",
        MODEL,
    )

    assert result.exit_code != 0
    assert "faq is skipped: No dataset nowhere." in result.output
    assert result.output.index("faq is skipped") < result.output.index("--yes")


@pytest.mark.parametrize("message", ["not served", "not served."])
def test_run_ends_a_skip_message_with_one_full_stop(
    fake_arena: FakeArena, message: str
) -> None:
    """A skip message ends with one full stop, added when it has none, as in the web app."""
    skipped = {
        **QUOTE["evals"][1],
        "skipped": {"reason": "NotServed", "message": message},
    }
    fake_arena.quote = {**QUOTE, "evals": [QUOTE["evals"][0], skipped]}

    result = run(
        fake_arena,
        "eval",
        "--suite",
        "release",
        "--version",
        MODEL,
        "--yes",
    )

    assert result.exit_code == 0, result.output
    assert "faq is skipped: not served.\n" in result.output


def test_run_with_json_keeps_the_skip_lines_out_of_its_json(
    fake_arena: FakeArena,
) -> None:
    """Under ``--json`` the skip lines go to stderr, so stdout is the created run alone."""
    result = CliRunner().invoke(
        main,
        [
            "--json",
            "agent",
            "eval",
            "--suite",
            "release",
            "--version",
            MODEL,
            "--yes",
            "--agent",
            AGENT,
        ],
        env={"ARENA_API_KEY": "cli-key", "ARENA_BASE_URL": fake_arena.url},
    )

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["id"] == RUN
    assert "faq is skipped: No dataset nowhere." in result.stderr


def test_eval_without_a_suite_quotes_and_creates_with_no_suite(
    fake_arena: FakeArena,
) -> None:
    """Promise 43: Arena runs the agent's default suite."""
    result = run(fake_arena, "eval", "--version", MODEL, "--yes")

    assert result.exit_code == 0, result.output
    body = {"model": MODEL}
    assert posts(fake_arena) == [(f"{SUITE_RUNS}/quote", body), (SUITE_RUNS, body)]


def test_eval_without_a_suite_or_yes_creates_nothing_and_names_yes(
    fake_arena: FakeArena,
) -> None:
    """Promise 43: it asks before the create."""
    result = run(fake_arena, "eval", "--version", MODEL)

    assert result.exit_code != 0
    assert [path for path, _body in posts(fake_arena)] == [f"{SUITE_RUNS}/quote"]
    assert "--yes" in result.output


def test_quote_sends_the_quote_only_and_prints_it(fake_arena: FakeArena) -> None:
    """Promise 44."""
    result = run(
        fake_arena, "eval", "--suite", "release", "--version", MODEL, "--quote"
    )

    assert result.exit_code == 0, result.output
    assert posts(fake_arena) == [
        (f"{SUITE_RUNS}/quote", {"model": MODEL, "suite": "release"})
    ]
    assert "4.65" in result.output


@pytest.mark.parametrize(
    ("args", "request_"),
    [
        (("eval-runs", "list"), ("GET", SUITE_RUNS)),
        (("eval-runs", "show", RUN), ("GET", f"{SUITE_RUNS}/{RUN}")),
        (("eval-runs", "latest"), ("GET", f"{SUITE_RUNS}/latest")),
    ],
    ids=["list", "show", "latest"],
)
def test_eval_runs_sends_the_suite_run_routes(
    fake_arena: FakeArena, args: tuple[str, ...], request_: tuple[str, str]
) -> None:
    """Promise 45."""
    result = run(fake_arena, *args)

    assert result.exit_code == 0, result.output
    assert [(m, p.rstrip("/")) for m, p, _ in fake_arena.requests] == [request_]


@pytest.mark.parametrize(
    "args",
    [
        ("eval-suite-runs", "list"),
        ("eval-suite-runs", "show", RUN),
        ("eval-suite-runs", "latest"),
        ("eval-suite-runs", "stop", RUN),
        ("eval-suite-runs", "quote", "--version", MODEL),
        ("eval-suite-runs", "run", "--version", MODEL, "--yes"),
    ],
    ids=lambda v: " ".join(v[:2]),
)
def test_eval_suite_runs_is_no_such_command(
    fake_arena: FakeArena, args: tuple[str, ...]
) -> None:
    """Promise 45."""
    result = run(fake_arena, *args)

    assert result.exit_code == 2, result.output
    assert "No such command" in result.output
    assert fake_arena.requests == []


def test_stop_posts_the_stop_route(fake_arena: FakeArena) -> None:
    """L4."""
    result = run(fake_arena, "eval-runs", "stop", RUN)

    assert result.exit_code == 0, result.output
    assert fake_arena.requests == [("POST", f"{SUITE_RUNS}/{RUN}/stop", None)]


def test_eval_quotes_and_creates_with_the_harness_and_its_config(
    fake_arena: FakeArena,
) -> None:
    """AF13.4q D11: the suite run's body names ``harness`` and ``harnessConfig``."""
    result = run(
        fake_arena,
        "eval",
        "--suite",
        "release",
        "--version",
        MODEL,
        "--harness",
        "codex@0.177.4",
        "--harness-config",
        "codex:v2",
        "--yes",
    )

    assert result.exit_code == 0, result.output
    body = {
        "model": MODEL,
        "suite": "release",
        "harness": "codex@0.177.4",
        "harnessConfig": "codex:v2",
    }
    assert posts(fake_arena) == [(f"{SUITE_RUNS}/quote", body), (SUITE_RUNS, body)]


def test_eval_quote_prices_the_run_with_the_harness_and_its_config(
    fake_arena: FakeArena,
) -> None:
    """AF13.4q D11."""
    result = run(
        fake_arena,
        "eval",
        "--suite",
        "release",
        "--version",
        MODEL,
        "--harness",
        "codex",
        "--harness-config",
        "codex:v0",
        "--quote",
    )

    assert result.exit_code == 0, result.output
    assert posts(fake_arena) == [
        (
            f"{SUITE_RUNS}/quote",
            {
                "model": MODEL,
                "suite": "release",
                "harness": "codex",
                "harnessConfig": "codex:v0",
            },
        )
    ]


def test_quote_shows_an_estimated_held_out_count_as_about_that_many(
    fake_arena: FakeArena,
) -> None:
    """AF14.410: a held-out count Arena estimated reads "about N", and JSON keeps the flag."""
    args = ("eval", "--suite", "release", "--version", MODEL, "--quote")

    table = run(fake_arena, *args)
    raw = CliRunner().invoke(
        main,
        ["--json", "agent", *args, "--agent", AGENT],
        env={"ARENA_API_KEY": "cli-key", "ARENA_BASE_URL": fake_arena.url},
    )

    assert table.exit_code == 0, table.output
    [row] = [line for line in table.stdout.splitlines() if line.startswith("refunds\t")]
    assert row.split("\t")[1] == "about 10"
    assert json.loads(raw.output)["evals"][0]["heldOutRowsEstimated"] is True


def quoting_judges(judges: list[dict[str, Any] | None]) -> dict[str, Any]:
    """``QUOTE`` with one eval line per judge in ``judges``, as Arena sends it."""
    refunds = QUOTE["evals"][0]
    lines = [
        {**refunds, "name": f"eval-{index}", "judge": judge}
        for index, judge in enumerate(judges)
    ]
    return {**QUOTE, "evals": lines}


JUDGES = [
    {
        "model": "moonshotai/Kimi-K3.1-Pro",
        "inputUsdPerMtok": 2.4,
        "outputUsdPerMtok": 12.0,
    },
    {"model": "gpt-5-mini", "inputUsdPerMtok": 0.0, "outputUsdPerMtok": 0.0},
    None,
]


def columns(lines: list[str], *headings: str) -> list[tuple[str, ...]]:
    """The cells of a compact list's rows under ``headings``."""
    heads, *rows = [line.split("\t") for line in lines]
    return [tuple(row[heads.index(heading)] for heading in headings) for row in rows]


def test_quote_names_each_lines_judge(fake_arena: FakeArena) -> None:
    fake_arena.quote = quoting_judges(JUDGES)

    result = run(fake_arena, "eval", "--version", MODEL, "--quote")

    assert result.exit_code == 0, result.output
    assert columns(result.stdout.splitlines(), "Eval", "Judge") == [
        ("eval-0", "moonshotai/Kimi-K3.1-Pro"),
        ("eval-1", "gpt-5-mini"),
        ("eval-2", ""),
        ("Total", ""),
    ]


def quoted_json(arena: FakeArena) -> list[dict[str, Any]]:
    """The eval lines ``arena --json agent eval --quote`` prints."""
    result = CliRunner().invoke(
        main,
        ["--json", "agent", "eval", "--version", MODEL, "--quote", "--agent", AGENT],
        env={"ARENA_API_KEY": "cli-key", "ARENA_BASE_URL": arena.url},
    )

    assert result.exit_code == 0, result.output
    return json.loads(result.stdout)["evals"]


def test_json_quote_has_each_lines_judge_and_its_prices(fake_arena: FakeArena) -> None:
    fake_arena.quote = quoting_judges(JUDGES)

    assert [line["judge"] for line in quoted_json(fake_arena)] == JUDGES


def test_eval_with_an_arena_that_sends_no_prompt_or_judge_per_line_still_starts(
    fake_arena: FakeArena,
) -> None:
    newer = ("prompt", "takesPrompt", "sourceKind", "judge")
    fake_arena.quote = {
        **QUOTE,
        "evals": [
            {name: value for name, value in line.items() if name not in newer}
            for line in QUOTE["evals"]
        ],
    }

    result = run(fake_arena, "eval", "--version", MODEL, "--yes")

    assert result.exit_code == 0, result.output
    assert f"Started eval run {RUN} (~$4.65)." in result.stdout.splitlines()


def test_eval_runs_list_with_no_flags_prints_the_runs(fake_arena: FakeArena) -> None:
    """L2: with no --page-size or --cursor the list still asks for a page, not Arena's bare array."""
    result = run(fake_arena, "eval-runs", "list")

    assert result.exit_code == 0, result.output
    assert RUN in result.output


# AF7.24: ``eval-runs latest`` when no run has a result.


def suite_run(run_id: str, state: str, **fields: Any) -> dict[str, Any]:
    """An eval run ``run_id`` in ``state``."""
    return {**SUITE_RUN, "id": run_id, "state": state, **fields}


def test_latest_with_no_result_names_the_newest_run_still_going(
    unscored_arena: FakeArena,
) -> None:
    unscored_arena.unscored = [
        suite_run("FAILED", "failed"),
        suite_run(RUN, "running"),
        suite_run("OLDER", "running"),
    ]

    result = run(unscored_arena, "eval-runs", "latest")

    assert result.exit_code == 0, result.output
    assert result.stdout == (
        "No eval run has finished with a result yet. "
        f"In progress: {RUN} (release:v1). "
        f"Inspect with 'arena agent eval-runs show {RUN}'.\n"
    )


@pytest.mark.parametrize("state", ["failed", "stopped"])
def test_latest_with_only_ended_runs_says_there_is_no_result(
    unscored_arena: FakeArena, state: str
) -> None:
    unscored_arena.unscored = [suite_run(RUN, state)]

    result = run(unscored_arena, "eval-runs", "latest")

    assert result.exit_code == 0, result.output
    assert result.stdout == "No eval run has finished with a result yet.\n"


def test_latest_with_no_runs_says_so(unscored_arena: FakeArena) -> None:
    result = run(unscored_arena, "eval-runs", "latest")

    assert result.exit_code == 0, result.output
    assert result.stdout == "No eval runs yet.\n"


def test_latest_with_a_version_ignores_runs_of_other_versions(
    unscored_arena: FakeArena,
) -> None:
    unscored_arena.unscored = [suite_run(RUN, "running")]
    other = "01JF8Z5R2M3N4P5Q6R7S8T9V0N"

    result = run(unscored_arena, "eval-runs", "latest", "--version", other)

    assert result.exit_code == 0, result.output
    assert result.stdout == f"No eval runs for model version {other} yet.\n"


def test_latest_with_a_version_names_its_comparison_run_still_going(
    unscored_arena: FakeArena,
) -> None:
    """Arena's latest counts comparison runs once a version is named."""
    unscored_arena.unscored = [
        suite_run(RUN, "running", forComparisonOf="01JF8Z5R2M3N4P5Q6R7S8T9V1B")
    ]

    result = run(unscored_arena, "eval-runs", "latest", "--version", MODEL)

    assert result.exit_code == 0, result.output
    assert result.stdout == (
        f"No eval run for model version {MODEL} has finished with a result yet. "
        f"In progress: {RUN} (release:v1). "
        f"Inspect with 'arena agent eval-runs show {RUN}'.\n"
    )


def test_latest_with_no_result_prints_null_under_json(
    unscored_arena: FakeArena,
) -> None:
    unscored_arena.unscored = [suite_run(RUN, "running")]

    result = CliRunner().invoke(
        main,
        ["--json", "agent", "eval-runs", "latest", "--agent", AGENT],
        env={"ARENA_API_KEY": "cli-key", "ARENA_BASE_URL": unscored_arena.url},
    )

    assert result.exit_code == 0, result.output
    assert result.stdout == "null\n"


# docs/design/cli-terminology.md §2 and §3: --compute and --quote.


def test_quote_with_yes_creates_no_suite_run(fake_arena: FakeArena) -> None:
    """cli-terminology §3 and Errors: ``--quote`` never creates a suite run, also with ``--yes``."""
    result = run(
        fake_arena,
        "eval",
        "--suite",
        "release",
        "--version",
        MODEL,
        "--quote",
        "--yes",
    )

    assert result.exit_code == 0, result.output
    assert [path for path, _body in posts(fake_arena)] == [f"{SUITE_RUNS}/quote"]


@pytest.mark.parametrize(
    "flags", [("--target", "lab"), ("--dry-run",)], ids=["target", "dry-run"]
)
def test_eval_old_flags_are_no_such_option(
    fake_arena: FakeArena, flags: tuple[str, ...]
) -> None:
    """cli-terminology Errors: an old CLI name fails as click's unknown option, exit 2."""
    result = run(
        fake_arena, "eval", "--suite", "release", "--version", MODEL, *flags, "--yes"
    )

    assert result.exit_code == 2, result.output
    assert "No such option" in result.output
    assert posts(fake_arena) == []


# AF7.22 promises 12 and 22, and "CLI and SDK": the system prompt an eval sends.


@pytest.mark.parametrize(
    ("given", "sent"),
    [("support:v4", "support:v4"), ("none", None), ("none:v2", "none:v2")],
    ids=["a version", "none", "a prompt named none"],
)
def test_eval_quotes_and_creates_with_the_prompt(
    fake_arena: FakeArena, given: str, sent: str | None
) -> None:
    """``--prompt none`` sends null; ``none:v2`` reaches a prompt really named none."""
    result = run(fake_arena, "eval", "--version", MODEL, "--prompt", given, "--yes")

    assert result.exit_code == 0, result.output
    body = {"model": MODEL, "prompt": sent}
    assert posts(fake_arena) == [(f"{SUITE_RUNS}/quote", body), (SUITE_RUNS, body)]


@pytest.mark.parametrize("yes", [(), ("--yes",)], ids=["asking", "with --yes"])
def test_eval_prints_the_system_prompt_each_eval_sends(
    fake_arena: FakeArena, yes: tuple[str, ...]
) -> None:
    """Promise 22: printed before it asks, and with ``--yes`` too."""
    result = run(fake_arena, "eval", "--version", MODEL, *yes)

    line = "refunds: system prompt support:v4"
    assert line in result.stderr.splitlines()
    assert "system prompt" not in result.stdout
    if not yes:
        assert result.output.index(line) < result.output.index("--yes")


@pytest.mark.parametrize("live", [False, True], ids=["candidate", "live side"])
@pytest.mark.parametrize(
    ("kind", "takes", "prompt", "said"),
    [
        ("promptAndAnswer", True, "support:v3", "system prompt support:v3"),
        ("promptAndAnswer", True, None, "no system prompt"),
        ("environment", False, None, "system prompt not used (environment)"),
        ("traces", True, "support:v3", "system prompt support:v3"),
        ("traces", True, None, "no system prompt"),
        ("traces", False, None, "rows sent as recorded (traces)"),
        ("traces", None, None, "rows sent as recorded (traces)"),
    ],
    ids=[
        "a prompt",
        "no prompt",
        "environment",
        "traces, a prompt",
        "traces, no prompt",
        "traces as recorded",
        "traces from an older Arena",
    ],
)
def test_eval_says_what_each_kind_of_eval_sends_and_marks_the_live_side(
    fake_arena: FakeArena,
    kind: str,
    takes: bool | None,
    prompt: str | None,
    said: str,
    live: bool,
) -> None:
    """Promise 22, and S16 of docs/design/prompt-aware-evals.md: one line per eval, worded from its kind and whether it takes a prompt; the live side's ends with ``(live)``.

    An older Arena sends no ``takesPrompt``, ``None`` here.
    """
    checkout = {
        **QUOTE["evals"][0],
        "name": "checkout",
        "forComparison": live,
        "sourceKind": kind,
        "prompt": prompt,
        "takesPrompt": takes,
    }
    if takes is None:
        del checkout["takesPrompt"]
    fake_arena.quote = {**QUOTE, "evals": [QUOTE["evals"][0], checkout]}

    result = run(fake_arena, "eval", "--version", MODEL, "--yes")

    lines = [line for line in result.stderr.splitlines() if line.startswith("checkout")]
    assert lines == [f"checkout: {said} (live)" if live else f"checkout: {said}"]


def test_eval_prints_only_the_skip_line_of_a_skipped_eval(
    fake_arena: FakeArena,
) -> None:
    """Promise 22."""
    result = run(fake_arena, "eval", "--version", MODEL, "--yes")

    lines = result.stderr.splitlines()
    assert "refunds: system prompt support:v4" in lines
    assert [line for line in lines if line.startswith("faq")] == [
        "faq is skipped: No dataset nowhere."
    ]


def test_quote_names_each_lines_system_prompt(fake_arena: FakeArena) -> None:
    """Promise 22."""
    result = run(fake_arena, "eval", "--version", MODEL, "--quote")

    assert result.exit_code == 0, result.output
    assert columns(result.stdout.splitlines(), "Eval", "System prompt") == [
        ("refunds", "support:v4"),
        ("faq", ""),
        ("Total", ""),
    ]


def test_json_quote_has_the_prompt_fields_of_each_line(fake_arena: FakeArena) -> None:
    """Promise 22."""
    lines = quoted_json(fake_arena)

    names = ("prompt", "takesPrompt", "sourceKind")
    assert [tuple(line[name] for name in names) for line in lines] == [
        ("support:v4", True, "promptAndAnswer"),
        (None, False, None),
    ]


def test_eval_with_json_prints_the_system_prompts_on_stderr(
    fake_arena: FakeArena,
) -> None:
    """Promise 22: stdout stays the created run alone."""
    result = CliRunner().invoke(
        main,
        ["--json", "agent", "eval", "--version", MODEL, "--yes", "--agent", AGENT],
        env={"ARENA_API_KEY": "cli-key", "ARENA_BASE_URL": fake_arena.url},
    )

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["id"] == RUN
    assert "refunds: system prompt support:v4" in result.stderr


# AF7.25, "What the user sees": ``--base-model`` scores a catalog model by Hub id.

BASE_MODEL = "Qwen/Qwen3.5-4B"
NO_FIT = "No GPU class your organization can use fits Qwen/Qwen3.5-4B."


def test_eval_with_a_base_model_quotes_and_creates_with_its_hub_id(
    fake_arena: FakeArena,
) -> None:
    """The Hub id goes to Arena as given: no version is looked up first."""
    result = run(
        fake_arena, "eval", "--base-model", BASE_MODEL, "--suite", "gsm8k", "--yes"
    )

    assert result.exit_code == 0, result.output
    body = {"baseModel": BASE_MODEL, "suite": "gsm8k"}
    assert fake_arena.requests == [
        ("POST", f"{SUITE_RUNS}/quote", body),
        ("POST", SUITE_RUNS, body),
    ]


def test_eval_quote_with_a_base_model_only_quotes(fake_arena: FakeArena) -> None:
    """``--quote`` prints the quote and saves nothing."""
    result = run(fake_arena, "eval", "--base-model", BASE_MODEL, "--quote")

    assert result.exit_code == 0, result.output
    assert posts(fake_arena) == [(f"{SUITE_RUNS}/quote", {"baseModel": BASE_MODEL})]
    assert columns(result.stdout.splitlines(), "Eval", "Estimate")[-1] == (
        "Total",
        "$4.65",
    )


@pytest.mark.parametrize(
    ("models", "message"),
    [
        ((), "Specify --version or --base-model."),
        (
            ("--version", MODEL, "--base-model", BASE_MODEL),
            "Specify --version or --base-model, not both.",
        ),
    ],
    ids=["neither", "both"],
)
def test_eval_without_exactly_one_of_version_and_base_model_sends_nothing(
    fake_arena: FakeArena, models: tuple[str, ...], message: str
) -> None:
    """``--version`` is not required, but one of the two is."""
    result = run(fake_arena, "eval", *models, "--suite", "gsm8k", "--yes")

    assert result.exit_code == 2, result.output
    assert unwrapped(result).endswith(f" Error: {message}")
    assert fake_arena.requests == []


def test_eval_with_a_base_model_asks_and_says_where_the_score_is_saved(
    fake_arena: FakeArena,
) -> None:
    """The question names the version the score is saved under."""
    result = run(fake_arena, "eval", "--base-model", BASE_MODEL, "--suite", "gsm8k")

    assert (
        f"Run gsm8k on {BASE_MODEL}: ~$4.65. New evals are billed. The score is saved "
        f"under this agent's base version of {BASE_MODEL}. Start this run?"
    ) in unwrapped(result)


def test_eval_with_a_version_asks_without_naming_gpus_or_where_the_score_is_saved(
    fake_arena: FakeArena,
) -> None:
    """A managed model uses no GPUs, so the question names none."""
    result = run(fake_arena, "eval", "--version", MODEL, "--suite", "gsm8k")

    assert (
        f"Run gsm8k on {MODEL}: ~$4.65. New evals are billed. Start this run?"
    ) in unwrapped(result)


@pytest.mark.parametrize(
    "unpriced",
    [
        {"gpus": [{**QUOTE["gpus"][0], "hourlyUsd": None, "reason": NO_FIT}]},
        {"gpus": [], "cpuNode": {"shape": None, "hourlyUsd": None, "reason": NO_FIT}},
    ],
    ids=["gpu", "cpu node"],
)
def test_eval_that_cannot_be_priced_prints_arenas_reason(
    fake_arena: FakeArena, unpriced: dict[str, Any]
) -> None:
    """The reason a line has no price reaches the user, and nothing starts."""
    line = {**QUOTE["evals"][0], "estimateUsd": None}
    fake_arena.quote = {**QUOTE, **unpriced, "evals": [line], "complete": False}

    result = run(fake_arena, "eval", "--version", MODEL, "--yes")

    assert result.exit_code != 0
    said = f"Arena cannot price this run, so it cannot start: {NO_FIT}"
    assert said in unwrapped(result)
    assert [path for path, _ in posts(fake_arena)] == [f"{SUITE_RUNS}/quote"]


def test_eval_with_uncounted_rows_does_not_blame_a_priced_lines_reason(
    fake_arena: FakeArena,
) -> None:
    """A priced line's reason is the offline cluster's note, not why an eval has no price."""
    offline = "The cluster is offline."
    fake_arena.quote = {
        **QUOTE,
        "complete": False,
        "gpus": [{**QUOTE["gpus"][0], "reason": offline}],
        "evals": [{**QUOTE["evals"][0], "estimateUsd": None}],
    }

    result = run(fake_arena, "eval", "--version", MODEL, "--yes")

    assert result.exit_code != 0
    assert NO_REASON_GIVEN in unwrapped(result)
    assert f"it cannot start: {offline}" not in unwrapped(result)
    assert [path for path, _ in posts(fake_arena)] == [f"{SUITE_RUNS}/quote"]


def test_eval_prints_a_reason_two_unpriced_versions_share_once(
    fake_arena: FakeArena,
) -> None:
    """Two versions scored in one job have no price for the same reason."""
    ours = {**QUOTE["gpus"][0], "hourlyUsd": None, "reason": NO_FIT}
    live = {**ours, "modelVersionId": "01JF8Z5R2M3N4P5Q6R7S8T9V0N"}
    line = {**QUOTE["evals"][0], "estimateUsd": None}
    fake_arena.quote = {
        **QUOTE,
        "complete": False,
        "gpus": [ours, live],
        "evals": [
            line,
            {**line, "modelVersionId": live["modelVersionId"], "forComparison": True},
        ],
    }

    result = run(fake_arena, "eval", "--version", MODEL, "--yes")

    assert result.exit_code != 0
    assert unwrapped(result).count(NO_FIT) == 1


def test_eval_help_says_what_base_model_scores(fake_arena: FakeArena) -> None:
    """Its own help text: deploy's ``--base-model`` says "Serve"."""
    result = run(fake_arena, "eval", "--help")

    assert (
        "Score a catalog model instead, before any training, specified by Hugging Face "
        "ID (e.g., Qwen/Qwen3.5-4B)."
    ) in unwrapped(result)
