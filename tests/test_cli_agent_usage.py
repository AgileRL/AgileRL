# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""``arena agent metrics`` and ``arena agent managed-usage`` show the routes' replies: the agent's metrics, spend and managed usage."""

from __future__ import annotations

import json
from collections.abc import Iterator

import pytest

from tests.test_cli_command_cleanup import ROOT, FakeArena, serve

MANAGED_USAGE = {
    "window": "30d",
    "from": "2026-11-11T12:00:00Z",
    "to": "2026-12-11T12:00:00Z",
    "calls": 3,
    "inputTokens": 1_001_005,
    "outputTokens": 2_005,
    "spendUsd": 1.005,
}


def bucket(
    start: str, requests: int, p50_ttft_ms: float | None, p95_ttft_ms: float | None
) -> dict:
    """A ``MetricsBucketView`` whose total time is far from its time to first token."""
    return {
        "start": start,
        "requests": requests,
        "errors": 2 if requests else 0,
        "p50LatencyMs": 9_100.0 if requests else None,
        "p95LatencyMs": 9_900.0 if requests else None,
        "p50TtftMs": p50_ttft_ms,
        "p95TtftMs": p95_ttft_ms,
        "inputTokens": 40 * requests,
        "outputTokens": 25 * requests,
        "responseTokens": 25.0 if requests else None,
    }


METRICS = {
    "from": "2026-12-01T00:00:00Z",
    "to": "2026-12-01T02:00:00Z",
    "bucketSeconds": 3600,
    "totals": bucket("2026-12-01T00:00:00Z", 1200, 312.0, 741.0),
    "buckets": [
        bucket("2026-12-01T00:00:00Z", 1200, 312.0, 741.0),
        bucket("2026-12-01T01:00:00Z", 0, None, None),
    ],
    "deployments": [{"deploymentId": "01M9GAHVHDQZVN1M3XCMH0259P", "reporting": True}],
    "spend": {"todayUsd": 1.25, "thisMonthUsd": 40.5},
}


BUCKET_HEADER = (
    "Start\tRequests\tErrors\tTTFT p50 ms\tTTFT p95 ms"
    "\tTokens in\tTokens out\tMean response tokens"
)


@pytest.fixture
def arena() -> Iterator[FakeArena]:
    fake = FakeArena()
    fake.routes |= {
        ("GET", f"{ROOT}/managed-usage"): MANAGED_USAGE,
        ("GET", f"{ROOT}/metrics"): METRICS,
    }
    yield from serve(fake)


def metrics(arena: FakeArena, **changes: object) -> list[str]:
    """The lines ``agent metrics`` prints on stdout, blank ones left out, once Arena's reply has ``changes``."""
    arena.routes[("GET", f"{ROOT}/metrics")] = {**METRICS, **changes}
    result = arena.agent("metrics")
    assert result.exit_code == 0, result.output
    return [line for line in result.stdout.splitlines() if line]


def test_managed_usage_sends_the_window_and_shows_the_reply(arena: FakeArena) -> None:
    result = arena.agent("managed-usage", "--window", "30d", json_output=True)

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == MANAGED_USAGE
    assert arena.paths() == [("GET", f"{ROOT}/managed-usage")]
    assert arena.gets(f"{ROOT}/managed-usage") == [{"window": "30d"}]


def test_managed_usage_leaves_the_default_window_to_the_api(arena: FakeArena) -> None:
    result = arena.agent("managed-usage")

    assert result.exit_code == 0, result.output
    assert arena.gets(f"{ROOT}/managed-usage") == [{}]


def test_managed_usage_refuses_an_unknown_window(arena: FakeArena) -> None:
    result = arena.agent("managed-usage", "--window", "1y")

    assert result.exit_code != 0
    assert arena.calls == []


def test_managed_usage_prints_the_window_calls_tokens_and_spend(
    arena: FakeArena,
) -> None:
    arena.routes[("GET", f"{ROOT}/managed-usage")] = {**MANAGED_USAGE, "spendUsd": 1.5}

    result = arena.agent("managed-usage")

    assert result.exit_code == 0, result.output
    assert result.stdout.splitlines() == [
        "window: 2026-11-11 12:00 to 2026-12-11 12:00",
        "calls: 3",
        "tokens in: 1,001,005",
        "tokens out: 2,005",
        "spend: $1.50",
    ]


def test_metrics_sends_the_window_and_deployment(arena: FakeArena) -> None:
    result = arena.agent(
        *("metrics", "--from", "2026-12-01T00:00:00Z", "--to", "2026-12-02T00:00:00Z"),
        *("--deployment", "01M9GAHVHDQZVN1M3XCMH0259P"),
    )

    assert result.exit_code == 0, result.output
    assert arena.paths() == [("GET", f"{ROOT}/metrics")]
    assert arena.gets(f"{ROOT}/metrics") == [
        {
            "from": "2026-12-01T00:00:00Z",
            "to": "2026-12-02T00:00:00Z",
            "deploymentId": "01M9GAHVHDQZVN1M3XCMH0259P",
        }
    ]


def test_metrics_print_the_window_then_the_buckets_with_a_request(
    arena: FakeArena,
) -> None:
    assert metrics(arena) == [
        "window: 2026-12-01 00:00 to 2026-12-01 02:00",
        "requests: 1,200",
        "errors: 2",
        "time to first token: p50 312 ms, p95 741 ms",
        "tokens in: 48,000",
        "tokens out: 30,000",
        "mean response tokens: 25",
        "spend today (serving, training, evals): $1.25",
        "spend this month (serving, training, evals): $40.50",
        BUCKET_HEADER,
        "2026-12-01 00:00\t1,200\t2\t312\t741\t48,000\t30,000\t25",
    ]


def test_metrics_without_a_request_print_no_list(arena: FakeArena) -> None:
    quiet = METRICS["buckets"][1]

    lines = metrics(arena, totals=quiet, buckets=[quiet])

    assert lines[0] == "window: 2026-12-01 00:00 to 2026-12-01 02:00"
    assert "spend this month (serving, training, evals): $40.50" in lines
    assert not [line for line in lines if "\t" in line or line == "No results."]


def test_metrics_leave_out_a_time_to_first_token_nothing_measured(
    arena: FakeArena,
) -> None:
    unmeasured = {**METRICS["totals"], "p50TtftMs": None, "p95TtftMs": None}

    lines = metrics(arena, totals=unmeasured, buckets=[unmeasured])

    assert not [line for line in lines if line.startswith("time to first token")]
    assert lines[-1] == "2026-12-01 00:00\t1,200\t2\t\t\t48,000\t30,000\t25"


def test_metrics_round_times_to_whole_milliseconds(arena: FakeArena) -> None:
    measured = {**METRICS["totals"], "p50TtftMs": 312.4, "p95TtftMs": 741.6}

    lines = metrics(arena, totals=measured, buckets=[measured])

    assert "time to first token: p50 312 ms, p95 742 ms" in lines
    assert lines[-1].split("\t")[3:5] == ["312", "742"]


def test_metrics_name_the_deployments_that_do_not_report(arena: FakeArena) -> None:
    ids = ["01M9GAHVHDQZVN1M3XCMH0259Q", "01M9GAHVHDQZVN1M3XCMH0259R"]
    silent = [{"deploymentId": each, "reporting": False} for each in ids]

    lines = metrics(arena, deployments=[*METRICS["deployments"], *silent])

    assert f"not reporting: {ids[0]}, {ids[1]}" in lines


def test_metrics_under_json_prints_the_reply_as_it_came(arena: FakeArena) -> None:
    result = arena.agent("metrics", json_output=True)

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == METRICS
