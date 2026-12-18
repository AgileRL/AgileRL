# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""``arena agent metrics`` and ``arena agent managed-usage`` show the routes' replies: the agent's metrics, spend and managed usage."""

from __future__ import annotations

import json

import httpx
import pytest
from click.testing import CliRunner, Result

from agilerl import cli_common
from agilerl.cli import main
from agilerl.client import ArenaClient

AGENT = "01M9GAHVHDQZVN1M3XCMH0259N"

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
        "errors": 0,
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
    "totals": bucket("2026-12-01T00:00:00Z", 6, 312.5, 741.0),
    "buckets": [
        bucket("2026-12-01T00:00:00Z", 6, 312.5, 741.0),
        bucket("2026-12-01T01:00:00Z", 0, None, None),
    ],
    "deployments": [{"deploymentId": "01M9GAHVHDQZVN1M3XCMH0259P", "reporting": True}],
    "spend": {"todayUsd": 1.25, "thisMonthUsd": 40.5},
}


def run(
    args: list[str], monkeypatch: pytest.MonkeyPatch, reply: dict = MANAGED_USAGE
) -> tuple[Result, list[httpx.Request]]:
    """Run ``ARGS`` against a fake Arena that answers every request with ``reply``."""
    sent: list[httpx.Request] = []

    def answer(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(200, json=reply)

    def client(**_: object) -> ArenaClient:
        built = ArenaClient(api_key="cli-key", base_url="https://arena.test")
        built.http = httpx.Client(
            base_url="https://arena.test/api", transport=httpx.MockTransport(answer)
        )
        return built

    monkeypatch.setattr(cli_common, "ArenaClient", client)
    return CliRunner().invoke(main, args), sent


def test_managed_usage_sends_the_window_and_shows_the_reply(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result, sent = run(
        ["--json", "agent", "managed-usage", "--agent", AGENT, "--window", "30d"],
        monkeypatch,
    )

    assert result.exit_code == 0, result.output
    assert json.loads(result.output) == MANAGED_USAGE
    assert [(r.method, r.url.path) for r in sent] == [
        ("GET", f"/api/agents/{AGENT}/managed-usage")
    ]
    assert dict(sent[0].url.params) == {"window": "30d"}


def test_managed_usage_leaves_the_default_window_to_the_api(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result, sent = run(["agent", "managed-usage", "--agent", AGENT], monkeypatch)

    assert result.exit_code == 0, result.output
    assert dict(sent[0].url.params) == {}


def test_managed_usage_refuses_an_unknown_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result, sent = run(
        ["agent", "managed-usage", "--agent", AGENT, "--window", "1y"], monkeypatch
    )

    assert result.exit_code != 0
    assert sent == []


def test_metrics_sends_the_window_and_deployment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result, sent = run(
        [
            "agent",
            "metrics",
            "--agent",
            AGENT,
            "--from",
            "2026-12-01T00:00:00Z",
            "--to",
            "2026-12-02T00:00:00Z",
            "--deployment",
            "01M9GAHVHDQZVN1M3XCMH0259P",
        ],
        monkeypatch,
        METRICS,
    )

    assert result.exit_code == 0, result.output
    assert [(r.method, r.url.path) for r in sent] == [
        ("GET", f"/api/agents/{AGENT}/metrics")
    ]
    assert dict(sent[0].url.params) == {
        "from": "2026-12-01T00:00:00Z",
        "to": "2026-12-02T00:00:00Z",
        "deploymentId": "01M9GAHVHDQZVN1M3XCMH0259P",
    }


def test_metrics_shows_time_to_first_token_in_place_of_total_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result, _ = run(["agent", "metrics", "--agent", AGENT], monkeypatch, METRICS)

    assert result.exit_code == 0, result.output
    assert "p50TtftMs" in result.output
    assert "312.5" in result.output
    assert "741.0" in result.output
    assert "Latency" not in result.output
    assert "9100" not in result.output
    assert "spendThisMonthUsd" in result.output


def test_metrics_shows_a_dash_where_nothing_measured_time_to_first_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result, _ = run(["agent", "metrics", "--agent", AGENT], monkeypatch, METRICS)

    assert result.exit_code == 0, result.output
    unmeasured_hour = next(
        line for line in result.output.splitlines() if "2026-12-01T01:00:00Z" in line
    )
    assert unmeasured_hour.count("—") == 2


def test_metrics_under_json_prints_the_reply_as_it_came(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result, _ = run(
        ["--json", "agent", "metrics", "--agent", AGENT], monkeypatch, METRICS
    )

    assert result.exit_code == 0, result.output
    assert json.loads(result.output) == METRICS
