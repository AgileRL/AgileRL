# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""``agent datasets usage`` and ``stats``: what uses a dataset and what its columns hold, as the API answers."""

from __future__ import annotations

import json

import httpx
import pytest
from click.testing import CliRunner, Result

from agilerl import cli_common
from agilerl.cli import main
from agilerl.client import ArenaClient

AGENT = "01JA0000000000000000000001"
DATASET = "01JD0000000000000000000001"
DATASETS = f"/api/agents/{AGENT}/datasets"
USAGE = {
    "runs": [
        {
            "id": "01JR0000000000000000000001",
            "agentId": AGENT,
            "name": "live run",
            "phase": "Running",
            "ended": False,
            "datasetVersion": 2,
            "createdAt": "2026-12-11T10:00:00Z",
        }
    ],
    "evals": [
        {
            "id": "01JE0000000000000000000001",
            "agentId": AGENT,
            "phase": "Succeeded",
            "ended": True,
            "trainingRunId": "01JR0000000000000000000001",
            "datasetVersion": 2,
            "createdAt": "2026-12-11T11:00:00Z",
        }
    ],
    "versions": [{"version": 2, "runCount": 1, "evalCount": 1}],
}
STATS = {
    "rowCount": 12,
    "columns": [
        {
            "name": "topic",
            "role": None,
            "valueCount": 11,
            "nullCount": 1,
            "minChars": 4,
            "maxChars": 5,
            "meanChars": 4.5,
            "topValues": [{"value": "maths", "rows": 6}, {"value": "code", "rows": 5}],
        }
    ],
    "columnsCapped": False,
    "modelVersions": None,
}


def fake_arena(request: httpx.Request) -> httpx.Response:
    """Lists one dataset named ``calls`` and answers its view and usage."""
    responses = {
        DATASETS: [{"id": DATASET, "name": "calls"}],
        f"{DATASETS}/{DATASET}": {"id": DATASET, "columnStats": STATS},
        f"{DATASETS}/{DATASET}/usage": USAGE,
    }
    assert request.method == "GET"
    return httpx.Response(200, json=responses[request.url.path])


def run(
    args: list[str], monkeypatch: pytest.MonkeyPatch, *, as_json: bool = False
) -> Result:
    """Run ``agent datasets ARGS`` against the fake Arena, with ``--json`` when *as_json*."""

    def client(**_: object) -> ArenaClient:
        built = ArenaClient(api_key="cli-key", base_url="https://arena.test")
        built.http = httpx.Client(
            base_url="https://arena.test/api", transport=httpx.MockTransport(fake_arena)
        )
        return built

    monkeypatch.setattr(cli_common, "ArenaClient", client)
    flags = ["--json"] if as_json else []
    return CliRunner().invoke(
        main, [*flags, "agent", "datasets", *args, "--agent", AGENT]
    )


def test_usage_with_json_is_the_apis_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    result = run(["usage", "calls"], monkeypatch, as_json=True)

    assert result.exit_code == 0, result.output
    assert json.loads(result.output) == USAGE


def test_usage_lists_runs_then_evaluations(monkeypatch: pytest.MonkeyPatch) -> None:
    result = run(["usage", "calls"], monkeypatch)

    assert result.exit_code == 0, result.output
    assert "live run" in result.output
    assert result.output.index("run") < result.output.index("eval")


def test_stats_with_json_is_the_views_column_stats(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result = run(["stats", "calls"], monkeypatch, as_json=True)

    assert result.exit_code == 0, result.output
    assert json.loads(result.output) == STATS


def test_stats_shows_each_columns_common_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result = run(["stats", "calls"], monkeypatch)

    assert result.exit_code == 0, result.output
    assert "maths (6), code (5)" in result.output
