# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""``arena agent summary`` shows ``GET /api/agents/summary``: each agent's calls today, as the UI does."""

from __future__ import annotations

import json

import httpx
import pytest
from click.testing import CliRunner, Result

from agilerl import cli_common
from agilerl.cli import main
from agilerl.client import ArenaClient

MANAGED = "01M9GAHVHDQZVN1M3XCMH0259N"
BYOC = "01M9GAHVHDQZVN1M3XCMH0259P"


def row(agent_id: str, name: str, calls: list[int] | None) -> dict:
    """A summary row of a serving agent with *calls* over the last 7 days."""
    return {
        "id": agent_id,
        "name": name,
        "slug": name,
        "urlHost": name,
        "status": "serving",
        "deployment": None,
        "model": None,
        "callsToday": None if calls is None else calls[-1],
        "spendThisMonthUsd": 0.56,
        "trainingRunsInProgress": 0,
        "evalsInProgress": 0,
        "callsLast7Days": calls,
        "lastActiveAt": "2026-12-10T15:53:33Z",
        "runsOn": None,
        "attention": [],
        "deployProgress": None,
    }


SUMMARY = {
    "tiles": {
        "agents": {
            "serving": 2,
            "deploying": 0,
            "failed": 0,
            "suspended": 0,
            "stopped": 0,
            "draft": 1,
            "total": 3,
            "training": 1,
        },
        "callsToday": 8,
        "spendThisMonthUsd": 0.56,
        "credits": {
            "balanceUsd": 12.5,
            "creditState": "ok",
            "invoiced": False,
            "runwayDays": None,
        },
    },
    "attention": {
        "items": [
            {
                "agentId": BYOC,
                "agentName": "tpm-draft",
                "kind": "draftWithoutModel",
                "resourceId": None,
                "since": "2026-12-10T15:00:00Z",
            }
        ],
        "hasMore": False,
    },
    "agents": {
        "items": [
            row(MANAGED, "tpm-managed", [0, 0, 0, 0, 0, 0, 8]),
            row(BYOC, "tpm-byoc", None),
        ],
        "nextCursor": "next-page",
        "hasMore": True,
        "total": 3,
    },
}


def run(
    args: list[str], monkeypatch: pytest.MonkeyPatch
) -> tuple[Result, list[httpx.Request]]:
    """Run ``ARGS`` against a fake Arena that answers every request with ``SUMMARY``."""
    sent: list[httpx.Request] = []

    def answer(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(200, json=SUMMARY)

    def client(**_: object) -> ArenaClient:
        built = ArenaClient(api_key="cli-key", base_url="https://arena.test")
        built.http = httpx.Client(
            base_url="https://arena.test/api", transport=httpx.MockTransport(answer)
        )
        return built

    monkeypatch.setattr(cli_common, "ArenaClient", client)
    return CliRunner().invoke(main, args), sent


def test_json_is_the_routes_reply(monkeypatch: pytest.MonkeyPatch) -> None:
    result, sent = run(["--json", "agent", "summary"], monkeypatch)

    assert result.exit_code == 0, result.output
    assert json.loads(result.output) == SUMMARY
    assert [(r.method, r.url.path) for r in sent] == [("GET", "/api/agents/summary")]


def test_the_page_and_sort_are_sent(monkeypatch: pytest.MonkeyPatch) -> None:
    result, sent = run(
        [
            "agent",
            "summary",
            "--sort",
            "lastActiveAt",
            "--page-size",
            "5",
            "--cursor",
            "c1",
        ],
        monkeypatch,
    )

    assert result.exit_code == 0, result.output
    assert dict(sent[0].url.params) == {
        "sort": "lastActiveAt",
        "pageSize": "5",
        "cursor": "c1",
    }


def test_the_tiles_show_calls_today_and_the_agents_by_status(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result, _ = run(["agent", "summary"], monkeypatch)

    assert result.exit_code == 0, result.output
    tile = next(line for line in result.output.splitlines() if "callsToday" in line)
    assert "8" in tile
    assert "3 (2 serving, 1 draft)" in result.output
    training = next(line for line in result.output.splitlines() if "training" in line)
    assert "1" in training
    assert "no credit spend in the last 7 days" in result.output


def test_each_row_shows_its_calls_and_uncounted_calls_as_such(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result, _ = run(["agent", "summary"], monkeypatch)

    assert result.exit_code == 0, result.output
    lines = result.output.splitlines()
    managed = next(line for line in lines if "tpm-managed" in line)
    assert "[0, 0, 0, 0, 0, 0, 8]" in managed
    byoc = next(line for line in lines if "tpm-byoc" in line)
    assert "not counted yet" in byoc


def test_the_next_cursor_and_attention_follow_the_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result, _ = run(["agent", "summary"], monkeypatch)

    assert result.exit_code == 0, result.output
    assert "More: --cursor next-page" in result.output
    assert "Needs attention:" in result.output
    assert "draftWithoutModel" in result.output


def test_a_serving_agent_callers_cannot_reach_says_so(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    unreachable = row(BYOC, "tpm-byoc", None)
    unreachable["deployment"] = {
        "phase": "Serving",
        "reachable": False,
        "unreachableReason": "The cluster's edge has no public address.",
    }
    monkeypatch.setitem(
        SUMMARY, "agents", {**SUMMARY["agents"], "items": [unreachable]}
    )

    result, _ = run(["agent", "summary"], monkeypatch)

    assert result.exit_code == 0, result.output
    byoc = next(line for line in result.output.splitlines() if "tpm-byoc" in line)
    assert "serving, not reachable" in byoc


def test_an_invoiced_organization_s_credits_say_usage_is_invoiced(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    invoiced = {**SUMMARY["tiles"]["credits"], "invoiced": True}
    monkeypatch.setitem(SUMMARY, "tiles", {**SUMMARY["tiles"], "credits": invoiced})

    result, _ = run(["agent", "summary"], monkeypatch)

    assert result.exit_code == 0, result.output
    assert "usage is invoiced, not paid from credits" in result.output
    assert "no credit spend" not in result.output


def test_a_draft_with_a_run_in_progress_is_training(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    draft = {**row(BYOC, "tpm-train-first", None), "status": "draft"}
    draft["trainingRunsInProgress"] = 1
    monkeypatch.setitem(SUMMARY, "agents", {**SUMMARY["agents"], "items": [draft]})

    result, _ = run(["agent", "summary"], monkeypatch)

    assert result.exit_code == 0, result.output
    line = next(
        line for line in result.output.splitlines() if "tpm-train-first" in line
    )
    assert "training" in line
    assert "draft" not in line
