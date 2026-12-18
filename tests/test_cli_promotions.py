# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""``arena agent model-versions compare`` and the SDK's deployment history call the routes the UI reads (docs/design/cli-terminology.md §1)."""

from __future__ import annotations

import json

import httpx
import pytest
from click.testing import CliRunner, Result

from agilerl import cli_common
from agilerl.cli import main
from agilerl.client import ArenaClient
from tests.test_sdk import arena_recording

AGENT = "01M9GAHVHDQZVN1M3XCMH0259N"
FIRST = "01M9GAHVHDQZVN1M3XCMH0259P"
SECOND = "01M9GAHVHDQZVN1M3XCMH0259Q"
LABELLED = "01M9GAHVHDQZVN1M3XCMH0259R"
COMPARED = {"versions": [{"version": {"id": SECOND}, "servingHistory": []}]}


def run(
    args: list[str], monkeypatch: pytest.MonkeyPatch
) -> tuple[Result, list[httpx.Request]]:
    """Run ``ARGS`` against a fake Arena: the version list holds ``LABELLED`` as "tuned"."""
    sent: list[httpx.Request] = []

    def answer(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        if request.url.path.endswith("/model-versions"):
            page = {"items": [{"id": LABELLED, "label": "tuned"}], "hasMore": False}
            return httpx.Response(200, json=page)
        if request.url.path.endswith("/compare"):
            return httpx.Response(200, json=COMPARED)
        return httpx.Response(200, json={"items": [], "hasMore": False})

    def client(**_: object) -> ArenaClient:
        built = ArenaClient(api_key="cli-key", base_url="https://arena.test")
        built.http = httpx.Client(
            base_url="https://arena.test/api", transport=httpx.MockTransport(answer)
        )
        return built

    monkeypatch.setattr(cli_common, "ArenaClient", client)
    return CliRunner().invoke(main, ["--json", "agent", *args, "--agent", AGENT]), sent


def test_compare_sends_the_versions_in_order_resolving_labels(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result, sent = run(
        ["model-versions", "compare", SECOND, "tuned", FIRST], monkeypatch
    )

    assert result.exit_code == 0, result.output
    assert sent[-1].url.path == f"/api/agents/{AGENT}/model-versions/compare"
    assert sent[-1].url.params["ids"] == f"{SECOND},{LABELLED},{FIRST}"
    assert json.loads(result.output) == COMPARED


def test_the_sdk_lists_the_deployment_history_and_compares_versions() -> None:
    sent: list[httpx.Request] = []
    arena = arena_recording(sent)

    arena.deployments.list(AGENT, cursor="c1", page_size=5)
    arena.deployments.compare_versions(AGENT, [FIRST, SECOND])

    assert (sent[0].url.path, dict(sent[0].url.params)) == (
        f"/api/agents/{AGENT}/deployments",
        {"cursor": "c1", "pageSize": "5"},
    )
    assert (sent[1].url.path, sent[1].url.params["ids"]) == (
        f"/api/agents/{AGENT}/model-versions/compare",
        f"{FIRST},{SECOND}",
    )
