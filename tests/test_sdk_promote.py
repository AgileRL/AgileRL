# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""``Arena.deployments`` deploy, start, stop, rollback and prompt serving (docs/design/cli-terminology.md §1, §4)."""

from __future__ import annotations

import json

import httpx
import pytest

from tests.test_sdk import arena_recording


def test_deploy_posts_the_model_version_to_deployments() -> None:
    sent: list[httpx.Request] = []

    arena_recording(sent).deployments.deploy("a1", "v1")

    assert (sent[0].method, sent[0].url.path) == (
        "POST",
        "/api/agents/a1/deployments",
    )
    assert json.loads(sent[0].content) == {"modelVersionId": "v1"}


def test_deploy_sends_a_catalog_model_by_hub_id() -> None:
    sent: list[httpx.Request] = []

    arena_recording(sent).deployments.deploy("a1", base_model="Qwen/Qwen3.6-35B-A3B")

    assert json.loads(sent[0].content) == {"baseModel": "Qwen/Qwen3.6-35B-A3B"}


@pytest.mark.parametrize(
    ("models", "message"),
    [
        ({}, r"^Specify model_version_id or base_model\.$"),
        (
            {"model_version_id": "v1", "base_model": "Qwen/Qwen3.6-35B-A3B"},
            r"^Specify model_version_id or base_model, not both\.$",
        ),
    ],
    ids=["neither", "both"],
)
def test_deploy_without_exactly_one_model_sends_nothing(
    models: dict[str, str], message: str
) -> None:
    """docs/design/af7-25-eval-base-model.md, "Types and routes"."""
    sent: list[httpx.Request] = []

    with pytest.raises(ValueError, match=message):
        arena_recording(sent).deployments.deploy("a1", **models)

    assert sent == []


def test_deploy_and_rollback_send_the_confirmed_price() -> None:
    sent: list[httpx.Request] = []
    arena = arena_recording(sent)

    arena.deployments.deploy("a1", "v1", confirm_price_per_hour_usd=3.6)
    arena.deployments.rollback("a1", confirm_price_per_hour_usd=3.6)

    assert json.loads(sent[0].content) == {
        "modelVersionId": "v1",
        "confirmPricePerHourUsd": 3.6,
    }
    assert (sent[1].url.path, json.loads(sent[1].content)) == (
        "/api/agents/a1/rollback",
        {"confirmPricePerHourUsd": 3.6},
    )


def test_deploy_and_rollback_send_the_confirmed_url_change() -> None:
    sent: list[httpx.Request] = []
    arena = arena_recording(sent)

    arena.deployments.deploy("a1", "v1", confirm_url_change=True)
    arena.deployments.rollback("a1", confirm_url_change=True)

    assert json.loads(sent[0].content) == {
        "modelVersionId": "v1",
        "confirmUrlChange": True,
    }
    assert json.loads(sent[1].content) == {"confirmUrlChange": True}


def test_start_sends_the_confirmed_price_and_stop_sends_nothing() -> None:
    sent: list[httpx.Request] = []
    arena = arena_recording(sent)

    arena.deployments.start("a1", confirm_price_per_hour_usd=3.6)
    arena.deployments.stop("a1")

    assert (sent[0].url.path, json.loads(sent[0].content)) == (
        "/api/agents/a1/deployments/current/start",
        {"confirmPricePerHourUsd": 3.6},
    )
    assert (sent[1].method, sent[1].url.path) == (
        "POST",
        "/api/agents/a1/deployments/current/stop",
    )


def test_serve_prompt_sends_the_reference_or_none_and_the_confirmed_price() -> None:
    sent: list[httpx.Request] = []
    arena = arena_recording(sent)

    arena.deployments.serve_prompt("a1", "support:v2", confirm_price_per_hour_usd=3.6)
    arena.deployments.serve_prompt("a1", None)

    path = "/api/agents/a1/deployments/current/prompt"
    assert [(r.method, r.url.path) for r in sent] == [("POST", path), ("POST", path)]
    assert [json.loads(r.content) for r in sent] == [
        {"prompt": "support:v2", "confirmPricePerHourUsd": 3.6},
        {"prompt": None},
    ]
