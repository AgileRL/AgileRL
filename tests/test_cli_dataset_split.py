# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""``agent datasets pin`` and ``split`` (AF5.15, cli-command-cleanup): each change is one new version of the named dataset."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
from click.testing import CliRunner, Result

from agilerl import cli_common
from agilerl.cli import main
from agilerl.client import ArenaClient
from tests.arena_views import DATASET_VERSION_VIEW

AGENT = "01JA0000000000000000000001"
DATASET = "01JD0000000000000000000001"
DATASETS = f"/api/agents/{AGENT}/datasets"
VERSIONS = f"{DATASETS}/{DATASET}/versions"
ROW_KEYS = ("k1", "k2")


class FakeArena:
    """Lists one dataset named ``calls`` and records the versions asked for."""

    def __init__(
        self,
        unsealed_error: str | None = None,
    ) -> None:
        self.bodies: list[object] = []
        self.unsealed_error = unsealed_error

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if (request.method, request.url.path) == ("GET", DATASETS):
            return httpx.Response(200, json=[{"id": DATASET, "name": "calls"}])
        if (request.method, request.url.path) == ("GET", f"{DATASETS}/{DATASET}/rows"):
            key = request.url.params["key"]
            rows = [{"key": key}] if key in ROW_KEYS else []
            page = {
                "rows": rows,
                "nextCursor": None,
                "unsealedError": self.unsealed_error,
            }
            return httpx.Response(200, json=page)
        assert (request.method, request.url.path) == ("POST", VERSIONS)
        self.bodies.append(json.loads(request.content))
        return httpx.Response(
            201, json={**DATASET_VERSION_VIEW, "reference": "calls:v2"}
        )


def run(
    args: list[str],
    monkeypatch: pytest.MonkeyPatch,
    unsealed_error: str | None = None,
) -> tuple[Result, FakeArena]:
    """Run ``agent datasets ARGS`` against a fake Arena whose rows route reports ``unsealed_error``."""
    fake = FakeArena(unsealed_error)

    def client(**_: object) -> ArenaClient:
        built = ArenaClient(api_key="cli-key", base_url="https://arena.test")
        built.http = httpx.Client(
            base_url="https://arena.test/api", transport=httpx.MockTransport(fake)
        )
        return built

    monkeypatch.setattr(cli_common, "ArenaClient", client)
    result = CliRunner().invoke(main, ["agent", "datasets", *args, "--agent", AGENT])
    return result, fake


@pytest.mark.parametrize(
    ("given", "state"),
    [
        ("exclude", "exclude"),
        ("held-out", "held_out"),
        ("train", "train"),
        ("none", None),
    ],
)
def test_pin_sets_every_key_to_its_state_with_the_reason(
    given: str, state: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    result, fake = run(
        ["pin", "calls", "k1", "k2", "--state", given, "--reason", "dup"], monkeypatch
    )

    assert result.exit_code == 0, result.output
    assert fake.bodies == [
        {
            "overrides": [
                {"rowKey": "k1", "state": state, "reason": "dup"},
                {"rowKey": "k2", "state": state, "reason": "dup"},
            ]
        }
    ]


def test_split_sets_the_fraction_and_reshuffles(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result, fake = run(
        ["split", "calls", "--fraction", "0.3", "--reshuffle"], monkeypatch
    )

    assert result.exit_code == 0, result.output
    assert fake.bodies == [{"heldOutFraction": 0.3, "reshuffle": True}]


def test_split_with_a_file_sends_the_files_split_and_overrides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "overrides.yaml"
    path.write_text(
        "held_out_fraction: 0.25\n"
        "overrides:\n"
        "  'chat-1': {state: exclude, reason: test traffic}\n"
        "  'chat-2': {state: null}\n",
        encoding="utf-8",
    )

    result, fake = run(["split", "calls", "-f", str(path)], monkeypatch)

    assert result.exit_code == 0, result.output
    assert fake.bodies == [
        {
            "heldOutFraction": 0.25,
            "reshuffle": None,
            "overrides": [
                {"rowKey": "chat-1", "state": "exclude", "reason": "test traffic"},
                {"rowKey": "chat-2", "state": None, "reason": None},
            ],
        }
    ]


def test_pin_refuses_a_key_no_row_has_and_saves_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result, fake = run(
        ["pin", "calls", "k1", "typo", "--state", "exclude"], monkeypatch
    )

    assert result.exit_code == 1
    assert "Row key(s) not found in calls: 'typo'" in result.output
    assert fake.bodies == []


def test_pin_says_when_arena_could_not_read_the_rows_a_key_may_be_in(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result, fake = run(
        ["pin", "calls", "typo", "--state", "exclude"],
        monkeypatch,
        unsealed_error="The store is down.",
    )

    assert result.exit_code == 1
    assert "The store is down." in result.output
    assert "Row key(s) not found" not in result.output
    assert fake.bodies == []


def test_pin_state_none_clears_a_pin_whose_key_no_row_has(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result, fake = run(["pin", "calls", "typo", "--state", "none"], monkeypatch)

    assert result.exit_code == 0, result.output
    assert fake.bodies == [
        {"overrides": [{"rowKey": "typo", "state": None, "reason": None}]}
    ]


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("held_out: 0.25\n", "unknown field(s): held_out"),
        ("overrides: {k1: {stat: exclude}}\n", "unknown field(s): stat"),
        ("overrides: {k1: exclude}\n", "'k1' must be a mapping"),
        ("overrides: [k1]\n", "must map each row key"),
        ("- k1\n", "must be a mapping of fields"),
    ],
)
def test_split_refuses_a_file_it_would_not_apply_in_full(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, text: str, message: str
) -> None:
    path = tmp_path / "split.yaml"
    path.write_text(text, encoding="utf-8")

    result, fake = run(["split", "calls", "-f", str(path)], monkeypatch)

    assert result.exit_code == 2, result.output
    assert message in result.output
    assert fake.bodies == []


def test_a_change_to_a_pinned_version_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result, fake = run(["pin", "calls:v1", "k1", "--state", "exclude"], monkeypatch)

    assert result.exit_code != 0
    assert "current version" in result.output
    assert fake.bodies == []
