# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""``Arena.datasets`` uploads a file, reads a dataset's versions and sets its held-out split."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from agilerl import cli_datasets
from agilerl.client import ArenaClient
from agilerl.exceptions import ArenaAPIError
from agilerl.sdk import Arena, Dataset
from tests.test_cli_data import AGENT, DATASET, DATASET_PATH, FILE, FakeArena
from tests.test_sdk import arena_recording


def test_set_split_saves_the_held_out_fraction_as_a_new_version() -> None:
    sent: list[httpx.Request] = []

    arena_recording(sent).datasets.set_split("a1", "d1", held_out_fraction=0.3)

    assert (sent[0].method, sent[0].url.path) == (
        "POST",
        "/api/agents/a1/datasets/d1/versions",
    )
    assert json.loads(sent[0].content) == {"heldOutFraction": 0.3}


def test_set_split_can_reshuffle_alone() -> None:
    sent: list[httpx.Request] = []

    arena_recording(sent).datasets.set_split("a1", "d1", reshuffle=True)

    assert json.loads(sent[0].content) == {"heldOutFraction": None, "reshuffle": True}


def test_versions_lists_the_datasets_versions() -> None:
    sent: list[httpx.Request] = []

    arena_recording(sent).datasets.versions("a1", "d1")

    assert (sent[0].method, sent[0].url.path) == (
        "GET",
        "/api/agents/a1/datasets/d1/versions",
    )


class OneRequestLimitArena(FakeArena):
    """Arena's upload routes, refusing a single-request file over the limit as Arena does."""

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == f"{DATASET_PATH}/file":
            self.requests.append(request)
            return httpx.Response(413, json={"error": "payload_too_large"})
        return super().__call__(request)


def sdk_upload(
    fake: FakeArena, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Dataset:
    """Upload a 10-byte file through the SDK, with an 8-byte single-request limit."""
    monkeypatch.setattr(cli_datasets, "SINGLE_UPLOAD_LIMIT_BYTES", 8)
    path = tmp_path / "big.csv"
    path.write_bytes(FILE)
    client = ArenaClient(api_key="test-key", base_url="https://arena.test")
    client.http = httpx.Client(
        base_url="https://arena.test/api", transport=httpx.MockTransport(fake)
    )
    return Arena(client).datasets.upload(AGENT, path, "big", "sft")


def test_upload_sends_a_file_over_the_limit_in_parts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = OneRequestLimitArena("presigned")

    dataset = sdk_upload(fake, tmp_path, monkeypatch)

    assert dataset == {"id": DATASET, "fileName": "big.csv"}
    store_puts = [r for r in fake.requests if r.url.host == "store.test"]
    assert [r.content for r in store_puts] == [b"0123", b"4567", b"89"]
    assert ("PUT", f"arena.test{DATASET_PATH}/file") not in fake.sent()
    assert fake.sent()[-1] == ("POST", f"arena.test{DATASET_PATH}/uploads/complete")


def test_a_failed_upload_deletes_the_empty_dataset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = OneRequestLimitArena("presigned", failing_part=2)

    with pytest.raises(ArenaAPIError, match="The store refused a part"):
        sdk_upload(fake, tmp_path, monkeypatch)

    assert fake.sent()[-2:] == [
        ("POST", f"arena.test{DATASET_PATH}/uploads/abort"),
        ("DELETE", f"arena.test{DATASET_PATH}"),
    ]
