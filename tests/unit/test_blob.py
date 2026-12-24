# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""The receipt an upload sends for each part it put straight into Azure Blob."""

from __future__ import annotations

import json
from pathlib import Path
from urllib.parse import quote

import httpx

from agilerl.cli_datasets import upload_dataset_file
from tests.test_cli_data import AGENT, DATASET, FakeArena, client_for

MIB = 1024 * 1024
# Just over the 50 MiB that go in one request.
PART_SIZES = (32 * MIB, 18 * MIB + 1024)
# Base64, whose padding is escaped in a URL.
BLOCK_IDS = {1: "YmxvY2stMDAwMQ==", 2: "YmxvY2stMDAwMg=="}


class FakeAzureArena(FakeArena):
    """An Arena whose part URLs are Azure's Put Block URLs, the second one from ``part-urls``."""

    def __init__(self, answers_with_etag: bool) -> None:
        super().__init__("presigned", sizes=PART_SIZES, urls_at_start=1)
        self.answers_with_etag = answers_with_etag

    def part_url(self, number: int, renewal: int = 0) -> str:
        block_id = quote(BLOCK_IDS[number], safe="")
        return f"{super().part_url(number, renewal)}&comp=block&blockid={block_id}"

    def put_part(self, number: int) -> httpx.Response:
        if self.answers_with_etag:
            return super().put_part(number)
        return httpx.Response(201)


def upload_in_two_parts(fake: FakeArena, tmp_path: Path) -> list[dict[str, object]]:
    """Upload a file that goes in two parts and return the parts its completion names."""
    path = tmp_path / "big.csv"
    with path.open("wb") as handle:
        handle.truncate(sum(PART_SIZES))
    upload_dataset_file(client_for(fake), f"agents/{AGENT}/datasets/{DATASET}", path)
    assert fake.steps() == ["start", "part 1", "part-urls", "part 2", "complete"]
    [complete] = fake.of("complete")
    return json.loads(complete.content)["parts"]


def test_direct_blob_multipart_uploads_without_auth_reads_url_blockid_and_completes_with_etag(
    tmp_path: Path,
) -> None:
    fake = FakeAzureArena(answers_with_etag=False)

    parts = upload_in_two_parts(fake, tmp_path)

    assert parts == [
        {"partNumber": 1, "etag": BLOCK_IDS[1]},
        {"partNumber": 2, "etag": BLOCK_IDS[2]},
    ]
    for put in (*fake.of("part 1"), *fake.of("part 2")):
        assert "Authorization" not in put.headers


def test_a_part_answered_with_an_etag_sends_it_and_not_its_urls_blockid(
    tmp_path: Path,
) -> None:
    parts = upload_in_two_parts(FakeAzureArena(answers_with_etag=True), tmp_path)

    assert parts == [
        {"partNumber": 1, "etag": '"etag-1"'},
        {"partNumber": 2, "etag": '"etag-2"'},
    ]
