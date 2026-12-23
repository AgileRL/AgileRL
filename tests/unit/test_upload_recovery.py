# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""What a dataset upload does with each answer it gets, through the SDK.

The promises are in ``docs/design/upload-recovery.md``. The ones where the client
waits before it tries again are tested in ``tests/test_cli_data.py``.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import httpx
import pytest

from agilerl import cli_datasets
from agilerl.exceptions import ArenaAPIError
from agilerl.sdk import Arena, Dataset
from tests.test_cli_data import (
    AGENT,
    ANSWERED_503,
    BAD_JSON,
    CONFLICT,
    CONFLICT_REASON,
    DATASET,
    DROPPED,
    GATEWAY_502,
    GATEWAY_504,
    HOLDS_FILE,
    MALFORMED_ERRORS,
    SIGNATURE,
    TIMED_OUT,
    Answer,
    FakeArena,
    all_text_of,
    client_for,
    write_file,
)

REFUSED_FILE = (400, {"error": "refused", "description": "Row 12 isn't valid JSON."})
REFUSED_PART = (400, "<Error><Code>InvalidDigest</Code></Error>")
MIB = 1024 * 1024
# Just over the 50 MiB that go in one request.
PART_SIZES = (32 * MIB, 18 * MIB + 1024)
DATASET_PATH = f"agents/{AGENT}/datasets/{DATASET}"


@pytest.fixture
def big_file(tmp_path: Path) -> Path:
    """A sparse file that goes in two parts."""
    path = tmp_path / "big.csv"
    with path.open("wb") as handle:
        handle.truncate(sum(PART_SIZES))
    return path


def in_two_parts(
    delivery: str, answers: dict[str, list[Answer]] | None = None
) -> FakeArena:
    return FakeArena(delivery, answers=answers, sizes=PART_SIZES)


def sdk_upload(fake: FakeArena, path: Path) -> Dataset:
    arena = Arena(client_for(fake))
    return arena.datasets.upload(AGENT, path, name="big", kind="sft")


@pytest.mark.parametrize("delivery", ["presigned", "api"])
def test_a_file_in_parts_completes_with_each_parts_etag_and_no_receipt_header(
    big_file: Path, delivery: str
) -> None:
    fake = in_two_parts(delivery)

    uploaded = cli_datasets.upload_dataset_file(
        client_for(fake), DATASET_PATH, big_file
    )

    assert uploaded == {"id": DATASET, "fileName": "big.csv"}
    assert fake.steps() == ["start", "part 1", "part 2", "complete"]
    [start] = fake.of("start")
    assert "Arena-Upload-Receipts" not in start.headers
    [complete] = fake.of("complete")
    assert json.loads(complete.content) == {
        "fileName": "big.csv",
        "uploadId": "u1",
        "parts": [
            {"partNumber": 1, "etag": '"etag-1"'},
            {"partNumber": 2, "etag": '"etag-2"'},
        ],
    }


@pytest.mark.parametrize(
    "fault",
    [DROPPED, TIMED_OUT, GATEWAY_502, GATEWAY_504, BAD_JSON],
    ids=["dropped", "timeout", "502", "504", "bad-json"],
)
def test_uncertain_single_put_reads_existing_dataset_and_never_deletes(
    tmp_path: Path, fault: Answer
) -> None:
    fake = FakeArena("presigned", answers={"file": [fault], "read": [HOLDS_FILE]})

    dataset = sdk_upload(fake, write_file(tmp_path))

    assert dataset["id"] == DATASET
    assert dataset["fileName"] == "big.csv"
    assert fake.steps() == ["create", "file", "read"]


@pytest.mark.parametrize("status", [400, 403, 404, 413, 422])
def test_a_refused_file_is_sent_once_and_its_dataset_deleted(
    tmp_path: Path, status: int
) -> None:
    body = {"error": "refused", "description": "Row 12 isn't valid JSON."}
    fake = FakeArena("presigned", answers={"file": [(status, body)]})

    with pytest.raises(ArenaAPIError, match="Row 12 isn't valid JSON") as raised:
        sdk_upload(fake, write_file(tmp_path))

    assert fake.steps().count("file") == 1
    assert fake.steps()[-1] == "delete"
    assert raised.value.status_code == status
    assert raised.value.body == body


@pytest.mark.parametrize("status", [500, 502, 503, 504])
def test_an_answered_5xx_with_no_file_is_not_stored(
    tmp_path: Path, status: int
) -> None:
    body = {"error": "unavailable", "description": "Storage is offline."}
    fake = FakeArena("presigned", answers={"file": [(status, body)]})

    with pytest.raises(ArenaAPIError, match="Storage is offline") as raised:
        sdk_upload(fake, write_file(tmp_path))

    assert fake.steps() == ["create", "file", "read", "delete"]
    assert raised.value.body == body


def test_a_first_409_with_no_file_is_a_refusal(tmp_path: Path) -> None:
    fake = FakeArena("presigned", answers={"file": [CONFLICT]})

    with pytest.raises(ArenaAPIError, match=CONFLICT_REASON):
        sdk_upload(fake, write_file(tmp_path))

    assert fake.steps() == ["create", "file", "read", "delete"]


def test_a_first_409_is_a_success_when_the_dataset_holds_the_file(
    tmp_path: Path,
) -> None:
    fake = FakeArena("presigned", answers={"file": [CONFLICT], "read": [HOLDS_FILE]})

    dataset = sdk_upload(fake, write_file(tmp_path))

    assert dataset["fileName"] == "big.csv"
    assert fake.steps() == ["create", "file", "read"]


def test_a_part_without_an_etag_fails_before_completing(big_file: Path) -> None:
    fake = in_two_parts("presigned", {"part 1": [(200, "")]})

    with pytest.raises((ArenaAPIError, RuntimeError, ValueError), match=r"\S"):
        cli_datasets.upload_dataset_file(client_for(fake), DATASET_PATH, big_file)

    assert fake.steps() == ["start", "part 1", "abort"]


@pytest.mark.parametrize(
    "failure", [DROPPED, ANSWERED_503], ids=["dropped", "answered-503"]
)
def test_a_failed_start_is_not_stored(big_file: Path, failure: Answer) -> None:
    fake = in_two_parts("presigned", {"start": [failure]})

    with pytest.raises(ArenaAPIError, match=r"\S"):
        sdk_upload(fake, big_file)

    assert fake.steps() == ["create", "start", "delete"]


def test_a_store_put_carries_no_cookies_and_follows_no_redirect(
    big_file: Path,
) -> None:
    seen: list[httpx.Request] = []
    fake = in_two_parts("presigned")

    def redirecting(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.url.host == "store.test":
            elsewhere = f"https://elsewhere.test/big.csv?signature={SIGNATURE}"
            return httpx.Response(307, headers={"Location": elsewhere})
        return fake(request)

    client = client_for(redirecting)
    client.http.cookies.set("session", "arena-session")

    with pytest.raises(Exception, match=r"\S") as raised:
        cli_datasets.upload_dataset_file(client, DATASET_PATH, big_file)

    # The cookie is one the client sends, so its absence below means something.
    assert "arena-session" in seen[0].headers["Cookie"]
    puts = [r for r in seen if r.url.host != "arena.test"]
    assert [r.url.host for r in puts] == ["store.test"]
    [store_put] = puts
    assert "Cookie" not in store_put.headers
    assert "Authorization" not in store_put.headers
    assert fake.steps() == ["start", "abort"]
    assert SIGNATURE not in all_text_of(raised.value)


def test_sdk_datasets_upload_sends_a_file_over_50_mib_in_parts(big_file: Path) -> None:
    fake = in_two_parts("presigned")

    dataset = sdk_upload(fake, big_file)

    assert dataset["id"] == DATASET
    assert fake.steps() == ["create", "start", "part 1", "part 2", "complete"]
    [complete] = fake.of("complete")
    assert json.loads(complete.content)["parts"] == [
        {"partNumber": 1, "etag": '"etag-1"'},
        {"partNumber": 2, "etag": '"etag-2"'},
    ]


def test_the_sdk_deletes_the_dataset_when_a_part_is_refused(big_file: Path) -> None:
    fake = in_two_parts("presigned", {"part 2": [REFUSED_PART]})

    with pytest.raises(Exception, match=r"\S"):
        sdk_upload(fake, big_file)

    assert fake.steps() == ["create", "start", "part 1", "part 2", "abort", "delete"]


@pytest.mark.parametrize("step", ["abort", "delete"])
def test_a_clean_up_answer_that_cant_be_read_doesnt_hide_the_uploads_error(
    big_file: Path, step: str
) -> None:
    fake = in_two_parts("presigned", {"part 2": [REFUSED_PART], step: [BAD_JSON]})

    with pytest.raises(ArenaAPIError, match="refused") as raised:
        sdk_upload(fake, big_file)

    assert raised.value.status_code == 400
    assert fake.steps()[-2:] == ["abort", "delete"]


@pytest.mark.parametrize(
    "answers",
    [
        {"file": [REFUSED_FILE]},
        {"file": [REFUSED_FILE], "delete": [ANSWERED_503]},
    ],
    ids=["deleted", "delete-fails"],
)
def test_a_refused_file_writes_nothing_to_the_sdk_callers_terminal(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    answers: dict[str, list[Answer]],
) -> None:
    fake = FakeArena("presigned", answers=answers)

    with pytest.raises(ArenaAPIError, match="Row 12"):
        sdk_upload(fake, write_file(tmp_path))

    assert fake.steps()[-1] == "delete"
    assert capsys.readouterr() == ("", "")


def test_a_refused_part_writes_nothing_to_the_sdk_callers_terminal(
    big_file: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = in_two_parts("presigned", {"part 2": [REFUSED_PART]})

    with pytest.raises(ArenaAPIError, match="refused"):
        sdk_upload(fake, big_file)

    assert fake.steps()[-1] == "delete"
    assert capsys.readouterr() == ("", "")


def test_a_failed_delete_logs_a_warning_with_the_datasets_id(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    fake = FakeArena(
        "presigned", answers={"file": [REFUSED_FILE], "delete": [ANSWERED_503]}
    )

    with pytest.raises(ArenaAPIError, match="Row 12"):
        sdk_upload(fake, write_file(tmp_path))

    logged = [r for r in caplog.records if r.name == "agilerl.cli_datasets"]
    assert [r.levelno for r in logged] == [logging.WARNING]
    assert DATASET in logged[0].getMessage()


@pytest.mark.parametrize("status", [422, 502])
@pytest.mark.parametrize(
    "errors", MALFORMED_ERRORS.values(), ids=MALFORMED_ERRORS.keys()
)
def test_any_call_answered_with_malformed_errors_fails_with_its_status(
    status: int, errors: object
) -> None:
    answer = (status, {"message": "Bad gateway", "errors": errors})
    fake = FakeArena("presigned", answers={"read": [answer]})

    with pytest.raises(ArenaAPIError, match="Bad gateway") as raised:
        client_for(fake).request("GET", DATASET_PATH)

    assert raised.value.status_code == status


def test_any_call_shows_each_well_formed_error_under_the_message() -> None:
    errors = [
        {"path": "name", "message": "Use letters and digits."},
        {"path": "", "message": "Pick a different body."},
    ]
    refusal = {
        "error": "invalid",
        "description": "Nothing was saved.",
        "errors": errors,
    }
    fake = FakeArena("presigned", answers={"read": [(422, refusal)]})

    with pytest.raises(ArenaAPIError, match="Nothing was saved") as raised:
        client_for(fake).request("GET", DATASET_PATH)

    assert str(raised.value) == (
        "Invalid request (422): Nothing was saved.\n"
        "  name: Use letters and digits.\n"
        "  Pick a different body."
    )
    assert raised.value.errors == errors
