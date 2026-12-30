# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""The agent's datasets: upload, import, preview, share, copy, and each version's held-out split."""

from __future__ import annotations

import json
import logging
import re
import time
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import click
import httpx
from rich.markup import escape

from agilerl import console, error_console
from agilerl.choices import (
    TraceWindow,
    find_row,
    given,
    is_ulid,
    name_description_patch,
)
from agilerl.cli_common import (
    Settings,
    agent_command,
    agent_id,
    agent_names,
    agent_path,
    arena,
    confirm,
    read_manifest,
    suggested,
    unshare,
    window_options,
    yes_option,
)
from agilerl.cli_data import EXISTING_FILE
from agilerl.cli_data_views import (
    COLUMN_STAT_COLUMNS,
    DATASET_USE_COLUMNS,
    DATASET_VERSION_COLUMNS,
    TRACE_VERSION_COLUMNS,
    column_roles,
    dataset_columns,
    dataset_lines,
    file_heading,
    shared_with,
    stored_row_columns,
)
from agilerl.client import ArenaClient, JsonValue, put_presigned
from agilerl.exceptions import ArenaAPIError, ArenaConflictError
from agilerl.formatting import printable, status, yes
from agilerl.output import (
    Lines,
    emit_change,
    emit_done,
    emit_lines,
    emit_result,
    emit_rows,
    json_output_enabled,
    print_json,
    print_sent,
    print_text,
)
from agilerl.web_links import print_open

logger = logging.getLogger(__name__)

DATASET_KINDS = ("traces", "sft", "preference", "reasoning")
COLUMNS_HELP = (
    "JSON object mapping Arena role names to your column names (not valid for traces). "
    'sft: \'{"format": "prompt_target", "prompt": "COLUMN", "target": "COLUMN"}\' '
    'or \'{"format": "conversation", "messages": "COLUMN"}\'; '
    'preference: \'{"prompt": "COLUMN", "chosen": "COLUMN", "rejected": "COLUMN"}\'; '
    'reasoning: \'{"question": "COLUMN", "answer": "COLUMN"}\'.'
)
# The largest file one request takes; a larger one goes in parts.
SINGLE_UPLOAD_LIMIT_BYTES = 50 * 1024 * 1024
# Part URLs asked for at once, as many as an upload's start gives.
PART_URL_BATCH = 64
MB = 1024 * 1024
# Sends of one file, part or completion, and reads to settle one send; the wait between them doubles from the base.
TRANSFER_ATTEMPTS = 3
RETRY_BASE_SECONDS = 0.25
# Reads that wait for an earlier send to finish storing: Arena cuts a request off at 60 s.
FILE_POLLS = 12
FILE_POLL_SECONDS = 5
# Longer than Arena's own 60 s, so its answer arrives before the client gives up.
UPLOAD_TIMEOUT_SECONDS = 75.0
# A range copy of the live traces seals them first, which Arena waits up to 50 s for.
COPY_TIMEOUT_SECONDS = 75.0
# What the live traces left out, by Arena's reason: the singular noun, then the rest of
# the phrase. A reason this CLI has no words for prints as a conversation with its code.
LEFT_OUT_REASONS = {
    "no_content": ("conversation", "with no usable reply"),
    "error_or_cancelled": ("conversation", "that ended in an error or cancellation"),
    "invalid": ("conversation", "that could not be parsed as a conversation"),
    "with_images": ("conversation", "containing images"),
    "side_call": ("side call", "generated internally by the agent harness"),
}


def columns_option(value: str | None) -> object:
    """Parse ``--columns``, a JSON object of column roles.

    :param value: The option's text.
    :return: The parsed object, or ``None``.
    :raises click.BadParameter: If it is not a JSON object.
    """
    if value is None:
        return None
    try:
        columns = json.loads(value)
    except ValueError as exc:
        msg = f"invalid JSON: {exc}"
        raise click.BadParameter(msg, param_hint="--columns") from exc
    if not isinstance(columns, dict):
        msg = "must be a JSON object"
        raise click.BadParameter(msg, param_hint="--columns")
    return columns


@click.group("datasets")
def datasets_group() -> None:
    """Manage the agent's datasets: live traces (traffic), uploads, Hugging Face imports, and copies. DATASET accepts a name or ID."""


@datasets_group.command("list")
@agent_command
@click.pass_obj
def datasets_list(settings: Settings, agent: str) -> None:
    """List the agent's datasets."""
    with arena(settings) as client:
        datasets = client.request("GET", agent_path(agent, "datasets"))
        shared = any(
            d["sharedWith"] or d["ownerAgentId"] != d["agentId"] for d in datasets
        )
        names = agent_names(client) if shared and not json_output_enabled() else {}
    emit_rows(datasets, datasets, dataset_columns(names))


def skipped_command(dataset: dict, agent: str | None = None) -> str:
    """The command that downloads a dataset's skipped rows.

    :param dataset: Arena's ``DatasetView``.
    :param agent: The agent whose dataset it is, when it is another's.
    :return: The command.
    """
    return suggested("datasets", "skipped", dataset["name"], agent=agent)


def emit_changed_dataset(dataset: dict, agent: str | None = None) -> None:
    """Print a dataset a command made or changed, and the command that shows it while it isn't ready.

    :param dataset: Arena's ``DatasetView``.
    :param agent: The agent whose dataset it is, when it is another's.
    """
    emit_lines(dataset, lambda: dataset_lines(dataset, skipped_command(dataset, agent)))
    if dataset["phase"] not in ("Ready", "Failed") and not json_output_enabled():
        show = suggested("datasets", "show", dataset["name"], agent=agent)
        print_text(f"Next: {show}")


@datasets_group.command("show")
@click.argument("dataset")
@agent_command
@click.pass_obj
def datasets_show(settings: Settings, agent: str, dataset: str) -> None:
    """Show DATASET."""
    with arena(settings) as client:
        view = client.request("GET", dataset_path(client, agent, dataset))
        emit_lines(view, lambda: shown_dataset_lines(client, view))


def shown_dataset_lines(client: ArenaClient, dataset: dict) -> Lines:
    """What ``arena agent datasets show`` shows.

    :param client: The client.
    :param dataset: Arena's ``DatasetView``.
    :return: The lines, with the names of the agents it is shared with.
    """
    names = agent_names(client) if dataset["sharedWith"] else {}
    return [
        *dataset_lines(dataset, skipped_command(dataset)),
        ("Shared with", shared_with(dataset, names)),
        ("ID", dataset["id"]),
    ]


@datasets_group.command("upload")
@click.argument("path", type=EXISTING_FILE)
@click.option("--name", required=True, help="The dataset's name.")
@click.option(
    "--kind",
    type=click.Choice(DATASET_KINDS),
    required=True,
    help="Dataset kind (row format).",
)
@click.option(
    "--columns",
    default=None,
    help=COLUMNS_HELP,
)
@click.option("--description", default=None, help="Dataset description.")
@agent_command
@click.pass_obj
def datasets_upload(
    settings: Settings,
    agent: str,
    path: Path,
    name: str,
    kind: str,
    columns: str | None,
    description: str | None,
) -> None:
    """Create a dataset and upload PATH (JSONL, CSV or Parquet) into it."""
    body = {
        "name": name,
        "kind": kind,
        "source": "upload",
        "columns": columns_option(columns),
        "description": description,
    }

    def say_deleted() -> None:
        error_console.print("No dataset was created.")

    with arena(settings) as client:
        try:
            dataset = upload_new_dataset(client, agent, body, path, say_deleted)
        except (KeyboardInterrupt, SystemExit) as stop:
            # Click prints only "Aborted!" for Ctrl-C; this error names the dataset that was kept.
            if isinstance(stop.__cause__, UploadUnresolvedError):
                raise stop.__cause__ from None
            raise
    emit_changed_dataset(dataset)
    print_open(client, agent, "dataset", dataset["id"])


class UploadUnresolvedError(ArenaAPIError):
    """Arena may have stored the file but didn't say so, so its dataset is kept."""

    _label = None

    def __init__(self, detail: str, status_code: int, dataset_id: str) -> None:
        """Build the error.

        :param detail: What happened and what to do.
        :param status_code: The last send's HTTP status, 0 without an answer.
        :param dataset_id: The dataset that was kept.
        """
        super().__init__(detail, status_code)
        self.dataset_id = dataset_id


@dataclass
class FileOutcome:
    """What is known of a dataset's file. Clean-up goes by this, not by the error: Ctrl-C can replace any error."""

    may_be_stored: bool = False


def upload_new_dataset(
    client: ArenaClient,
    agent_id: str,
    body: dict[str, object],
    path: Path,
    on_deleted: Callable[[], None] | None = None,
) -> JsonValue:
    """Create a dataset and upload PATH into it; delete it again when the file is not stored.

    :param client: The client.
    :param agent_id: The agent's id.
    :param body: The dataset to create.
    :param path: The file.
    :param on_deleted: Called once the dataset is deleted.
    :return: The dataset.
    :raises ArenaAPIError: If the dataset or its file was refused.
    :raises UploadUnresolvedError: If Arena may have stored the file but didn't say so; the dataset is kept.
        ``KeyboardInterrupt`` and ``SystemExit`` come out as themselves, with this error as their cause.
    """
    dataset = client.request("POST", agent_path(agent_id, "datasets"), json=body)
    dataset_path = agent_path(agent_id, "datasets", dataset["id"])
    outcome = FileOutcome()
    try:
        return upload_dataset_file(client, dataset_path, path, outcome)
    except BaseException:
        if outcome.may_be_stored:
            raise
        try:
            client.send("DELETE", dataset_path)
        except ArenaAPIError as exc:
            logger.warning(
                "Dataset %s has no file, but could not be deleted: %s",
                dataset["id"],
                printable(str(exc)),
            )
        else:
            if on_deleted:
                on_deleted()
        raise


def upload_dataset_file(
    client: ArenaClient,
    dataset_path: str,
    path: Path,
    outcome: FileOutcome | None = None,
) -> JsonValue:
    """Send PATH as the dataset's file: in one request up to 50 MB, else in parts.

    An upload in parts whose file is not stored is aborted, so the store keeps none of them.

    :param client: The client.
    :param dataset_path: The route of a dataset the caller created, with no file.
    :param path: The file.
    :param outcome: Told whether the file may be stored.
    :return: The dataset.
    :raises ArenaAPIError: If the file is not stored.
    :raises UploadUnresolvedError: If Arena may have stored the file but didn't say so.
    """
    outcome = outcome or FileOutcome()
    size = path.stat().st_size
    if size <= SINGLE_UPLOAD_LIMIT_BYTES:
        content = path.read_bytes()

        def put_file() -> dict[str, Any]:
            return ask(
                client,
                "PUT",
                f"{dataset_path}/file",
                params={"fileName": path.name},
                content=content,
                min_timeout=UPLOAD_TIMEOUT_SECONDS,
            )

        return send_until_settled(client, dataset_path, path.name, put_file, outcome)
    upload = ask(
        client,
        "POST",
        f"{dataset_path}/uploads",
        json={"fileName": path.name, "size": size},
    )
    names = {"fileName": upload["fileName"], "uploadId": upload["uploadId"]}
    try:
        parts = send_parts(client, dataset_path, upload, path, size)

        def complete() -> dict[str, Any]:
            return ask(
                client,
                "POST",
                f"{dataset_path}/uploads/complete",
                json={**names, "parts": parts},
                min_timeout=UPLOAD_TIMEOUT_SECONDS,
            )

        return send_until_settled(
            client, dataset_path, path.name, complete, outcome, completion=True
        )
    except BaseException:
        if not outcome.may_be_stored:
            # Arena aborts an abandoned upload itself, so a failure here leaves nothing behind.
            with suppress(ArenaAPIError):
                client.send("POST", f"{dataset_path}/uploads/abort", json=names)
        raise


def ask(client: ArenaClient, method: str, path: str, **request: Any) -> dict[str, Any]:
    """Send a request that is answered with a JSON object; any other answer counts as none.

    :param client: The client.
    :param method: HTTP method.
    :param path: Path under ``/api``.
    :param request: What else :meth:`ArenaClient.request` takes.
    :return: The object.
    :raises ArenaAPIError: If Arena refused the request, can't be reached or its answer can't be read.
    """
    try:
        answer = client.request(method, path, **request)
    except ValueError:
        answer = None
    if not isinstance(answer, dict):
        msg = "Arena returned an unreadable response."
        raise ArenaAPIError(msg)
    return answer


def uncertain(failure: ArenaAPIError) -> bool:
    """Whether a failed request may have been done, or may pass when sent again.

    :param failure: The request's error.
    :return: ``True`` with no answer, a timeout, rate limiting or a server error.
    """
    return failure.status_code in (0, 408, 429) or failure.status_code >= 500


def send_is_over(failure: ArenaAPIError, completion: bool) -> bool:
    """Whether a failed send is final: Arena refused it, or undid the file's write.

    :param failure: The send's error.
    :param completion: Whether it sent a completion.
    :return: ``True`` for a refusal, and for a file's 5xx with Arena's own error code.
    """
    # Arena's own 5xx says it undid the file's write; a completion's says nothing.
    undone = (
        not completion
        and failure.status_code >= 500
        and failure.body is not None
        and isinstance(failure.body.get("error"), str)
    )
    return undone or not uncertain(failure)


def back_off(failures: int) -> None:
    """Wait before trying again, twice as long after each failure.

    :param failures: Tries that failed so far, 1 or more.
    """
    time.sleep(RETRY_BASE_SECONDS * 2 ** (failures - 1))


def send_until_settled(
    client: ArenaClient,
    dataset_path: str,
    file_name: str,
    send: Callable[[], dict[str, Any]],
    outcome: FileOutcome,
    completion: bool = False,
) -> dict[str, Any]:
    """Store the file with SEND, reading the dataset and sending again while the outcome is unknown.

    :param client: The client.
    :param dataset_path: The dataset's route.
    :param file_name: The file's name; on a dataset the caller created with no file, it means this file is stored.
    :param send: Sends the file, or the completion of its parts.
    :param outcome: Told that the file may be stored, before it is sent, and when it turns out not to be.
    :param completion: Whether SEND is a completion.
    :return: The dataset.
    :raises ArenaAPIError: If the file is not stored.
    :raises UploadUnresolvedError: If the file may be stored; the cause when the program is being stopped.
    """
    # What a repeated send can be refused with only when no earlier one stored the file.
    not_stored = (400, 404) if completion else (400, 404, 413, 422)
    step = "upload completion" if completion else "file upload"
    sent_before = False
    outcome.may_be_stored = True
    # Errors are raised outside `except`, so none is chained to one that could quote a signed URL.
    try:
        for sends in range(1, TRANSFER_ATTEMPTS + 1):
            try:
                return send()
            except ArenaAPIError as exc:
                failure = exc
            conflict = failure.status_code == httpx.codes.CONFLICT
            if not (sent_before or conflict or uncertain(failure)):
                outcome.may_be_stored = False
                raise failure
            if conflict and sent_before:
                dataset = poll_for_file(client, dataset_path, file_name)
            else:
                dataset = read_dataset(client, dataset_path)
            if dataset is None:
                break
            if dataset.get("fileName") == file_name:
                return dataset
            if send_is_over(failure, completion):
                if not sent_before or failure.status_code in not_stored:
                    outcome.may_be_stored = False
                    raise failure
                break
            sent_before = True
            if sends < TRANSFER_ATTEMPTS:
                back_off(sends)
    except ArenaAPIError:
        raise
    except (KeyboardInterrupt, SystemExit) as stop:
        if not outcome.may_be_stored:
            raise
        raise stop from unresolved(stop, step, dataset_path)
    except BaseException as exc:
        raise unresolved(exc, step, dataset_path) from exc
    raise unresolved(failure, step, dataset_path)


def read_dataset(
    client: ArenaClient, dataset_path: str, attempts: int = TRANSFER_ATTEMPTS
) -> dict[str, Any] | None:
    """Read the dataset, trying again when that fails.

    :param client: The client.
    :param dataset_path: The dataset's route.
    :param attempts: Reads before giving up.
    :return: The dataset, or ``None`` when it can't be read.
    """
    reads = 0
    while True:
        try:
            return ask(client, "GET", dataset_path)
        except ArenaAPIError:
            reads += 1
        if reads == attempts:
            return None
        back_off(reads)


def poll_for_file(
    client: ArenaClient, dataset_path: str, file_name: str
) -> dict[str, Any] | None:
    """Wait for an earlier send to finish storing the file.

    :param client: The client.
    :param dataset_path: The dataset's route.
    :param file_name: The file's name.
    :return: The dataset once it holds the file, or ``None`` when it never did.
    """
    for _ in range(FILE_POLLS):
        time.sleep(FILE_POLL_SECONDS)
        dataset = read_dataset(client, dataset_path, attempts=1)
        if dataset is not None and dataset.get("fileName") == file_name:
            return dataset
    return None


def unresolved(
    failure: BaseException, step: str, dataset_path: str
) -> UploadUnresolvedError:
    """The error for a file that may be stored, saying what to do.

    It quotes only a conflict's reason: another failure's text could hold anything.

    :param failure: The last send's error, or what stopped the upload.
    :param step: What failed, e.g. ``"file upload"``.
    :param dataset_path: The dataset's route.
    :return: The error, with the failure's status.
    """
    status = failure.status_code if isinstance(failure, ArenaAPIError) else 0
    if isinstance(failure, KeyboardInterrupt):
        how = "was interrupted"
    elif not isinstance(failure, ArenaAPIError):
        how = f"failed with {type(failure).__name__}"
    elif status in (408, 504) or isinstance(failure.__cause__, httpx.TimeoutException):
        how = "timed out"
    elif status == 0:
        how = "received no response"
    else:
        how = f"returned HTTP {status}"
    dataset_id = dataset_path.rsplit("/", 1)[-1]
    msg = (
        f"The {step} {how}; the file may still be stored on Arena. "
        f"Dataset {dataset_id} was kept. "
        "Check it with 'arena agent datasets show'; if it still has no file after "
        "5 minutes, delete it and upload again."
    )
    if isinstance(failure, ArenaConflictError):
        msg = f"{msg} Reason: {failure.detail}"
    return UploadUnresolvedError(msg, status, dataset_id)


def send_parts(
    client: ArenaClient,
    dataset_path: str,
    upload: dict[str, Any],
    path: Path,
    size: int,
) -> list[dict[str, object]]:
    """PUT each part of PATH, in order, where the started upload says.

    :param client: The client.
    :param dataset_path: The dataset's route.
    :param upload: The started upload.
    :param path: The file.
    :param size: The file's size in bytes.
    :return: Each part's number and ``ETag``, for the upload's completion.
    """
    parts = upload["parts"]
    # Only the first parts come with a URL; the rest are asked for a batch at a time.
    urls = {part["partNumber"]: part["url"] for part in parts if "url" in part}
    sent: list[dict[str, object]] = []
    bytes_sent = 0
    # Progress is for the command line, not for Python callers.
    show_progress = (
        click.get_current_context(silent=True) is not None and not json_output_enabled()
    )
    if show_progress:
        error_console.print(
            f"Uploading {escape(path.name)} ({size / MB:.0f} MB) in {len(parts)} parts."
        )
    with path.open("rb") as file:
        for index, part in enumerate(parts):
            number = part["partNumber"]
            url_request = {
                "fileName": upload["fileName"],
                "uploadId": upload["uploadId"],
                "size": size,
                "partNumbers": [
                    p["partNumber"] for p in parts[index : index + PART_URL_BATCH]
                ],
            }
            etag = send_part(
                client,
                dataset_path,
                upload["partDelivery"],
                urls,
                url_request,
                file.read(part["size"]),
            )
            sent.append({"partNumber": number, "etag": etag})
            bytes_sent += part["size"]
            if show_progress:
                error_console.print(
                    f"Sent part {number} of {len(parts)} "
                    f"({bytes_sent / MB:.0f} of {size / MB:.0f} MB)."
                )
    return sent


class PartURLExpiredError(ArenaAPIError):
    """The store refused a part because its URL expired."""


class PartURLUnusableError(ArenaAPIError):
    """No request can be sent to a part's URL."""


def send_part(
    client: ArenaClient,
    dataset_path: str,
    delivery: str,
    urls: dict[int, str],
    url_request: dict[str, Any],
    body: bytes,
) -> str:
    """PUT one part, sending it again when that may help and renewing its URL if it expired.

    :param client: The client.
    :param dataset_path: The dataset's route.
    :param delivery: The upload's ``partDelivery``.
    :param urls: Each part's URL by number; new ones are added.
    :param url_request: Asks for new URLs for this part and the next ones.
    :param body: The part's bytes.
    :return: The part's ``ETag``.
    :raises ArenaAPIError: If the part didn't upload.
    """
    number = url_request["partNumbers"][0]
    # Whether the URL is new and no send has used it yet: refused then, another won't help.
    renewed = False
    sends = 0
    while True:
        try:
            if number not in urls:
                path = f"{dataset_path}/uploads/part-urls"
                answer = ask(client, "POST", path, json=url_request)
                urls.update({p["partNumber"]: p["url"] for p in answer["parts"]})
            return put_part(client, delivery, urls[number], body)
        except ArenaAPIError as exc:
            failure = exc
        if isinstance(failure, PartURLExpiredError) and not renewed:
            renewed = True
            del urls[number]
            continue
        sends += 1
        unusable = isinstance(failure, PartURLUnusableError)
        if sends == TRANSFER_ATTEMPTS or unusable or not uncertain(failure):
            raise failure
        # Without a URL, it was the request for one that failed.
        if number in urls:
            renewed = False
        back_off(sends)


def usable_url(url: str, base_url: str) -> httpx.URL:
    """A part's URL, once it is known that a request can be sent to it.

    The URL is a credential, so the error neither holds it nor is chained to one that quotes it.

    :param url: The URL, or a path on ``base_url``.
    :param base_url: What a path is on; empty when the URL must be a full one.
    :return: The full URL.
    :raises PartURLUnusableError: If no request can be sent to it.
    """
    with suppress(httpx.InvalidURL, UnicodeError):
        part = httpx.URL(base_url).join(url)
        # A socket encodes the host like this, and fails on an empty or too long label.
        part.raw_host.decode("ascii").encode("idna")
        if part.scheme in ("http", "https") and part.host:
            return part
    msg = "Arena returned an invalid upload URL for a file part."
    raise PartURLUnusableError(msg)


def put_part(client: ArenaClient, delivery: str, url: str, body: bytes) -> str:
    """PUT one part where the upload's parts go and return its receipt.

    :param client: The client.
    :param delivery: ``presigned``: ``url`` goes straight to the store and
        takes no credentials. ``api``: ``url`` is a path on Arena's API.
    :param url: The part's URL.
    :param body: The part's bytes.
    :return: The part's ``ETag``, or its URL's ``blockid`` when the store gives none.
    :raises ArenaAPIError: If the part didn't upload.
    """
    part = usable_url(url, client.base_url if delivery == "api" else "")
    if delivery == "api":
        response = client.send(
            "PUT",
            f"{client.base_url}{part.path}",
            params=dict(part.params),
            content=body,
            min_timeout=UPLOAD_TIMEOUT_SECONDS,
        )
    else:
        response = put_to_store(client, url, body)
    # Azure's Put Block answers with no ETag: the block ID in the part's URL is its receipt.
    etag = response.headers.get("ETag") or part.params.get("blockid")
    if not etag:
        msg = "Storage accepted the upload part but returned no ETag."
        raise ArenaAPIError(msg, status_code=response.status_code)
    return etag


def put_to_store(client: ArenaClient, url: str, body: bytes) -> httpx.Response:
    """PUT a part to a presigned URL with no Arena credentials or cookies, following no redirect.

    The URL is a credential, so no error holds it or is chained to one that does.

    :param client: The client, whose connections it uses.
    :param url: The presigned URL.
    :param body: The part's bytes.
    :return: The store's successful response.
    :raises PartURLExpiredError: If the URL expired.
    :raises ArenaAPIError: If the store can't be reached, redirects or refuses the part.
    """
    response = put_presigned(client, url, body, min_timeout=UPLOAD_TIMEOUT_SECONDS)
    if response.is_success:
        return response
    status = response.status_code
    msg = f"Upload storage rejected a part (HTTP {status})."
    # S3 answers an expired URL 403, and Google Cloud Storage 400 with this code.
    if status == 403 or (
        status == 400 and "<Code>ExpiredToken</Code>" in response.text
    ):
        raise PartURLExpiredError(msg, status_code=status)
    raise ArenaAPIError(msg, status_code=status)


@datasets_group.command("import")
@click.argument("hf_dataset_id")
@click.option("--name", required=True, help="The dataset's name.")
@click.option(
    "--kind",
    type=click.Choice(DATASET_KINDS),
    required=True,
    help="Dataset kind (row format).",
)
@click.option("--config", "hf_config", default=None, help="The Hugging Face config.")
@click.option(
    "--split", default=None, help="Dataset split to import (default: all splits)."
)
@click.option("--columns", default=None, help=COLUMNS_HELP)
@click.option("--description", default=None, help="Dataset description.")
@agent_command
@click.pass_obj
def datasets_import(
    settings: Settings,
    agent: str,
    hf_dataset_id: str,
    name: str,
    kind: str,
    hf_config: str | None,
    split: str | None,
    columns: str | None,
    description: str | None,
) -> None:
    """Import HF_DATASET_ID from Hugging Face."""
    body = {
        "name": name,
        "kind": kind,
        "source": "hf_import",
        "columns": columns_option(columns),
        "description": description,
        "huggingFace": {
            "datasetId": hf_dataset_id,
            "config": hf_config,
            "split": split,
        },
    }
    with arena(settings) as client:
        imported = client.request("POST", agent_path(agent, "datasets"), json=body)
    emit_changed_dataset(imported)
    print_open(client, agent, "dataset", imported["id"])


@datasets_group.command("archive")
@click.argument("dataset")
@yes_option
@agent_command
@click.pass_obj
def datasets_archive(settings: Settings, agent: str, dataset: str, yes: bool) -> None:
    """Archive DATASET. Cannot be restored; the name cannot be reused."""
    with arena(settings) as client:
        path = dataset_path(client, agent, dataset)
        confirm(
            f"Archive dataset {dataset}? Cannot be restored; the name cannot be reused.",
            yes,
        )
        client.request("DELETE", path)
    emit_done(f"Archived {dataset}.", archived=dataset)


@datasets_group.command("update")
@click.argument("dataset")
@click.option("--name", default=None, help="The dataset's new name.")
@click.option(
    "--description",
    default=None,
    help="New description for the dataset (pass an empty string to clear).",
)
@agent_command
@click.pass_obj
def datasets_update(
    settings: Settings,
    agent: str,
    dataset: str,
    name: str | None,
    description: str | None,
) -> None:
    """Rename DATASET or change its description."""
    body = name_description_patch(name, description)
    with arena(settings) as client:
        path = dataset_path(client, agent, dataset)
        updated = client.request("PATCH", path, json=body)
    emit_changed_dataset(updated)


@datasets_group.command("preview")
@click.argument("dataset")
@click.option(
    "--limit",
    type=click.IntRange(1, 100),
    default=None,
    help="Rows to show; default 20.",
)
@agent_command
@click.pass_obj
def datasets_preview(
    settings: Settings, agent: str, dataset: str, limit: int | None
) -> None:
    """Show the first rows of a ready DATASET."""
    with arena(settings) as client:
        path = dataset_path(client, agent, dataset)
        preview = client.request("GET", f"{path}/preview", params={"limit": limit})
        stored = not preview.get("columns") and not json_output_enabled()
        columns = column_roles(client.request("GET", path)) if stored else {}
    if json_output_enabled():
        emit_result(preview)
        return
    rows = preview["rows"]
    if stored:
        sent = dict.fromkeys(name for row in rows for name in row)
        known = [name for name in columns if name in sent]
        emit_result(rows, columns=list(dict.fromkeys([*known, *sent])))
    else:
        emit_display(preview["columns"], rows)
    print_text(f"From {preview['file']}.", err=True)
    print_unsealed_error(preview)
    print_left_out(preview)


def print_unsealed_error(page: dict) -> None:
    """Say why a page of the live traces holds only the sealed rows, when it does.

    :param page: A ``preview`` or ``rows`` reply.
    """
    # Older Arenas don't send the field.
    if page.get("unsealedError"):
        print_text(page["unsealedError"], err=True)


def print_left_out(page: dict) -> None:
    """Say how many conversations the live traces left out, by reason, when it left some out.

    :param page: A ``preview`` or ``rows`` reply.
    """
    # Null when Arena couldn't count them, and older Arenas don't send the field.
    left_out = page.get("skippedByReason") or {}
    for reason, count in sorted(left_out.items(), key=lambda item: -item[1]):
        noun, rest = LEFT_OUT_REASONS.get(reason, ("conversation", f"({reason})"))
        if count != 1:
            noun += "s"
        print_text(f"Omitted: {count:,} {noun} {rest}", err=True)


@datasets_group.command("skipped")
@click.argument("dataset")
@click.option(
    "-o",
    "--output",
    type=click.Path(dir_okay=False, writable=True, path_type=Path),
    default=None,
    help="File to write; default: stdout.",
)
@agent_command
@click.pass_obj
def datasets_skipped(
    settings: Settings, agent: str, dataset: str, output: Path | None
) -> None:
    """Download rows skipped during DATASET's traces import as JSONL (each line contains row, file, reason, and data)."""
    with arena(settings) as client:
        path = dataset_path(client, agent, dataset, "skipped-rows")
        rows = client.send("GET", path).content
    if output is None:
        print_sent(rows)
        return
    output.write_bytes(rows)
    if not json_output_enabled():
        console.print(f"Wrote {output}.")


@datasets_group.command("copy")
@click.argument("dataset")
@click.option("--to", "to_agent", required=True, help="The agent to copy it to.")
@click.option(
    "--as",
    "as_name",
    default=None,
    help="Name for the copied dataset in the target agent.",
)
@window_options("--until")
@agent_command
@click.pass_obj
def datasets_copy(
    settings: Settings,
    agent: str,
    dataset: str,
    to_agent: str,
    as_name: str | None,
    window: TraceWindow | None,
) -> None:
    """Copy DATASET to another agent in your organization (--to accepts an agent name or ID).

    For a traces dataset, --from and --until copy only conversations started
    within that time range. A copy of the live traces is a static snapshot and
    does not grow.
    """
    with arena(settings) as client:
        source = dataset_path(client, agent, dataset)
        body = given(toAgentId=agent_id(client, to_agent), name=as_name, window=window)
        # Read first: a failed read must not hide a made copy, which Arena may have renamed.
        source_name = None
        if as_name is None and not json_output_enabled():
            source_name = (
                client.request("GET", source)["name"] if is_ulid(dataset) else dataset
            )
        copied = client.request(
            "POST", f"{source}/copy", json=body, min_timeout=COPY_TIMEOUT_SECONDS
        )
    emit_changed_dataset(copied, to_agent)
    if source_name is not None and copied["name"] != source_name:
        print_text(
            f"The copy is named {copied['name']}, not {source_name}; "
            "--as chooses its name."
        )
    print_open(client, body["toAgentId"], "dataset", copied["id"])


@datasets_group.command("retry")
@click.argument("dataset")
@agent_command
@click.pass_obj
def datasets_retry(settings: Settings, agent: str, dataset: str) -> None:
    """Retry checking or importing a failed DATASET."""
    with arena(settings) as client:
        retried = client.request("POST", dataset_path(client, agent, dataset, "retry"))
    show = suggested("datasets", "show", retried["name"])
    emit_change(retried, f"Retrying {retried['name']}.\nNext: {show}")
    print_open(client, agent, "dataset", retried["id"])


@datasets_group.command("usage")
@click.argument("dataset")
@agent_command
@click.pass_obj
def datasets_usage(settings: Settings, agent: str, dataset: str) -> None:
    """List the training runs and evaluations that use DATASET, newest first."""
    with arena(settings) as client:
        usage = client.request("GET", dataset_path(client, agent, dataset, "usage"))
    rows = [{"what": "run", **run} for run in usage["runs"]] + [
        {"what": "eval", **evaluation} for evaluation in usage["evals"]
    ]
    emit_rows(usage, rows, DATASET_USE_COLUMNS)


@datasets_group.command("stats")
@click.argument("dataset")
@agent_command
@click.pass_obj
def datasets_stats(settings: Settings, agent: str, dataset: str) -> None:
    """Show per-column statistics for DATASET, computed when its rows were checked."""
    with arena(settings) as client:
        stats = client.request("GET", dataset_path(client, agent, dataset))[
            "columnStats"
        ]
    if json_output_enabled():
        print_json(stats)
        return
    if stats is None:
        console.print(
            "No column stats available: rows have not been checked yet, or this is an Arena-recorded traces dataset."
        )
        return
    emit_rows(stats, stats["columns"], COLUMN_STAT_COLUMNS)
    if stats["modelVersions"]:
        click.echo()
        emit_rows(stats, stats["modelVersions"], TRACE_VERSION_COLUMNS)


def dataset_id(client: ArenaClient, agent: str, dataset: str) -> str:
    """One of the agent's datasets' id, from its id or its name for the agent.

    :param client: The client.
    :param agent: The agent's id.
    :param dataset: The dataset's id or name.
    :return: The id.
    :raises ArenaConfigError: No dataset has the name.
    """
    if is_ulid(dataset):
        return dataset
    rows = client.request("GET", agent_path(agent, "datasets"))
    return find_row(dataset, rows, "name", "dataset")["id"]


def dataset_path(client: ArenaClient, agent: str, dataset: str, *parts: str) -> str:
    """The route of one of the agent's datasets, or of its *parts*, from its id or name.

    :param client: The client.
    :param agent: The agent's id.
    :param dataset: The dataset's id or name.
    :param parts: The route's segments under the dataset, if any.
    :return: The path.
    """
    return agent_path(agent, "datasets", dataset_id(client, agent, dataset), *parts)


@datasets_group.command("share")
@click.argument("dataset")
@click.option("--to", "to_agent", required=True, help="The agent to share it with.")
@click.option(
    "--as", "as_name", default=None, help="Name for the dataset in the target agent."
)
@agent_command
@click.pass_obj
def datasets_share(
    settings: Settings, agent: str, dataset: str, to_agent: str, as_name: str | None
) -> None:
    """Share DATASET by link with another agent in your organization without copying data."""
    with arena(settings) as client:
        path = dataset_path(client, agent, dataset, "share")
        body = {"toAgentId": agent_id(client, to_agent), "name": as_name}
        shared = client.request("POST", path, json=body)
    emit_changed_dataset(shared, to_agent)
    print_open(client, body["toAgentId"], "dataset", shared["id"])


@datasets_group.command("unshare")
@click.argument("dataset")
@click.option(
    "--from",
    "from_agent",
    default=None,
    help="Agent to stop sharing the dataset with (default: current agent).",
)
@yes_option
@agent_command
@click.pass_obj
def datasets_unshare(
    settings: Settings, agent: str, dataset: str, from_agent: str | None, yes: bool
) -> None:
    """Stop sharing DATASET with an agent; the owning agent retains it."""
    with arena(settings) as client:
        item_id = dataset_id(client, agent, dataset)
        unshare(client, agent, "datasets", item_id, dataset, from_agent, yes)


VERSION_REF = re.compile(r"(?P<name>.+):v(?P<version>\d+)")


def dataset_ref(client: ArenaClient, agent: str, ref: str) -> tuple[str, int | None]:
    """The dataset ``ref`` names (``NAME``, ``NAME:vN`` or an id) and the version it pins.

    :param client: The client.
    :param agent: The agent's id.
    :param ref: The reference.
    :return: The dataset's id, and the version or ``None`` for the current one.
    :raises ArenaConfigError: No dataset has the name.
    """
    pinned = VERSION_REF.fullmatch(ref)
    name = pinned["name"] if pinned else ref
    return dataset_id(client, agent, name), int(pinned["version"]) if pinned else None


def version_rows(
    client: ArenaClient,
    agent: str,
    ref: str,
    params: dict[str, str | int],
) -> dict:
    """A page of the rows of the version ``ref`` names, each with its split side.

    A search (``key`` or ``q`` in ``params``) asks again from each page's
    ``nextCursor`` until it has ``limit`` rows or the version ends, since one
    request looks at a bounded number of rows.

    :param client: The Arena client.
    :param agent: The agent id.
    :param ref: ``NAME``, ``NAME:vN`` or a dataset id.
    :param params: ``limit``, and ``cursor``, ``key`` or ``q`` when given.
    :return: The rows found, the version's row count and where to go on.
    """
    dataset, version = dataset_ref(client, agent, ref)
    query: dict[str, str | int] = dict(params)
    if version is not None:
        query["version"] = version
    path = agent_path(agent, "datasets", dataset, "rows")
    limit = int(query.get("limit", 20))
    searching = "key" in query or "q" in query
    rows: list[dict] = []
    while True:
        page = client.request("GET", path, params={**query, "limit": limit - len(rows)})
        rows.extend(page["rows"])
        next_cursor = page["nextCursor"]
        if not searching or next_cursor is None or len(rows) >= limit:
            return {**page, "rows": rows}
        query["cursor"] = next_cursor


def display_cell(value: object) -> object:
    """A display row's cell as a table shows it: a conversation as its first user message and its turn count.

    :param value: The cell, as the API gives it.
    :return: What the table shows.
    """
    if not (
        isinstance(value, list) and value and all(isinstance(m, dict) for m in value)
    ):
        return value
    first = next((m for m in value if m.get("role") == "user"), value[0])
    content = first.get("content")
    if isinstance(content, list):
        content = " ".join(
            part["text"]
            for part in content
            if isinstance(part, dict) and isinstance(part.get("text"), str)
        )
    text = content if isinstance(content, str) else ""
    turns = "1 turn" if len(value) == 1 else f"{len(value)} turns"
    return f"{text[:80]} ({turns})"


def emit_display(
    columns: list[dict], rows: list[dict], extra: dict[str, list] | None = None
) -> None:
    """Print rows in the display columns Arena gives a traces dataset, under its headings and in its order.

    :param columns: The reply's ``columns``: each ``key`` and ``heading``.
    :param rows: The rows, keyed by the columns' keys.
    :param extra: Columns after them, by heading, a value per row.
    """
    extra = extra or {}
    headings = [column["heading"] for column in columns]
    table = [
        {
            **{
                column["heading"]: display_cell(row.get(column["key"]))
                for column in columns
            },
            **{heading: values[index] for heading, values in extra.items()},
        }
        for index, row in enumerate(rows)
    ]
    emit_result(table, columns=[*headings, *extra])


@datasets_group.command("versions")
@click.argument("name")
@agent_command
@click.pass_obj
def datasets_versions(settings: Settings, agent: str, name: str) -> None:
    """List versions of dataset NAME (newest first) with each version's held-out split."""
    with arena(settings) as client:
        dataset, _ = dataset_ref(client, agent, name)
        versions = client.request(
            "GET", agent_path(agent, "datasets", dataset, "versions")
        )
    emit_rows(versions, versions, DATASET_VERSION_COLUMNS)


@datasets_group.command("rows")
@click.argument("name")
@click.option(
    "--limit", default=20, show_default=True, help="Number of rows to show (max 100)."
)
@click.option(
    "--cursor",
    default=None,
    help="Pagination cursor to continue from a previous page.",
)
@click.option("--key", default=None, help="Filter to rows matching this row key.")
@click.option(
    "--search",
    default=None,
    help="Filter to rows containing this text (case-insensitive).",
)
@agent_command
@click.pass_obj
def datasets_rows(
    settings: Settings,
    agent: str,
    name: str,
    limit: int,
    cursor: str | None,
    key: str | None,
    search: str | None,
) -> None:
    """List rows of NAME (or NAME:vN) with their split assignment and row key.

    Traces datasets display the same columns as the web app: Received,
    Conversation, Response, Model, Session, Split, and Score (when scored).

    Rows in live traces not yet saved to a file include a state: open while
    the conversation is active, or closed once it has ended. Open rows are
    excluded from training and evals.

    Pagination covers all rows in the version, including recent live traces
    (traffic). When more rows remain, the output prints a --cursor value to
    fetch the next page.
    """
    params: dict[str, str | int] = {
        "limit": limit,
        **given(cursor=cursor, key=key, q=search),
    }
    with arena(settings) as client:
        dataset, version = dataset_ref(client, agent, name)
        page = version_rows(
            client, agent, dataset, {**params, **given(version=version)}
        )
        stored = not page.get("columns") and not json_output_enabled()
        roles = {}
        if stored:
            path = agent_path(agent, "datasets", dataset)
            roles = column_roles(client.request("GET", path))
    if json_output_enabled():
        emit_result(page)
        return
    if page.get("columns"):
        found = page["rows"]
        extra: dict[str, list] = {
            "Row key": [row["rowKey"] for row in found],
            "Pinned": [yes(row["pinned"]) for row in found],
        }
        if any(row.get("state") for row in found):
            extra["State"] = [status(row.get("state")) for row in found]
        emit_display(page["columns"], [row["row"] for row in found], extra)
    else:
        emit_rows(page, page["rows"], stored_row_columns(roles))
    if page["nextCursor"] is not None:
        print_text(f"More rows: --cursor {page['nextCursor']}", err=True)
    print_unsealed_error(page)
    print_left_out(page)


@datasets_group.command("show-row")
@click.argument("name")
@click.argument("key")
@agent_command
@click.pass_obj
def datasets_show_row(settings: Settings, agent: str, name: str, key: str) -> None:
    """Show all rows matching KEY (a session or row content hash) anywhere in NAME.

    Traces datasets render using the web app display columns; pass --json to
    include every turn of each conversation.
    """
    with arena(settings) as client:
        page = version_rows(client, agent, name, {"limit": 100, "key": key})
    if not page["rows"]:
        msg = f"Row {key!r} not found in {name}."
        raise click.ClickException(msg)
    raw = json_output_enabled()
    if page.get("columns") and not raw:
        pinned = {"Pinned": [yes(row["pinned"]) for row in page["rows"]]}
        emit_display(page["columns"], [row["row"] for row in page["rows"]], pinned)
        return
    emit_result(
        [
            {
                **row["row"],
                "side": row["side"] if raw else status(row["side"]),
                "pinned": row["pinned"] if raw else yes(row["pinned"]),
            }
            for row in page["rows"]
        ]
    )


def new_version(
    settings: Settings,
    agent: str,
    name: str,
    body: dict[str, object],
    keys: tuple[str, ...] = (),
) -> None:
    """Save dataset ``name``'s split with ``body``'s changes as its new current version.

    :param settings: The root options.
    :param agent: The agent's id.
    :param name: The dataset's name or id.
    :param body: The new version's changes.
    :param keys: Row keys that must each name a row, or nothing is saved.
    """
    with arena(settings) as client:
        dataset, version = dataset_ref(client, agent, name)
        if version is not None:
            msg = "Changes apply only to the current version; specify the dataset without :vN."
            raise click.ClickException(msg)
        missing = []
        for key in keys:
            page = version_rows(client, agent, dataset, {"limit": 1, "key": key})
            if page["rows"]:
                continue
            if page.get("unsealedError"):
                msg = f"Could not verify whether row {key!r} exists; no changes were made: {printable(page['unsealedError'])}"
                raise click.ClickException(msg)
            missing.append(key)
        if missing:
            msg = (
                f"Row key(s) not found in {name}: {', '.join(map(repr, missing))}. "
                f"No changes were made. Run 'arena agent datasets rows {name}' to list row keys."
            )
            raise click.ClickException(msg)
        created = client.request(
            "POST", agent_path(agent, "datasets", dataset, "versions"), json=body
        )
    emit_change(created, f"Saved {file_heading(created)}.")
    if created["warning"] and not json_output_enabled():
        print_text(created["warning"], err=True)


PIN_STATES = {
    "exclude": "exclude",
    "held-out": "held_out",
    "train": "train",
    "none": None,
}


@datasets_group.command("pin")
@click.argument("name")
@click.argument("keys", nargs=-1, required=True)
@click.option(
    "--state",
    type=click.Choice(list(PIN_STATES)),
    required=True,
    help="Split assignment: exclude (omit from training and evals), held-out (always hold out for evals), train (always include in training), or none (revert to hash-based assignment).",
)
@click.option(
    "--reason", default=None, help="Reason for pinning, stored with each row."
)
@agent_command
@click.pass_obj
def datasets_pin(
    settings: Settings,
    agent: str,
    name: str,
    keys: tuple[str, ...],
    state: str,
    reason: str | None,
) -> None:
    """Pin rows KEY... in dataset NAME to a split side, creating a new dataset version."""
    pinned = PIN_STATES[state]
    overrides = [{"rowKey": key, "state": pinned, "reason": reason} for key in keys]
    # Clearing a pin needs no row: it may be one on a key that never had any.
    new_version(settings, agent, name, {"overrides": overrides}, keys if pinned else ())


@datasets_group.command("split")
@click.argument("name")
@click.option(
    "--fraction",
    type=click.FloatRange(0, 1, max_open=True),
    default=None,
    help="Fraction held out for evals, from 0 to less than 1 (e.g., 0.2 holds out 20% and trains on 80%).",
)
@click.option(
    "--reshuffle",
    is_flag=True,
    help="Assign a new split seed so rows are redistributed across splits.",
)
@click.option(
    "-f",
    "--file",
    "path",
    type=EXISTING_FILE,
    default=None,
    help="YAML file specifying held_out_fraction, reshuffle, and per-key overrides (mutually exclusive with --fraction and --reshuffle).",
)
@agent_command
@click.pass_obj
def datasets_split(
    settings: Settings,
    agent: str,
    name: str,
    fraction: float | None,
    reshuffle: bool,
    path: Path | None,
) -> None:
    """Update NAME's held-out fraction, reshuffle the split, or apply changes from a YAML file, creating a new dataset version.

    The YAML file accepts held_out_fraction, reshuffle, and overrides mapped
    by row key (state: exclude, held_out, train, or null to clear). See the
    "Held-out split" section of the "Upload a dataset" guide for an example.
    """
    flags = fraction is not None or reshuffle
    if path is not None and flags:
        msg = "Pass -f/--file or --fraction/--reshuffle, not both."
        raise click.UsageError(msg)
    if path is None and not flags:
        msg = "Specify --fraction, --reshuffle, or -f/--file."
        raise click.UsageError(msg)
    if path is not None:
        new_version(settings, agent, name, split_file_body(path))
        return
    body: dict[str, object] = {"heldOutFraction": fraction}
    if reshuffle:
        body["reshuffle"] = True
    new_version(settings, agent, name, body)


def refuse_unknown(fields: dict, known: tuple[str, ...], path: Path) -> None:
    """Refuse a field a split file can't set.

    :param fields: A mapping of the file.
    :param known: The fields it takes.
    :param path: The file, for the error.
    :raises click.BadParameter: It has another.
    """
    unknown = [str(field) for field in fields if field not in known]
    if unknown:
        msg = f"{path}: unknown field(s): {', '.join(unknown)}. Allowed fields: {', '.join(known)}."
        raise click.BadParameter(msg, param_hint="-f")


def split_file_body(path: Path) -> dict[str, object]:
    """A new version's body from a split file.

    :param path: The YAML file.
    :return: Its fraction, reshuffle and overrides.
    :raises click.BadParameter: It is not such a file, or has a field it doesn't take.
    """
    document = read_manifest(path)
    refuse_unknown(document, ("held_out_fraction", "reshuffle", "overrides"), path)
    changes = document.get("overrides") or {}
    if not isinstance(changes, dict):
        msg = f"{path}: overrides must map each row key to its state."
        raise click.BadParameter(msg, param_hint="-f")
    for key, change in changes.items():
        if not isinstance(change, dict):
            msg = f"{path}: override for {str(key)!r} must be a mapping, such as {{state: exclude}}."
            raise click.BadParameter(msg, param_hint="-f")
        refuse_unknown(change, ("state", "reason"), path)
    overrides = [
        {
            "rowKey": str(key),
            "state": change.get("state"),
            "reason": change.get("reason"),
        }
        for key, change in changes.items()
    ]
    return {
        "heldOutFraction": document.get("held_out_fraction"),
        "reshuffle": document.get("reshuffle"),
        "overrides": overrides,
    }
