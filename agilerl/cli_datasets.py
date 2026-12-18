# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""The agent's datasets: upload, import, preview, share, copy, and each version's held-out split."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import click
import httpx
import yaml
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
    agent_path,
    arena,
    call,
    confirm,
    emit_page,
    window_options,
    yes_option,
)
from agilerl.cli_data import EXISTING_FILE
from agilerl.client import ArenaClient, JsonValue
from agilerl.exceptions import ArenaAPIError
from agilerl.output import emit_result, held_out_shown, json_output_enabled

DATASET_KINDS = ("traces", "sft", "preference", "reasoning")
# The largest file one request takes; a larger one goes in parts.
SINGLE_UPLOAD_LIMIT_BYTES = 50 * 1024 * 1024
# Part URLs asked for at once, as many as an upload's start gives.
PART_URL_BATCH = 64
MB = 1024 * 1024
# A range copy of the live traces seals them first, which Arena waits up to 50 s for.
COPY_TIMEOUT_SECONDS = 75.0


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
        msg = f"not JSON: {exc}"
        raise click.BadParameter(msg, param_hint="--columns") from exc
    if not isinstance(columns, dict):
        msg = "must be a JSON object"
        raise click.BadParameter(msg, param_hint="--columns")
    return columns


@click.group("datasets")
def datasets_group() -> None:
    """The agent's datasets: its live traces dataset (traffic), uploads, Hugging Face imports and copies. DATASET is a name or an id."""


@datasets_group.command("list")
@agent_command
@click.pass_obj
def datasets_list(settings: Settings, agent: str) -> None:
    """List the agent's datasets."""
    with arena(settings) as client:
        datasets = client.request("GET", agent_path(agent, "datasets"))
    emit_result(datasets, columns=["name", "kind", "source", "phase", "rowCount", "id"])


@datasets_group.command("show")
@click.argument("dataset")
@agent_command
@click.pass_obj
def datasets_show(settings: Settings, agent: str, dataset: str) -> None:
    """Show DATASET."""
    with arena(settings) as client:
        emit_result(client.request("GET", dataset_path(client, agent, dataset)))


@datasets_group.command("upload")
@click.argument("path", type=EXISTING_FILE)
@click.option("--name", required=True, help="The dataset's name.")
@click.option(
    "--kind", type=click.Choice(DATASET_KINDS), required=True, help="What its rows are."
)
@click.option(
    "--columns",
    default=None,
    help='Column roles as JSON, e.g. \'{"prompt": "question"}\'; not for traces.',
)
@click.option("--description", default=None, help="What the dataset holds.")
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
    with arena(settings) as client:
        dataset = client.request("POST", agent_path(agent, "datasets"), json=body)
        dataset_path = agent_path(agent, "datasets", dataset["id"])
        try:
            uploaded = upload_dataset_file(client, dataset_path, path)
        except BaseException:
            if clean_up(client, "DELETE", dataset_path):
                error_console.print(
                    f"Deleted dataset {dataset['id']}: its file didn't upload."
                )
            raise
    emit_result(uploaded)


def upload_dataset_file(
    client: ArenaClient, dataset_path: str, path: Path
) -> JsonValue:
    """Send PATH as the dataset's file: in one request up to 50 MB, else in parts.

    A failed upload in parts is aborted, so the store keeps none of them.

    :param client: The client.
    :param dataset_path: The dataset's route.
    :param path: The file.
    :return: The dataset.
    """
    size = path.stat().st_size
    if size <= SINGLE_UPLOAD_LIMIT_BYTES:
        return client.request(
            "PUT",
            f"{dataset_path}/file",
            params={"fileName": path.name},
            content=path.read_bytes(),
        )
    upload = client.request(
        "POST", f"{dataset_path}/uploads", json={"fileName": path.name, "size": size}
    )
    names = {"fileName": upload["fileName"], "uploadId": upload["uploadId"]}
    try:
        parts = send_parts(client, dataset_path, upload, path, size)
        return client.request(
            "POST", f"{dataset_path}/uploads/complete", json={**names, "parts": parts}
        )
    except BaseException:
        clean_up(client, "POST", f"{dataset_path}/uploads/abort", names)
        raise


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
    show_progress = not json_output_enabled()
    if show_progress:
        error_console.print(
            f"Uploading {escape(path.name)} ({size / MB:.0f} MB) in {len(parts)} parts."
        )
    with path.open("rb") as file:
        for index, part in enumerate(parts):
            number = part["partNumber"]
            if number not in urls:
                batch = parts[index : index + PART_URL_BATCH]
                request = {
                    "fileName": upload["fileName"],
                    "uploadId": upload["uploadId"],
                    "size": size,
                    "partNumbers": [p["partNumber"] for p in batch],
                }
                renewed = client.request(
                    "POST", f"{dataset_path}/uploads/part-urls", json=request
                )
                urls.update({p["partNumber"]: p["url"] for p in renewed["parts"]})
            chunk = file.read(part["size"])
            etag = put_part(client, upload["partDelivery"], urls[number], chunk)
            sent.append({"partNumber": number, "etag": etag})
            bytes_sent += part["size"]
            if show_progress:
                error_console.print(
                    f"Sent part {number} of {len(parts)} "
                    f"({bytes_sent / MB:.0f} of {size / MB:.0f} MB)."
                )
    return sent


def put_part(client: ArenaClient, delivery: str, url: str, body: bytes) -> str:
    """PUT one part where the upload's parts go and return its ``ETag``.

    :param client: The client.
    :param delivery: ``presigned``: ``url`` goes straight to the store and
        takes no credentials. ``api``: ``url`` is a path on Arena's API.
    :param url: The part's URL.
    :param body: The part's bytes.
    :return: The part's ``ETag``.
    :raises ArenaAPIError: If the part didn't upload.
    """
    if delivery == "api":
        part = httpx.URL(url)
        response = client.send(
            "PUT",
            f"{client.base_url}{part.path}",
            params=dict(part.params),
            content=body,
        )
        return response.headers["ETag"]
    try:
        response = client.http.put(url, content=body)
    except httpx.HTTPError as exc:
        msg = f"Could not reach the store: {exc}"
        raise ArenaAPIError(msg) from exc
    if response.is_error:
        msg = f"The store refused a part: HTTP {response.status_code}."
        raise ArenaAPIError(msg, status_code=response.status_code)
    return response.headers["ETag"]


def clean_up(
    client: ArenaClient, method: str, path: str, body: object | None = None
) -> bool:
    """Undo what a failed upload left; a failure here is printed, so the upload's own error is the one raised.

    :param client: The client.
    :param method: HTTP method.
    :param path: Path under ``/api``.
    :param body: JSON body.
    :return: Whether it was undone.
    """
    try:
        client.request(method, path, json=body)
    except ArenaAPIError as exc:
        error_console.print(
            f"Couldn't clean up after the failed upload: {escape(str(exc))}"
        )
        return False
    return True


@datasets_group.command("import")
@click.argument("hf_dataset_id")
@click.option("--name", required=True, help="The dataset's name.")
@click.option(
    "--kind", type=click.Choice(DATASET_KINDS), required=True, help="What its rows are."
)
@click.option("--config", "hf_config", default=None, help="The Hugging Face config.")
@click.option("--split", default=None, help="One split; default: all of them.")
@click.option("--columns", default=None, help="Column roles as JSON; not for traces.")
@click.option("--description", default=None, help="What the dataset holds.")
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
    call(settings, "POST", agent_path(agent, "datasets"), json=body)


@datasets_group.command("archive")
@click.argument("dataset")
@yes_option
@agent_command
@click.pass_obj
def datasets_archive(settings: Settings, agent: str, dataset: str, yes: bool) -> None:
    """Archive DATASET."""
    with arena(settings) as client:
        path = dataset_path(client, agent, dataset)
        confirm(f"Archive dataset {dataset}?", yes)
        client.request("DELETE", path)
    console.print(f"Archived {dataset}.")


@datasets_group.command("update")
@click.argument("dataset")
@click.option("--name", default=None, help="The dataset's new name.")
@click.option(
    "--description", default=None, help="Its new description; blank clears it."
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
        emit_result(client.request("PATCH", path, json=body))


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
    """Show ready DATASET's first rows."""
    with arena(settings) as client:
        path = dataset_path(client, agent, dataset, "preview")
        preview = client.request("GET", path, params={"limit": limit})
    if preview.get("columns") and not json_output_enabled():
        emit_display(preview["columns"], preview["rows"])
    else:
        emit_page(preview, "rows")
    if not json_output_enabled():
        console.print(f"From {preview['file']}.")
        print_unsealed_error(preview)


def print_unsealed_error(page: dict) -> None:
    """Say why a page of the live traces holds only the sealed rows, when it does.

    :param page: A ``preview`` or ``rows`` reply.
    """
    # Arena's text, never Rich markup. Older Arenas don't send the field.
    if page.get("unsealedError"):
        error_console.print(escape(page["unsealedError"]))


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
    """Download the rows DATASET's traces import skipped, as JSONL: one row, file, reason and data per line."""
    with arena(settings) as client:
        path = dataset_path(client, agent, dataset, "skipped-rows")
        rows = client.send("GET", path).content
    if output is None:
        click.echo(rows, nl=False)
        return
    output.write_bytes(rows)
    if not json_output_enabled():
        console.print(f"Wrote {output}.")


@datasets_group.command("copy")
@click.argument("dataset")
@click.option("--to", "to_agent", required=True, help="The agent to copy it to.")
@click.option("--as", "as_name", default=None, help="The copy's name for that agent.")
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
    """Copy DATASET to another agent of your organization (TO is its id or name).

    --from and --until copy only the conversations that started in that range
    of a traces dataset. A copy of the live traces is fixed: it doesn't grow.
    """
    with arena(settings) as client:
        path = dataset_path(client, agent, dataset, "copy")
        body = given(toAgentId=agent_id(client, to_agent), name=as_name, window=window)
        emit_result(
            client.request("POST", path, json=body, min_timeout=COPY_TIMEOUT_SECONDS)
        )


@datasets_group.command("retry")
@click.argument("dataset")
@agent_command
@click.pass_obj
def datasets_retry(settings: Settings, agent: str, dataset: str) -> None:
    """Check or import DATASET again after it failed."""
    with arena(settings) as client:
        emit_result(
            client.request("POST", dataset_path(client, agent, dataset, "retry"))
        )


@datasets_group.command("usage")
@click.argument("dataset")
@agent_command
@click.pass_obj
def datasets_usage(settings: Settings, agent: str, dataset: str) -> None:
    """List the training runs and evaluations that use DATASET, newest first."""
    with arena(settings) as client:
        usage = client.request("GET", dataset_path(client, agent, dataset, "usage"))
    if json_output_enabled():
        emit_result(usage)
        return
    rows = [{"kind": "run", **run} for run in usage["runs"]] + [
        {"kind": "eval", **evaluation} for evaluation in usage["evals"]
    ]
    emit_result(
        rows,
        columns=["kind", "id", "name", "phase", "ended", "datasetVersion", "createdAt"],
    )


@datasets_group.command("stats")
@click.argument("dataset")
@agent_command
@click.pass_obj
def datasets_stats(settings: Settings, agent: str, dataset: str) -> None:
    """Show what each column of DATASET's rows holds, counted when they were checked."""
    with arena(settings) as client:
        stats = client.request("GET", dataset_path(client, agent, dataset))[
            "columnStats"
        ]
    if json_output_enabled():
        emit_result(stats)
        return
    if stats is None:
        console.print(
            "No column stats: its rows are not checked yet, or it is made of traces Arena saved."
        )
        return
    rows = [
        {
            **column,
            "topValues": ", ".join(
                f"{value['value']} ({value['rows']})"
                for value in column["topValues"] or []
            ),
        }
        for column in stats["columns"]
    ]
    emit_result(
        rows,
        columns=[
            "name",
            "role",
            "valueCount",
            "nullCount",
            "minChars",
            "maxChars",
            "meanChars",
            "topValues",
        ],
    )
    if stats["modelVersions"]:
        emit_result(
            stats["modelVersions"], columns=["modelVersion", "sessions", "rows"]
        )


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
@click.option("--as", "as_name", default=None, help="Its name for that agent.")
@agent_command
@click.pass_obj
def datasets_share(
    settings: Settings, agent: str, dataset: str, to_agent: str, as_name: str | None
) -> None:
    """Share DATASET by link with another agent of your organization; nothing is copied."""
    with arena(settings) as client:
        path = dataset_path(client, agent, dataset, "share")
        body = {"toAgentId": agent_id(client, to_agent), "name": as_name}
        emit_result(client.request("POST", path, json=body))


@datasets_group.command("unshare")
@click.argument("dataset")
@click.option(
    "--from",
    "from_agent",
    default=None,
    help="The agent to stop sharing it with; default: this agent.",
)
@yes_option
@agent_command
@click.pass_obj
def datasets_unshare(
    settings: Settings, agent: str, dataset: str, from_agent: str | None, yes: bool
) -> None:
    """Stop sharing DATASET with an agent; its owner keeps it."""
    confirm(
        f"Stop sharing {dataset} with {from_agent or agent}? That agent loses access.",
        yes,
    )
    with arena(settings) as client:
        linked = agent if from_agent is None else agent_id(client, from_agent)
        path = agent_path(
            linked, "datasets", dataset_id(client, agent, dataset), "link"
        )
        client.request("DELETE", path)
    console.print(f"Unshared {dataset}.")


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


# Columns that key a traces row: ids, not text to show.
ROW_KEY_COLUMNS = ("split_key", "session_id")


def first_user_text(row: dict) -> str:
    """The row's first user message, else its first text cell, cut to a table cell."""
    messages = row.get("messages")
    if isinstance(messages, str):
        messages = json.loads(messages)
    for message in messages or []:
        if message.get("role") == "user" and isinstance(message.get("content"), str):
            return message["content"][:80]
    return next(
        (
            cell[:80]
            for column, cell in row.items()
            if isinstance(cell, str) and column not in ROW_KEY_COLUMNS
        ),
        "",
    )


@datasets_group.command("versions")
@click.argument("name")
@agent_command
@click.pass_obj
def datasets_versions(settings: Settings, agent: str, name: str) -> None:
    """List dataset NAME's versions, newest first, each with its held-out split."""
    with arena(settings) as client:
        dataset, _ = dataset_ref(client, agent, name)
        versions = client.request(
            "GET", agent_path(agent, "datasets", dataset, "versions")
        )
    if not json_output_enabled():
        versions = [
            {
                **held_out_shown(version),
                "sessions": session_split_text(version["sessions"]),
            }
            for version in versions
        ]
    emit_result(
        versions,
        columns=[
            "reference",
            "heldOutFraction",
            "heldOutRows",
            "sessions",
            "overrideCount",
            "splitChanged",
            "isCurrent",
            "createdAt",
            "warning",
        ],
    )


def session_split_text(split: dict | None) -> str | None:
    """A version's session split as one table cell.

    :param split: The version's ``sessions``, or ``None``.
    :return: Its text, or ``None``.
    """
    if split is None:
        return None
    return (
        f"{split['total']} (about {split['training']} training, "
        f"{split['heldOut']} held out)"
    )


@datasets_group.command("rows")
@click.argument("name")
@click.option(
    "--limit", default=20, show_default=True, help="Rows to show, at most 100."
)
@click.option("--cursor", default=None, help="Go on from where a page ended.")
@click.option("--key", default=None, help="Only the rows of this row key.")
@click.option(
    "--search", default=None, help="Only rows containing this text, ignoring case."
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
    """List the rows of NAME (or NAME:vN) with the side of the split each is on and its key.

    A traces dataset's rows show in the columns Arena gives it, the same as
    the web app's: Received, Conversation, Response, Model, Session, Split,
    and Score when it has scores. The stored rows are in its export.

    A row of the live traces not yet saved to a file has a state: open while
    its conversation goes on, closed once it has ended. Training and evals
    leave open rows out.

    Pages run across all of the version's rows, and on the live traces
    (traffic) the newest calls too; a page that is not the last prints the
    --cursor that goes on.
    """
    params: dict[str, str | int] = {
        "limit": limit,
        **given(cursor=cursor, key=key, q=search),
    }
    with arena(settings) as client:
        page = version_rows(client, agent, name, params)
    if json_output_enabled():
        emit_result(page)
        return
    if page.get("columns"):
        found = page["rows"]
        extra: dict[str, list] = {
            "Row key": [row["rowKey"] for row in found],
            "Pinned": [row["pinned"] for row in found],
        }
        if any(row.get("state") for row in found):
            extra["State"] = [row.get("state") for row in found]
        emit_display(page["columns"], [row["row"] for row in found], extra)
    else:
        print_stored_rows(page)
    if page["nextCursor"] is not None:
        console.print(f"More rows: --cursor {page['nextCursor']}")
    print_unsealed_error(page)


def print_stored_rows(page: dict) -> None:
    """Print a page of rows as stored, for a dataset with no display columns, with each row's key and split side.

    :param page: A ``rows`` reply.
    """
    rows = [
        {
            "key": found["rowKey"],
            "side": found["side"],
            "pinned": found["pinned"],
            "state": found.get("state"),
            "first message": first_user_text(found["row"]),
        }
        for found in page["rows"]
    ]
    emit_result(rows, columns=["key", "side", "pinned", "state", "first message"])


@datasets_group.command("show-row")
@click.argument("name")
@click.argument("key")
@agent_command
@click.pass_obj
def datasets_show_row(settings: Settings, agent: str, name: str, key: str) -> None:
    """Show the rows keyed KEY (a session, or one row's content hash) in NAME, wherever they are.

    A traces dataset's rows show in its display columns, as in the web app;
    --json gives every turn of each conversation.
    """
    with arena(settings) as client:
        page = version_rows(client, agent, name, {"limit": 100, "key": key})
    if not page["rows"]:
        msg = f"No row {key!r} in {name}."
        raise click.ClickException(msg)
    if page.get("columns") and not json_output_enabled():
        pinned = {"Pinned": [row["pinned"] for row in page["rows"]]}
        emit_display(page["columns"], [row["row"] for row in page["rows"]], pinned)
        return
    emit_result(
        [
            {**row["row"], "side": row["side"], "pinned": row["pinned"]}
            for row in page["rows"]
        ]
    )


def new_version(
    settings: Settings, agent: str, name: str, body: dict[str, object]
) -> None:
    """Save dataset ``name``'s split with ``body``'s changes as its new current version."""
    with arena(settings) as client:
        dataset, version = dataset_ref(client, agent, name)
        if version is not None:
            msg = "Changes apply to the current version: name the dataset without :vN."
            raise click.ClickException(msg)
        created = client.request(
            "POST", agent_path(agent, "datasets", dataset, "versions"), json=body
        )
    emit_result(created if json_output_enabled() else held_out_shown(created))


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
    help="exclude: out of training and evals; held-out: always held out for evals; train: always trained on; none: the side its hash gives.",
)
@click.option("--reason", default=None, help="Why, kept with each row.")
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
    """Pin rows KEY... of NAME to one side of its split, as a new version."""
    pinned = PIN_STATES[state]
    overrides = [{"rowKey": key, "state": pinned, "reason": reason} for key in keys]
    new_version(settings, agent, name, {"overrides": overrides})


@datasets_group.command("split")
@click.argument("name")
@click.option(
    "--fraction",
    type=click.FloatRange(0, 1, max_open=True),
    default=None,
    help="The fraction held out for evals (0.2 holds out 20%, training on 80%).",
)
@click.option("--reshuffle", is_flag=True, help="Pick a new seed: rows change sides.")
@click.option(
    "-f",
    "--file",
    "path",
    type=EXISTING_FILE,
    default=None,
    help="YAML: held_out_fraction, reshuffle, and overrides by row key; instead of the flags.",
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
    """Change NAME's held-out fraction, reshuffle it, or apply a file of changes, as a new version.

    The file sets held_out_fraction, reshuffle, and overrides keyed by row
    key (state: exclude, held_out, train or null to clear). The "Held-out
    split" section of the "Upload a dataset" guide has an example.
    """
    flags = fraction is not None or reshuffle
    if path is not None and flags:
        msg = "Give -f or --fraction and --reshuffle, not both."
        raise click.UsageError(msg)
    if path is None and not flags:
        msg = "Give --fraction, --reshuffle or -f."
        raise click.UsageError(msg)
    if path is not None:
        new_version(settings, agent, name, split_file_body(path))
        return
    body: dict[str, object] = {"heldOutFraction": fraction}
    if reshuffle:
        body["reshuffle"] = True
    new_version(settings, agent, name, body)


def split_file_body(path: Path) -> dict[str, object]:
    """A new version's body from a split file.

    :param path: The YAML file.
    :return: Its fraction, reshuffle and overrides.
    """
    document = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    overrides = [
        {
            "rowKey": str(key),
            "state": change.get("state"),
            "reason": change.get("reason"),
        }
        for key, change in (document.get("overrides") or {}).items()
    ]
    return {
        "heldOutFraction": document.get("held_out_fraction"),
        "reshuffle": document.get("reshuffle"),
        "overrides": overrides,
    }
