# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""What ``arena agent datasets`` prints (docs/design/af14-760-cli-output.md, "MR 2 in detail", Datasets).

A traces dataset's rows are in ``test_cli_dataset_display``.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from tests.arena_views import (
    AGENT,
    AGENT_VIEW,
    DATASET,
    DATASET_VERSION_VIEW,
    DATASET_VIEW,
    ESCAPED,
    OTHER_AGENT,
    RAW,
)
from tests.test_cli_account_output import FAULTS, Fault, printed
from tests.test_cli_command_cleanup import ROOT, FakeArena, Stream, page, refused, serve
from tests.test_cli_dataset_usage import STATS, USAGE

DATASETS = f"{ROOT}/datasets"
ONE = f"{DATASETS}/{DATASET}"
THIRD_AGENT = "01JA0000000000000000000003"
UNLISTED_AGENT = "01JA0000000000000000000004"
READY_LINES = [
    "name: faq",
    "kind: sft",
    "status: Ready",
    "rows: 12,000",
    "held out: 2,400",
]
WARNING = "It holds out 4 rows; an eval should have 50."
TRACES_METADATA = {
    "schemaVersion": 1,
    "sessionCount": 40,
    "turnCount": 90,
    "trainedTurnCount": 90,
    "modelVersions": [],
    "scoreNames": [],
    "labelScore": None,
    "files": [],
    "toolNames": [],
    "skippedRowCount": 3,
    "skippedRowReasons": [],
    "rejectedRowsStored": 3,
    "lineage": None,
}
ROW = {
    "file": "faq.jsonl",
    "rowInFile": 0,
    "row": {"prompt": "Where is A12?", "reply": "In bay 4."},
    "rowKey": "k1",
    "side": "held_out",
    "pinned": True,
    "state": None,
}


NOT_READY = {"phase": "Pending", "rowCount": None, "heldOutRowCount": None}
PENDING = {**DATASET_VIEW, **NOT_READY}
# What Arena answers a copy to OTHER_AGENT, which is a dataset of its own, and a share with it.
COPIED = {
    **DATASET_VIEW,
    "id": "01JD0000000000000000000002",
    "agentId": OTHER_AGENT,
    "ownerAgentId": OTHER_AGENT,
    "copiedFromDatasetId": DATASET,
}
SHARED = {**DATASET_VIEW, "agentId": OTHER_AGENT}


def condition(status: str, message: str) -> dict[str, Any]:
    """A ``Condition``."""
    return {
        "type": "Checked",
        "status": status,
        "reason": "Checked",
        "message": message,
        "observedGeneration": 1,
        "lastTransitionAt": "2026-12-22T09:25:41Z",
    }


def rows_page(*rows: dict[str, Any], next_cursor: str | None = None) -> dict[str, Any]:
    """A ``DatasetRows`` of a dataset that isn't of traces."""
    return {
        "columns": None,
        "rows": list(rows),
        "total": 500,
        "scanned": 1,
        "nextCursor": next_cursor,
    }


@pytest.fixture
def arena() -> Iterator[FakeArena]:
    fake = FakeArena()
    fake.routes |= {
        ("GET", DATASETS): [DATASET_VIEW],
        ("POST", DATASETS): DATASET_VIEW,
        ("GET", ONE): DATASET_VIEW,
        ("PATCH", ONE): DATASET_VIEW,
        ("PUT", f"{ONE}/file"): DATASET_VIEW,
        ("POST", f"{ONE}/copy"): COPIED,
        ("POST", f"{ONE}/share"): SHARED,
        ("POST", f"{ONE}/retry"): DATASET_VIEW,
        ("GET", f"{ONE}/versions"): [DATASET_VERSION_VIEW],
        ("POST", f"{ONE}/versions"): DATASET_VERSION_VIEW,
        ("GET", f"{ONE}/rows"): rows_page(ROW),
        ("GET", f"{ONE}/usage"): USAGE,
        ("GET", f"{ONE}/preview"): {
            "file": "faq.jsonl",
            "columns": None,
            "rows": [{"prompt": "Where is A12?", "reply": "In bay 4."}],
            "split": [{"rowKey": "k1", "side": "training", "pinned": False}],
        },
    }
    yield from serve(fake)


def datasets(arena: FakeArena, *args: str) -> list[str]:
    """The lines ``agent datasets ARGS`` prints on stdout, once it exits 0."""
    return printed(arena, "agent", "datasets", *args, "--agent", AGENT)


@pytest.fixture(params=["ARENA_AGENT", "saved agent"])
def without_agent_option(
    request: pytest.FixtureRequest, arena: FakeArena
) -> Callable[..., list[str]]:
    """Runs ``agent ARGS`` with the agent set by ``ARENA_AGENT`` or ``agent use``; the lines on stdout."""
    env = {"ARENA_AGENT": AGENT} if request.param == "ARENA_AGENT" else {}
    if not env:
        printed(arena, "agent", "use", AGENT)

    def run(*args: str) -> list[str]:
        result = arena.cli("agent", *args, env=env)
        assert result.exit_code == 0, result.output
        return result.stdout.splitlines()

    return run


@pytest.fixture
def one_row_file(tmp_path: Path) -> str:
    """A JSONL file of one row, which the fake can read as a JSON body."""
    path = tmp_path / "faq.jsonl"
    path.write_text('{"prompt": "a", "reply": "b"}\n', encoding="utf-8")
    return str(path)


# list and show


def test_datasets_list_prints_name_kind_status_rows_and_shared(
    arena: FakeArena,
) -> None:
    importing = {
        **DATASET_VIEW,
        "name": "gsm8k",
        "kind": "reasoning",
        "phase": "Importing",
        "rowCount": None,
    }
    arena.routes[("GET", DATASETS)] = [DATASET_VIEW, importing]

    assert datasets(arena, "list") == [
        "Name\tKind\tStatus\tRows\tShared",
        "faq\tsft\tReady\t12,000\t",
        "gsm8k\treasoning\tImporting\t\t",
    ]
    assert arena.paths() == [("GET", DATASETS)]


def shared_with(*agent_ids: str) -> list[dict[str, str]]:
    """A ``SharedWithView`` for each of ``agent_ids``, which has the dataset as ``team-faq``."""
    return [
        {"agentId": each, "name": "team-faq", "createdAt": "2026-12-22T09:25:41Z"}
        for each in agent_ids
    ]


def shared_cells(arena: FakeArena) -> list[str]:
    """The Shared column of ``datasets list``."""
    header, *rows = [line.split("\t") for line in datasets(arena, "list")]
    assert header[4:] == ["Shared"]
    return [row[4] for row in rows]


def test_datasets_list_names_who_shares_a_dataset_and_who_it_is_shared_with(
    arena: FakeArena,
) -> None:
    """AF14.1050 promise 16: the names, or the id of an agent Arena doesn't list."""
    arena.routes[("GET", DATASETS)] = [
        {**DATASET_VIEW, "ownerAgentId": OTHER_AGENT},
        {**DATASET_VIEW, "sharedWith": shared_with(THIRD_AGENT, OTHER_AGENT)},
        {**DATASET_VIEW, "ownerAgentId": UNLISTED_AGENT},
        DATASET_VIEW,
    ]
    arena.routes[("GET", "agents")] = page(
        {**AGENT_VIEW, "id": OTHER_AGENT, "name": "helpdesk"},
        {**AGENT_VIEW, "id": THIRD_AGENT, "name": "billing"},
    )

    assert shared_cells(arena) == [
        "from helpdesk",
        "with billing, helpdesk",
        f"from {UNLISTED_AGENT}",
        "",
    ]


@FAULTS
def test_datasets_list_prints_agent_ids_when_their_names_cannot_be_read(
    arena: FakeArena, fault: Fault
) -> None:
    """AF14.1050 promise 16."""
    arena.routes[("GET", DATASETS)] = [{**DATASET_VIEW, "ownerAgentId": OTHER_AGENT}]
    arena.routes[("GET", "agents")] = fault

    assert shared_cells(arena) == [f"from {OTHER_AGENT}"]


def test_datasets_list_prints_control_characters_of_an_agents_name_as_escapes(
    arena: FakeArena,
) -> None:
    """AF14.1050 failure spec."""
    arena.routes[("GET", DATASETS)] = [{**DATASET_VIEW, "ownerAgentId": OTHER_AGENT}]
    arena.routes[("GET", "agents")] = page(
        {**AGENT_VIEW, "id": OTHER_AGENT, "name": RAW}
    )

    assert shared_cells(arena) == [f"from {ESCAPED}"]


def test_datasets_list_as_json_does_not_read_the_agents(arena: FakeArena) -> None:
    """AF14.1050 promise 16."""
    listed = [{**DATASET_VIEW, "ownerAgentId": OTHER_AGENT}]
    arena.routes[("GET", DATASETS)] = listed

    result = arena.agent("datasets", "list", json_output=True)

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == listed
    assert arena.paths() == [("GET", DATASETS)]


@pytest.mark.parametrize(
    ("conditions", "status"),
    [
        (["Row 3 has no prompt."], "Failed: Row 3 has no prompt."),
        ([RAW], f"Failed: {ESCAPED}"),
        ([""], "Failed"),
        ([], "Failed"),
    ],
    ids=["message", "control characters", "empty message", "no condition"],
)
def test_datasets_list_says_why_a_dataset_failed(
    arena: FakeArena, conditions: list[str], status: str
) -> None:
    """AF14.1050 promise 16."""
    failed = {
        **DATASET_VIEW,
        "phase": "Failed",
        "conditions": [
            {**condition("False", message), "type": "Ready"} for message in conditions
        ],
    }
    arena.routes[("GET", DATASETS)] = [failed]

    [_, row] = datasets(arena, "list")

    assert row.split("\t")[2] == status


def test_datasets_show_says_why_a_dataset_failed_once(arena: FakeArena) -> None:
    """AF14.1050 promise 16 is for the list: ``show`` has the Problem line for it."""
    failed = {**condition("False", "Row 3 has no prompt."), "type": "Ready"}
    arena.routes[("GET", ONE)] = {
        **DATASET_VIEW,
        "phase": "Failed",
        "conditions": [failed],
    }

    assert datasets(arena, "show", "faq")[2:4] == [
        "status: Failed",
        "problem: Row 3 has no prompt.",
    ]


def test_datasets_show_prints_a_ready_dataset_with_its_id_last(
    arena: FakeArena,
) -> None:
    assert datasets(arena, "show", "faq") == [*READY_LINES, f"id: {DATASET}"]


def test_datasets_show_of_a_failed_dataset_says_every_problem(arena: FakeArena) -> None:
    arena.routes[("GET", ONE)] = {
        **DATASET_VIEW,
        "phase": "Failed",
        "rowCount": None,
        "heldOutRowCount": None,
        "conditions": [
            condition("True", "Uploaded."),
            condition("False", "Row 3 has no prompt."),
            condition("Unknown", "Not counted."),
            condition("False", "Row 9 isn't JSON."),
        ],
    }

    assert datasets(arena, "show", "faq") == [
        "name: faq",
        "kind: sft",
        "status: Failed",
        "problem: Row 3 has no prompt. Row 9 isn't JSON.",
        f"id: {DATASET}",
    ]


@pytest.mark.parametrize("phase", ["Importing", "Validating"])
def test_datasets_show_says_how_far_an_import_is_and_no_problem(
    arena: FakeArena, phase: str
) -> None:
    progress = "Replacing personal data with tags: 1,015 of 15,806 rows"
    arena.routes[("GET", ONE)] = {
        **DATASET_VIEW,
        "phase": phase,
        "conditions": [
            {**condition("False", progress), "type": "Ready", "reason": "Redacting"}
        ],
    }

    lines = datasets(arena, "show", "faq")

    assert lines[2:4] == [f"status: {phase}: {progress}", "rows: 12,000"]


@pytest.mark.parametrize(
    ("skipped", "shown"),
    [
        (
            3,
            [f"skipped rows: 3 (arena agent datasets skipped faq --agent {AGENT})"],
        ),
        (0, []),
    ],
    ids=["some", "none"],
)
def test_datasets_show_counts_the_rows_a_traces_dataset_skipped(
    arena: FakeArena, skipped: int, shown: list[str]
) -> None:
    arena.routes[("GET", ONE)] = {
        **DATASET_VIEW,
        "kind": "traces",
        "metadata": {**TRACES_METADATA, "skippedRowCount": skipped},
    }

    lines = datasets(arena, "show", "faq")

    assert [line for line in lines if line.startswith("skipped rows")] == shown


def test_skipped_rows_suggest_a_command_without_an_agent_nobody_passed(
    arena: FakeArena, without_agent_option: Callable[..., list[str]]
) -> None:
    arena.routes[("GET", ONE)] = {
        **DATASET_VIEW,
        "kind": "traces",
        "metadata": TRACES_METADATA,
    }

    lines = without_agent_option("datasets", "show", "faq")

    assert "skipped rows: 3 (arena agent datasets skipped faq)" in lines


def share_faq(arena: FakeArena, *agent_ids: str) -> None:
    """``faq`` is shared with ``agent_ids``, each of which has it as ``team-faq``."""
    arena.routes[("GET", ONE)] = {
        **DATASET_VIEW,
        "sharedWith": shared_with(*agent_ids),
    }


def test_skipped_rows_written_to_a_pipe_are_arenas_bytes(arena: FakeArena) -> None:
    # Not valid UTF-8, with a line break of each kind and none at the end.
    body = b'{"row": 1, "text": "\xff\xfe\x07 \xc3\xa9"}\r\n{"row": 2}\n\n{"row": 3}'
    arena.routes[("GET", f"{ONE}/skipped-rows")] = Stream(events=[body], path="")

    result = arena.agent("datasets", "skipped", "faq")

    assert result.exit_code == 0, result.output
    assert result.stdout_bytes == body


def test_datasets_show_names_the_agents_it_is_shared_with(arena: FakeArena) -> None:
    share_faq(arena, OTHER_AGENT, THIRD_AGENT)
    arena.routes[("GET", "agents")] = page(
        {**AGENT_VIEW, "id": OTHER_AGENT, "name": "sales"},
        {**AGENT_VIEW, "id": THIRD_AGENT, "name": "billing"},
    )

    assert datasets(arena, "show", DATASET) == [
        *READY_LINES,
        "shared with: sales, billing",
        f"id: {DATASET}",
    ]


@FAULTS
def test_datasets_show_prints_agent_ids_when_their_names_cannot_be_read(
    arena: FakeArena, fault: Fault
) -> None:
    share_faq(arena, OTHER_AGENT)
    arena.routes[("GET", "agents")] = fault

    assert f"shared with: {OTHER_AGENT}" in datasets(arena, "show", DATASET)


def test_datasets_show_as_json_does_not_read_the_agents(arena: FakeArena) -> None:
    share_faq(arena, OTHER_AGENT)

    result = arena.agent("datasets", "show", DATASET, json_output=True)

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == arena.routes[("GET", ONE)]
    assert arena.paths() == [("GET", ONE)]


# upload, import, copy, retry, update and share


def dataset_changes(file: str) -> dict[str, tuple[tuple[str, str], tuple[str, ...]]]:
    """Each command that changes a dataset, with the request whose reply it prints."""
    return {
        "upload": (
            ("PUT", f"{ONE}/file"),
            ("upload", file, "--name", "faq", "--kind", "sft"),
        ),
        "import": (
            ("POST", DATASETS),
            ("import", "openai/gsm8k", "--name", "faq", "--kind", "sft"),
        ),
        "retry": (("POST", f"{ONE}/retry"), ("retry", DATASET)),
        "update": (("PATCH", ONE), ("update", DATASET, "--name", "faq")),
        "copy": (("POST", f"{ONE}/copy"), ("copy", DATASET, "--to", OTHER_AGENT)),
        "share": (("POST", f"{ONE}/share"), ("share", DATASET, "--to", OTHER_AGENT)),
    }


# Each command, the agent whose dataset it leaves, and what its link opens; an update has no link.
CHANGED = pytest.mark.parametrize(
    ("command", "on", "opens"),
    [
        ("upload", AGENT, [DATASET]),
        ("import", AGENT, [DATASET]),
        ("update", AGENT, []),
        ("copy", OTHER_AGENT, [COPIED["id"]]),
        ("share", OTHER_AGENT, [DATASET]),
    ],
)


def links(arena: FakeArena, on: str, opens: list[str]) -> list[str]:
    """The line that links to each dataset ``opens`` of agent ``on``."""
    return [f"Open: {arena.open_url(on, 'dataset', each)}" for each in opens]


@CHANGED
def test_a_changed_dataset_that_is_ready_prints_without_id_or_next_command(
    arena: FakeArena, one_row_file: str, command: str, on: str, opens: list[str]
) -> None:
    _, args = dataset_changes(one_row_file)[command]

    assert datasets(arena, *args) == [*READY_LINES, *links(arena, on, opens)]


@CHANGED
def test_a_changed_dataset_not_ready_yet_names_the_command_that_shows_it(
    arena: FakeArena, one_row_file: str, command: str, on: str, opens: list[str]
) -> None:
    route, args = dataset_changes(one_row_file)[command]
    arena.routes[route] = {**arena.routes[route], **NOT_READY}

    assert datasets(arena, *args) == [
        "name: faq",
        "kind: sft",
        "status: Pending",
        f"Next: arena agent datasets show faq --agent {on}",
        *links(arena, on, opens),
    ]


@pytest.mark.parametrize(
    ("command", "opens"), [("copy", COPIED["id"]), ("share", DATASET)]
)
def test_a_link_to_another_agent_given_by_name_holds_its_id(
    arena: FakeArena, command: str, opens: str
) -> None:
    arena.routes[("GET", "agents")] = page(
        {**AGENT_VIEW, "id": OTHER_AGENT, "name": "sales"}
    )

    lines = datasets(arena, command, DATASET, "--to", "sales")

    assert lines[-1] == f"Open: {arena.open_url(OTHER_AGENT, 'dataset', opens)}"


@pytest.mark.parametrize(
    ("command", "suggested"),
    [
        ("upload", "arena agent datasets show faq"),
        ("import", "arena agent datasets show faq"),
        ("retry", "arena agent datasets show faq"),
        ("update", "arena agent datasets show faq"),
        ("copy", f"arena agent datasets show faq --agent {OTHER_AGENT}"),
        ("share", f"arena agent datasets show faq --agent {OTHER_AGENT}"),
    ],
)
def test_a_changed_dataset_suggests_a_command_without_an_agent_nobody_passed(
    arena: FakeArena,
    without_agent_option: Callable[..., list[str]],
    one_row_file: str,
    command: str,
    suggested: str,
) -> None:
    route, args = dataset_changes(one_row_file)[command]
    arena.routes[route] = PENDING

    assert f"Next: {suggested}" in without_agent_option("datasets", *args)


@pytest.mark.parametrize("phase", ["Failed", "Pending", "Ready"])
def test_retry_says_what_it_retries_and_not_the_failure_it_retries(
    arena: FakeArena, phase: str
) -> None:
    """AF14.1050 promise 7."""
    arena.routes[("POST", f"{ONE}/retry")] = {
        **DATASET_VIEW,
        "phase": phase,
        "conditions": [condition("False", "Row 3 has no prompt.")],
    }

    assert datasets(arena, "retry", DATASET) == [
        "Retrying faq.",
        f"Next: arena agent datasets show faq --agent {AGENT}",
        *links(arena, AGENT, [DATASET]),
    ]


def test_retry_prints_control_characters_of_the_name_as_escapes(
    arena: FakeArena,
) -> None:
    """AF14.1050 failure spec."""
    arena.routes[("POST", f"{ONE}/retry")] = {**DATASET_VIEW, "name": RAW}

    assert datasets(arena, "retry", DATASET)[0] == f"Retrying {ESCAPED}."


def test_a_suggested_command_has_the_agent_as_typed_and_quoted_for_the_shell(
    arena: FakeArena,
) -> None:
    arena.routes[("GET", "agents")] = page({**AGENT_VIEW, "name": "support bot"})
    arena.routes[("POST", f"{ONE}/retry")] = PENDING

    lines = printed(
        arena, "agent", "datasets", "retry", DATASET, "--agent", "support bot"
    )

    assert lines[-2:] == [
        "Next: arena agent datasets show faq --agent 'support bot'",
        f"Open: {arena.open_url(AGENT, 'dataset', DATASET)}",
    ]


def test_a_changed_dataset_that_failed_has_no_next_command(
    arena: FakeArena, one_row_file: str
) -> None:
    route, args = dataset_changes(one_row_file)["upload"]
    arena.routes[route] = {
        **DATASET_VIEW,
        "phase": "Failed",
        "rowCount": None,
        "heldOutRowCount": None,
        "conditions": [condition("False", "Row 3 has no prompt.")],
    }

    assert datasets(arena, *args) == [
        "name: faq",
        "kind: sft",
        "status: Failed",
        "problem: Row 3 has no prompt.",
        f"Open: {arena.open_url(AGENT, 'dataset', DATASET)}",
    ]


# preview, versions, pin and split


def test_datasets_preview_says_the_file_on_stderr(arena: FakeArena) -> None:
    result = arena.agent("datasets", "preview", DATASET)

    assert result.exit_code == 0, result.output
    assert result.stdout.splitlines() == ["prompt\treply", "Where is A12?\tIn bay 4."]
    assert "From faq.jsonl." in result.stderr.splitlines()


def with_columns(*columns: tuple[str, str | None]) -> dict[str, Any]:
    """A DatasetView whose ``columnStats`` has ``columns``, each a name and a role."""
    stats = [
        {**STATS["columns"][0], "name": name, "role": role} for name, role in columns
    ]
    return {**DATASET_VIEW, "columnStats": {**STATS, "columns": stats}}


@pytest.mark.parametrize(
    ("columns", "sent", "shown"),
    [
        (
            [("reply", "target"), ("topic", None), ("id", None), ("ask", "prompt")],
            ["zone", "extra", "id", "reply", "topic", "ask"],
            ["ask", "reply", "topic", "id", "zone", "extra"],
        ),
        (
            [("a", "answer"), ("level", None), ("q", "question")],
            ["level", "a", "q"],
            ["q", "a", "level"],
        ),
        (
            [("worse", "rejected"), ("better", "chosen"), ("ask", "prompt")],
            ["worse", "better", "ask"],
            ["ask", "better", "worse"],
        ),
        (
            [("id", None), ("functions", "tools"), ("chat", "messages")],
            ["id", "functions", "chat"],
            ["chat", "functions", "id"],
        ),
    ],
    ids=["prompt and target", "reasoning", "preference", "conversation"],
)
def test_datasets_preview_puts_the_columns_it_reads_first(
    arena: FakeArena,
    columns: list[tuple[str, str | None]],
    sent: list[str],
    shown: list[str],
) -> None:
    """AF14.1050 promise 17: by role, then as in ``columnStats``, then as sent."""
    arena.routes[("GET", ONE)] = with_columns(*columns)
    arena.routes[("GET", f"{ONE}/preview")] = {
        "file": "faq.jsonl",
        "columns": None,
        "rows": [{name: f"the {name}" for name in sent}],
        "split": None,
    }

    assert datasets(arena, "preview", DATASET) == [
        "\t".join(shown),
        "\t".join(f"the {name}" for name in shown),
    ]


def test_datasets_preview_prints_a_column_the_first_row_lacks(
    arena: FakeArena,
) -> None:
    """AF14.1050 promise 17: every row's columns, in role order."""
    arena.routes[("GET", ONE)] = with_columns(
        ("topic", None), ("reply", "target"), ("ask", "prompt")
    )
    arena.routes[("GET", f"{ONE}/preview")] = {
        "file": "faq.jsonl",
        "columns": None,
        "rows": [
            {"topic": "bays", "ask": "Where is A12?"},
            {"topic": "bays", "reply": "In bay 4.", "ask": "And A13?"},
        ],
        "split": None,
    }

    assert datasets(arena, "preview", DATASET) == [
        "ask\treply\ttopic",
        "Where is A12?\t\tbays",
        "And A13?\tIn bay 4.\tbays",
    ]


def test_datasets_rows_of_a_version_ask_for_that_version(arena: FakeArena) -> None:
    datasets(arena, "rows", "faq:v3")

    [query] = arena.gets(f"{ONE}/rows")
    assert query["version"] == "3"


@pytest.mark.parametrize("command", ["preview", "rows"])
def test_preview_and_rows_read_the_dataset_once(arena: FakeArena, command: str) -> None:
    """AF14.1050 promise 17."""
    arena.routes[("GET", ONE)] = with_columns(("prompt", "prompt"), ("reply", "target"))

    datasets(arena, command, "faq")

    assert arena.paths().count(("GET", ONE)) == 1


@pytest.mark.parametrize("command", ["preview", "rows"])
def test_preview_and_rows_as_json_do_not_read_the_dataset(
    arena: FakeArena, command: str
) -> None:
    """AF14.1050 promise 17."""
    result = arena.agent("datasets", command, "faq", json_output=True)

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == arena.routes[("GET", f"{ONE}/{command}")]
    assert ("GET", ONE) not in arena.paths()


def test_datasets_versions_print_each_split_and_its_warning(arena: FakeArena) -> None:
    first = {
        **DATASET_VERSION_VIEW,
        "reference": "faq:v1",
        "heldOutFraction": 0.05,
        "heldOutRows": 4,
        "heldOutRowsEstimated": True,
        "overrideCount": 1,
        "splitChanged": False,
        "isCurrent": False,
        "createdAt": "2026-12-17T07:19:41Z",
        "warning": WARNING,
    }
    arena.routes[("GET", f"{ONE}/versions")] = [DATASET_VERSION_VIEW, first]

    assert datasets(arena, "versions", "faq") == [
        "Version\tCurrent\tHeld out\tSessions\tPins\tSplit changed\tCreated\tWarning",
        "faq:v2\tyes\t20%, 81 rows\t\t3\tyes\t2026-12-22 09:25\t",
        f"faq:v1\t\t5%, about 4 rows\t\t1\t\t2026-12-17 07:19\t{WARNING}",
    ]


def test_datasets_versions_of_traces_count_sessions(arena: FakeArena) -> None:
    arena.routes[("GET", f"{ONE}/versions")] = [
        {
            **DATASET_VERSION_VIEW,
            "heldOutRows": 8,
            "heldOutRowsEstimated": True,
            "sessions": {"total": 40, "training": 32, "heldOut": 8},
        }
    ]
    arena.routes[("GET", DATASETS)] = [{**DATASET_VIEW, "kind": "traces"}]

    [_, version] = datasets(arena, "versions", "faq")

    assert version.split("\t")[2:4] == [
        "20%, about 8 sessions",
        "40 (about 32 training, 8 held out)",
    ]


def test_a_dataset_version_not_counted_yet_prints_its_fraction_alone(
    arena: FakeArena,
) -> None:
    arena.routes[("GET", f"{ONE}/versions")] = [
        {**DATASET_VERSION_VIEW, "heldOutRows": None}
    ]

    [_, version] = datasets(arena, "versions", "faq")

    assert version.split("\t")[2] == "20%"


def test_a_dataset_version_without_pins_counts_zero(arena: FakeArena) -> None:
    arena.routes[("GET", f"{ONE}/versions")] = [
        {**DATASET_VERSION_VIEW, "overrideCount": 0}
    ]

    [_, version] = datasets(arena, "versions", "faq")

    assert version.split("\t")[4] == "0"


@pytest.mark.parametrize(
    "args",
    [
        ("pin", "faq", "k1", "--state", "exclude"),
        ("split", "faq", "--fraction", "0.2"),
    ],
    ids=["pin", "split"],
)
@pytest.mark.parametrize("warning", [None, WARNING], ids=["quiet", "warned"])
def test_pin_and_split_name_the_new_version_and_warn_on_stderr(
    arena: FakeArena, args: tuple[str, ...], warning: str | None
) -> None:
    arena.routes[("POST", f"{ONE}/versions")] = {
        **DATASET_VERSION_VIEW,
        "warning": warning,
    }

    result = arena.agent("datasets", *args)

    assert result.exit_code == 0, result.output
    assert result.stdout == "Saved faq:v2 (current).\n"
    assert (WARNING in result.stderr) is (warning is not None)


# rows, usage and stats


def test_datasets_rows_print_key_side_pin_and_first_message(arena: FakeArena) -> None:
    trained = {
        **ROW,
        "rowKey": "k2",
        "side": "training",
        "pinned": False,
        "row": {"prompt": "Hi", "reply": "Hello"},
    }
    arena.routes[("GET", f"{ONE}/rows")] = rows_page(ROW, trained)

    assert datasets(arena, "rows", "faq") == [
        "Key\tSide\tPinned\tState\tFirst message",
        "k1\tHeld out\tyes\t\tWhere is A12?",
        "k2\tTraining\t\t\tHi",
    ]


@pytest.mark.parametrize("role", ["target", "answer"])
def test_datasets_rows_print_the_answer_after_the_first_message(
    arena: FakeArena, role: str
) -> None:
    """AF14.1050 promise 17."""
    arena.routes[("GET", ONE)] = with_columns(("prompt", "prompt"), ("reply", role))

    assert datasets(arena, "rows", "faq") == [
        "Key\tSide\tPinned\tState\tFirst message\tAnswer",
        "k1\tHeld out\tyes\t\tWhere is A12?\tIn bay 4.",
    ]


def test_datasets_rows_cut_a_long_answer_as_the_first_message(
    arena: FakeArena,
) -> None:
    """AF14.1050 promise 17: at 80 characters."""
    arena.routes[("GET", ONE)] = with_columns(("prompt", "prompt"), ("reply", "target"))
    text = "x" * 200
    arena.routes[("GET", f"{ONE}/rows")] = rows_page(
        {**ROW, "row": {"prompt": text, "reply": text}}
    )

    [_, row] = datasets(arena, "rows", "faq")

    messages = row.split("\t")[4:]
    assert messages == [messages[0]] * 2
    assert "x" * 70 in messages[0]
    assert len(messages[0]) <= 80


@pytest.mark.parametrize(
    ("sent", "first_message"),
    [
        (
            {
                "answer": "3 * 4 = 12 #### 12",
                "question": "Ann packs 3 boxes of 4 pens. How many pens is that?",
            },
            "Ann packs 3 boxes of 4 pens. How many pens is that?",
        ),
        ({"answer": "3 * 4 = 12 #### 12"}, ""),
    ],
    ids=["answer sent first", "no question"],
)
def test_datasets_rows_never_show_the_answer_as_the_first_message(
    arena: FakeArena, sent: dict[str, str], first_message: str
) -> None:
    """AF14.1050 promise 17."""
    arena.routes[("GET", ONE)] = with_columns(
        ("answer", "answer"), ("question", "question")
    )
    arena.routes[("GET", f"{ONE}/rows")] = rows_page({**ROW, "row": sent})

    header, row = [line.split("\t") for line in datasets(arena, "rows", "faq")]

    assert header[4:] == ["First message", "Answer"]
    assert row[4:] == [first_message, "3 * 4 = 12 #### 12"]


def test_datasets_rows_of_preferences_show_the_prompt_and_no_answer(
    arena: FakeArena,
) -> None:
    """AF14.1050 promise 17: the first message by role, though Arena sends ``chosen`` first."""
    arena.routes[("GET", ONE)] = with_columns(
        ("chosen", "chosen"), ("prompt", "prompt"), ("rejected", "rejected")
    )
    sent = {"chosen": "In bay 4.", "prompt": "Where is A12?", "rejected": "No idea."}
    arena.routes[("GET", f"{ONE}/rows")] = rows_page({**ROW, "row": sent})

    assert datasets(arena, "rows", "faq") == [
        "Key\tSide\tPinned\tState\tFirst message",
        "k1\tHeld out\tyes\t\tWhere is A12?",
    ]


def test_datasets_rows_with_more_to_come_say_so_on_stderr(arena: FakeArena) -> None:
    arena.routes[("GET", f"{ONE}/rows")] = rows_page(ROW, next_cursor="0.1.0")

    result = arena.agent("datasets", "rows", "faq")

    assert result.exit_code == 0, result.output
    assert "More rows: --cursor 0.1.0" in result.stderr.splitlines()
    assert "--cursor" not in result.stdout


@pytest.mark.parametrize(
    ("side", "pinned", "shown"),
    [("held_out", True, ["Held out", "yes"]), ("training", False, ["Training", ""])],
)
def test_datasets_show_row_ends_with_its_side_and_pin(
    arena: FakeArena, side: str, pinned: bool, shown: list[str]
) -> None:
    found = {**ROW, "side": side, "pinned": pinned}
    arena.routes[("GET", f"{ONE}/rows")] = rows_page(found)

    [header, row] = datasets(arena, "show-row", "faq", "k1")

    assert header.lower().split("\t") == ["prompt", "reply", "side", "pinned"]
    assert row.split("\t") == ["Where is A12?", "In bay 4.", *shown]


def test_datasets_usage_prints_runs_and_evals(arena: FakeArena) -> None:
    assert datasets(arena, "usage", "faq") == [
        "What\tName\tStatus\tVersion\tCreated\tID",
        "run\tlive run\tRunning\tv2\t2026-12-11 10:00\t01JR0000000000000000000001",
        "eval\t\tSucceeded\tv2\t2026-12-11 11:00\t01JE0000000000000000000001",
    ]


STATS_HEADER = (
    "Column\tRole\tValues\tEmpty\tShortest\tLongest\tMean length\tMost common"
)


def test_datasets_stats_print_each_column(arena: FakeArena) -> None:
    prompt = {
        "name": "prompt",
        "role": "prompt",
        "valueCount": 12000,
        "nullCount": 2,
        "minChars": 4,
        "maxChars": 1500,
        "meanChars": 40.0,
        "topValues": None,
    }
    topic = {**STATS["columns"][0], "meanChars": 5.4}
    stats = {**STATS, "columns": [prompt, topic]}
    arena.routes[("GET", ONE)] = {**DATASET_VIEW, "columnStats": stats}

    assert datasets(arena, "stats", "faq") == [
        STATS_HEADER,
        "prompt\tprompt\t12,000\t2\t4\t1,500\t40\t",
        "topic\t\t11\t1\t4\t5\t5\tmaths (6), code (5)",
    ]


def test_datasets_stats_of_traces_then_print_each_model_version(
    arena: FakeArena,
) -> None:
    version = "01JV0000000000000000000001"
    served = [{"modelVersion": version, "sessions": 1200, "rows": 1500}]
    arena.routes[("GET", ONE)] = {
        **DATASET_VIEW,
        "kind": "traces",
        "metadata": TRACES_METADATA,
        "columnStats": {**STATS, "modelVersions": served},
    }

    lines = [line for line in datasets(arena, "stats", "faq") if line]

    assert lines[0] == STATS_HEADER
    assert lines[2:] == ["Model version\tSessions\tRows", f"{version}\t1,200\t1,500"]


# Control characters

CONTROL_COMMANDS = {
    "list": ("GET", DATASETS),
    "show": ("GET", ONE),
    "rows": ("GET", f"{ONE}/rows"),
    "show-row": ("GET", f"{ONE}/rows"),
    "preview": ("GET", f"{ONE}/preview"),
}


def with_control_characters(arena: FakeArena, command: str) -> tuple[str, ...]:
    """Put ``RAW`` in what ``datasets COMMAND`` prints; the command's arguments."""
    row = {"prompt": RAW, "reply": "Hello"}
    named = {**DATASET_VIEW, "name": RAW}
    arena.routes[CONTROL_COMMANDS[command]] = {
        "list": [named],
        "show": named,
        "rows": rows_page({**ROW, "row": row}),
        "show-row": rows_page({**ROW, "row": row}),
        "preview": {"file": "faq.jsonl", "columns": None, "rows": [row], "split": None},
    }[command]
    return {
        "list": ("list",),
        "rows": ("rows", "faq"),
        "show-row": ("show-row", "faq", "k1"),
    }.get(command, (command, DATASET))


@pytest.mark.parametrize("output", ["compact", "table"])
@pytest.mark.parametrize("command", CONTROL_COMMANDS)
def test_control_characters_from_arena_print_as_escapes(
    arena: FakeArena, command: str, output: str
) -> None:
    args = with_control_characters(arena, command)

    lines = printed(
        arena, "--output", output, "agent", "datasets", *args, "--agent", AGENT
    )

    assert [line for line in lines if ESCAPED in line]
    assert not [line for line in lines if RAW in line]


@pytest.mark.parametrize("output", ["compact", "table"])
def test_control_characters_in_a_warning_print_as_escapes_on_stderr(
    arena: FakeArena, output: str
) -> None:
    arena.routes[("POST", f"{ONE}/versions")] = {**DATASET_VERSION_VIEW, "warning": RAW}
    split = ("datasets", "split", "faq", "--fraction", "0.2")

    result = arena.cli("--output", output, "agent", *split, "--agent", AGENT)

    assert result.exit_code == 0, result.output
    assert ESCAPED in result.stderr


@pytest.mark.parametrize("output", ["compact", "table"])
def test_control_characters_in_arenas_error_print_as_escapes_on_stderr(
    arena: FakeArena, output: str
) -> None:
    refusal = {"error": "forbidden", "description": RAW}
    arena.routes[("GET", ONE)] = lambda _query: (403, refusal)

    result = arena.cli(
        "--output", output, "agent", "datasets", "show", DATASET, "--agent", AGENT
    )

    assert result.exit_code == 1, result.output
    assert ESCAPED in result.stderr


@pytest.mark.parametrize("output", ["compact", "table", "json"])
def test_control_characters_in_a_failed_uploads_clean_up_error_print_as_escapes(
    arena: FakeArena,
    one_row_file: str,
    caplog: pytest.LogCaptureFixture,
    output: str,
) -> None:
    arena.routes[("PUT", f"{ONE}/file")] = refused
    arena.routes[("DELETE", ONE)] = lambda _query: (
        403,
        {"error": "forbidden", "description": RAW},
    )
    _, args = dataset_changes(one_row_file)["upload"]

    result = arena.cli("--output", output, "agent", "datasets", *args, "--agent", AGENT)

    assert result.exit_code == 1, result.output
    assert "Not allowed here." in result.stderr
    # The CLI logs this one, and its log goes to stderr; pytest takes the log here.
    assert [message for message in caplog.messages if ESCAPED in message]


def test_a_compact_cell_has_one_space_for_line_breaks_beside_an_escape(
    arena: FakeArena,
) -> None:
    text = "Hi\r\n\tthere\x1b[2J"
    row = {**ROW, "row": {"prompt": text, "reply": "Hello"}}
    arena.routes[("GET", f"{ONE}/rows")] = rows_page(row)

    [_, shown] = datasets(arena, "show-row", "faq", "k1")

    assert shown.split("\t")[0] == r"Hi there\x1b[2J"


@pytest.mark.parametrize("command", ["list", "show", "preview"])
def test_json_keeps_control_characters_as_arena_sent_them(
    arena: FakeArena, command: str
) -> None:
    args = with_control_characters(arena, command)

    result = arena.agent("datasets", *args, json_output=True)

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == arena.routes[CONTROL_COMMANDS[command]]


# Failures


@pytest.mark.parametrize(
    ("args", "route"),
    [
        (("list",), ("GET", DATASETS)),
        (("show", DATASET), ("GET", ONE)),
        (("import", "a/b", "--name", "b", "--kind", "sft"), ("POST", DATASETS)),
        (("retry", DATASET), ("POST", f"{ONE}/retry")),
        (("update", DATASET, "--name", "b"), ("PATCH", ONE)),
        (("copy", DATASET, "--to", OTHER_AGENT), ("POST", f"{ONE}/copy")),
        (("share", DATASET, "--to", OTHER_AGENT), ("POST", f"{ONE}/share")),
        (("preview", DATASET), ("GET", f"{ONE}/preview")),
        (("versions", "faq"), ("GET", f"{ONE}/versions")),
        (("split", "faq", "--fraction", "0.2"), ("POST", f"{ONE}/versions")),
        (("rows", "faq"), ("GET", f"{ONE}/rows")),
        (("usage", DATASET), ("GET", f"{ONE}/usage")),
        (("stats", DATASET), ("GET", ONE)),
    ],
    ids=lambda value: value[0] if value[0].islower() else "",
)
def test_a_failed_request_prints_arenas_error_and_nothing_on_stdout(
    arena: FakeArena, args: tuple[str, ...], route: tuple[str, str]
) -> None:
    arena.routes[route] = refused

    result = arena.agent("datasets", *args)

    assert result.exit_code == 1, result.output
    assert "Not allowed here." in result.stderr
    assert result.stdout == ""


# --json


@pytest.mark.parametrize(
    ("args", "route"),
    [
        (("list",), ("GET", DATASETS)),
        (("show", DATASET), ("GET", ONE)),
        (("import", "a/b", "--name", "b", "--kind", "sft"), ("POST", DATASETS)),
        (("retry", DATASET), ("POST", f"{ONE}/retry")),
        (("update", DATASET, "--name", "b"), ("PATCH", ONE)),
        (("copy", DATASET, "--to", OTHER_AGENT), ("POST", f"{ONE}/copy")),
        (("share", DATASET, "--to", OTHER_AGENT), ("POST", f"{ONE}/share")),
        (("preview", DATASET), ("GET", f"{ONE}/preview")),
        (("usage", DATASET), ("GET", f"{ONE}/usage")),
    ],
    ids=lambda value: value[0] if value[0].islower() else "",
)
def test_json_is_arenas_reply_from_one_request(
    arena: FakeArena, args: tuple[str, ...], route: tuple[str, str]
) -> None:
    result = arena.agent("datasets", *args, json_output=True)

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == arena.routes[route]
    assert arena.paths() == [route]


# AF14.1390: a copy Arena named itself


def test_a_copy_arena_had_to_rename_says_how_to_choose_the_name(
    arena: FakeArena,
) -> None:
    arena.routes[("POST", f"{ONE}/copy")] = {**COPIED, "name": "faq 2"}

    lines = datasets(arena, "copy", DATASET, "--to", OTHER_AGENT)

    assert any("faq 2" in line and "--as" in line for line in lines)
