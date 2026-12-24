# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""How ``arena`` chooses between table, compact and JSON output, and how it draws each (docs/design/af14-760-cli-output.md)."""

from __future__ import annotations

import io
import json
import os
import re
import subprocess
import sys
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import click
import pytest
from click.testing import CliRunner
from rich.console import Console

from agilerl import console
from agilerl.cli import main
from agilerl.config import mark_welcomed
from agilerl.manifest_flags import bundled_schema
from agilerl.upgrade import offer_upgrade
from tests.arena_views import (
    AGENT_DETAIL,
    ESCAPED,
    RAW,
    RUN_DETAIL,
    RUN_QUOTE,
    RUN_VIEW,
    SUITE_RUN,
    SUITE_RUN_VIEW,
)
from tests.test_cli_command_cleanup import (
    AGENT,
    CLUSTER,
    DATASET,
    ROOT,
    RUN,
    FakeArena,
    Stream,
    serve,
)

ORGS = [
    {
        "id": "01J5XCT7M8BY7RK8RBMRHZNXQ0",
        "name": "AgileRL",
        "longName": None,
        "organizationType": "Enterprise",
        "role": "Admin",
        "isCurrent": True,
        "archivedAt": None,
        "storageClusterId": None,
    },
    {
        "id": "01KN1Z8M0TA2CRK58PJ6K696T8",
        "name": "michael@agilerl.com",
        "longName": None,
        "organizationType": "Payg",
        "role": "Owner",
        "isCurrent": False,
        "archivedAt": None,
        "storageClusterId": None,
    },
]
ORG_LIST = ("org", "list")
ORGS_COMPACT = [
    "Name\tRole\tPlan\tCurrent",
    "AgileRL\tAdmin\tEnterprise\tyes",
    "michael@agilerl.com\tOwner\tPay as you go\t",
]
ORGS_TABLE = [
    "Name                 Role   Plan           Current",
    "AgileRL              Admin  Enterprise     yes",
    "michael@agilerl.com  Owner  Pay as you go",
]
USER = {
    "pid": "868d5fae-5bf0-4000-8000-000000000001",
    "id": "01KN1Z8M1JAS8BESSZ00000000",
    "firstName": "Michael",
    "lastName": "Doherty",
    "email": "michael@agilerl.com",
    "emailVerified": True,
    "username": "michael@agilerl.com",
    "emailAlertPreferences": {"lowCredit": True},
    "roles": [],
    "completedOnboarding": True,
    "analyticsConsent": True,
}
BOX = re.compile("[\u2500-\u257f]")
# Wider than any terminal here, so it wraps unless the output is compact.
LONG = " ".join(f"word{n}" for n in range(60))


@pytest.fixture
def arena() -> Iterator[FakeArena]:
    server = FakeArena()
    server.routes[("GET", "users/me/orgs")] = ORGS
    server.routes[("GET", "users/me")] = USER
    yield from serve(server)


# Written after the command's last output, which never holds it.
END = b"\0"
Terminal = Callable[..., str]


@pytest.fixture
def terminal(arena: FakeArena) -> Terminal:
    """Runs ``arena ARGS`` with stdout on a real terminal and returns what it drew."""

    def run(
        *args: str,
        columns: int = 100,
        env: dict[str, str] | None = None,
        first_run: bool = False,
    ) -> str:
        if not first_run:
            mark_welcomed()
        ours, theirs = os.openpty()
        settings = {
            **arena.env(),
            "ARENA_JSON": None,
            "TERM": "xterm-256color",
            "COLUMNS": str(columns),
            "NO_COLOR": None,
            "FORCE_COLOR": None,
            **(env or {}),
        }
        with ThreadPoolExecutor(1) as pool, open(theirs, "w") as stdout:
            drawn = pool.submit(read_to_end, ours)
            with (
                CliRunner().isolation(env=settings, color=True) as (_, stderr, _),
                redirect_stdout(stdout),
            ):
                # The shared console picks its colours when it is made: here, before there was a terminal.
                made = console.__dict__
                console.__dict__ = Console(soft_wrap=True).__dict__
                try:
                    main.main(args, prog_name="arena")
                except SystemExit as exited:
                    code = exited.code
                finally:
                    console.__dict__ = made
                    stdout.flush()
                    os.write(theirs, END)
            text = drawn.result().decode()
        os.close(ours)
        assert code == 0, stderr.getvalue().decode()
        return text.replace("\r\n", "\n")

    return run


def read_to_end(terminal_fd: int) -> bytes:
    """Everything drawn before ``END``, read as it comes: a terminal holds little unread."""
    drawn = b""
    while not drawn.endswith(END):
        drawn += os.read(terminal_fd, 65536)
    return drawn.removesuffix(END)


def plain(drawn: str) -> list[str]:
    """The lines without their styles and trailing spaces."""
    text = re.sub(r"\x1b\[[0-9;]*m", "", drawn)
    return [line.rstrip() for line in text.splitlines()]


# Choosing the output.


def test_a_pipe_gets_compact_output(arena: FakeArena) -> None:
    result = arena.cli(*ORG_LIST)

    assert result.exit_code == 0, result.output
    assert result.stdout.splitlines() == ORGS_COMPACT


def test_org_list_marks_an_archived_organization_after_its_name(
    arena: FakeArena,
) -> None:
    archived = {**ORGS[1], "name": "old-lab", "archivedAt": "2026-12-01T10:00:00Z"}
    arena.routes[("GET", "users/me/orgs")] = [ORGS[0], archived]

    result = arena.cli(*ORG_LIST)

    assert result.exit_code == 0, result.output
    names = [line.split("\t")[0] for line in result.stdout.splitlines()]
    assert names == ["Name", "AgileRL", "old-lab (archived)"]


def test_a_terminal_gets_a_table(terminal: Terminal) -> None:
    assert plain(terminal(*ORG_LIST)) == ORGS_TABLE


def test_arena_output_compact_beats_the_terminal(terminal: Terminal) -> None:
    drawn = terminal(*ORG_LIST, env={"ARENA_OUTPUT": "compact"})

    assert drawn.splitlines() == ORGS_COMPACT


def test_the_first_run_welcome_is_not_shown_with_compact_output(
    terminal: Terminal,
) -> None:
    drawn = terminal(*ORG_LIST, env={"ARENA_OUTPUT": "compact"}, first_run=True)

    assert drawn.splitlines() == ORGS_COMPACT


def test_output_table_draws_a_table_into_a_pipe(arena: FakeArena) -> None:
    result = arena.cli("--output", "table", *ORG_LIST)

    assert result.exit_code == 0, result.output
    assert plain(result.stdout) == ORGS_TABLE


def test_arena_output_table_draws_a_table_into_a_pipe(arena: FakeArena) -> None:
    result = arena.cli(*ORG_LIST, env={"ARENA_OUTPUT": "table"})

    assert result.exit_code == 0, result.output
    assert plain(result.stdout) == ORGS_TABLE


@pytest.mark.parametrize(
    ("options", "env"),
    [
        (("--output", "json"), {}),
        ((), {"ARENA_OUTPUT": "json"}),
        (("--json", "--output", "json"), {}),
        (("--json",), {"ARENA_OUTPUT": "compact"}),
        ((), {"ARENA_JSON": "1", "ARENA_OUTPUT": "compact"}),
        (("--output", "json"), {"ARENA_OUTPUT": "table"}),
    ],
    ids=[
        "--output",
        "ARENA_OUTPUT",
        "both flags",
        "--json over ARENA_OUTPUT",
        "ARENA_JSON over ARENA_OUTPUT",
        "--output over ARENA_OUTPUT",
    ],
)
def test_json_is_chosen(
    arena: FakeArena, options: tuple[str, ...], env: dict[str, str]
) -> None:
    result = arena.cli(*options, *ORG_LIST, env=env)

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == ORGS


@pytest.mark.parametrize("name", ["ARENA_OUTPUT", "ARENA_JSON"])
def test_output_compact_beats_the_environment(arena: FakeArena, name: str) -> None:
    env = {name: "1" if name == "ARENA_JSON" else "json"}

    result = arena.cli("--output", "compact", *ORG_LIST, env=env)

    assert result.exit_code == 0, result.output
    assert result.stdout.splitlines() == ORGS_COMPACT


@pytest.mark.parametrize(
    ("options", "env"),
    [(("--output", "wide"), {}), ((), {"ARENA_OUTPUT": "wide"})],
    ids=["--output", "ARENA_OUTPUT"],
)
def test_an_unknown_output_is_refused_with_the_three_choices(
    arena: FakeArena, options: tuple[str, ...], env: dict[str, str]
) -> None:
    result = arena.cli(*options, *ORG_LIST, env=env)

    assert result.exit_code == 2, result.output
    assert "wide" in result.stderr
    for choice in ("table", "compact", "json"):
        assert choice in result.stderr
    assert arena.calls == []


@pytest.mark.parametrize("output", ["table", "compact"])
def test_json_with_another_output_is_a_usage_error(
    arena: FakeArena, output: str
) -> None:
    result = arena.cli("--json", "--output", output, *ORG_LIST)

    assert result.exit_code == 2, result.output
    assert "--json" in result.stderr
    assert "No such option" not in result.stderr
    assert arena.calls == []


def test_output_after_the_command_says_where_it_goes(arena: FakeArena) -> None:
    result = arena.cli(*ORG_LIST, "--output", "json")

    assert result.exit_code == 2
    assert "--output must be placed before the command" in " ".join(
        result.stderr.split()
    )
    assert arena.calls == []


# Drawing.


def test_a_compact_object_is_one_lower_case_label_and_value_a_line(
    arena: FakeArena,
) -> None:
    result = arena.cli("whoami")

    assert result.exit_code == 0, result.output
    assert result.stdout.splitlines()[:3] == [
        "name: Michael Doherty",
        "email: michael@agilerl.com",
        "organization: AgileRL (Admin)",
    ]


def test_a_table_object_aligns_its_values_two_spaces_after_the_longest_label(
    arena: FakeArena,
) -> None:
    result = arena.cli("--output", "table", "whoami")

    assert result.exit_code == 0, result.output
    assert plain(result.stdout)[:3] == [
        "Name          Michael Doherty",
        "Email         michael@agilerl.com",
        "Organization  AgileRL (Admin)",
    ]


@pytest.mark.parametrize(
    ("command", "route", "reply", "kind"),
    [
        (
            ("runs", "show", RUN),
            f"{ROOT}/training-runs/{RUN}",
            {**RUN_DETAIL, "phase": "Failed", "failureReason": LONG},
            "run",
        ),
        (
            ("eval-runs", "show", SUITE_RUN),
            f"{ROOT}/eval-suite-runs/{SUITE_RUN}",
            {
                **SUITE_RUN_VIEW,
                "model": {**SUITE_RUN_VIEW["model"], "displayName": LONG},
            },
            "eval-run",
        ),
    ],
    ids=["runs show", "eval-runs show"],
)
def test_the_lines_around_a_link_wider_than_the_terminal_keep_to_its_width(
    arena: FakeArena,
    terminal: Terminal,
    command: tuple[str, ...],
    route: str,
    reply: dict[str, object],
    kind: str,
) -> None:
    """CL6 of docs/design/af14-1100-cli-web-links.md."""
    arena.routes[("GET", route)] = reply

    drawn = terminal("agent", *command, "--agent", AGENT, columns=80)

    # The evals of an eval run are a list of their own, after a blank line.
    *lines, link = drawn.split("\n\n")[0].splitlines()
    url = arena.open_url(AGENT, kind, command[-1])
    column = link.index(url)
    assert link == "Open".ljust(column) + url
    assert [line for line in lines if len(line) > 80 or line != line.rstrip()] == []
    first, *rest = [line for line in lines if "word" in line]
    assert rest
    assert [line[:column].strip() for line in rest] == [""] * len(rest)
    assert " ".join(line[column:] for line in [first, *rest]).endswith(LONG)


@pytest.mark.parametrize("space", ["\t", "\n", "\r\n", "\t\n\n\t"])
def test_tabs_and_line_breaks_in_a_compact_cell_are_one_space(
    arena: FakeArena, space: str
) -> None:
    arena.routes[("GET", "harnesses")] = [
        {"name": "aider", "description": f"Edits{space}code"}
    ]

    result = arena.cli("harnesses", "list")

    assert result.exit_code == 0, result.output
    assert result.stdout == "Name\tVersion\tDescription\naider\t\tEdits code\n"


def test_tabs_and_line_breaks_in_a_compact_objects_value_are_one_space(
    arena: FakeArena,
) -> None:
    arena.routes[("GET", "users/me")] = {**USER, "firstName": "Michael\n\tJohn"}

    result = arena.cli("whoami")

    assert result.exit_code == 0, result.output
    assert result.stdout.splitlines()[0] == "name: Michael John Doherty"


def test_a_long_compact_value_is_not_wrapped_on_a_terminal(
    arena: FakeArena, terminal: Terminal
) -> None:
    arena.routes[("GET", "harnesses")] = [{"name": "aider", "description": LONG}]

    drawn = terminal("--output", "compact", "harnesses", "list", columns=60)

    assert drawn.splitlines() == [
        "Name\tVersion\tDescription",
        f"aider\t\t{LONG}",
    ]


def test_a_long_refusal_and_its_field_error_are_a_compact_line_each(
    arena: FakeArena,
) -> None:
    arena.routes[("GET", "harnesses")] = lambda _query: (
        422,
        {
            "error": "invalid",
            "description": f"Nothing was saved. {LONG}",
            "errors": [{"path": "metadata.judge.provider", "message": LONG}],
        },
    )

    result = arena.cli("harnesses", "list", env={"COLUMNS": "80"})

    assert result.exit_code == 1
    assert result.stderr.splitlines() == [
        f"Error: Invalid request (422): Nothing was saved. {LONG}",
        f"  metadata.judge.provider: {LONG}",
    ]


def field_error(path: str, message: str) -> dict[str, str]:
    """A ``ValidationError``."""
    return {"path": path, "message": message}


@pytest.mark.parametrize(
    ("description", "errors", "lines"),
    [
        (
            "Nothing was saved.",
            [field_error("reduced.training.batch_size", "It is too large.")],
            ["Nothing was saved.", "  training.batch_size: It is too large."],
        ),
        (
            "Nothing was saved.",
            [field_error("steps", "Set reduced.dataset or reduced.environment.")],
            ["Nothing was saved.", "  steps: Set dataset or environment."],
        ),
        (
            "The batch was reduced. Set reduced.steps too.",
            [],
            ["The batch was reduced. Set steps too."],
        ),
        (
            "reduced.dataset isn't set, so reduced.steps can't be used.",
            [],
            ["dataset isn't set, so steps can't be used."],
        ),
        (
            "There is no dataset my-reduced.v2.",
            [],
            ["There is no dataset my-reduced.v2."],
        ),
        (
            "Nothing was saved.",
            [
                field_error("reduced.steps", "Too few."),
                field_error("metadata.reduced.size", "Too small."),
            ],
            [
                "Nothing was saved.",
                "  steps: Too few.",
                "  metadata.reduced.size: Too small.",
            ],
        ),
    ],
    ids=[
        "path",
        "field message",
        "message",
        "between apostrophes",
        "longer word",
        "only at the start",
    ],
)
def test_an_error_names_a_manifest_field_without_reduced(
    arena: FakeArena, description: str, errors: list[dict[str, str]], lines: list[str]
) -> None:
    """AF14.1050 promise 4."""
    refusal = {"error": "invalid", "description": description, "errors": errors}
    arena.routes[("GET", "harnesses")] = lambda _query: (422, refusal)

    result = arena.cli("harnesses", "list")

    assert result.exit_code == 1
    first, *rest = lines
    assert result.stderr.splitlines() == [
        f"Error: Invalid request (422): {first}",
        *rest,
    ]


@pytest.mark.parametrize("name", ["reduced.v2", "my reduced.v2"])
@pytest.mark.parametrize("quote", ['"', "'", "`"], ids=["double", "single", "backtick"])
def test_an_error_keeps_reduced_in_a_quoted_name(
    arena: FakeArena, quote: str, name: str
) -> None:
    """AF14.1050 promise 4 is about a field's path, not what the user named."""
    description = f"There is no dataset {quote}{name}{quote}."
    refusal = {"error": "invalid", "description": description, "errors": []}
    arena.routes[("GET", "harnesses")] = lambda _query: (422, refusal)

    result = arena.cli("harnesses", "list")

    assert result.exit_code == 1
    assert result.stderr.splitlines() == [
        f"Error: Invalid request (422): {description}"
    ]


def test_json_keeps_the_field_errors_as_arena_sent_them(arena: FakeArena) -> None:
    """AF14.1050 promise 4."""
    errors = [field_error("reduced.steps", "Set reduced.steps.")]
    refusal = {"error": "invalid", "description": "No.", "errors": errors}
    arena.routes[("GET", "harnesses")] = lambda _query: (422, refusal)

    result = arena.cli("harnesses", "list", json_output=True)

    assert result.exit_code == 1
    assert json.loads(result.stderr)["errors"] == errors


@pytest.mark.parametrize(
    ("description", "errors", "others"),
    [
        ("steps: Too few.", [field_error("steps", "Too few.")], []),
        ("Pick a body.", [field_error("", "Pick a body.")], []),
        (
            "steps: Too few.",
            [field_error("steps", "Too few."), field_error("name", "Too long.")],
            ["  name: Too long."],
        ),
    ],
    ids=["alone", "no path", "among others"],
)
def test_a_field_error_that_is_the_message_is_not_listed_again(
    arena: FakeArena,
    description: str,
    errors: list[dict[str, str]],
    others: list[str],
) -> None:
    """AF14.1050 promise 5."""
    refusal = {"error": "invalid", "description": description, "errors": errors}
    arena.routes[("GET", "harnesses")] = lambda _query: (422, refusal)

    result = arena.cli("harnesses", "list")

    assert result.exit_code == 1
    assert result.stderr.splitlines() == [
        f"Error: Invalid request (422): {description}",
        *others,
    ]


@pytest.mark.slow  # A fresh process imports the whole CLI, over 1 s on a busy machine.
def test_a_logged_warning_is_one_line_with_its_text_as_it_is() -> None:
    """Rule 7. A child process, as conftest takes the CLI's log handler off in this one."""
    markup = "[bold]x[/bold]"
    script = (
        "import logging, sys, agilerl.cli\n"
        "for text in sys.argv[1:]: logging.getLogger('agilerl').warning('%s', text)"
    )

    result = subprocess.run(
        [sys.executable, "-c", script, LONG, markup],
        env={**os.environ, "COLUMNS": "80"},
        capture_output=True,
        text=True,
        check=True,
    )

    assert result.stdout == ""
    long_line, markup_line = result.stderr.splitlines()
    assert long_line.endswith(LONG)
    assert markup_line.endswith(markup)


METHODS = {
    "input": {"kind": "sft", "id": DATASET, "name": "faq"},
    "methods": [
        {"trainingType": "supervised", "offered": True, "reason": None},
        {
            "trainingType": "distillation",
            "offered": False,
            "reason": "Arena has turned it off.",
        },
    ],
}


ON_AGENT = ("--agent", AGENT)


@pytest.mark.parametrize(
    ("args", "said"),
    [
        ((), "org: AgileRL"),
        (("agent", "runs", "stop", RUN, *ON_AGENT), "Stopping support-cispo."),
        (
            ("agent", "train", "-f", "MANIFEST", "--quote", *ON_AGENT),
            "ok: manifest is valid.",
        ),
        (("agent", "train", "methods", "--dataset", "faq", *ON_AGENT), "supervised"),
    ],
    ids=["bare arena", "runs stop", "train --quote", "train methods"],
)
def test_compact_on_a_terminal_has_no_colour_codes(
    arena: FakeArena,
    terminal: Terminal,
    tmp_path: Path,
    args: tuple[str, ...],
    said: str,
) -> None:
    manifest = tmp_path / "run.yaml"
    manifest.write_text(
        "training_type: reinforcement\nenvironment: gsm\ncompute: hosted\n",
        encoding="utf-8",
    )
    runs = f"{ROOT}/training-runs"
    arena.routes |= {
        ("GET", "schemas/training"): bundled_schema("training"),
        ("POST", f"{runs}/validate"): {"ok": True, "errors": [], "warnings": []},
        ("POST", "compute/fit"): [],
        ("POST", f"{runs}/quote"): RUN_QUOTE,
        ("POST", f"{runs}/{RUN}/stop"): RUN_VIEW,
        ("GET", f"{runs}/methods"): METHODS,
    }

    drawn = terminal(
        *(str(manifest) if arg == "MANIFEST" else arg for arg in args),
        env={"ARENA_OUTPUT": "compact"},
    )

    assert said in drawn
    assert "\x1b" not in drawn


def test_a_long_table_value_wraps_to_the_terminal(
    arena: FakeArena, terminal: Terminal
) -> None:
    arena.routes[("GET", "harnesses")] = [{"name": "aider", "description": LONG}]

    lines = plain(terminal("harnesses", "list", columns=60))

    assert lines[0] == "Name   Version  Description"
    assert max(len(line) for line in lines) <= 60
    assert " ".join(" ".join(lines[1:]).split()) == f"aider {LONG}"


def test_a_table_too_wide_for_the_terminal_keeps_every_word_whole(
    arena: FakeArena, terminal: Terminal
) -> None:
    name = "nvidia/Llama-3.5-Nemotron-Super-VL-120B-Instruct"
    description = "Understands screenshots, documentation and conversations"
    arena.routes[("GET", "harnesses")] = [{"name": name, "description": description}]

    drawn = "\n".join(plain(terminal("harnesses", "list", columns=40)))

    assert set(drawn.split()) >= {name, *description.split()}
    assert "\u2026" not in drawn


def test_a_multi_line_table_cell_is_as_wide_as_its_longest_line(
    arena: FakeArena, terminal: Terminal
) -> None:
    full = [f"node-{letter} is full" for letter in "abcde"]
    arena.routes[("GET", f"clusters/{CLUSTER}/health")] = {
        "reportedAt": "2026-12-22T09:25:41Z",
        "checks": [
            {
                "id": "node_inventory",
                "title": "Capacity",
                "status": "failing",
                "message": "\n".join(["Nodes:", *full]),
                "fix": "Add a node.",
            }
        ],
        "cilium": None,
        "report": {},
    }

    lines = plain(terminal("clusters", "health", CLUSTER))

    assert lines == [
        "Check     Status   Message         Fix",
        "Capacity  failing  Nodes:          Add a node.",
        *(f"                   {line}" for line in full),
    ]


def test_a_table_on_a_terminal_has_a_bold_header(terminal: Terminal) -> None:
    header = terminal(*ORG_LIST).splitlines()[0]

    assert re.match(r"\x1b\[(?:[0-9]+;)*1(?:;[0-9]+)*m *Name", header), repr(header)


def test_an_empty_list_prints_no_results(arena: FakeArena) -> None:
    arena.routes[("GET", "harnesses")] = []

    result = arena.cli("harnesses", "list")

    assert result.exit_code == 0, result.output
    assert result.stdout == "No results.\n"


def test_runs_logs_in_a_pipe_prints_each_log_line_on_its_own(
    arena: FakeArena,
) -> None:
    logs = ["step 1 loss 0.9", "Error: out of memory", "step 2 loss 0.8"]
    arena.routes[("GET", f"{ROOT}/training-runs/{RUN}/logs")] = {
        "logs": "\n".join(logs),
        "truncated": False,
    }

    result = arena.agent("runs", "logs", RUN)

    assert result.exit_code == 0, result.output
    printed = result.stdout.splitlines()
    assert [line for line in printed if "Error" in line] == ["Error: out of memory"]
    assert [line for line in printed if "step 2" in line] == ["step 2 loss 0.8"]


# Bare ``arena``.


def test_bare_arena_in_a_pipe_prints_its_rows_then_the_next_step_without_a_box(
    arena: FakeArena,
) -> None:
    result = arena.cli()

    assert result.exit_code == 0, result.output
    lines = result.stdout.splitlines()
    assert lines[:2] == ["signed in: michael@agilerl.com", "org: AgileRL"]
    assert lines[2].startswith("server: 127.0.0.1")
    assert not BOX.search(result.stdout)
    step = lines.index("Next: create or select an agent")
    assert [line.strip() for line in lines[step + 1 : step + 3]] == [
        "arena agent create -f agent.yaml",
        "arena agent use NAME",
    ]


def test_bare_arena_on_a_terminal_keeps_its_box(terminal: Terminal) -> None:
    drawn = "\n".join(plain(terminal()))

    assert BOX.search(drawn)
    assert "Next: create or select an agent" in drawn


# Control characters in what a terminal shows of a file or a reply.


def test_a_chat_reply_on_a_terminal_prints_control_characters_as_escapes(
    arena: FakeArena, terminal: Terminal
) -> None:
    arena.routes[("GET", ROOT)] = {**AGENT_DETAIL, "url": arena.url}
    arena.routes[("POST", "/v1/chat/completions")] = {
        "choices": [{"message": {"role": "assistant", "content": f"{RAW}\n\tbye"}}]
    }

    drawn = terminal(
        *("agent", "chat", "hello", "--key", "ar_agent_test", "--agent", AGENT)
    )

    assert ESCAPED in drawn
    assert RAW not in drawn
    assert "bye" in drawn.splitlines()[1]


def test_skipped_rows_on_a_terminal_print_control_characters_as_escapes(
    arena: FakeArena, terminal: Terminal
) -> None:
    arena.routes[("GET", f"{ROOT}/datasets/{DATASET}/skipped-rows")] = Stream(
        events=[f'{{"row": 1, "reason": "{RAW}"}}\n'.encode()], path=""
    )

    drawn = terminal("agent", "datasets", "skipped", DATASET, "--agent", AGENT)

    assert ESCAPED in drawn
    assert RAW not in drawn


def test_the_upgrade_notice_on_a_terminal_prints_control_characters_as_escapes() -> (
    None
):
    ours, theirs = os.openpty()
    with (
        ThreadPoolExecutor(1) as pool,
        open(theirs, "r+b", buffering=0) as raw,
        CliRunner().isolation(input="n\n"),
    ):
        drawn = pool.submit(read_to_end, ours)
        tty = io.TextIOWrapper(raw, write_through=True)
        sys.stdin = tty
        with (
            redirect_stdout(tty),
            redirect_stderr(tty),
            pytest.raises(click.exceptions.Exit),
        ):
            offer_upgrade(f"agilerl 0.9.0 is no longer supported. {RAW}")
        os.write(theirs, END)
        text = drawn.result().decode()
    os.close(ours)

    assert ESCAPED in text
    assert RAW not in text


# harnesses list's version (docs/design/af14-1050b-harness-output.md)

CODEX = {"name": "codex", "description": "OpenAI's coding agent."}


def test_harnesses_list_prints_the_newest_version_alone(
    arena: FakeArena,
) -> None:
    """Promise 4. Arena sends the oldest first, and 0.98.0 is older than 0.101.0."""
    arena.routes[("GET", "harnesses")] = [
        {**CODEX, "versions": ["0.98.0", "0.101.0", "0.177.4"]}
    ]

    result = arena.cli("harnesses", "list")

    assert result.exit_code == 0, result.output
    assert result.stdout.splitlines() == [
        "Name\tVersion\tDescription",
        "codex\t0.177.4\tOpenAI's coding agent.",
    ]


@pytest.mark.parametrize(
    "sent", [{}, {"versions": []}], ids=["no versions", "an empty list"]
)
def test_harnesses_list_leaves_the_version_empty_when_arena_sends_none(
    arena: FakeArena, sent: dict[str, list[str]]
) -> None:
    """Promise 4 and the failure spec: an older Arena sends no ``versions``."""
    arena.routes[("GET", "harnesses")] = [{**CODEX, **sent}]

    result = arena.cli("harnesses", "list")

    assert result.exit_code == 0, result.output
    assert result.stdout.splitlines() == [
        "Name\tVersion\tDescription",
        "codex\t\tOpenAI's coding agent.",
    ]


@pytest.mark.parametrize("output", ["compact", "table"])
def test_control_characters_in_a_harness_version_print_as_escapes(
    arena: FakeArena, output: str
) -> None:
    arena.routes[("GET", "harnesses")] = [{**CODEX, "versions": [RAW]}]

    result = arena.cli("--output", output, "harnesses", "list")

    assert result.exit_code == 0, result.output
    assert ESCAPED in result.stdout
    assert "\x07" not in result.stdout


def test_harnesses_list_as_json_keeps_every_version_in_arenas_order(
    arena: FakeArena,
) -> None:
    reply = [{**CODEX, "versions": ["0.98.0", "0.101.0"]}]
    arena.routes[("GET", "harnesses")] = reply

    result = arena.cli("harnesses", "list", json_output=True)

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == reply
