# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""What an agent's prompts, rubrics, evals, eval suites and harness configs print (docs/design/af14-760-cli-output.md, "MR 2 in detail")."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from tests.arena_views import (
    AGENT,
    ESCAPED,
    FAILED_CHECK,
    FILE_DETAIL,
    FILE_VERSION_VIEW,
    FILE_VIEW,
    JUDGE_OPTIONS,
    RAW,
)
from tests.test_cli_account_output import printed
from tests.test_cli_command_cleanup import ROOT, FakeArena, refused, serve

KINDS = ("prompts", "rubrics", "evals", "eval-suites", "harness-configs")
EACH_KIND = pytest.mark.parametrize("kind", KINDS)
REFUSAL = "The rubric can't call its judge."
CHECK_REFUSAL = "No cluster on Google Cloud can check it."
NOT_CHECKED = {"state": "notChecked", "verdict": None, "details": None}


def created(view: dict[str, Any]) -> Any:
    """A route answering *view* as a new version: Arena sends 201 for one, 200 for none."""
    return lambda query: (201, view)


@pytest.fixture
def arena() -> Iterator[FakeArena]:
    fake = FakeArena()
    for kind in KINDS:
        files = f"{ROOT}/{kind}"
        one = f"{files}/support"
        fake.routes |= {
            ("GET", files): [FILE_VIEW],
            ("POST", files): created(FILE_DETAIL),
            ("GET", one): FILE_DETAIL,
            ("PATCH", one): FILE_VIEW,
            ("GET", f"{one}/versions"): [FILE_VERSION_VIEW],
            ("POST", f"{one}/versions"): created(FILE_DETAIL),
            ("PUT", f"{one}/current"): FILE_VIEW,
            ("POST", f"{one}/versions/2/archive"): FILE_VERSION_VIEW,
        }
    fake.routes[("POST", f"{ROOT}/rubrics/support/archive")] = FILE_VIEW
    fake.routes[("GET", f"{ROOT}/rubrics/judge-options")] = JUDGE_OPTIONS
    yield from serve(fake)


@pytest.fixture
def body_file(tmp_path: Path) -> str:
    path = tmp_path / "body.md"
    path.write_text("You are terse.\n", encoding="utf-8")
    return str(path)


def on_agent(arena: FakeArena, *args: str) -> list[str]:
    """The lines ``agent ARGS`` prints on stdout, once it exits 0."""
    return printed(arena, "agent", *args, "--agent", AGENT)


@EACH_KIND
def test_list_prints_each_files_current_version(arena: FakeArena, kind: str) -> None:
    assert on_agent(arena, kind, "list") == [
        "Name\tCurrent version\tUpdated",
        "support\tv2\t2026-12-22 09:25",
    ]


@EACH_KIND
def test_list_has_a_title_column_once_a_file_has_a_title(
    arena: FakeArena, kind: str
) -> None:
    titled = {**FILE_VIEW, "name": "faq", "title": "FAQ bot"}
    arena.routes[("GET", f"{ROOT}/{kind}")] = [FILE_VIEW, titled]

    assert on_agent(arena, kind, "list") == [
        "Name\tTitle\tCurrent version\tUpdated",
        "support\t\tv2\t2026-12-22 09:25",
        "faq\tFAQ bot\tv2\t2026-12-22 09:25",
    ]


@EACH_KIND
def test_versions_print_who_saved_each_and_which_is_archived(
    arena: FakeArena, kind: str
) -> None:
    first = {
        **FILE_VERSION_VIEW,
        "version": 1,
        "reference": "support:v1",
        "isCurrent": False,
        "createdBy": None,
        "createdAt": "2026-12-17T07:19:41Z",
        "archivedAt": "2026-12-20T10:00:00Z",
    }
    arena.routes[("GET", f"{ROOT}/{kind}/support/versions")] = [
        FILE_VERSION_VIEW,
        first,
    ]

    assert on_agent(arena, kind, "versions", "support") == [
        "Version\tCurrent\tCreated\tBy\tNote",
        "v2\tyes\t2026-12-22 09:25\tAda Lovelace\t",
        "v1\t\t2026-12-17 07:19\t\tarchived",
    ]


@pytest.mark.parametrize(
    ("changes", "note"),
    [
        (
            {
                "check": {
                    "state": "failed",
                    "verdict": "failed",
                    "details": FAILED_CHECK,
                },
                "checkRefusal": CHECK_REFUSAL,
                "trainingRefusal": REFUSAL,
            },
            "check failed at step",
        ),
        (
            {"checkRefusal": CHECK_REFUSAL, "trainingRefusal": REFUSAL},
            "check failed",
        ),
        (
            {
                "check": NOT_CHECKED,
                "checkRefusal": CHECK_REFUSAL,
                "trainingRefusal": REFUSAL,
            },
            CHECK_REFUSAL,
        ),
        ({"check": NOT_CHECKED, "trainingRefusal": REFUSAL}, REFUSAL),
        (
            {"trainingRefusal": REFUSAL, "archivedAt": "2026-12-20T10:00:00Z"},
            "archived",
        ),
        (
            {"check": {"state": "passed", "verdict": "passed", "details": None}},
            "",
        ),
    ],
    ids=[
        "failed at a stage",
        "failed",
        "check refused",
        "training refused",
        "archived",
        "passed",
    ],
)
def test_a_rubric_versions_note_says_why_it_cannot_be_used(
    arena: FakeArena, changes: dict[str, Any], note: str
) -> None:
    arena.routes[("GET", f"{ROOT}/rubrics/support/versions")] = [
        {
            **FILE_VERSION_VIEW,
            "checkRefusal": None,
            "trainingRefusal": None,
            "check": {"state": "failed", "verdict": "failed", "details": None},
            **changes,
        }
    ]

    [_, version] = on_agent(arena, "rubrics", "versions", "support")

    assert version.split("\t")[-1] == note


@EACH_KIND
@pytest.mark.parametrize("verb", ["create", "push"])
def test_a_saved_file_prints_its_new_version(
    arena: FakeArena, body_file: str, kind: str, verb: str
) -> None:
    assert on_agent(arena, kind, verb, "support", "-f", body_file) == [
        "Saved support:v2 (current)."
    ]


@EACH_KIND
def test_pushing_the_current_body_again_says_nothing_changed(
    arena: FakeArena, body_file: str, kind: str
) -> None:
    arena.routes[("POST", f"{ROOT}/{kind}/support/versions")] = FILE_DETAIL

    assert on_agent(arena, kind, "push", "support", "-f", body_file) == [
        "No change: support:v2 (current) already holds this."
    ]


@pytest.mark.parametrize(
    ("verb", "path"), [("create", "rubrics"), ("push", "rubrics/support/versions")]
)
def test_a_saved_rubric_names_what_it_scores_with(
    arena: FakeArena, body_file: str, verb: str, path: str
) -> None:
    arena.routes[("POST", f"{ROOT}/{path}")] = created(
        {
            **FILE_DETAIL,
            "metadata": {"entrypoint": "SupportRubric", "judge": None},
            "checkRefusal": None,
            "trainingRefusal": None,
        }
    )

    assert on_agent(arena, "rubrics", verb, "support", "-f", body_file) == [
        "Saved support:v2 (current), scoring with SupportRubric."
    ]


def answer_a_save(
    arena: FakeArena,
    path: str,
    state: str,
    training_refusal: str | None,
    check_refusal: str | None = None,
) -> None:
    """Arena's ``SavedRubricVersionView`` for a save through ``path``."""
    verdict = state if state in ("passed", "failed") else None
    arena.routes[("POST", f"{ROOT}/{path}")] = created(
        {
            **FILE_DETAIL,
            "check": {"state": state, "verdict": verdict, "details": None},
            "trainingRefusal": training_refusal,
            "checkRefusal": check_refusal,
        }
    )


SAVES = pytest.mark.parametrize(
    ("verb", "path"), [("create", "rubrics"), ("push", "rubrics/support/versions")]
)


@SAVES
@pytest.mark.parametrize("state", ["notChecked", "checking"])
def test_a_saved_rubric_awaiting_its_check_says_how_to_watch_it(
    arena: FakeArena, body_file: str, verb: str, path: str, state: str
) -> None:
    answer_a_save(arena, path, state, REFUSAL)

    assert on_agent(arena, "rubrics", verb, "support", "-f", body_file) == [
        "Saved support:v2 (current).",
        f"Next: arena agent rubrics versions support --agent {AGENT}",
    ]


@SAVES
def test_the_command_that_watches_a_check_leaves_out_an_agent_nobody_passed(
    arena: FakeArena, body_file: str, verb: str, path: str
) -> None:
    answer_a_save(arena, path, "checking", REFUSAL)
    command = ("agent", "rubrics", verb, "support", "-f", body_file)

    result = arena.cli(*command, env={"ARENA_AGENT": AGENT})

    assert result.exit_code == 0, result.output
    assert result.stdout.splitlines()[-1] == (
        "Next: arena agent rubrics versions support"
    )


@SAVES
@pytest.mark.parametrize(
    ("state", "training_refusal", "check_refusal"),
    [
        ("notChecked", None, None),
        ("checking", None, None),
        ("failed", REFUSAL, None),
        ("passed", REFUSAL, None),
        ("notChecked", REFUSAL, CHECK_REFUSAL),
    ],
    ids=[
        "no refusal, not checked",
        "no refusal, checking",
        "failed check",
        "passed check",
        "check refused",
    ],
)
def test_a_saved_rubric_with_no_check_to_wait_for_suggests_no_command(
    arena: FakeArena,
    body_file: str,
    verb: str,
    path: str,
    state: str,
    training_refusal: str | None,
    check_refusal: str | None,
) -> None:
    answer_a_save(arena, path, state, training_refusal, check_refusal)

    lines = on_agent(arena, "rubrics", verb, "support", "-f", body_file)

    assert not [line for line in lines if line.startswith("Next:")]


@EACH_KIND
@pytest.mark.parametrize(
    ("args", "said"),
    [
        (("set-current", "support", "v2"), "support:v2 is now the current version."),
        (("label", "support", "--title", "Support"), "Updated support."),
        (("archive", "support", "v2", "--yes"), "Archived support:v2."),
    ],
    ids=["set-current", "label", "archive"],
)
def test_a_change_prints_one_line(
    arena: FakeArena, kind: str, args: tuple[str, ...], said: str
) -> None:
    assert on_agent(arena, kind, *args) == [said]


def test_archiving_a_whole_rubric_names_it(arena: FakeArena) -> None:
    assert on_agent(arena, "rubrics", "archive", "support", "--yes") == [
        "Archived support."
    ]


@EACH_KIND
@pytest.mark.parametrize(
    ("current", "heading"), [(True, "support:v2 (current)"), (False, "support:v2")]
)
def test_show_prints_its_heading_on_stderr_and_the_file_alone_on_stdout(
    arena: FakeArena, kind: str, current: bool, heading: str
) -> None:
    body = "# [bold]Terse[/bold]\n\n\tNo\ttabs lost.\n"
    arena.routes[("GET", f"{ROOT}/{kind}/support")] = {
        **FILE_DETAIL,
        "body": body,
        "isCurrent": current,
    }

    result = arena.agent(kind, "show", "support")

    assert result.exit_code == 0, result.output
    assert heading in result.stderr.splitlines()
    assert result.stdout == body + "\n"


@EACH_KIND
def test_show_o_saves_the_body_byte_for_byte_and_keeps_the_notes_on_stderr(
    arena: FakeArena, kind: str, tmp_path: Path
) -> None:
    body = "# [bold]Terse[/bold]\n\n\tNo\ttabs lost, déjà vu.\n"
    arena.routes[("GET", f"{ROOT}/{kind}/support")] = {**FILE_DETAIL, "body": body}
    saved = tmp_path / "saved"

    result = arena.agent(kind, "show", "support", "-o", str(saved))

    assert result.exit_code == 0, result.output
    assert saved.read_bytes() == body.encode()
    assert result.stdout == f"Wrote {saved}.\n"
    assert "support:v2 (current)" in result.stderr.splitlines()


def test_show_o_under_json_saves_the_body_and_prints_the_version(
    arena: FakeArena, tmp_path: Path
) -> None:
    arena.routes[("GET", f"{ROOT}/rubrics/support")] = FILE_DETAIL
    saved = tmp_path / "rubric.py"

    result = arena.agent(
        "rubrics", "show", "support", "-o", str(saved), json_output=True
    )

    assert saved.read_text(encoding="utf-8") == "You are terse.\n"
    assert json.loads(result.stdout) == FILE_DETAIL


def test_show_o_still_says_on_stderr_where_a_check_failed(
    arena: FakeArena, tmp_path: Path
) -> None:
    arena.routes[("GET", f"{ROOT}/rubrics/support")] = {
        **FILE_DETAIL,
        "check": {"state": "failed", "verdict": "failed", "details": FAILED_CHECK},
    }

    result = arena.agent(
        "rubrics", "show", "support", "-o", str(tmp_path / "rubric.py")
    )

    assert "Check failed at step: KeyError: 'action'" in result.stderr.splitlines()


def test_rubrics_show_says_on_stderr_where_its_check_failed(arena: FakeArena) -> None:
    arena.routes[("GET", f"{ROOT}/rubrics/support")] = {
        **FILE_DETAIL,
        "check": {"state": "failed", "verdict": "failed", "details": FAILED_CHECK},
        "checkRefusal": None,
        "trainingRefusal": None,
    }

    result = arena.agent("rubrics", "show", "support")

    assert result.exit_code == 0, result.output
    lines = [line for line in result.stderr.splitlines() if line[:6] != "agent:"]
    assert lines == [
        "support:v2 (current)",
        "Check failed at step: KeyError: 'action'",
    ]
    assert result.stdout == FILE_DETAIL["body"] + "\n"


def test_judge_options_print_models_then_providers_and_secrets(
    arena: FakeArena,
) -> None:
    lines = [line for line in on_agent(arena, "rubrics", "judge-options") if line]

    assert lines == [
        "Model\t$/M in\t$/M out",
        "Qwen/Qwen3.6-35B-A3B\t0.17\t1.20",
        "Own key: openai, anthropic",
        "Secrets: ANTHROPIC_API_KEY, OPENAI_API_KEY",
    ]


@pytest.mark.parametrize(
    ("empty", "left_out", "kept"),
    [
        ("own_key_providers", "Own key", "Secrets"),
        ("secrets", "Secrets", "Own key"),
    ],
)
def test_judge_options_leave_out_a_line_with_nothing_to_name(
    arena: FakeArena, empty: str, left_out: str, kept: str
) -> None:
    options = {**JUDGE_OPTIONS, empty: []}
    arena.routes[("GET", f"{ROOT}/rubrics/judge-options")] = options

    lines = on_agent(arena, "rubrics", "judge-options")

    assert [line for line in lines if line.startswith(f"{kept}: ")]
    assert not [line for line in lines if line.startswith(left_out)]


def test_judge_options_say_why_arena_blocks_judges(arena: FakeArena) -> None:
    reason = "Your organization buys through AWS Marketplace; use a bedrock judge."
    arena.routes[("GET", f"{ROOT}/rubrics/judge-options")] = {
        **JUDGE_OPTIONS,
        "own_key_providers": ["bedrock"],
        "judge_blocked_reason": reason,
    }

    lines = on_agent(arena, "rubrics", "judge-options")

    assert "Own key: bedrock" in lines
    assert reason in lines[-1]


@pytest.mark.parametrize("output", ["compact", "table"])
@pytest.mark.parametrize(
    "changes",
    [
        {"managed": [{**JUDGE_OPTIONS["managed"][0], "model": RAW}]},
        {"own_key_providers": [RAW]},
        {"secrets": [{"name": RAW, "last_four": "abcd"}]},
        {"judge_blocked_reason": RAW},
    ],
    ids=["model", "provider", "secret", "blocked reason"],
)
def test_control_characters_in_judge_options_print_as_escapes(
    arena: FakeArena, changes: dict[str, Any], output: str
) -> None:
    options = {**JUDGE_OPTIONS, **changes}
    arena.routes[("GET", f"{ROOT}/rubrics/judge-options")] = options
    command = ("agent", "rubrics", "judge-options", "--agent", AGENT)

    lines = printed(arena, "--output", output, *command)

    assert [line for line in lines if ESCAPED in line]


@pytest.mark.parametrize("output", ["compact", "table"])
@pytest.mark.parametrize(
    ("verb", "path"), [("create", "rubrics"), ("push", "rubrics/support/versions")]
)
def test_control_characters_in_a_saved_rubrics_refusal_print_as_escapes_on_stderr(
    arena: FakeArena, body_file: str, verb: str, path: str, output: str
) -> None:
    arena.routes[("POST", f"{ROOT}/{path}")] = {
        **FILE_DETAIL,
        "checkRefusal": RAW,
        "trainingRefusal": None,
    }
    command = ("agent", "rubrics", verb, "support", "-f", body_file, "--agent", AGENT)

    result = arena.cli("--output", output, *command)

    assert result.exit_code == 0, result.output
    assert ESCAPED in result.stderr


# Failures and --json

REQUESTS = [
    *((kind, ("list",), ("GET", f"{ROOT}/{kind}")) for kind in KINDS),
    ("prompts", ("versions", "support"), ("GET", f"{ROOT}/prompts/support/versions")),
    ("prompts", ("show", "support"), ("GET", f"{ROOT}/prompts/support")),
    (
        "prompts",
        ("set-current", "support", "v2"),
        ("PUT", f"{ROOT}/prompts/support/current"),
    ),
    (
        "prompts",
        ("label", "support", "--title", "S"),
        ("PATCH", f"{ROOT}/prompts/support"),
    ),
    (
        "prompts",
        ("archive", "support", "v2", "--yes"),
        ("POST", f"{ROOT}/prompts/support/versions/2/archive"),
    ),
    (
        "rubrics",
        ("archive", "support", "--yes"),
        ("POST", f"{ROOT}/rubrics/support/archive"),
    ),
    ("rubrics", ("judge-options",), ("GET", f"{ROOT}/rubrics/judge-options")),
]
EACH_REQUEST = pytest.mark.parametrize(
    ("kind", "args", "route"),
    REQUESTS,
    ids=[" ".join((kind, *args)) for kind, args, _ in REQUESTS],
)


@EACH_REQUEST
def test_a_failed_request_prints_arenas_error_and_nothing_on_stdout(
    arena: FakeArena, kind: str, args: tuple[str, ...], route: tuple[str, str]
) -> None:
    arena.routes[route] = refused

    result = arena.agent(kind, *args)

    assert result.exit_code == 1, result.output
    assert "Not allowed here." in result.stderr
    assert result.stdout == ""


@EACH_REQUEST
def test_json_is_arenas_reply_from_one_request(
    arena: FakeArena, kind: str, args: tuple[str, ...], route: tuple[str, str]
) -> None:
    result = arena.agent(kind, *args, json_output=True)

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == arena.routes[route]
    assert arena.paths() == [route]
