# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""Commands that destroy work or drop a guard ask first (docs/design/cli-command-cleanup.md, Confirmations, promise 42)."""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

import pytest
from click.testing import Result

from tests.test_cli_command_cleanup import (
    AGENT,
    DATASET,
    ENV,
    ENV_VERSION,
    ROOT,
    RUN,
    SECRET_ROW,
    FakeArena,
)

CLUSTER = "01JF0000000000000000000001"
SECRET = "OPENAI_API_KEY"
SECRETS = "organizations/current/secrets"
SETTINGS = f"{ROOT}/settings"
ENV_VERSIONS = f"{ROOT}/environments/{ENV}/versions"
CURRENT_CAP_USD = 100
NO_TERMINAL = "Error: No interactive terminal. Rerun with --yes to confirm:"  # AF14.1050 promise 2


@pytest.fixture
def arena() -> Iterator[FakeArena]:
    server = FakeArena()
    # A short poll, so shutdown returns at once.
    thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
    )
    thread.start()
    yield server
    server.shutdown()
    server.server_close()


def serve_secret(arena: FakeArena) -> None:
    """The organisation already holds ``SECRET``."""
    arena.routes[("GET", SECRETS)] = [SECRET_ROW]


def serve_no_secret(arena: FakeArena) -> None:
    arena.routes[("GET", SECRETS)] = []


def serve_settings(arena: FakeArena) -> None:
    """The agent caps spend at ``CURRENT_CAP_USD`` a month and redacts PII."""
    arena.routes[("GET", SETTINGS)] = {
        "spendCapUsdMonth": CURRENT_CAP_USD,
        "rateLimitRpm": None,
        "piiRedaction": True,
        "harness": None,
    }


def serve_env_version(arena: FakeArena) -> None:
    arena.routes[("GET", f"{ROOT}/environments")] = {
        "items": [{"id": ENV, "name": "gsm"}],
        "nextCursor": None,
    }
    arena.routes[("GET", ENV_VERSIONS)] = {
        "items": [{"id": ENV_VERSION, "versionName": "v1", "phase": "Ready"}],
        "nextCursor": None,
    }


def serve_cluster(arena: FakeArena) -> None:
    arena.routes[("GET", f"clusters/{CLUSTER}")] = {"id": CLUSTER, "name": "gpu-east"}


def serve_dataset(arena: FakeArena) -> None:
    """A dataset another agent shares with this one."""
    arena.routes[("GET", f"{ROOT}/datasets")] = [{"id": DATASET, "name": "calls"}]
    arena.routes[("GET", f"{ROOT}/datasets/{DATASET}")] = {
        "id": DATASET,
        "ownerAgentId": "01JA0000000000000000000009",
        "sharedWith": [],
    }


def serve_environment(arena: FakeArena) -> None:
    """An environment another agent shares with this one."""
    arena.routes[("GET", f"{ROOT}/environments")] = {
        "items": [{"id": ENV, "name": "gsm"}],
        "nextCursor": None,
    }
    arena.routes[("GET", f"{ROOT}/environments/{ENV}")] = {
        "id": ENV,
        "ownerAgentId": "01JA0000000000000000000009",
        "sharedWith": [],
    }


def serve_run(arena: FakeArena) -> None:
    arena.routes[("GET", f"{ROOT}/training-runs")] = {
        "items": [{"id": RUN, "name": "sft-1"}],
        "nextCursor": None,
    }


def serve_renewal(arena: FakeArena) -> None:
    serve_cluster(arena)
    arena.routes[("POST", f"clusters/{CLUSTER}/credential/renewal")] = {
        "id": CLUSTER,
        "name": "gpu-east",
    }


def reservations_file(tmp_path: Path) -> str:
    path = tmp_path / "reservations.json"
    path.write_text('{"reservations": [{"region": "eu-north1", "id": "res-1"}]}')
    return str(path)


def redaction_off_file(tmp_path: Path) -> str:
    path = tmp_path / "settings.yaml"
    path.write_text("traces: {pii_redaction: false}\n", encoding="utf-8")
    return str(path)


@dataclass
class Case:
    """One row of the Confirmations table, in the case that asks."""

    args: Callable[[Path], list[str]]
    method: str
    path: str
    # Words of the row's question that don't depend on how the CLI names things.
    question: str
    serve: Callable[[FakeArena], None] = field(default=lambda _arena: None)


def on_agent(*args: str) -> Callable[[Path], list[str]]:
    return lambda _tmp: ["agent", *args, "--agent", AGENT]


ASKS = {
    "secrets set on a name that exists": Case(
        lambda _tmp: ["secrets", "set", SECRET, "--value", "sk-new"],
        "PUT",
        f"{SECRETS}/{SECRET}",
        f"Replace secret {SECRET}? The previous value will be permanently overwritten.",
        serve_secret,
    ),
    **{
        f"{group} archive": Case(
            on_agent(group, "archive", "quality", "v1"),
            "POST",
            f"{ROOT}/{group}/quality/versions/1/archive",
            "Archive quality:v1? It cannot be set as current again.",
        )
        for group in ("prompts", "rubrics", "evals", "eval-suites")
    },
    # docs/design/af7-26-remove-eval.md: with no version, the whole file.
    **{
        f"{group} archive with no version": Case(
            on_agent(group, "archive", "quality"),
            "POST",
            f"{ROOT}/{group}/quality/archive",
            "quality?",
        )
        for group in ("evals", "eval-suites")
    },
    "settings --no-spend-cap": Case(
        on_agent("settings", "--no-spend-cap"),
        "PATCH",
        SETTINGS,
        "Remove the agent's spend cap?",
        serve_settings,
    ),
    "settings with a higher --spend-cap": Case(
        on_agent("settings", "--spend-cap", "500"),
        "PATCH",
        SETTINGS,
        "Raise the spend cap from $",
        serve_settings,
    ),
    "settings --no-pii-redaction": Case(
        on_agent("settings", "--no-pii-redaction"),
        "PATCH",
        SETTINGS,
        "Disable PII redaction? New traces will retain personal data.",
        serve_settings,
    ),
    "settings -f turning PII redaction off": Case(
        lambda tmp: [
            "agent",
            "settings",
            "-f",
            redaction_off_file(tmp),
            "--agent",
            AGENT,
        ],
        "PATCH",
        SETTINGS,
        "Disable PII redaction? New traces will retain personal data.",
        serve_settings,
    ),
    "clusters reservations": Case(
        lambda tmp: ["clusters", "reservations", CLUSTER, "-f", reservations_file(tmp)],
        "PUT",
        f"clusters/{CLUSTER}/provision/reservations",
        f"Update GPU reservations for cluster {CLUSTER}? Your cloud provider may bill for reserved capacity.",
        serve_cluster,
    ),
    "environments versions archive": Case(
        on_agent("environments", "versions", "archive", ENV, ENV_VERSION),
        "POST",
        f"{ENV_VERSIONS}/{ENV_VERSION}/archive",
        "It cannot be used for training.",
        serve_env_version,
    ),
    "environments versions rebuild-image": Case(
        on_agent("environments", "versions", "rebuild-image", ENV, ENV_VERSION),
        "POST",
        f"{ENV_VERSIONS}/{ENV_VERSION}/sandbox-image",
        f"Rebuild the sandbox image for version {ENV_VERSION}?",
        serve_env_version,
    ),
    # docs/design/af14-1050-cli-wording.md promise 1: archiving says what is lost.
    "datasets archive": Case(
        on_agent("datasets", "archive", "calls"),
        "DELETE",
        f"{ROOT}/datasets/{DATASET}",
        "Archive dataset calls? Cannot be restored; the name cannot be reused.",
        serve_dataset,
    ),
    "environments archive": Case(
        on_agent("environments", "archive", "gsm"),
        "POST",
        f"{ROOT}/environments/{ENV}/archive",
        "Archive environment gsm? Cannot be restored; the name cannot be reused.",
        serve_environment,
    ),
    "runs archive": Case(
        on_agent("runs", "archive", "sft-1"),
        "POST",
        f"{ROOT}/training-runs/{RUN}/archive",
        "Archive run sft-1? Also archives its checkpoints, evals, and model "
        "versions (except those in Models or deployed). Cannot be undone.",
        serve_run,
    ),
    # docs/design/cli-terminology.md §5: confirmations beyond !1476.
    "datasets unshare": Case(
        on_agent("datasets", "unshare", "calls"),
        "DELETE",
        f"{ROOT}/datasets/{DATASET}/link",
        "That agent will lose access.",
        serve_dataset,
    ),
    "environments unshare": Case(
        on_agent("environments", "unshare", "gsm"),
        "DELETE",
        f"{ROOT}/environments/{ENV}/link",
        "That agent will lose access.",
        serve_environment,
    ),
    "clusters credential renew": Case(
        lambda _tmp: ["clusters", "credential", "renew", CLUSTER],
        "POST",
        f"clusters/{CLUSTER}/credential/renewal",
        f"Renew the operator credential for cluster {CLUSTER}? The operator will replace it on its next poll.",
        serve_renewal,
    ),
}


def run(arena: FakeArena, case: Case, tmp_path: Path, *extra: str) -> Result:
    case.serve(arena)
    return arena.cli(*case.args(tmp_path), *extra)


def shown(result: Result) -> str:
    """The output with Rich's line breaks undone."""
    return " ".join(result.output.split())


@pytest.mark.parametrize("name", sorted(ASKS))
def test_with_yes_the_command_sends_its_write_without_asking(
    arena: FakeArena, tmp_path: Path, name: str
) -> None:
    """Promise 42."""
    case = ASKS[name]

    result = run(arena, case, tmp_path, "--yes")

    assert result.exit_code == 0, result.output
    assert [(m, p) for m, p, _ in arena.writes()] == [(case.method, case.path)]


@pytest.mark.parametrize("name", sorted(ASKS))
def test_without_a_terminal_or_yes_the_command_sends_no_write_and_names_yes(
    arena: FakeArena, tmp_path: Path, name: str
) -> None:
    """Promise 42; AF14.1050 promise 2: what it needs, then the question on a line of its own."""
    case = ASKS[name]

    result = run(arena, case, tmp_path)

    assert result.exit_code == 1
    assert arena.writes() == []
    needs, question = result.stderr.splitlines()[-2:]
    assert needs == NO_TERMINAL
    assert case.question in question


@pytest.mark.parametrize(
    ("group", "said"),
    [
        ("datasets", ["Cannot be restored", "name cannot be reused"]),
        ("environments", ["Cannot be restored", "name cannot be reused"]),
        ("runs", ["checkpoints", "evals", "model versions", "Cannot be undone"]),
    ],
)
def test_the_help_of_archive_says_what_is_lost(
    arena: FakeArena, group: str, said: list[str]
) -> None:
    """AF14.1050 promise 1."""
    text = shown(arena.cli("agent", group, "archive", "--help"))

    assert [words for words in said if words not in text] == []


def test_settings_raising_the_cap_names_both_amounts(
    arena: FakeArena, tmp_path: Path
) -> None:
    """Promise 42: ``Raise the spend cap from $A to $B per month?``."""
    result = run(arena, ASKS["settings with a higher --spend-cap"], tmp_path)

    question = shown(result)
    assert f"from ${CURRENT_CAP_USD}" in question
    assert "to $500" in question
    assert "per month?" in question


def test_secrets_set_on_a_new_name_sends_its_put_without_asking(
    arena: FakeArena,
) -> None:
    """Promise 42: a new name replaces nothing, so it doesn't ask."""
    serve_no_secret(arena)

    result = arena.cli("secrets", "set", SECRET, "--value", "sk-new")

    assert result.exit_code == 0, result.output
    assert [(m, p) for m, p, _ in arena.writes()] == [("PUT", f"{SECRETS}/{SECRET}")]


def test_secrets_set_reads_the_secrets_before_it_writes(arena: FakeArena) -> None:
    """Confirmations: ``secrets set`` learns whether NAME exists from ``GET …/secrets`` first."""
    serve_no_secret(arena)

    arena.cli("secrets", "set", SECRET, "--value", "sk-new")

    assert [(m, p) for m, p, _, _ in arena.calls] == [
        ("GET", SECRETS),
        ("PUT", f"{SECRETS}/{SECRET}"),
    ]


@pytest.mark.parametrize(
    ("args", "sent"),
    [
        (("--spend-cap", "50"), {"spendCapUsdMonth": 50.0}),
        (("--pii-redaction",), {"piiRedaction": True}),
    ],
    ids=["lower cap", "redaction on"],
)
def test_settings_lowering_the_cap_or_turning_redaction_on_sends_without_asking(
    arena: FakeArena, args: tuple[str, ...], sent: dict[str, object]
) -> None:
    """Promise 42: neither drops a guard, so neither asks."""
    serve_settings(arena)

    result = arena.agent("settings", *args)

    assert result.exit_code == 0, result.output
    assert arena.writes() == [("PATCH", SETTINGS, sent)]
