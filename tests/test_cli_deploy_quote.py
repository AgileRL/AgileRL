# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""``agent deploy`` names the hourly price before anything starts."""

from __future__ import annotations

import json
from collections.abc import Iterator

import pytest

from tests.test_cli_command_cleanup import AGENT, ROOT, VERSION, FakeArena, serve

DEPLOYMENTS = f"{ROOT}/deployments"
QUOTE = f"{DEPLOYMENTS}/quote"
ON_L4 = {"pricePerHourUsd": 3.6, "resourceClassName": "l4x1"}
DEPLOY = ("deploy", "--version", VERSION)


@pytest.fixture
def arena() -> Iterator[FakeArena]:
    server = FakeArena()
    server.routes[("POST", QUOTE)] = ON_L4
    yield from serve(server)


@pytest.mark.parametrize("extra", [(), ("--yes",)], ids=["bare", "yes"])
def test_quote_prints_the_price_and_deploys_nothing(
    arena: FakeArena, extra: tuple[str, ...]
) -> None:
    result = arena.agent(*DEPLOY, "--quote", *extra)

    assert result.exit_code == 0, result.output
    assert result.stdout == "Estimated deployment cost: $3.60/hour on l4x1.\n"
    assert [path for _, path, _ in arena.writes()] == [QUOTE]


def test_quote_under_json_prints_arenas_reply(arena: FakeArena) -> None:
    result = arena.agent(*DEPLOY, "--quote", json_output=True)

    assert json.loads(result.stdout) == ON_L4


def test_quote_of_a_managed_deploy_says_it_bills_no_hourly_price(
    arena: FakeArena,
) -> None:
    arena.routes[("POST", QUOTE)] = {
        "pricePerHourUsd": None,
        "resourceClassName": None,
    }

    result = arena.agent(*DEPLOY, "--quote")

    assert result.stdout == "Estimated deployment cost: no hourly charge.\n"


def test_without_a_terminal_the_refused_question_names_the_price(
    arena: FakeArena,
) -> None:
    result = arena.agent(*DEPLOY)

    assert result.exit_code == 1
    shown = " ".join(result.output.split())
    assert f"Deploy {VERSION} on {AGENT}? Estimated cost: $3.60/hour on l4x1." in shown
    assert "--yes" in shown
    assert [path for _, path, _ in arena.writes()] == [QUOTE]


def test_a_server_that_cannot_quote_still_gets_the_question(arena: FakeArena) -> None:
    arena.routes[("POST", QUOTE)] = lambda _query: (405, None)

    result = arena.agent(*DEPLOY)

    assert result.exit_code == 1
    assert f"Deploy {VERSION} on {AGENT}?" in " ".join(result.output.split())
    assert [path for _, path, _ in arena.writes()] == [QUOTE]


FIT = "compute/serving-fit"
TOO_LONG = (
    "the KV cache cannot hold one 262144-token sequence at tensor_parallel_size=1"
)


def l4(gpus: int, reason: str | None = None) -> dict:
    """One L4 class of ``compute/serving-fit``'s reply."""
    return {
        "shape": f"l4x{gpus}",
        "gpuType": "l4",
        "gpusPerNode": gpus,
        "fits": reason is None,
        "reason": reason,
    }


def four_l4s(arena: FakeArena, *smaller: dict) -> None:
    """Quote ``--gpu-type l4`` as l4x4, on a Hosted with ``smaller`` L4 classes too."""
    arena.routes[("POST", QUOTE)] = {
        "pricePerHourUsd": 13.09,
        "resourceClassName": "l4x4",
    }
    arena.routes[("POST", FIT)] = [
        {
            "name": "hosted",
            "classes": [*smaller, l4(4)],
            "gpuTypes": [{"gpuType": "l4", "shape": "l4x4", "reason": None}],
        }
    ]


@pytest.mark.parametrize("extra", [("--quote",), ()], ids=["quote", "question"])
def test_a_gpu_type_that_takes_several_gpus_says_why_one_does_not_fit(
    arena: FakeArena, extra: tuple[str, ...]
) -> None:
    four_l4s(arena, l4(1, TOO_LONG))

    result = arena.agent(*DEPLOY, "--gpu-type", "l4", *extra)

    assert (
        f"l4x1 doesn't fit: {TOO_LONG}. A lower --max-context-length may let it fit."
        in " ".join(result.stderr.split())
    )


def test_a_gpu_type_with_no_smaller_class_says_so(arena: FakeArena) -> None:
    four_l4s(arena)

    result = arena.agent(*DEPLOY, "--gpu-type", "l4", "--quote")

    assert "l4x4 is the smallest l4 class on hosted." in result.stderr


def test_a_gpu_type_that_takes_one_gpu_adds_no_note(arena: FakeArena) -> None:
    arena.routes[("POST", FIT)] = [
        {
            "name": "hosted",
            "classes": [l4(1), l4(4)],
            "gpuTypes": [{"gpuType": "l4", "shape": "l4x1", "reason": None}],
        }
    ]

    result = arena.agent(*DEPLOY, "--gpu-type", "l4", "--quote")

    assert result.exit_code == 0, result.output
    assert "l4 class" not in result.stderr
    assert "doesn't fit" not in result.stderr


def test_the_gpu_type_note_sizes_the_model_compute_and_context_quoted(
    arena: FakeArena,
) -> None:
    four_l4s(arena, l4(1, TOO_LONG))

    arena.agent(
        *DEPLOY,
        "--gpu-type",
        "l4",
        "--compute",
        "hosted",
        "--max-context-length",
        "131072",
        "--quote",
    )

    [body] = [body for _, path, body in arena.writes() if path == FIT]
    assert body == {
        "agentId": AGENT,
        "modelVersionId": VERSION,
        "compute": "hosted",
        "maxModelLen": 131072,
    }


@pytest.mark.parametrize("extra", [("--quote",), ()], ids=["quote", "question"])
def test_a_failed_sizing_read_still_names_the_price(
    arena: FakeArena, extra: tuple[str, ...]
) -> None:
    four_l4s(arena)
    arena.routes[("POST", FIT)] = lambda _query: (502, None)

    result = arena.agent(*DEPLOY, "--gpu-type", "l4", *extra)

    assert "$13.09/hour on l4x4" in " ".join(result.output.split())
    assert result.exit_code == (0 if extra else 1)
    assert ("Error: " in result.output) == (not extra)


SERVING = {"currentDeploymentId": "01JZ0000000000000000000009", "suspendedBy": None}


@pytest.mark.parametrize(
    ("agent", "compute"),
    [
        (SERVING, "lab"),
        ({**SERVING, "suspendedBy": "user"}, "hosted"),
        ({**SERVING, "currentDeploymentId": None}, "hosted"),
    ],
    ids=["swaps", "user-stopped", "none-current"],
)
def test_without_compute_the_note_sizes_where_the_deploy_would_run(
    arena: FakeArena, agent: dict, compute: str
) -> None:
    four_l4s(arena, l4(1, TOO_LONG))
    arena.routes[("GET", ROOT)] = {**agent, "deployment": {"compute": "lab"}}

    arena.agent(*DEPLOY, "--gpu-type", "l4", "--quote")

    [body] = [body for _, path, body in arena.writes() if path == FIT]
    assert body["compute"] == compute


def test_a_refusal_a_shorter_context_cannot_lift_gives_no_context_advice(
    arena: FakeArena,
) -> None:
    refused = "the engine needs 30 GiB per GPU"
    four_l4s(arena, l4(1, refused))

    result = arena.agent(*DEPLOY, "--gpu-type", "l4", "--quote")

    assert f"l4x1 doesn't fit: {refused}." in " ".join(result.stderr.split())
    assert "--max-context-length" not in result.stderr
