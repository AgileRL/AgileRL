# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""``arena base-models`` lists every base model, most capable first (docs/design/af14-760-cli-output.md, "base-models")."""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

import pytest

from tests.test_cli_command_cleanup import FakeArena, refused, serve

GPU_USES = ["train", "dedicated", "byoc"]
FITS = {
    "class": {
        "shape": "l40sx1",
        "displayName": "1\u00d7 L40S",
        "gpuType": "l40s",
        "gpusPerNode": 1,
        "pricePerHour": 3.6,
    },
    "reason": None,
}
NO_CLASS = "Qwen/Qwen3.5-9B fits no class with capacity on Hosted now."


def compatible(
    hub_id: str,
    score: int | None,
    uses: list[str],
    parameters: int | None = None,
    context: int = 262_144,
    dedicated: dict[str, Any] | None = None,
    default: bool = False,
) -> dict[str, Any]:
    """A base model's ``CompatibleModel``."""
    page = {
        "url": f"https://artificialanalysis.ai/models/{hub_id}",
        "intelligenceIndex": None,
        "progressIndex": score,
        "checked": "2026-12-20",
    }
    return {
        "baseModel": hub_id,
        "displayName": hub_id.split("/")[1],
        "modelVersion": None,
        "contextTokens": context,
        "parameters": parameters and {"total": parameters, "active": None},
        "uses": uses,
        "dedicated": dedicated,
        "default": default,
        "artificialAnalysis": None if score is None else page,
    }


def served(
    model: dict[str, Any], price_in: str, price_out: str, tags: list[str]
) -> dict[str, Any]:
    """The ``BaseModelView`` of a model Arena serves per token."""
    return {
        "servingModes": [use for use in model["uses"] if use != "train"],
        "dedicated": model["dedicated"],
        "default": model["default"],
        "hubId": model["baseModel"],
        "displayName": model["displayName"],
        "provider": "Alibaba",
        "contextTokens": model["contextTokens"],
        "parameters": model["parameters"],
        "inputUsdPerMtok": price_in,
        "outputUsdPerMtok": price_out,
        "tags": tags,
    }


KIMI = compatible("moonshotai/Kimi-K3.1-Pro", 337, ["managed"], context=1_048_576)
DEFAULT = compatible(
    "Qwen/Qwen3.6-35B-A3B",
    260,
    ["managed", *GPU_USES],
    35_000_000_000,
    dedicated=FITS,
    default=True,
)
# The same score as DEFAULT, and a name that sorts before it only when case is ignored.
GEMMA = compatible("google/gemma-4-31B-it", 260, ["managed"], context=131_072)
TRAIN_ONLY = compatible(
    "Qwen/Qwen3.5-9B",
    240,
    GPU_USES,
    9_400_000_000,
    dedicated={"class": None, "reason": NO_CLASS},
)
UNSCORED = compatible("deepseek-ai/DeepSeek-V4.1-Flash", None, ["managed"])
CHECKPOINT = {
    **compatible("Qwen/Qwen3.5-9B", None, GPU_USES),
    "displayName": "sft, best",
    "modelVersion": {"id": "01JV0000000000000000000001", "agentName": "triage"},
}
SERVED = [
    served(UNSCORED, "0.6", "2", []),
    served(GEMMA, "0.15", "0.42", ["vision"]),
    served(KIMI, "2.4", "12.00", ["recommended"]),
    served(DEFAULT, "0.075", "1.2", ["recommended", "vision"]),
]
HEADER = "Model\tScore\tParams\tContext\tUse\t$/M in\t$/M out\tDedicated $/h"
ALL_USES = "managed, train, dedicated, own cluster"


@pytest.fixture
def arena() -> Iterator[FakeArena]:
    fake = FakeArena()
    fake.routes |= {
        ("GET", "compatible-models"): [
            CHECKPOINT,
            UNSCORED,
            GEMMA,
            TRAIN_ONLY,
            DEFAULT,
            KIMI,
        ],
        ("GET", "base-models"): SERVED,
    }
    yield from serve(fake)


def printed(arena: FakeArena, *args: str) -> list[str]:
    """The lines ``arena base-models ARGS`` prints on stdout, once it exits 0."""
    result = arena.cli("base-models", *args)
    assert result.exit_code == 0, result.output
    return result.stdout.splitlines()


def as_json(arena: FakeArena, *args: str) -> Any:
    result = arena.cli("--json", "base-models", *args)
    assert result.exit_code == 0, result.output
    return json.loads(result.stdout)


def test_list_prints_every_base_model_by_score_then_name_with_no_score_last(
    arena: FakeArena,
) -> None:
    """Without the checkpoint, and with the model Arena doesn't serve per token."""
    assert printed(arena, "list") == [
        HEADER,
        "moonshotai/Kimi-K3.1-Pro\t337\t\t1M\tmanaged\t2.40\t12.00\t",
        "google/gemma-4-31B-it\t260\t\t131K\tmanaged\t0.15\t0.42\t",
        (
            f"Qwen/Qwen3.6-35B-A3B (default)\t260\t35B\t262K\t{ALL_USES}"
            "\t0.075\t1.20\t3.60"
        ),
        "Qwen/Qwen3.5-9B\t240\t9.4B\t262K\ttrain, dedicated, own cluster\t\t\t",
        "deepseek-ai/DeepSeek-V4.1-Flash\t\t\t262K\tmanaged\t0.60\t2.00\t",
    ]


@pytest.mark.parametrize(
    ("total", "shown"),
    [
        (752_000_000, "0.8B"),
        (9_400_000_000, "9.4B"),
        (27_000_000_000, "27B"),
        (120_500_000_000, "120B"),
    ],
)
def test_a_models_size_is_in_billions(arena: FakeArena, total: int, shown: str) -> None:
    arena.routes[("GET", "compatible-models")] = [
        {**TRAIN_ONLY, "parameters": {"total": total, "active": None}}
    ]

    assert printed(arena, "list")[1].split("\t")[2] == shown


@pytest.mark.parametrize(
    ("use", "names"),
    [
        (
            "managed",
            [
                "moonshotai/Kimi-K3.1-Pro",
                "google/gemma-4-31B-it",
                "Qwen/Qwen3.6-35B-A3B",
                "deepseek-ai/DeepSeek-V4.1-Flash",
            ],
        ),
        ("train", ["Qwen/Qwen3.6-35B-A3B", "Qwen/Qwen3.5-9B"]),
        ("dedicated", ["Qwen/Qwen3.6-35B-A3B", "Qwen/Qwen3.5-9B"]),
        ("byoc", ["Qwen/Qwen3.6-35B-A3B", "Qwen/Qwen3.5-9B"]),
    ],
)
def test_use_keeps_the_models_with_that_use(
    arena: FakeArena, use: str, names: list[str]
) -> None:
    lines = printed(arena, "list", "--use", use)

    assert [line.split("\t")[0].removesuffix(" (default)") for line in lines[1:]] == (
        names
    )


def test_use_filters_the_json_too(arena: FakeArena) -> None:
    rows = as_json(arena, "list", "--use", "train")

    assert [row["hubId"] for row in rows] == [
        "Qwen/Qwen3.6-35B-A3B",
        "Qwen/Qwen3.5-9B",
    ]


def test_an_unknown_use_is_a_usage_error(arena: FakeArena) -> None:
    result = arena.cli("base-models", "list", "--use", "serve")

    assert result.exit_code == 2
    for use in ("managed", "train", "dedicated", "byoc"):
        assert use in result.stderr
    assert arena.calls == []


# show


def fields(lines: list[str]) -> dict[str, str]:
    return dict(line.split(": ", 1) for line in lines)


def test_show_prints_a_served_models_fields_as_lines(arena: FakeArena) -> None:
    shown = fields(printed(arena, "show", "Qwen/Qwen3.6-35B-A3B"))

    # The design doesn't say whether the list's own "Dedicated $/h" line stays too.
    shown.pop("dedicated $/h", None)
    assert shown == {
        "model": "Qwen/Qwen3.6-35B-A3B (default)",
        "score": "260",
        "params": "35B",
        "context": "262K",
        "use": ALL_USES,
        "$/m in": "0.075",
        "$/m out": "1.20",
        "name": "Qwen3.6-35B-A3B",
        "provider": "Alibaba",
        "tags": "recommended, vision",
        "dedicated": "l40sx1, 1\u00d7 L40S, $3.60/h",
    }


def test_show_finds_a_model_arena_does_not_serve_per_token(arena: FakeArena) -> None:
    """Its empty fields are left out, and it says why no class runs it."""
    assert fields(printed(arena, "show", "Qwen/Qwen3.5-9B")) == {
        "model": "Qwen/Qwen3.5-9B",
        "score": "240",
        "params": "9.4B",
        "context": "262K",
        "use": "train, dedicated, own cluster",
        "name": "Qwen3.5-9B",
        "dedicated": NO_CLASS,
    }


def test_show_of_an_unknown_model_names_the_command_that_lists_them(
    arena: FakeArena,
) -> None:
    result = arena.cli("base-models", "show", "Qwen/Nope")

    assert result.exit_code == 1, result.output
    assert (
        "Base model 'Qwen/Nope' not found. Run 'arena base-models list' to see available models."
        in " ".join(result.stderr.split())
    )
    assert result.stdout == ""


# --json


def test_a_served_models_json_is_its_view_plus_uses_and_scores(
    arena: FakeArena,
) -> None:
    row = {
        **served(DEFAULT, "0.075", "1.2", ["recommended", "vision"]),
        "uses": DEFAULT["uses"],
        "artificialAnalysis": DEFAULT["artificialAnalysis"],
    }

    assert as_json(arena, "list")[2] == row
    assert as_json(arena, "show", "Qwen/Qwen3.6-35B-A3B") == row


def test_a_model_not_served_per_token_has_the_same_json_fields_with_null_prices(
    arena: FakeArena,
) -> None:
    [row] = [row for row in as_json(arena, "list") if row["hubId"] == "Qwen/Qwen3.5-9B"]

    assert row == {
        "hubId": "Qwen/Qwen3.5-9B",
        "displayName": "Qwen3.5-9B",
        "provider": None,
        "contextTokens": 262_144,
        "parameters": {"total": 9_400_000_000, "active": None},
        "inputUsdPerMtok": None,
        "outputUsdPerMtok": None,
        "tags": [],
        "servingModes": ["dedicated", "byoc"],
        "dedicated": {"class": None, "reason": NO_CLASS},
        "default": False,
        "uses": GPU_USES,
        "artificialAnalysis": TRAIN_ONLY["artificialAnalysis"],
    }


def test_the_json_list_has_the_printed_order(arena: FakeArena) -> None:
    assert [row["hubId"] for row in as_json(arena, "list")] == [
        "moonshotai/Kimi-K3.1-Pro",
        "google/gemma-4-31B-it",
        "Qwen/Qwen3.6-35B-A3B",
        "Qwen/Qwen3.5-9B",
        "deepseek-ai/DeepSeek-V4.1-Flash",
    ]


# Failures


@pytest.mark.parametrize("path", ["compatible-models", "base-models"])
@pytest.mark.parametrize("command", [("list",), ("show", "Qwen/Qwen3.5-9B")])
def test_either_request_failing_prints_arenas_error_and_nothing_on_stdout(
    arena: FakeArena, command: tuple[str, ...], path: str
) -> None:
    arena.routes[("GET", path)] = refused

    result = arena.cli("base-models", *command)

    assert result.exit_code == 1, result.output
    assert "Not allowed here." in result.stderr
    assert result.stdout == ""
