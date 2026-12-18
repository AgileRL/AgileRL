# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""`arena agent deploy` sends main's `PromoteBody`."""

from __future__ import annotations

import pytest
from click.testing import CliRunner

from agilerl.cli import main, serving_fit_rows
from agilerl.cli_agent import deploy_body, deploy_target
from agilerl.cli_common import confirmed
from agilerl.exceptions import ArenaConfigError

VERSION = "01JEXAMPLEVERSION000000000"
HOSTED = {
    "id": "hosted",
    "name": "hosted",
    "kind": "hosted",
    "workloads": ["training", "deploy"],
    "availability": {"status": "online", "reason": None},
}
TRAIN_CLUSTER = {
    "id": "01JTRAINCLUSTER00000000000",
    "name": "lab-a100",
    "kind": "cluster",
    "workloads": ["training"],
    "availability": {"status": "online", "reason": None},
}
DEPLOY_CLUSTER = {
    "id": "01JDEPLOYCLUSTER0000000000",
    "name": "edge-serve",
    "kind": "cluster",
    "workloads": ["deploy"],
    "availability": {"status": "online", "reason": None},
}
TARGETS = [HOSTED, TRAIN_CLUSTER, DEPLOY_CLUSTER]
CLUSTER_TARGET = {"kind": "cluster", "clusterId": DEPLOY_CLUSTER["id"]}


def test_the_hosted_flag_is_the_hosted_target() -> None:
    assert deploy_target("hosted", TARGETS) == {"kind": "hosted"}


def test_a_deploy_cluster_name_is_that_cluster_by_id() -> None:
    assert deploy_target("edge-serve", TARGETS) == CLUSTER_TARGET


def test_a_name_that_is_not_a_deploy_target_fails_naming_the_deploy_targets() -> None:
    with pytest.raises(ArenaConfigError, match=r"edge-serve"):
        deploy_target("lab-a100", TARGETS)


def test_a_deploy_with_no_options_sends_the_version_alone() -> None:
    assert deploy_body({"modelVersionId": VERSION}, None, None, None) == {
        "modelVersionId": VERSION
    }


def test_a_deploy_sends_every_option_that_is_set() -> None:
    body = deploy_body(
        {"modelVersionId": VERSION}, CLUSTER_TARGET, "h100-80gb-x1", 8192
    )

    assert body == {
        "modelVersionId": VERSION,
        "compute": CLUSTER_TARGET,
        "resourceClassName": "h100-80gb-x1",
        "maxModelLen": 8192,
    }


def test_confirming_adds_the_price_and_changes_nothing_else() -> None:
    body = {"modelVersionId": VERSION, "resourceClassName": "h100-80gb-x1"}

    assert confirmed(body, 3.2) == {
        "modelVersionId": VERSION,
        "resourceClassName": "h100-80gb-x1",
        "confirmPricePerHourUsd": 3.2,
    }


def test_a_deploy_of_a_catalog_model_sends_its_hub_id() -> None:
    body = deploy_body(
        {"baseModel": "Qwen/Qwen3.6-35B-A3B"}, {"kind": "hosted"}, None, None
    )

    assert body == {"baseModel": "Qwen/Qwen3.6-35B-A3B", "compute": {"kind": "hosted"}}


def test_a_deploy_by_gpu_type_sends_the_type_for_arena_to_pick_the_count() -> None:
    body = deploy_body(
        {"modelVersionId": VERSION}, {"kind": "hosted"}, None, None, "l4"
    )

    assert body == {
        "modelVersionId": VERSION,
        "compute": {"kind": "hosted"},
        "gpuType": "l4",
    }


def test_serving_fit_lists_each_class_and_marks_the_one_its_gpu_type_picks() -> None:
    reply = [
        {
            "id": "hosted",
            "name": "hosted",
            "kind": "hosted",
            "classes": [
                {
                    "shape": shape,
                    "displayName": f"{gpus}x L4",
                    "gpuType": "l4",
                    "gpusPerNode": gpus,
                    "pricePerHour": float(gpus),
                    "room": "free",
                    "fits": gpus > 1,
                    "reason": None if gpus > 1 else "The weights need 40 GB a GPU.",
                    "cheapest": gpus == 2,
                }
                for shape, gpus in (("l4x1", 1), ("l4x2", 2), ("l4x4", 4))
            ],
            "gpuTypes": [{"gpuType": "l4", "shape": "l4x2", "reason": None}],
        }
    ]

    rows = serving_fit_rows(reply)

    assert [(row["class"], row["fits"], row["smallest"]) for row in rows] == [
        ("l4x1", False, False),
        ("l4x2", True, True),
        ("l4x4", True, False),
    ]
    assert rows[0]["reason"] == "The weights need 40 GB a GPU."
    assert rows[1]["compute"] == "hosted"


def test_serving_fit_shows_why_a_compute_has_no_classes() -> None:
    reply = [
        {
            "id": "01JDEPLOYCLUSTER0000000000",
            "name": "edge-serve",
            "kind": "cluster",
            "classes": [],
            "gpuTypes": [],
            "reason": "Three GPUs don't split this model.",
        }
    ]

    assert serving_fit_rows(reply) == [
        {"compute": "edge-serve", "reason": "Three GPUs don't split this model."}
    ]


def test_deploy_help_explains_gpu_class_and_context_defaults() -> None:
    result = CliRunner().invoke(main, ["agent", "deploy", "--help"])

    assert result.exit_code == 0, result.output
    words = " ".join(result.output.split())
    assert "required on GPUs" not in words
    assert "Optional on GPUs" in words
    assert "Without --gpu-type or --resource-class" in words
    assert "keeps the live class on the same compute" in words
    assert "picks the cheapest one that fits" in words
    assert "arena compute show hosted" in words
    assert "arena targets" not in words
    assert "Optional context limit in tokens" in words
    assert "On a first GPU deployment" in words
    assert "sizes the engine for the base model's full context" in words
    assert "a smaller limit" in words
    assert "A swap can reuse the live engine" in words
