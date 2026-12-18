# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""``Arena.datasets`` reads a dataset's versions and sets its held-out split."""

from __future__ import annotations

import json

import httpx

from tests.test_sdk import arena_recording


def test_set_split_saves_the_held_out_fraction_as_a_new_version() -> None:
    sent: list[httpx.Request] = []

    arena_recording(sent).datasets.set_split("a1", "d1", held_out_fraction=0.3)

    assert (sent[0].method, sent[0].url.path) == (
        "POST",
        "/api/agents/a1/datasets/d1/versions",
    )
    assert json.loads(sent[0].content) == {"heldOutFraction": 0.3}


def test_set_split_can_reshuffle_alone() -> None:
    sent: list[httpx.Request] = []

    arena_recording(sent).datasets.set_split("a1", "d1", reshuffle=True)

    assert json.loads(sent[0].content) == {"heldOutFraction": None, "reshuffle": True}


def test_versions_lists_the_datasets_versions() -> None:
    sent: list[httpx.Request] = []

    arena_recording(sent).datasets.versions("a1", "d1")

    assert (sent[0].method, sent[0].url.path) == (
        "GET",
        "/api/agents/a1/datasets/d1/versions",
    )
