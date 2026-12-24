# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""Old ``agilerl`` imports fail with advice; the 3.x surface still imports."""

import importlib
from importlib.metadata import version

import pytest

import agilerl


@pytest.mark.parametrize(
    "statement",
    [
        "import agilerl.algorithms",
        "from agilerl.algorithms import GRPO",
        "from agilerl import training",
        "from agilerl.utils.utils import create_population",
    ],
)
def test_2x_framework_import_names_the_framework_pin(statement: str) -> None:
    with pytest.raises(
        ModuleNotFoundError, match=r'\.venv-agilerl2/bin/pip install "agilerl<3"'
    ):
        exec(statement, {})


@pytest.mark.parametrize(
    "statement",
    [
        "import agilerl.arena",
        "import agilerl.arena.client",
        "from agilerl.arena import ArenaClient",
        "from agilerl.arena.client import ArenaClient",
    ],
)
def test_1x_arena_import_names_the_rename(statement: str) -> None:
    with pytest.raises(ModuleNotFoundError) as raised:
        exec(statement, {})

    message = str(raised.value)
    assert "agilerl.arena has been renamed to agilerl" in message
    assert "agilerl.arena.client -> agilerl.client" in message
    assert "from agilerl import ArenaClient" in message
    assert "agilerl<3" not in message


def test_3x_names_still_import_and_unknown_names_fail_plainly() -> None:
    exec("from agilerl import ArenaClient", {})

    with pytest.raises(ModuleNotFoundError) as raised:
        importlib.import_module("agilerl.not_a_module")

    assert "agilerl<3" not in str(raised.value)


def test_agilerl_exports_the_distribution_version() -> None:
    assert agilerl.__version__ == version("agilerl")
