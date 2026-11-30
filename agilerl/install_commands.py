# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""Commands that upgrade agilerl in the environment it runs from, the way it was installed."""

from __future__ import annotations

import re
import sys
from functools import cache
from importlib import metadata
from pathlib import Path

DISTRIBUTION = "agilerl"


@cache
def install_method() -> str:
    """How this agilerl was installed.

    :return: ``"uv tool"`` for ``uv tool install``, ``"uv"`` for ``uv pip`` / ``uv add``,
        else ``"pip"``.
    """
    if Path(sys.prefix, "uv-receipt.toml").exists():
        return "uv tool"
    try:
        distribution = metadata.distribution(DISTRIBUTION)
    except metadata.PackageNotFoundError:
        # A source checkout has no dist-info.
        return "pip"
    installer = distribution.read_text("INSTALLER")
    if installer is not None and installer.strip() == "uv":
        return "uv"
    return "pip"


def upgrade_command(requirement: str) -> list[str]:
    """The argv that upgrades agilerl in this environment.

    :param requirement: ``agilerl`` with any extras, e.g. ``agilerl[dev]``.
    :return: ``uv tool upgrade``, which keeps the tool's extras and index, or an
        install of ``requirement`` into ``sys.executable``.
    """
    method = install_method()
    if method == "uv tool":
        return ["uv", "tool", "upgrade", DISTRIBUTION]
    if method == "uv":
        return ["uv", "pip", "install", "--python", sys.executable, "-U", requirement]
    return [sys.executable, "-m", "pip", "install", "-U", requirement]


def command_text(argv: list[str]) -> str:
    """``argv`` as one shell line, double-quoting words a shell would expand.

    :param argv: Command and arguments.
    :return: The line to paste into a shell.
    """
    plain = re.compile(r"[\w./:=-]+")
    return " ".join(word if plain.fullmatch(word) else f'"{word}"' for word in argv)


def upgrade_hint(requirement: str) -> str:
    """The upgrade command to show the user.

    :param requirement: ``agilerl`` with any extras.
    :return: The command line that :func:`upgrade_command` runs.
    """
    return command_text(upgrade_command(requirement))
