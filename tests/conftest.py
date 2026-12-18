# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""Keep each test away from the developer's ``~/.arena``, environment and log handler."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from pathlib import Path

import pytest

from agilerl import install_commands


@pytest.fixture(autouse=True)
def arena_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A fresh home directory, so ``~/.arena`` is empty."""
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    for name in ("ARENA_API_KEY", "ARENA_BASE_URL", "ARENA_AGENT", "ARENA_JSON"):
        monkeypatch.delenv(name, raising=False)
    return tmp_path


@pytest.fixture(autouse=True)
def install_method(monkeypatch: pytest.MonkeyPatch) -> str:
    """Upgrade commands as for a pip install, whatever installed the test environment."""
    monkeypatch.setattr(install_commands, "install_method", lambda: "pip")
    return "pip"


@pytest.fixture(autouse=True)
def detach_rich_handler() -> Iterator[None]:
    """Let log records reach pytest instead of the package's Rich handler."""
    logger = logging.getLogger("agilerl")
    handlers, propagate = logger.handlers[:], logger.propagate
    logger.handlers, logger.propagate = [], True
    yield
    logger.handlers, logger.propagate = handlers, propagate
