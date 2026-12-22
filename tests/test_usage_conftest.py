# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""The e2e suite's Arena and AgentKey keep their keys out of tracebacks."""

from __future__ import annotations

from pathlib import Path

from tests.usage.conftest import AgentKey, Arena


def test_arena_repr_hides_the_api_key() -> None:
    assert "secret-token" not in repr(Arena(Path("x"), "secret-token"))


def test_agent_key_repr_hides_the_token() -> None:
    assert "secret-token" not in repr(AgentKey("key-id", "secret-token"))
