# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""A command's agent is --agent, then ARENA_AGENT, then the saved agent, and never a guess."""

from __future__ import annotations

import pytest

from agilerl.config import resolve_agent
from agilerl.exceptions import ArenaConfigError


@pytest.mark.parametrize(
    ("flag", "env", "saved", "expected"),
    [
        ("from-flag", "from-env", "saved", "from-flag"),
        (None, "from-env", "saved", "from-env"),
        (None, None, "saved", "saved"),
    ],
    ids=["flag-first", "env-next", "saved-last"],
)
def test_the_agent_comes_from_the_flag_then_the_environment_then_the_saved_agent(
    flag: str | None, env: str | None, saved: str | None, expected: str
) -> None:
    assert resolve_agent(flag, env, saved) == expected


def test_no_agent_anywhere_is_an_error() -> None:
    with pytest.raises(ArenaConfigError, match="No agent is selected"):
        resolve_agent(None, None, None)
