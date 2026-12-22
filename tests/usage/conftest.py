# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""The e2e CLI suite's session: the CLI against a live Arena, one agent and one agent key (docs/design/af12-1-e2e-cli.md)."""

from __future__ import annotations

import json
import os
import secrets
import shutil
import subprocess
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest

DATA = Path(__file__).parent / "e2e_data"
BASE_URL = os.environ.get("ARENA_E2E_BASE_URL", "")
# Partner keys act for the user this header names; the suite's is fixed.
EXTERNAL_USER = "arena-e2e"
# A killed run's agents are swept once they are this old; a live run's are younger.
SWEEP_AGE = timedelta(hours=2)
# Polls a live service; each wait has its own deadline.
POLL_SECONDS = 5


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers", "e2e: runs against a live Arena (ARENA_E2E_BASE_URL)"
    )
    config.addinivalue_line("markers", "gpu: spends GPU time on that Arena")


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    if BASE_URL:
        return
    skip = pytest.mark.skip(reason="ARENA_E2E_BASE_URL is not set")
    for item in items:
        if "e2e" in item.keywords:
            item.add_marker(skip)


@dataclass(frozen=True)
class Arena:
    """Runs the installed ``arena`` CLI as the e2e user, with its own home."""

    home: Path
    api_key: str = field(repr=False)

    def __call__(self, *args: str, ok: bool = True) -> subprocess.CompletedProcess[str]:
        """Run ``arena ARGS``; a non-zero exit fails the test unless ``ok`` is False."""
        # The caller's environment (proxies, CA bundles) minus any Arena settings of its own.
        env = {k: v for k, v in os.environ.items() if not k.startswith("ARENA_")}
        env |= {
            "HOME": str(self.home),
            "ARENA_BASE_URL": BASE_URL,
            "ARENA_API_KEY": self.api_key,
        }
        result = subprocess.run(
            [shutil.which("arena") or "arena", *args],
            env=env,
            capture_output=True,
            text=True,
            stdin=subprocess.DEVNULL,
            check=False,
        )
        if ok and result.returncode != 0:
            pytest.fail(
                f"arena {' '.join(args)} exited {result.returncode}:\n{result.stderr}{result.stdout}"
            )
        return result

    def json(self, *args: str) -> Any:
        """Run ``arena --json ARGS`` and parse its output."""
        return json.loads(self("--json", *args).stdout)


def items(document: Any) -> list[dict]:
    """The rows of a list reply, paged (``{"items": [...]}``) or bare."""
    return document["items"] if isinstance(document, dict) else document


def wait_for(check: Callable[[], Any], seconds: float, what: str) -> Any:
    """Poll ``check`` until it returns something truthy; fail naming ``what`` and the last value after ``seconds``."""
    deadline = time.monotonic() + seconds
    last = None
    while time.monotonic() < deadline:
        last = check()
        if last:
            return last
        time.sleep(POLL_SECONDS)
    pytest.fail(f"{what} not reached in {seconds:.0f} s; last seen: {last!r}")


@pytest.fixture(scope="session")
def arena(tmp_path_factory: pytest.TempPathFactory) -> Arena:
    return Arena(tmp_path_factory.mktemp("arena-home"), os.environ["ARENA_E2E_API_KEY"])


@pytest.fixture(scope="session")
def partner() -> Iterator[httpx.Client]:
    """The e2e org's partner key, which only mints agent keys."""
    with httpx.Client(
        base_url=f"{BASE_URL}/api",
        headers={
            "Authorization": f"Bearer {os.environ['ARENA_E2E_PARTNER_KEY']}",
            "X-External-User-Id": EXTERNAL_USER,
        },
        timeout=30,
    ) as client:
        yield client


def sweep(arena: Arena) -> None:
    """Archive the ``e2e-*`` agents a killed run left, once older than ``SWEEP_AGE``."""
    cutoff = datetime.now(UTC) - SWEEP_AGE
    for agent in items(arena.json("agent", "list")):
        created = datetime.fromisoformat(agent["createdAt"])
        if (
            agent["name"].startswith("e2e-")
            and not agent.get("archivedAt")
            and created < cutoff
        ):
            arena("agent", "archive", "--agent", agent["id"], "--yes")


@dataclass(frozen=True)
class Agent:
    """The session's agent and the managed model it serves."""

    id: str
    name: str
    model: str
    url: str


def cheapest_managed_model(arena: Arena) -> str:
    """The managed model with the lowest output price, unless ARENA_E2E_MODEL names one."""
    if os.environ.get("ARENA_E2E_MODEL"):
        return os.environ["ARENA_E2E_MODEL"]
    models = [
        m
        for m in items(arena.json("base-models", "list"))
        if "managed" in m["servingModes"]
    ]
    return min(models, key=lambda m: float(m["outputUsdPerMtok"]))["hubId"]


@pytest.fixture(scope="session")
def agent(arena: Arena, tmp_path_factory: pytest.TempPathFactory) -> Iterator[Agent]:
    """A managed agent for the session, archived at the end whatever happened."""
    sweep(arena)
    name = f"e2e-{os.environ.get('CI_JOB_ID') or secrets.token_hex(4)}"
    model = cheapest_managed_model(arena)
    manifest = tmp_path_factory.mktemp("agent") / "agent.yaml"
    manifest.write_text(
        f"name: {name}\nmodel:\n  base: {model}\nserving: {{mode: managed}}\n"
    )
    created = arena.json("agent", "create", "-f", str(manifest))
    try:
        shown = arena.json("agent", "show", "--agent", created["id"])
        yield Agent(created["id"], name, model, f"{shown['url']}/v1")
    finally:
        # Promise 13: the archived agent is gone from the org's view.
        arena("agent", "archive", "--agent", created["id"], "--yes")
        shown = arena("agent", "show", "--agent", created["id"], ok=False)
        assert "404" in shown.stderr + shown.stdout, (
            f"archived agent still shown: {shown.stdout}"
        )


@dataclass(frozen=True)
class AgentKey:
    """A key that calls the agent's URL."""

    id: str
    token: str = field(repr=False)


@pytest.fixture(scope="session")
def agent_key(agent: Agent, partner: httpx.Client, arena: Arena) -> Iterator[AgentKey]:
    """An agent key minted with the partner key, revoked at the end."""
    reply = partner.post(f"agents/{agent.id}/keys", json={"label": "af12-1 e2e"})
    reply.raise_for_status()
    key = AgentKey(reply.json()["id"], reply.json()["token"])
    try:
        yield key
    finally:
        # Promise 13: a revoked key is refused.
        arena("agent", "keys", "revoke", key.id, "--agent", agent.id, "--yes")
        refused = httpx.post(
            f"{agent.url}/chat/completions",
            headers={"Authorization": f"Bearer {key.token}"},
            json={"model": "agent", "messages": [{"role": "user", "content": "hi"}]},
            timeout=30,
        )
        assert refused.status_code == 401, f"a revoked key got {refused.status_code}"
