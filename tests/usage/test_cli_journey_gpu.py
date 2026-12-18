# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""The paid half of the agent journey against a live Arena: live traces, train on a time range, eval, deploy, roll back (docs/design/af12-1-e2e-cli.md, promises 14 to 19).

Run only on purpose (``just e2e-gpu`` or the manual CI job): it spends up to
``ARENA_E2E_MAX_USD`` on GPUs.
"""

from __future__ import annotations

import os
import re
from datetime import datetime, timedelta, timezone

import pytest
from openai import OpenAI

from tests.usage.conftest import Agent, AgentKey, Arena, items, wait_for

pytestmark = [
    pytest.mark.e2e,
    pytest.mark.gpu,
    pytest.mark.xdist_group("e2e"),
    # Paid: runs only when asked for by name, never as part of a plain pytest run.
    pytest.mark.skipif(
        os.environ.get("ARENA_E2E_GPU") != "1", reason="ARENA_E2E_GPU=1 is not set"
    ),
]

# The most one play may spend; the --quote quote is checked against it first.
MAX_USD = float(os.environ.get("ARENA_E2E_MAX_USD", "20"))
QUOTE = re.compile(r"Train[^:]*: ~\$([\d.]+)")
# Calls made before the run, so its time range has rows.
CALLS = 4
TERMINAL_RUN = {"Succeeded", "Failed", "Stopped"}


def call(agent: Agent, key: AgentKey, text: str) -> str:
    reply = OpenAI(base_url=agent.url, api_key=key.token).chat.completions.create(
        model="agent", messages=[{"role": "user", "content": text}]
    )
    return reply.choices[0].message.content or ""


@pytest.fixture(scope="module")
def live_traces(arena: Arena, agent: Agent, agent_key: AgentKey) -> dict:
    """The live traces dataset's first page once it holds the calls, and the hours around them."""
    hour = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    hour_format = "%Y-%m-%dT%H:00"
    for n in range(CALLS):
        call(agent, agent_key, f"What is {n} plus {n}?")

    def closed() -> dict | None:
        page = arena.json("agent", "datasets", "rows", "traffic", "--agent", agent.id)
        # `open` is null while the unsealed rows can't be read: poll again.
        if page["open"] is None:
            return None
        return page if page["total"] - page["open"] >= CALLS else None

    # Training leaves out conversations still open; one closes 30 minutes after its last call.
    page = wait_for(closed, 45 * 60, f"{CALLS} closed conversations in traffic")
    return {
        "page": page,
        "from": hour.strftime(hour_format),
        "to": (hour + timedelta(hours=2)).strftime(hour_format),
    }


@pytest.fixture(scope="module")
def run(
    arena: Arena,
    agent: Agent,
    live_traces: dict,
    tmp_path_factory: pytest.TempPathFactory,
) -> dict:
    manifest = tmp_path_factory.mktemp("run") / "run.yaml"
    manifest.write_text("training_type: supervised\ndataset: traffic\nsteps: 3\n")
    hours = ("--from", live_traces["from"], "--to", live_traces["to"])
    dry = arena(
        "agent", "train", "-f", str(manifest), *hours, "--quote", "--agent", agent.id
    ).stdout
    quoted = QUOTE.search(dry)
    assert quoted, f"no quote in the --quote output:\n{dry}"
    if float(quoted.group(1)) > MAX_USD:
        pytest.fail(
            f"the run quotes ${quoted.group(1)}, over ARENA_E2E_MAX_USD ${MAX_USD:g}; nothing started"
        )
    started = arena.json(
        "agent", "train", "-f", str(manifest), *hours, "--yes", "--agent", agent.id
    )

    def finished() -> dict | None:
        shown = arena.json("agent", "runs", "show", started["id"], "--agent", agent.id)
        return shown if shown["phase"] in TERMINAL_RUN else None

    done = None
    try:
        done = wait_for(finished, 45 * 60, "run finished")
    finally:
        # Promise 19: a run the suite gave up on is stopped, not left billing.
        if done is None:
            arena("agent", "runs", "stop", started["id"], "--agent", agent.id, ok=False)
    return done


def run_version(arena: Arena, agent: Agent, run: dict) -> str:
    """The model version the run registered last (its last checkpoint)."""
    versions = [
        v
        for v in items(
            arena.json("agent", "model-versions", "list", "--agent", agent.id)
        )
        if v.get("runId") == run["id"]
    ]
    assert versions, f"run {run['id']} registered no model version"
    return max(versions, key=lambda v: v["createdAt"])["id"]


def test_the_live_traces_hold_the_calls(live_traces: dict) -> None:
    """Promise 14."""
    assert live_traces["page"]["total"] >= CALLS


def test_a_short_supervised_run_succeeds_with_a_checkpoint(
    arena: Arena, agent: Agent, run: dict
) -> None:
    """Promise 15."""
    assert run["phase"] == "Succeeded"
    assert run_version(arena, agent, run)


def test_an_eval_of_the_checkpoint_ends_with_scores(
    arena: Arena, agent: Agent, run: dict
) -> None:
    """Promise 16."""
    version = run_version(arena, agent, run)
    started = arena.json(
        "agent",
        "eval",
        "--version",
        version,
        "--compute",
        "hosted",
        "--yes",
        "--agent",
        agent.id,
    )

    def finished() -> dict | None:
        shown = arena.json(
            "agent", "eval-runs", "show", started["id"], "--agent", agent.id
        )
        return shown if shown["state"] != "running" else None

    report = wait_for(finished, 30 * 60, "suite run finished")
    assert report["state"] == "succeeded"
    assert all(eval_["result"] for eval_ in report["evals"])


def test_deploy_serves_the_checkpoint_then_rollback_serves_the_base_again(
    arena: Arena, agent: Agent, agent_key: AgentKey, run: dict
) -> None:
    """Promises 17 and 18: one test, since rollback needs the deploy before it."""
    version = run_version(arena, agent, run)
    base = arena.json("agent", "show", "--agent", agent.id)["deployment"][
        "modelVersionId"
    ]

    arena("agent", "deploy", "--version", version, "--yes", "--agent", agent.id)

    def serving(expected: str) -> dict | None:
        shown = arena.json("agent", "show", "--agent", agent.id)
        deployment = shown["deployment"]
        return (
            shown
            if deployment["modelVersionId"] == expected
            and shown["deploymentPhase"] == "Serving"
            else None
        )

    wait_for(lambda: serving(version), 30 * 60, "deployed checkpoint Serving")
    assert call(agent, agent_key, "Say hello.")

    arena("agent", "rollback", "--yes", "--agent", agent.id)
    wait_for(lambda: serving(base), 10 * 60, "base model Serving after rollback")
    assert call(agent, agent_key, "Say hello.")
