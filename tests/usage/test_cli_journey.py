# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""The agent journey through the CLI and the OpenAI SDK against a live Arena: the api tier (docs/design/af12-1-e2e-cli.md, promises 1 to 13)."""

from __future__ import annotations

from pathlib import Path

import pytest
from openai import OpenAI

from tests.usage.conftest import DATA, Agent, AgentKey, Arena, items, wait_for

pytestmark = [pytest.mark.e2e, pytest.mark.xdist_group("e2e")]

# The three calls promises 3 to 5 make, which promise 6 finds in the traces.
CALLS = 3
WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "The weather in a city.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}
# Each training kind's fixture dataset, and whether it is scored by the rubric.
KINDS = {
    "supervised": ("tickets", False),
    "preference": ("prefs", False),
    "reinforcement": ("math", True),
    "distillation": ("math", True),
}
DATASETS = {
    "tickets": (
        "sft.csv",
        "sft",
        '{"format": "prompt_target", "prompt": "instruction", "target": "response"}',
    ),
    "prefs": (
        "prefs.csv",
        "preference",
        '{"prompt": "prompt", "chosen": "chosen", "rejected": "rejected"}',
    ),
    "math": (
        "reasoning.csv",
        "reasoning",
        '{"question": "question", "answer": "answer"}',
    ),
}
# Rows in each fixture file, counted by hand.
FIXTURE_ROWS = 3


def client(agent: Agent, key: AgentKey) -> OpenAI:
    return OpenAI(base_url=agent.url, api_key=key.token)


def upload(arena: Arena, agent: Agent, name: str) -> dict:
    """Upload fixture dataset ``name`` and wait until it is Ready."""
    file, kind, columns = DATASETS[name]
    uploaded = arena.json(
        "agent", "datasets", "upload", str(DATA / file), "--name", name,
        "--kind", kind, "--columns", columns, "--agent", agent.id,
    )  # fmt: skip

    def ready() -> dict | None:
        shown = arena.json(
            "agent", "datasets", "show", uploaded["id"], "--agent", agent.id
        )
        return shown if shown["phase"] == "Ready" else None

    return wait_for(ready, 120, f"dataset {name} Ready")


@pytest.fixture(scope="module")
def datasets(arena: Arena, agent: Agent) -> dict[str, dict]:
    return {name: upload(arena, agent, name) for name in DATASETS}


@pytest.fixture(scope="module")
def rubric(arena: Arena, agent: Agent) -> str:
    arena(
        "agent", "rubrics", "create", "e2e-reward", "--file", str(DATA / "reward.py"),
        "--entrypoint", "reward_fn", "--agent", agent.id,
    )  # fmt: skip
    return "e2e-reward"


@pytest.fixture(scope="module")
def teacher(arena: Arena, agent: Agent) -> str:
    """The smallest model offered on both managed and dedicated serving, other than the agent's own, for distillation to learn from."""
    listed = items(arena.json("base-models", "list"))
    models = [
        m
        for m in listed
        if {"managed", "dedicated"} <= set(m["servingModes"])
        and m["parameters"]
        and m["hubId"] != agent.model
    ]
    assert models, (
        f"no sized managed and dedicated model other than {agent.model} to teach; "
        f"listed: {[m['hubId'] for m in listed]}"
    )
    return min(models, key=lambda m: (m["parameters"]["total"], m["hubId"]))["hubId"]


def test_create_from_a_manifest_serves_the_manifests_model_on_managed(
    arena: Arena, agent: Agent
) -> None:
    """Promise 1."""
    shown = arena.json("agent", "show", "--agent", agent.id)

    assert shown["name"] == agent.name
    assert shown["deployment"]["servingMode"] == "managed"
    assert shown["deployment"]["managedModel"] == agent.model


def test_the_deployment_reaches_serving(arena: Arena, agent: Agent) -> None:
    """Promise 2."""

    def serving() -> str | None:
        phase = arena.json("agent", "show", "--agent", agent.id)["deploymentPhase"]
        return phase if phase == "Serving" else None

    assert wait_for(serving, 120, "deployment Serving") == "Serving"


def test_the_sdk_gets_a_whole_answer_with_usage(
    agent: Agent, agent_key: AgentKey
) -> None:
    """Promise 3."""
    reply = client(agent, agent_key).chat.completions.create(
        model="agent", messages=[{"role": "user", "content": "Say hello in one word."}]
    )

    assert reply.choices[0].message.content
    assert reply.usage is not None
    assert reply.usage.completion_tokens > 0


def test_the_sdk_streams_content_then_usage(agent: Agent, agent_key: AgentKey) -> None:
    """Promise 4."""
    stream = client(agent, agent_key).chat.completions.create(
        model="agent",
        messages=[{"role": "user", "content": "Count from one to three."}],
        stream=True,
        stream_options={"include_usage": True},
    )
    chunks = list(stream)

    assert any(c.choices and c.choices[0].delta.content for c in chunks)
    assert chunks[-1].usage is not None


def test_the_sdk_gets_a_tool_call_when_one_is_required(
    agent: Agent, agent_key: AgentKey
) -> None:
    """Promise 5."""
    reply = client(agent, agent_key).chat.completions.create(
        model="agent",
        messages=[{"role": "user", "content": "What's the weather in Paris?"}],
        tools=[WEATHER_TOOL],
        tool_choice="required",
    )

    calls = reply.choices[0].message.tool_calls
    assert calls
    assert calls[0].function.name == "get_weather"


def test_the_calls_appear_in_the_agents_traces(arena: Arena, agent: Agent) -> None:
    """Promise 6."""

    def traced() -> int | None:
        count = len(items(arena.json("agent", "traces", "list", "--agent", agent.id)))
        return count if count >= CALLS else None

    assert wait_for(traced, 180, f"{CALLS} traces") >= CALLS


def test_an_uploaded_dataset_is_ready_with_its_rows(datasets: dict[str, dict]) -> None:
    """Promise 7."""
    assert datasets["tickets"]["rowCount"] == FIXTURE_ROWS


def test_a_rubric_shows_the_file_it_was_made_from(
    arena: Arena, agent: Agent, rubric: str
) -> None:
    """Promise 8."""
    shown = arena("agent", "rubrics", "show", rubric, "--agent", agent.id).stdout

    assert "def reward_fn(completion: str, answer: str, question: str)" in shown


def test_prompt_versions_show_the_file_each_was_made_from(
    arena: Arena, agent: Agent
) -> None:
    """Promise 9."""
    arena(
        "agent",
        "prompts",
        "create",
        "e2e-system",
        "-f",
        str(DATA / "prompt-v1.txt"),
        "--agent",
        agent.id,
    )
    arena(
        "agent",
        "prompts",
        "push",
        "e2e-system",
        "-f",
        str(DATA / "prompt-v2.txt"),
        "--agent",
        agent.id,
    )

    v1 = arena("agent", "prompts", "show", "e2e-system:v1", "--agent", agent.id).stdout
    v2 = arena("agent", "prompts", "show", "e2e-system:v2", "--agent", agent.id).stdout

    assert (DATA / "prompt-v1.txt").read_text().strip() in v1
    assert (DATA / "prompt-v2.txt").read_text().strip() in v2


def test_a_created_environment_is_listed(arena: Arena, agent: Agent) -> None:
    """Promise 10."""
    arena("agent", "environments", "create", "e2e-env", "--agent", agent.id)

    names = [
        e["name"]
        for e in items(arena.json("agent", "environments", "list", "--agent", agent.id))
    ]
    assert "e2e-env" in names


@pytest.mark.parametrize("kind", sorted(KINDS))
def test_a_quote_of_each_training_kind_passes_and_starts_no_run(
    arena: Arena,
    agent: Agent,
    datasets: dict[str, dict],
    rubric: str,
    kind: str,
    tmp_path: Path,
    request: pytest.FixtureRequest,
) -> None:
    """Promise 11."""
    dataset, scored = KINDS[kind]
    manifest = tmp_path / "run.yaml"
    lines = [f"training_type: {kind}", f"dataset: {dataset}", "steps: 3"]
    if scored:
        lines.append(f"rubric: {rubric}")
    if kind == "distillation":
        lines.append(f"teacher: {request.getfixturevalue('teacher')}")
    text = "\n".join(lines) + "\n"
    manifest.write_text(text)
    print(text)

    arena("agent", "train", "-f", str(manifest), "--quote", "--agent", agent.id)

    assert items(arena.json("agent", "runs", "list", "--agent", agent.id)) == []


def test_an_unknown_manifest_field_fails_naming_it_and_starts_no_run(
    arena: Arena, agent: Agent, datasets: dict[str, dict], tmp_path: Path
) -> None:
    """Promise 12."""
    manifest = tmp_path / "run.yaml"
    manifest.write_text(
        "training_type: supervised\ndataset: tickets\nsteps: 3\nlearning_rat: 0.1\n"
    )

    result = arena(
        "agent",
        "train",
        "-f",
        str(manifest),
        "--quote",
        "--agent",
        agent.id,
        ok=False,
    )

    assert result.returncode != 0
    assert "learning_rat" in result.stderr + result.stdout
    assert items(arena.json("agent", "runs", "list", "--agent", agent.id)) == []
