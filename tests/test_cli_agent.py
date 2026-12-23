# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""`arena agent deploy` sends main's `PromoteBody`, and shows Arena's refusal of a retired model.

`arena agent create -f` creates an agent on a cluster's own provider account.
"""

from __future__ import annotations

import json
import re
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import httpx
import pytest
import yaml
from click.testing import CliRunner, Result

from agilerl.cli import main, serving_fit_rows
from agilerl.cli_agent import deploy_body, deploy_target
from agilerl.cli_common import confirmed
from agilerl.client import ArenaClient
from agilerl.exceptions import ArenaConfigError, ArenaError
from agilerl.sdk import Arena
from tests.test_cli_command_cleanup import AGENT, ROOT, FakeArena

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
RETIRED = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
# Arena's 400 for a switch to a retired managed model (AF14.880 D2), word for word.
RETIRED_REFUSAL = {
    "error": "Bad Request",
    "description": (
        "deepseek-ai/DeepSeek-V4.1-Flash-1017 is retired. "
        "Use deepseek-ai/DeepSeek-V4.1-Flash-1214 instead."
    ),
}


@pytest.fixture
def arena() -> Iterator[FakeArena]:
    server = FakeArena()
    # A short poll, so shutdown returns at once.
    thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
    )
    thread.start()
    yield server
    server.shutdown()
    server.server_close()


def refuse_retired(_query: dict[str, str]) -> tuple[int, dict[str, Any]]:
    """Arena's answer to a deploy, or its check, naming ``RETIRED``."""
    return 400, RETIRED_REFUSAL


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


def test_deploy_of_a_retired_model_exits_non_zero_printing_arenas_refusal(
    arena: FakeArena,
) -> None:
    """AF14.880 promise 10: the CLI shows Arena's refusal word for word."""
    arena.routes[("POST", f"{ROOT}/deployments")] = refuse_retired
    arena.routes[("POST", f"{ROOT}/deployments/check")] = refuse_retired

    result = arena.agent("deploy", "--base-model", RETIRED, "--yes")

    assert result.exit_code != 0, result.output
    assert RETIRED_REFUSAL["description"] in " ".join(result.output.split())


def test_sdk_deploy_of_a_retired_model_raises_arenas_refusal() -> None:
    """AF14.880 promise 10: the SDK raises ``ArenaError`` with Arena's refusal."""

    def answer(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json=RETIRED_REFUSAL)

    client = ArenaClient(api_key="test-key", base_url="https://arena.test")
    client.http = httpx.Client(
        base_url="https://arena.test/api", transport=httpx.MockTransport(answer)
    )

    with pytest.raises(ArenaError, match=re.escape(RETIRED_REFUSAL["description"])):
        Arena(client).deployments.deploy(AGENT, base_model=RETIRED)


class RecordingArena(ThreadingHTTPServer):
    """Arena on loopback: lists ``TARGETS`` as compute, creates every agent, and records each request."""

    def __init__(self) -> None:
        self.requests: list[tuple[str, str, object]] = []
        arena = self

        class Handler(BaseHTTPRequestHandler):
            def answer(self) -> None:
                length = int(self.headers.get("Content-Length", 0))
                sent = json.loads(self.rfile.read(length)) if length else None
                arena.requests.append((self.command, self.path, sent))
                created = {"id": "01JAGENT000000000000000000", "name": "support-bot"}
                body = json.dumps(
                    TARGETS if self.path == "/api/compute" else created
                ).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            do_GET = do_POST = answer

            def log_message(self, *_args: object) -> None:
                pass

        super().__init__(("127.0.0.1", 0), Handler)


@contextmanager
def listening() -> Iterator[RecordingArena]:
    server = RecordingArena()
    # A short poll, so shutdown returns at once.
    thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
    )
    thread.start()
    yield server
    server.shutdown()
    server.server_close()


@pytest.fixture
def recording_arena() -> Iterator[RecordingArena]:
    with listening() as server:
        yield server


def create(arena: RecordingArena, directory: Path, serving: dict) -> Result:
    """Run ``arena agent create -f`` on a manifest with *serving*, saved in *directory*."""
    manifest = directory / "agent.yaml"
    manifest.write_text(
        yaml.safe_dump(
            {
                "name": "support-bot",
                "model": {"base": "openai/gpt-oss-120b"},
                "serving": serving,
            }
        )
    )
    url = f"http://127.0.0.1:{arena.server_address[1]}"
    options = ["--api-key", "cli-key", "--base-url", url]
    return CliRunner().invoke(main, [*options, "agent", "create", "-f", str(manifest)])


def warm_cli() -> None:
    """Run one refused create: the first command in a process loads the CLI's commands and its HTTP client.

    Called at import, so collection pays for it and no test's timing does.
    """
    with listening() as server, TemporaryDirectory() as directory:
        create(server, Path(directory), {"mode": "spot"})


warm_cli()


def test_create_on_a_clusters_own_provider_account_posts_the_agent_once(
    recording_arena: RecordingArena, tmp_path: Path
) -> None:
    result = create(
        recording_arena, tmp_path, {"compute": "edge-serve", "cluster_llm": True}
    )

    assert result.exit_code == 0, result.output
    posts = [
        (path, body)
        for method, path, body in recording_arena.requests
        if method == "POST"
    ]
    assert posts == [
        (
            "/api/agents",
            {
                "name": "support-bot",
                "baseModel": "openai/gpt-oss-120b",
                "deploymentType": "byoc",
                "clusterId": DEPLOY_CLUSTER["id"],
                "clusterLlm": True,
            },
        )
    ]


@pytest.mark.parametrize(
    "serving",
    [
        pytest.param({}, id="no-compute"),
        pytest.param({"compute": "hosted"}, id="hosted"),
        pytest.param({"compute": "edge-serve", "mode": "dedicated"}, id="mode"),
        pytest.param({"mode": "managed"}, id="managed-without-compute"),
        pytest.param(
            {"compute": "edge-serve", "resource_class": "l4"}, id="resource-class"
        ),
        pytest.param({"compute": "edge-serve", "gpu_type": "l4"}, id="gpu-type"),
    ],
)
def test_create_with_cluster_llm_and_other_serving_choices_stops_before_any_request(
    recording_arena: RecordingArena, tmp_path: Path, serving: dict[str, str]
) -> None:
    result = create(recording_arena, tmp_path, {**serving, "cluster_llm": True})

    assert result.exit_code == 2, result.output
    assert (
        "serving.cluster_llm needs compute, the name of one of your clusters, and takes no mode, resource_class or gpu_type."
        in result.stderr
    )
    assert recording_arena.requests == []


@pytest.mark.parametrize("value", ["true", 1, None], ids=["text", "number", "empty"])
def test_create_with_cluster_llm_neither_true_nor_false_stops_before_any_request(
    recording_arena: RecordingArena, tmp_path: Path, value: object
) -> None:
    result = create(
        recording_arena, tmp_path, {"compute": "edge-serve", "cluster_llm": value}
    )

    assert result.exit_code == 2, result.output
    assert "serving.cluster_llm must be true or false." in result.stderr
    assert recording_arena.requests == []
