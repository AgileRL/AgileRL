# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""``Arena.agents.create`` sends at most one of ``baseModel``, ``managedModel`` and ``modelVersionId``; a run can replace another."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import get_args, get_type_hints

import httpx
import pytest

from agilerl import sdk
from agilerl.client import ArenaClient
from agilerl.exceptions import ArenaAPIError
from agilerl.sdk import Arena

AGENT = "01JA0000000000000000000001"
VERSION = "01JV0000000000000000000001"
# The type of one deployment's reply, generated from Arena's API.
DEPLOYMENT_STATUS_VIEW = (
    Path(__file__).parents[3]
    / "platform/frontend/src/api-types/DeploymentStatusView.ts"
)


def arena_recording(sent: list[httpx.Request]) -> Arena:
    """An SDK whose client records each request and answers 201."""

    def answer(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(201, json={"id": "01JA0000000000000000000001"})

    client = ArenaClient(api_key="test-key", base_url="https://arena.test")
    client.http = httpx.Client(
        base_url="https://arena.test/api", transport=httpx.MockTransport(answer)
    )
    return Arena(client)


def arena_refusing(status: int, description: str) -> Arena:
    """An SDK whose Arena answers every request with ``status`` and ``description``."""

    def answer(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            status, json={"error": "refused", "description": description}
        )

    client = ArenaClient(api_key="test-key", base_url="https://arena.test")
    client.http = httpx.Client(
        base_url="https://arena.test/api", transport=httpx.MockTransport(answer)
    )
    return Arena(client)


def test_create_sends_base_model_when_given_it() -> None:
    sent: list[httpx.Request] = []

    arena_recording(sent).agents.create("small", base_model="Qwen/Qwen3.5-0.8B")

    assert len(sent) == 1
    body = json.loads(sent[0].content)
    assert body["baseModel"] == "Qwen/Qwen3.5-0.8B"
    assert body.get("managedModel") is None


@pytest.mark.parametrize(
    "models",
    [
        {"base_model": "Qwen/Qwen3.5-0.8B", "managed_model": "zai-org/GLM-5.3-Flash"},
        {
            "base_model": "Qwen/Qwen3.5-0.8B",
            "model_version_id": "01JA0000000000000000000002",
        },
    ],
    ids=["both", "base-and-version"],
)
def test_create_refuses_two_models_before_any_request(
    models: dict[str, str],
) -> None:
    sent: list[httpx.Request] = []

    with pytest.raises(ValueError, match=r"base_model|managed_model"):
        arena_recording(sent).agents.create("small", **models)

    assert sent == []


def test_create_with_no_model_sends_none_and_arena_picks_its_default() -> None:
    sent: list[httpx.Request] = []

    arena_recording(sent).agents.create("small")

    body = json.loads(sent[0].content)
    assert body == {"name": "small", "description": None}


def test_create_from_a_checkpoint_sends_its_version_and_only_the_serving_fields_given() -> (
    None
):
    sent: list[httpx.Request] = []

    arena_recording(sent).agents.create(
        "support-b",
        model_version_id="01JA0000000000000000000002",
        resource_class_name="l4",
        confirm_price_per_hour_usd=2.0,
    )

    body = json.loads(sent[0].content)
    assert body == {
        "name": "support-b",
        "description": None,
        "modelVersionId": "01JA0000000000000000000002",
        "resourceClassName": "l4",
        "confirmPricePerHourUsd": 2.0,
    }


def test_create_by_gpu_type_sends_the_type() -> None:
    sent: list[httpx.Request] = []

    arena_recording(sent).agents.create(
        "support-c",
        base_model="Qwen/Qwen3.5-4B",
        deployment_type="dedicated",
        gpu_type="l4",
    )

    body = json.loads(sent[0].content)
    assert body == {
        "name": "support-c",
        "description": None,
        "baseModel": "Qwen/Qwen3.5-4B",
        "deploymentType": "dedicated",
        "gpuType": "l4",
    }


def test_create_on_a_clusters_own_provider_account_sends_cluster_llm() -> None:
    sent: list[httpx.Request] = []

    arena_recording(sent).agents.create(
        "support-bot",
        base_model="openai/gpt-oss-120b",
        deployment_type="byoc",
        cluster_id="01JC0000000000000000000001",
        cluster_llm=True,
    )

    body = json.loads(sent[0].content)
    assert body == {
        "name": "support-bot",
        "description": None,
        "baseModel": "openai/gpt-oss-120b",
        "deploymentType": "byoc",
        "clusterId": "01JC0000000000000000000001",
        "clusterLlm": True,
    }


@pytest.mark.parametrize(
    "choice", [{}, {"cluster_llm": False}], ids=["left-out", "false"]
)
def test_create_on_a_cluster_without_cluster_llm_leaves_it_out(
    choice: dict[str, bool],
) -> None:
    sent: list[httpx.Request] = []

    arena_recording(sent).agents.create(
        "support-bot",
        base_model="Qwen/Qwen3.5-4B",
        deployment_type="byoc",
        cluster_id="01JC0000000000000000000001",
        **choice,
    )

    body = json.loads(sent[0].content)
    assert body == {
        "name": "support-bot",
        "description": None,
        "baseModel": "Qwen/Qwen3.5-4B",
        "deploymentType": "byoc",
        "clusterId": "01JC0000000000000000000001",
    }


def test_a_run_created_to_replace_another_names_it_and_a_plain_one_does_not() -> None:
    sent: list[httpx.Request] = []
    arena = arena_recording(sent)

    arena.training_runs.create(
        "01JA0000000000000000000001", {"training_type": "reinforcement"}
    )
    arena.training_runs.create(
        "01JA0000000000000000000001",
        {"training_type": "reinforcement"},
        replaces="01JA0000000000000000000009",
    )

    assert "replaces" not in sent[0].url.params
    assert sent[1].url.params["replaces"] == "01JA0000000000000000000009"


def test_base_models_get_sends_the_hub_id_slash_as_a_path_separator() -> None:
    sent: list[httpx.Request] = []

    arena_recording(sent).base_models.get("Qwen/Qwen3-8B")

    assert [(request.method, request.url.path) for request in sent] == [
        ("GET", "/api/base-models/Qwen/Qwen3-8B")
    ]


def test_model_versions_get_reads_the_one_version_route() -> None:
    sent: list[httpx.Request] = []

    arena_recording(sent).model_versions.get(
        "01JA0000000000000000000001", "01JV0000000000000000000001"
    )

    assert [(request.method, request.url.path) for request in sent] == [
        (
            "GET",
            "/api/agents/01JA0000000000000000000001/model-versions/01JV0000000000000000000001",
        )
    ]


def test_summary_reads_the_summary_route_with_the_page_and_sort() -> None:
    sent: list[httpx.Request] = []

    arena_recording(sent).agents.summary(page_size=10, sort="lastActiveAt")

    assert [(r.method, r.url.path, dict(r.url.params)) for r in sent] == [
        ("GET", "/api/agents/summary", {"pageSize": "10", "sort": "lastActiveAt"})
    ]


def test_eval_suites_resolved_names_the_version_when_given() -> None:
    sent: list[httpx.Request] = []
    arena = arena_recording(sent)

    arena.eval_suites.resolved("01JA0000000000000000000001", "release")
    arena.eval_suites.resolved("01JA0000000000000000000001", "release", version=2)

    assert [str(request.url) for request in sent] == [
        "https://arena.test/api/agents/01JA0000000000000000000001/eval-suites/release/resolved",
        "https://arena.test/api/agents/01JA0000000000000000000001/eval-suites/release/resolved?version=2",
    ]


def test_evals_create_posts_the_file_text(tmp_path: Path) -> None:
    sent: list[httpx.Request] = []
    eval_file = tmp_path / "eval.yaml"
    eval_file.write_text("source:\n  dataset: traffic\nrubric: default\n")

    arena_recording(sent).evals.create(
        "01JA0000000000000000000001", "refunds", eval_file
    )

    [request] = sent
    assert request.url.path == "/api/agents/01JA0000000000000000000001/evals"
    assert (
        json.loads(request.content)["body"]
        == "source:\n  dataset: traffic\nrubric: default\n"
    )


def test_eval_suite_runs_send_only_the_filters_given() -> None:
    sent: list[httpx.Request] = []
    arena = arena_recording(sent)
    agent = "01JA0000000000000000000001"

    arena.eval_suite_runs.list(agent)
    arena.eval_suite_runs.list(agent, suite="release", include_comparison_runs=True)
    arena.eval_suite_runs.latest(agent, model_version_id="01JA0000000000000000000002")

    assert [str(request.url) for request in sent] == [
        f"https://arena.test/api/agents/{agent}/eval-suite-runs",
        f"https://arena.test/api/agents/{agent}/eval-suite-runs?suite=release&includeComparisonRuns=true",
        f"https://arena.test/api/agents/{agent}/eval-suite-runs/latest?modelVersionId=01JA0000000000000000000002",
    ]


def test_eval_suite_run_quote_leaves_the_compute_to_arena_unless_given() -> None:
    sent: list[httpx.Request] = []
    arena = arena_recording(sent)
    agent = "01JA0000000000000000000001"

    arena.eval_suite_runs.quote(agent, "01JA0000000000000000000002", "release")
    arena.eval_suite_runs.quote(
        agent, "01JA0000000000000000000002", "release:v2", compute="lab"
    )

    assert [request.url.path for request in sent] == [
        f"/api/agents/{agent}/eval-suite-runs/quote"
    ] * 2
    assert [json.loads(request.content) for request in sent] == [
        {"model": "01JA0000000000000000000002", "suite": "release"},
        {
            "model": "01JA0000000000000000000002",
            "suite": "release:v2",
            "compute": "lab",
        },
    ]


def test_eval_suite_run_create_posts_the_quotes_body_to_create() -> None:
    sent: list[httpx.Request] = []
    arena = arena_recording(sent)
    agent = "01JA0000000000000000000001"
    model = "01JA0000000000000000000002"

    arena.eval_suite_runs.quote(agent, model, "release", compute="lab", rerun=True)
    started = arena.eval_suite_runs.create(
        agent, model, "release", compute="lab", rerun=True
    )
    arena.eval_suite_runs.create(agent, model, "release")

    assert started == {"id": "01JA0000000000000000000001"}
    assert [(request.method, request.url.path) for request in sent] == [
        ("POST", f"/api/agents/{agent}/eval-suite-runs/quote"),
        ("POST", f"/api/agents/{agent}/eval-suite-runs"),
        ("POST", f"/api/agents/{agent}/eval-suite-runs"),
    ]
    rerun_on_lab = {"model": model, "suite": "release", "compute": "lab", "rerun": True}
    assert [json.loads(request.content) for request in sent] == [
        rerun_on_lab,
        rerun_on_lab,
        {"model": model, "suite": "release"},
    ]


def test_eval_suite_run_quote_and_create_without_a_suite_send_no_suite() -> None:
    """cli-command-cleanup promise 47: Arena picks the agent's default suite."""
    sent: list[httpx.Request] = []
    arena = arena_recording(sent)
    agent = "01JA0000000000000000000001"
    model = "01JA0000000000000000000002"

    arena.eval_suite_runs.quote(agent, model)
    arena.eval_suite_runs.create(agent, model)

    assert [json.loads(request.content) for request in sent] == [{"model": model}] * 2


@pytest.mark.parametrize(
    ("given", "sent_prompt"),
    [("support", "support"), ("none", None)],
    ids=["a name", "none"],
)
def test_eval_suite_run_quote_and_create_send_the_prompt(
    given: str, sent_prompt: str | None
) -> None:
    """AF7.22: ``"none"`` sends null, which evaluates with no system prompt."""
    sent: list[httpx.Request] = []
    arena = arena_recording(sent)
    agent = "01JA0000000000000000000001"
    model = "01JA0000000000000000000002"

    arena.eval_suite_runs.quote(agent, model, prompt=given)
    arena.eval_suite_runs.create(agent, model, prompt=given)

    body = {"model": model, "prompt": sent_prompt}
    assert [json.loads(request.content) for request in sent] == [body, body]


def test_eval_suite_run_quote_and_create_leave_the_prompt_to_arena_unless_given() -> (
    None
):
    """AF7.22: ``prompt=None`` is Arena's default, not no prompt."""
    sent: list[httpx.Request] = []
    arena = arena_recording(sent)
    agent = "01JA0000000000000000000001"
    model = "01JA0000000000000000000002"

    arena.eval_suite_runs.quote(agent, model, prompt=None)
    arena.eval_suite_runs.create(agent, model, prompt=None)

    assert [json.loads(request.content) for request in sent] == [{"model": model}] * 2


def test_eval_suite_run_quote_and_create_send_the_base_model() -> None:
    """AF7.25: ``base_model`` goes in place of the model version."""
    sent: list[httpx.Request] = []
    arena = arena_recording(sent)

    arena.eval_suite_runs.quote(AGENT, suite="gsm8k", base_model="Qwen/Qwen3.5-4B")
    arena.eval_suite_runs.create(AGENT, suite="gsm8k", base_model="Qwen/Qwen3.5-4B")

    assert [request.url.path for request in sent] == [
        f"/api/agents/{AGENT}/eval-suite-runs/quote",
        f"/api/agents/{AGENT}/eval-suite-runs",
    ]
    body = {"baseModel": "Qwen/Qwen3.5-4B", "suite": "gsm8k"}
    assert [json.loads(request.content) for request in sent] == [body, body]


@pytest.mark.parametrize("method", ["quote", "create"])
@pytest.mark.parametrize(
    ("models", "message"),
    [
        ({}, r"^Specify model_version_id or base_model\.$"),
        (
            {"model_version_id": VERSION, "base_model": "Qwen/Qwen3.5-4B"},
            r"^Specify model_version_id or base_model, not both\.$",
        ),
    ],
    ids=["neither", "both"],
)
def test_eval_suite_run_without_exactly_one_of_version_and_base_model_sends_nothing(
    models: dict[str, str], message: str, method: str
) -> None:
    """AF7.25."""
    sent: list[httpx.Request] = []
    send = getattr(arena_recording(sent).eval_suite_runs, method)

    with pytest.raises(ValueError, match=message):
        send(AGENT, suite="gsm8k", **models)

    assert sent == []


def test_eval_suite_run_stop_posts_the_stop_route() -> None:
    sent: list[httpx.Request] = []
    agent = "01JA0000000000000000000001"

    arena_recording(sent).eval_suite_runs.stop(agent, "01JA0000000000000000000003")

    [request] = sent
    assert request.method == "POST"
    assert (
        request.url.path
        == f"/api/agents/{agent}/eval-suite-runs/01JA0000000000000000000003/stop"
    )


# AF14.156 (docs/design/af14-156-label-registry-parity.md): change a version's label or registry entry.


@pytest.mark.parametrize(
    ("changes", "body"),
    [
        ({"label": "keeper"}, {"label": "keeper"}),
        ({"label": None}, {"label": None}),
        ({"in_registry": False}, {"inRegistry": False}),
        (
            {"label": "keeper", "in_registry": False},
            {"label": "keeper", "inRegistry": False},
        ),
    ],
    ids=["set-label", "clear-label", "unregister", "both"],
)
def test_model_versions_update_patches_only_the_fields_given(
    changes: dict[str, object], body: dict[str, object]
) -> None:
    """Promise 3: each field is sent only when passed, so a label change leaves the registry alone."""
    sent: list[httpx.Request] = []

    arena_recording(sent).model_versions.update(AGENT, VERSION, **changes)

    assert [(r.method, r.url.path, json.loads(r.content)) for r in sent] == [
        ("PATCH", f"/api/agents/{AGENT}/model-versions/{VERSION}", body)
    ]


def test_model_versions_update_with_nothing_to_change_is_refused_before_any_request() -> (
    None
):
    """Promise 3: passing neither ``label`` nor ``in_registry`` is an error and sends nothing."""
    sent: list[httpx.Request] = []

    with pytest.raises((TypeError, ValueError), match=r"label|in_registry"):
        arena_recording(sent).model_versions.update(AGENT, VERSION)

    assert sent == []


@pytest.mark.parametrize(
    ("changes", "status", "text"),
    [
        (
            {"label": "keeper"},
            409,
            'Another of this agent\'s model versions is labelled "keeper".',
        ),
        (
            {"in_registry": False},
            409,
            (
                "The model version is in use, so it can't be taken out of the registry: "
                "deployment 01JP0000000000000000000001."
            ),
        ),
        (
            {"in_registry": False},
            422,
            "A base model version can't be taken out of the registry.",
        ),
    ],
    ids=["label-taken", "in-use", "base-version"],
)
def test_model_versions_update_raises_with_arenas_refusal_unchanged(
    changes: dict[str, object], status: int, text: str
) -> None:
    """Promise 5: the API's 409 and 422 text is the error's message, as Arena wrote it."""
    with pytest.raises(ArenaAPIError, match=re.escape(text)) as raised:
        arena_refusing(status, text).model_versions.update(AGENT, VERSION, **changes)

    assert raised.value.status_code == status


# AF14.440 P5: the SDK reads a live dataset's rows and preview, and what it left out.

DATASET = "01JD0000000000000000000001"
LEFT_OUT = {"no_content": 11, "side_call": 7}


def arena_answering(sent: list[httpx.Request], body: dict) -> Arena:
    """An SDK whose client records each request and answers 200 with ``body``."""

    def answer(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(200, json=body)

    client = ArenaClient(api_key="test-key", base_url="https://arena.test")
    client.http = httpx.Client(
        base_url="https://arena.test/api", transport=httpx.MockTransport(answer)
    )
    return Arena(client)


def test_datasets_rows_reads_the_rows_route_and_returns_skipped_counts() -> None:
    sent: list[httpx.Request] = []
    page = {"rows": [], "total": 0, "nextCursor": None, "skippedByReason": LEFT_OUT}

    found = arena_answering(sent, page).datasets.rows(
        AGENT, DATASET, limit=5, cursor="c1"
    )

    assert found == page
    assert [(r.method, r.url.path, dict(r.url.params)) for r in sent] == [
        (
            "GET",
            f"/api/agents/{AGENT}/datasets/{DATASET}/rows",
            {"limit": "5", "cursor": "c1"},
        )
    ]


def test_datasets_preview_reads_the_preview_route_and_returns_skipped_counts() -> None:
    sent: list[httpx.Request] = []
    preview = {"file": "live", "rows": [], "split": [], "skippedByReason": None}

    found = arena_answering(sent, preview).datasets.preview(
        AGENT, DATASET, limit=5, version=2
    )

    assert found == preview
    assert [(r.method, r.url.path, dict(r.url.params)) for r in sent] == [
        (
            "GET",
            f"/api/agents/{AGENT}/datasets/{DATASET}/preview",
            {"limit": "5", "version": "2"},
        )
    ]


def test_datasets_rows_sends_every_parameter_its_route_takes() -> None:
    sent: list[httpx.Request] = []

    arena_answering(sent, {"rows": []}).datasets.rows(
        AGENT,
        DATASET,
        version=2,
        cursor="c1",
        limit=5,
        key="row-7",
        q="booked",
        since="2026-12-14T17:05:00Z",
    )

    assert [dict(r.url.params) for r in sent] == [
        {
            "version": "2",
            "cursor": "c1",
            "limit": "5",
            "key": "row-7",
            "q": "booked",
            "since": "2026-12-14T17:05:00Z",
        }
    ]


# A DeploymentStatusView of an agent on its cluster's own provider account.
ON_PROVIDER_ACCOUNT = {
    "id": "01JP0000000000000000000001",
    "modelVersionId": VERSION,
    "revision": 1,
    "phase": "Serving",
    "servingMode": "byoc",
    "servedBy": "clusterLlm",
    "compute": "gpu-east",
    "resourceClassName": None,
    "pricePerHourUsd": None,
    "replicas": None,
}


def test_served_by_names_every_way_an_agent_is_served() -> None:
    """The SDK exports the four values of ``servedBy``."""
    assert get_args(sdk.ServedBy) == (
        "managed",
        "hostedGpu",
        "clusterGpu",
        "clusterLlm",
    )


def test_a_deployment_has_served_by() -> None:
    """``Deployment`` types ``servedBy``."""
    assert get_type_hints(sdk.Deployment)["servedBy"] == sdk.ServedBy


def test_deployments_get_returns_arenas_answer_unchanged() -> None:
    """The SDK adds, drops and renames nothing."""
    arena = arena_answering([], ON_PROVIDER_ACCOUNT)

    got = arena.deployments.get(AGENT, ON_PROVIDER_ACCOUNT["id"])

    assert got == ON_PROVIDER_ACCOUNT


def test_agents_get_says_how_the_agent_is_served() -> None:
    """``servedBy`` is on the agent's own deployment too."""
    arena = arena_answering([], {"id": AGENT, "deployment": ON_PROVIDER_ACCOUNT})

    assert arena.agents.get(AGENT)["deployment"]["servedBy"] == "clusterLlm"


def arena_deployment_fields() -> dict[str, bool]:
    """Each field of Arena's ``DeploymentStatusView``, and whether it can be null."""
    source = DEPLOYMENT_STATUS_VIEW.read_text(encoding="utf-8")
    source = re.sub(r"/\*.*?\*/", "", source, flags=re.DOTALL)
    fields = re.search(r"DeploymentStatusView = \{(.*)\}", source, re.DOTALL)
    assert fields is not None
    return {
        name: "null" in kind.split(" | ")
        for name, kind in re.findall(r"(\w+): ([^,]+),", fields[1])
    }


@pytest.mark.skipif(
    not DEPLOYMENT_STATUS_VIEW.is_file(), reason="Arena's API is not in this tree."
)
def test_deployment_status_has_the_fields_arena_answers_with() -> None:
    """``DeploymentStatus`` has the API's fields, and the same ones can be ``None``."""
    fields = {
        name: type(None) in get_args(kind)
        for name, kind in get_type_hints(sdk.DeploymentStatus).items()
    }

    assert fields == arena_deployment_fields()


def test_deployments_get_returns_a_deployment_status() -> None:
    """``deployments.get`` is typed to return ``DeploymentStatus``."""
    returned = get_type_hints(sdk.Deployments.get)["return"]

    assert returned is sdk.DeploymentStatus


def test_agents_summary_types_and_returns_serving_stops_at() -> None:
    """AF14.1260 MR 2: the SDK types and returns ``servingStopsAt`` on credits."""
    credits_type = get_type_hints(sdk.AgentsSummaryTiles)["credits"]
    assert isinstance(credits_type, type), (
        f"AgentsSummaryTiles.credits must be a TypedDict exposing servingStopsAt, got {credits_type!r}"
    )
    credits_fields = get_type_hints(credits_type)
    assert credits_fields["servingStopsAt"] == (str | None)

    reply = {
        "tiles": {
            "agents": {"total": 1},
            "callsToday": 0,
            "spendThisMonthUsd": 0.0,
            "credits": {
                "balanceUsd": 0.0,
                "creditState": "grace",
                "invoiced": False,
                "runwayDays": None,
                "outOfCreditSince": "2026-12-22T09:25:41Z",
                "servingStopsAt": "2026-12-22T10:25:41Z",
                "neverFundedReason": None,
                "autoTopUp": {
                    "enabled": False,
                    "thresholdUsd": 10.0,
                    "amountUsd": 50.0,
                    "disabledReason": None,
                    "disabledAt": None,
                },
            },
        },
        "attention": {"items": [], "hasMore": False},
        "agents": {"items": [], "nextCursor": None, "hasMore": False, "total": 0},
    }
    arena = arena_answering([], reply)

    got = arena.agents.summary()

    assert got["tiles"]["credits"]["servingStopsAt"] == "2026-12-22T10:25:41Z"


# AF14.156 B1 (docs/design/af14-156-delete-versions-and-suite-runs.md): delete a version or a suite run.

SUITE_RUN = "01JS0000000000000000000001"
DELETES: list[tuple[Callable[[Arena], object], str]] = [
    (
        lambda arena: arena.model_versions.delete(AGENT, VERSION),
        f"/api/agents/{AGENT}/model-versions/{VERSION}",
    ),
    (
        lambda arena: arena.eval_suite_runs.delete(AGENT, SUITE_RUN),
        f"/api/agents/{AGENT}/eval-suite-runs/{SUITE_RUN}",
    ),
]
DELETE_IDS = ["model-version", "suite-run"]
REFUSALS = [
    (403, "Only an owner or admin of the organization can do this."),
    (404, "No such item."),
    (
        409,
        "The model version is in use, so it can't be deleted: deployment 01JP0000000000000000000001.",
    ),
    (422, "An after-run suite run can't be deleted. It goes with its training run."),
]
REFUSAL_IDS = ["403", "404", "409", "422"]


@pytest.mark.parametrize(("delete", "path"), DELETES, ids=DELETE_IDS)
def test_delete_sends_one_delete_to_the_items_route(
    delete: Callable[[Arena], object], path: str
) -> None:
    """Promise 13: ``ModelVersions.delete`` and ``EvalSuiteRuns.delete`` send ``DELETE`` on the item."""
    sent: list[httpx.Request] = []

    delete(arena_recording(sent))

    assert [(r.method, r.url.path) for r in sent] == [("DELETE", path)]


@pytest.mark.parametrize(("status", "text"), REFUSALS, ids=REFUSAL_IDS)
@pytest.mark.parametrize(("delete", "path"), DELETES, ids=DELETE_IDS)
def test_delete_raises_with_arenas_refusal_unchanged(
    delete: Callable[[Arena], object], path: str, status: int, text: str
) -> None:
    """Promise 13: the API's 403, 404, 409 and 422 text is the error's message, as Arena wrote it."""
    with pytest.raises(ArenaAPIError, match=re.escape(text)) as raised:
        delete(arena_refusing(status, text))

    assert raised.value.status_code == status, path
