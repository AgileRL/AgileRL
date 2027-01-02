# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""Typed calls to Arena's agent API: base models, agents, training runs, model versions, deployments, datasets, evals, eval suites and suite runs.

Each method sends one request through :class:`~agilerl.client.ArenaClient` and
returns the route's JSON as a ``TypedDict``. Arena validates every body, so
its errors arrive as the client's exceptions.

    from agilerl.sdk import Arena

    with Arena() as arena:
        agent = arena.agents.create("support-bot", managed_model="zai-org/GLM-5.3-Flash")
        quote = arena.training_runs.quote(agent["id"], {"training_type": "supervised", ...})
"""

from __future__ import annotations

import enum
import uuid
from pathlib import Path
from types import TracebackType
from typing import Any, Literal, TypedDict
from urllib.parse import quote

from typing_extensions import NotRequired, Self

from agilerl.choices import TraceWindow, given
from agilerl.cli_common import agent_id as find_agent_id
from agilerl.cli_common import agent_path
from agilerl.cli_datasets import upload_new_dataset
from agilerl.client import ArenaClient


class Unset(enum.Enum):
    """A keyword the caller left out, where ``None`` means something."""

    UNSET = enum.auto()


UNSET = Unset.UNSET


ServedBy = Literal["managed", "hostedGpu", "clusterGpu", "clusterLlm"]


class Replicas(TypedDict):
    """A ``hostedGpu`` or ``clusterGpu`` deployment's server replicas, as its cluster last reported them."""

    desired: int
    ready: int


class Deployment(TypedDict):
    """One serving revision of an agent."""

    id: str
    modelVersionId: str
    revision: int
    servingMode: str
    servedBy: NotRequired[ServedBy]
    managedModel: NotRequired[str | None]
    creditHoldMessage: NotRequired[str]
    phase: str
    compute: str
    replicas: NotRequired[Replicas | None]
    # False while it is Serving on your cluster but the cluster's edge doesn't serve it, so every call gets an
    # error; ``unreachableReason`` says why.
    reachable: NotRequired[bool]
    unreachableReason: NotRequired[str | None]


class DeploymentStatus(TypedDict):
    """One deployment revision from ``GET /api/agents/{id}/deployments/{deployment_id}``."""

    id: str
    revision: int
    modelVersionId: str
    modelVersionLabel: str | None
    servingMode: Literal["managed", "dedicated", "byoc"]
    servedBy: NotRequired[ServedBy]
    phase: str
    scaleToZero: dict[str, Any] | None
    idleSince: str | None
    wakingSince: str | None
    wakeError: str | None
    suspendedBy: Literal["credits", "user"] | None
    live: bool
    compute: str
    replacesDeploymentId: str | None
    targetClusterId: str | None
    resourceClassName: str | None
    pricePerHourUsd: float | None
    conditions: list[dict[str, Any]]
    createdAt: str
    startedAt: str | None
    stoppedAt: str | None
    promptVersionId: str | None
    promptReference: str | None
    billedFrom: str | None
    replicas: Replicas | None
    change: dict[str, Any] | None
    reachable: bool
    unreachableReason: str | None


class Agent(TypedDict):
    """An agent: one URL, and the data, runs and deployments behind it."""

    id: str
    name: str
    slug: str
    description: str | None
    urlHost: str
    currentDeploymentId: str | None
    archivedAt: str | None
    createdAt: str
    url: NotRequired[str]
    deployment: NotRequired[Deployment | None]


class DedicatedClass(TypedDict):
    """The class a dedicated deploy gets, as ``GET /api/compute`` lists Hosted's classes."""

    shape: str
    displayName: str
    gpuType: str | None
    gpusPerNode: int
    pricePerHour: float


# What a dedicated deploy of a model that names no class gets now: its
# "class", or null and the "reason" there is none. "class" is a keyword, so
# the functional form.
DedicatedFit = TypedDict(
    "DedicatedFit", {"class": "DedicatedClass | None", "reason": "str | None"}
)


class BaseModel(TypedDict):
    """One of Arena's base models, how it can be served, and what a dedicated deploy of it gets."""

    hubId: str
    displayName: str
    provider: str
    contextTokens: int
    inputUsdPerMtok: str
    outputUsdPerMtok: str
    tags: list[str]
    servingModes: list[str]
    dedicated: DedicatedFit | None
    default: bool


class RunQuoteTeacher(TypedDict):
    """A separate teacher model the run distils from, on the run's GPUs and in ``hourlyUsd``."""

    model: str
    engines: int
    gpusPerEngine: int


class RunQuoteSkippedEval(TypedDict):
    """An eval of the run's suite that the automatic eval will skip, and why."""

    eval: str
    reason: str
    message: str


class RunQuoteEval(TypedDict):
    """The automatic eval after the run, already in the quote's ``estimateUsd``.

    ``skipped`` lists each eval of the run's suite that will be skipped, unpriced, as the suite resolves when quoted;
    Arena resolves it again when the run ends. ``allSkipped`` says no eval runs, and ``noEvalReason`` why.
    """

    hours: float
    usd: float
    skipped: list[RunQuoteSkippedEval]
    allSkipped: bool
    noEvalReason: str | None


class RunQuoteJudge(TypedDict):
    """A run's Arena-paid judge, already in the quote's ``estimateUsd``; its tokens bill as used."""

    model: str
    episodes: int | None
    usd: float | None


class RunQuote(TypedDict):
    """Where a run trains, on what, for how long, and what it costs."""

    compute: str
    resourceClass: str
    gpuType: str
    gpusPerNode: int
    numNodes: int
    hourlyUsd: float
    steps: int | None
    stepSeconds: float | None
    hours: float | None
    estimateUsd: float
    fullLengthRows: bool
    contextLength: int | None
    teacher: RunQuoteTeacher | None
    eval: RunQuoteEval | None
    judge: RunQuoteJudge | None


class Checkpoint(TypedDict):
    """A checkpoint a run saved."""

    id: str
    step: int
    isBest: bool
    isLast: bool
    # Its loss on 256 held-out rows, the first of each GPU's share, measured as a supervised run
    # (SFT, SFT on traces, DPO) saves it; None when not measured.
    evalLoss: NotRequired[float | None]
    modelVersionId: str | None
    createdAt: str


class TrainingRun(TypedDict):
    """A training run; one run also carries its manifest, quote and checkpoints."""

    id: str
    agentId: str
    phase: str
    createdAt: str
    # What it waits for (e.g. ``WaitingForCapacity`` or ``Starting``), and Arena's words for the wait: the class and
    # regions searched, or what keeps a Starting run's job from starting.
    waitingReason: NotRequired[str | None]
    waitingMessage: NotRequired[str | None]
    # The Hub id of the base model it trains, and the dataset version it trains on (``name:vN``) with its sessions.
    baseModel: str
    datasetId: str | None
    datasetVersionId: str | None
    datasetReference: str | None
    datasetSessionCount: int | None
    # ``step``, ``steps``, ``elapsedSeconds`` and ``secondsLeft``; once it ended, its last step and no time left.
    progress: dict[str, Any] | None
    # Its best checkpoint's ``modelVersionId`` and ``label``, and the ``afterRunEval`` result.
    result: dict[str, Any] | None
    # What it has cost so far from the usage ledger, net of refunds, and what was refunded; None while nothing is
    # recorded.
    costUsd: float | None
    refundUsd: float | None
    manifest: NotRequired[dict[str, Any]]
    quote: NotRequired[RunQuote]
    checkpoints: NotRequired[list[Checkpoint]]
    # Seconds it trained, as its trainer logs it when its training loop ends; None while it runs or when it failed.
    trainedSeconds: NotRequired[int | None]
    # The lowest eval loss of its checkpoints; None while none has one.
    bestEvalLoss: NotRequired[float | None]
    # What may have spoiled the run without stopping it, such as most of its answers being cut off.
    warnings: NotRequired[list[str]]


class ModelVersion(TypedDict):
    """One of the agent's model versions: its base model, or a checkpoint of one of its runs."""

    id: str
    # The name every screen and the CLI show: its label, else its run and why it's kept, else its base model's name.
    displayName: str
    label: str | None
    createdAt: str
    createdBy: dict[str, Any] | None
    kind: Literal["base", "checkpoint"]
    baseModel: str
    checkpoint: dict[str, Any] | None
    trainedOn: dict[str, Any] | None
    contextTokens: int | None
    live: bool
    liveTarget: dict[str, Any] | None
    inRegistry: bool
    registryReason: str
    latestEval: dict[str, Any] | None


class LabelledVersion(TypedDict):
    """A model version after a label or registry change."""

    id: str
    label: str | None
    inRegistry: bool


class Dataset(TypedDict):
    """A dataset of the agent's: traces, sft, preference or reasoning rows."""

    id: str
    name: str
    kind: str
    source: str
    phase: str
    rowCount: NotRequired[int | None]
    metadata: NotRequired[dict[str, Any]]
    createdAt: str


class DatasetVersion(TypedDict):
    """One version of a dataset: its held-out split.

    ``heldOutRowsEstimated`` says ``heldOutRows`` is the expected share of the
    held-out fraction, not a count. ``warning`` says when it holds out fewer
    rows than an eval should have.
    """

    id: str
    version: int
    reference: str
    heldOutFraction: float
    seed: str
    splitChanged: bool
    isCurrent: bool
    overrideCount: int
    heldOutRows: int | None
    heldOutRowsEstimated: bool
    warning: str | None
    createdAt: str


class AgentFileVersion(TypedDict):
    """One version of an agent file, without its body."""

    id: str
    version: int
    reference: str
    sha256: str
    sizeBytes: int
    isCurrent: bool
    createdBy: dict[str, str] | None
    createdAt: str
    archivedAt: str | None
    check: dict[str, Any] | None
    metadata: dict[str, Any]


class AgentFileVersionDetail(AgentFileVersion):
    """One version with its file's name, its body and, for a YAML kind, its parsed document."""

    name: str
    body: str
    document: Any


class AgentFile(TypedDict):
    """A versioned agent file and its current version."""

    id: str
    name: str
    title: str | None
    tags: list[str]
    createdAt: str
    updatedAt: str
    currentVersion: AgentFileVersion


class ResolvedEvalSuite(TypedDict):
    """A suite version with each eval pinned: its version, dataset version, rubrics and judges."""

    name: str
    version: int
    reference: str
    compareWith: str
    evals: list[dict[str, Any]]


class Page(TypedDict):
    """One page of a list route."""

    items: list[Any]
    nextCursor: str | None
    hasMore: bool


class SignupCredit(TypedDict):
    """What the applicant is told while their sign-up credit is checked, or after it is declined."""

    status: str
    message: str
    organizationId: str
    billingUrl: str


class PendingSubscription(TypedDict):
    """Billing guidance while usage still draws on credits."""

    message: str
    action: str
    billingUrl: str


class CreditsTile(TypedDict):
    """Credit balance, runway and UTC serving deadline during grace."""

    invoiced: bool
    runwayDays: float | None
    balanceUsd: float
    creditState: str
    outOfCreditSince: str | None
    servingStopsAt: str | None
    graceCharge: NotRequired[str]
    neverFundedReason: str | None
    # Absent unless the caller's own sign-up credit is being checked or was declined.
    signupCredit: NotRequired[SignupCredit]
    pendingSubscription: NotRequired[PendingSubscription]
    autoTopUp: dict[str, Any]


class AgentsSummaryTiles(TypedDict):
    """The organization's tiles: agents by status, calls today, spend this month and credits."""

    agents: dict[str, int]
    # Null while calls are not counted.
    callsToday: int | None
    spendThisMonthUsd: float
    credits: CreditsTile


class AgentSummaryRow(TypedDict):
    """One agent with its status, deployment, calls and spend."""

    id: str
    name: str
    slug: str
    urlHost: str
    status: str
    deployment: Deployment | None
    model: dict[str, Any] | None
    # Null when the deployment does not report calls, and while calls are not counted.
    callsToday: int | None
    spendThisMonthUsd: float
    trainingRunsInProgress: int
    evalsInProgress: int
    # Oldest first; the last is ``callsToday``. Null when it is.
    callsLast7Days: list[int] | None
    lastActiveAt: str
    runsOn: dict[str, Any] | None
    attention: list[dict[str, Any]]
    deployProgress: dict[str, Any] | None


class AgentsSummaryPage(TypedDict):
    """One page of the summary's agents."""

    items: list[AgentSummaryRow]
    nextCursor: str | None
    hasMore: bool
    total: int


class AgentsSummary(TypedDict):
    """``GET /api/agents/summary``: what the Overview and Agents pages show."""

    tiles: AgentsSummaryTiles
    attention: dict[str, Any]
    agents: AgentsSummaryPage


class BaseModels:
    """``/api/base-models``."""

    def __init__(self, client: ArenaClient) -> None:
        """Call Arena through *client*.

        :param client: The client.
        """
        self.client = client

    def list(self) -> list[BaseModel]:
        """Arena's base models, each with the GPU and price per hour a dedicated deploy of it gets.

        :return: The models, in Arena's order.
        """
        return self.client.request("GET", "base-models")

    def get(self, hub_id: str) -> BaseModel:
        """One base model.

        :param hub_id: Its Hugging Face id, e.g. ``Qwen/Qwen3.6-35B-A3B``.
        :return: The model.
        """
        # The route takes the hub id's slash as a path separator.
        return self.client.request("GET", f"base-models/{quote(hub_id, safe='/')}")


class Agents:
    """``/api/agents``."""

    def __init__(self, client: ArenaClient) -> None:
        """Call Arena through *client*.

        :param client: The client.
        """
        self.client = client

    def create(
        self,
        name: str,
        managed_model: str | None = None,
        base_model: str | None = None,
        description: str | None = None,
        model_version_id: str | None = None,
        deployment_type: str | None = None,
        cluster_id: str | None = None,
        resource_class_name: str | None = None,
        confirm_price_per_hour_usd: float | None = None,
        gpu_type: str | None = None,
        cluster_llm: bool = False,
    ) -> Agent:
        """Create an agent on a model or a checkpoint; give at most one of the three, or none for Arena's default model.

        :param name: The agent's name.
        :param managed_model: A model on the managed offer, e.g. ``zai-org/GLM-5.3-Flash``.
        :param base_model: A model Arena trains or serves, e.g. ``Qwen/Qwen3.5-0.8B``;
            one on the managed offer gets a managed first deployment, any other none.
        :param description: What the agent does.
        :param model_version_id: A checkpoint model version of any agent in the organization;
            the agent references it and serves it on GPUs (dedicated unless *deployment_type* says).
        :param deployment_type: ``managed``, ``dedicated``, ``byoc`` or ``none``; default: Arena's.
        :param cluster_id: The organization's cluster a ``byoc`` agent serves on.
        :param resource_class_name: The GPU class, as ``/compute`` lists it; default: the cheapest that fits.
        :param gpu_type: A GPU type instead of a class, e.g. ``l4``: Arena picks the fewest GPUs of it that fit.
        :param confirm_price_per_hour_usd: The hourly price a GPU first deployment bills, as Arena's
            409 ``PriceNotConfirmed`` names it.
        :param cluster_llm: Serve a ``byoc`` agent through the cluster's own model provider account, on no GPUs.
        :return: The agent, with its first deployment, or None when it has none.
        :raises ValueError: When more than one of base_model, managed_model and model_version_id is given.
        """
        models = (base_model, managed_model, model_version_id)
        if sum(model is not None for model in models) > 1:
            msg = (
                "Specify at most one of base_model, managed_model, or model_version_id."
            )
            raise ValueError(msg)
        # Only the given keys: older APIs refuse unknown fields.
        body = {
            "name": name,
            "description": description,
            **given(
                baseModel=base_model,
                managedModel=managed_model,
                modelVersionId=model_version_id,
                deploymentType=deployment_type,
                clusterId=cluster_id,
                resourceClassName=resource_class_name,
                gpuType=gpu_type,
                confirmPricePerHourUsd=confirm_price_per_hour_usd,
                clusterLlm=cluster_llm or None,
            ),
        }
        return self.client.request("POST", "agents", json=body)

    def list(self, cursor: str | None = None) -> Page:
        """One page of the organization's agents.

        :param cursor: The ``nextCursor`` of the previous page.
        :return: The page.
        """
        return self.client.request("GET", "agents", params={"cursor": cursor})

    def summary(
        self,
        cursor: str | None = None,
        page_size: int | None = None,
        sort: Literal["name", "lastActiveAt"] | None = None,
    ) -> AgentsSummary:
        """The organization's tiles and attention items, and one page of its agents with their calls and spend.

        :param cursor: The ``agents.nextCursor`` of the previous page, read with the same *sort*.
        :param page_size: 1 to 200; 50 when left out.
        :param sort: ``name`` (the default) or ``lastActiveAt``, most recently active first.
        :return: The summary.
        """
        params = {"cursor": cursor, "pageSize": page_size, "sort": sort}
        return self.client.request("GET", "agents/summary", params=params)

    def get(self, agent_id: str) -> Agent:
        """One agent, with its live deployment.

        :param agent_id: The agent's id, name or slug; a name or slug is looked up in the agent list.
        :return: The agent.
        :raises ArenaConfigError: No agent has the name, or several do.
        """
        return self.client.request(
            "GET", agent_path(find_agent_id(self.client, agent_id))
        )


class TrainingRuns:
    """``/api/agents/{id}/training-runs``."""

    def __init__(self, client: ArenaClient) -> None:
        """Call Arena through *client*.

        :param client: The client.
        """
        self.client = client

    def quote(self, agent_id: str, manifest: dict[str, Any]) -> RunQuote:
        """What a run of *manifest* would cost, without starting it.

        :param agent_id: The agent's id.
        :param manifest: The training manifest.
        :return: The quote.
        """
        path = agent_path(agent_id, "training-runs", "quote")
        return self.client.request("POST", path, json=manifest)

    def create(
        self,
        agent_id: str,
        manifest: dict[str, Any],
        idempotency_key: str | None = None,
        replaces: str | None = None,
    ) -> TrainingRun:
        """Start a run of *manifest*; a Pay as you go balance must cover its quote.

        :param agent_id: The agent's id.
        :param manifest: The training manifest.
        :param idempotency_key: Starts at most one run per key; default: a new UUID.
        :param replaces: A run of the agent Arena stops once this one is created.
        :return: The run.
        """
        key = idempotency_key or str(uuid.uuid4())
        return self.client.request(
            "POST",
            agent_path(agent_id, "training-runs"),
            json=manifest,
            params={"replaces": replaces},
            headers={"Idempotency-Key": key},
        )

    def list(
        self,
        agent_id: str,
        cursor: str | None = None,
        model: str | None = None,
        dataset: str | None = None,
    ) -> Page:
        """One page of the agent's runs, newest first.

        :param agent_id: The agent's id.
        :param cursor: The ``nextCursor`` of the previous page, read with the same filters.
        :param model: Only runs that train this base model (its Hub id).
        :param dataset: Only runs that train on this dataset (its id or name).
        :return: The page.
        """
        path = agent_path(agent_id, "training-runs")
        params = {"cursor": cursor, "model": model, "dataset": dataset}
        return self.client.request("GET", path, params=params)

    def get(self, agent_id: str, run_id: str) -> TrainingRun:
        """One run, with its manifest, quote and checkpoints.

        :param agent_id: The agent's id.
        :param run_id: The run's id.
        :return: The run.
        """
        return self.client.request("GET", agent_path(agent_id, "training-runs", run_id))

    def stop(self, agent_id: str, run_id: str) -> TrainingRun:
        """Stop a run; the trainer saves a final checkpoint.

        :param agent_id: The agent's id.
        :param run_id: The run's id.
        :return: The run.
        """
        path = agent_path(agent_id, "training-runs", run_id, "stop")
        return self.client.request("POST", path)

    def resume_run(
        self,
        agent_id: str,
        run_id: str,
        *,
        checkpoint_id: str | None = None,
        from_scratch: bool = False,
        confirm_deleted_steps: list[int] | None = None,
    ) -> dict[str, Any]:
        """Run a failed or stopped run again, deleting the checkpoints after the one it resumes from.

        :param agent_id: The agent's id.
        :param run_id: The run's id.
        :param checkpoint_id: The checkpoint to resume from; default: the latest.
        :param from_scratch: Restart with no checkpoint; not with *checkpoint_id*.
        :param confirm_deleted_steps: The steps of the checkpoints to delete, as the
            :class:`~agilerl.exceptions.ArenaResumeNotConfirmedError` listed them.
        :return: Arena's reply: the run, ``attempt``, ``fromCheckpoint`` and ``deletedSteps``.
        :raises ValueError: Both *checkpoint_id* and *from_scratch* are given.
        :raises ArenaResumeNotConfirmedError: The resume deletes checkpoints not confirmed.
        :raises ArenaCheckpointsInUseError: A later checkpoint is in use.
        """
        if checkpoint_id and from_scratch:
            msg = "Specify either checkpoint_id or from_scratch, not both."
            raise ValueError(msg)
        body: dict[str, Any] = {}
        if checkpoint_id:
            body["checkpointId"] = checkpoint_id
        if from_scratch:
            body["fromScratch"] = True
        if confirm_deleted_steps is not None:
            body["confirmDeletedSteps"] = confirm_deleted_steps
        path = agent_path(agent_id, "training-runs", run_id, "resume")
        return self.client.request("POST", path, json=body)


class ModelVersions:
    """``/api/agents/{id}/model-versions``."""

    def __init__(self, client: ArenaClient) -> None:
        """Call Arena through *client*.

        :param client: The client.
        """
        self.client = client

    def get(self, agent_id: str, model_version_id: str) -> ModelVersion:
        """One of the agent's model versions, in or out of the registry, as the list shows it.

        :param agent_id: The agent's id.
        :param model_version_id: The version's id.
        :return: The version.
        """
        path = agent_path(agent_id, "model-versions", model_version_id)
        return self.client.request("GET", path)

    def update(
        self,
        agent_id: str,
        model_version_id: str,
        label: str | Unset | None = UNSET,
        in_registry: Literal[False, Unset.UNSET] = UNSET,
    ) -> LabelledVersion:
        """Change the version's label, take it out of the registry, or both; a field left out is not sent.

        :param agent_id: The agent's id.
        :param model_version_id: The version's id.
        :param label: The new label, which manifests can name; ``None`` clears it.
        :param in_registry: ``False`` takes the version out of the registry.
        :return: The version's id, label and whether it is in the registry.
        :raises ValueError: Neither *label* nor *in_registry* is given.
        """
        body: dict[str, Any] = {}
        if label is not UNSET:
            body["label"] = label
        if in_registry is not UNSET:
            body["inRegistry"] = in_registry
        if not body:
            msg = "Specify label, in_registry, or both."
            raise ValueError(msg)
        path = agent_path(agent_id, "model-versions", model_version_id)
        return self.client.request("PATCH", path, json=body)

    def delete(self, agent_id: str, model_version_id: str) -> None:
        """Delete a model version, and its checkpoint's files once no other live version uses them.

        :param agent_id: The agent's id.
        :param model_version_id: The version's id.
        """
        path = agent_path(agent_id, "model-versions", model_version_id)
        self.client.request("DELETE", path)


class Deployments:
    """``/api/agents/{id}/deployments`` and rollback."""

    def __init__(self, client: ArenaClient) -> None:
        """Call Arena through *client*.

        :param client: The client.
        """
        self.client = client

    def list(
        self, agent_id: str, cursor: str | None = None, page_size: int | None = None
    ) -> Page:
        """One page of the agent's deployment revisions, newest first, each with the ``change`` that started it.

        :param agent_id: The agent's id.
        :param cursor: The ``nextCursor`` of the previous page.
        :param page_size: Rows per page, 1 to 200; Arena's default when left out.
        :return: The page.
        """
        path = agent_path(agent_id, "deployments")
        params = {"cursor": cursor, "pageSize": page_size}
        return self.client.request("GET", path, params=params)

    def get(self, agent_id: str, deployment_id: str) -> DeploymentStatus:
        """One deployment revision of the agent.

        :param agent_id: The agent's id.
        :param deployment_id: The deployment's id.
        :return: The deployment.
        """
        return self.client.request(
            "GET", agent_path(agent_id, "deployments", deployment_id)
        )

    def deploy(
        self,
        agent_id: str,
        model_version_id: str | None = None,
        *,
        base_model: str | None = None,
        eval_run_id: str | None = None,
        confirm_price_per_hour_usd: float | None = None,
        confirm_url_change: bool = False,
    ) -> Deployment:
        """Serve *model_version_id*, or the catalog model *base_model*, behind the agent's URL.

        :param agent_id: The agent's id.
        :param model_version_id: The model version's id; give this or *base_model*.
        :param base_model: A catalog model's Hugging Face id.
        :param eval_run_id: The eval run this deploy comes from; default: the version's latest finished eval.
        :param confirm_price_per_hour_usd: The hourly price a swap onto GPUs bills, as Arena's
            409 ``PriceNotConfirmed`` names it.
        :param confirm_url_change: Go ahead with a swap that moves the agent's URL, as Arena's
            409 ``UrlChangeNotConfirmed`` names it.
        :return: The new deployment revision, with ``warnings`` when it has any.
        :raises ValueError: Both or neither are given.
        """
        check_one_model(model_version_id, base_model)
        body = given(
            modelVersionId=model_version_id,
            baseModel=base_model,
            evalRunId=eval_run_id,
            confirmPricePerHourUsd=confirm_price_per_hour_usd,
            confirmUrlChange=confirm_url_change or None,
        )
        path = agent_path(agent_id, "deployments")
        return self.client.request("POST", path, json=body)

    def compare_versions(self, agent_id: str, model_version_ids: list[str]) -> dict:
        """Up to three model versions side by side: latest eval, feature check and serving history.

        :param agent_id: The agent's id.
        :param model_version_ids: The versions' ids, in column order.
        :return: ``{"versions": [...]}`` in that order.
        """
        path = agent_path(agent_id, "model-versions", "compare")
        return self.client.request(
            "GET", path, params={"ids": ",".join(model_version_ids)}
        )

    def stop(self, agent_id: str) -> Deployment:
        """Stop serving: the current deployment drains and its machines are released.

        :param agent_id: The agent's id.
        :return: The stopped deployment.
        """
        path = agent_path(agent_id, "deployments", "current", "stop")
        return self.client.request("POST", path)

    def start(
        self, agent_id: str, confirm_price_per_hour_usd: float | None = None
    ) -> Deployment:
        """Serve the stopped deployment again.

        :param agent_id: The agent's id.
        :param confirm_price_per_hour_usd: The hourly price a start on GPUs bills, as
            Arena's 409 ``PriceNotConfirmed`` names it.
        :return: The deployment.
        """
        body = given(confirmPricePerHourUsd=confirm_price_per_hour_usd)
        path = agent_path(agent_id, "deployments", "current", "start")
        return self.client.request("POST", path, json=body)

    def serve_prompt(
        self,
        agent_id: str,
        prompt: str | None,
        confirm_price_per_hour_usd: float | None = None,
    ) -> Deployment:
        """Serve system prompt *prompt*: a new revision of a live agent, or a stopped agent's next start.

        :param agent_id: The agent's id.
        :param prompt: ``NAME`` (its current version), ``NAME:vN`` or a version id; ``None`` serves none.
        :param confirm_price_per_hour_usd: The hourly price a new revision on GPUs bills, as
            Arena's 409 ``PriceNotConfirmed`` names it; a stopped agent needs none.
        :return: The new revision, or the deployment that serves *prompt* already or once started.
        """
        body = {
            "prompt": prompt,
            **given(confirmPricePerHourUsd=confirm_price_per_hour_usd),
        }
        path = agent_path(agent_id, "deployments", "current", "prompt")
        return self.client.request("POST", path, json=body)

    def rollback(
        self,
        agent_id: str,
        confirm_price_per_hour_usd: float | None = None,
        confirm_url_change: bool = False,
    ) -> Deployment:
        """Serve the agent's previous revision again.

        :param agent_id: The agent's id.
        :param confirm_price_per_hour_usd: The hourly price a rollback onto GPUs bills, as
            Arena's 409 ``PriceNotConfirmed`` names it.
        :param confirm_url_change: Go ahead with a rollback that moves the agent's URL, as
            Arena's 409 ``UrlChangeNotConfirmed`` names it.
        :return: The restored revision.
        """
        body = given(
            confirmPricePerHourUsd=confirm_price_per_hour_usd,
            confirmUrlChange=confirm_url_change or None,
        )
        return self.client.request("POST", agent_path(agent_id, "rollback"), json=body)


class Traces:
    """``/api/agents/{id}/traces``: the agent's trace sessions."""

    def __init__(self, client: ArenaClient) -> None:
        """Call Arena through *client*.

        :param client: The client.
        """
        self.client = client

    def list(
        self, agent_id: str, cursor: str | None = None, page_size: int | None = None
    ) -> Page:
        """One page of the agent's sessions, newest last turn first.

        :param agent_id: The agent's id.
        :param cursor: The ``nextCursor`` of the previous page.
        :param page_size: Rows per page, 1 to 200; Arena's default when left out.
        :return: The page.
        """
        path = agent_path(agent_id, "traces")
        params = {"cursor": cursor, "pageSize": page_size}
        return self.client.request("GET", path, params=params)

    def get(self, agent_id: str, session_id: str) -> dict[str, Any]:
        """One session's conversation.

        :param agent_id: The agent's id.
        :param session_id: The session's id.
        :return: ``{"messages": [...]}``, in order.
        """
        return self.client.request("GET", agent_path(agent_id, "traces", session_id))


class Datasets:
    """``/api/agents/{id}/datasets``."""

    def __init__(self, client: ArenaClient) -> None:
        """Call Arena through *client*.

        :param client: The client.
        """
        self.client = client

    def list(self, agent_id: str) -> list[Dataset]:
        """The agent's datasets.

        :param agent_id: The agent's id.
        :return: The datasets.
        """
        return self.client.request("GET", agent_path(agent_id, "datasets"))

    def upload(
        self,
        agent_id: str,
        path: Path | str,
        name: str,
        kind: str,
        columns: dict[str, Any] | None = None,
    ) -> Dataset:
        """Create a dataset and upload *path* (JSONL, CSV or Parquet) into it, in parts over 50 MB.

        The dataset is deleted again when its file is not stored.

        :param agent_id: The agent's id.
        :param path: The file.
        :param name: The dataset's name.
        :param kind: ``traces``, ``sft``, ``preference`` or ``reasoning``.
        :param columns: Column roles; an SFT dataset needs ``format``.
        :return: The dataset.
        :raises UploadUnresolvedError: If Arena may have stored the file but
            didn't say so; the dataset is kept. ``KeyboardInterrupt`` and
            ``SystemExit`` come out as themselves, with this error as their cause.
        """
        file = Path(path)
        # Opened first, so a file that can't be read creates no dataset.
        file.open("rb").close()
        body = {"name": name, "kind": kind, "source": "upload", "columns": columns}
        return upload_new_dataset(self.client, agent_id, body, file)

    def rows(
        self,
        agent_id: str,
        dataset_id: str,
        version: int | None = None,
        cursor: str | None = None,
        limit: int | None = None,
        key: str | None = None,
        q: str | None = None,
        since: str | None = None,
    ) -> dict[str, Any]:
        """One page of a version's rows, each with its side of the split.

        On the live traces' current version the page also has ``skippedByReason``,
        the conversations left out by reason, or ``None`` when Arena couldn't count them.

        :param agent_id: The agent's id.
        :param dataset_id: The dataset's id.
        :param version: The version; the current one when left out.
        :param cursor: The ``nextCursor`` of the previous page.
        :param limit: Rows, 1 to 100; Arena's default when left out.
        :param key: Only the rows of this row key.
        :param q: Only rows containing this text, ignoring case.
        :param since: A previous page's ``since``: only the rows that changed after it.
        :return: The page.
        """
        params = {
            "version": version,
            "cursor": cursor,
            "limit": limit,
            "key": key,
            "q": q,
            "since": since,
        }
        return self.client.request(
            "GET", agent_path(agent_id, "datasets", dataset_id, "rows"), params=params
        )

    def preview(
        self,
        agent_id: str,
        dataset_id: str,
        limit: int | None = None,
        version: int | None = None,
    ) -> dict[str, Any]:
        """A ready dataset's first rows, with ``skippedByReason`` as :meth:`rows` gives it.

        :param agent_id: The agent's id.
        :param dataset_id: The dataset's id.
        :param limit: Rows, 1 to 100; Arena's default when left out.
        :param version: The version whose split the rows show; the current one when left out.
        :return: The preview.
        """
        params = {"limit": limit, "version": version}
        return self.client.request(
            "GET",
            agent_path(agent_id, "datasets", dataset_id, "preview"),
            params=params,
        )

    def versions(self, agent_id: str, dataset_id: str) -> list[DatasetVersion]:
        """The dataset's versions, newest first, each with its held-out split.

        :param agent_id: The agent's id.
        :param dataset_id: The dataset's id.
        :return: The versions.
        """
        return self.client.request(
            "GET", agent_path(agent_id, "datasets", dataset_id, "versions")
        )

    def set_split(
        self,
        agent_id: str,
        dataset_id: str,
        held_out_fraction: float | None = None,
        reshuffle: bool = False,
    ) -> DatasetVersion:
        """Change the dataset's held-out split, saved as its new current version.

        A change that changes nothing returns the current version.

        :param agent_id: The agent's id.
        :param dataset_id: The dataset's id.
        :param held_out_fraction: The fraction held out for evals, from 0 up to 1; unchanged when ``None``.
        :param reshuffle: Pick a new seed, so rows change sides.
        :return: The version the dataset is now at.
        """
        body: dict[str, Any] = {"heldOutFraction": held_out_fraction}
        if reshuffle:
            body["reshuffle"] = True
        return self.client.request(
            "POST",
            agent_path(agent_id, "datasets", dataset_id, "versions"),
            json=body,
        )


class AgentFiles:
    """One kind of versioned agent file, ``/api/agents/{id}/{kind}``. Writes make the new version current."""

    def __init__(self, client: ArenaClient, kind: str) -> None:
        """Call Arena through *client*.

        :param client: The client.
        :param kind: The route segment, e.g. ``evals``.
        """
        self.client = client
        self.kind = kind

    def list(self, agent_id: str) -> list[AgentFile]:
        """The agent's files of this kind, by name.

        :param agent_id: The agent's id.
        :return: The files, each with its current version.
        """
        return self.client.request("GET", agent_path(agent_id, self.kind))

    def get(
        self, agent_id: str, name: str, version: int | None = None
    ) -> AgentFileVersionDetail:
        """A file's current version, or version *version*, with its body and document.

        :param agent_id: The agent's id.
        :param name: The file's name.
        :param version: The version number; ``None`` for the current one.
        :return: The version.
        """
        parts = (name,) if version is None else (name, "versions", str(version))
        return self.client.request("GET", agent_path(agent_id, self.kind, *parts))

    def versions(self, agent_id: str, name: str) -> list[AgentFileVersion]:
        """A file's versions, newest first.

        :param agent_id: The agent's id.
        :param name: The file's name.
        :return: The versions, without bodies.
        """
        return self.client.request(
            "GET", agent_path(agent_id, self.kind, name, "versions")
        )

    def create(
        self,
        agent_id: str,
        name: str,
        path: Path | str,
        title: str | None = None,
        tags: tuple[str, ...] = (),
    ) -> AgentFileVersionDetail:
        """Create file *name* from *path* as version 1.

        :param agent_id: The agent's id.
        :param name: The file's name.
        :param path: The file, read as UTF-8.
        :param title: Its title.
        :param tags: Its tags.
        :return: Version 1.
        """
        body = {
            "name": name,
            "body": Path(path).read_text(encoding="utf-8"),
            "title": title,
            "tags": list(tags),
        }
        return self.client.request("POST", agent_path(agent_id, self.kind), json=body)

    def push(
        self, agent_id: str, name: str, path: Path | str
    ) -> AgentFileVersionDetail:
        """Save *path* as file *name*'s next version, or get the current one when unchanged.

        :param agent_id: The agent's id.
        :param name: The file's name.
        :param path: The file, read as UTF-8.
        :return: The new current version.
        """
        body = {"body": Path(path).read_text(encoding="utf-8")}
        return self.client.request(
            "POST", agent_path(agent_id, self.kind, name, "versions"), json=body
        )


class EvalSuites(AgentFiles):
    """``/api/agents/{id}/eval-suites``: suites list evals by name, each with ``pass_if``, and ``compare_with``."""

    def __init__(self, client: ArenaClient) -> None:
        """Call Arena through *client*.

        :param client: The client.
        """
        super().__init__(client, "eval-suites")

    def resolved(
        self, agent_id: str, name: str, version: int | None = None
    ) -> ResolvedEvalSuite:
        """Suite *name* with each eval pinned as a run would pin it now.

        :param agent_id: The agent's id.
        :param name: The suite's name.
        :param version: The suite version; ``None`` for the current one.
        :return: The resolved suite.
        """
        params = None if version is None else {"version": version}
        return self.client.request(
            "GET",
            agent_path(agent_id, self.kind, name, "resolved"),
            params=params,
        )


class EvalSuiteRuns:
    """``/api/agents/{id}/eval-suite-runs``: suites run on a model version, and what a run costs."""

    def __init__(self, client: ArenaClient) -> None:
        """Call Arena through *client*.

        :param client: The client.
        """
        self.client = client

    def list(
        self,
        agent_id: str,
        suite: str | None = None,
        model_version_id: str | None = None,
        trigger: Literal["after_run", "user"] | None = None,
        include_comparison_runs: bool = False,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        """The agent's suite runs, newest first, each with its state and each eval's result.

        :param agent_id: The agent's id.
        :param suite: Only runs of this suite, by name.
        :param model_version_id: Only runs of this model version.
        :param trigger: Only runs started after training, or by a person.
        :param include_comparison_runs: Also list the runs made to compare with another.
        :param limit: 1 to 200; Arena's default is 50.
        :return: The suite runs.
        """
        params = {
            "suite": suite,
            "modelVersionId": model_version_id,
            "trigger": trigger,
            "includeComparisonRuns": "true" if include_comparison_runs else None,
            "limit": limit,
        }
        return self.client.request(
            "GET",
            agent_path(agent_id, "eval-suite-runs"),
            params=params,
        )

    def latest(
        self, agent_id: str, model_version_id: str | None = None
    ) -> dict[str, Any] | None:
        """The newest suite run with a result, or ``None``.

        :param agent_id: The agent's id.
        :param model_version_id: Only runs of this model version.
        :return: The suite run.
        """
        return self.client.request(
            "GET",
            agent_path(agent_id, "eval-suite-runs", "latest"),
            params={"modelVersionId": model_version_id},
        )

    def get(self, agent_id: str, suite_run_id: str) -> dict[str, Any]:
        """One suite run.

        :param agent_id: The agent's id.
        :param suite_run_id: The suite run's id.
        :return: The suite run.
        """
        return self.client.request(
            "GET", agent_path(agent_id, "eval-suite-runs", suite_run_id)
        )

    def quote(
        self,
        agent_id: str,
        model_version_id: str | None = None,
        suite: str | None = None,
        compute: str | None = None,
        rerun: bool = False,
        window: TraceWindow | None = None,
        harness: str | None = None,
        harness_config: str | None = None,
        prompt: str | None = None,
        base_model: str | None = None,
    ) -> dict[str, Any]:
        """What running *suite* on a model version, or a catalog model, costs, making nothing.

        :param agent_id: The agent's id.
        :param model_version_id: The model version to score; give this or ``base_model``.
        :param suite: ``NAME`` or ``NAME:vN``; ``None`` is the agent's ``default`` suite.
        :param compute: ``hosted`` or a cluster's name; Arena's default is ``hosted``.
        :param rerun: Price a new eval run for every eval, reusing none.
        :param window: The hours, by when each conversation started, that its evals on traces datasets score; Arena's default otherwise.
        :param harness: The harness environment evals play, ``NAME`` or ``NAME@VERSION``; ``None`` plays none unless ``harness_config`` names one.
        :param harness_config: ``NAME``, ``NAME:vN`` or ``NAME:v0``.
        :param prompt: The system prompt its evals on prompt-and-answer datasets and the agent's live traffic send, ``NAME`` or ``NAME:vN``; ``"none"`` sends none, ``None`` is Arena's default, which sends live traffic as recorded.
        :param base_model: A catalog model to score, by Hub id, in place of ``model_version_id``.
        :return: Each eval's line with the judge that scores it and that judge's prices, each scored model version's GPU price, and the total.
        """
        body = suite_run_body(
            model_version_id,
            suite,
            compute,
            rerun,
            window,
            harness,
            harness_config,
            prompt,
            base_model,
        )
        return self.client.request(
            "POST", agent_path(agent_id, "eval-suite-runs", "quote"), json=body
        )

    def create(
        self,
        agent_id: str,
        model_version_id: str | None = None,
        suite: str | None = None,
        compute: str | None = None,
        rerun: bool = False,
        window: TraceWindow | None = None,
        harness: str | None = None,
        harness_config: str | None = None,
        prompt: str | None = None,
        base_model: str | None = None,
    ) -> dict[str, Any]:
        """Start a run of *suite* on a model version, as the Evals page's Run does, or on a catalog model.

        New evals are billed at their :meth:`quote` lines; a Pay as you go
        balance must cover the total.

        :param agent_id: The agent's id.
        :param model_version_id: The model version to score; give this or ``base_model``.
        :param suite: ``NAME`` or ``NAME:vN``; ``None`` is the agent's ``default`` suite.
        :param compute: ``hosted`` or a cluster's name; Arena's default is ``hosted``.
        :param rerun: Make a new eval run for every eval, reusing none.
        :param window: The hours, by when each conversation started, that its evals on traces datasets score; Arena's default otherwise.
        :param harness: The harness environment evals play, ``NAME`` or ``NAME@VERSION``; ``None`` plays none unless ``harness_config`` names one.
        :param harness_config: ``NAME``, ``NAME:vN`` or ``NAME:v0``.
        :param prompt: The system prompt its evals on prompt-and-answer datasets and the agent's live traffic send, ``NAME`` or ``NAME:vN``; ``"none"`` sends none, ``None`` is Arena's default, which sends live traffic as recorded.
        :param base_model: A catalog model to score, by Hub id, in place of ``model_version_id``; its score is saved under the agent's base version of it.
        :return: The new suite run.
        """
        body = suite_run_body(
            model_version_id,
            suite,
            compute,
            rerun,
            window,
            harness,
            harness_config,
            prompt,
            base_model,
        )
        return self.client.request(
            "POST", agent_path(agent_id, "eval-suite-runs"), json=body
        )

    def stop(self, agent_id: str, suite_run_id: str) -> dict[str, Any]:
        """Stop a suite run: each of its evals still going that no other suite run shares.

        :param agent_id: The agent's id.
        :param suite_run_id: The suite run's id.
        :return: The suite run.
        """
        return self.client.request(
            "POST", agent_path(agent_id, "eval-suite-runs", suite_run_id, "stop")
        )

    def delete(self, agent_id: str, suite_run_id: str) -> None:
        """Delete an ended suite run, its comparison run, and the eval runs and files nothing else keeps.

        :param agent_id: The agent's id.
        :param suite_run_id: The suite run's id.
        """
        self.client.request(
            "DELETE", agent_path(agent_id, "eval-suite-runs", suite_run_id)
        )


def check_one_model(model_version_id: str | None, base_model: str | None) -> None:
    """Refuse a model version and a catalog model when both or neither are given.

    :param model_version_id: The model version's id.
    :param base_model: The catalog model's Hub id.
    :raises ValueError: Both or neither are given.
    """
    if (model_version_id is None) == (base_model is None):
        msg = "Specify model_version_id or base_model" + (
            "." if model_version_id is None else ", not both."
        )
        raise ValueError(msg)


def suite_run_body(
    model_version_id: str | None,
    suite: str | None,
    compute: str | None,
    rerun: bool,
    window: TraceWindow | None,
    harness: str | None,
    harness_config: str | None,
    prompt: str | None,
    base_model: str | None,
) -> dict[str, Any]:
    """The body a suite run's quote and create both send, leaving Arena's defaults to Arena.

    :param model_version_id: The model version to score, or ``None`` with ``base_model``.
    :param suite: ``NAME`` or ``NAME:vN``; ``None`` leaves the agent's ``default`` suite to Arena.
    :param compute: ``hosted`` or a cluster's name; ``None`` leaves Arena's default.
    :param rerun: Make a new eval run for every eval, reusing none.
    :param window: The hours its evals on traces datasets score; ``None`` leaves Arena's default.
    :param harness: ``NAME`` or ``NAME@VERSION``; ``None`` runs no harness unless ``harness_config`` names one.
    :param harness_config: ``NAME``, ``NAME:vN`` or ``NAME:v0``.
    :param prompt: ``NAME`` or ``NAME:vN``; ``"none"`` sends no prompt, ``None`` leaves Arena's default.
    :param base_model: The Hub id of the catalog model to score, or ``None`` with ``model_version_id``.
    :return: The body.
    :raises ValueError: Both or neither of ``model_version_id`` and ``base_model`` are given.
    """
    check_one_model(model_version_id, base_model)
    body = given(
        model=model_version_id,
        baseModel=base_model,
        suite=suite,
        compute=compute,
        rerun=rerun or None,
        window=window,
        harness=harness,
        harnessConfig=harness_config,
    )
    if prompt is not None:
        body["prompt"] = None if prompt == "none" else prompt
    return body


class Arena:
    """Arena's agent API, typed: ``base_models``, ``agents``, ``training_runs``, ``model_versions``, ``deployments``, ``traces``, ``datasets``, ``evals``, ``eval_suites``, ``eval_suite_runs``."""

    def __init__(self, client: ArenaClient | None = None) -> None:
        """Use *client*, else a new one from the stored key or ``ARENA_API_KEY``.

        :param client: The client.
        """
        self.client = client or ArenaClient()
        self.base_models = BaseModels(self.client)
        self.agents = Agents(self.client)
        self.training_runs = TrainingRuns(self.client)
        self.model_versions = ModelVersions(self.client)
        self.deployments = Deployments(self.client)
        self.traces = Traces(self.client)
        self.datasets = Datasets(self.client)
        self.evals = AgentFiles(self.client, "evals")
        self.eval_suites = EvalSuites(self.client)
        self.eval_suite_runs = EvalSuiteRuns(self.client)

    def __enter__(self) -> Self:
        """Use the SDK in a ``with`` block; the client closes at its end.

        :return: This SDK.
        """
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Close the client.

        :param exc_type: The exception's type, if one was raised.
        :param exc: The exception, if one was raised.
        :param traceback: Its traceback.
        """
        self.client.close()
