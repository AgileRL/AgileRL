# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""Arena's replies about one agent, its data, its runs and its deployments, with every field Arena sends (``platform/frontend/src/api-types``)."""

from __future__ import annotations

from typing import Any

AGENT = "01JA0000000000000000000001"
OTHER_AGENT = "01JA0000000000000000000002"
DEPLOYMENT = "01JP0000000000000000000001"
MODEL_VERSION = "01JV0000000000000000000001"
DATASET = "01JD0000000000000000000001"
ENV = "01JE0000000000000000000001"
ENV_VERSION = "01JE0000000000000000000002"
CREATED_AT = "2026-12-17T07:19:41Z"
UPDATED_AT = "2026-12-22T09:25:41Z"

# An AgentView of an agent that serves.
AGENT_VIEW: dict[str, Any] = {
    "id": AGENT,
    "name": "support",
    "slug": "support",
    "description": None,
    "urlHost": "support",
    "piiRedaction": True,
    "recordTraces": True,
    "currentDeploymentId": DEPLOYMENT,
    "deploymentPhase": "Serving",
    "archivedAt": None,
    "createdAt": CREATED_AT,
    "url": "https://support.agents.test",
}
# A DeploymentView of managed serving.
DEPLOYMENT_VIEW: dict[str, Any] = {
    "id": DEPLOYMENT,
    "modelVersionId": MODEL_VERSION,
    "revision": 1,
    "servingMode": "managed",
    "managedModel": "Qwen/Qwen3.6-35B-A3B",
    "phase": "Serving",
    "compute": "hosted",
    "promptVersionId": None,
    "promptReference": None,
    "billedFrom": None,
    "served": True,
    "replicas": None,
    "scaleToZero": None,
    "wakingSince": None,
    "wakeError": None,
    "reachable": True,
    "unreachableReason": None,
}
# An AgentDetailView.
AGENT_DETAIL = {**AGENT_VIEW, "deployment": DEPLOYMENT_VIEW, "suspendedBy": None}
SETTINGS_VIEW: dict[str, Any] = {
    "spendCapUsdMonth": 50.0,
    "rateLimitRpm": 60,
    "piiRedaction": True,
    "piiEntityTypes": None,
    "harness": "codex",
    "sessionIdleMinutes": 30,
    "recordTraces": True,
}
# A DatasetView of an uploaded file.
DATASET_VIEW: dict[str, Any] = {
    "id": DATASET,
    "agentId": AGENT,
    "ownerAgentId": AGENT,
    "description": None,
    "kind": "sft",
    "source": "upload",
    "snapshotId": None,
    "copiedFromDatasetId": None,
    "storageClusterId": None,
    "hfDatasetId": None,
    "hfConfig": None,
    "fileName": "faq.jsonl",
    "rowCount": 12000,
    "trainingRowCount": 9600,
    "heldOutRowCount": 2400,
    "unsealedTraceCount": None,
    "openTraceCount": None,
    "splits": None,
    "previewSplit": None,
    "metadata": {
        "columns": {"format": "prompt_target", "prompt": "prompt", "target": "reply"}
    },
    "columnStats": None,
    "phase": "Ready",
    "conditions": [],
    "deletionRequestedAt": None,
    "createdAt": CREATED_AT,
    "updatedAt": UPDATED_AT,
    "name": "faq",
    "sharedWith": [],
}
DATASET_VERSION_VIEW: dict[str, Any] = {
    "id": "01JW0000000000000000000002",
    "version": 2,
    "reference": "faq:v2",
    "heldOutFraction": 0.2,
    "seed": "7",
    "splitChanged": True,
    "isCurrent": True,
    "overrideCount": 3,
    "heldOutRows": 81,
    "heldOutRowsEstimated": False,
    "sessions": None,
    "warning": None,
    "createdByUserId": None,
    "createdAt": UPDATED_AT,
}
ENVIRONMENT_VIEW: dict[str, Any] = {
    "id": ENV,
    "agentId": AGENT,
    "ownerAgentId": AGENT,
    "description": None,
    "multiAgent": False,
    "currentVersionId": ENV_VERSION,
    "copiedFromEnvironmentId": None,
    "archivedAt": None,
    "createdAt": CREATED_AT,
    "updatedAt": UPDATED_AT,
    "name": "gsm",
    "sharedWith": [],
}
# A VersionView of an environment version from an image, which Arena builds no sandbox image for.
ENV_VERSION_VIEW: dict[str, Any] = {
    "id": ENV_VERSION,
    "environmentId": ENV,
    "versionName": "v1",
    "sourceKind": "image",
    "uri": None,
    "entrypoint": None,
    "availableEntrypoints": None,
    "factory": None,
    "envConfig": None,
    "image": "ghcr.io/acme/env:1",
    "port": 8000,
    "command": None,
    "url": None,
    "maxTurns": 5,
    "actionField": None,
    "packages": None,
    "resourcesAreJobTotal": False,
    "sourceCheck": None,
    "checkVerdict": "passed",
    "maxSessions": None,
    "checkState": "passed",
    "checkRefusal": None,
    "trainingRefusal": None,
    "archivedAt": None,
    "cpuPerEnv": None,
    "ramGbPerEnv": None,
    "phase": "Ready",
    "profile": None,
    "sandboxImages": [],
    "createdAt": CREATED_AT,
}
# A check's results with two failed stages, as an environment version's sourceCheck and a rubric version's check.details hold them.
FAILED_CHECK: dict[str, Any] = {
    "checks": [
        {"name": "build", "outcome": "passed", "detail": ""},
        {"name": "step", "outcome": "failed", "detail": "KeyError: 'action'"},
        {"name": "reset", "outcome": "failed", "detail": "It never answered."},
        {"name": "concurrency", "outcome": "not_checked", "detail": ""},
    ]
}
# Text that drives a terminal, and how the CLI prints it.
RAW = "Hi\x00\x07\x08\x1b[2J\x7f\x9b"
ESCAPED = r"Hi\x00\x07\x08\x1b[2J\x7f\x9b"
# A FileVersionView of a prompt.
FILE_VERSION_VIEW: dict[str, Any] = {
    "id": "01JQ0000000000000000000002",
    "version": 2,
    "reference": "support:v2",
    "sha256": "a68b5c8217a9e8ddc40b9a09c2850bc4fb37978642e1f74396762d926a3c06a5",
    "sizeBytes": 15,
    "isCurrent": True,
    "createdBy": {
        "id": "01JU0000000000000000000001",
        "email": "ada@example.com",
        "name": "Ada Lovelace",
    },
    "createdAt": UPDATED_AT,
    "archivedAt": None,
    "check": None,
    "metadata": {},
}
FILE_VIEW: dict[str, Any] = {
    "id": "01JQ0000000000000000000001",
    "name": "support",
    "title": None,
    "tags": [],
    "createdAt": CREATED_AT,
    "updatedAt": UPDATED_AT,
    "currentVersion": FILE_VERSION_VIEW,
}
# A FileVersionDetailView, as show, create and push answer.
FILE_DETAIL = {
    **FILE_VERSION_VIEW,
    "name": "support",
    "body": "You are terse.\n",
    "document": None,
}
JUDGE_OPTIONS: dict[str, Any] = {
    "managed": [
        {
            "model": "Qwen/Qwen3.6-35B-A3B",
            "input_usd_per_mtok": "0.17",
            "output_usd_per_mtok": "1.2",
        }
    ],
    "managed_available_for_training": True,
    "own_key_providers": ["openai", "anthropic"],
    "judge_blocked_reason": None,
    "secrets": [
        {"name": "ANTHROPIC_API_KEY", "last_four": "abcd"},
        {"name": "OPENAI_API_KEY", "last_four": "wxyz"},
    ],
    "max_source_bytes": 65536,
}
# A trace session, as Arena lists it.
SESSION_VIEW: dict[str, Any] = {
    "id": "01JS0000000000000000000001",
    "state": "closed",
    "started_at": "2026-12-22T09:20:00Z",
    "last_turn_at": UPDATED_AT,
    "turns": 1200,
    "first_message": "Where is A12?",
}
RUN = "01JR0000000000000000000001"
CHECKPOINT = "01JC0000000000000000000002"
SUITE_RUN = "01JY0000000000000000000001"
EVAL_RUN = "01JX0000000000000000000001"
OTHER_VERSION = "01JV0000000000000000000002"
BASE_MODEL = "Qwen/Qwen3.6-35B-A3B"
ADA = {
    "id": "01JU0000000000000000000001",
    "email": "ada@example.com",
    "name": "Ada Lovelace",
}
# A CheckpointView of a run's best and last checkpoint.
CHECKPOINT_VIEW: dict[str, Any] = {
    "id": CHECKPOINT,
    "step": 2,
    "isBest": True,
    "isLast": True,
    "evalLoss": 0.4,
    "modelVersionId": MODEL_VERSION,
    "createdAt": UPDATED_AT,
}
# A TrainingRunQuoteEval that scores every eval of the suite.
RUN_QUOTE_EVAL: dict[str, Any] = {
    "hours": 1.0,
    "usd": 15.02,
    "skipped": [],
    "allSkipped": False,
    "noEvalReason": None,
}
# A TrainingRunQuote: 1.27 h at $27.53, then $15.02 of eval.
RUN_QUOTE: dict[str, Any] = {
    "compute": "hosted",
    "resourceClass": "l40sx4",
    "gpuType": "l40s",
    "gpusPerNode": 4,
    "numNodes": 1,
    "hourlyUsd": 27.53,
    "steps": 12,
    "stepSeconds": 380.0,
    "fullLengthRows": False,
    "contextLength": 8192,
    "hours": 1.27,
    "estimateUsd": 49.98,
    "teacher": None,
    "eval": RUN_QUOTE_EVAL,
    "judge": None,
    "classes": [],
    "baseModel": BASE_MODEL,
}
# A TrainingRunView of a reinforcement run under way on an environment.
RUN_VIEW: dict[str, Any] = {
    "id": RUN,
    "agentId": AGENT,
    "name": "support-cispo",
    "description": None,
    "trainingType": "reinforcement",
    "compute": "hosted",
    "phase": "Running",
    "waitingReason": None,
    "waitingMessage": None,
    "failureReason": None,
    "failureCode": None,
    "stopRequested": False,
    "noEval": False,
    "estimateUsd": 49.98,
    "costUsd": 27.53,
    "refundUsd": 0.0,
    "createdAt": CREATED_AT,
    "updatedAt": UPDATED_AT,
    "promptVersionId": None,
    "promptReference": None,
    "harness": None,
    "harnessConfig": None,
    "baseModel": BASE_MODEL,
    "datasetId": None,
    "datasetVersionId": None,
    "datasetReference": None,
    "datasetSessionCount": None,
    "progress": {"step": 3, "steps": 12, "elapsedSeconds": 800, "secondsLeft": 2400},
    "result": None,
}
# A TrainingRunDetailView of RUN_VIEW.
RUN_DETAIL: dict[str, Any] = {
    **RUN_VIEW,
    "manifest": {
        "training_type": "reinforcement",
        "environment": "gsm:v1",
        "compute": "hosted",
    },
    "quote": RUN_QUOTE,
    "checkpoints": [],
    "bestCheckpoint": None,
    "trainedSeconds": None,
    "bestEvalLoss": None,
    "afterRunEval": None,
    "warnings": [],
}
SCORE = {"point": "0.8200", "lower": "0.7900", "upper": "0.8500"}
# An EvalResult with no comparison.
EVAL_RESULT: dict[str, Any] = {
    "score": SCORE,
    "evaluatedAt": UPDATED_AT,
    "evalRunId": EVAL_RUN,
    "judged": 248,
    "warning": None,
}
# A VersionComparison with the version live when the eval was planned.
COMPARISON: dict[str, Any] = {
    "comparisonId": "01JM0000000000000000000001",
    "versusModelVersionId": OTHER_VERSION,
    "versusIsLive": True,
    "versusManagedBase": False,
    "winOrTieRate": "0.6200",
    "outcomes": {"wins": 100, "ties": 54, "losses": 94},
    "notJudged": None,
    "scoreChange": {"point": "0.0500", "lower": "0.0100", "upper": "0.0900"},
    "outcome": "improved",
    "scoredPairs": 248,
    "judgedPairs": 248,
    "rubricVersionId": "01JB0000000000000000000001",
    "comparedAt": UPDATED_AT,
}
# An EvalReport with no scored row to show.
EVAL_REPORT: dict[str, Any] = {
    "summary": {
        "version": 2,
        "evalRunId": EVAL_RUN,
        "scoredAt": UPDATED_AT,
        "modelVersionId": MODEL_VERSION,
        "datasetVersionId": "01JW0000000000000000000002",
        "environmentVersionId": None,
        "episodes": None,
        "rubricVersionId": "01JB0000000000000000000001",
        "judgeModel": "zai-org/GLM-5.3-Flash",
        "score": SCORE,
        "conversations": 248,
        "errored": 0,
        "heldOut": 248,
        "leakGuardDropped": 0,
        "sessionsWithTools": 0,
        "multiTurnSessions": 12,
        "latencyP50Ms": 900,
        "latencyP95Ms": 2100,
        "ttftP50Ms": 336,
        "ttftP95Ms": 480,
        "meanOutputTokens": 210.5,
        "costUsd": "1.2345",
        "tokens": {
            "model": {"input": 100000, "output": 52000},
            "judge": {"input": 300000, "output": 25000},
        },
        "endReasons": {},
    },
    "distribution": [],
    "areas": [],
}
# An EvalRunView of a dataset eval that succeeded.
EVAL_RUN_VIEW: dict[str, Any] = {
    "id": EVAL_RUN,
    "trigger": "user",
    "trainingRunId": None,
    "candidateModelVersionId": MODEL_VERSION,
    "baselineModelVersionId": OTHER_VERSION,
    "harness": None,
    "harnessConfig": None,
    "prompt": "support:v4",
    "takesPrompt": True,
    "createdAt": CREATED_AT,
    "report": EVAL_REPORT,
    "phase": "Succeeded",
    "message": None,
    "result": EVAL_RESULT,
}
# An EvalAnswer of a row that failed both of its checks, its conversation not asked for.
EVAL_ANSWER: dict[str, Any] = {
    "rowKey": "9f2c4e",
    "score": 0.0,
    "reason": "Gives no source and blames the customer.",
    "error": None,
    "checks": {
        "cites_source": {"result": "fail", "reason": "Names no source."},
        "polite": {"result": "fail", "reason": "Blames them.", "samplesAgree": True},
    },
    "answer": {"role": "assistant", "content": "You should have read the policy."},
    "trajectory": None,
    "tools": None,
    "endReason": None,
    "turns": None,
}
# An EvalAnswers of that row alone.
EVAL_ANSWERS: dict[str, Any] = {
    "items": [EVAL_ANSWER],
    "nextCursor": None,
    "hasMore": False,
    "total": 1,
    "checks": [
        {"name": "cites_source", "question": "Does it name a source?"},
        {"name": "polite", "question": "Is it polite?"},
    ],
    "conversations": False,
}
# A SuiteRunModel.
SCORED_MODEL: dict[str, Any] = {
    "id": MODEL_VERSION,
    "displayName": "support-cispo, best",
    "label": None,
    "baseModel": BASE_MODEL,
}
LIVE_MODEL: dict[str, Any] = {
    "id": OTHER_VERSION,
    "displayName": "v2",
    "label": "v2",
    "baseModel": BASE_MODEL,
}
# A SuiteRunEvalView that succeeded.
SUITE_EVAL: dict[str, Any] = {
    "name": "triage-gold",
    "evalVersionId": "01JT0000000000000000000001",
    "evalRunId": EVAL_RUN,
    "reused": False,
    "passIf": None,
    "phase": "Succeeded",
    "message": None,
    "skipped": None,
    "window": None,
    "prompt": "support:v4",
    "takesPrompt": True,
    "comparison": None,
    "notCompared": None,
    "result": {
        "score": SCORE,
        "conversations": 248,
        "costUsd": "1.2345",
        "latencyP50Ms": 900,
        "ttftP50Ms": 336,
    },
}
# An EvalSuiteRunView that compares with no version.
SUITE_RUN_VIEW: dict[str, Any] = {
    "id": SUITE_RUN,
    "model": SCORED_MODEL,
    "suite": {
        "name": "release",
        "versionId": "01JT0000000000000000000009",
        "version": 1,
        "reference": "release:v1",
    },
    "compareWith": None,
    "forComparisonOf": None,
    "trigger": "user",
    "trainingRunId": None,
    "state": "succeeded",
    "createdAt": CREATED_AT,
    "evals": [SUITE_EVAL],
}
# An EvalSuiteRunQuoteJudge.
EVAL_QUOTE_JUDGE: dict[str, Any] = {
    "model": "zai-org/GLM-5.3-Flash",
    "inputUsdPerMtok": 0.1,
    "outputUsdPerMtok": 0.4,
}
# An EvalSuiteRunQuoteEval of a new eval of prompt-and-answer rows on GPUs.
EVAL_QUOTE_LINE: dict[str, Any] = {
    "name": "triage-gold",
    "modelVersionId": MODEL_VERSION,
    "forComparison": False,
    "reusedEvalRunId": None,
    "skipped": None,
    "window": None,
    "heldOutRows": 248,
    "heldOutRowsEstimated": False,
    "gpuHours": 0.5,
    "gpuUsd": 1.5,
    "cpuHours": 0.0,
    "cpuUsd": 0.0,
    "judge": EVAL_QUOTE_JUDGE,
    "judgeUsd": 0.42,
    "callsUsd": 0.0,
    "estimateUsd": 1.92,
    "prompt": "support:v4",
    "takesPrompt": True,
    "sourceKind": "promptAndAnswer",
}
# An EvalSuiteRunQuoteGpu.
EVAL_QUOTE_GPU: dict[str, Any] = {
    "modelVersionId": MODEL_VERSION,
    "baseModel": BASE_MODEL,
    "shape": "l40sx1",
    "hourlyUsd": 3.0,
    "reason": None,
}
EVAL_QUOTE: dict[str, Any] = {
    "compute": "hosted",
    "gpus": [EVAL_QUOTE_GPU],
    "cpuNode": None,
    "judge": EVAL_QUOTE_JUDGE,
    "evals": [
        EVAL_QUOTE_LINE,
        {
            **EVAL_QUOTE_LINE,
            "name": "triage-traffic",
            "heldOutRows": 81,
            "heldOutRowsEstimated": True,
            "gpuHours": 0.4,
            "gpuUsd": 1.2,
            "judgeUsd": 0.19,
            "estimateUsd": 1.39,
            "prompt": None,
            "takesPrompt": False,
            "sourceKind": "traces",
        },
    ],
    "totalUsd": 3.31,
    "complete": True,
}
# A ModelVersionListItem of a run's best checkpoint.
VERSION_ITEM: dict[str, Any] = {
    "id": MODEL_VERSION,
    "displayName": "support-cispo, best",
    "label": None,
    "createdAt": CREATED_AT,
    "createdBy": ADA,
    "kind": "checkpoint",
    "baseModel": BASE_MODEL,
    "checkpoint": {
        "trainingRunId": RUN,
        "trainingRunName": "support-cispo",
        "step": 2,
        "savedAt": CREATED_AT,
    },
    "trainedOn": None,
    "contextTokens": 262144,
    "live": False,
    "liveCompute": None,
    "inRegistry": True,
    "registryReason": "best",
    "latestEval": None,
}
# A ModelVersionView of VERSION_ITEM.
VERSION_VIEW: dict[str, Any] = {
    "id": MODEL_VERSION,
    "displayName": "support-cispo, best",
    "agentId": AGENT,
    "checkpointId": CHECKPOINT,
    "baseModel": BASE_MODEL,
    "inRegistry": True,
    "registryReason": "best",
    "createdAt": CREATED_AT,
}
# A ComparedVersion Arena knows nothing more of.
COMPARED_VERSION: dict[str, Any] = {
    "version": VERSION_ITEM,
    "latestEvalDetails": None,
    "featureCheck": None,
    "featureCheckUnavailable": None,
    "servingHistory": [],
    "recentCalls": None,
    "latestEnvironmentEval": None,
}
# A FeatureCheck of a candidate that reads no images.
LOSES_IMAGES: dict[str, Any] = {
    "ok": False,
    "checkedAt": UPDATED_AT,
    "candidateModelVersionId": MODEL_VERSION,
    "current": {"readsImages": True, "contextTokens": 262144},
    "candidate": {"readsImages": False, "contextTokens": 262144},
    "warnings": ["images"],
}
# A DeploymentRevisionView of a first deploy on GPUs.
REVISION_VIEW: dict[str, Any] = {
    **DEPLOYMENT_VIEW,
    "servingMode": "dedicated",
    "managedModel": None,
    "billedFrom": CREATED_AT,
    "replicas": {"desired": 2, "ready": 1},
    "createdAt": CREATED_AT,
    "modelVersionLabel": "v3",
    "change": None,
}
# A DeploymentChangeView of a deploy with no eval.
CHANGE_VIEW: dict[str, Any] = {
    "action": "deploy",
    "by": ADA,
    "createdAt": CREATED_AT,
    "fromModelVersionId": OTHER_VERSION,
    "fromModelVersionLabel": "v2",
    "evalRunId": None,
    "eval": None,
    "featureCheck": None,
}
# A DeployedView of a first deploy on GPUs.
DEPLOYED_VIEW: dict[str, Any] = {
    "orgFirstDeployment": False,
    "id": DEPLOYMENT,
    "revision": 3,
    "modelVersionId": MODEL_VERSION,
    "modelVersionLabel": "v3",
    "servingMode": "dedicated",
    "phase": "Pending",
    "scaleToZero": None,
    "idleSince": None,
    "wakingSince": None,
    "wakeError": None,
    "suspendedBy": None,
    "live": True,
    "compute": "hosted",
    "replacesDeploymentId": None,
    "targetClusterId": None,
    "resourceClassName": "l4x1",
    "pricePerHourUsd": 3.6,
    "conditions": [],
    "createdAt": CREATED_AT,
    "startedAt": None,
    "stoppedAt": None,
    "promptVersionId": None,
    "promptReference": None,
    "billedFrom": None,
    "replicas": None,
    "change": None,
    "reachable": True,
    "unreachableReason": None,
}
# What a fake answers to a write whose reply the test doesn't look at: the fields of every view above.
ANY_WRITE = {
    **AGENT_VIEW,
    **SETTINGS_VIEW,
    **DATASET_VIEW,
    **ENVIRONMENT_VIEW,
    **ENV_VERSION_VIEW,
    **FILE_VIEW,
    **FILE_DETAIL,
    **DATASET_VERSION_VIEW,
    **VERSION_VIEW,
    **EVAL_RUN_VIEW,
    **SUITE_RUN_VIEW,
    **RUN_DETAIL,
    **DEPLOYED_VIEW,
    "name": "support",
}
