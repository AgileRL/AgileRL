# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""Arena's replies about one agent and its data, with every field Arena sends (``platform/frontend/src/api-types``)."""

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
}
