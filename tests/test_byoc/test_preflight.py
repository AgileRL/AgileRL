# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""Cluster preflight checks read from kubectl output."""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass, field
from typing import Any

import click
import pytest

from agilerl.byoc.preflight import (
    CheckStatus,
    PreflightCheck,
    kubernetes_version_check,
    one_agent_check,
    require_passed,
    storage_class_check,
)

ENV = {"KUBECONFIG": "/pinned/kubeconfig"}


def storage_class(name: str, default: bool = False) -> dict[str, Any]:
    annotations = (
        {"storageclass.kubernetes.io/is-default-class": "true"} if default else {}
    )
    return {"metadata": {"name": name, "annotations": annotations}}


def agent_deployment(namespace: str, release: str | None) -> dict[str, Any]:
    labels = {"app.kubernetes.io/name": "arena-byoc-agent"}
    if release is not None:
        labels["app.kubernetes.io/instance"] = release
    return {
        "metadata": {
            "name": "arena-byoc-agent",
            "namespace": namespace,
            "labels": labels,
        }
    }


@dataclass
class FakeKubectl:
    """Answers the read-only kubectl calls these checks make."""

    version: dict[str, str] = field(
        default_factory=lambda: {"major": "1", "minor": "31"}
    )
    storage_classes: list[dict[str, Any]] = field(default_factory=list)
    deployments: list[dict[str, Any]] = field(default_factory=list)

    def __call__(
        self, argv: list[str], **kwargs: Any
    ) -> subprocess.CompletedProcess[str]:
        args = argv[1:-1]
        if args[0] == "version":
            payload: object = {"serverVersion": self.version}
        elif args[:2] == ["get", "storageclasses"]:
            payload = {"items": self.storage_classes}
        elif args[:2] == ["get", "deployments"]:
            payload = {"items": self.deployments}
        else:
            msg = f"unexpected kubectl call {args}"
            raise AssertionError(msg)
        return subprocess.CompletedProcess(argv, 0, json.dumps(payload), "")


@pytest.fixture
def kubectl(monkeypatch: pytest.MonkeyPatch) -> FakeKubectl:
    fake = FakeKubectl()
    monkeypatch.setattr("agilerl.byoc.preflight.subprocess.run", fake)
    return fake


@pytest.mark.parametrize(
    ("minor", "status"), [("30+", CheckStatus.PASS), ("29", CheckStatus.FAIL)]
)
def test_kubernetes_must_be_at_least_1_30(
    kubectl: FakeKubectl, minor: str, status: CheckStatus
) -> None:
    kubectl.version = {"major": "1", "minor": minor}

    check = kubernetes_version_check(ENV)

    assert check.status is status
    assert check.detail == f"Kubernetes 1.{minor.rstrip('+')}"
    if status is CheckStatus.FAIL:
        assert check.fix is not None
        assert "Kubernetes 1.30 or later" in check.fix


@pytest.mark.parametrize(
    ("classes", "named", "status", "detail"),
    [
        (
            [storage_class("fast"), storage_class("standard", default=True)],
            None,
            CheckStatus.PASS,
            "Default StorageClass standard",
        ),
        ([storage_class("fast")], None, CheckStatus.WARN, "No default StorageClass"),
        (
            [storage_class("a", default=True), storage_class("b", default=True)],
            None,
            CheckStatus.WARN,
            "Multiple default StorageClasses: a, b",
        ),
        (
            [storage_class("fast")],
            "fast",
            CheckStatus.PASS,
            "Ray data uses StorageClass fast",
        ),
        (
            [],
            "fast",
            CheckStatus.FAIL,
            "StorageClass fast (configured for Ray data) does not exist",
        ),
    ],
)
def test_storage_class_check(
    kubectl: FakeKubectl,
    classes: list[dict[str, Any]],
    named: str | None,
    status: CheckStatus,
    detail: str,
) -> None:
    kubectl.storage_classes = classes

    check = storage_class_check(ENV, named)

    assert (check.status, check.detail) == (status, detail)


def test_other_arena_agents_fail_the_one_agent_check(kubectl: FakeKubectl) -> None:
    kubectl.deployments = [
        agent_deployment("arena", "corp-k8s"),
        agent_deployment("tenant-b", "other"),
        agent_deployment("tenant-b", "other"),
        agent_deployment("legacy", None),
    ]

    own_only = one_agent_check(ENV, "arena", "corp-k8s")
    kubectl.deployments = kubectl.deployments[:1]
    alone = one_agent_check(ENV, "arena", "corp-k8s")

    assert own_only.status is CheckStatus.FAIL
    assert own_only.detail == (
        "Arena agents already in this cluster: legacy/arena-byoc-agent, tenant-b/other"
    )
    assert alone.status is CheckStatus.PASS


def test_require_passed_names_the_failed_checks() -> None:
    passed = PreflightCheck("kubernetes_version", CheckStatus.PASS, "ok")
    warned = PreflightCheck("storage_class", CheckStatus.WARN, "hmm")
    failed = PreflightCheck("one_agent", CheckStatus.FAIL, "no")

    require_passed([passed, warned])
    with pytest.raises(click.ClickException, match=r"Preflight failed: one_agent\."):
        require_passed([passed, failed])
