# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""``arena clusters create`` on AWS waits for the caller's new EKS access to
take effect before its first call inside the cluster.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import click
import pytest

from agilerl.byoc.provisioning.providers.aws import access
from agilerl.byoc.provisioning.providers.aws.access import (
    ensure_caller_cluster_admin,
)

CALLER = "arn:aws:iam::123456789012:user/byoc-provisioner"


@dataclass
class FakeCluster:
    """The AWS CLI and kubectl against a cluster whose access check answers
    *answers* in order, then keeps giving the last one.
    """

    answers: list[str]
    calls: list[str] = field(default_factory=list)

    def __call__(self, argv: list[str], **_: object) -> subprocess.CompletedProcess:
        if argv[0] == "kubectl":
            self.calls.append("can-i")
            answer = self.answers[min(self.calls.count("can-i"), len(self.answers)) - 1]
            if answer in ("yes", "no"):
                return subprocess.CompletedProcess(
                    argv, 0 if answer == "yes" else 1, f"{answer}\n", ""
                )
            return subprocess.CompletedProcess(argv, 1, "", answer)
        self.calls.append(" ".join(argv[1:3]))
        if argv[1:3] == ["sts", "get-caller-identity"]:
            return subprocess.CompletedProcess(argv, 0, json.dumps({"Arn": CALLER}), "")
        return subprocess.CompletedProcess(argv, 0, "{}", "")


@pytest.fixture(autouse=True)
def no_waiting(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(access, "resolve_aws_executable", lambda: "aws")
    monkeypatch.setattr(access.time, "sleep", lambda _seconds: None)


def grant(cluster: FakeCluster, tmp_path: Path) -> None:
    ensure_caller_cluster_admin(
        cluster_name="t13-aws",
        region="us-east-2",
        kubeconfig_path=tmp_path / "kubeconfig",
        run=cluster,
    )


def test_returns_once_access_holds_for_three_checks_in_a_row(tmp_path: Path) -> None:
    cluster = FakeCluster(answers=["no", "yes", "no", "yes", "yes", "yes"])

    grant(cluster, tmp_path)

    assert cluster.calls == [
        "sts get-caller-identity",
        "eks create-access-entry",
        "eks associate-access-policy",
        *["can-i"] * 6,
    ]


def test_fails_with_the_refusal_when_access_never_takes_effect(
    tmp_path: Path,
) -> None:
    refusal = 'secrets is forbidden: User "byoc-provisioner" cannot list resource'
    cluster = FakeCluster(answers=[refusal])

    with pytest.raises(click.ClickException, match="did not grant") as raised:
        grant(cluster, tmp_path)

    assert refusal in raised.value.message
    assert cluster.calls.count("can-i") == (
        access.ACCESS_WAIT_SECONDS // access.ACCESS_CHECK_INTERVAL_SECONDS
    )
