# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""The AWS CLI is resolved once in ``cluster_outputs`` and reused for the
kubeconfig write, while the helpers keep their own lookup for other callers.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import pytest

from agilerl.byoc.provisioning.providers.aws import kubeconfig, provider
from agilerl.byoc.provisioning.providers.aws.kubeconfig import (
    build_eks_kubeconfig_argv,
    write_eks_kubeconfig,
)

AWS_CLI = "/opt/aws-cli/bin/aws"

VALUES: dict[str, object] = {
    "cluster_name": "acme-gpu",
    "context": "ctx",
    "cluster_id": "acme-gpu-id",
    "region": "us-east-2",
    "cluster_endpoint": "https://example.invalid",
    "storage_access_key_id": "key",
    "storage_secret_access_key": "secret",
    "worker_node_group_ids": {},
}


def test_cluster_outputs_resolves_the_aws_cli_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The executable resolved by the provider is the one the write uses."""
    lookups: list[str] = []

    def resolve() -> str:
        lookups.append("resolve")
        return AWS_CLI

    seen: dict[str, Any] = {}

    def fake_write(
        cluster_name: str,
        region: str,
        kubeconfig_path: Path,
        run: object = subprocess.run,
        executable: str | None = None,
    ) -> None:
        seen["executable"] = executable
        kubeconfig_path.write_text("", encoding="utf-8")

    monkeypatch.setattr(provider, "resolve_aws_executable", resolve)
    monkeypatch.setattr(provider, "write_eks_kubeconfig", fake_write)

    provider.AwsProvider().cluster_outputs(VALUES, tmp_path, subprocess.run)

    assert seen["executable"] == AWS_CLI
    assert lookups == ["resolve"]


def test_cluster_outputs_still_requires_the_aws_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(provider, "resolve_aws_executable", lambda: None)

    with pytest.raises(Exception, match="AWS CLI not found"):
        provider.AwsProvider().cluster_outputs(VALUES, tmp_path, subprocess.run)


def test_build_argv_looks_the_cli_up_when_none_is_passed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Callers that do not resolve first keep the default lookup."""
    monkeypatch.setattr(kubeconfig, "resolve_aws_executable", lambda: AWS_CLI)

    argv = build_eks_kubeconfig_argv("acme-gpu", "us-east-2", tmp_path / "kubeconfig")

    assert argv[0] == AWS_CLI


def test_build_argv_still_raises_without_the_aws_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(kubeconfig, "resolve_aws_executable", lambda: None)

    with pytest.raises(FileNotFoundError):
        build_eks_kubeconfig_argv("acme-gpu", "us-east-2", tmp_path / "kubeconfig")


def test_write_uses_the_executable_it_is_given(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A passed-in executable is used without a second lookup."""

    def refuse() -> str | None:
        msg = "resolve_aws_executable should not be called"
        raise AssertionError(msg)

    monkeypatch.setattr(kubeconfig, "resolve_aws_executable", refuse)
    kubeconfig_path = tmp_path / "kubeconfig"
    seen: list[list[str]] = []

    def run(argv: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        seen.append(argv)
        kubeconfig_path.write_text("", encoding="utf-8")
        return subprocess.CompletedProcess(argv, 0, "", "")

    write_eks_kubeconfig("acme-gpu", "us-east-2", kubeconfig_path, run, AWS_CLI)

    assert seen[0][0] == AWS_CLI
