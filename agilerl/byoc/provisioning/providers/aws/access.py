# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""Grant the provisioning caller access to an EKS cluster."""

from __future__ import annotations

import json
import re
import subprocess
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import click

from agilerl.byoc.provisioning.kubectl import (
    AGENT_NAMESPACE,
    KubectlRun,
    kubeconfig_env,
    kubectl,
    require_kubectl,
)
from agilerl.byoc.provisioning.providers.aws.kubeconfig import (
    resolve_aws_executable,
    write_eks_kubeconfig,
)
from agilerl.byoc.provisioning.providers.aws.spec import AWS_ACCOUNT_ID_PATTERN

CLUSTER_ADMIN_POLICY_ARN = (
    "arn:aws:eks::aws:cluster-access-policy/AmazonEKSClusterAdminPolicy"
)
# EKS applies a new access policy seconds after the association returns, and
# each API server applies it on its own, so one "yes" can be followed by a
# refusal. Access counts as effective after this many answers in a row.
ACCESS_YES_IN_A_ROW = 3
ACCESS_CHECK_INTERVAL_SECONDS = 2
ACCESS_WAIT_SECONDS = 300
# The first thing Cilium's Helm install reads.
ACCESS_CHECK = ["auth", "can-i", "list", "secrets", "--namespace", "kube-system"]


def ensure_caller_cluster_admin(
    cluster_name: str,
    region: str,
    kubeconfig_path: Path,
    run: KubectlRun = subprocess.run,
    principal_arn: str | None = None,
) -> None:
    """Give the current IAM principal cluster admin on *cluster_name*.

    Setting ``authentication_mode`` without
    ``bootstrap_cluster_creator_admin_permissions`` leaves the creator with
    no access entry, so kubectl is rejected. Returns once the cluster, through
    *kubeconfig_path*, lets the caller act as admin.
    """
    if principal_arn is None:
        principal_arn = caller_eks_principal(run)
    created = _run(
        [
            "eks",
            "create-access-entry",
            "--cluster-name",
            cluster_name,
            "--principal-arn",
            principal_arn,
            "--region",
            region,
        ],
        run=run,
        check=False,
    )
    if created.returncode != 0 and "ResourceInUseException" not in _detail(created):
        msg = f"aws eks create-access-entry failed. {_detail(created)}".strip()
        raise click.ClickException(msg)
    _run(
        [
            "eks",
            "associate-access-policy",
            "--cluster-name",
            cluster_name,
            "--principal-arn",
            principal_arn,
            "--policy-arn",
            CLUSTER_ADMIN_POLICY_ARN,
            "--access-scope",
            "type=cluster",
            "--region",
            region,
        ],
        run=run,
    )
    _wait_for_cluster_admin(kubeconfig_path, run=run)


def caller_eks_principal(run: KubectlRun = subprocess.run) -> str:
    """Resolve the caller's EKS principal before applying infrastructure.

    :param run: Runner for AWS CLI commands.
    :return: IAM user or role ARN for the EKS access entry.
    """
    identity = _run(["sts", "get-caller-identity", "--output", "json"], run=run)
    principal = _principal_arn(identity.stdout)
    if principal.endswith(":root") or ":federated-user/" in principal:
        msg = "EKS access entries require an AWS IAM user or an assumed IAM role."
        raise click.ClickException(msg)
    return _eks_principal_arn(principal, run)


def eks_cluster_is_active(
    cluster_name: str, region: str, run: KubectlRun = subprocess.run
) -> bool:
    """Check whether a cluster can serve Kubernetes cleanup requests.

    :param cluster_name: Name of the EKS cluster.
    :param region: AWS region of the cluster.
    :param run: Runner for AWS CLI commands.
    :return: Whether the cluster is active or updating.
    """
    result = _run(
        [
            "eks",
            "describe-cluster",
            "--name",
            cluster_name,
            "--region",
            region,
            "--query",
            "cluster.status",
            "--output",
            "text",
        ],
        run=run,
        check=False,
    )
    if result.returncode == 0:
        return result.stdout.strip() in ("ACTIVE", "UPDATING")
    detail = _detail(result)
    if "ResourceNotFoundException" in detail:
        return False
    msg = f"Could not check access to EKS cluster {cluster_name!r}. {detail}"
    raise click.ClickException(msg)


def require_cluster_cleanup_access(
    cluster_name: str, region: str, delete_gateway: bool
) -> None:
    """Verify the caller can delete the Kubernetes resources used by teardown.

    :param cluster_name: Name of the EKS cluster.
    :param region: AWS region of the cluster.
    :param delete_gateway: Also check permission to delete the gateway.
    """
    if not eks_cluster_is_active(cluster_name, region):
        return
    require_kubectl()
    resources = ["services"]
    if delete_gateway:
        resources.append("gateways.gateway.networking.k8s.io")
    with TemporaryDirectory() as directory:
        kubeconfig = Path(directory) / "kubeconfig"
        write_eks_kubeconfig(cluster_name, region, kubeconfig)
        env = kubeconfig_env(kubeconfig)
        for resource in resources:
            answer = kubectl(
                [
                    "auth",
                    "can-i",
                    "delete",
                    resource,
                    "--namespace",
                    AGENT_NAMESPACE,
                    "--request-timeout=15s",
                ],
                env=env,
                run=subprocess.run,
                check=False,
            )
            if answer.returncode != 0 or answer.stdout.strip() != "yes":
                msg = (
                    f"The selected AWS identity cannot delete {resource} in the "
                    f"{AGENT_NAMESPACE!r} namespace of EKS cluster {cluster_name!r}. "
                    "Select a same-account cleanup identity with EKS access and "
                    "verify that this machine can reach the cluster endpoint."
                )
                raise click.ClickException(msg)


def _wait_for_cluster_admin(kubeconfig_path: Path, run: KubectlRun) -> None:
    env = kubeconfig_env(kubeconfig_path)
    in_a_row = 0
    for _ in range(ACCESS_WAIT_SECONDS // ACCESS_CHECK_INTERVAL_SECONDS):
        answer = kubectl(ACCESS_CHECK, env=env, run=run, check=False)
        in_a_row = in_a_row + 1 if answer.stdout.strip() == "yes" else 0
        if in_a_row == ACCESS_YES_IN_A_ROW:
            return
        time.sleep(ACCESS_CHECK_INTERVAL_SECONDS)
    msg = (
        "EKS did not grant cluster-admin access to this IAM principal within "
        f"{ACCESS_WAIT_SECONDS} seconds of associating {CLUSTER_ADMIN_POLICY_ARN}. "
        f"kubectl {' '.join(ACCESS_CHECK)}: {_detail(answer)}"
    )
    raise click.ClickException(msg)


def _principal_arn(payload: str) -> str:
    try:
        identity = json.loads(payload)
    except json.JSONDecodeError as exc:
        msg = "aws sts get-caller-identity did not return JSON."
        raise click.ClickException(msg) from exc
    arn = identity.get("Arn") if isinstance(identity, dict) else None
    if not isinstance(arn, str) or not arn:
        msg = "aws sts get-caller-identity did not return an ARN."
        raise click.ClickException(msg)
    return arn


def _eks_principal_arn(arn: str, run: KubectlRun) -> str:
    """EKS access entries require the IAM role ARN, including its path."""
    session = re.fullmatch(
        rf"arn:([^:]+):sts::({AWS_ACCOUNT_ID_PATTERN}):assumed-role/([^/]+)/[^/]+", arn
    )
    if session is None:
        return arn
    partition, account, role = session.groups()
    result = _run(
        [
            "iam",
            "get-role",
            "--role-name",
            role,
            "--query",
            "Role.Arn",
            "--output",
            "text",
        ],
        run=run,
        check=False,
    )
    if result.returncode != 0:
        msg = (
            "Could not resolve the current IAM role for EKS. "
            f"Allow iam:GetRole on that role. {_detail(result)}"
        )
        raise click.ClickException(msg)
    resolved = result.stdout.strip()
    expected = (
        rf"arn:{re.escape(partition)}:iam::{account}:role/(?:[^:]+/)?{re.escape(role)}"
    )
    if not re.fullmatch(expected, resolved):
        msg = "AWS IAM did not return the IAM role for the current AWS session."
        raise click.ClickException(msg)
    return resolved


def _detail(result: subprocess.CompletedProcess[str]) -> str:
    return result.stderr.strip() or result.stdout.strip()


def _run(
    args: list[str],
    run: KubectlRun,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    executable = resolve_aws_executable()
    if executable is None:
        msg = "AWS CLI not found. Install it and add aws to PATH."
        raise click.ClickException(msg)
    result = run(
        [executable, *args],
        check=False,
        capture_output=True,
        text=True,
    )
    if check and result.returncode != 0:
        rendered = " ".join([executable, *args])
        detail = _detail(result)
        msg = f"{rendered} failed.{f' {detail}' if detail else ''}"
        raise click.ClickException(msg)
    return result
