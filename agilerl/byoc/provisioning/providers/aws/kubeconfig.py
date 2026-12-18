# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""Resolve the AWS CLI and build EKS kubeconfig commands."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import click
import yaml

from agilerl.byoc.provisioning.kubectl import KubectlRun


def resolve_aws_executable() -> str | None:
    """Return the AWS CLI path, or ``None`` when it is not on ``PATH``."""
    return shutil.which("aws")


def build_eks_kubeconfig_argv(
    cluster_name: str,
    region: str,
    kubeconfig_path: Path,
) -> list[str]:
    """Return ``aws eks update-kubeconfig`` arguments."""
    executable = resolve_aws_executable()
    if executable is None:
        msg = "AWS CLI not found."
        raise FileNotFoundError(msg)
    return [
        executable,
        "eks",
        "update-kubeconfig",
        "--name",
        cluster_name,
        "--region",
        region,
        "--kubeconfig",
        str(kubeconfig_path),
    ]


def write_eks_kubeconfig(
    cluster_name: str,
    region: str,
    kubeconfig_path: Path,
    run: KubectlRun = subprocess.run,
) -> None:
    """Write the EKS cluster's kubeconfig to *kubeconfig_path* with the AWS CLI.

    :raises click.ClickException: When the AWS CLI can't write it.
    """
    argv = build_eks_kubeconfig_argv(cluster_name, region, kubeconfig_path)
    result = run(argv, check=False, text=True)
    if result.returncode != 0:
        msg = (
            "Could not retrieve kubeconfig from EKS "
            f"({argv[0]} exited {result.returncode})."
        )
        raise click.ClickException(msg)
    if not kubeconfig_path.is_file():
        msg = "AWS CLI did not write a kubeconfig file."
        raise click.ClickException(msg)


def kubeconfig_server(kubeconfig_path: Path) -> str:
    """The API server URL of the kubeconfig's first cluster."""
    config = yaml.safe_load(kubeconfig_path.read_text(encoding="utf-8"))
    return config["clusters"][0]["cluster"]["server"]
