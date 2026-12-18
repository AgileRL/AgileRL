# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""Run kubectl against a provisioned cluster."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

import click
import yaml

KubectlRun = Callable[..., subprocess.CompletedProcess[str]]
# Where the operator chart installs, as Arena's install values name it.
AGENT_NAMESPACE = "arena"
AGENT_RELEASE = "arena-byoc-agent"
# The server-side apply field manager. A named manager also takes over a
# Secret an older CLI applied client-side and drops its last-applied
# annotation, which held a copy of the data.
FIELD_MANAGER = "arena-cli"
KUBERNETES_ERROR_STATUS = re.compile(
    r"^Error from server \((Forbidden|Unauthorized|Invalid|Conflict|NotFound|"
    r"AlreadyExists|BadRequest|UnprocessableEntity|InternalError|ServiceUnavailable)\)",
    re.MULTILINE,
)


def helm_available() -> bool:
    """Whether ``helm`` is on PATH.

    :return: ``True`` when it is.
    """
    return shutil.which("helm") is not None


def require_kubectl() -> None:
    """Fail early when kubectl is missing."""
    if not shutil.which("kubectl"):
        msg = "kubectl not found on PATH; install it and run the command again."
        raise click.ClickException(msg)


def kubeconfig_env(kubeconfig_path: Path) -> dict[str, str]:
    """Return the process environment pointed at *kubeconfig_path*."""
    env = os.environ.copy()
    env["KUBECONFIG"] = str(kubeconfig_path.expanduser().resolve())
    return env


def credential_error_detail(stderr: str) -> str:
    """Summarize a credential command's failure without echoing its response."""
    if status := KUBERNETES_ERROR_STATUS.search(stderr):
        return f" ({status[1]})"
    message = stderr.lower()
    if "you must be logged in to the server" in message:
        return " (authentication required)"
    if "connection refused" in message or "was refused" in message:
        return " (connection refused)"
    if "deadline exceeded" in message or "timed out waiting" in message:
        return " (timed out)"
    return ""


def apply_manifests(
    manifests: list[dict[str, Any]],
    env: dict[str, str],
    run: KubectlRun,
    server_side: bool = False,
) -> None:
    """Apply manifests in order from stdin, server-side when *server_side*.

    Apply Secrets server-side: a client-side apply copies the whole manifest,
    data included, into the ``kubectl.kubernetes.io/last-applied-configuration``
    annotation, which ``kubectl describe`` shows.
    """
    flags = (
        ["--server-side", "--force-conflicts", f"--field-manager={FIELD_MANAGER}"]
        if server_side
        else []
    )
    apply = run(
        ["kubectl", "apply", *flags, "-f", "-"],
        input=yaml.safe_dump_all(manifests, sort_keys=False),
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )
    if apply.returncode != 0:
        if any(manifest.get("kind") == "Secret" for manifest in manifests):
            reason = credential_error_detail(apply.stderr)
            msg = f"Could not apply Kubernetes credential manifests{reason}."
            raise click.ClickException(msg)
        msg = f"Could not apply Kubernetes manifests: {apply.stderr.strip()}"
        raise click.ClickException(msg)


def kubectl(
    args: list[str], env: dict[str, str], run: KubectlRun, check: bool = True
) -> subprocess.CompletedProcess[str]:
    """Run ``kubectl`` with *args*, raising on failure when *check*."""
    result = run(
        ["kubectl", *args], env=env, check=False, capture_output=True, text=True
    )
    if check and result.returncode != 0:
        detail = (result.stderr or result.stdout).strip()
        msg = f"kubectl {' '.join(args)} failed.{f' {detail}' if detail else ''}"
        raise click.ClickException(msg)
    return result


def helm_release(
    name: str, namespace: str, env: dict[str, str], run: KubectlRun
) -> dict[str, Any] | None:
    """Release *name* in *namespace* as ``helm list`` shows it, whatever its status.

    :param name: The release name.
    :param namespace: Its namespace.
    :param env: The environment Helm runs in, with the cluster's kubeconfig.
    :param run: Runs Helm.
    :return: Helm's row for it (``chart``, ``status`` and the rest), or ``None``.
    :raises click.ClickException: When Helm fails.
    """
    result = run(
        [
            "helm",
            "list",
            "--namespace",
            namespace,
            # Every status: Helm 4's list has no --all, and Helm 3's lists
            # only deployed and failed releases without one.
            "--deployed",
            "--failed",
            "--pending",
            "--superseded",
            "--uninstalled",
            "--uninstalling",
            "--filter",
            f"^{name}$",
            "--output",
            "json",
        ],
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        msg = f"helm list failed: {result.stderr.strip()}"
        raise click.ClickException(msg)
    return next(iter(json.loads(result.stdout)), None)


def ensure_namespace(namespace: str, env: dict[str, str], run: KubectlRun) -> None:
    """Create a namespace if it does not exist."""
    manifest = {
        "apiVersion": "v1",
        "kind": "Namespace",
        "metadata": {"name": namespace},
    }
    apply_manifests([manifest], env=env, run=run)
