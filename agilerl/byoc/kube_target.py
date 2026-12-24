# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""Pick the Kubernetes cluster a BYOC command acts on, and read its identity."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

import click
import yaml

from agilerl.byoc.provisioning.kubectl import kubeconfig_env, require_kubectl

ClickDecorated = TypeVar("ClickDecorated", bound=Callable[..., Any] | click.Command)


class NoKubeContextError(click.ClickException):
    """No kubeconfig names a context for the command to use."""


@dataclass(frozen=True)
class KubeTarget:
    """One Kubernetes context, pinned in a kubeconfig of its own."""

    kubeconfig: Path
    context: str
    server: str
    cluster_uid: str

    def describe(self) -> str:
        """Return the context, API server and cluster UID as one phrase."""
        return (
            f"context {self.context!r} (API server {self.server}, "
            f"cluster UID {self.cluster_uid})"
        )


def _kubectl(args: list[str], env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["kubectl", *args],
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )


def _pinned_kubeconfig(source: Path | None, context: str | None) -> dict[str, Any]:
    """Return a self-contained kubeconfig that holds only the chosen context."""
    env = kubeconfig_env(source) if source is not None else os.environ.copy()
    args = ["config", "view", "--minify", "--flatten", "--output", "yaml"]
    if context is not None:
        args += ["--context", context]
    result = _kubectl(args, env)
    if result.returncode != 0:
        where = str(source) if source is not None else "KUBECONFIG or ~/.kube/config"
        msg = (
            f"Could not load a Kubernetes context from {where}: {result.stderr.strip()} "
            "Specify --kubeconfig and --context."
        )
        raise NoKubeContextError(msg)
    return yaml.safe_load(result.stdout)


def _confirm_implicit_context(context: str, server: str) -> None:
    """Ask before using the current context when no flag chose the cluster."""
    if not sys.stdin.isatty():
        msg = (
            f"Neither --context nor --kubeconfig was specified. Pass --context "
            f"{context} to use the current context (API server {server}), or "
            "specify a different context."
        )
        raise click.ClickException(msg)
    click.confirm(
        f"Use the current Kubernetes context {context!r} (API server {server})?",
        default=False,
        abort=True,
    )


def read_cluster_uid(kubeconfig: Path) -> str:
    """The UID of the ``kube-system`` namespace, which names the Kubernetes cluster.

    :param kubeconfig: A kubeconfig whose current context is the cluster.
    :return: The UID.
    :raises click.ClickException: When kubectl can't read it.
    """
    result = _kubectl(
        ["get", "namespace", "kube-system", "--output", "jsonpath={.metadata.uid}"],
        kubeconfig_env(kubeconfig),
    )
    uid = result.stdout.strip()
    if result.returncode != 0 or not uid:
        msg = f"Could not read the kube-system namespace UID: {result.stderr.strip()}"
        raise click.ClickException(msg)
    return uid


@contextmanager
def kube_target(kubeconfig: Path | None, context: str | None) -> Iterator[KubeTarget]:
    """Resolve the Kubernetes context a command acts on and read its identity.

    The context comes from ``--context`` or, failing that, the current context
    of ``--kubeconfig`` or of kubectl's own default. That last one is used only
    after the user confirms it.

    :param kubeconfig: ``--kubeconfig``, or ``None``.
    :param context: ``--context``, or ``None``.
    :return: The target, whose kubeconfig exists until the block exits.
    """
    require_kubectl()
    source = kubeconfig.expanduser().resolve() if kubeconfig is not None else None
    config = _pinned_kubeconfig(source, context)
    resolved_context = str(config["current-context"])
    server = str(config["clusters"][0]["cluster"]["server"])
    if source is None and context is None:
        _confirm_implicit_context(resolved_context, server)
    with tempfile.TemporaryDirectory(prefix="arena-kube-") as tmp:
        pinned = Path(tmp) / "kubeconfig"
        descriptor = os.open(pinned, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            yaml.safe_dump(config, handle, sort_keys=False)
        target = KubeTarget(
            kubeconfig=pinned,
            context=resolved_context,
            server=server,
            cluster_uid=read_cluster_uid(pinned),
        )
        click.echo(f"Using Kubernetes {target.describe()}.", err=True)
        yield target


def kube_target_options(command: ClickDecorated) -> ClickDecorated:
    """Add ``--kubeconfig`` and ``--context`` to a command that talks to Kubernetes."""
    command = click.option(
        "--context",
        "kube_context",
        default=None,
        help=(
            "Kubernetes context to use. If neither --context nor --kubeconfig is "
            "specified, prompts to confirm the current context."
        ),
    )(command)
    return click.option(
        "--kubeconfig",
        type=click.Path(exists=True, dir_okay=False, path_type=Path),
        default=None,
        help="Path to the cluster's kubeconfig file (default: kubectl's default kubeconfig).",
    )(command)
