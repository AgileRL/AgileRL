# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""Install Cilium as the EKS CNI with kube-proxy replacement."""

from __future__ import annotations

import subprocess
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import click
from packaging.version import InvalidVersion, Version

from agilerl.byoc.provisioning.kubectl import (
    KubectlRun,
    helm_available,
    helm_release,
    kubeconfig_env,
    kubectl,
)
from agilerl.byoc.provisioning.providers.aws.cilium_agents import (
    Sleep,
    outdated_agents_and_envoys,
    restart_nodes,
)
from agilerl.byoc.provisioning.providers.aws.spec import AwsSpec

CILIUM_CHART_VERSION = "1.20.5"
CILIUM_RELEASE = "cilium"
CILIUM_NAMESPACE = "kube-system"
CILIUM_CHART = "cilium"
CILIUM_REPO = "https://helm.cilium.io/"
OPERATOR_DEPLOYMENT = "deployment/cilium-operator"
ROLLOUT_TIMEOUT = "10m"
# The AWS module's VPC for a cluster with no network_cidr.
UNPLACED_VPC_CIDR = "10.0.0.0/16"
# The smallest range that holds that VPC and the module's job regions for
# such a cluster, 10.64.0.0/10.
UNPLACED_NETWORK_CIDR = "10.0.0.0/9"


def native_routing_cidr(spec: AwsSpec) -> str:
    """Return the range that holds the cluster's VPC and its job regions' VPCs.

    :param spec: The cluster's AWS spec.
    :return: Its ``network_cidr`` when Arena picked one; otherwise the module's
        unplaced VPC, widened to hold the job regions when it has any.
    """
    if spec.network_cidr is not None:
        return spec.network_cidr
    if spec.regions == [spec.region]:
        return UNPLACED_VPC_CIDR
    return UNPLACED_NETWORK_CIDR


def api_server_host(endpoint: str) -> str:
    """Return the hostname Cilium uses to reach the API server."""
    host = urlparse(endpoint).hostname
    if not host:
        msg = f"EKS API endpoint {endpoint!r} has no hostname."
        raise click.ClickException(msg)
    return host


def ensure_cilium(
    kubeconfig_path: Path,
    api_server_host: str,
    routed_cidr: str,
    wait: bool = True,
    run: KubectlRun = subprocess.run,
) -> None:
    """Install or upgrade Cilium with ENI IPAM and kube-proxy replacement.

    :param routed_cidr: The range from :func:`native_routing_cidr`.
    :param wait: Wait until the operator is Ready. The pods cannot schedule
        before node groups exist.
    """
    if not helm_available():
        msg = "helm not found on PATH; install Helm 3 before provisioning Cilium."
        raise click.ClickException(msg)
    env = kubeconfig_env(kubeconfig_path)
    # No helm --wait: Helm 4 waits for every pod of an OnDelete DaemonSet to
    # be updated, which only replace_outdated_agents does.
    _run(build_cilium_install_argv(api_server_host, routed_cidr), env=env, run=run)
    if wait:
        wait_for_operator(env, run)


def cilium_behind(cilium: Mapping[str, Any] | None) -> bool:
    """Whether the operator's report shows Cilium agents for ``upgrade_cilium`` to replace.

    They are behind when an agent runs a tag older than ``CILIUM_CHART_VERSION``
    or one this can't compare, or when the agent or envoy pods run more than
    one DaemonSet revision (a restart run that stopped part way). An operator
    that doesn't report Cilium yet shows nothing behind: once it is upgraded,
    the next ``arena clusters upgrade`` reads its report.

    :param cilium: The cluster health view's ``cilium``, or ``None``.
    """
    if cilium is None:
        return False
    return cilium["mixedRevisions"] or any(
        _older_than_pin(tag) for tag in cilium["agentVersions"]
    )


def _older_than_pin(tag: str) -> bool:
    try:
        return Version(tag) < Version(CILIUM_CHART_VERSION)
    except InvalidVersion:
        # No tag, or one that isn't a release: the Helm release decides, after sign-in.
        return True


def upgrade_cilium(
    kubeconfig_path: Path,
    api_server_host: str,
    routed_cidr: str,
    confirm: Callable[[str], None],
    run: KubectlRun = subprocess.run,
    sleep: Sleep = time.sleep,
) -> None:
    """Upgrade an installed Cilium to ``CILIUM_CHART_VERSION`` and restart its agents.

    A release at or past that version is left as it is, so a run that stopped
    on a node goes on with the agents still out of date. Nothing changes
    without a yes to *confirm*, and a cluster with nothing to do asks nothing.

    :param api_server_host: The EKS API server's hostname.
    :param routed_cidr: The range from :func:`native_routing_cidr`.
    :param confirm: Asks before anything restarts; stops the command on no.
    :param run: Runs helm and kubectl.
    :param sleep: Waits between polls while agents restart.
    :raises click.ClickException: When there is no Cilium release, or a node
        is not clean after its agent restarts.
    """
    env = kubeconfig_env(kubeconfig_path)
    installed, status = cilium_release(env, run)
    behind = status != "deployed" or Version(installed) < Version(CILIUM_CHART_VERSION)
    if behind:
        confirm(
            f"Upgrade Cilium from {installed} to {CILIUM_CHART_VERSION}? Agents will "
            "be restarted one node at a time, verifying each node before proceeding."
        )
        _run(build_cilium_install_argv(api_server_host, routed_cidr), env=env, run=run)
        wait_for_operator(env, run)
    agents, envoys = outdated_agents_and_envoys(env, run)
    nodes = agents.keys() | envoys.keys()
    if nodes and not behind:
        confirm(
            f"Cilium {installed} still has outdated agents on {len(nodes)} nodes. "
            "Restart them one node at a time, verifying each node before proceeding?"
        )
    restart_nodes(agents, envoys, env, run, sleep)


def cilium_release(env: dict[str, str], run: KubectlRun) -> tuple[str, str]:
    """The chart version and status of the cluster's Cilium Helm release.

    :raises click.ClickException: When Helm has no Cilium release.
    """
    release = helm_release(CILIUM_RELEASE, CILIUM_NAMESPACE, env, run)
    if release is None:
        msg = (
            f"Helm release {CILIUM_RELEASE} was not found in namespace "
            f"{CILIUM_NAMESPACE}. Run 'arena clusters create' for this cluster "
            "to install Cilium."
        )
        raise click.ClickException(msg)
    return release["chart"].removeprefix(f"{CILIUM_CHART}-"), release["status"]


def wait_for_operator(env: dict[str, str], run: KubectlRun) -> None:
    """Wait until the Cilium operator Deployment has rolled out."""
    kubectl(
        [
            "rollout",
            "status",
            OPERATOR_DEPLOYMENT,
            "--namespace",
            CILIUM_NAMESPACE,
            f"--timeout={ROLLOUT_TIMEOUT}",
        ],
        env=env,
        run=run,
    )


def build_cilium_install_argv(api_server_host: str, routed_cidr: str) -> list[str]:
    """Return the ``helm upgrade --install`` command for Cilium.

    With masquerading on, Cilium sends a pod's traffic out of the pod's own
    ENI only to the native routing CIDR; everything else leaves by the
    node's primary ENI, which drops packets from a pod address on another
    ENI. The agent answers job VMs in other regions' peered VPCs from its
    pod address, so the native routing CIDR holds those VPCs too, whichever
    ENI has that address.

    The agent and envoy DaemonSets use the OnDelete update strategy, so Helm
    restarts no agent; ``replace_outdated_agents`` replaces them one node at a
    time.

    :param api_server_host: The EKS API server's hostname.
    :param routed_cidr: The range from :func:`native_routing_cidr`.
    :return: The command line.
    """
    return [
        "helm",
        "upgrade",
        "--install",
        CILIUM_RELEASE,
        CILIUM_CHART,
        "--repo",
        CILIUM_REPO,
        "--namespace",
        CILIUM_NAMESPACE,
        "--version",
        CILIUM_CHART_VERSION,
        "--set",
        "kubeProxyReplacement=true",
        "--set",
        f"k8sServiceHost={api_server_host}",
        "--set",
        "k8sServicePort=443",
        "--set",
        "eni.enabled=true",
        "--set",
        "ipam.mode=eni",
        "--set",
        "routingMode=native",
        "--set",
        "enableIPv4Masquerade=true",
        "--set",
        "bpf.masquerade=true",
        "--set",
        f"ipv4NativeRoutingCIDR={routed_cidr}",
        # Agents read their config only at start, so a changed config marks
        # them out of date.
        "--set",
        "rollOutCiliumPods=true",
        "--set",
        "updateStrategy.type=OnDelete",
        "--set",
        "updateStrategy.rollingUpdate=null",
        "--set",
        "envoy.updateStrategy.type=OnDelete",
        "--set",
        "envoy.updateStrategy.rollingUpdate=null",
    ]


def _detail(result: subprocess.CompletedProcess[str]) -> str:
    return result.stderr.strip() or result.stdout.strip()


def _run(
    argv: list[str],
    env: dict[str, str] | None,
    run: KubectlRun,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    result = run(argv, env=env, check=False, capture_output=True, text=True)
    if check and result.returncode != 0:
        detail = _detail(result)
        rendered = " ".join(argv)
        msg = f"{rendered} failed.{f' {detail}' if detail else ''}"
        raise click.ClickException(msg)
    return result
