# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""Install the Arena operator on a Kubernetes cluster, and wait for it to connect.

Arena hands out the install: the operator chart's values and the credential
files (the enrollment token, and a per-job-VM cluster's jobs WireGuard
config). The CLI packs them with the chart through Arena, writes the
credentials as the Secrets the chart reads, and runs Helm. A cluster that
serves inference under a domain in Arena's DNS also gets the in-cluster edge
chart, which the package then carries with its values, and the operator's
values turn the edge on. Secrets go to kubectl on stdin, never on a command
line.
"""

from __future__ import annotations

import base64
import io
import json
import re
import shutil
import subprocess
import tarfile
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import click
import yaml

from agilerl.byoc.kube_target import read_cluster_uid
from agilerl.byoc.provisioning.kubectl import (
    AGENT_NAMESPACE,
    AGENT_RELEASE,
    apply_manifests,
    credential_error_detail,
    helm_release,
    kubeconfig_env,
)
from agilerl.client import ArenaClient, segment
from agilerl.formatting import printable
from agilerl.output import print_text

PACKAGE_DIR = "arena-byoc-install"
VALUES_FILE = "agent-helm-values.yaml"
TOKEN_FILE = "secrets/cluster-token"
JOBS_FILE = "secrets/jobs.conf"
# The in-cluster edge's chart and release, and its values file, as Arena packs
# them.
EDGE_CHART = "arena-edge"
EDGE_VALUES_FILE = "edge-helm-values.yaml"
TOKEN_ID_ANNOTATION = "arena.agilerl.com/cluster-token-id"
# A Kubernetes namespace name (an RFC 1123 label).
DNS_LABEL = re.compile(r"[a-z0-9]([-a-z0-9]{0,61}[a-z0-9])?")
POLL_SECONDS = 10.0
# A new operator can report Degraded while the cluster's provisioner still
# starts; how long the connect wait gives it to turn Connected.
DEGRADED_GRACE_SECONDS = 180.0
INSTALL_TOOLS = ("kubectl", "helm")
# Outlasts Arena's registry login retries on a request that issues an install.
REGISTRY_LOGIN_TIMEOUT_SECONDS = 75.0


def require_install_tools() -> None:
    """Fail before anything changes when kubectl or Helm is missing.

    :raises click.ClickException: Naming the missing tools.
    """
    missing = [tool for tool in INSTALL_TOOLS if shutil.which(tool) is None]
    if missing:
        msg = (
            f"Missing required tools for operator installation: {', '.join(missing)}. "
            "Install them and rerun the command."
        )
        raise click.ClickException(msg)


def cluster_path(cluster_id: str, *rest: str) -> str:
    """The API path of cluster *cluster_id*, or of *rest* under it.

    :param cluster_id: The cluster's id, from user input.
    :param rest: Further path segments, as written.
    :return: The path.
    """
    return "/".join(("clusters", segment(cluster_id), *rest))


def fetch_package(
    client: ArenaClient,
    cluster_id: str,
    install: dict[str, Any],
    out_dir: Path,
    registry_override: str | None,
) -> Path:
    """Pack *install* with the operator chart through Arena and extract it.

    :param client: The Arena client.
    :param cluster_id: The cluster's id.
    :param install: Arena's install view (values and credential files).
    :param out_dir: Where ``arena-byoc-install/`` is written.
    :param registry_override: The mirror registry Arena puts every image of
        the package on, or ``None`` for Arena's registry.
    :return: The package root.
    """
    body = {
        "agentHelmValuesYaml": install["agentHelmValuesYaml"],
        "installSecrets": install["installSecrets"],
    }
    if registry_override is not None:
        body["registryOverride"] = registry_override
    archive = client.send(
        "POST", cluster_path(cluster_id, "install-package"), json=body
    ).content
    return extract_package(archive, out_dir)


def extract_package(archive: bytes, out_dir: Path) -> Path:
    """Extract an install package: plain files and directories under *out_dir* only.

    :param archive: The ``.tar.gz`` Arena sends.
    :param out_dir: The directory to extract into.
    :return: The package root.
    :raises click.ClickException: When an entry is a link, a device or outside
        *out_dir*, or the archive has no chart values.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as tar:
        members = tar.getmembers()
        for member in members:
            path = Path(member.name)
            if (
                not (member.isfile() or member.isdir())
                or path.is_absolute()
                or ".." in path.parts
            ):
                msg = (
                    f"The install package from Arena has an unsafe entry: {member.name}"
                )
                raise click.ClickException(msg)
        # Python before 3.10.12 and 3.11.4 has no extraction filter; the
        # entries were checked above either way.
        safe = {"filter": "data"} if hasattr(tarfile, "data_filter") else {}
        tar.extractall(out_dir, members=members, **safe)
    root = out_dir / PACKAGE_DIR
    if not (root / VALUES_FILE).is_file():
        msg = f"Arena install package is missing {VALUES_FILE}."
        raise click.ClickException(msg)
    for secret in (root / "secrets").glob("*"):
        secret.chmod(0o600)
    return root


def secret_manifest(name: str, key: str, value: bytes) -> dict[str, Any]:
    """An Opaque Secret in the operator's namespace holding *value* under *key*.

    :param name: The Secret's name.
    :param key: The data key.
    :param value: The data.
    :return: The manifest.
    """
    return {
        "apiVersion": "v1",
        "kind": "Secret",
        "metadata": {"name": name, "namespace": AGENT_NAMESPACE},
        "type": "Opaque",
        "data": {key: base64.b64encode(value).decode("ascii")},
    }


def credential_secrets(root: Path, values: dict[str, Any]) -> list[dict[str, Any]]:
    """The Secrets the chart reads the package's credential files from.

    The token Secret's name and key are ``clusterTokenSecret`` in the values,
    the jobs config's name ``wireguard.existingWireguardSecret``.

    :param root: The package root.
    :param values: The chart values.
    :return: Their manifests, in apply order.
    """
    manifests = []
    token = root / TOKEN_FILE
    if token.is_file():
        secret = values["clusterTokenSecret"]
        manifests.append(
            secret_manifest(secret["name"], secret["key"], token.read_bytes().strip())
        )
    jobs = root / JOBS_FILE
    if jobs.is_file():
        name = values["wireguard"]["existingWireguardSecret"]
        manifests.append(secret_manifest(name, "jobs.conf", jobs.read_bytes()))
    return manifests


def run_kubernetes(
    args: list[str], kubeconfig: Path, *, sensitive: bool = False
) -> str:
    """Run kubectl or Helm against *kubeconfig*, failing the command on an error.

    :param args: The command line.
    :param kubeconfig: The kubeconfig.
    :param sensitive: Whether process errors may contain credential values.
    :return: What it printed.
    :raises click.ClickException: When it fails.
    """
    result = subprocess.run(
        args,
        env=kubeconfig_env(kubeconfig),
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        detail = (
            f"{credential_error_detail(result.stderr)}."
            if sensitive
            else f": {result.stderr.strip()}"
        )
        msg = f"{' '.join(args[:3])} failed{detail}"
        raise click.ClickException(msg)
    return result.stdout


@contextmanager
def packaged(
    client: ArenaClient,
    cluster_id: str,
    install: dict[str, Any],
    registry_override: str | None = None,
) -> Iterator[Path]:
    """Pack *install* through Arena into a private temporary directory.

    The package can hold the token, so it never stays on disk.

    :param client: The Arena client.
    :param cluster_id: The cluster's id.
    :param install: Arena's install view.
    :param registry_override: The mirror registry for every image, or ``None``.
    :return: The package root, removed on exit.
    """
    with tempfile.TemporaryDirectory(prefix="arena-install-") as tmp:
        yield fetch_package(client, cluster_id, install, Path(tmp), registry_override)


def install_with(
    client: ArenaClient,
    cluster_id: str,
    install: dict[str, Any],
    kubeconfig: Path,
    registry_override: str | None = None,
) -> None:
    """Pack *install* through Arena and install it.

    :param client: The Arena client.
    :param cluster_id: The cluster's id.
    :param install: Arena's install view.
    :param kubeconfig: The kubeconfig of the Kubernetes cluster.
    :param registry_override: The mirror registry for every image, or ``None``.
    """
    with packaged(client, cluster_id, install, registry_override) as root:
        install_operator(root, kubeconfig)


def edge_namespace(values: dict[str, Any]) -> str | None:
    """The edge's namespace when the operator values turn the edge on.

    :param values: The operator chart values.
    :return: The namespace, or ``None`` when the cluster runs no edge.
    """
    edge = values.get("edge", {})
    return edge["namespace"] if edge.get("enabled") else None


def kubernetes_namespace(namespace: str) -> str:
    """*namespace*, once checked to be a Kubernetes namespace name.

    :param namespace: The name.
    :return: It.
    :raises click.ClickException: When it isn't one.
    """
    if DNS_LABEL.fullmatch(namespace) is None:
        msg = f"Edge namespace {namespace!r} is not a valid Kubernetes namespace name."
        raise click.ClickException(msg)
    return namespace


def install_operator(root: Path, kubeconfig: Path) -> None:
    """Install or upgrade the operator from an extracted package.

    Applies the namespace and the credential Secrets, installs the edge chart
    in the namespace the values name when they turn the edge on, then the
    operator chart. With a token, Helm also records the token's id on the
    operator's pod template, so a new token restarts the operator in the same
    rollout and a fresh install starts one operator pod. Safe to run again.

    :param root: The package root.
    :param kubeconfig: The kubeconfig of the Kubernetes cluster.
    """
    values = yaml.safe_load((root / VALUES_FILE).read_text(encoding="utf-8")) or {}
    env = kubeconfig_env(kubeconfig)
    apply_manifests(
        [
            {
                "apiVersion": "v1",
                "kind": "Namespace",
                "metadata": {"name": AGENT_NAMESPACE},
            },
            *credential_secrets(root, values),
        ],
        env=env,
        run=subprocess.run,
        server_side=True,
    )
    namespace = edge_namespace(values)
    if namespace is not None:
        install_edge(root, namespace, kubeconfig)
    helm = [
        "helm",
        "upgrade",
        "--install",
        AGENT_RELEASE,
        str(root / AGENT_RELEASE),
        "--namespace",
        AGENT_NAMESPACE,
        "--values",
        str(root / VALUES_FILE),
    ]
    token = root / TOKEN_FILE
    if token.is_file():
        token_id = token.read_text(encoding="utf-8").split(".", 1)[0].strip()
        annotation = TOKEN_ID_ANNOTATION.replace(".", "\\.")
        helm += ["--set-string", f"podAnnotations.{annotation}={token_id}"]
    click.echo("Installing the Arena cluster operator.")
    run_kubernetes(helm, kubeconfig, sensitive=True)


def install_edge(root: Path, namespace: str, kubeconfig: Path) -> None:
    """Install or upgrade the edge chart from an extracted package.

    :param root: The package root.
    :param namespace: The edge's namespace, as the operator values name it.
    :param kubeconfig: The kubeconfig of the Kubernetes cluster.
    """
    namespace = kubernetes_namespace(namespace)
    doing = "Upgrading" if edge_deployed(namespace, kubeconfig) else "Installing"
    click.echo(f"{doing} the Arena edge.")
    run_kubernetes(
        [
            "helm",
            "upgrade",
            "--install",
            EDGE_CHART,
            str(root / EDGE_CHART),
            "--namespace",
            namespace,
            "--create-namespace",
            "--values",
            str(root / EDGE_VALUES_FILE),
        ],
        kubeconfig,
    )


def edge_deployed(namespace: str, kubeconfig: Path) -> bool:
    """Whether the edge chart is deployed in *namespace*.

    :param namespace: The edge's namespace.
    :param kubeconfig: The kubeconfig of the Kubernetes cluster.
    :return: ``True`` when Helm shows a deployed ``arena-edge`` release there.
    """
    release = helm_release(
        EDGE_CHART, namespace, kubeconfig_env(kubeconfig), subprocess.run
    )
    return release is not None and release["status"] == "deployed"


def operator_values(kubeconfig: Path) -> dict[str, Any]:
    """The operator release's values, chart defaults included.

    :param kubeconfig: The kubeconfig of the Kubernetes cluster.
    :return: The values.
    """
    values = run_kubernetes(
        [
            "helm",
            "get",
            "values",
            AGENT_RELEASE,
            "--namespace",
            AGENT_NAMESPACE,
            "--all",
            "--output",
            "json",
        ],
        kubeconfig,
    )
    return json.loads(values) or {}


def operator_chart_version(kubeconfig: Path) -> str:
    """The chart version the operator release runs.

    :param kubeconfig: The kubeconfig of the Kubernetes cluster.
    :return: The version.
    :raises click.ClickException: When Helm has no operator release.
    """
    release = helm_release(
        AGENT_RELEASE, AGENT_NAMESPACE, kubeconfig_env(kubeconfig), subprocess.run
    )
    if release is None:
        msg = f"Helm release {AGENT_RELEASE} not found in namespace {AGENT_NAMESPACE}."
        raise click.ClickException(msg)
    return release["chart"].removeprefix(f"{AGENT_RELEASE}-")


def enable_operator_edge(root: Path, edge: dict[str, Any], kubeconfig: Path) -> None:
    """Turn the edge on in an operator release installed without it.

    ``--reuse-values`` keeps every value a cluster admin set on the release,
    such as ``checks.imageRegistries``; only the edge settings change. The
    operator restarts once, and Helm waits up to five minutes for it.

    :param root: The package root, whose chart is the release's chart.
    :param edge: Arena's ``edge`` values: its namespace and, on a cluster with
        an edge pool, the ``pool`` the chart's pool fence keeps for the edge.
    :param kubeconfig: The kubeconfig of the Kubernetes cluster.
    """
    click.echo(
        "Enabling the edge in the operator configuration. The operator will restart once."
    )
    helm = [
        "helm",
        "upgrade",
        AGENT_RELEASE,
        str(root / AGENT_RELEASE),
        "--namespace",
        AGENT_NAMESPACE,
        "--reuse-values",
        "--wait",
        "--timeout",
        "5m",
        "--set",
        "edge.enabled=true",
        "--set-string",
        f"edge.namespace={kubernetes_namespace(edge['namespace'])}",
    ]
    if "pool" in edge:
        helm += ["--set-string", f"edge.pool={edge['pool']}"]
    run_kubernetes(helm, kubeconfig, sensitive=True)


def install_or_upgrade_edge(
    client: ArenaClient, cluster_id: str, kubeconfig: Path
) -> None:
    """Bring a connected cluster's edge up to Arena's install, when Arena serves one.

    Arena's install is read without a new token, so the operator keeps its
    credential, and packed without the credential files, on the mirror the
    operator release names (``image.registryOverride``) when it names one. The
    edge chart is installed, or upgraded when it is there, and the edge is
    turned on in an operator release installed without it.

    :param client: The Arena client.
    :param cluster_id: The cluster's id.
    :param kubeconfig: The kubeconfig of the Kubernetes cluster.
    :raises click.ClickException: When the operator needs the edge turned on
        and runs another chart version than Arena's install.
    """
    stored = operator_values(kubeconfig)
    stored_namespace = edge_namespace(stored)
    mirror = stored.get("image", {}).get("registryOverride") or None
    install = client.request(
        "GET",
        cluster_path(cluster_id, "install"),
        params={"kubeSystemUid": read_cluster_uid(kubeconfig)},
        min_timeout=REGISTRY_LOGIN_TIMEOUT_SECONDS,
    )
    served = yaml.safe_load(install["agentHelmValuesYaml"]) or {}
    namespace = edge_namespace(served)
    if namespace is None:
        click.echo(
            "This cluster does not serve deployments through the Arena edge; "
            "skipping edge installation."
        )
        return
    operator_needs_edge = namespace != stored_namespace
    if operator_needs_edge:
        chart_version = operator_chart_version(kubeconfig)
        if chart_version != install["chartVersion"]:
            msg = (
                f"The installed operator runs chart {chart_version} without edge "
                f"support, while Arena requires chart {install['chartVersion']}. "
                f"Run 'arena clusters reconnect {cluster_id}' to reinstall the "
                "operator with the edge enabled."
            )
            raise click.ClickException(msg)
    with packaged(
        client, cluster_id, {**install, "installSecrets": {}}, mirror
    ) as root:
        install_edge(root, namespace, kubeconfig)
        if operator_needs_edge:
            enable_operator_edge(root, served["edge"], kubeconfig)


def operator_is_live(cluster: dict[str, Any]) -> bool:
    """Whether the cluster is connected and its operator polls Arena.

    :param cluster: Arena's cluster view.
    :return: ``True`` when Connected or Degraded with a live operator.
    """
    connected = cluster["status"] in ("Connected", "Degraded")
    return connected and not cluster["operator"]["offline"]


def storage_notice(cluster: dict[str, Any]) -> str | None:
    """What the cluster means for the organization's storage, when it holds or takes it.

    :param cluster: Arena's cluster view.
    :return: The line to show, or ``None`` when the cluster has no part in the storage.
    """
    state = cluster.get("orgStorageState")
    if state is None:
        return None
    if not cluster["orgStorage"]:
        if state == "pending_cloud":
            return (
                f"Cluster {cluster['name']!r} will become your organization's storage once its "
                "operator connects and its first health report confirms its nodes are on your "
                "marketplace's cloud. Until then, new datasets, runs, and models are stored in "
                "Arena storage."
            )
        return (
            f"Cluster {cluster['name']!r} will become your organization's storage "
            "once its agent connects. Until then, new datasets, runs, and models "
            "are stored in Arena storage."
        )
    holds = f"Cluster {cluster['name']!r} is your organization's storage cluster."
    if state == "configuring":
        return (
            f"{holds} Storage setup is in progress; uploads will be accepted once "
            "its agent connects."
        )
    if state == "offline":
        return (
            f"{holds} The cluster is offline; uploads are rejected until it reconnects."
        )
    return f"{holds} New datasets, runs, and models are stored in its bucket."


def echo_storage_notice(cluster: dict[str, Any]) -> None:
    """Print :func:`storage_notice` for the cluster, if it has one.

    :param cluster: Arena's cluster view.
    """
    notice = storage_notice(cluster)
    if notice is not None:
        click.echo(notice)


def token_traded(cluster: dict[str, Any], token_id: str) -> bool:
    """Whether the operator has traded enrollment token *token_id* for its credential.

    :param cluster: Arena's cluster view, which lists its live tokens.
    :param token_id: The enrollment token's id.
    :return: ``True`` once the token is superseded or not live.
    """
    return all(
        token["id"] != token_id or token.get("supersededBy")
        for token in cluster["tokens"]
    )


def wait_until_connected(
    client: ArenaClient, cluster_id: str, timeout: float, token_id: str | None = None
) -> dict[str, Any]:
    """Read the cluster every few seconds until its operator connects.

    A live operator that reports Degraded gets :data:`DEGRADED_GRACE_SECONDS`
    (within *timeout*) to turn Connected before the wait returns it.

    :param client: The Arena client.
    :param cluster_id: The cluster's id.
    :param timeout: Seconds to wait.
    :param token_id: A new enrollment token the operator must trade first, so
        a heartbeat from the operator it replaces doesn't count.
    :return: Arena's cluster view.
    :raises click.ClickException: When it is disabled, being removed or on an
        unsupported Kubernetes release, or the time runs out.
    """
    click.echo("Waiting for the cluster to connect to Arena.")
    deadline = time.monotonic() + timeout
    degraded_since: float | None = None
    while True:
        cluster = client.request("GET", cluster_path(cluster_id))
        status = cluster["status"]
        traded = token_id is None or token_traded(cluster, token_id)
        now = time.monotonic()
        if traded and operator_is_live(cluster):
            if status == "Connected":
                return cluster
            if degraded_since is None:
                degraded_since = now
            if now - degraded_since >= DEGRADED_GRACE_SECONDS or now >= deadline:
                return cluster
        else:
            degraded_since = None
        if status in ("Disabled", "Deregistering"):
            msg = f"The cluster is {status} in Arena and cannot connect."
            raise click.ClickException(msg)
        if status == "Unsupported":
            msg = f"Arena refused the cluster: {cluster['lastError']}"
            raise click.ClickException(printable(msg))
        if now >= deadline:
            msg = (
                f"The cluster did not connect within {timeout:.0f}s. Verify that the "
                f"operator pod is running (kubectl get pods --namespace {AGENT_NAMESPACE}) "
                f"and can reach Arena over HTTPS. Last error: {cluster.get('lastError') or 'none'}."
            )
            raise click.ClickException(printable(msg))
        time.sleep(POLL_SECONDS)


def offer_suggested_classes(
    client: ArenaClient, cluster_id: str, yes: bool, interactive: bool
) -> None:
    """Offer the resource classes Arena suggests from the operator's node report.

    Creates them with ``yes``, asks at a terminal, and otherwise only lists them.

    :param client: The Arena client.
    :param cluster_id: The cluster's id.
    :param yes: Create without asking.
    :param interactive: A person is at a terminal to ask.
    """
    path = cluster_path(cluster_id, "resource-classes")
    found = client.request("GET", f"{path}/suggested")
    suggestions = found["suggestions"]
    if not suggestions:
        click.echo(
            "No resource classes suggested yet because the operator has not reported "
            f"cluster nodes. Run 'arena clusters classes suggested {cluster_id}' later."
        )
        return
    click.echo("Suggested resource classes:")
    for suggestion in suggestions:
        print_text(f"  {suggestion['name']}: {suggestion.get('description') or ''}")
    if not yes and not (
        interactive and click.confirm("Create these classes?", default=True)
    ):
        click.echo("No resource classes created.")
        return
    for suggestion in suggestions:
        # The create body rejects unknown fields; `shape` is view-only.
        body = {key: value for key, value in suggestion.items() if key != "shape"}
        client.request("POST", path, json=body)
    click.echo(f"Created {len(suggestions)} resource classes.")


def upgrade_step(view: dict, rbac_applied: bool) -> str:
    """What ``arena clusters upgrade`` does next with an operator-upgrade view.

    :param view: ``GET clusters/{id}/operator-upgrade``'s reply.
    :param rbac_applied: Whether ``--rbac-applied`` was passed.
    :return: ``current``, ``rbac`` or ``upgrade``.
    """
    if not view["upgradeAvailable"]:
        return "current"
    if view["needsClusterAdmin"] and not rbac_applied:
        return "rbac"
    return "upgrade"
