# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""The operator install: the Secrets the chart reads, Helm, and the package Arena sends."""

from __future__ import annotations

import base64
import io
import json
import subprocess
import tarfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import click
import pytest
import yaml

from agilerl.byoc import operator
from agilerl.byoc.operator import (
    credential_secrets,
    extract_package,
    install_operator,
    install_or_upgrade_edge,
    kubernetes_namespace,
    operator_is_live,
    wait_until_connected,
)
from agilerl.byoc.provisioning import storage
from agilerl.client import ArenaClient

VALUES = {
    "clusterTokenSecret": {"name": "my-token", "key": "token"},
    "wireguard": {"existingWireguardSecret": "my-wireguard"},
}
EDGE_ON = {**VALUES, "edge": {"enabled": True, "namespace": "edge-ns"}}
# An operator release installed without the edge, as `helm get values --all`
# shows it with the chart's defaults.
EDGE_OFF = {**VALUES, "edge": {"enabled": False, "namespace": "arena-edge"}}


def package_root(tmp_path: Path, files: dict[str, str]) -> Path:
    root = tmp_path / "arena-byoc-install"
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return root


def tarball(members: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


def decoded(manifest: dict[str, Any]) -> dict[str, str]:
    return {
        key: base64.b64decode(value).decode() for key, value in manifest["data"].items()
    }


def test_the_credentials_go_to_the_secrets_the_values_name(tmp_path: Path) -> None:
    root = package_root(
        tmp_path,
        {"secrets/cluster-token": "tok.secret\n", "secrets/jobs.conf": "[Interface]\n"},
    )

    token, jobs = credential_secrets(root, VALUES)

    assert token["metadata"] == {"name": "my-token", "namespace": "arena"}
    assert decoded(token) == {"token": "tok.secret"}
    assert jobs["metadata"]["name"] == "my-wireguard"
    assert decoded(jobs) == {"jobs.conf": "[Interface]\n"}


@pytest.mark.parametrize("with_token", [True, False])
def test_install_applies_the_secrets_on_stdin_and_helm_records_the_token_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, with_token: bool
) -> None:
    files = {"agent-helm-values.yaml": yaml.safe_dump(VALUES)}
    if with_token:
        files["secrets/cluster-token"] = "tok-id.secret"
    root = package_root(tmp_path, files)
    ran: list[dict[str, Any]] = []

    def fake_run(args: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        ran.append({"args": args, "input": kwargs.get("input")})
        return subprocess.CompletedProcess(args, 0, "", "")

    monkeypatch.setattr(operator.subprocess, "run", fake_run)

    install_operator(root, tmp_path / "kubeconfig")

    # Server-side with a named manager: no last-applied annotation copies the
    # token, and one an older CLI left is dropped.
    assert ran[0]["args"] == [
        "kubectl",
        "apply",
        "--server-side",
        "--force-conflicts",
        "--field-manager=arena-cli",
        "-f",
        "-",
    ]
    applied = list(yaml.safe_load_all(ran[0]["input"]))
    assert [m["kind"] for m in applied] == ["Namespace"] + ["Secret"] * with_token
    assert all("secret" not in " ".join(run["args"]) for run in ran)
    helm = ran[1]["args"]
    assert helm[:4] == ["helm", "upgrade", "--install", "arena-byoc-agent"]
    # The token id rides on the chart's pod template, so a fresh install
    # starts one operator pod and a new token restarts it in the same rollout.
    token_id = [
        "--set-string",
        r"podAnnotations.arena\.agilerl\.com/cluster-token-id=tok-id",
    ]
    assert (helm[-2:] == token_id) is with_token
    assert len(ran) == 2


def test_a_package_with_the_edge_installs_it_before_the_operator(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = package_root(
        tmp_path,
        {
            "agent-helm-values.yaml": yaml.safe_dump(EDGE_ON),
            "edge-helm-values.yaml": "access: {}\n",
        },
    )
    helm = Helm(EDGE_ON, edge_listed=False)
    monkeypatch.setattr(operator.subprocess, "run", helm.run)

    install_operator(root, tmp_path / "kubeconfig")

    upgrades = [args for args in helm.ran if args[:2] == ["helm", "upgrade"]]
    edge, agent = upgrades
    assert edge == [
        "helm",
        "upgrade",
        "--install",
        "arena-edge",
        str(root / "arena-edge"),
        "--namespace",
        "edge-ns",
        "--create-namespace",
        "--values",
        str(root / "edge-helm-values.yaml"),
    ]
    assert agent[:4] == ["helm", "upgrade", "--install", "arena-byoc-agent"]


class InstallArena:
    """Arena serving a cluster's install view and packing it, recording both."""

    def __init__(self, values: dict[str, Any]) -> None:
        self.install = {
            "chartVersion": "1.2.3",
            "agentHelmValuesYaml": yaml.safe_dump(values),
            "installSecrets": {"secrets/jobs.conf": "[Interface]"},
        }
        self.reads: list[tuple[str, dict[str, str]]] = []
        self.packed: list[dict[str, Any]] = []

    def request(
        self, _method: str, path: str, params: dict[str, str], min_timeout: float
    ) -> dict[str, Any]:
        self.reads.append((path, params))
        return self.install

    def send(self, _method: str, _path: str, json: dict[str, Any]) -> Any:
        self.packed.append(json)
        archive = tarball(
            {
                "arena-byoc-install/agent-helm-values.yaml": json[
                    "agentHelmValuesYaml"
                ].encode(),
                "arena-byoc-install/edge-helm-values.yaml": b"access: {}\n",
            }
        )
        return type("Response", (), {"content": archive})()


@dataclass
class Helm:
    """Helm on a cluster: the operator release and whether the edge is deployed."""

    operator_values: dict[str, Any]
    edge_listed: bool
    operator_chart: str = "arena-byoc-agent-1.2.3"
    ran: list[list[str]] = field(default_factory=list)

    def run(self, args: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        self.ran.append(args)
        out = ""
        listing = args[:2] == ["helm", "list"]
        if listing and "--all" in args:
            # Helm 4's list has no --all.
            return subprocess.CompletedProcess(
                args, 1, "", "Error: unknown flag: --all"
            )
        if listing and "^arena-byoc-agent$" in args:
            out = json.dumps([{"chart": self.operator_chart, "status": "deployed"}])
        elif listing and "^arena-edge$" in args:
            edge = [{"chart": "arena-edge-0.2.0", "status": "deployed"}]
            out = json.dumps(edge if self.edge_listed else [])
        elif args[:3] == ["helm", "get", "values"] and "--all" in args:
            out = json.dumps(self.operator_values)
        return subprocess.CompletedProcess(args, 0, out, "")

    def changes(self) -> list[list[str]]:
        """The upgrades Helm ran, with each package path cut to its file name."""
        return [
            [Path(arg).name if "arena-install-" in arg else arg for arg in args]
            for args in self.ran
            if args[:2] == ["helm", "upgrade"]
        ]


READ_INSTALL = [("clusters/c1/install", {"kubeSystemUid": "uid-1"})]
EDGE = [
    "helm",
    "upgrade",
    "--install",
    "arena-edge",
    "arena-edge",
    "--namespace",
    "edge-ns",
    "--create-namespace",
    "--values",
    "edge-helm-values.yaml",
]
OPERATOR = [
    "helm",
    "upgrade",
    "arena-byoc-agent",
    "arena-byoc-agent",
    "--namespace",
    "arena",
    "--reuse-values",
    "--wait",
    "--timeout",
    "5m",
    "--set",
    "edge.enabled=true",
    "--set-string",
    "edge.namespace=edge-ns",
]
EDGE_POOL_ON = {
    **VALUES,
    "edge": {"enabled": True, "namespace": "edge-ns", "pool": "edge"},
}
OPERATOR_WITH_POOL = [*OPERATOR, "--set-string", "edge.pool=edge"]


@pytest.mark.parametrize(
    ("served", "stored", "listed", "changes", "said"),
    [
        (EDGE_ON, EDGE_ON, False, [EDGE], "Installing the Arena edge."),
        (EDGE_ON, EDGE_ON, True, [EDGE], "Upgrading the Arena edge."),
        (EDGE_ON, EDGE_OFF, False, [EDGE, OPERATOR], "will restart once"),
        (EDGE_ON, EDGE_OFF, True, [EDGE, OPERATOR], "Upgrading the Arena edge."),
        (
            EDGE_POOL_ON,
            EDGE_OFF,
            True,
            [EDGE, OPERATOR_WITH_POOL],
            "will restart once",
        ),
        (VALUES, EDGE_OFF, False, [], "skipping edge installation"),
    ],
    ids=[
        "chart-missing",
        "chart-there-is-upgraded",
        "operator-without-edge",
        "chart-there-operator-without-edge",
        "operator-without-edge-gets-the-edge-pool",
        "no-edge-served",
    ],
)
def test_a_connected_cluster_gets_the_edge_arena_serves_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    served: dict[str, Any],
    stored: dict[str, Any],
    listed: bool,
    changes: list[list[str]],
    said: str,
) -> None:
    arena = InstallArena(served)
    helm = Helm(stored, listed)
    monkeypatch.setattr(operator.subprocess, "run", helm.run)
    monkeypatch.setattr(operator, "read_cluster_uid", lambda _kubeconfig: "uid-1")

    install_or_upgrade_edge(cast("ArenaClient", arena), "c1", tmp_path / "kubeconfig")

    assert arena.reads == READ_INSTALL
    assert helm.changes() == changes
    assert all(args[0] == "helm" for args in helm.ran), "no Secret is applied"
    assert [body["installSecrets"] for body in arena.packed] == (
        [{}] if changes else []
    )
    assert said in capsys.readouterr().out


def test_the_edge_of_a_mirrored_cluster_is_packed_on_the_operators_mirror(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    arena = InstallArena(EDGE_ON)
    stored = {**EDGE_ON, "image": {"registryOverride": "registry.internal/arena"}}
    helm = Helm(stored, True)
    monkeypatch.setattr(operator.subprocess, "run", helm.run)
    monkeypatch.setattr(operator, "read_cluster_uid", lambda _kubeconfig: "uid-1")

    install_or_upgrade_edge(cast("ArenaClient", arena), "c1", tmp_path / "kubeconfig")

    assert [body.get("registryOverride") for body in arena.packed] == [
        "registry.internal/arena"
    ]
    assert helm.changes() == [EDGE]


def test_an_operator_without_the_edge_on_another_chart_is_left_for_reconnect(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    arena = InstallArena(EDGE_ON)
    helm = Helm(EDGE_OFF, False, operator_chart="arena-byoc-agent-1.0.0")
    monkeypatch.setattr(operator.subprocess, "run", helm.run)
    monkeypatch.setattr(operator, "read_cluster_uid", lambda _kubeconfig: "uid-1")

    with pytest.raises(click.ClickException, match="arena clusters reconnect c1"):
        install_or_upgrade_edge(
            cast("ArenaClient", arena), "c1", tmp_path / "kubeconfig"
        )

    assert helm.changes() == []


def test_a_failed_helm_install_reports_the_reason_without_the_credentials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = package_root(tmp_path, {"agent-helm-values.yaml": "{}"})
    password = "synthetic-registry-password"

    def fake_run(args: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        if args[0] == "helm":
            stderr = (
                f"Kubernetes API connection refused while installing with {password}"
            )
            return subprocess.CompletedProcess(args, 1, "", stderr)
        return subprocess.CompletedProcess(args, 0, "", "")

    monkeypatch.setattr(operator.subprocess, "run", fake_run)

    with pytest.raises(click.ClickException) as error:
        install_operator(root, tmp_path / "kubeconfig")

    assert (
        error.value.format_message()
        == "helm upgrade --install failed (connection refused)."
    )
    captured = capsys.readouterr()
    assert password not in captured.out
    assert password not in captured.err


def test_extracting_keeps_the_package_inside_the_directory(tmp_path: Path) -> None:
    archive = tarball(
        {
            "arena-byoc-install/agent-helm-values.yaml": b"{}",
            "arena-byoc-install/secrets/cluster-token": b"tok.secret",
        }
    )

    root = extract_package(archive, tmp_path / "out")

    assert (root / "agent-helm-values.yaml").read_text() == "{}"
    assert (root / "secrets/cluster-token").stat().st_mode & 0o077 == 0


@pytest.mark.parametrize("name", ["../escape.txt", "/tmp/escape.txt"])
def test_a_member_outside_the_directory_is_refused(tmp_path: Path, name: str) -> None:
    with pytest.raises(click.ClickException, match="unsafe entry"):
        extract_package(tarball({name: b"x"}), tmp_path / "out")
    assert not (tmp_path / "escape.txt").exists()


def test_a_link_in_the_package_is_refused(tmp_path: Path) -> None:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        link = tarfile.TarInfo("arena-byoc-install/agent-helm-values.yaml")
        link.type = tarfile.SYMTYPE
        link.linkname = "/etc/passwd"
        tar.addfile(link)

    with pytest.raises(click.ClickException, match="unsafe entry"):
        extract_package(buffer.getvalue(), tmp_path / "out")


def test_a_package_without_values_is_refused(tmp_path: Path) -> None:
    with pytest.raises(click.ClickException, match=r"agent-helm-values\.yaml"):
        extract_package(tarball({"arena-byoc-install/README.md": b""}), tmp_path)


@pytest.mark.parametrize(
    ("status", "offline", "live"),
    [
        ("Connected", False, True),
        ("Degraded", False, True),
        ("Connected", True, False),
        ("Pending", False, False),
        ("Disabled", False, False),
    ],
)
def test_an_operator_is_live_only_when_connected_and_polling(
    status: str, offline: bool, live: bool
) -> None:
    cluster = {"status": status, "operator": {"offline": offline}}

    assert operator_is_live(cluster) is live


class Statuses:
    """Arena answering each cluster read with the next status, the last one from then on."""

    def __init__(self, *statuses: str) -> None:
        self.statuses = list(statuses)
        self.reads = 0

    def request(self, _method: str, _path: str) -> dict[str, Any]:
        status = self.statuses[min(self.reads, len(self.statuses) - 1)]
        self.reads += 1
        return {"status": status, "operator": {"offline": False}}


def test_a_new_operator_that_reports_degraded_then_connects_is_waited_for(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(operator, "POLL_SECONDS", 0)
    arena = Statuses("Pending", "Degraded", "Degraded", "Connected")

    cluster = wait_until_connected(cast("ArenaClient", arena), "c1", timeout=60)

    assert cluster["status"] == "Connected"
    assert arena.reads == 4


def test_an_operator_still_degraded_after_the_grace_is_returned_degraded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(operator, "POLL_SECONDS", 0)
    monkeypatch.setattr(operator, "DEGRADED_GRACE_SECONDS", 0)
    arena = Statuses("Degraded", "Connected")

    cluster = wait_until_connected(cast("ArenaClient", arena), "c1", timeout=60)

    assert cluster["status"] == "Degraded"
    assert arena.reads == 1


def test_the_storage_secret_is_applied_server_side(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(storage, "require_kubectl", lambda: None)
    ran: list[list[str]] = []

    def fake_run(args: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        ran.append(args)
        return subprocess.CompletedProcess(args, 0, "", "")

    storage.ensure_storage_secret(
        tmp_path / "kubeconfig",
        "arena-storage",
        "id",
        "key",
        "https://s3",
        run=fake_run,
    )

    assert ran[-1][:5] == [
        "kubectl",
        "apply",
        "--server-side",
        "--force-conflicts",
        "--field-manager=arena-cli",
    ], "no last-applied annotation holds the key"


@pytest.mark.parametrize("namespace", ["Edge", "edge,x=1", "-edge", "a" * 64])
def test_an_edge_namespace_that_is_not_a_kubernetes_name_is_refused(
    namespace: str,
) -> None:
    with pytest.raises(click.ClickException, match="not a valid Kubernetes namespace"):
        kubernetes_namespace(namespace)
