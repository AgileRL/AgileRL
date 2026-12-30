# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""``arena clusters`` against a fake Arena: each command calls its V2 route.

Arena is an ``httpx.MockTransport``; Kubernetes is a fixed target, and the
operator install is recorded instead of run.
"""

from __future__ import annotations

import io
import json
import os
import re
import runpy
import shlex
import subprocess
import sys
import tarfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager, redirect_stdout
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import click
import httpx
import pytest
import yaml
from click.testing import CliRunner, Result
from httpx import Client

from agilerl import cli_cluster
from agilerl.byoc import cloud
from agilerl.byoc.kube_target import KubeTarget
from agilerl.byoc.operator import REGISTRY_LOGIN_TIMEOUT_SECONDS
from agilerl.byoc.preflight import CheckStatus, PreflightCheck
from agilerl.byoc.provisioning import provisioner
from agilerl.byoc.provisioning.defaults import CLUSTER_DEFAULTS
from agilerl.byoc.provisioning.kubectl import apply_manifests
from agilerl.byoc.provisioning.module_catalog import (
    ModulePin,
    read_module_pin,
    write_module_pin,
)
from agilerl.byoc.provisioning.providers.aws import provider as aws_provider
from agilerl.byoc.provisioning.providers.aws.cilium import (
    CILIUM_CHART_VERSION,
    upgrade_cilium,
)
from agilerl.byoc.provisioning.providers.base import refuse_destroy_while_job_vms
from agilerl.byoc.provisioning.providers.gcp import gcloud
from agilerl.byoc.provisioning.providers.gcp.provider import GcpProvider
from agilerl.byoc.provisioning.providers.nebius.provider import NebiusProvider
from agilerl.byoc.provisioning.provisioner import ClusterProvisioner
from agilerl.byoc.provisioning.spec import ClusterSpec
from agilerl.byoc.provisioning.terraform import ClusterOutputs, TerraformRunner
from agilerl.cli import main
from agilerl.client import ArenaClient
from agilerl.exceptions import ArenaAPIError, ArenaConflictError
from tests.arena_views import AGENT, DATASET, DATASET_VIEW, ESCAPED, RAW

from .azure_cli import NAMESPACES, ROLE, SUB, TENANT, Subscription
from .azure_world import (
    DATA as AZ_DATA,
)
from .azure_world import (
    HOME,
    KEPT,
    WEST,
    AzureWorld,
)
from .azure_world import (
    KEY as AZ_KEY,
)
from .azure_world import (
    STATE as AZ_STATE,
)
from .azure_world import (
    job as azure_job,
)
from .azure_world import (
    outputs as azure_outputs,
)
from .nebius_world import World
from .test_aws_cilium_agents import NEW, OLD
from .test_aws_cilium_upgrade import FakeHelmCluster
from .test_module_catalog import MOST_REGIONS, catalogue
from .test_provisioned_cluster_spec import AWS_SPEC, AZURE_SPEC, GCP_SPEC, NEBIUS_SPEC
from .test_state_recovery import (
    SECRET_SENTINEL,
    FakeTerraform,
    assert_push_failure_message,
    assert_saved_notice,
    assert_state_change_failure_message,
    assert_state_push_args,
    cloud_spec,
    make_state,
    write_errored_state,
)

CLUSTER = "01JF8Z5R2M3N4P5Q6R7S8T9V0W"
UID = "6f1c2d3e-0000-4000-8000-000000000001"
VALUES = "cluster:\n  controlPlane: v2\nclusterTokenSecret:\n  name: cluster-token\n  key: cluster-token\n"
INSTALL = {
    "chartVersion": "1.2.3",
    "agentHelmValuesYaml": VALUES,
    "installSecrets": {},
    "agentHelmInstallCommand": "not run by the CLI",
}
CLUSTER_VIEW = {
    "id": CLUSTER,
    "slug": "acme-gpu",
    "name": "acme-gpu",
    "status": "Connected",
    "role": "both",
    "provider": None,
    "storage": {
        "endpoint": "https://s3.test",
        "bucket": "acme-data",
        "prefix": None,
        "secretName": "storage",
    },
    "orgStorage": False,
    "lastError": None,
    "sandboxRegistry": None,
    "operator": {"version": "1.0.0", "targetVersion": "1.0.0", "offline": False},
    "tokens": [{"id": "tok-1"}, {"id": "tok-2"}],
}
CLASS_VIEW = {
    "id": "cls-1",
    "slug": "h100x8",
    "name": "h100x8",
    "enabled": True,
    "machine": {
        "numCpus": 128,
        "memoryBytes": 1,
        "numGpus": 8,
        "gpuType": "nvidia-h100-80gb",
    },
    "numNodes": 2,
    "nodeSelector": {},
}


def registered(provider: str | None = None) -> dict[str, Any]:
    """Arena's ``RegisteredClusterView``: ``provision`` only for a cluster Arena creates."""
    provision = (
        {"provider": provider, "command": f"arena clusters create {CLUSTER}"}
        if provider
        else None
    )
    return {
        "cluster": CLUSTER_VIEW,
        "enrollmentToken": {
            "id": "tok-1",
            "kind": "enrollment",
            "token": "tok-1.secret",
            "expiresAt": "2026-12-16T10:00:00Z",
        },
        "install": INSTALL,
        "provision": provision,
    }


def package(secrets: dict[str, str]) -> bytes:
    """An install package as Arena packs it."""
    buffer = io.BytesIO()
    files = {"agent-helm-values.yaml": VALUES, **secrets}
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        for name, text in files.items():
            data = text.encode()
            info = tarfile.TarInfo(f"arena-byoc-install/{name}")
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


@dataclass
class FakeArena:
    """Answers each ``(method, path)`` with a canned body, and records the calls."""

    routes: dict[tuple[str, str], Any] = field(default_factory=dict)
    calls: list[tuple[str, str, dict[str, str], Any]] = field(default_factory=list)

    def handle(self, request: httpx.Request) -> httpx.Response:
        # The path as sent, so an encoded "/" stays encoded.
        path = request.url.raw_path.decode().split("?")[0].removeprefix("/api/")
        body = json.loads(request.content) if request.content else None
        self.calls.append((request.method, path, dict(request.url.params), body))
        answer = self.routes.get((request.method, path))
        if answer is None:
            return httpx.Response(404, json={"error": "not_found", "description": path})
        if callable(answer):
            return answer(body)
        if isinstance(answer, bytes):
            return httpx.Response(
                200, content=answer, headers={"content-type": "application/gzip"}
            )
        if isinstance(answer, str):
            return httpx.Response(
                200, text=answer, headers={"content-type": "application/yaml"}
            )
        if answer == 204:
            return httpx.Response(204)
        return httpx.Response(200, json=answer)

    def paths(self) -> list[tuple[str, str]]:
        return [(method, path) for method, path, _, _ in self.calls]


NO_ITEMS = {"count": 0, "live": 0, "items": []}


def spec_view(
    stored: dict[str, Any] = NO_ITEMS,
    storage_in_use: str | None = None,
    raw_spec: dict[str, Any] = NEBIUS_SPEC,
) -> dict[str, Any]:
    """Arena's provision spec view of the cluster."""
    return {
        "provider": raw_spec["provider"],
        "spec": raw_spec,
        "storageInUse": storage_in_use,
        "storedItems": stored,
    }


def serve_spec(arena: FakeArena, raw_spec: dict[str, Any] = NEBIUS_SPEC) -> None:
    """Arena answers the cluster's provision spec with *raw_spec*."""
    arena.routes[("GET", f"clusters/{CLUSTER}/provision/spec")] = spec_view(
        raw_spec=raw_spec
    )


@pytest.fixture
def arena(monkeypatch: pytest.MonkeyPatch) -> FakeArena:
    fake = FakeArena()
    real = httpx.Client

    def client(**kwargs: Any) -> httpx.Client:
        return real(transport=httpx.MockTransport(fake.handle), **kwargs)

    monkeypatch.setattr(httpx, "Client", client)
    monkeypatch.setenv("ARENA_API_KEY", "cli-key")
    monkeypatch.setenv("ARENA_BASE_URL", "http://arena.test")
    return fake


@dataclass
class Kubernetes:
    """What the commands asked of Kubernetes."""

    installed: list[dict[str, Any]] = field(default_factory=list)


@pytest.fixture
def kubernetes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Kubernetes:
    seen = Kubernetes()
    target = KubeTarget(
        kubeconfig=tmp_path / "kubeconfig",
        context="ctx",
        server="https://k8s",
        cluster_uid=UID,
    )

    @contextmanager
    def fixed_target(
        _kubeconfig: Path | None, _context: str | None
    ) -> Iterator[KubeTarget]:
        yield target

    def record_install(root: Path, kubeconfig: Path) -> None:
        secrets = {
            str(path.relative_to(root)): path.read_text()
            for path in (root / "secrets").glob("*")
        }
        seen.installed.append({"kubeconfig": kubeconfig, "secrets": secrets})

    monkeypatch.setattr(cli_cluster, "kube_target", fixed_target)
    monkeypatch.setattr("agilerl.byoc.operator.install_operator", record_install)
    monkeypatch.setattr(cli_cluster, "require_install_tools", lambda: None)
    monkeypatch.setattr("agilerl.byoc.operator.POLL_SECONDS", 0)
    return seen


def run(*args: str, stdin: str | None = None) -> Result:
    return CliRunner().invoke(main, ["clusters", *args], input=stdin)


def write(tmp_path: Path, body: dict[str, Any]) -> str:
    path = tmp_path / "body.yaml"
    path.write_text(json.dumps(body))
    return str(path)


@pytest.mark.parametrize(
    ("args", "method", "path", "reply"),
    [
        (["list"], "GET", "clusters", [CLUSTER_VIEW]),
        (
            ["providers"],
            "GET",
            "clusters/providers",
            [{"provider": "aws", "regions": [], "defaultGpuInstanceType": None}],
        ),
        (
            ["disable", CLUSTER, "--yes"],
            "POST",
            f"clusters/{CLUSTER}/disable",
            CLUSTER_VIEW,
        ),
        (["enable", CLUSTER], "POST", f"clusters/{CLUSTER}/enable", CLUSTER_VIEW),
        (
            ["credential", "renew", CLUSTER, "--yes"],
            "POST",
            f"clusters/{CLUSTER}/credential/renewal",
            CLUSTER_VIEW,
        ),
        (
            ["classes", "list", CLUSTER],
            "GET",
            f"clusters/{CLUSTER}/resource-classes",
            [CLASS_VIEW],
        ),
        (
            ["classes", "suggested", CLUSTER],
            "GET",
            f"clusters/{CLUSTER}/resource-classes/suggested",
            {
                "reportedAt": None,
                "suggestions": [],
                "classesWithoutNodes": [],
                "needsOperatorUpgrade": False,
            },
        ),
        (
            ["classes", "archive", CLUSTER, "cls-1", "--yes"],
            "DELETE",
            f"clusters/{CLUSTER}/resource-classes/cls-1",
            204,
        ),
    ],
)
def test_each_command_calls_its_route(
    arena: FakeArena, args: list[str], method: str, path: str, reply: Any
) -> None:
    arena.routes[(method, path)] = reply

    result = run(*args)

    assert result.exit_code == 0, result.output
    assert arena.paths() == [(method, path)]


@pytest.mark.parametrize(
    ("args", "method", "path", "reply"),
    [
        (["update", CLUSTER], "PATCH", f"clusters/{CLUSTER}", CLUSTER_VIEW),
        (
            ["classes", "create", CLUSTER],
            "POST",
            f"clusters/{CLUSTER}/resource-classes",
            CLASS_VIEW,
        ),
        (
            ["classes", "update", CLUSTER, "cls-1"],
            "PATCH",
            f"clusters/{CLUSTER}/resource-classes/cls-1",
            CLASS_VIEW,
        ),
    ],
)
def test_file_commands_send_the_file_as_the_body(
    arena: FakeArena,
    tmp_path: Path,
    args: list[str],
    method: str,
    path: str,
    reply: dict[str, Any],
) -> None:
    body = {"name": "acme-gpu", "role": "training"}
    arena.routes[(method, path)] = reply

    result = run(*args, "-f", write(tmp_path, body))

    assert result.exit_code == 0, result.output
    assert arena.calls == [(method, path, {}, body)]


REGISTRY = "123456789012.dkr.ecr.eu-west-1.amazonaws.com/arena-sandbox-envs"


def refuse(message: str) -> Callable[[Any], httpx.Response]:
    """An Arena route that answers 400 with *message*."""
    return lambda _body: httpx.Response(
        400, json={"error": "Bad Request", "description": message}
    )


def test_register_sends_the_sandbox_flags_over_the_files_fields(
    arena: FakeArena, tmp_path: Path
) -> None:
    arena.routes[("POST", "clusters")] = registered("nebius")
    body = {
        "name": "acme-gpu",
        "provider": "nebius",
        "sandboxRegistry": "old.example/repo",
    }

    result = run(
        "register",
        "-f",
        write(tmp_path, body),
        "--sandbox-registry",
        REGISTRY,
        "--sandbox-push-secret-name",
        "sandbox-push",
    )

    assert result.exit_code == 0, result.output
    assert arena.calls == [
        (
            "POST",
            "clusters",
            {},
            {
                "name": "acme-gpu",
                "provider": "nebius",
                "sandboxRegistry": REGISTRY,
                "sandboxPushSecretName": "sandbox-push",
            },
        )
    ]


def test_register_without_sandbox_flags_keeps_the_files_sandbox_fields(
    arena: FakeArena, tmp_path: Path
) -> None:
    arena.routes[("POST", "clusters")] = registered("nebius")
    body = {
        "name": "acme-gpu",
        "provider": "nebius",
        "sandboxRegistry": REGISTRY,
        "sandboxPushSecretName": "sandbox-push",
    }

    result = run("register", "-f", write(tmp_path, body))

    assert result.exit_code == 0, result.output
    assert arena.calls == [("POST", "clusters", {}, body)]


def test_register_names_the_file_when_its_yaml_does_not_parse(
    arena: FakeArena, tmp_path: Path
) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text("name: [unclosed\n")

    result = run("register", "-f", str(bad))

    assert result.exit_code == 2
    assert str(bad) in result.output
    assert "not valid YAML or JSON at line" in result.output
    assert not isinstance(result.exception, yaml.YAMLError)
    assert arena.calls == []


def test_update_sets_the_sandbox_registry_without_a_file(arena: FakeArena) -> None:
    arena.routes[("PATCH", f"clusters/{CLUSTER}")] = CLUSTER_VIEW

    result = run("update", CLUSTER, "--sandbox-registry", REGISTRY)

    assert result.exit_code == 0, result.output
    assert arena.calls == [
        ("PATCH", f"clusters/{CLUSTER}", {}, {"sandboxRegistry": REGISTRY})
    ]


def test_update_sandbox_registry_flag_wins_over_the_file(
    arena: FakeArena, tmp_path: Path
) -> None:
    arena.routes[("PATCH", f"clusters/{CLUSTER}")] = CLUSTER_VIEW
    body = {"name": "acme-gpu", "sandboxRegistry": "old.example/repo"}

    result = run(
        "update", CLUSTER, "-f", write(tmp_path, body), "--sandbox-registry", REGISTRY
    )

    assert result.exit_code == 0, result.output
    assert arena.calls[0][3] == {"name": "acme-gpu", "sandboxRegistry": REGISTRY}


def test_update_with_an_empty_sandbox_registry_clears_it(arena: FakeArena) -> None:
    arena.routes[("PATCH", f"clusters/{CLUSTER}")] = CLUSTER_VIEW

    result = run("update", CLUSTER, "--sandbox-registry", "")

    assert result.exit_code == 0, result.output
    assert arena.calls[0][3] == {"sandboxRegistry": ""}


def test_update_with_nothing_to_change_is_a_usage_error(arena: FakeArena) -> None:
    result = run("update", CLUSTER)

    assert result.exit_code == 2
    assert "--sandbox-registry" in result.output
    assert arena.calls == []


def test_update_has_no_push_secret_flag(arena: FakeArena) -> None:
    result = run("update", CLUSTER, "--sandbox-push-secret-name", "sandbox-push")

    assert result.exit_code == 2
    assert "No such option" in result.output
    assert arena.calls == []


@pytest.mark.parametrize(
    ("args", "method", "path", "message"),
    [
        (
            ["register", "--sandbox-registry", REGISTRY],
            "POST",
            "clusters",
            "sandboxRegistry needs sandboxPushSecretName, the Secret that logs in to it.",
        ),
        (
            [
                "register",
                "--sandbox-registry",
                "https://Bad/",
                "--sandbox-push-secret-name",
                "s",
            ],
            "POST",
            "clusters",
            (
                'sandboxRegistry "https://Bad/" must be a repository like '
                "123456789012.dkr.ecr.eu-west-1.amazonaws.com/arena-sandbox-envs"
            ),
        ),
        (
            ["update", CLUSTER, "--sandbox-registry", REGISTRY],
            "PATCH",
            f"clusters/{CLUSTER}",
            (
                "sandboxRegistry needs the push Secret named at register "
                "(sandboxPushSecretName); register the cluster again with one."
            ),
        ),
    ],
)
def test_a_refused_sandbox_registry_prints_arenas_message(
    arena: FakeArena,
    tmp_path: Path,
    args: list[str],
    method: str,
    path: str,
    message: str,
) -> None:
    arena.routes[(method, path)] = refuse(message)
    file_args = (
        ["-f", write(tmp_path, {"name": "acme-gpu", "provider": "nebius"})]
        if method == "POST"
        else []
    )

    result = run(*args, *file_args)

    assert result.exit_code != 0
    assert message in " ".join(result.output.split())


def test_connect_sends_the_sandbox_flags_with_the_kubernetes_identity(
    arena: FakeArena,
    kubernetes: Kubernetes,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        cli_cluster,
        "run_preflight",
        lambda *_: [PreflightCheck("version", CheckStatus.PASS, "1.33")],
    )
    arena.routes[("POST", "clusters")] = refuse("stop here")

    run(
        "connect",
        "-f",
        write(tmp_path, {"name": "acme-gpu"}),
        "--sandbox-registry",
        REGISTRY,
        "--sandbox-push-secret-name",
        "sandbox-push",
        "--yes",
    )

    assert arena.calls[0][:2] == ("POST", "clusters")
    assert arena.calls[0][3] == {
        "name": "acme-gpu",
        "sandboxRegistry": REGISTRY,
        "sandboxPushSecretName": "sandbox-push",
        "kubeSystemUid": UID,
    }


def test_connect_stops_before_installing_when_arena_refuses_the_sandbox_registry(
    arena: FakeArena,
    kubernetes: Kubernetes,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        cli_cluster,
        "run_preflight",
        lambda *_: [PreflightCheck("version", CheckStatus.PASS, "1.33")],
    )
    message = (
        "sandboxRegistry needs sandboxPushSecretName, the Secret that logs in to it."
    )
    arena.routes[("POST", "clusters")] = refuse(message)

    result = run(
        "connect",
        "-f",
        write(tmp_path, {"name": "acme-gpu"}),
        "--sandbox-registry",
        REGISTRY,
        "--yes",
    )

    assert result.exit_code != 0
    assert message in " ".join(result.output.split())
    assert arena.paths() == [("POST", "clusters")]
    assert kubernetes.installed == []


def test_what_is_no_clusters_name_or_id_reaches_no_route(arena: FakeArena) -> None:
    arena.routes[("GET", "clusters")] = [
        {"id": CLUSTER, "name": "GPU east", "slug": "gpu-east"}
    ]

    result = run("show", "../agents")

    assert result.exit_code == 1
    assert "Run 'arena clusters list' to list them." in " ".join(result.output.split())
    assert arena.paths() == [("GET", "clusters")]


@pytest.mark.parametrize("ref", ["GPU east", "gpu-east"], ids=["name", "slug"])
def test_a_cluster_is_found_by_its_name_or_slug(arena: FakeArena, ref: str) -> None:
    arena.routes[("GET", "clusters")] = [
        {"id": CLUSTER, "name": "GPU east", "slug": "gpu-east"}
    ]

    run("classes", "list", ref)

    assert arena.paths()[-1] == ("GET", f"clusters/{CLUSTER}/resource-classes")


def test_rbac_prints_the_manifest_as_arena_sends_it(arena: FakeArena) -> None:
    arena.routes[("GET", f"clusters/{CLUSTER}/operator-rbac-manifest")] = (
        "kind: ClusterRole\n"
    )

    result = run("rbac", CLUSTER)

    assert result.output == "kind: ClusterRole\n"


GRANT = {"apiGroup": "apps", "resource": "statefulsets", "verbs": ["get"]}


@pytest.mark.parametrize(
    ("role", "says"),
    [
        (
            {"clusterRole": "upgrader-namespace", "kind": "Role"},
            "RBAC upgrader-namespace Role: +1 -0 grants",
        ),
        # An Arena release from before role kinds names ClusterRoles only.
        ({"clusterRole": "upgrader"}, "RBAC upgrader ClusterRole: +1 -0 grants"),
    ],
)
def test_upgrade_names_each_role_it_changes_and_waits_for_the_manifest(
    arena: FakeArena, role: dict[str, str], says: str
) -> None:
    arena.routes[("GET", f"clusters/{CLUSTER}/operator-upgrade")] = {
        "reported": {"chart_version": "1.0.0"},
        "target": {"chart_version": "1.1.2"},
        "upgradeAvailable": True,
        "needsClusterAdmin": True,
        "rbacDiff": [{**role, "added": [GRANT], "removed": []}],
    }

    result = run("upgrade", CLUSTER)

    assert result.exit_code != 0
    assert says in result.output
    assert "the upgrader's ClusterRole or Role" in result.output
    assert "If an upgrade fails, reapply the RBAC manifest before retrying." in (
        " ".join(result.output.split())
    )
    assert arena.paths() == [("GET", f"clusters/{CLUSTER}/operator-upgrade")]


OPERATOR_UPGRADE = {
    "reported": {"chart_version": "1.0.0"},
    "target": {"chart_version": "1.1.2"},
    "upgradeAvailable": True,
    "needsClusterAdmin": False,
    "rbacDiff": [],
    "liveWork": False,
}


@pytest.fixture
def aws_cluster(
    arena: FakeArena, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> list[str]:
    """An AWS cluster Arena created, with no aws, kubectl or helm on PATH.

    :return: The AWS calls made, in order: the account check and the EKS
        access entry.
    """
    arena.routes[("GET", f"clusters/{CLUSTER}")] = {**CLUSTER_VIEW, "provider": "aws"}
    arena.routes[("GET", f"clusters/{CLUSTER}/operator-upgrade")] = OPERATOR_UPGRADE
    arena.routes[("POST", f"clusters/{CLUSTER}/operator-upgrade")] = OPERATOR_UPGRADE
    arena.routes[("GET", f"clusters/{CLUSTER}/provision/spec")] = {
        **spec_view(),
        "provider": "aws",
        "spec": AWS_SPEC,
    }
    monkeypatch.setenv("PATH", str(tmp_path / "no-tools"))
    aws: list[str] = []
    monkeypatch.setattr(
        aws_provider,
        "require_caller_account",
        lambda account, cluster_teardown=False: aws.append(f"signed in to {account}"),
    )
    monkeypatch.setattr(
        aws_provider,
        "ensure_caller_cluster_admin",
        lambda **_: aws.append("access entry"),
    )
    return aws


def report_cilium(arena: FakeArena, cilium: dict[str, Any] | None) -> None:
    arena.routes[("GET", f"clusters/{CLUSTER}/health")] = {
        "checks": [],
        "cilium": cilium,
    }


@pytest.mark.parametrize(
    "cilium",
    [
        {"agentVersions": [f"v{CILIUM_CHART_VERSION}"], "mixedRevisions": False},
        {"agentVersions": ["v1.20.6"], "mixedRevisions": False},
        # An operator that doesn't report Cilium yet.
        None,
    ],
)
def test_an_aws_cluster_with_current_cilium_upgrades_its_operator_without_aws(
    arena: FakeArena, aws_cluster: list[str], cilium: dict[str, Any] | None
) -> None:
    report_cilium(arena, cilium)

    result = run("upgrade", CLUSTER, "--yes")

    assert result.exit_code == 0, result.output
    assert aws_cluster == [], "no AWS sign-in and no access entry"
    assert ("GET", f"clusters/{CLUSTER}/provision/spec") not in arena.paths()
    assert arena.paths()[-1] == ("POST", f"clusters/{CLUSTER}/operator-upgrade")


def test_an_aws_cluster_without_a_health_report_upgrades_its_operator_without_aws(
    arena: FakeArena, aws_cluster: list[str]
) -> None:
    result = run("upgrade", CLUSTER, "--yes")

    assert result.exit_code == 0, result.output
    assert aws_cluster == []
    assert arena.paths()[-1] == ("POST", f"clusters/{CLUSTER}/operator-upgrade")


@pytest.mark.parametrize(
    ("cilium", "chart", "pods", "upgraded"),
    [
        (
            {"agentVersions": ["v1.20.2"], "mixedRevisions": False},
            "1.20.2",
            (OLD, OLD),
            [f"helm upgrade {CILIUM_CHART_VERSION}", "operator rolled out"],
        ),
        # A restart run that stopped part way: the chart is current.
        (
            {"agentVersions": [f"v{CILIUM_CHART_VERSION}"], "mixedRevisions": True},
            CILIUM_CHART_VERSION,
            (OLD, OLD),
            [],
        ),
        # An image this can't compare: Helm's release decides.
        (
            {"agentVersions": [""], "mixedRevisions": False},
            "1.20.2",
            (OLD, OLD),
            [f"helm upgrade {CILIUM_CHART_VERSION}", "operator rolled out"],
        ),
    ],
)
def test_an_aws_cluster_behind_on_cilium_signs_in_and_upgrades_it_first(
    arena: FakeArena,
    aws_cluster: list[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cilium: dict[str, Any],
    chart: str,
    pods: tuple[str, str],
    upgraded: list[str],
) -> None:
    report_cilium(arena, cilium)
    cluster = FakeHelmCluster({"node-a": pods}, chart)
    monkeypatch.setattr(cloud, "require_install_tools", lambda: None)
    monkeypatch.setattr(aws_provider, "resolve_aws_executable", lambda: "aws")

    def write_kubeconfig(_name: str, _region: str, path: Path) -> None:
        path.write_text(
            yaml.safe_dump({"clusters": [{"cluster": {"server": "https://eks.test"}}]})
        )

    monkeypatch.setattr(aws_provider, "write_eks_kubeconfig", write_kubeconfig)

    def upgrade_on_the_fake(**kwargs: Any) -> None:
        aws_cluster.append("cilium")
        upgrade_cilium(**kwargs, run=cluster, sleep=lambda _: None)

    monkeypatch.setattr(aws_provider, "upgrade_cilium", upgrade_on_the_fake)

    result = run("upgrade", CLUSTER, "--yes")

    assert result.exit_code == 0, result.output
    assert "requires AWS credentials, kubectl, and Helm" in result.output
    assert aws_cluster == [
        "signed in to 123456789012",
        "access entry",
        "cilium",
    ]
    assert cluster.steps == [
        *upgraded,
        "delete cilium-node-a",
        "delete cilium-envoy-node-a",
    ]
    assert cluster.chart == CILIUM_CHART_VERSION
    assert {revision for _, _, revision in cluster.pods.values()} == {NEW}
    assert arena.paths()[-1] == ("POST", f"clusters/{CLUSTER}/operator-upgrade")


def test_cilium_upgrade_refuses_when_work_is_live(
    arena: FakeArena,
    aws_cluster: list[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    arena.routes[("GET", f"clusters/{CLUSTER}/operator-upgrade")] = {
        **OPERATOR_UPGRADE,
        "liveWork": True,
    }
    report_cilium(arena, {"agentVersions": ["v1.20.2"], "mixedRevisions": False})
    cluster = FakeHelmCluster({"node-a": (OLD, OLD)}, "1.20.2")
    monkeypatch.setattr(cloud, "require_install_tools", lambda: None)
    monkeypatch.setattr(aws_provider, "resolve_aws_executable", lambda: "aws")
    monkeypatch.setattr(
        aws_provider,
        "write_eks_kubeconfig",
        lambda _name, _region, path: path.write_text(
            yaml.safe_dump({"clusters": [{"cluster": {"server": "https://eks.test"}}]})
        ),
    )
    monkeypatch.setattr(
        aws_provider,
        "upgrade_cilium",
        lambda **kwargs: upgrade_cilium(**kwargs, run=cluster, sleep=lambda _: None),
    )

    result = run("upgrade", CLUSTER, "--yes")

    assert result.exit_code != 0
    assert (
        "Active training runs, evaluations, deployments, or dataset imports are "
        "running on this cluster. Wait for them to finish before upgrading Cilium "
        "and the operator."
    ) in " ".join(result.output.split())
    assert cluster.steps == []
    assert ("POST", f"clusters/{CLUSTER}/operator-upgrade") not in arena.paths()


def test_upgrade_live_work_notice_names_dataset_imports(arena: FakeArena) -> None:
    arena.routes[("GET", f"clusters/{CLUSTER}")] = CLUSTER_VIEW
    arena.routes[("GET", f"clusters/{CLUSTER}/operator-upgrade")] = {
        **OPERATOR_UPGRADE,
        "liveWork": True,
    }
    arena.routes[("POST", f"clusters/{CLUSTER}/operator-upgrade")] = OPERATOR_UPGRADE

    result = run("upgrade", CLUSTER, "--yes")

    assert result.exit_code == 0, result.output
    assert (
        "training runs, evaluations, deployments, and dataset imports have finished."
    ) in " ".join(result.output.split())


@pytest.mark.parametrize(
    ("outcome", "says"),
    [("deregistering", "removing job namespaces"), ("archived", "helm uninstall")],
)
def test_remove_says_what_happens_to_the_operator(
    arena: FakeArena, outcome: str, says: str
) -> None:
    arena.routes[("DELETE", f"clusters/{CLUSTER}")] = {"outcome": outcome}

    result = run("remove", CLUSTER, "--yes")

    assert result.exit_code == 0, result.output
    assert says in " ".join(result.output.split())


@pytest.mark.parametrize("outcome", ["deregistering", "archived"])
def test_remove_names_the_uninstall_however_the_operator_leaves(
    arena: FakeArena, outcome: str
) -> None:
    arena.routes[("DELETE", f"clusters/{CLUSTER}")] = {"outcome": outcome}

    result = run("remove", CLUSTER, "--yes")

    output = " ".join(result.output.split())
    assert "helm uninstall arena-byoc-agent --namespace arena" in output
    assert f"arena clusters destroy {CLUSTER}" in output


def removals(arena: FakeArena) -> list[dict[str, str]]:
    """The query of each remove call Arena got."""
    return [
        params
        for method, path, params, _ in arena.calls
        if (method, path) == ("DELETE", f"clusters/{CLUSTER}")
    ]


def test_remove_abandon_storage_sends_the_confirm_name_given_as_a_flag(
    arena: FakeArena,
) -> None:
    arena.routes[("DELETE", f"clusters/{CLUSTER}")] = {"outcome": "archived"}

    result = run(
        "remove", CLUSTER, "--abandon-storage", "--confirm-name", "acme-gpu", "--yes"
    )

    assert result.exit_code == 0, result.output
    assert removals(arena) == [{"abandonStorage": "true", "confirmName": "acme-gpu"}]


def test_remove_abandon_storage_prompts_for_the_name_even_with_yes(
    arena: FakeArena,
) -> None:
    arena.routes[("DELETE", f"clusters/{CLUSTER}")] = {"outcome": "archived"}
    arena.routes[("GET", f"clusters/{CLUSTER}")] = CLUSTER_VIEW

    result = run("remove", CLUSTER, "--abandon-storage", "--yes", stdin="acme-gpu\n")

    assert result.exit_code == 0, result.output
    assert removals(arena) == [{"abandonStorage": "true", "confirmName": "acme-gpu"}]


def test_remove_abandon_storage_with_yes_alone_does_not_remove(
    arena: FakeArena,
) -> None:
    arena.routes[("DELETE", f"clusters/{CLUSTER}")] = {"outcome": "archived"}
    arena.routes[("GET", f"clusters/{CLUSTER}")] = CLUSTER_VIEW

    result = run("remove", CLUSTER, "--abandon-storage", "--yes", stdin="")

    assert result.exit_code != 0
    assert "No such option" not in result.output
    assert removals(arena) == []


REGIONS = {
    "regions": [
        {
            "region": "eu-north1",
            "enabled": True,
            "noQuota": False,
            "detectedAt": "2026-12-09T10:00:00Z",
        },
        {
            "region": "eu-west1",
            "enabled": False,
            "noQuota": True,
            "detectedAt": "2026-12-09T10:00:00Z",
        },
    ]
}


def test_regions_list_lists_each_region_and_whether_it_is_on(arena: FakeArena) -> None:
    """Promise 26: ``regions list ID`` reads."""
    arena.routes[("GET", f"clusters/{CLUSTER}/regions")] = REGIONS

    result = run("regions", "list", CLUSTER)

    assert result.exit_code == 0, result.output
    assert arena.paths() == [("GET", f"clusters/{CLUSTER}/regions")]
    assert result.stdout.splitlines() == [
        "Region\tOn\tQuota\tDetected",
        "eu-north1\tyes\t\t2026-12-09 10:00",
        "eu-west1\t\tnone\t2026-12-09 10:00",
    ]


@pytest.mark.parametrize(("verb", "enabled"), [("enable", True), ("disable", False)])
def test_regions_enable_and_disable_each_send_one_patch(
    arena: FakeArena, verb: str, enabled: bool
) -> None:
    """Promise 26."""
    path = f"clusters/{CLUSTER}/regions/eu-west1"
    arena.routes[("PATCH", path)] = REGIONS

    result = run("regions", verb, CLUSTER, "eu-west1")

    assert result.exit_code == 0, result.output
    assert arena.calls == [("PATCH", path, {}, {"enabled": enabled})]


def test_regions_warns_when_a_region_without_quota_is_switched_on(
    arena: FakeArena,
) -> None:
    for region in ("eu-west1", "eu-north1"):
        arena.routes[("PATCH", f"clusters/{CLUSTER}/regions/{region}")] = REGIONS

    result = run("regions", "enable", CLUSTER, "eu-west1")

    assert result.exit_code == 0, result.output
    assert "eu-west1 is enabled, but the cloud account has no quota" in result.output
    quiet = run("regions", "enable", CLUSTER, "eu-north1")
    assert quiet.exit_code == 0, quiet.output
    assert "no quota" not in quiet.output


def test_regions_says_why_arena_keeps_the_last_region_on(arena: FakeArena) -> None:
    arena.routes[("PATCH", f"clusters/{CLUSTER}/regions/eu-north1")] = lambda _body: (
        httpx.Response(
            409,
            json={
                "error": "conflict",
                "description": "at least one region must stay on.",
            },
        )
    )

    result = run("regions", "disable", CLUSTER, "eu-north1")

    assert result.exit_code != 0
    assert "at least one region must stay on" in result.output


# docs/design/af14-1050-cli-wording.md promise 2.
NO_TERMINAL = "Error: No interactive terminal. Rerun with --yes to confirm:"


def test_destructive_commands_need_yes_without_a_terminal(arena: FakeArena) -> None:
    for args in (
        ["remove", CLUSTER],
        ["disable", CLUSTER],
        ["reconnect", CLUSTER],
        ["classes", "archive", CLUSTER, "cls-1"],
    ):
        result = run(*args)
        assert result.exit_code == 1, (args, result.output)
        assert NO_TERMINAL in result.output
    assert arena.calls == []


def org(*args: str) -> Result:
    return CliRunner().invoke(main, ["org", *args])


STORAGE = "organizations/current/storage"


@pytest.mark.parametrize(
    ("args", "cluster_id"), [(["--cluster", CLUSTER], CLUSTER), (["--arena"], None)]
)
def test_org_storage_names_a_cluster_or_arena(
    arena: FakeArena, args: list[str], cluster_id: str | None
) -> None:
    """Promise 12: ``--cluster``/``--arena`` writes (moved from ``clusters storage``)."""
    cluster = {"id": cluster_id, "name": "lab"} if cluster_id else None
    arena.routes[("PUT", STORAGE)] = {"cluster": cluster}

    result = org("storage", *args)

    assert result.exit_code == 0, result.output
    assert ("cluster lab's bucket" if cluster_id else "Arena storage") in result.output
    assert arena.calls == [("PUT", STORAGE, {}, {"clusterId": cluster_id})]


@pytest.mark.parametrize(
    ("cluster", "says"),
    [({"id": CLUSTER, "name": "lab"}, "lab"), (None, "Arena storage")],
)
def test_org_storage_with_no_flags_reads_and_prints_where_new_data_goes(
    arena: FakeArena, cluster: dict[str, str] | None, says: str
) -> None:
    """Promise 12."""
    arena.routes[("GET", STORAGE)] = {"cluster": cluster}

    result = org("storage")

    assert result.exit_code == 0, result.output
    assert arena.paths() == [("GET", STORAGE)]
    assert says in result.output


OFF_CLOUD_REASON = (
    "Cluster 'lab [east]' can't hold your organisation's storage. Your organisation is billed "
    "through {cloud} Marketplace, so it can store only on its own {cloud} clusters or on "
    "Arena's storage."
)
UNREAD_NODES = (
    "If the cluster runs on that cloud, Arena cannot read its nodes; check the cluster's "
    "health."
)
MOVE_STORAGE = (
    "Move storage to Arena ('arena org storage --arena') or to a cluster on that cloud "
    "('arena org storage --cluster <cluster-id>')."
)


@pytest.mark.parametrize("cloud", ["AWS", "Google Cloud", "Azure"])
def test_org_storage_off_the_marketplaces_cloud_says_why_and_how_to_move(
    arena: FakeArena, cloud: str
) -> None:
    """The reason is Arena's own words, so a cluster name in it prints as it is.

    Arena gives the same reason when it can't read the cluster's nodes, so the text covers that too.
    """
    reason = OFF_CLOUD_REASON.format(cloud=cloud)
    cluster = {"id": CLUSTER, "name": "lab [east]", "offCloudReason": reason}
    arena.routes[("GET", STORAGE)] = {"cluster": cluster}

    result = org("storage")

    assert result.exit_code == 0, result.output
    says = f"{reason} {UNREAD_NODES} {MOVE_STORAGE}"
    assert says in " ".join(result.output.split())


def test_org_storage_on_the_marketplaces_cloud_says_nothing_about_moving(
    arena: FakeArena,
) -> None:
    cluster = {"id": CLUSTER, "name": "lab", "offCloudReason": None}
    arena.routes[("GET", STORAGE)] = {"cluster": cluster}

    result = org("storage")

    assert result.exit_code == 0, result.output
    assert (
        " ".join(result.output.split()) == "New data is stored in cluster lab's bucket."
    )


def test_org_storage_takes_one_place(arena: FakeArena) -> None:
    result = org("storage", "--cluster", CLUSTER, "--arena")

    assert result.exit_code == 2
    assert arena.calls == []


def test_register_without_a_provider_registers_and_names_reconnect(
    arena: FakeArena, tmp_path: Path
) -> None:
    """Promise 11: a cluster you run yourself is registered, then installed by reconnect."""
    body = {"name": "acme-gpu"}
    arena.routes[("POST", "clusters")] = registered()

    result = run("register", "-f", write(tmp_path, body))

    assert result.exit_code == 0, result.output
    assert arena.calls == [("POST", "clusters", {}, body)]
    assert f"arena clusters reconnect {CLUSTER}" in " ".join(result.output.split())


def test_register_with_a_provider_registers_and_names_create(
    arena: FakeArena, tmp_path: Path
) -> None:
    """Promise 11: a body with a provider is a cluster for Arena to create."""
    body = {"name": "acme-gpu", "role": "training", "provider": "nebius"}
    arena.routes[("POST", "clusters")] = registered("nebius")

    result = run("register", "-f", write(tmp_path, body))

    assert result.exit_code == 0, result.output
    assert arena.calls == [("POST", "clusters", {}, body)]
    assert f"arena clusters create {CLUSTER}" in " ".join(result.output.split())


@pytest.mark.parametrize("mode", ["table", "json", "quiet"])
def test_register_keeps_credentials_out_of_output(
    arena: FakeArena, tmp_path: Path, mode: str
) -> None:
    response = registered("nebius")
    response["install"] = {
        **INSTALL,
        "installSecrets": {"registry": "registry-credential-fixture"},
        "agentHelmInstallCommand": "install --token tok-1.secret",
    }
    arena.routes[("POST", "clusters")] = response
    root_flags = ["--json"] if mode == "json" else []
    register_flags = ["--quiet"] if mode == "quiet" else []
    manifest = write(tmp_path, {"name": "acme-gpu", "provider": "nebius"})
    result = CliRunner().invoke(
        main, [*root_flags, "clusters", "register", "-f", manifest, *register_flags]
    )

    assert result.exit_code == 0, result.output
    assert "tok-1.secret" not in result.output
    assert "registry-credential-fixture" not in result.output
    if mode == "quiet":
        assert not result.output
    elif mode == "json":
        assert json.loads(result.stdout) == {
            "cluster": response["cluster"],
            "provision": response["provision"],
        }
        assert "Open: " not in result.output


def test_failed_kubernetes_credential_apply_omits_manifest_details() -> None:
    def reject(args: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        error = f"Error from server (Forbidden): {kwargs['input']}"
        return subprocess.CompletedProcess(args, 1, "", error)

    manifest = {"kind": "Secret", "data": {"token": "credential-fixture"}}
    with pytest.raises(click.ClickException) as error:
        apply_manifests([manifest], env={}, run=reject, server_side=True)

    assert (
        error.value.message
        == "Could not apply Kubernetes credential manifests (Forbidden)."
    )


def test_show_as_json_carries_each_operator_tokens_id_kind_expiry_and_revoked(
    arena: FakeArena,
) -> None:
    """Promise 28: AF14.760 leaves the tokens out of the printed lines."""
    cluster = {
        **CLUSTER_VIEW,
        "tokens": [
            {
                "id": "tok-live",
                "kind": "operator",
                "expiresAt": "2027-01-01T00:00:00Z",
                "revokedAt": None,
            },
            {
                "id": "tok-old",
                "kind": "enrollment",
                "expiresAt": "2026-11-01T00:00:00Z",
                "revokedAt": "2026-11-02T00:00:00Z",
            },
        ],
    }
    arena.routes[("GET", f"clusters/{CLUSTER}")] = cluster

    result = CliRunner().invoke(main, ["--json", "clusters", "show", CLUSTER])

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["tokens"] == cluster["tokens"]


def test_reservations_sends_the_file_as_one_put(
    arena: FakeArena, tmp_path: Path
) -> None:
    """Promise 29."""
    path = f"clusters/{CLUSTER}/provision/reservations"
    body = {"reservations": [{"region": "eu-north1", "id": "res-1"}]}
    arena.routes[("PUT", path)] = body

    result = run("reservations", CLUSTER, "-f", write(tmp_path, body), "--yes")

    assert result.exit_code == 0, result.output
    assert arena.calls == [("PUT", path, {}, body)]


def test_outputs_reads_the_spec_from_arena_then_the_terraform_outputs(
    arena: FakeArena, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Promise 27: the spec comes from Arena, not a local file."""
    read: list[ClusterSpec] = []

    class Provisioner:
        def status(
            self, spec: ClusterSpec, *_args: object, **_kwargs: object
        ) -> dict[str, object]:
            read.append(spec)
            return {"cluster_name": "acme-gpu-0a1b2c3d"}

    monkeypatch.setattr(cloud, "cluster_provisioner", lambda *_: Provisioner())
    monkeypatch.chdir(tmp_path)
    serve_spec(arena)

    result = run("outputs", CLUSTER, "--state-dir", str(tmp_path))

    assert result.exit_code == 0, result.output
    assert arena.paths()[0] == ("GET", f"clusters/{CLUSTER}/provision/spec")
    assert read == [ClusterSpec.from_dict(NEBIUS_SPEC)]
    assert "acme-gpu-0a1b2c3d" in result.output


def test_outputs_takes_no_spec_file() -> None:
    """Promise 27."""
    result = run("outputs", "--help")

    assert result.exit_code == 0, result.output
    assert "CLUSTER" in result.output
    assert "--spec" not in result.output


def test_connect_registers_the_kubernetes_cluster_installs_and_creates_classes(
    arena: FakeArena,
    kubernetes: Kubernetes,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        cli_cluster,
        "run_preflight",
        lambda *_: [PreflightCheck("version", CheckStatus.PASS, "1.33")],
    )
    install = {**INSTALL, "installSecrets": {"secrets/cluster-token": "tok.secret"}}
    arena.routes[("POST", "clusters")] = {"cluster": CLUSTER_VIEW, "install": install}
    arena.routes[("POST", f"clusters/{CLUSTER}/install-package")] = package(
        install["installSecrets"]
    )
    arena.routes[("GET", f"clusters/{CLUSTER}")] = {
        **CLUSTER_VIEW,
        "orgStorage": True,
        "orgStorageState": "ready",
    }
    suggestion = {"name": "h100", "description": "8 H100"}
    arena.routes[("GET", f"clusters/{CLUSTER}/resource-classes/suggested")] = {
        "suggestions": [{**suggestion, "shape": "h100x8"}]
    }

    def create_class(body: dict[str, Any]) -> httpx.Response:
        # The create body is deny_unknown_fields; the suggestion view adds `shape`.
        if "shape" in body:
            return httpx.Response(422, json={"error": "unknown field `shape`"})
        return httpx.Response(200, json={"id": "cls"})

    arena.routes[("POST", f"clusters/{CLUSTER}/resource-classes")] = create_class

    result = run("connect", "-f", write(tmp_path, {"name": "acme-gpu"}), "--yes")

    assert result.exit_code == 0, result.output
    register = arena.calls[0]
    assert register[:2] == ("POST", "clusters")
    assert register[3] == {"name": "acme-gpu", "kubeSystemUid": UID}
    assert arena.calls[1][3] == {
        "agentHelmValuesYaml": VALUES,
        "installSecrets": {"secrets/cluster-token": "tok.secret"},
    }
    assert kubernetes.installed[0]["secrets"] == {"secrets/cluster-token": "tok.secret"}
    assert "is your organization's storage cluster. New datasets" in result.output
    assert arena.calls[-1] == (
        "POST",
        f"clusters/{CLUSTER}/resource-classes",
        {},
        suggestion,
    )
    assert result.stdout.splitlines()[-1] == "Open: http://arena.test/open/compute"


def test_connect_asks_arena_for_a_package_on_the_registry_override(
    arena: FakeArena,
    kubernetes: Kubernetes,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        cli_cluster,
        "run_preflight",
        lambda *_: [PreflightCheck("version", CheckStatus.PASS, "1.33")],
    )
    install = {**INSTALL, "installSecrets": {"secrets/cluster-token": "tok.secret"}}
    arena.routes[("POST", "clusters")] = {"cluster": CLUSTER_VIEW, "install": install}
    arena.routes[("POST", f"clusters/{CLUSTER}/install-package")] = package(
        install["installSecrets"]
    )
    arena.routes[("GET", f"clusters/{CLUSTER}")] = CLUSTER_VIEW
    arena.routes[("GET", f"clusters/{CLUSTER}/resource-classes/suggested")] = {
        "suggestions": []
    }

    result = run(
        "connect",
        "-f",
        write(tmp_path, {"name": "acme-gpu"}),
        "--registry-override",
        "registry.customer.internal/arena",
        "--yes",
    )

    assert result.exit_code == 0, result.output
    assert arena.calls[1][:2] == ("POST", f"clusters/{CLUSTER}/install-package")
    assert arena.calls[1][3] == {
        "agentHelmValuesYaml": VALUES,
        "installSecrets": {"secrets/cluster-token": "tok.secret"},
        "registryOverride": "registry.customer.internal/arena",
    }
    assert len(kubernetes.installed) == 1


def test_connect_stops_before_arena_when_preflight_fails(
    arena: FakeArena,
    kubernetes: Kubernetes,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        cli_cluster,
        "run_preflight",
        lambda *_: [PreflightCheck("version", CheckStatus.FAIL, "1.20")],
    )

    result = run("connect", "-f", write(tmp_path, {"name": "acme-gpu"}), "--yes")

    assert result.exit_code == 1
    assert arena.calls == []
    assert kubernetes.installed == []


def reinstalled(token: str) -> dict[str, Any]:
    """Arena's reinstall view with *token*."""
    return {
        "enrollmentToken": {"id": token.split(".")[0], "token": token},
        "install": {**INSTALL, "installSecrets": {"secrets/cluster-token": token}},
    }


def test_reconnect_reinstalls_with_one_call_and_waits_for_the_new_operator(
    arena: FakeArena, kubernetes: Kubernetes
) -> None:
    arena.routes[("POST", f"clusters/{CLUSTER}/reinstall")] = reinstalled(
        "tok-3.secret"
    )
    arena.routes[("POST", f"clusters/{CLUSTER}/install-package")] = package(
        {"secrets/cluster-token": "tok-3.secret"}
    )
    # The old operator's last heartbeat still reads Connected until the new
    # operator trades its token.
    new = {"id": "tok-3", "kind": "enrollment"}
    views = iter(
        [
            {**CLUSTER_VIEW, "tokens": [new]},
            {**CLUSTER_VIEW, "tokens": [{**new, "supersededBy": "tok-4"}]},
        ]
    )
    arena.routes[("GET", f"clusters/{CLUSTER}")] = lambda _body: httpx.Response(
        200, json=next(views)
    )

    result = run(
        "reconnect",
        CLUSTER,
        "--registry-override",
        "registry.customer.internal/arena",
        "--yes",
    )

    assert result.exit_code == 0, result.output
    assert arena.paths() == [
        ("POST", f"clusters/{CLUSTER}/reinstall"),
        ("POST", f"clusters/{CLUSTER}/install-package"),
        ("GET", f"clusters/{CLUSTER}"),
        ("GET", f"clusters/{CLUSTER}"),
    ]
    assert arena.calls[0][2] == {"kubeSystemUid": UID}
    assert arena.calls[1][3] == {
        "agentHelmValuesYaml": VALUES,
        "installSecrets": {"secrets/cluster-token": "tok-3.secret"},
        "registryOverride": "registry.customer.internal/arena",
    }
    assert kubernetes.installed[0]["secrets"] == {
        "secrets/cluster-token": "tok-3.secret"
    }


def test_reconnect_stops_with_arenas_reason_when_it_refuses_the_cluster(
    arena: FakeArena, kubernetes: Kubernetes
) -> None:
    arena.routes[("POST", f"clusters/{CLUSTER}/reinstall")] = reinstalled(
        "tok-3.secret"
    )
    arena.routes[("POST", f"clusters/{CLUSTER}/install-package")] = package(
        {"secrets/cluster-token": "tok-3.secret"}
    )
    reason = "Kubernetes v1.28.3 is older than 1.30, the oldest release Arena runs on."
    arena.routes[("GET", f"clusters/{CLUSTER}")] = {
        **CLUSTER_VIEW,
        "status": "Unsupported",
        "lastError": reason,
        "tokens": [{"id": "tok-3", "supersededBy": "tok-4"}],
    }

    result = run("reconnect", CLUSTER, "--yes")

    assert result.exit_code == 1
    assert reason in result.output
    assert len(kubernetes.installed) == 1


def test_reconnect_to_another_kubernetes_cluster_installs_nothing(
    arena: FakeArena, kubernetes: Kubernetes
) -> None:
    arena.routes[("POST", f"clusters/{CLUSTER}/reinstall")] = lambda _body: (
        httpx.Response(
            409,
            json={
                "error": "conflict",
                "description": "Point kubectl at the right cluster.",
            },
        )
    )

    result = run("reconnect", CLUSTER, "--yes")

    assert result.exit_code == 1
    assert arena.paths() == [("POST", f"clusters/{CLUSTER}/reinstall")]
    assert kubernetes.installed == []


def test_a_failed_install_after_connect_registers_says_how_to_finish(
    arena: FakeArena,
    kubernetes: Kubernetes,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        cli_cluster,
        "run_preflight",
        lambda *_: [PreflightCheck("version", CheckStatus.PASS, "1.33")],
    )
    registered = {**CLUSTER_VIEW, "orgStorage": False, "orgStorageState": "configuring"}
    arena.routes[("POST", "clusters")] = {"cluster": registered, "install": INSTALL}

    result = run("connect", "-f", write(tmp_path, {"name": "acme-gpu"}), "--yes")

    assert result.exit_code == 1
    output = " ".join(result.output.split())
    assert f"arena clusters reconnect {CLUSTER}" in output
    assert (
        "Cluster 'acme-gpu' will become your organization's storage once its agent "
        "connects. Until then, new datasets, runs, and models are stored in Arena "
        "storage." in output
    )


TAKES_STORAGE_ON_THE_CLOUD = (
    "Cluster 'acme-gpu' will become your organization's storage once its operator connects and its "
    "first health report confirms its nodes are on your marketplace's cloud. Until then, new "
    "datasets, runs, and models are stored in Arena storage."
)
TAKES_STORAGE_ONCE_CONNECTED = (
    "Cluster 'acme-gpu' will become your organization's storage once its agent connects. "
    "Until then, new datasets, runs, and models are stored in Arena storage."
)


def connect_with_storage_state(
    arena: FakeArena, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, state: str
) -> Result:
    """``arena clusters connect`` of a cluster that connects while Arena still gives it *state*."""
    monkeypatch.setattr(
        cli_cluster,
        "run_preflight",
        lambda *_: [PreflightCheck("version", CheckStatus.PASS, "1.33")],
    )
    view = {**CLUSTER_VIEW, "orgStorage": False, "orgStorageState": state}
    arena.routes[("POST", "clusters")] = {"cluster": view, "install": INSTALL}
    arena.routes[("POST", f"clusters/{CLUSTER}/install-package")] = package({})
    arena.routes[("GET", f"clusters/{CLUSTER}")] = view
    arena.routes[("GET", f"clusters/{CLUSTER}/resource-classes/suggested")] = {
        "suggestions": []
    }
    return run("connect", "-f", write(tmp_path, {"name": "acme-gpu"}), "--yes")


@pytest.mark.usefixtures("kubernetes")
def test_connect_says_the_storage_moves_once_a_report_confirms_the_nodes_cloud(
    arena: FakeArena, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result = connect_with_storage_state(arena, tmp_path, monkeypatch, "pending_cloud")

    assert result.exit_code == 0, result.output
    output = " ".join(result.output.split())
    assert TAKES_STORAGE_ON_THE_CLOUD in output
    assert "once its agent connects" not in output


@pytest.mark.usefixtures("kubernetes")
def test_a_failed_install_says_the_storage_waits_for_the_nodes_cloud(
    arena: FakeArena, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No install package route, so the install fails after the cluster registers."""
    monkeypatch.setattr(
        cli_cluster,
        "run_preflight",
        lambda *_: [PreflightCheck("version", CheckStatus.PASS, "1.33")],
    )
    view = {**CLUSTER_VIEW, "orgStorage": False, "orgStorageState": "pending_cloud"}
    arena.routes[("POST", "clusters")] = {"cluster": view, "install": INSTALL}

    result = run("connect", "-f", write(tmp_path, {"name": "acme-gpu"}), "--yes")

    assert result.exit_code == 1
    assert TAKES_STORAGE_ON_THE_CLOUD in " ".join(result.output.split())


@pytest.mark.usefixtures("kubernetes")
def test_connect_with_a_storage_state_it_does_not_know_prints_the_connect_notice(
    arena: FakeArena, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Arena can add states, so a version of the CLI older than one still connects."""
    result = connect_with_storage_state(arena, tmp_path, monkeypatch, "a_newer_state")

    assert result.exit_code == 0, result.output
    assert TAKES_STORAGE_ONCE_CONNECTED in " ".join(result.output.split())


def test_create_without_a_terminal_asks_for_yes_before_anything_else(
    arena: FakeArena,
) -> None:
    result = run("create", CLUSTER)

    assert result.exit_code == 1, result.output
    assert NO_TERMINAL in result.output
    assert arena.calls == []


def test_destroy_without_a_terminal_asks_for_yes_before_anything_else(
    arena: FakeArena,
) -> None:
    result = run("destroy", CLUSTER)

    assert result.exit_code == 1, result.output
    assert NO_TERMINAL in result.output
    assert arena.calls == []


def test_destroy_takes_the_cluster_id_and_one_storage_flag() -> None:
    result = run("destroy", "--help")

    assert result.exit_code == 0, result.output
    assert "CLUSTER" in result.output
    assert "--delete-storage" in result.output
    for gone in ("--spec", "--state-dir", "--all", "--delete-storage-project"):
        assert gone not in result.output


@dataclass
class Destroys:
    """What ``destroy`` asked the provisioner to do, and whether it found the state."""

    calls: list[tuple[ClusterSpec, Path, bool]] = field(default_factory=list)
    found_state: bool = True
    # What the cloud says of the data bucket after the destroy.
    bucket_exists: bool = False
    # The cluster's job VMs still in the cloud.
    job_vms: list[str] = field(default_factory=list)


@pytest.fixture
def destroys(
    arena: FakeArena, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Destroys:
    """A provisioner that records destroys, run from an empty folder."""
    seen = Destroys()

    class Provisioner:
        def destroy(
            self,
            spec: ClusterSpec,
            state_dir: Path,
            delete_storage: bool,
            before_teardown: Callable[[], None],
            delete_items: Callable[[], None],
        ) -> provisioner.DestroyResult:
            refuse_destroy_while_job_vms(seen.job_vms, "the project")
            before_teardown()
            delete_items()
            seen.calls.append((spec, state_dir, delete_storage))
            return provisioner.DestroyResult(
                found_state=seen.found_state,
                storage_deleted=delete_storage and not seen.bucket_exists,
            )

    monkeypatch.setattr(cloud, "cluster_provisioner", lambda *_: Provisioner())
    monkeypatch.chdir(tmp_path)
    serve_spec(arena)
    return seen


def test_destroy_reads_the_spec_from_arena_and_keeps_the_storage(
    arena: FakeArena, destroys: Destroys, tmp_path: Path
) -> None:
    arena.routes[("POST", f"clusters/{CLUSTER}/disable")] = {"status": "Disabled"}

    result = run("destroy", CLUSTER, "--yes")

    assert result.exit_code == 0, result.output
    assert "cli-key" not in result.output
    assert arena.paths() == [
        ("GET", f"clusters/{CLUSTER}/provision/spec"),
        ("POST", f"clusters/{CLUSTER}/disable"),
        ("POST", f"clusters/{CLUSTER}/provision/destroyed"),
    ]
    assert arena.calls[-1][3] == {"storageDeleted": False}
    assert (
        "Disabled cluster in Arena; no new workloads will be scheduled on it."
        in result.output
    )
    spec, state_dir, delete_storage = destroys.calls[0]
    assert spec == ClusterSpec.from_dict(NEBIUS_SPEC)
    assert state_dir == tmp_path / f"arena-cluster-{spec.name}" / "terraform"
    assert delete_storage is False
    assert "Kept data bucket 'acme-gpu-0a1b2c3d-data'" in result.output
    assert "Terraform state bucket 'acme-gpu-0a1b2c3d-tfstate'" in result.output


def test_destroy_uses_the_output_dir_create_was_given(
    destroys: Destroys, tmp_path: Path
) -> None:
    out = tmp_path / "run"

    result = run("destroy", CLUSTER, "--output-dir", str(out), "--yes")

    assert result.exit_code == 0, result.output
    assert destroys.calls[0][1] == out / "terraform"


def test_destroy_with_delete_storage_deletes_the_buckets(
    destroys: Destroys,
) -> None:
    result = run("destroy", CLUSTER, "--delete-storage", "--yes")

    assert result.exit_code == 0, result.output
    assert destroys.calls[0][2] is True
    assert "Deleted data bucket 'acme-gpu-0a1b2c3d-data'" in result.output


@pytest.mark.parametrize("delete_storage", [False, True])
def test_destroy_again_disables_and_reports_missing_state(
    arena: FakeArena, destroys: Destroys, delete_storage: bool
) -> None:
    destroys.found_state = False
    flags = ("--delete-storage",) if delete_storage else ()

    result = run("destroy", CLUSTER, *flags, "--yes")

    assert result.exit_code == 0, result.output
    output = " ".join(result.output.split())
    assert "No Terraform state was found for 'acme-gpu-0a1b2c3d'." in output
    assert "Deleted data bucket" not in output
    assert "Kept" not in output
    assert arena.paths().count(("POST", f"clusters/{CLUSTER}/disable")) == 1


def test_delete_storage_without_state_records_the_storage_kept_while_the_bucket_exists(
    arena: FakeArena, destroys: Destroys
) -> None:
    destroys.found_state = False
    destroys.bucket_exists = True
    arena.routes[("POST", f"clusters/{CLUSTER}/provision/destroyed")] = {}

    result = run("destroy", CLUSTER, "--delete-storage", "--yes")

    assert result.exit_code == 0, result.output
    assert arena.calls[-1][:2] == ("POST", f"clusters/{CLUSTER}/provision/destroyed")
    assert arena.calls[-1][3] == {"storageDeleted": False}
    assert ("DELETE", f"clusters/{CLUSTER}") not in arena.paths()
    output = " ".join(result.output.split())
    assert "Data bucket 'acme-gpu-0a1b2c3d-data' still exists" in output
    assert f"rerun 'arena clusters destroy {CLUSTER} --delete-storage'" in output
    assert "Recorded cluster status as Destroyed (storage kept) in Arena." in output


def test_delete_storage_without_state_records_destroyed_once_the_cloud_says_the_bucket_is_gone(
    arena: FakeArena, destroys: Destroys
) -> None:
    destroys.found_state = False
    arena.routes[("POST", f"clusters/{CLUSTER}/provision/destroyed")] = {}
    arena.routes[("DELETE", f"clusters/{CLUSTER}")] = {"outcome": "archived"}

    result = run("destroy", CLUSTER, "--delete-storage", "--yes")

    assert result.exit_code == 0, result.output
    assert arena.paths()[-2:] == [
        ("POST", f"clusters/{CLUSTER}/provision/destroyed"),
        ("DELETE", f"clusters/{CLUSTER}"),
    ]
    assert arena.calls[-2][3] == {"storageDeleted": True}


def test_destroy_without_state_keeping_the_storage_never_says_it_went(
    arena: FakeArena, destroys: Destroys
) -> None:
    destroys.found_state = False
    arena.routes[("POST", f"clusters/{CLUSTER}/provision/destroyed")] = {}

    result = run("destroy", CLUSTER, "--yes")

    assert result.exit_code == 0, result.output
    assert arena.calls[-1][3] == {"storageDeleted": False}


@pytest.mark.parametrize(
    ("status", "error"),
    [
        (409, "The cluster is already disabled."),
        (409, "The cluster is being removed."),
        (404, "Not found."),
    ],
)
def test_destroy_goes_on_when_the_cluster_is_already_disabled_or_removed_in_arena(
    arena: FakeArena, destroys: Destroys, status: int, error: str
) -> None:
    arena.routes[("POST", f"clusters/{CLUSTER}/disable")] = lambda _body: (
        httpx.Response(status, json={"error": "refused", "description": error})
    )

    result = run("destroy", CLUSTER, "--yes")

    assert result.exit_code == 0, result.output
    assert destroys.calls
    assert "Disabled cluster in Arena" not in result.output


LIVE_WORK = (
    "Training runs, evaluations, deployments or dataset imports are still live on "
    "this cluster. Stop them and wait for their machines to be released, then "
    "disable it."
)


def refuse_disable_for_live_work(arena: FakeArena) -> None:
    arena.routes[("POST", f"clusters/{CLUSTER}/disable")] = lambda _body: (
        httpx.Response(
            409, json={"error": "cluster_has_live_work", "description": LIVE_WORK}
        )
    )


def test_destroy_stops_with_arenas_message_when_work_is_live_and_deletes_nothing(
    arena: FakeArena, destroys: Destroys
) -> None:
    refuse_disable_for_live_work(arena)

    result = run("destroy", CLUSTER, "--yes")

    assert result.exit_code == 1
    assert LIVE_WORK in " ".join(result.output.split())
    assert destroys.calls == []
    assert ("POST", f"clusters/{CLUSTER}/provision/destroyed") not in arena.paths()


def test_delete_storage_stops_on_live_work_before_deleting_any_item(
    arena: FakeArena, destroys: Destroys
) -> None:
    arena.routes[("GET", f"clusters/{CLUSTER}/provision/spec")] = spec_view(
        {"count": 1, "live": 1, "items": [LIVE]}
    )
    refuse_disable_for_live_work(arena)

    result = run("destroy", CLUSTER, "--delete-storage", "--yes")

    assert result.exit_code == 1
    assert LIVE_WORK in " ".join(result.output.split())
    assert ("DELETE", f"clusters/{CLUSTER}/stored-items") not in arena.paths()
    assert destroys.calls == []


def test_delete_storage_refuses_while_arena_needs_the_bucket_and_destroy_keeps_it(
    arena: FakeArena, destroys: Destroys
) -> None:
    reason = "Cluster acme-gpu's bucket holds your organization's storage."
    arena.routes[("GET", f"clusters/{CLUSTER}/provision/spec")] = spec_view(
        storage_in_use=reason
    )

    refused = run("destroy", CLUSTER, "--delete-storage", "--yes")

    assert refused.exit_code == 1
    assert reason in " ".join(refused.output.split())
    assert destroys.calls == []

    kept = run("destroy", CLUSTER, "--yes")

    assert kept.exit_code == 0, kept.output
    assert destroys.calls[0][2] is False


LIVE = "dataset 01JF8Z5R2M3N4P5Q6R7S8T9V0A of agent support"
DELETED = (
    "training run 01JF8Z5R2M3N4P5Q6R7S8T9V0B of agent support, deleted, "
    "waiting for its files to be purged"
)


def test_delete_storage_lists_the_buckets_items_deletes_them_then_the_bucket(
    arena: FakeArena, destroys: Destroys
) -> None:
    stored = {"count": 3, "live": 1, "items": [LIVE, DELETED]}
    arena.routes[("GET", f"clusters/{CLUSTER}/provision/spec")] = spec_view(
        stored, "Cluster acme-gpu's bucket holds 1 of your items."
    )
    arena.routes[("DELETE", f"clusters/{CLUSTER}/stored-items")] = {"datasets": 1}
    arena.routes[("POST", f"clusters/{CLUSTER}/provision/destroyed")] = {}
    arena.routes[("DELETE", f"clusters/{CLUSTER}")] = {"outcome": "archived"}

    result = run("destroy", CLUSTER, "--delete-storage", "--yes")

    assert result.exit_code == 0, result.output
    assert arena.paths() == [
        ("GET", f"clusters/{CLUSTER}/provision/spec"),
        ("POST", f"clusters/{CLUSTER}/disable"),
        ("DELETE", f"clusters/{CLUSTER}/stored-items"),
        ("POST", f"clusters/{CLUSTER}/provision/destroyed"),
        ("DELETE", f"clusters/{CLUSTER}"),
    ]
    assert arena.calls[3][3] == {"storageDeleted": True}
    assert destroys.calls[0][2] is True
    output = result.output
    assert (
        "contains 3 organization items that will be deleted with the bucket:" in output
    )
    assert f"  {LIVE}\n  {DELETED}\n  and 1 more" in output
    assert "Recorded cluster status as Destroyed in Arena." in output
    assert "Removed the cluster from Arena." in output


def test_delete_storage_refuses_before_deleting_any_item_while_job_vms_remain(
    arena: FakeArena, destroys: Destroys
) -> None:
    arena.routes[("GET", f"clusters/{CLUSTER}/provision/spec")] = spec_view(
        {"count": 1, "live": 1, "items": [LIVE]}
    )
    destroys.job_vms = ["byoc-job-rwhmh26ytg-head"]

    result = run("destroy", CLUSTER, "--delete-storage", "--yes")

    assert result.exit_code == 1
    assert "Job VMs or reservations still exist in the project" in result.output
    assert "byoc-job-rwhmh26ytg-head" in result.output
    assert arena.paths() == [("GET", f"clusters/{CLUSTER}/provision/spec")]
    assert destroys.calls == []


def test_delete_storage_with_only_deleted_items_deletes_the_bucket_without_asking_arena_to_delete(
    arena: FakeArena, destroys: Destroys
) -> None:
    arena.routes[("GET", f"clusters/{CLUSTER}/provision/spec")] = spec_view(
        {"count": 1, "live": 0, "items": [DELETED]}
    )

    result = run("destroy", CLUSTER, "--delete-storage", "--yes")

    assert result.exit_code == 0, result.output
    assert ("DELETE", f"clusters/{CLUSTER}/stored-items") not in arena.paths()
    assert destroys.calls[0][2] is True
    assert DELETED in result.output


def test_delete_storage_stops_before_terraform_when_arena_still_needs_the_bucket(
    arena: FakeArena, destroys: Destroys
) -> None:
    reason = "Cluster acme-gpu's bucket holds your organization's storage."
    arena.routes[("GET", f"clusters/{CLUSTER}/provision/spec")] = spec_view(
        {"count": 1, "live": 1, "items": [LIVE]}, reason
    )
    arena.routes[("DELETE", f"clusters/{CLUSTER}/stored-items")] = lambda _body: (
        httpx.Response(409, json={"error": "conflict", "description": reason})
    )

    result = run("destroy", CLUSTER, "--delete-storage", "--yes")

    assert result.exit_code == 1
    assert reason in " ".join(result.output.split())
    assert destroys.calls == []


@pytest.mark.parametrize("stage", ["disable", "record", "remove"])
@pytest.mark.parametrize("stays_busy", [False, True])
def test_destroy_retries_a_busy_cluster_before_continuing(
    arena: FakeArena, destroys: Destroys, stage: str, stays_busy: bool
) -> None:
    disable = ("POST", f"clusters/{CLUSTER}/disable")
    record = ("POST", f"clusters/{CLUSTER}/provision/destroyed")
    remove = ("DELETE", f"clusters/{CLUSTER}")
    busy = {"disable": disable, "record": record, "remove": remove}[stage]
    arena.routes.update({disable: {}, record: {}, remove: {}})

    def answer(_body: object) -> httpx.Response:
        if stays_busy or arena.paths().count(busy) == 1:
            return httpx.Response(
                409, json={"error": "cluster_busy", "description": "Busy, try again."}
            )
        return httpx.Response(200, json={})

    arena.routes[busy] = answer
    result = run("destroy", CLUSTER, "--delete-storage", "--yes")

    paths = arena.paths()
    assert 1 < paths.count(busy) <= 5
    if stays_busy:
        assert result.exit_code == 1, result.output
        assert "try again" in result.output
        assert paths[-1] == busy
        assert "Removed the cluster from Arena" not in result.output
        if stage == "disable":
            assert not destroys.calls
    else:
        assert result.exit_code == 0, result.output
        assert paths[-1] == remove
        assert len(destroys.calls) == 1
        assert "Removed the cluster from Arena" in result.output


def test_a_refused_destroy_record_is_printed_after_the_cloud_is_gone(
    arena: FakeArena, destroys: Destroys
) -> None:
    arena.routes[("POST", f"clusters/{CLUSTER}/provision/destroyed")] = lambda _b: (
        httpx.Response(
            409,
            json={"error": "conflict", "description": "The cluster is being removed."},
        )
    )

    result = run("destroy", CLUSTER, "--yes")

    assert result.exit_code == 0, result.output
    assert (
        "Arena did not record cluster destruction: The cluster is being removed."
        in (result.output)
    )


def test_destroy_prompt_names_what_goes_and_what_is_kept() -> None:
    spec = ClusterSpec.from_dict(NEBIUS_SPEC)

    kept = cloud.destroy_prompt(spec, delete_storage=False)
    deleted = cloud.destroy_prompt(spec, delete_storage=True)

    assert "'acme-gpu-0a1b2c3d-data' and" in kept
    assert "will be retained" in kept
    assert "force-delete" in deleted
    assert "'acme-gpu-0a1b2c3d-data'" in deleted
    assert "'acme-gpu-0a1b2c3d-tfstate'" in deleted
    assert "storage project 'acme-gpu-0a1b2c3d-storage'" in deleted
    assert "listed above" not in deleted
    assert "including the 3 items listed above" in cloud.destroy_prompt(
        spec, delete_storage=True, items=3
    )


def test_destroy_refuses_a_cluster_arena_did_not_create(
    arena: FakeArena, destroys: Destroys
) -> None:
    arena.routes[("GET", f"clusters/{CLUSTER}/provision/spec")] = lambda _body: (
        httpx.Response(
            404,
            json={
                "error": "not_found",
                "description": "Arena doesn't create this cluster in a cloud account.",
            },
        )
    )

    result = run("destroy", CLUSTER, "--yes")

    assert result.exit_code != 0
    assert "doesn't create this cluster" in result.output
    assert destroys.calls == []


def test_create_refuses_a_removed_cluster_before_terraform(
    arena: FakeArena, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cloud, "require_install_tools", lambda: None)
    monkeypatch.setattr(
        cloud,
        "provisioner_for",
        lambda *_: pytest.fail("a removed cluster is not created again"),
    )
    serve_spec(arena)

    result = run("create", CLUSTER, "--yes")

    assert result.exit_code != 0
    assert arena.paths() == [("GET", f"clusters/{CLUSTER}")]


def test_create_asks_for_an_upgrade_when_the_spec_has_a_field_it_does_not_know(
    arena: FakeArena, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MKT39t (docs/design/mkt39t-trace-disk-zone.md) promise 11."""
    monkeypatch.setattr(cloud, "require_install_tools", lambda: None)
    monkeypatch.setattr(
        cloud,
        "provisioner_for",
        lambda *_: pytest.fail("a spec this CLI can't read reaches no cloud"),
    )
    arena.routes[("GET", f"clusters/{CLUSTER}")] = {
        **CLUSTER_VIEW,
        "provider": "aws",
        "status": "Pending",
    }
    aws = {**AWS_SPEC["aws"], "from_a_later_release": True}
    serve_spec(arena, {**AWS_SPEC, "aws": aws})

    result = run("create", CLUSTER, "--yes")

    assert result.exit_code == 1
    assert (
        "Arena returned a cluster spec that this CLI cannot parse. Upgrade the "
        "Arena CLI and rerun the command:"
    ) in " ".join(result.output.split())
    assert {method for method, _ in arena.paths()} == {"GET"}


@pytest.mark.parametrize(
    ("checks", "code"),
    [
        ([PreflightCheck("version", CheckStatus.PASS, "1.33")], 0),
        ([PreflightCheck("version", CheckStatus.FAIL, "1.20")], 1),
    ],
)
def test_preflight_exits_non_zero_on_a_failed_check(
    kubernetes: Kubernetes,
    monkeypatch: pytest.MonkeyPatch,
    checks: list[PreflightCheck],
    code: int,
) -> None:
    ran: list[tuple[Any, ...]] = []

    def checks_of(*args: object) -> list[PreflightCheck]:
        ran.append(args)
        return checks

    monkeypatch.setattr(cli_cluster, "run_preflight", checks_of)

    result = run("preflight", "--reinstall")

    assert result.exit_code == code, result.output
    assert ran[0][2] == "arena-byoc-agent"


def test_help_lists_the_v2_commands_and_none_of_the_removed_ones() -> None:
    result = run("--help")

    assert result.exit_code == 0
    listed = {
        line.split()[0] for line in result.output.splitlines() if line.startswith("  ")
    }
    assert {
        "connect",
        "create",
        "upgrade",
        "reconnect",
        "credential",
        "classes",
        "outputs",
        "reservations",
        "regions",
        "remove",
        "destroy",
    } <= listed
    removed = {
        "provision",
        "generate-spec",
        "plan",
        "register-classes",
        "smoke",
        "rotate-token",
        "unregister",
        "manifest",
        "token",
        "revoke-token",
        "status",
        "storage",
    }
    assert not removed & listed


def test_the_singular_cluster_group_is_gone() -> None:
    result = CliRunner().invoke(main, ["cluster", "--help"])

    assert result.exit_code == 2


def without_a_provisioner(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Put a kubectl on PATH that finds nothing, and a Nebius CLI that refuses to run."""
    programs = tmp_path / "bin"
    programs.mkdir()
    for name, script in {"kubectl": "", "nebius": "exit 1\n"}.items():
        (programs / name).write_text(f"#!/bin/sh\n{script}")
        (programs / name).chmod(0o755)
    monkeypatch.setenv("PATH", str(programs))
    monkeypatch.setenv("NEBIUS_CLI", str(programs / "nebius"))


def cluster_outputs(tmp_path: Path, **extra: Any) -> ClusterOutputs:
    """What provisioning made, with the kubeconfig under *tmp_path*."""
    return ClusterOutputs(
        cluster_name="acme-gpu-0a1b2c3d",
        context="ctx",
        kubeconfig_path=tmp_path / "kubeconfig",
        storage_access_key_id="k",
        storage_secret_access_key="s",
        worker_node_group_ids={},
        **extra,
    )


@pytest.mark.parametrize(
    ("role", "raw_spec", "flags", "edgeless"),
    [
        ("both", NEBIUS_SPEC, (), False),
        ("training", NEBIUS_SPEC, (), False),
        ("both", AWS_SPEC, ("--module-version", "2.5.0"), True),
    ],
    ids=["both", "training", "module-without-edge-node"],
)
def test_create_provisions_then_installs_with_a_fresh_token_and_waits(
    arena: FakeArena,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    role: str,
    raw_spec: dict[str, Any],
    flags: tuple[str, ...],
    edgeless: bool,
) -> None:
    outputs = cluster_outputs(
        tmp_path, gateway_api_parent_refs=[{"name": "arena", "namespace": "arena"}]
    )
    provisioned: list[ClusterSpec] = []

    class Provisioner:
        def provision(self, spec: ClusterSpec, **_: object) -> ClusterOutputs:
            provisioned.append(spec)
            return outputs

    without_a_provisioner(tmp_path, monkeypatch)
    installed: list[Path] = []
    monkeypatch.setattr(cloud, "provisioner_for", lambda *_: Provisioner())
    monkeypatch.setattr(cloud, "read_cluster_uid", lambda _kubeconfig: UID)
    monkeypatch.setattr(
        cloud,
        "kubernetes_version_check",
        lambda _env: PreflightCheck("kubernetes_version", CheckStatus.PASS, "1.33"),
    )
    monkeypatch.setattr(cloud, "require_install_tools", lambda: None)
    monkeypatch.setattr(
        "agilerl.byoc.operator.install_operator",
        lambda root, _kubeconfig: installed.append(root),
    )
    monkeypatch.setattr("agilerl.byoc.operator.POLL_SECONDS", 0)
    pending = {
        **CLUSTER_VIEW,
        "role": role,
        "status": "Pending",
        "operator": {"offline": True},
    }
    statuses = iter(
        [
            pending,
            pending,
            pending,
            {**CLUSTER_VIEW, "orgStorage": True, "orgStorageState": "ready"},
        ]
    )
    monkeypatch.setattr(cloud, "with_quota_regions", lambda _api, spec, _cluster: spec)
    serve_spec(arena, raw_spec)
    arena.routes[("GET", f"clusters/{CLUSTER}")] = lambda _body: httpx.Response(
        200, json=next(statuses)
    )
    arena.routes[("POST", f"clusters/{CLUSTER}/provision/install")] = {
        "enrollmentToken": {"id": "tok", "token": "tok.secret"},
        "install": {
            **INSTALL,
            "installSecrets": {"secrets/cluster-token": "tok.secret"},
        },
    }
    arena.routes[("POST", f"clusters/{CLUSTER}/install-package")] = package(
        {"secrets/cluster-token": "tok.secret"}
    )
    out = tmp_path / "out"

    result = run("create", CLUSTER, "--yes", *flags, "--output-dir", str(out))

    assert result.exit_code == 0, result.output
    edge_note = (
        "Cluster module aws 2.5.0 does not provision an edge node (use 2.6.0 or "
        "later for edge support), so the edge installed with the operator has no "
        "node to schedule on"
    )
    assert (edge_note in result.output) is edgeless
    assert "tok.secret" not in result.output
    assert provisioned[0].name == raw_spec["name"]
    assert provisioned[0].role == role
    saved = ClusterSpec.from_dict(yaml.safe_load((out / "cluster.yaml").read_text()))
    assert saved.role == role
    install = next(
        call for call in arena.calls if call[1].endswith("provision/install")
    )
    assert install[3] == {
        "gatewayApiParentRefs": [{"name": "arena", "namespace": "arena"}],
        "kubeSystemUid": UID,
    }
    assert len(installed) == 1
    assert not (out / "arena-byoc-install").exists(), "the token stays off disk"
    assert "is Connected" in result.output
    assert "is your organization's storage cluster. New datasets" in result.output
    assert f"arena clusters destroy {CLUSTER}" in result.output


def create_until_install(
    arena: FakeArena,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    install: Callable[[httpx.Request], httpx.Response],
) -> Result:
    """Run create on the Nebius cluster, Terraform done, and *install* answering the install request."""
    outputs = cluster_outputs(tmp_path)

    class Provisioner:
        def provision(self, _spec: ClusterSpec, **_: object) -> ClusterOutputs:
            return outputs

    monkeypatch.setattr(cloud, "provisioner_for", lambda *_: Provisioner())
    monkeypatch.setattr(cloud, "read_cluster_uid", lambda _kubeconfig: UID)
    monkeypatch.setattr(
        cloud,
        "kubernetes_version_check",
        lambda _env: PreflightCheck("kubernetes_version", CheckStatus.PASS, "1.33"),
    )
    monkeypatch.setattr(cloud, "require_install_tools", lambda: None)
    serve_spec(arena)
    arena.routes[("GET", f"clusters/{CLUSTER}")] = {
        **CLUSTER_VIEW,
        "status": "Pending",
        "operator": {"offline": True},
    }
    handle = arena.handle

    def answer(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("provision/install"):
            return install(request)
        return handle(request)

    monkeypatch.setattr(arena, "handle", answer)
    return run("create", CLUSTER, "--yes", "--output-dir", str(tmp_path / "out"))


NO_REGISTRY_LOGIN = httpx.Response(
    502,
    json={
        "error": "image_pull_credential_unavailable",
        "description": "could not get a registry login for the cluster: "
        "ECR GetAuthorizationToken failed",
    },
)


@pytest.mark.parametrize(
    ("answer", "resumable"),
    [
        (NO_REGISTRY_LOGIN, True),
        (httpx.Response(403, json={"error": "forbidden", "description": "No."}), False),
    ],
    ids=["arena-failed", "refused"],
)
def test_create_says_to_run_again_when_arena_fails_to_issue_the_install(
    arena: FakeArena,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    answer: httpx.Response,
    resumable: bool,
) -> None:
    result = create_until_install(arena, tmp_path, monkeypatch, lambda _request: answer)

    assert result.exit_code == 1
    hint = f"Rerun 'arena clusters create {CLUSTER}' to complete setup."
    assert (hint in " ".join(result.output.split())) is resumable


def test_create_waits_out_arenas_registry_login_retries(
    arena: FakeArena, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    timeouts: list[dict[str, float]] = []

    def install(request: httpx.Request) -> httpx.Response:
        timeouts.append(request.extensions["timeout"])
        return NO_REGISTRY_LOGIN

    create_until_install(arena, tmp_path, monkeypatch, install)

    assert timeouts[0]["read"] == REGISTRY_LOGIN_TIMEOUT_SECONDS


# The Nebius release this CLI bundles, its first whose nodes are not tenant admins.
NEBIUS_BUNDLED = "1.5.0"
UPGRADE = f"This upgrades the cluster module from nebius 1.2.0 to {NEBIUS_BUNDLED}."


def module_pin(state_dir: Path, provider: str, version: str) -> None:
    """Pin the *provider* module at *version* beside *state_dir*."""
    name, contract = f"arena-cluster-{provider}", f"{provider}.v1"
    write_module_pin(state_dir, ModulePin(name, version, "sha256:x", contract, ()))


def create_connected(
    arena: FakeArena,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    install_edge: Callable[[Any, str, Path], None],
    role: str = "both",
    *flags: str,
    pinned: str | None = "1.2.0",
    raw_spec: dict[str, Any] = NEBIUS_SPEC,
) -> tuple[Result, list[tuple[str | None, bool]]]:
    """Run create on the connected cluster of *raw_spec*, its module pinned to *pinned*.

    Without ``--yes`` in *flags*, a person at a terminal answers yes.

    :return: The result, and each Terraform run's module release and whether
        it stops on a plan that deletes or replaces a resource.
    """
    out = tmp_path / "out"
    if pinned is not None:
        module_pin(out / "terraform", raw_spec["provider"], pinned)
    outputs = cluster_outputs(tmp_path)
    runs: list[tuple[str | None, bool]] = []

    @dataclass
    class Provisioner:
        version: str | None

        def provision(
            self, _spec: ClusterSpec, stop_on_delete: bool, **_: object
        ) -> ClusterOutputs:
            runs.append((self.version, stop_on_delete))
            return outputs

    without_a_provisioner(tmp_path, monkeypatch)
    monkeypatch.setattr(
        cloud, "provisioner_for", lambda version, _modules: Provisioner(version)
    )
    monkeypatch.setattr(cloud, "require_install_tools", lambda: None)
    monkeypatch.setattr(cloud, "install_or_upgrade_edge", install_edge)
    monkeypatch.setattr("agilerl.cli_common.is_interactive", lambda: True)
    monkeypatch.setattr(cloud, "with_quota_regions", lambda _api, spec, _cluster: spec)
    serve_spec(arena, raw_spec)
    arena.routes[("GET", f"clusters/{CLUSTER}")] = {**CLUSTER_VIEW, "role": role}
    result = run("create", CLUSTER, *flags, "--output-dir", str(out), stdin="y\n")
    return result, runs


@pytest.mark.parametrize("role", ["both", "inference", "training"])
def test_create_on_a_connected_cluster_installs_a_missing_edge_and_no_operator(
    arena: FakeArena,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    role: str,
) -> None:
    edges: list[tuple[str, Path]] = []

    result, runs = create_connected(
        arena,
        tmp_path,
        monkeypatch,
        lambda _client, cluster_id, path: edges.append((cluster_id, path)),
        role,
        "--yes",
    )

    assert result.exit_code == 0, result.output
    assert runs == [(NEBIUS_BUNDLED, True)], "the implicit upgrade stops on deletes"
    before_terraform = result.output.split("Creating")[0]
    assert UPGRADE in before_terraform, "--yes prints the upgrade first"
    serves = role != "training"
    assert edges == ([(CLUSTER, tmp_path / "kubeconfig")] if serves else [])
    assert ("POST", f"clusters/{CLUSTER}/provision/install") not in arena.paths()
    assert "already connected" in result.output


@pytest.mark.parametrize("raw_spec", [AWS_SPEC, GCP_SPEC], ids=["aws", "gcp"])
def test_a_training_cluster_on_another_cloud_stays_on_its_pinned_release(
    arena: FakeArena,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    raw_spec: dict[str, Any],
) -> None:
    result, runs = create_connected(
        arena,
        tmp_path,
        monkeypatch,
        lambda *_: None,
        "training",
        "--yes",
        raw_spec=raw_spec,
    )

    assert result.exit_code == 0, result.output
    assert runs == [("1.2.0", False)]
    assert "module" not in result.output.split("Creating")[0]
    assert ("GET", f"clusters/{CLUSTER}/operator-upgrade") not in arena.paths()


@pytest.mark.parametrize("role", ["both", "training"])
def test_the_create_question_names_the_module_upgrade(
    arena: FakeArena, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, role: str
) -> None:
    result, runs = create_connected(arena, tmp_path, monkeypatch, lambda *_: None, role)

    assert result.exit_code == 0, result.output
    assert runs == [(NEBIUS_BUNDLED, True)]
    question = (
        f"{UPGRADE} Create nebius cluster {NEBIUS_SPEC['name']!r} in your cloud "
        "account? [y/N]: y"
    )
    assert question in result.output
    assert result.output.count(UPGRADE) == 1, "asked, not printed as well"


def test_create_without_a_pin_applies_the_bundled_release(
    arena: FakeArena, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result, runs = create_connected(
        arena, tmp_path, monkeypatch, lambda *_: None, "both", "--yes", pinned=None
    )

    assert result.exit_code == 0, result.output
    assert runs == [(NEBIUS_BUNDLED, False)]


def test_an_upgrade_named_with_module_version_applies_after_the_question(
    arena: FakeArena, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result, runs = create_connected(
        arena,
        tmp_path,
        monkeypatch,
        lambda *_: None,
        "both",
        "--module-version",
        NEBIUS_BUNDLED,
    )

    assert result.exit_code == 0, result.output
    assert f"{UPGRADE} Create nebius cluster" in result.output
    assert runs == [(NEBIUS_BUNDLED, False)]


def test_a_module_release_without_the_edge_node_skips_the_edge(
    arena: FakeArena, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    edges: list[str] = []

    result, runs = create_connected(
        arena,
        tmp_path,
        monkeypatch,
        lambda _client, cluster_id, _path: edges.append(cluster_id),
        "both",
        "--yes",
        "--module-version",
        "2.5.0",
        raw_spec=AWS_SPEC,
    )

    assert result.exit_code == 0, result.output
    assert runs == [("2.5.0", False)]
    assert edges == []
    assert "Cluster module aws 2.5.0 does not provision an edge node" in result.output


def assert_release_refused(world: World, result: Result) -> None:
    """The command names both releases and stops before Terraform."""
    assert result.exit_code != 0
    assert "1.4.1" in result.output
    assert "1.5.0" in result.output
    assert [each for each in world.commands if each.startswith("terraform")] == []


@pytest.mark.parametrize("pinned", [None, "1.4.1"], ids=["new", "pinned"])
def test_create_refuses_a_module_version_whose_nodes_are_tenant_admins(
    world: World, pinned: str | None
) -> None:
    world.old_cluster(pinned)
    before = world.cloud()

    result = world.create("--module-version", "1.4.1")

    assert_release_refused(world, result)
    assert world.cloud() == before


def test_create_refuses_a_spec_whose_module_makes_nodes_tenant_admins(
    world: World,
) -> None:
    world.old_cluster(None)
    world.raw_spec["module_version"] = "1.4.1"
    before = world.cloud()

    result = world.create()

    assert_release_refused(world, result)
    assert world.cloud() == before


@pytest.mark.parametrize("flags", [(), ("--module-version", "1.4.1")])
def test_create_refuses_a_catalogues_release_whose_nodes_are_tenant_admins(
    world: World, flags: tuple[str, ...]
) -> None:
    world.old_cluster(None)
    before = world.cloud()

    result = world.create(*flags, *catalogue(world, "1.4.1"))

    assert_release_refused(world, result)
    assert world.cloud() == before


@pytest.mark.parametrize(
    ("pinned", "spec_version", "flags"),
    [
        ("1.4.1", None, ()),
        (None, "1.4.1", ()),
        (None, None, ("--module-version", "1.4.1")),
    ],
    ids=["pinned", "spec", "module-version"],
)
def test_create_runs_an_older_nebius_release_on_a_cluster_arena_hosts(
    arena: FakeArena,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    pinned: str | None,
    spec_version: str | None,
    flags: tuple[str, ...],
) -> None:
    hosted = {
        **NEBIUS_SPEC,
        "values": {"byoc_scope": "platform", "placement": "ephemeral"},
        "module_version": spec_version,
    }

    result, runs = create_connected(
        arena,
        tmp_path,
        monkeypatch,
        lambda *_: None,
        "both",
        "--yes",
        *flags,
        pinned=pinned,
        raw_spec=hosted,
    )

    assert result.exit_code == 0, result.output
    assert runs == [("1.4.1", False)]


LIVE_WORK_REFUSAL = (
    "Active workloads are running on this cluster (such as a training run, "
    "evaluation, deployment, or dataset import). This upgrade restarts the "
    "provisioner that manages their VMs. Rerun the upgrade once those workloads "
    "have finished."
)


@pytest.mark.parametrize(
    ("pinned", "flags"),
    [("1.4.1", ()), ("1.4.1", ("--module-version", "1.5.0")), (None, ())],
    ids=["upgrade", "module-version", "a-new-machine"],
)
def test_live_work_stops_an_upgrade_with_access_to_move_before_any_change(
    world: World, pinned: str | None, flags: tuple[str, ...]
) -> None:
    world.old_cluster(pinned)
    world.live_work = True
    before = world.cloud()

    result = world.create(*flags)

    assert result.exit_code != 0
    assert LIVE_WORK_REFUSAL in " ".join(result.output.split())
    assert world.cloud() == before


def unreachable() -> httpx.Response:
    """Arena's connection drops."""
    msg = "connection refused"
    raise httpx.ConnectError(msg)


@pytest.mark.parametrize(
    "failure",
    [
        lambda: httpx.Response(503, json={"error": "unavailable"}),
        lambda: httpx.Response(200, json={"target": {}}),
        unreachable,
    ],
    ids=["refused", "no-answer-in-the-reply", "unreachable"],
)
def test_an_upgrade_stops_when_arena_cannot_say_whether_work_is_live(
    world: World, failure: Callable[[], httpx.Response]
) -> None:
    world.old_cluster()
    world.live_work_failure = failure
    before = world.cloud()

    result = world.create()

    assert world.live_work_asked == 1
    assert result.exit_code != 0
    assert world.cloud() == before
    pin = world.pin()
    assert pin is not None
    assert pin.version == "1.4.1"


def test_a_cluster_with_nothing_to_move_never_asks_about_live_work(
    world: World,
) -> None:
    world.old_cluster()
    first = world.create()
    assert first.exit_code == 0, first.output
    assert world.live_work_asked == 1
    world.live_work = True

    result = world.create()

    assert result.exit_code == 0, result.output
    assert world.live_work_asked == 1


@pytest.mark.parametrize(
    ("pinned", "version", "said"),
    [
        ("1.2.0", NEBIUS_BUNDLED, UPGRADE),
        ("1.4.0", "1.4.0", None),
        ("1.4.0", None, None),
        (
            "1.4.0",
            "1.3.0",
            "This downgrades the cluster module from nebius 1.4.0 to 1.3.0.",
        ),
        (None, "1.4.0", "This applies cluster module nebius 1.4.0."),
        (
            None,
            None,
            "This applies the latest nebius cluster module from the catalog.",
        ),
    ],
)
def test_the_module_release_is_named(
    pinned: str | None, version: str | None, said: str | None
) -> None:
    assert cloud.module_release_sentence("nebius", pinned, version) == said


def test_a_refused_edge_install_says_the_cloud_part_is_done(
    arena: FakeArena, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(_client: Any, _cluster_id: str, _path: Path) -> None:
        refused = "Cluster acme-gpu has no provisioner name prefix."
        raise ArenaConflictError(refused, 409)

    result, _ = create_connected(arena, tmp_path, monkeypatch, refuse)

    assert result.exit_code == 1
    output = " ".join(result.output.split())
    assert (
        f"Terraform updated cluster {NEBIUS_SPEC['name']!r}, but the edge was not "
        "installed. Resolve the error and rerun this command."
    ) in output
    assert "has no provisioner name prefix." in output


def test_create_stops_before_installing_on_a_kubernetes_arena_would_refuse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    refused = PreflightCheck(
        "kubernetes_version",
        CheckStatus.FAIL,
        "Kubernetes 1.29",
        "Upgrade the cluster to Kubernetes 1.30 or later. Arena refuses an older cluster.",
    )
    monkeypatch.setattr(cloud, "kubernetes_version_check", lambda _env: refused)

    with pytest.raises(click.ClickException) as raised:
        cloud.require_supported_kubernetes(tmp_path / "kubeconfig")

    assert raised.value.message == (
        "Kubernetes 1.29. Upgrade the cluster to Kubernetes 1.30 or later. Arena "
        "refuses an older cluster."
    )


def create_with_terraform_failing_at(
    failing: str,
    arena: FakeArena,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[Result, list[str]]:
    """Run create on the Nebius cluster, its real provisioner and Terraform runner.

    Only the cloud is faked: the provider, state setup and the ``terraform``
    process. The process exits 1 on the subcommand *failing*.

    :return: The result, and every Terraform subcommand that ran.
    """
    ran: list[str] = []

    def terraform(argv: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        ran.append(argv[1])
        return subprocess.CompletedProcess(
            argv, 1 if argv[1] == failing else 0, stdout="", stderr=""
        )

    class Runner(TerraformRunner):
        def initialize(self, *_: object) -> None:
            ran.append("init")

        def adopt_resources(self, *_: object) -> None:
            ran.append("adopt")

    class Provider(NebiusProvider):
        def prepare(self, spec: ClusterSpec, **_: object) -> tuple[ClusterSpec, Path]:
            return spec, tmp_path

        def import_ids(self, _query: object) -> dict[str, str]:
            return {}

        def install_cni(self, _query: object) -> None:
            return None

    monkeypatch.setattr(provisioner, "get_provider", lambda _name: Provider())
    monkeypatch.setattr(
        cloud,
        "provisioner_for",
        lambda _version, _modules: ClusterProvisioner(runner=Runner(run=terraform)),
    )
    monkeypatch.setattr(cloud, "require_install_tools", lambda: None)
    serve_spec(arena)
    arena.routes[("GET", f"clusters/{CLUSTER}")] = CLUSTER_VIEW
    result = run("create", CLUSTER, "--yes", "--output-dir", str(tmp_path / "out"))
    return result, ran


def test_a_failed_apply_says_the_cluster_may_be_billing_and_how_to_finish_or_remove_it(
    arena: FakeArena, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result, ran = create_with_terraform_failing_at(
        "apply", arena, tmp_path, monkeypatch
    )

    output = " ".join(result.output.split())
    assert result.exit_code != 0
    assert "terraform apply" in output, "Terraform's own failure is kept"
    assert (
        "The cluster may be partially provisioned and incurring cloud charges. "
        f"Resolve the issue and run 'arena clusters create {CLUSTER}' to resume, or "
        f"'arena clusters destroy {CLUSTER}' to tear it down."
    ) in output
    assert "destroy" not in ran, "a failed create leaves the cluster alone"


def test_a_failed_plan_keeps_its_error_and_says_nothing_about_billing(
    arena: FakeArena, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result, ran = create_with_terraform_failing_at("plan", arena, tmp_path, monkeypatch)

    output = " ".join(result.output.split())
    assert result.exit_code != 0
    assert "terraform plan" in output
    assert "cloud charges" not in output
    assert "partially provisioned" not in output
    assert "apply" not in ran, "nothing is applied after a failed plan"


def test_providers_prints_every_cloud_the_api_lists(arena: FakeArena) -> None:
    listed = [
        {
            "provider": provider,
            "regions": [{"name": region, "defaultGpuInstanceType": machine}],
            "gpuInstanceTypes": [],
            "defaultGpuInstanceType": None,
            "jobVmCacheDiskGib": 750,
        }
        for provider, region, machine in [
            ("nebius", "eu-north1", "gpu-h100-sxm/1gpu-16vcpu-200gb"),
            ("aws", "eu-west-2", "g6.12xlarge"),
            ("gcp", "europe-west4", "g2-standard-8"),
            ("azure", "eastus2", "Standard_NC40ads_H100_v5"),
        ]
    ]
    arena.routes[("GET", "clusters/providers")] = listed

    result = CliRunner().invoke(main, ["--json", "clusters", "providers"])

    assert result.exit_code == 0, result.output
    assert json.loads(result.output) == listed


# Control characters in what the commands say (docs/design/af14-760-cli-output.md, "MR 3 in detail").

RAW_CLUSTER = {**CLUSTER_VIEW, "name": RAW}
RECONNECTED = {**RAW_CLUSTER, "tokens": [{"id": "tok-3", "supersededBy": "tok-4"}]}


def serve_connect(arena: FakeArena, view: dict[str, Any]) -> None:
    """Arena registers or reinstalls the cluster, which then reads ``view``."""
    arena.routes |= {
        ("POST", "clusters"): {**registered(), "cluster": view},
        ("POST", f"clusters/{CLUSTER}/reinstall"): reinstalled("tok-3.secret"),
        ("POST", f"clusters/{CLUSTER}/install-package"): package(
            {"secrets/cluster-token": "tok-3.secret"}
        ),
        ("GET", f"clusters/{CLUSTER}"): view,
        ("GET", f"clusters/{CLUSTER}/resource-classes/suggested"): {"suggestions": []},
    }


@pytest.fixture
def passing_preflight(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every check of the Kubernetes cluster passes."""
    monkeypatch.setattr(
        cli_cluster,
        "run_preflight",
        lambda *_: [PreflightCheck("version", CheckStatus.PASS, "1.33")],
    )


@pytest.mark.usefixtures("kubernetes", "passing_preflight")
@pytest.mark.parametrize("command", ["connect", "reconnect"])
def test_control_characters_in_a_connected_clusters_name_print_as_escapes(
    arena: FakeArena, tmp_path: Path, command: str
) -> None:
    serve_connect(arena, RECONNECTED)
    file = write(tmp_path, {"name": "acme-gpu"})
    args = ["-f", file] if command == "connect" else [CLUSTER]

    result = run(command, *args, "--yes")

    assert result.exit_code == 0, result.output
    assert ESCAPED in result.stdout
    assert "\x07" not in result.output


@pytest.mark.usefixtures("kubernetes", "passing_preflight")
def test_connect_as_json_prints_no_link(arena: FakeArena, tmp_path: Path) -> None:
    serve_connect(arena, RECONNECTED)
    file = write(tmp_path, {"name": "acme-gpu"})

    result = CliRunner().invoke(
        main, ["--json", "clusters", "connect", "-f", file, "--yes"]
    )

    assert result.exit_code == 0, result.output
    assert "Open: " not in result.output


@pytest.mark.usefixtures("kubernetes", "passing_preflight")
def test_control_characters_in_a_class_connect_suggests_print_as_escapes(
    arena: FakeArena, tmp_path: Path
) -> None:
    serve_connect(arena, RECONNECTED | {"name": "acme-gpu"})
    arena.routes |= {
        ("GET", f"clusters/{CLUSTER}/resource-classes/suggested"): {
            "suggestions": [{"name": RAW, "description": RAW, "shape": "h100x8"}]
        },
        ("POST", f"clusters/{CLUSTER}/resource-classes"): CLASS_VIEW,
    }

    result = run("connect", "-f", write(tmp_path, {"name": "acme-gpu"}), "--yes")

    assert result.exit_code == 0, result.output
    assert result.stdout.count(ESCAPED) == 2
    assert "\x07" not in result.output


@pytest.mark.usefixtures("kubernetes")
def test_control_characters_in_why_arena_refused_a_cluster_print_as_escapes(
    arena: FakeArena,
) -> None:
    serve_connect(arena, {**RECONNECTED, "status": "Unsupported", "lastError": RAW})

    result = run("reconnect", CLUSTER, "--yes")

    assert result.exit_code == 1
    assert ESCAPED in result.stderr
    assert "\x07" not in result.output


@pytest.mark.usefixtures("kubernetes", "passing_preflight")
def test_control_characters_in_the_last_error_of_a_cluster_that_never_connects_print_as_escapes(
    arena: FakeArena, tmp_path: Path
) -> None:
    serve_connect(arena, {**CLUSTER_VIEW, "status": "Disconnected", "lastError": RAW})
    file = write(tmp_path, {"name": "acme-gpu"})

    result = run("connect", "-f", file, "--wait-timeout", "0", "--yes")

    assert result.exit_code == 1
    assert "did not connect within 0s" in " ".join(result.stderr.split())
    assert ESCAPED in result.stderr
    assert "\x07" not in result.output


def test_control_characters_in_a_renewed_clusters_name_print_as_escapes(
    arena: FakeArena,
) -> None:
    arena.routes[("POST", f"clusters/{CLUSTER}/credential/renewal")] = RAW_CLUSTER

    result = run("credential", "renew", CLUSTER, "--yes")

    assert result.exit_code == 0, result.output
    assert ESCAPED in result.stdout
    assert "\x07" not in result.output


def test_control_characters_in_an_upgrades_chart_and_roles_print_as_escapes(
    arena: FakeArena,
) -> None:
    upgrade = {
        **OPERATOR_UPGRADE,
        "reported": {"chart_version": RAW},
        "target": {"chart_version": RAW},
        "needsClusterAdmin": True,
        "rbacDiff": [
            {"clusterRole": RAW, "kind": "Role", "added": [GRANT], "removed": []}
        ],
    }
    arena.routes |= {
        ("GET", f"clusters/{CLUSTER}"): CLUSTER_VIEW,
        ("GET", f"clusters/{CLUSTER}/operator-upgrade"): upgrade,
        ("POST", f"clusters/{CLUSTER}/operator-upgrade"): upgrade,
    }

    result = run("upgrade", CLUSTER, "--yes", "--rbac-applied")

    assert result.exit_code == 0, result.output
    lines = result.stdout.splitlines()
    assert f"Operator chart {ESCAPED} -> {ESCAPED}" in lines
    assert f"RBAC {ESCAPED} Role: +1 -0 grants" in lines
    assert ESCAPED in lines[-1]


@pytest.mark.parametrize(
    ("reported", "step"),
    [("1.1.2" + RAW, "already running"), ("1.0.0", "a cluster admin upgrade it")],
    ids=["already there", "can't upgrade"],
)
def test_control_characters_in_a_chart_not_upgraded_to_print_as_escapes(
    arena: FakeArena, reported: str, step: str
) -> None:
    arena.routes |= {
        ("GET", f"clusters/{CLUSTER}"): CLUSTER_VIEW,
        ("GET", f"clusters/{CLUSTER}/operator-upgrade"): {
            **OPERATOR_UPGRADE,
            "reported": {"chart_version": reported},
            "target": {"chart_version": "1.1.2" + RAW},
            "upgradeAvailable": False,
        },
    }

    result = run("upgrade", CLUSTER, "--yes")

    assert step in " ".join(result.output.split())
    assert ESCAPED in result.output
    assert "\x07" not in result.output


# Compact doesn't wrap a note (docs/design/af14-760-cli-output.md, "Rules for every command", 7).

UNINSTALL = (
    "helm uninstall arena-byoc-agent --namespace arena, or "
    f"'arena clusters destroy {CLUSTER}' for an Arena-provisioned cluster"
)


@pytest.mark.usefixtures("kubernetes", "passing_preflight")
@pytest.mark.parametrize(
    ("args", "routes", "stream", "note"),
    [
        pytest.param(
            ("clusters", "connect", "-f", "BODY", "--yes"),
            {("POST", "clusters"): registered()},
            "stderr",
            (
                f"Cluster {CLUSTER} is registered. Fix the error, then run "
                f"'arena clusters reconnect {CLUSTER}'."
            ),
            id="connect, once registered",
        ),
        pytest.param(
            ("clusters", "remove", CLUSTER, "--yes"),
            {("DELETE", f"clusters/{CLUSTER}"): {"outcome": "deregistering"}},
            "stdout",
            (
                "The operator is removing job namespaces before removing the cluster "
                f"from Arena. Once complete, uninstall the operator: {UNINSTALL}."
            ),
            id="remove",
        ),
        pytest.param(
            ("clusters", "remove", CLUSTER, "--yes"),
            {("DELETE", f"clusters/{CLUSTER}"): {"outcome": "archived"}},
            "stdout",
            (
                "Removed cluster from Arena. The operator could not run cleanup; "
                f"uninstall it manually: {UNINSTALL}."
            ),
            id="remove, operator gone",
        ),
        pytest.param(
            ("agent", "datasets", "stats", DATASET, "--agent", AGENT),
            {("GET", f"agents/{AGENT}/datasets/{DATASET}"): DATASET_VIEW},
            "stdout",
            (
                "No column stats available: rows have not been checked yet, or this "
                "is an Arena-recorded traces dataset."
            ),
            id="datasets stats",
        ),
    ],
)
def test_a_long_note_is_one_compact_line(
    arena: FakeArena,
    tmp_path: Path,
    args: tuple[str, ...],
    routes: dict[tuple[str, str], Any],
    stream: str,
    note: str,
) -> None:
    arena.routes |= routes
    file = write(tmp_path, {"name": "acme-gpu"})

    result = CliRunner().invoke(
        main, [file if arg == "BODY" else arg for arg in args], env={"COLUMNS": "80"}
    )

    assert note in getattr(result, stream).splitlines()


BOOTSTRAP_AZURE = "bootstrap-azure-provisioner"


@pytest.fixture
def azure_arena(
    subscription: Subscription, monkeypatch: pytest.MonkeyPatch
) -> FakeArena:
    """Serve the Azure spec on the isolated cluster fixture's HTTP boundary."""
    fake = FakeArena()
    serve_azure(fake)
    transport = httpx.MockTransport(fake.handle)
    monkeypatch.setattr(
        httpx, "Client", lambda **options: Client(transport=transport, **options)
    )
    return fake


@pytest.mark.parametrize("flag", ["--subscription-id", "--tenant-id"])
@pytest.mark.parametrize("value", ["invalid", " ", SUB.replace("-", "")])
def test_invalid_azure_id_names_the_option_before_login(
    subscription: Subscription, flag: str, value: str
) -> None:
    options = {"--tenant-id": TENANT, "--subscription-id": SUB}
    options[flag] = value
    result = run(
        BOOTSTRAP_AZURE, *(word for pair in options.items() for word in pair), "--yes"
    )
    assert result.exit_code == 2
    assert flag in result.stderr
    assert not subscription.calls


def bootstrap_args() -> list[str]:
    return [
        "clusters",
        BOOTSTRAP_AZURE,
        "--subscription-id",
        f" {SUB.upper()} ",
        "--tenant-id",
        f" {TENANT.upper()} ",
    ]


def check_warning(stderr: str) -> None:
    warning = " ".join(stderr.lower().split())
    assert SUB in warning
    assert TENANT in warning
    assert "register" in warning
    assert "subscription" in warning
    assert all(ns.lower() in warning for ns in NAMESPACES)
    assert ROLE in warning
    assert "grant" in warning or "assign" in warning


@pytest.fixture(params=[False, True], ids=["hidden", "offered"])
def azure_offered(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> bool:
    """Build the Click commands with the release's provider defaults."""
    offered = request.param
    providers = CLUSTER_DEFAULTS.providers
    monkeypatch.setitem(
        providers, "azure", replace(providers["azure"], offered=offered)
    )
    group = runpy.run_path(cli_cluster.__file__)["clusters_group"]
    monkeypatch.setitem(main.commands, "clusters", group)
    return offered


def test_cluster_help_lists_only_offered_bootstrap_commands(
    azure_offered: bool,
) -> None:
    result = run("--help")
    assert result.exit_code == 0, result.output
    assert "bootstrap-aws-provisioner" in result.output
    assert (BOOTSTRAP_AZURE in result.output) is azure_offered
    assert ("azure" in result.output.lower()) is azure_offered


@pytest.mark.usefixtures("azure_offered")
def test_azure_bootstrap_yes_normalizes_ids_and_still_warns(
    subscription: Subscription,
) -> None:
    subscription.states["Microsoft.Storage"] = "NotRegistered"
    result = CliRunner().invoke(main, [*bootstrap_args(), "--yes"])
    assert result.exit_code == 0, result.output
    check_warning(result.stderr)
    assert [op for op, _ in subscription.writes] == [
        "provider register",
        "role definition create",
    ]


@pytest.mark.parametrize(("answer", "code"), [(b"n", 1), (b"y", 0)])
def test_azure_bootstrap_requires_consent_before_registration(
    subscription: Subscription,
    capsys: pytest.CaptureFixture[str],
    answer: bytes,
    code: int,
) -> None:
    subscription.states["Microsoft.Storage"] = "NotRegistered"
    master, slave = os.openpty()
    with os.fdopen(master, "wb", buffering=0) as keyboard, os.fdopen(slave) as terminal:
        keyboard.write(answer + b"\n\x04")
        before = sys.stdin
        try:
            sys.stdin = terminal
            with (
                os.fdopen(os.dup(slave), "w") as screen,
                redirect_stdout(screen),
                pytest.raises(SystemExit) as stopped,
            ):
                main.main(args=bootstrap_args(), prog_name="arena")
        finally:
            sys.stdin = before
    assert stopped.value.code == code
    check_warning(capsys.readouterr().err)
    if code:
        assert not subscription.writes
    else:
        assert [op for op, _ in subscription.writes] == [
            "provider register",
            "role definition create",
        ]


def azure_account_spec() -> dict[str, Any]:
    return {
        **AZURE_SPEC,
        "azure": {**AZURE_SPEC["azure"], "subscription_id": SUB, "tenant_id": TENANT},
    }


def serve_azure(arena: FakeArena) -> None:
    arena.routes[("GET", f"clusters/{CLUSTER}")] = {
        **CLUSTER_VIEW,
        "provider": "azure",
        "status": "Pending",
    }
    arena.routes[("GET", f"clusters/{CLUSTER}/provision/spec")] = spec_view(
        {"count": 1, "live": 1, "items": [LIVE]}, raw_spec=azure_account_spec()
    )


@pytest.mark.parametrize(
    "args",
    [
        ("create", CLUSTER, "--yes"),
        ("outputs", CLUSTER),
        ("destroy", CLUSTER, "--yes", "--delete-storage"),
    ],
)
def test_wrong_azure_login_stops_before_terraform_or_changing_arena(
    subscription: Subscription, azure_arena: FakeArena, args: tuple[str, ...]
) -> None:
    subscription.active["id"] = TENANT
    if args[0] == "destroy":
        (subscription.programs / "kubelogin").unlink()
    result = run(*args)
    assert result.exit_code == 1, result.output
    assert f"az login --tenant {TENANT}" in result.output
    assert f"az account set --subscription {SUB}" in result.output
    assert subscription.calls
    assert not subscription.writes
    assert {method for method, _ in azure_arena.paths()} == {"GET"}


def test_wrong_azure_tenant_stops_an_independent_state_probe(
    subscription: Subscription, tmp_path: Path
) -> None:
    subscription.selected["tenantId"] = SUB
    spec = ClusterSpec.from_dict(azure_account_spec())
    with pytest.raises(click.ClickException, match=TENANT):
        ClusterProvisioner().cluster_exists(spec, tmp_path)
    assert ("account show", SUB) in subscription.calls
    assert not subscription.writes


@pytest.mark.parametrize(
    ("command", "tool"), [("create", "az"), ("create", "kubelogin"), ("destroy", "az")]
)
def test_azure_tool_check_precedes_changes(
    subscription: Subscription, azure_arena: FakeArena, command: str, tool: str
) -> None:
    (subscription.programs / tool).unlink()
    result = run(command, CLUSTER, "--yes")
    assert result.exit_code == 1, result.output
    assert re.search(rf"\b{tool}\b", result.output)
    assert not subscription.writes
    assert {method for method, _ in azure_arena.paths()} == {"GET"}


@pytest.mark.parametrize("namespace", NAMESPACES)
def test_create_requires_explicit_azure_bootstrap_before_discovery(
    subscription: Subscription, azure_arena: FakeArena, namespace: str
) -> None:
    subscription.states[namespace] = "NotRegistered"
    result = run("create", CLUSTER, "--yes")
    assert result.exit_code == 1, result.output
    assert BOOTSTRAP_AZURE in result.output
    assert not subscription.writes
    assert {method for method, _ in azure_arena.paths()} == {"GET"}


def test_fresh_runner_filters_arm_at_initialize(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ARM_CLIENT_SECRET", "synthetic")

    def terraform(
        args: list[str], env: dict[str, str], **_: object
    ) -> subprocess.CompletedProcess[str]:
        assert env.get("ARM_CLIENT_SECRET") is None
        return subprocess.CompletedProcess(args, 0, "", "")

    TerraformRunner(run=terraform).initialize(
        tmp_path, ClusterSpec.from_dict(azure_account_spec())
    )


@pytest.mark.parametrize("azure", [True, False])
def test_only_azure_terraform_filters_inherited_arm_auth(
    world: World,
    monkeypatch: pytest.MonkeyPatch,
    azure: bool,
) -> None:
    inherited = {
        "ARM_SUBSCRIPTION_ID": TENANT,
        "ARM_TENANT_ID": SUB,
        "ARM_CLIENT_ID": SUB,
        "ARM_CLIENT_SECRET": "synthetic",
        "ARM_USE_MSI": "true",
        "ARM_USE_OIDC": "true",
        "ARM_ACCESS_KEY": "synthetic",
    }
    for key, value in inherited.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setenv("TF_IN_AUTOMATION", "true")
    calls = []

    def terraform(
        args: list[str], env: dict[str, str], **_: object
    ) -> subprocess.CompletedProcess[str]:
        assert env["TF_IN_AUTOMATION"] == "true"
        calls.append({key: env[key] for key in inherited if key in env})
        return subprocess.CompletedProcess(args, 0, "", "")

    spec = ClusterSpec.from_dict(azure_account_spec() if azure else AWS_SPEC)
    runner = TerraformRunner(run=terraform)
    work = runner.prepare(spec, spec.provider, world.state_dir)
    alias = world.root / "work-alias"
    alias.symlink_to(work, target_is_directory=True)
    runner.plan(alias)
    runner.state_list(work)
    assert calls == [{} if azure else inherited] * 2
    runner.initialize(work, ClusterSpec.from_dict(GCP_SPEC))
    assert calls[-1] == inherited


AZ_PATH = f"clusters/{CLUSTER}"
AZ_SPEC = ("GET", AZ_PATH + "/provision/spec")
AZ_PUT = ("PUT", AZ_PATH + "/provision/job-regions")
AZ_INSTALL = ("POST", AZ_PATH + "/provision/install")
AZ_DISABLE = ("POST", AZ_PATH + "/disable")
AZ_ITEMS = ("DELETE", AZ_PATH + "/stored-items")
AZ_RECORD = ("POST", AZ_PATH + "/provision/destroyed")
AZ_REMOVE = ("DELETE", AZ_PATH)


def azure_registration(region: str) -> dict[str, Any]:
    return {
        "name": "acme",
        "provider": {
            "provider": "azure",
            "region": region,
            "tenantId": TENANT,
            "subscriptionId": SUB,
            "edgeSourceRanges": ["203.0.113.0/24"],
        },
    }


def test_azure_discovery_and_registration_agree_even_for_new_regions(
    azure_arena: FakeArena, subscription: AzureWorld, tmp_path: Path
) -> None:
    api = azure_arena
    listed = [
        {
            "provider": "azure",
            "regions": [
                {"name": r, "defaultGpuInstanceType": f"gpu{i}"}
                for i, r in enumerate(MOST_REGIONS)
            ],
            "defaultGpuInstanceType": None,
            "gpuInstanceTypes": [],
            "jobVmCacheDiskGib": 750,
        }
    ]
    api.routes[("GET", "clusters/providers")] = listed
    api.routes[("POST", "clusters")] = lambda _: httpx.Response(
        201, json=registered("azure")
    )
    assert (
        json.loads(CliRunner().invoke(main, ["--json", "clusters", "providers"]).stdout)
        == listed
    )
    table = run("providers")
    assert table.exit_code == 0, table.output
    assert sorted(MOST_REGIONS, key=table.output.index) == MOST_REGIONS
    with ArenaClient() as client:
        assert client.request("GET", "clusters/providers") == listed
        for region in MOST_REGIONS:
            body = azure_registration(region)
            assert (
                client.request("POST", "clusters", json=body)["provision"]["provider"]
                == "azure"
            )
            result = run("register", "-f", write(tmp_path, body))
            assert result.exit_code == 0, result.output
            assert f"arena clusters create {CLUSTER}" in " ".join(result.output.split())
            assert api.calls[-2:] == [("POST", "clusters", {}, body)] * 2
    assert not subscription.calls


@pytest.mark.usefixtures("azure_offered")
def test_register_help_points_to_provider_discovery_offline() -> None:
    result = run("register", "--help")
    assert result.exit_code == 0, result.output
    help_text = " ".join(result.output.split())
    assert "arena clusters providers" in help_text
    assert "nebius, aws, gcp" not in help_text


@pytest.mark.parametrize("invalid", [{"provider": "unknown"}, {"registration": {}}])
def test_spec_errors_list_only_offered_providers(
    azure_offered: bool, azure_arena: FakeArena, invalid: dict[str, Any]
) -> None:
    serve_spec(azure_arena, {**azure_account_spec(), **invalid})
    result = run("create", CLUSTER, "--yes")
    assert result.exit_code == 1, result.output
    assert "nebius, aws" in " ".join(result.output.split())
    assert "gcp" in result.output
    assert ("azure" in result.output.lower()) is azure_offered


@pytest.mark.parametrize(
    "field", ["provider", "region", "tenantId", "subscriptionId", "subnetId"]
)
def test_azure_registration_preserves_server_errors_when_hidden_or_invalid(
    azure_arena: FakeArena, subscription: AzureWorld, tmp_path: Path, field: str
) -> None:
    api = azure_arena
    api.routes[("GET", "clusters/providers")] = []
    assert (
        json.loads(CliRunner().invoke(main, ["--json", "clusters", "providers"]).stdout)
        == []
    )
    body = azure_registration(HOME)
    if field != "provider":
        body["provider"][field] = "wrong"
    error = {
        "error": "bad_request",
        "description": f"invalid provider.{field}",
        "field": f"provider.{field}",
    }
    api.routes[("POST", "clusters")] = lambda _: httpx.Response(400, json=error)
    with (
        ArenaClient() as client,
        pytest.raises(ArenaAPIError, match="invalid") as caught,
    ):
        client.request("POST", "clusters", json=body)
    assert caught.value.status_code == 400
    assert caught.value.body == error
    result = run("register", "-f", write(tmp_path, body))
    assert result.exit_code == 1
    assert error["description"] in result.output
    assert api.calls[-2:] == [("POST", "clusters", {}, body)] * 2
    assert not subscription.calls


def test_hidden_azure_health_needs_no_cloud_login(
    azure_arena: FakeArena, subscription: AzureWorld
) -> None:
    azure_arena.routes[("GET", AZ_PATH + "/health")] = {"checks": []}
    assert run("health", CLUSTER).exit_code == 0
    assert not subscription.calls


def test_newer_azure_spec_asks_for_a_cli_upgrade(
    azure_arena: FakeArena, subscription: AzureWorld
) -> None:
    raw = azure_account_spec()
    raw["azure"]["future"] = True
    serve_spec(azure_arena, raw)
    result = run("create", CLUSTER, "--yes")
    assert "Upgrade the Arena CLI" in result.output
    assert not subscription.calls


def test_old_azure_module_never_reaches_quota_or_terraform(
    azure_arena: FakeArena, subscription: AzureWorld
) -> None:
    result = run("create", CLUSTER, "--yes", "--module-version", "1.1.2")
    assert result.exit_code == 1
    assert "1.3.0" in result.output
    assert "zone" in result.output.lower()
    assert "admin" not in result.output.lower()
    assert not subscription.queries
    assert not subscription.tf


def azure_training(api: FakeArena, connected: bool = False) -> None:
    api.routes[("GET", AZ_PATH)] = {
        **CLUSTER_VIEW,
        "provider": "azure",
        "role": "training",
        "status": "Connected" if connected else "Pending",
    }


def test_azure_offline_create_refetches_before_apply_and_retries_install(
    azure_arena: FakeArena, subscription: AzureWorld, tmp_path: Path
) -> None:
    api = azure_arena
    az = subscription
    azure_training(api)
    az.quota(WEST)
    az.values = azure_outputs()
    raw = azure_account_spec()
    raw["azure"] = {
        **raw["azure"],
        "regions": [HOME, WEST],
        "system_single_zone": False,
    }

    def add(_body: object) -> httpx.Response:
        serve_spec(api, raw)
        return httpx.Response(204)

    api.routes[AZ_PUT] = add
    api.routes[AZ_INSTALL] = lambda _: httpx.Response(503, json={"error": "not ready"})
    out = tmp_path / "out"
    args = ("create", CLUSTER, "--yes", "--output-dir", str(out))
    result = run(*args)
    assert result.exit_code == 1, result.output
    assert f"arena clusters create {CLUSTER}" in " ".join(result.output.split())
    assert [body for method, _, _, body in api.calls if method == "PUT"] == [
        {"jobRegions": [HOME, WEST]}
    ]
    assert api.paths().count(AZ_SPEC) == 2
    assert az.inputs["regions"] == [HOME, WEST]
    assert az.inputs["edge_node"] is False
    assert "system_single_zone" not in az.inputs
    assert api.calls[-1] == (
        *AZ_INSTALL,
        {},
        {
            "gatewayApiParentRefs": None,
            "kubeSystemUid": UID,
            "azure": azure_outputs()["job_network"],
        },
    )
    pin = read_module_pin(out / "terraform")
    assert pin
    assert az.blobs
    assert not any(cmd[0] == "destroy" for cmd in az.tf)
    api.routes[AZ_INSTALL] = {"install": INSTALL}

    def install(_body: object) -> httpx.Response:
        azure_training(api, connected=True)
        return httpx.Response(200, content=package({}))

    api.routes[("POST", AZ_PATH + "/install-package")] = install
    retry = run(*args)
    assert retry.exit_code == 0, retry.output
    assert len(az.installs) == 1
    assert not any(
        "kind: Secret" in text or '"kind": "Secret"' in text for text in az.applied
    )
    assert api.paths().count(AZ_PUT) == 1
    assert read_module_pin(out / "terraform") == pin


@pytest.mark.parametrize("reviewed", [False, True])
def test_azure_replacement_requires_an_explicit_module_version(
    azure_arena: FakeArena, subscription: AzureWorld, reviewed: bool
) -> None:
    azure_training(azure_arena, connected=True)
    address = "azurerm_kubernetes_cluster.arena"
    subscription.changes = [
        {"address": address, "change": {"actions": ["delete", "create"]}}
    ]
    flags = ("--module-version", "1.3.0") if reviewed else ()
    result = run("create", CLUSTER, "--yes", *flags)
    commands = [cmd[0] for cmd in subscription.tf]
    assert "plan" in commands
    if reviewed:
        assert result.exit_code == 0, result.output
        assert commands.index("plan") < commands.index("apply")
    else:
        assert result.exit_code == 1, result.output
        assert address in result.output
        assert "apply" not in commands


def test_azure_connected_keeps_operator_credentials_and_names_additions(
    azure_arena: FakeArena, subscription: AzureWorld
) -> None:
    azure_training(azure_arena, connected=True)
    subscription.quota("uksouth")
    subscription.quota(WEST)
    result = run("create", CLUSTER, "--yes")
    assert result.exit_code == 0, result.output
    assert "uksouth" in result.output
    assert WEST in result.output
    assert "offline" in result.output.lower()
    assert {method for method, _ in azure_arena.paths()} == {"GET"}
    assert subscription.inputs["regions"] == [HOME]
    assert not subscription.installs
    assert not subscription.applied


@pytest.fixture
def one_region_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    """Simulate a lower limit without changing the stored cluster or its module."""
    providers = CLUSTER_DEFAULTS.providers
    monkeypatch.setitem(
        providers, "azure", replace(providers["azure"], max_job_regions=1)
    )


@pytest.mark.usefixtures("one_region_limit")
def test_azure_append_uses_the_shared_region_limit(
    azure_arena: FakeArena, subscription: AzureWorld
) -> None:
    subscription.quota(WEST)
    result = run("create", CLUSTER, "--yes")
    assert result.exit_code == 1, result.output
    assert "at most 1 " in result.output
    assert AZ_PUT not in azure_arena.paths()
    assert not subscription.tf
    assert not subscription.writes


@pytest.mark.usefixtures("one_region_limit")
@pytest.mark.parametrize("connected", [False, True])
def test_azure_upgrade_above_current_region_limit_keeps_stored_networks(
    azure_arena: FakeArena, subscription: AzureWorld, world: World, connected: bool
) -> None:
    azure_training(azure_arena, connected=connected)
    subscription.quota("uksouth")
    azure_arena.routes[AZ_INSTALL] = {"install": INSTALL}

    def install(_body: object) -> httpx.Response:
        azure_training(azure_arena, connected=True)
        return httpx.Response(200, content=package({}))

    azure_arena.routes[("POST", AZ_PATH + "/install-package")] = install
    raw = azure_account_spec()
    raw["azure"]["regions"] = [WEST, HOME]
    serve_spec(azure_arena, raw)
    subscription.values = azure_outputs()
    out = world.root / "out"
    module_pin(out / "terraform", "azure", "1.2.0")
    result = run(
        "create",
        CLUSTER,
        "--yes",
        "--output-dir",
        str(out),
        "--module-version",
        "1.3.0",
        *catalogue(world, "1.3.0", "azure"),
    )
    assert result.exit_code == 0, result.output
    pin = read_module_pin(out / "terraform")
    assert pin
    assert pin.version == "1.3.0"
    assert "skipping" in result.output.lower()
    assert not subscription.queries
    assert AZ_PUT not in azure_arena.paths()
    assert subscription.inputs["regions"] == [WEST, HOME]


@pytest.mark.usefixtures("one_region_limit")
def test_azure_destroy_above_current_region_limit(
    azure_destroy: FakeArena, subscription: AzureWorld
) -> None:
    raw = azure_account_spec()
    raw["azure"]["regions"] = [HOME, WEST]
    serve_spec(azure_destroy, raw)
    result = run("destroy", CLUSTER, "--yes")
    assert result.exit_code == 0, result.output
    assert AZ_RECORD in azure_destroy.paths()
    assert AZ_PUT not in azure_destroy.paths()
    assert subscription.addresses == list(KEPT)


@pytest.mark.parametrize("size", [1, 52, 53])
def test_azure_append_preserves_stored_order_and_refuses_region_54(
    azure_arena: FakeArena, subscription: AzureWorld, size: int
) -> None:
    api = azure_arena
    raw = azure_account_spec()
    stored = [HOME, *[r for r in MOST_REGIONS if r != HOME][: size - 1]]
    raw["azure"] = {**raw["azure"], "regions": stored}
    serve_spec(api, raw)
    subscription.quota(WEST)
    subscription.quota("uksouth", limit=int(size == 1))
    api.routes[AZ_PUT] = lambda _: httpx.Response(500, json={"error": "PUT refused"})
    result = run("create", CLUSTER, "--yes")
    assert result.exit_code == 1
    puts = [body for method, _, _, body in api.calls if method == "PUT"]
    if size == 53:
        assert not puts
        assert "53" in result.output
    else:
        assert puts == [
            {"jobRegions": stored + (["uksouth"] if size == 1 else []) + [WEST]}
        ]
        assert "PUT refused" in result.output
    assert not subscription.tf
    assert not subscription.writes


def test_failed_azure_refetch_stops_before_apply(
    azure_arena: FakeArena, subscription: AzureWorld
) -> None:
    subscription.quota(WEST)

    def add(_body: object) -> httpx.Response:
        azure_arena.routes[AZ_SPEC] = lambda _: httpx.Response(
            500, json={"error": "refetch refused"}
        )
        return httpx.Response(204)

    azure_arena.routes[AZ_PUT] = add
    result = run("create", CLUSTER, "--yes")
    assert "refetch refused" in result.output
    assert azure_arena.paths().count(AZ_PUT) == 1
    assert not subscription.tf


@pytest.mark.parametrize("operation", ["vm list-skus", "vm list-usage"])
@pytest.mark.parametrize("failure", ["denied", "malformed", "timeout", "empty"])
def test_azure_incomplete_quota_never_puts_partial_results(
    azure_arena: FakeArena, subscription: AzureWorld, operation: str, failure: str
) -> None:
    subscription.quota("uksouth")
    subscription.fault = (operation, failure)
    subscription.fault_region = "westus3"
    result = run("create", CLUSTER, "--yes")
    assert result.exit_code == 1
    assert f"az {operation}" in result.output
    assert "westus3" in result.output
    assert "private-reply" not in result.output
    assert AZ_PUT not in azure_arena.paths()
    assert not subscription.tf


def test_azure_raw_outputs_never_install_or_grant(
    azure_arena: FakeArena, subscription: AzureWorld
) -> None:
    result = run("outputs", CLUSTER)
    assert result.exit_code == 0, result.output
    assert AZ_DATA in result.output
    assert not subscription.config
    assert not subscription.writes


@pytest.fixture
def azure_destroy(azure_arena: FakeArena, subscription: AzureWorld) -> FakeArena:
    (subscription.programs / "kubelogin").unlink()
    azure_arena.routes.update(
        {AZ_DISABLE: {}, AZ_ITEMS: 204, AZ_RECORD: {}, AZ_REMOVE: 204}
    )
    return azure_arena


@pytest.mark.parametrize("delete", [True, False])
@pytest.mark.parametrize("remote", [True, False])
@pytest.mark.parametrize("items", [True, False])
def test_azure_job_blocks_even_without_state(
    azure_destroy: FakeArena,
    subscription: AzureWorld,
    delete: bool,
    remote: bool,
    items: bool,
) -> None:
    if not items:
        serve_spec(azure_destroy, azure_account_spec())
    if not remote:
        subscription.blobs.clear()
    subscription.jobs.append(azure_job(name="still-running", location="uksouth"))
    result = run("destroy", CLUSTER, "--yes", *(["--delete-storage"] if delete else []))
    assert result.exit_code == 1
    assert "still-running" in result.output
    assert azure_destroy.paths() == [AZ_SPEC]
    assert not subscription.writes
    assert all(cmd[0] != "destroy" for cmd in subscription.tf)


@pytest.mark.parametrize("fault", ["late-job", "detach", "live"])
def test_azure_refuses_new_activity_before_terraform_destroy(
    azure_destroy: FakeArena, subscription: AzureWorld, fault: str
) -> None:
    api = azure_destroy
    if fault == "late-job":

        def disable(_body: object) -> httpx.Response:
            subscription.jobs.append(azure_job(name="late-job"))
            return httpx.Response(200, json={})

        api.routes[AZ_DISABLE] = disable
    elif fault == "detach":
        raw = azure_account_spec()
        raw["azure"] = {**raw["azure"], "regions": [HOME, WEST]}
        api.routes[AZ_SPEC] = spec_view(
            {"count": 1, "live": 1, "items": [LIVE]}, raw_spec=raw
        )
        subscription.pair()
        subscription.stuck = True
    else:
        refuse_disable_for_live_work(api)
    result = run("destroy", CLUSTER, "--yes", "--delete-storage")
    assert result.exit_code == 1, result.output
    assert AZ_DISABLE in api.paths()
    if fault == "live":
        assert AZ_ITEMS not in api.paths()
        assert LIVE_WORK in " ".join(result.output.split())
    if fault == "late-job":
        assert AZ_ITEMS not in api.paths()
        assert "late-job" in result.output
    if fault == "detach":
        assert AZ_ITEMS in api.paths()
        assert subscription.jobs
    if AZ_ITEMS in api.paths():
        assert re.search(
            r"cannot be restored|irreversible|cannot be undone",
            result.output,
            re.IGNORECASE,
        )
    assert AZ_RECORD not in api.paths()
    assert AZ_REMOVE not in api.paths()
    assert all(cmd[0] != "destroy" for cmd in subscription.tf)


def test_azure_storage_in_use_stops_before_changes(
    azure_destroy: FakeArena, subscription: AzureWorld
) -> None:
    azure_destroy.routes[AZ_SPEC] = spec_view(
        storage_in_use="in use by org", raw_spec=azure_account_spec()
    )
    result = run("destroy", CLUSTER, "--yes", "--delete-storage")
    assert "in use by org" in result.output
    assert not subscription.tf
    assert azure_destroy.paths() == [AZ_SPEC]


def test_azure_prompt_warns_that_files_go_away_even_while_blobs_stay(
    subscription: AzureWorld,
) -> None:
    raw = azure_account_spec()
    raw["azure"] = {**raw["azure"], "shared_filesystem": {"provision": True}}
    prompt = cloud.destroy_prompt(ClusterSpec.from_dict(raw), False)
    assert re.search(r"files|file system", prompt, re.IGNORECASE)
    assert AZ_DATA in prompt
    assert AZ_STATE in prompt


def test_azure_default_destroy_then_delete_storage(
    azure_destroy: FakeArena, subscription: AzureWorld
) -> None:
    az = subscription
    api = azure_destroy
    az.addresses += [
        "azurerm_storage_share.shared[0]",
        "azurerm_storage_account.files[0]",
        "azurerm_federated_identity_credential.operator",
    ]
    result = run("destroy", CLUSTER, "--yes")
    assert result.exit_code == 0, result.output
    assert az.addresses == list(KEPT)
    assert az.data
    assert AZ_STATE in az.groups
    assert not az.writes
    assert api.paths() == [AZ_SPEC, AZ_DISABLE, AZ_RECORD]
    assert api.calls[-1][-1] == {"storageDeleted": False}
    assert "Destroyed (storage kept)" in result.output

    def record(body: object) -> httpx.Response:
        assert body == {"storageDeleted": True}
        assert not az.addresses
        assert not az.data
        assert AZ_STATE not in az.groups
        return httpx.Response(200, json={})

    api.routes[AZ_RECORD] = record
    result = run("destroy", CLUSTER, "--yes", "--delete-storage")
    assert result.exit_code == 0, result.output
    assert api.paths()[-5:] == [AZ_SPEC, AZ_DISABLE, AZ_ITEMS, AZ_RECORD, AZ_REMOVE]
    assert [op for op, _ in az.writes] == ["group delete"]


@pytest.mark.parametrize("data", [True, False])
def test_azure_missing_state_checks_data_before_recording_or_removing(
    azure_destroy: FakeArena, subscription: AzureWorld, data: bool
) -> None:
    serve_spec(azure_destroy, azure_account_spec())
    subscription.blobs.clear()
    subscription.data = data
    result = run("destroy", CLUSTER, "--yes", "--delete-storage")
    assert result.exit_code == 0, result.output
    assert not subscription.tf
    if data:
        assert AZ_DATA in result.output
        assert "rerun" in result.output
        assert not subscription.writes
        assert AZ_STATE in subscription.groups
        assert AZ_REMOVE not in azure_destroy.paths()
        assert azure_destroy.calls[-1] == (*AZ_RECORD, {}, {"storageDeleted": False})
    else:
        assert AZ_STATE not in subscription.groups
        assert azure_destroy.calls[-2] == (*AZ_RECORD, {}, {"storageDeleted": True})
        assert azure_destroy.paths()[-1] == AZ_REMOVE


def test_azure_partial_destroy_keeps_state_and_registration_until_retry(
    azure_destroy: FakeArena, subscription: AzureWorld
) -> None:
    serve_spec(azure_destroy, azure_account_spec())
    subscription.fault = ("group delete", "denied")
    args = ("destroy", CLUSTER, "--yes", "--delete-storage")
    result = run(*args)
    assert result.exit_code == 1
    assert not subscription.data
    assert AZ_STATE in subscription.groups
    assert AZ_RECORD not in azure_destroy.paths()
    assert AZ_REMOVE not in azure_destroy.paths()
    subscription.fault = None
    result = run(*args)
    assert result.exit_code == 0, result.output
    assert AZ_STATE not in subscription.groups
    assert azure_destroy.paths()[-2:] == [AZ_RECORD, AZ_REMOVE]


@pytest.mark.parametrize("version", ["1.1.2", "1.3.0"])
def test_azure_signed_catalogue_respects_the_zone_floor(
    azure_arena: FakeArena, subscription: AzureWorld, world: World, version: str
) -> None:
    azure_training(azure_arena, connected=True)
    out = world.root / "out"
    result = run(
        "create",
        CLUSTER,
        "--yes",
        "--output-dir",
        str(out),
        *catalogue(world, version, "azure"),
    )
    pin = read_module_pin(out / "terraform")
    if version == "1.1.2":
        assert result.exit_code == 1
        assert "zone" in result.output.lower()
        assert not subscription.tf
        assert not subscription.queries
        assert pin is None
    else:
        assert result.exit_code == 0, result.output
        assert pin
        assert pin.version == version


def test_azure_quota_loss_never_prunes_stored_networks(
    azure_arena: FakeArena, subscription: AzureWorld
) -> None:
    azure_training(azure_arena, connected=True)
    raw = azure_account_spec()
    raw["azure"] = {**raw["azure"], "regions": [WEST, HOME]}
    serve_spec(azure_arena, raw)
    subscription.values = azure_outputs()
    result = run("create", CLUSTER, "--yes")
    assert result.exit_code == 0, result.output
    assert AZ_PUT not in azure_arena.paths()
    assert subscription.inputs["regions"] == [WEST, HOME]


@pytest.mark.parametrize("fault", ["denied", "malformed", "timeout", "empty"])
def test_azure_lost_state_and_unknown_data_never_report_success(
    azure_destroy: FakeArena, subscription: AzureWorld, fault: str
) -> None:
    serve_spec(azure_destroy, azure_account_spec())
    subscription.blobs.clear()
    subscription.fault = ("storage container-rm list", fault)
    result = run("destroy", CLUSTER, "--yes", "--delete-storage")
    assert result.exit_code == 1
    assert "az storage" in result.output
    assert AZ_STATE in subscription.groups
    assert AZ_RECORD not in azure_destroy.paths()
    assert AZ_REMOVE not in azure_destroy.paths()
    assert not subscription.writes


def test_azure_no_state_and_empty_owned_group_can_finish(
    azure_destroy: FakeArena, subscription: AzureWorld
) -> None:
    serve_spec(azure_destroy, azure_account_spec())
    subscription.accounts.clear()
    subscription.containers.clear()
    subscription.blobs.clear()
    subscription.data = False
    result = run("destroy", CLUSTER, "--yes", "--delete-storage")
    assert result.exit_code == 0, result.output
    assert [op for op, _ in subscription.writes] == ["group delete"]
    assert azure_destroy.paths()[-2:] == [AZ_RECORD, AZ_REMOVE]


@pytest.mark.parametrize("key", ["resourceType", "name", "family"])
@pytest.mark.parametrize("value", [None, "  ", 12])
def test_malformed_sku_stops_all_region_additions(
    azure_arena: FakeArena, subscription: AzureWorld, key: str, value: object
) -> None:
    subscription.quota("uksouth")
    subscription.quota(WEST)
    sku = subscription.skus[WEST][0]
    if value is None:
        del sku[key]
    else:
        sku[key] = value
    result = run("create", CLUSTER, "--yes")
    assert result.exit_code == 1
    assert WEST in result.output
    assert "az vm list-skus" in result.output
    assert AZ_PUT not in azure_arena.paths()
    assert not subscription.tf


def test_state_written_after_missing_probe_blocks_group_deletion(
    azure_destroy: FakeArena, subscription: AzureWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    serve_spec(azure_destroy, azure_account_spec())
    subscription.blobs.clear()
    subscription.data = False
    storage = subscription.storage

    def concurrent_write(
        op: str, args: list[str], name: str | None, rg: str | None
    ) -> object:
        result = storage(op, args, name, rg)
        if op == "storage blob exists":
            subscription.blobs.append(AZ_KEY)
        return result

    monkeypatch.setattr(subscription, "storage", concurrent_write)
    result = run("destroy", CLUSTER, "--yes", "--delete-storage")
    assert result.exit_code == 1, result.output
    assert subscription.blobs == [AZ_KEY]
    assert not subscription.writes
    assert AZ_RECORD not in azure_destroy.paths()
    assert AZ_REMOVE not in azure_destroy.paths()


def test_no_state_still_stops_on_live_work(
    azure_destroy: FakeArena, subscription: AzureWorld
) -> None:
    serve_spec(azure_destroy, azure_account_spec())
    refuse_disable_for_live_work(azure_destroy)
    subscription.blobs.clear()
    subscription.data = False
    result = run("destroy", CLUSTER, "--yes", "--delete-storage")
    assert result.exit_code == 1
    assert LIVE_WORK in " ".join(result.output.split())
    assert azure_destroy.paths() == [AZ_SPEC, AZ_DISABLE]
    assert not subscription.writes


def test_job_during_disable_blocks_item_deletion_even_without_state(
    azure_destroy: FakeArena, subscription: AzureWorld
) -> None:
    subscription.blobs.clear()

    def disable(_body: object) -> httpx.Response:
        subscription.jobs.append(azure_job(name="late-job"))
        return httpx.Response(200, json={})

    azure_destroy.routes[AZ_DISABLE] = disable
    result = run("destroy", CLUSTER, "--yes", "--delete-storage")
    assert result.exit_code == 1
    assert "late-job" in result.output
    assert azure_destroy.paths() == [AZ_SPEC, AZ_DISABLE]
    assert not subscription.writes


@pytest.mark.parametrize("delete", [False, True])
@pytest.mark.parametrize("data", [False, True])
def test_missing_state_refuses_paid_azure_egress(
    azure_destroy: FakeArena, subscription: AzureWorld, delete: bool, data: bool
) -> None:
    raw = azure_account_spec()
    raw["azure"]["regions"] = [HOME, WEST]
    serve_spec(azure_destroy, raw)
    subscription.blobs.clear()
    subscription.data = data
    subscription.pair()
    flags = ("--delete-storage",) if delete else ()
    result = run("destroy", CLUSTER, "--yes", *flags)
    assert result.exit_code == 1, result.output
    assert WEST in result.output
    assert "restore" in result.output.lower()
    assert "Terraform state" in result.output
    assert not subscription.writes
    assert AZ_RECORD not in azure_destroy.paths()


def test_retained_data_outcome_survives_concurrent_container_removal(
    azure_destroy: FakeArena, subscription: AzureWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    serve_spec(azure_destroy, azure_account_spec())
    subscription.blobs.clear()
    storage = subscription.storage

    def remove_data(
        op: str, args: list[str], name: str | None, rg: str | None
    ) -> object:
        result = storage(op, args, name, rg)
        if op == "storage container-rm list" and rg == AZ_DATA:
            subscription.data = False
        return result

    monkeypatch.setattr(subscription, "storage", remove_data)
    result = run("destroy", CLUSTER, "--yes", "--delete-storage")
    assert result.exit_code == 0, result.output
    assert AZ_STATE in subscription.groups
    assert azure_destroy.calls[-1] == (*AZ_RECORD, {}, {"storageDeleted": False})
    assert AZ_REMOVE not in azure_destroy.paths()


def test_destroy_retry_names_the_required_gcp_inventory_permission(
    azure_destroy: FakeArena, monkeypatch: pytest.MonkeyPatch
) -> None:
    serve_spec(azure_destroy, GCP_SPEC)

    def denied(args: list[str], run: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(args, 1, "", "permission denied")

    monkeypatch.setattr(gcloud, "run_gcloud", denied)
    result = run("destroy", CLUSTER, "--yes", "--delete-storage")
    assert result.exit_code == 1
    assert "compute.instances.list" in result.output
    assert "rerun" in result.output.lower()
    assert azure_destroy.paths() == [AZ_SPEC]


@pytest.mark.parametrize("stage", ["spec", "disable", "destroy", "record"])
def test_destroy_ctrl_c_explains_recovery_and_omits_urls_and_keys(
    arena: FakeArena,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stage: str,
) -> None:
    out_dir = tmp_path / "cluster run dir"
    serve_spec(arena)

    def interrupt(*_args: object, **_kwargs: object) -> object:
        raise KeyboardInterrupt

    if stage == "spec":
        arena.routes[("GET", f"clusters/{CLUSTER}/provision/spec")] = interrupt
    elif stage == "disable":
        arena.routes[("POST", f"clusters/{CLUSTER}/disable")] = interrupt
    elif stage == "record":
        arena.routes[("POST", f"clusters/{CLUSTER}/disable")] = {"status": "Disabled"}
        arena.routes[("POST", f"clusters/{CLUSTER}/provision/destroyed")] = interrupt

    class Provisioner:
        def destroy(
            self,
            spec: ClusterSpec,
            state_dir: Path,
            delete_storage: bool,
            before_teardown: Callable[[], None],
            delete_items: Callable[[], None],
        ) -> provisioner.DestroyResult:
            before_teardown()
            if stage == "destroy":
                raise KeyboardInterrupt
            delete_items()
            return provisioner.DestroyResult(
                found_state=True, storage_deleted=delete_storage
            )

    monkeypatch.setattr(cloud, "cluster_provisioner", lambda *_: Provisioner())

    result = CliRunner().invoke(
        main,
        [
            "--base-url",
            "http://user:secret-base@arena.test",
            "--api-key",
            "secret-cli-key",
            "clusters",
            "destroy",
            CLUSTER,
            "--delete-storage",
            "--output-dir",
            str(out_dir),
            "--module-version",
            "2.8.0",
            "--module-catalog-url",
            "https://user:secret-cat@catalog.test",
            "--module-catalog-public-key",
            "/tmp/secret-pub.pem",
            "--yes",
        ],
    )

    assert result.exit_code == 1
    assert "Aborted!" not in result.output
    for secret in (
        "secret-cli-key",
        "secret-base",
        "secret-cat",
        "catalog.test",
        "secret-pub.pem",
        "--api-key",
        "--base-url",
        "--module-catalog-url",
        "--module-catalog-public-key",
        "--module-version",
    ):
        assert secret not in result.output
    assert (
        "The deletion stopped before it finished, and your cloud may still be "
        "deleting resources." in result.output
    )
    assert "fix that first" not in result.output.lower()
    assert "state" in result.output.lower()
    assert re.search(r"\bsave[sd]?\b.{0,40}\bfirst\b", result.output, re.IGNORECASE)
    assert "Add any other options you used." in result.output
    assert (
        "If that reports a locked state, check that nobody else is changing this "
        "cluster before you unlock it." in result.output
    )
    assert "safe" not in result.output.lower()
    command_lines = [
        line.strip()
        for line in result.output.splitlines()
        if line.strip().startswith("arena ")
    ]
    assert len(command_lines) == 1, result.output
    assert shlex.split(command_lines[0]) == [
        "arena",
        "clusters",
        "destroy",
        CLUSTER,
        "--delete-storage",
        "--output-dir",
        str(out_dir),
        "--yes",
    ]


def test_destroy_declining_confirmation_aborts_without_saying_cloud_is_deleting(
    arena: FakeArena, monkeypatch: pytest.MonkeyPatch
) -> None:
    serve_spec(arena)
    monkeypatch.setattr("agilerl.cli_common.is_interactive", lambda: True)

    result = run("destroy", CLUSTER, stdin="n\n")

    assert result.exit_code == 1
    assert "Aborted!" in result.output
    assert "still be deleting" not in result.output.lower()


def state_recovery_provider(
    work_dir: Path, kubeconfig: Path, remote_state: bool = True
) -> object:
    """Provider using the real ``TerraformRunner`` while skipping cloud API calls."""

    class Provider(GcpProvider):
        def check_account(self, spec: ClusterSpec, creating: bool = False) -> None:
            return None

        def gpu_quota_regions(self, _spec: ClusterSpec) -> list[str]:
            return []

        def created_projects(self, _query: object) -> tuple[bool, bool]:
            return (False, False)

        def prepare(
            self,
            spec: ClusterSpec,
            runner: TerraformRunner,
            state_dir: Path,
            **_: object,
        ) -> tuple[ClusterSpec, Path]:
            work_dir.mkdir(parents=True, exist_ok=True)
            return spec, work_dir

        def open_state(
            self, spec: ClusterSpec, runner: TerraformRunner, state_dir: Path
        ) -> Path | None:
            work_dir.mkdir(parents=True, exist_ok=True)
            runner.initialize(work_dir, spec)
            return work_dir

        def import_ids(self, _query: object) -> dict[str, str]:
            return {}

        def install_cni(self, _query: object) -> None:
            return None

        def has_old_access(self, _query: object) -> bool:
            return False

        def hand_over(self, _query: object) -> bool:
            return False

        def remote_state_available(self, _spec: ClusterSpec) -> bool:
            return remote_state

        def check_missing_state(self, _spec: ClusterSpec) -> None:
            return None

        def refuse_while_job_vms(self, _spec: ClusterSpec) -> None:
            return None

        def before_destroy(self, _query: object) -> None:
            return None

        def destroy_exclusions(self, _query: object) -> tuple[str, ...]:
            return ()

        def destroy_deferred(self, _query: object) -> None:
            return None

        def finish_destroy(self, *_args: object, **_kwargs: object) -> bool:
            return False

        def cluster_outputs(
            self,
            values: dict[str, object],
            output_dir: Path,
            run: object,
            spec: ClusterSpec | None = None,
        ) -> ClusterOutputs:
            kubeconfig.parent.mkdir(parents=True, exist_ok=True)
            kubeconfig.write_text("kubeconfig\n", encoding="utf-8")
            return ClusterOutputs(
                cluster_name=str(values.get("cluster_name", "acme-0a1b2c3d")),
                context="ctx",
                kubeconfig_path=kubeconfig,
                storage_access_key_id="key",
                storage_secret_access_key="secret",
                worker_node_group_ids={},
            )

        def post_apply(
            self, spec: ClusterSpec, outputs: ClusterOutputs
        ) -> ClusterOutputs:
            return outputs

        def finish_create(self, spec: ClusterSpec, outputs: ClusterOutputs) -> None:
            return None

    return Provider()


def wire_state_recovery_cli(
    arena: FakeArena,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fake: object,
    remote_state: bool = True,
) -> tuple[Path, Path]:
    """Wire ``arena clusters`` commands to the real provisioner, runner, and *fake* terraform."""
    out_dir = tmp_path / "out"
    tf_dir = out_dir / "terraform"
    tf_dir.mkdir(parents=True, exist_ok=True)
    provider = state_recovery_provider(
        tf_dir, out_dir / "kubeconfig", remote_state=remote_state
    )
    runner = TerraformRunner(run=fake)

    monkeypatch.setattr(provisioner, "get_provider", lambda _name: provider)
    monkeypatch.setattr(cloud, "get_provider", lambda _name: provider)
    monkeypatch.setattr(
        cloud,
        "provisioner_for",
        lambda _version, _modules: ClusterProvisioner(runner=runner),
    )
    monkeypatch.setattr(cloud, "require_install_tools", lambda: None)
    serve_spec(arena, GCP_SPEC)
    arena.routes[("GET", f"clusters/{CLUSTER}")] = {
        **CLUSTER_VIEW,
        "provider": "gcp",
        "role": "training",
        "status": "Connected",
    }
    arena.routes[("POST", f"clusters/{CLUSTER}/disable")] = {"status": "Disabled"}
    arena.routes[("POST", f"clusters/{CLUSTER}/provision/destroyed")] = {}
    return out_dir, tf_dir


def test_cli_create_pushes_errored_state_before_plan_and_apply(
    arena: FakeArena, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Promises 1, 2 & 7: ``arena clusters create`` recovers errored.tfstate before plan/apply."""
    fake = FakeTerraform()
    out_dir, tf_dir = wire_state_recovery_cli(arena, tmp_path, monkeypatch, fake)
    errored = write_errored_state(tf_dir, make_state(value=SECRET_SENTINEL))

    result = run("create", CLUSTER, "--yes", "--output-dir", str(out_dir))

    assert result.exit_code == 0, result.output
    assert not errored.exists()
    assert SECRET_SENTINEL not in result.output
    assert_saved_notice(result.output, exact_lines=False)
    verbs = [call.args[:2] for call in fake.calls]
    assert verbs[:2] == [["init", "-input=false"], ["state", "pull"]]
    assert_state_push_args(fake.calls[2].args)
    assert verbs.index(["state", "push"]) < verbs.index(["plan", "-input=false"])
    assert verbs.index(["plan", "-input=false"]) < verbs.index(
        ["apply", "-input=false"]
    )


def test_cli_create_stops_when_errored_state_push_fails(
    arena: FakeArena, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Promises 3 & 7: ``arena clusters create`` exits 1 and runs no plan/apply on push failure."""
    reason = "Failed to persist state: dial tcp: connection refused"
    fake = FakeTerraform(push_rc=1, push_stderr=reason)
    out_dir, tf_dir = wire_state_recovery_cli(arena, tmp_path, monkeypatch, fake)
    errored = write_errored_state(tf_dir, make_state(value=SECRET_SENTINEL))
    original = errored.read_text(encoding="utf-8")

    result = run("create", CLUSTER, "--yes", "--output-dir", str(out_dir))

    assert result.exit_code == 1
    assert errored.read_text(encoding="utf-8") == original
    assert SECRET_SENTINEL not in result.output
    assert_push_failure_message(result.output, reason)
    assert all(call.args[0] not in ("plan", "apply", "destroy") for call in fake.calls)


def test_cli_create_failed_apply_leaving_errored_state_tells_user_repeating_saves_state_first(
    arena: FakeArena, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Promises 6 & 7: failed apply leaving errored.tfstate advises repeating create to save state first."""

    def fail_apply(
        args: list[str], cwd: Path
    ) -> subprocess.CompletedProcess[str] | None:
        if args[0] == "apply":
            write_errored_state(cwd, make_state(value=SECRET_SENTINEL))
            return subprocess.CompletedProcess(
                ["terraform", *args], 1, "", "Failed to save state"
            )
        return None

    fake = FakeTerraform(on_call=fail_apply)
    out_dir, tf_dir = wire_state_recovery_cli(arena, tmp_path, monkeypatch, fake)

    result = run("create", CLUSTER, "--yes", "--output-dir", str(out_dir))

    assert result.exit_code == 1
    assert (tf_dir / "errored.tfstate").is_file()
    assert SECRET_SENTINEL not in result.output
    assert f"arena clusters create {CLUSTER}" in result.output
    assert_state_change_failure_message(result.output)


def test_cli_destroy_pushes_errored_state_before_state_list_and_destroy(
    arena: FakeArena, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Promises 1, 2 & 7: ``arena clusters destroy`` recovers errored.tfstate before state list/destroy."""
    fake = FakeTerraform()
    out_dir, tf_dir = wire_state_recovery_cli(arena, tmp_path, monkeypatch, fake)
    errored = write_errored_state(tf_dir, make_state(value=SECRET_SENTINEL))

    result = run("destroy", CLUSTER, "--yes", "--output-dir", str(out_dir))

    assert result.exit_code == 0, result.output
    assert not errored.exists()
    assert SECRET_SENTINEL not in result.output
    assert_saved_notice(result.output, exact_lines=False)
    verbs = [call.args[:2] for call in fake.calls]
    assert verbs[:2] == [["init", "-input=false"], ["state", "pull"]]
    assert_state_push_args(fake.calls[2].args)
    assert verbs.index(["state", "push"]) < verbs.index(["state", "list"])
    assert verbs.index(["state", "list"]) < verbs.index(["destroy", "-input=false"])


def test_cli_destroy_stops_when_errored_state_push_fails(
    arena: FakeArena, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Promises 3 & 7: ``arena clusters destroy`` exits 1 and destroys nothing on push failure."""
    reason = "Failed to persist state: HTTP error: 403"
    fake = FakeTerraform(push_rc=1, push_stderr=reason)
    out_dir, tf_dir = wire_state_recovery_cli(arena, tmp_path, monkeypatch, fake)
    errored = write_errored_state(tf_dir, make_state(value=SECRET_SENTINEL))
    original = errored.read_text(encoding="utf-8")

    result = run("destroy", CLUSTER, "--yes", "--output-dir", str(out_dir))

    assert result.exit_code == 1
    assert errored.read_text(encoding="utf-8") == original
    assert SECRET_SENTINEL not in result.output
    assert_push_failure_message(result.output, reason)
    assert all(call.args[0] != "destroy" for call in fake.calls)


def test_cli_outputs_never_reads_old_state_while_errored_state_exists(
    arena: FakeArena, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Promises 1 & 7: read-only ``arena clusters outputs`` either pushes errored.tfstate first or refuses."""
    fake = FakeTerraform()
    _out_dir, tf_dir = wire_state_recovery_cli(arena, tmp_path, monkeypatch, fake)
    errored = write_errored_state(tf_dir, make_state(value=SECRET_SENTINEL))
    original = errored.read_text(encoding="utf-8")

    result = run("outputs", CLUSTER, "--state-dir", str(tf_dir))

    assert SECRET_SENTINEL not in result.output
    verbs = [call.args[:2] for call in fake.calls]
    if result.exit_code == 0:
        assert ["state", "pull"] in verbs
        assert ["state", "push"] in verbs
        pull_idx = verbs.index(["state", "pull"])
        push_idx = verbs.index(["state", "push"])
        assert_state_push_args(fake.calls[push_idx].args)
        assert (
            verbs.index(["init", "-input=false"])
            < pull_idx
            < push_idx
            < verbs.index(["output", "-json"])
        )
        assert not errored.exists()
        assert_saved_notice(result.output, exact_lines=False)
        assert "acme-0a1b2c3d" in result.output
    else:
        assert result.exit_code == 1
        assert ["output", "-json"] not in verbs
        assert errored.read_text(encoding="utf-8") == original
        assert re.search(
            r"errored\.tfstate|unsaved|state", result.output, re.IGNORECASE
        )


def test_cli_outputs_stops_without_reading_outputs_when_errored_state_push_fails(
    arena: FakeArena, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Promises 1, 3 & 7: ``arena clusters outputs`` never reads outputs if push fails."""
    reason = "Failed to persist state: HTTP error: 500"
    fake = FakeTerraform(push_rc=1, push_stderr=reason)
    _out_dir, tf_dir = wire_state_recovery_cli(arena, tmp_path, monkeypatch, fake)
    errored = write_errored_state(tf_dir, make_state(value=SECRET_SENTINEL))
    original = errored.read_text(encoding="utf-8")

    result = run("outputs", CLUSTER, "--state-dir", str(tf_dir))

    assert result.exit_code == 1
    assert errored.read_text(encoding="utf-8") == original
    assert SECRET_SENTINEL not in result.output
    assert all(call.args[0] != "output" for call in fake.calls)


@pytest.mark.parametrize("method", ["plan", "cluster_exists", "write_kubeconfig"])
def test_provisioner_other_state_commands_handle_errored_state_after_init(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, method: str
) -> None:
    """Promise 1: provisioner.plan, cluster_exists, and write_kubeconfig never read stale state."""
    tf_dir = tmp_path / "terraform"
    tf_dir.mkdir()
    errored = write_errored_state(tf_dir, make_state())
    original = errored.read_text(encoding="utf-8")
    fake = FakeTerraform()
    provider = state_recovery_provider(tf_dir, tmp_path / "kubeconfig")
    monkeypatch.setattr(provisioner, "get_provider", lambda _name: provider)
    prov = ClusterProvisioner(runner=TerraformRunner(run=fake))
    spec = ClusterSpec.from_dict(GCP_SPEC)

    if method == "plan":
        prov.plan(spec, tf_dir)
        verbs = [call.args[:2] for call in fake.calls]
        assert verbs[:2] == [["init", "-input=false"], ["state", "pull"]]
        assert_state_push_args(fake.calls[2].args)
        assert not errored.exists()
        return

    refusal: str | None = None
    try:
        if method == "cluster_exists":
            prov.cluster_exists(spec, tf_dir)
        else:
            prov.write_kubeconfig(spec, tf_dir, tmp_path)
    except click.ClickException as caught:
        refusal = caught.message

    verbs = [call.args[:2] for call in fake.calls]
    if refusal is not None:
        assert ["state", "list"] not in verbs
        assert ["output", "-json"] not in verbs
        assert errored.read_text(encoding="utf-8") == original
        assert re.search(r"errored\.tfstate|unsaved|state", refusal, re.IGNORECASE)
    else:
        assert verbs[:2] == [["init", "-input=false"], ["state", "pull"]]
        assert_state_push_args(fake.calls[2].args)
        assert not errored.exists()


@pytest.mark.parametrize("delete_storage", [False, True])
def test_cli_destroy_refuses_to_record_destroyed_when_state_missing_with_errored_state(
    arena: FakeArena,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    delete_storage: bool,
) -> None:
    """L3: destroy stops and never records destroyed while errored.tfstate exists and no saved state was found."""
    fake = FakeTerraform()
    out_dir, tf_dir = wire_state_recovery_cli(
        arena, tmp_path, monkeypatch, fake, remote_state=False
    )
    arena.routes[("DELETE", f"clusters/{CLUSTER}")] = 204
    errored = write_errored_state(tf_dir, make_state(value=SECRET_SENTINEL))
    original = errored.read_bytes()

    args = ["destroy", CLUSTER, "--yes", "--output-dir", str(out_dir)]
    if delete_storage:
        args.append("--delete-storage")
    result = run(*args)

    assert result.exit_code == 1
    assert "errored.tfstate" in result.output
    assert SECRET_SENTINEL not in result.output
    assert errored.read_bytes() == original
    assert ("POST", f"clusters/{CLUSTER}/provision/destroyed") not in arena.paths()
    assert ("DELETE", f"clusters/{CLUSTER}") not in arena.paths()


@pytest.mark.parametrize("cloud_name", ["aws", "gcp", "nebius", "azure"])
@pytest.mark.parametrize("delete_storage", [False, True])
def test_provisioner_destroy_refuses_missing_state_with_errored_state_on_all_four_clouds(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cloud_name: str,
    delete_storage: bool,
) -> None:
    """L3 + Promise 9: ClusterProvisioner.destroy stops naming errored.tfstate on all four clouds."""
    tf_dir = tmp_path / "terraform"
    tf_dir.mkdir()
    errored = write_errored_state(tf_dir, make_state(value=SECRET_SENTINEL))
    original = errored.read_bytes()
    fake = FakeTerraform()
    provider = state_recovery_provider(
        tf_dir, tmp_path / "kubeconfig", remote_state=False
    )
    monkeypatch.setattr(provisioner, "get_provider", lambda _name: provider)
    prov = ClusterProvisioner(runner=TerraformRunner(run=fake))

    with pytest.raises(click.ClickException) as caught:
        prov.destroy(
            cloud_spec(cloud_name),
            tf_dir,
            before_teardown=lambda: None,
            delete_storage=delete_storage,
        )

    assert "errored.tfstate" in caught.value.message
    assert SECRET_SENTINEL not in caught.value.message
    assert errored.read_bytes() == original


@pytest.mark.parametrize(
    ("zone", "pv_name"),
    [
        pytest.param("eu-west-2b", "pvc-0a1b2c3d", id="aws"),
        pytest.param("us-central1-a", "pvc-9f8e7d6c", id="gcp"),
    ],
)
def test_health_displays_remembered_trace_zone_and_repair_instruction(
    arena: FakeArena, zone: str, pv_name: str
) -> None:
    """MKT39aa promise 9: CLI shows the remembered trace zone and repair instruction from the API."""
    message = f"Traces are not being saved. The trace database last used this disk in zone {zone}."
    fix = (
        f"Bring up or uncordon an eligible node in zone {zone} so the database "
        f"reattaches without losing traces, or check `kubectl get pv {pv_name} "
        "-o jsonpath='{.spec.nodeAffinity}'` for other affinity constraints."
    )
    arena.routes[("GET", f"clusters/{CLUSTER}/health")] = {
        "checks": [
            {
                "id": "traces",
                "title": "Trace storage",
                "status": "failing",
                "message": message,
                "fix": fix,
            }
        ]
    }

    result = run("health", CLUSTER)

    assert result.exit_code == 0, result.output
    assert "Trace storage" in result.output
    assert "failing" in result.output
    assert message in result.output
    assert fix in result.output
