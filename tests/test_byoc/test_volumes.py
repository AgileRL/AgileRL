# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""The AWS default StorageClass and volume release on EKS and GKE."""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import pytest
import yaml

from agilerl.byoc.provisioning.providers import get_provider
from agilerl.byoc.provisioning.providers.aws.filesystem import (
    ensure_default_storage_class,
)
from agilerl.byoc.provisioning.providers.base import BeforeDestroy
from agilerl.byoc.provisioning.spec import ClusterSpec
from agilerl.byoc.provisioning.terraform import TerraformRunner

from .test_provisioned_cluster_spec import AWS_SPEC, GCP_SPEC

pytestmark = pytest.mark.usefixtures("idle_hosts")


def test_the_default_storage_class_is_gp3_on_the_ebs_csi_driver(
    tmp_path: Path,
) -> None:
    applied: list[dict] = []

    def run(argv: list[str], input: str, **_: object) -> subprocess.CompletedProcess:
        applied.extend(yaml.safe_load_all(input))
        return subprocess.CompletedProcess(argv, 0, "", "")

    ensure_default_storage_class(tmp_path / "kubeconfig", run)

    [storage_class] = applied
    assert storage_class["kind"] == "StorageClass"
    assert (
        storage_class["metadata"]["annotations"][
            "storageclass.kubernetes.io/is-default-class"
        ]
        == "true"
    )
    assert storage_class["provisioner"] == "ebs.csi.aws.com"
    assert storage_class["parameters"]["type"] == "gp3"


@dataclass
class FakeCluster:
    """The host tracks disks separately from claims until Kubernetes reclaims them."""

    claims: list[tuple[str, str]] = field(default_factory=list)
    printed: str = ""
    kept: set[str] = field(default_factory=set)
    mounted: set[str] = field(default_factory=set)
    deleted: list[str] = field(default_factory=list)
    waited: list[str] = field(default_factory=list)
    failure: str = ""
    config: Path | None = None
    state: dict[str, str] = field(default_factory=dict)
    volumes: dict[str, dict] = field(default_factory=dict)
    elapsed: float = 0
    limits: list[tuple[float, float | None]] = field(default_factory=list)

    def add_volume(
        self, name: str, driver: str, policy: str = "Delete", phase: str = "Bound"
    ) -> None:
        self.volumes[name] = {
            "metadata": {"name": name},
            "spec": {
                "csi": {"driver": driver, "volumeHandle": f"disk-{name}"},
                "persistentVolumeReclaimPolicy": policy,
            },
            "status": {"phase": phase},
        }

    def timed_run(
        self, argv: list[str], **kwargs: object
    ) -> subprocess.CompletedProcess:
        if Path(argv[0]).name in {"gcloud", "kubectl"}:
            timeout = kwargs.get("timeout")
            self.limits.append((self.elapsed, timeout))
            if (
                argv[1:3] == ["delete", "pvc"]
                and self.mounted
                and "--wait=false" not in argv
            ):
                if self.failure == "hung":
                    self.elapsed += timeout
                    raise subprocess.TimeoutExpired(argv, timeout)
                duration = argv[argv.index("--timeout") + 1]
                self.elapsed += int(duration.removesuffix("s"))
            elif self.failure == "slow" and argv[1] == "delete":
                self.elapsed = 600
            elif self.failure == "timeout" and (
                argv[1] == "container" or argv[1] == "wait"
            ):
                raise subprocess.TimeoutExpired(argv, timeout or 0)
            else:
                self.elapsed += 5
        return subprocess.run(argv, **kwargs)

    def destroy(self, tmp_path: Path, raw: dict = GCP_SPEC) -> None:
        spec = ClusterSpec.from_dict(raw)
        for _, name in self.claims:
            if name != "<none>" and name not in self.volumes:
                self.add_volume(
                    name,
                    "ebs.csi.aws.com" if raw == AWS_SPEC else "pd.csi.storage.gke.io",
                )
        get_provider(spec.provider).before_destroy(
            BeforeDestroy(spec, tmp_path, TerraformRunner(run=self.timed_run))
        )

    def run(
        self, argv: list[str], _input: str, env: dict[str, str], _cwd: Path
    ) -> tuple[int, str, str]:
        args = argv[1:]
        if args[0] == "ec2" and args[1].startswith("describe-"):
            return (
                0,
                '{"SecurityGroups":[],"PlacementGroups":[],"NatGateways":[],"Addresses":[]}',
                "",
            )
        if args[0] == "compute" and args[2] == "list":
            return 0, "[]", ""
        if args[:2] == ["delete", "service"]:
            return 0, "", ""
        if args == ["state", "list"]:
            return 0, "aws_eks_cluster.arena", ""
        if args == ["state", "pull"]:
            if self.failure == "gone":
                return 0, '{"resources":[]}', ""
            attributes = {
                "name": "acme-0a1b2c3d",
                "location": "europe-west4",
                "project": "acme-arena-1",
                **self.state,
            }
            resource = {
                "mode": "managed",
                "type": "google_container_cluster",
                "name": "arena",
                "instances": [{"attributes": attributes}],
            }
            return 0, json.dumps({"resources": [resource]}), ""
        if args[:2] == ["eks", "describe-cluster"]:
            return 0, "ACTIVE", ""
        if args[:2] == ["eks", "update-kubeconfig"]:
            self.config = Path(args[args.index("--kubeconfig") + 1])
            self.config.touch()
            return 0, "", ""
        if args[:3] == ["container", "clusters", "get-credentials"]:
            assert args[3] == "acme-0a1b2c3d"
            assert args[args.index("--project") + 1] == "acme-arena-1"
            assert args[args.index("--region") + 1] == "europe-west4"
            assert self.failure != "gone"
            if self.failure == "credentials":
                return 1, "", "unavailable"
            self.config = Path(env["KUBECONFIG"])
            self.config.touch()
            return 0, "", ""
        assert self.config is not None
        assert env["KUBECONFIG"] == str(self.config)
        if self.failure == "missing tool":
            raise FileNotFoundError(argv[0])
        if args[:2] == ["get", "pvc"]:
            if self.failure == "list":
                return 1, "", "unavailable"
            if "json" in args:
                items = [
                    {
                        "metadata": {"namespace": ns, "name": f"claim-{pv}"},
                        "spec": {} if pv == "<none>" else {"volumeName": pv},
                    }
                    for ns, pv in self.claims
                ]
                return 0, json.dumps({"items": items}), ""
            return 0, "".join(f"{ns}   {pv}\n" for ns, pv in self.claims), ""
        if args[:2] == ["get", "pv"]:
            if self.failure == "verify" and self.deleted:
                return 1, "", "unavailable"
            return 0, json.dumps({"items": list(self.volumes.values())}), ""
        if args[:2] == ["delete", "namespace"]:
            gone = set(args[2 : args.index("--wait=true")])
            self.deleted.extend(sorted(gone))
            for ns, pv in self.claims:
                if ns in gone and pv in self.volumes:
                    self.mounted.discard(pv)
                    self.volumes[pv]["status"]["phase"] = "Released"
            self.claims = [(ns, pv) for ns, pv in self.claims if ns not in gone]
            return 0, "", ""
        if args[:2] == ["delete", "pvc"]:
            namespace = args[args.index("--namespace") + 1]
            if self.failure == "refused" and namespace == "default":
                return 1, "", "forbidden"
            self.deleted.append(f"claims in {namespace}")
            self.claims = [
                (ns, pv)
                for ns, pv in self.claims
                if ns != namespace
                or pv in self.mounted
                or ("--all" not in args and f"claim-{pv}" not in args)
            ]
            if "--wait=false" not in args and any(
                ns == namespace for ns, _ in self.claims
            ):
                return 1, "", "timed out waiting for the condition"
            return 0, "", ""
        if args[:2] == ["wait", "--for=delete"]:
            self.waited.extend(arg for arg in args if arg.startswith("pv/"))
            for pv in self.waited:
                name = pv.removeprefix("pv/")
                if name not in self.kept and all(
                    bound != name for _, bound in self.claims
                ):
                    self.volumes.pop(name, None)
            return int(bool(self.kept)), "", ""
        msg = f"unexpected kubectl call: {args}"
        raise AssertionError(msg)


@pytest.fixture
def cluster() -> FakeCluster:
    return FakeCluster()


@pytest.mark.parametrize("raw", [AWS_SPEC, GCP_SPEC], ids=["eks", "gke"])
def test_destroy_releases_claims_and_waits_only_for_bound_volumes(
    cluster: FakeCluster, tmp_path: Path, capsys: pytest.CaptureFixture[str], raw: dict
) -> None:
    cluster.claims = [("arena", "state"), ("default", "trace"), ("arena", "<none>")]

    cluster.destroy(tmp_path, raw)

    assert cluster.deleted == ["claims in default", "arena"]
    assert cluster.waited == ["pv/state", "pv/trace"]
    assert capsys.readouterr().err == ""


def test_eks_names_the_ebs_volume_that_outlives_its_claim(
    cluster: FakeCluster, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cluster.claims = [("arena", "state")]
    cluster.kept = {"state"}
    cluster.add_volume("state", "ebs.csi.aws.com")
    cluster.volumes["state"]["spec"]["csi"]["volumeHandle"] = "vol-0a"

    cluster.destroy(tmp_path, AWS_SPEC)

    warning = capsys.readouterr().err
    assert "vol-0a" in warning
    assert "EC2" in warning


def test_gke_names_remaining_csi_and_in_tree_disks(
    cluster: FakeCluster, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    disk = "projects/acme-arena-1/zones/europe-west4-a/disks/pvc-trace"
    cluster.claims = [("arena", "state"), ("arena", "trace")]
    cluster.add_volume("state", "pd.csi.storage.gke.io")
    cluster.volumes["state"]["spec"] = {
        "gcePersistentDisk": {"pdName": "pvc-state"},
        "persistentVolumeReclaimPolicy": "Delete",
    }
    cluster.add_volume("trace", "pd.csi.storage.gke.io")
    cluster.volumes["trace"]["spec"]["csi"]["volumeHandle"] = disk
    cluster.kept = {"state", "trace"}

    cluster.destroy(tmp_path)

    warning = capsys.readouterr().err
    assert "pvc-state" in warning
    assert disk in warning
    assert "Compute Engine" in warning


@pytest.mark.parametrize(
    "failure", ["gone", "credentials", "list", "missing tool", "verify"]
)
def test_gke_destroy_continues_with_instructions_to_find_this_clusters_disks(
    cluster: FakeCluster,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    failure: str,
) -> None:
    cluster.claims = [("arena", "state")]
    cluster.failure = failure

    cluster.destroy(tmp_path)

    warning = capsys.readouterr().err
    assert "Compute Engine" in warning
    assert "acme-arena-1" in warning
    assert "arena-cluster=acme-0a1b2c3d" in warning
    assert "goog-k8s-cluster-name=acme-0a1b2c3d" in warning
    if failure == "verify":
        assert "state" in warning
    else:
        assert not cluster.deleted


def test_eks_destroy_goes_on_when_the_cluster_cannot_be_reached(
    cluster: FakeCluster, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cluster.failure = "list"
    cluster.destroy(tmp_path, AWS_SPEC)

    assert "EC2" in capsys.readouterr().err


def test_gke_destroy_with_no_terraform_state_still_points_to_leftover_disks(
    capsys: pytest.CaptureFixture[str],
) -> None:
    get_provider("gcp").check_missing_state(ClusterSpec.from_dict(GCP_SPEC))

    warning = capsys.readouterr().err
    assert "Compute Engine" in warning
    assert "arena-cluster=acme-0a1b2c3d" in warning


@pytest.fixture(
    params=[(AWS_SPEC, "ebs.csi.aws.com"), (GCP_SPEC, "pd.csi.storage.gke.io")],
    ids=["eks", "gke"],
)
def host(request: pytest.FixtureRequest) -> tuple[dict, str]:
    return request.param


def test_retry_waits_for_claimless_disks_and_reports_only_its_remaining_disks(
    cluster: FakeCluster,
    host: tuple[dict, str],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    raw, driver = host
    cluster.add_volume("stuck", driver, phase="Released")
    cluster.add_volume("finishing", driver)
    cluster.volumes["finishing"]["metadata"]["deletionTimestamp"] = (
        "2026-12-29T09:00:00Z"
    )
    cluster.add_volume("foreign", "another.csi.example", phase="Released")
    cluster.add_volume("saved", driver, policy="Retain", phase="Released")
    cluster.kept = {"stuck"}

    cluster.destroy(tmp_path, raw)

    assert sorted(cluster.waited) == ["pv/finishing", "pv/stuck"]
    assert not cluster.deleted
    warning = capsys.readouterr().err
    assert "disk-stuck" in warning
    assert "disk-saved" in warning
    assert "disk-finishing" not in warning
    assert "disk-foreign" not in warning


def test_deleting_a_mixed_namespace_unmounts_the_workload_and_keeps_the_retained_disk(
    cluster: FakeCluster,
    host: tuple[dict, str],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    raw, driver = host
    cluster.claims = [("arena", "saved"), ("arena", "state")]
    cluster.add_volume("saved", driver, policy="Retain")
    cluster.mounted = {"state"}

    cluster.destroy(tmp_path, raw)

    assert cluster.deleted == ["arena"]
    assert not cluster.mounted
    assert cluster.volumes["saved"]["status"]["phase"] == "Released"
    assert cluster.waited == ["pv/state"]
    warning = capsys.readouterr().err
    assert "disk-saved" in warning
    assert "Retain" in warning


def test_one_refused_delete_does_not_skip_waiting_for_other_volumes(
    cluster: FakeCluster,
    host: tuple[dict, str],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    raw, _ = host
    cluster.claims = [("default", "busy"), ("arena", "state")]
    cluster.failure = "refused"

    cluster.destroy(tmp_path, raw)

    assert cluster.waited == ["pv/state"]
    warning = capsys.readouterr().err
    assert "disk-busy" in warning
    assert "disk-state" not in warning


def test_every_release_command_shares_one_ten_minute_budget(
    cluster: FakeCluster, host: tuple[dict, str], tmp_path: Path
) -> None:
    raw, _ = host
    cluster.claims = [("default", "trace"), ("arena", "state")]

    cluster.destroy(tmp_path, raw)

    assert cluster.waited
    assert cluster.limits
    for started, timeout in cluster.limits:
        assert timeout is not None
        assert 0 < timeout <= 600 - started


def test_destroy_warns_and_starts_no_more_commands_after_the_deadline(
    cluster: FakeCluster,
    host: tuple[dict, str],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    raw, _ = host
    cluster.claims = [("default", "trace"), ("arena", "state")]
    cluster.failure = "slow"

    cluster.destroy(tmp_path, raw)

    assert all(started < 600 for started, _ in cluster.limits)
    warning = capsys.readouterr().err
    assert "timed out" in warning.lower()
    assert "disk-state" in warning


def test_a_hung_credential_fetch_or_volume_wait_warns_and_allows_destroy(
    cluster: FakeCluster,
    host: tuple[dict, str],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    raw, _ = host
    cluster.claims = [("arena", "state")]
    cluster.failure = "timeout"

    cluster.destroy(tmp_path, raw)

    warning = capsys.readouterr().err
    assert "timed out" in warning.lower()
    assert ("EC2" if raw == AWS_SPEC else "Compute Engine") in warning


@pytest.mark.parametrize(
    "mismatch", [{"project": "another-project"}, {"location": "us-east1"}]
)
def test_gke_does_not_contact_a_same_named_cluster_in_another_project_or_region(
    cluster: FakeCluster,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    mismatch: dict[str, str],
) -> None:
    cluster.state = mismatch
    cluster.claims = [("arena", "state")]

    cluster.destroy(tmp_path)

    assert cluster.config is None
    assert not cluster.deleted
    assert "Compute Engine" in capsys.readouterr().err


def test_eks_removes_namespaces_with_efs_claims_but_only_waits_for_ebs(
    cluster: FakeCluster, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cluster.claims = [("arena", "shared"), ("arena", "state"), ("data", "extra")]
    cluster.add_volume("shared", "efs.csi.aws.com")
    cluster.add_volume("extra", "efs.csi.aws.com")
    cluster.mounted = {"state"}

    cluster.destroy(tmp_path, AWS_SPEC)

    assert sorted(cluster.deleted) == ["arena", "data"]
    assert cluster.waited == ["pv/state"]
    assert capsys.readouterr().err == ""


@pytest.mark.parametrize("failure", ["mounted", "hung"])
def test_mounted_builtin_claim_leaves_time_to_wait_for_other_disks(
    cluster: FakeCluster,
    host: tuple[dict, str],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    failure: str,
) -> None:
    raw, _ = host
    cluster.claims = [("default", "busy"), ("arena", "state")]
    cluster.mounted = {"busy"}
    cluster.failure = failure
    if failure == "mounted":
        cluster.claims.append(("default", "idle"))

    cluster.destroy(tmp_path, raw)

    assert cluster.claims == [("default", "busy")]
    assert cluster.elapsed < 600
    assert sorted(cluster.waited) == (
        ["pv/idle", "pv/state"] if failure == "mounted" else ["pv/state"]
    )
    warning = capsys.readouterr().err
    assert "disk-busy" in warning
    assert "disk-state" not in warning


def test_missing_policy_defaults_to_retain_without_skipping_other_disks(
    cluster: FakeCluster,
    host: tuple[dict, str],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    raw, driver = host
    cluster.claims = [("default", "saved"), ("arena", "state")]
    cluster.add_volume("saved", driver)
    cluster.volumes["saved"]["spec"].pop("persistentVolumeReclaimPolicy")

    cluster.destroy(tmp_path, raw)

    assert not cluster.claims
    assert cluster.waited == ["pv/state"]
    warning = capsys.readouterr().err
    assert "disk-saved" in warning
    assert "Retain" in warning


def test_null_csi_does_not_block_other_volumes(
    cluster: FakeCluster, host: tuple[dict, str], tmp_path: Path
) -> None:
    raw, _ = host
    cluster.claims = [("arena", "state")]
    cluster.add_volume("other", "another.csi.example")
    cluster.volumes["other"]["spec"]["csi"] = None

    cluster.destroy(tmp_path, raw)

    assert cluster.waited == ["pv/state"]
