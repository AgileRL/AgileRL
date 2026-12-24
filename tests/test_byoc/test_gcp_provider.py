# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""The GCP provider: the gcloud login check, the state backend, and the
kubeconfig and job network it takes from Terraform's outputs.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import click
import pytest

from agilerl.byoc.cloud import ProvisionedClusterApi
from agilerl.byoc.provisioning.providers import get_provider
from agilerl.byoc.provisioning.providers.base import (
    AdoptResources,
    BeforeDestroy,
    DestroyExclusions,
)
from agilerl.byoc.provisioning.providers.gcp import gcloud
from agilerl.byoc.provisioning.providers.gcp import provider as gcp_provider
from agilerl.byoc.provisioning.providers.gcp.gcloud import require_gcloud_login
from agilerl.byoc.provisioning.spec import ClusterSpec
from agilerl.byoc.provisioning.terraform import ClusterOutputs

from .test_provisioned_cluster_spec import GCP_SPEC

OUTPUTS = {
    "cluster_name": "acme-0a1b2c3d",
    "context": "gke_acme-arena-1_europe-west4_acme-0a1b2c3d",
    "region": "europe-west4",
    "project_id": "acme-arena-1",
    "storage_access_key_id": "GOOG1EKEY",
    "storage_secret_access_key": "hmac-secret",
    "job_network": {
        "provisionerServiceAccount": "arena-0a1b2c3d-prov@acme-arena-1.iam.gserviceaccount.com",
        "jobServiceAccount": "arena-0a1b2c3d-job@acme-arena-1.iam.gserviceaccount.com",
        "network": "arena-0a1b2c3d-vpc",
        "subnetworkPrefix": "arena-0a1b2c3d",
        "networkTag": "arena-0a1b2c3d-job",
    },
}


class FakeGcloud:
    """Answers gcloud calls by their arguments, and records them."""

    def __init__(self, answers: dict[tuple[str, ...], tuple[int, str]]) -> None:
        self.answers = answers
        self.calls: list[tuple[list[str], dict[str, str] | None]] = []

    def __call__(
        self, argv: list[str], env: dict[str, str] | None = None, **_: object
    ) -> subprocess.CompletedProcess:
        args = tuple(argv[1:])
        self.calls.append((argv, env))
        if args[:3] == ("container", "clusters", "get-credentials"):
            Path(env["KUBECONFIG"]).write_text("apiVersion: v1\n")
            return subprocess.CompletedProcess(argv, 0, "", "")
        code, stdout = self.answers[args]
        return subprocess.CompletedProcess(
            argv, code, stdout, "" if code == 0 else "ERROR"
        )


@pytest.fixture(autouse=True)
def gcloud_on_path(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(gcloud.shutil, "which", lambda name: f"/usr/bin/{name}")


def login(token: int, project: str) -> FakeGcloud:
    return FakeGcloud(
        {
            ("auth", "application-default", "print-access-token"): (token, "ya29.x\n"),
            ("config", "get-value", "project"): (0, f"{project}\n"),
        }
    )


def test_the_login_check_passes_with_credentials_and_the_registered_project() -> None:
    require_gcloud_login("acme-arena-1", run=login(0, "acme-arena-1"))


def test_the_login_check_asks_for_application_default_credentials() -> None:
    with pytest.raises(click.ClickException, match="application-default login"):
        require_gcloud_login("acme-arena-1", run=login(1, "acme-arena-1"))


@pytest.mark.parametrize(
    ("project", "named"),
    [("other-project", "project other-project"), ("", "no project")],
)
def test_the_login_check_refuses_another_project(project: str, named: str) -> None:
    with pytest.raises(click.ClickException) as raised:
        require_gcloud_login("acme-arena-1", run=login(0, project))

    assert f"gcloud is configured for {named}" in raised.value.message
    assert "gcloud config set project acme-arena-1" in raised.value.message


def test_state_goes_in_the_gcs_bucket_under_the_clusters_prefix(tmp_path: Path) -> None:
    spec = ClusterSpec.from_dict(GCP_SPEC)

    get_provider("gcp").write_backend(tmp_path, spec)

    assert (tmp_path / "backend.tf").read_text() == (
        "terraform {\n"
        '  backend "gcs" {\n'
        '    bucket = "acme-0a1b2c3d-tfstate"\n'
        '    prefix = "clusters/acme-0a1b2c3d"\n'
        "  }\n"
        "}\n"
    )


def test_outputs_give_the_kubeconfig_and_the_job_network_arena_installs_with(
    tmp_path: Path,
) -> None:
    run = FakeGcloud({})

    outputs = get_provider("gcp").cluster_outputs(OUTPUTS, tmp_path, run)

    argv, env = run.calls[0]
    assert argv[1:] == [
        "container",
        "clusters",
        "get-credentials",
        "acme-0a1b2c3d",
        "--region",
        "europe-west4",
        "--project",
        "acme-arena-1",
        "--dns-endpoint",
    ]
    assert env is not None
    assert env["KUBECONFIG"] == str(tmp_path / "kubeconfig")
    assert outputs.kubeconfig_path.is_file()
    assert outputs.job_network == OUTPUTS["job_network"]


def test_a_module_from_2_2_0_also_names_where_the_provisioner_opens_egress(
    tmp_path: Path,
) -> None:
    egress = {"routerPrefix": "arena-0a1b2c3d", "homeRegion": "europe-west4"}
    values = {**OUTPUTS, "job_network": {**OUTPUTS["job_network"], "egress": egress}}

    outputs = get_provider("gcp").cluster_outputs(values, tmp_path, FakeGcloud({}))

    assert outputs.job_network == values["job_network"]


@pytest.mark.parametrize(
    "job_network", [None, {"network": "arena-0a1b2c3d-vpc"}, "arena-0a1b2c3d-vpc"]
)
def test_a_missing_or_partial_job_network_is_named(
    tmp_path: Path, job_network: object
) -> None:
    values = {**OUTPUTS, "job_network": job_network}

    with pytest.raises(click.ClickException, match="job_network"):
        get_provider("gcp").cluster_outputs(values, tmp_path, FakeGcloud({}))


@pytest.mark.parametrize("network", [{"network": "arena-0a1b2c3d-vpc"}, None])
def test_the_install_request_sends_the_job_network_under_the_provider(
    tmp_path: Path, network: dict[str, str] | None
) -> None:
    sent: list[dict] = []

    class Client:
        def request(
            self, method: str, path: str, json: dict, min_timeout: float
        ) -> dict:
            sent.append({"method": method, "path": path, "json": json})
            return {}

    outputs = ClusterOutputs(
        cluster_name="acme-0a1b2c3d",
        context="ctx",
        kubeconfig_path=tmp_path / "kubeconfig",
        storage_access_key_id="k",
        storage_secret_access_key="s",
        worker_node_group_ids={},
        job_network=network,
    )

    ProvisionedClusterApi(Client(), "01JF8Z5R2M3N4P5Q6R7S8T9V0W").install(
        "gcp", outputs, "kube-system-uid"
    )

    assert sent == [
        {
            "method": "POST",
            "path": "clusters/01JF8Z5R2M3N4P5Q6R7S8T9V0W/provision/install",
            "json": {"gatewayApiParentRefs": None, "kubeSystemUid": "kube-system-uid"}
            | ({"gcp": network} if network else {}),
        }
    ]


@pytest.mark.parametrize("delete_storage", [False, True])
def test_destroy_keeps_the_apis_and_the_bucket_unless_asked(
    delete_storage: bool,
) -> None:
    spec = ClusterSpec.from_dict(GCP_SPEC)

    kept = get_provider("gcp").destroy_exclusions(
        DestroyExclusions(spec, delete_storage)
    )

    assert "google_project_service.apis" in kept
    assert ("google_storage_bucket.arena_data" in kept) is not delete_storage


OWN_PREFIX = GCP_SPEC["gcp"]["name_prefix"]
OWN_VM = f"{OWN_PREFIX}-1073741824-europe-west4-a-gpu-0"
OWN_UNLABELLED_VM = f"{OWN_PREFIX}-1073741825-europe-west4-b-head-0"
OWN_RESERVATION = f"{OWN_PREFIX}-1073741824-europe-west4-a"
# Everything in a project shared with Arena's own platform (byoc-d69) and
# another customer cluster (byoc-c9z8y), as gcloud lists it.
SHARED_PROJECT = {
    "instances": [
        {"name": OWN_VM, "labels": {"arena-provisioner": OWN_PREFIX}},
        {"name": OWN_UNLABELLED_VM},
        {
            "name": f"{OWN_PREFIX}-1073741826-europe-west4-c-head-0",
            "labels": {"arena-provisioner": "byoc-c9z8y"},
        },
        {
            "name": "byoc-d69-5848-asia-east1-b-head-0",
            "labels": {"arena-provisioner": "byoc-d69"},
        },
        {
            "name": "byoc-c9z8y-1073741824-europe-west4-a-gpu-0",
            "labels": {"arena-provisioner": "byoc-c9z8y"},
        },
    ],
    "reservations": [
        {"name": OWN_RESERVATION},
        {"name": "byoc-d69-5848-asia-east1-b"},
        {"name": "byoc-c9z8y-1073741824-europe-west4-a"},
    ],
}


def job_listing(
    listed: dict[str, list[dict[str, object]]], spec: ClusterSpec
) -> FakeGcloud:
    """gcloud answering the listing of *spec*'s name prefix with all of *listed*."""
    prefix = spec.gcp_cloud().name_prefix
    return FakeGcloud(
        {
            (
                "compute",
                kind,
                "list",
                "--project",
                "acme-arena-1",
                f"--filter=name ~ ^{prefix}-"
                + (
                    ""
                    if kind == "reservations"
                    else f" OR labels.arena-provisioner={prefix}"
                ),
                "--format=json(name,labels)",
            ): (0, json.dumps(items))
            for kind, items in listed.items()
        }
    )


def gcp_spec_with_prefix(name_prefix: str) -> ClusterSpec:
    return ClusterSpec.from_dict(
        {**GCP_SPEC, "gcp": {**GCP_SPEC["gcp"], "name_prefix": name_prefix}}
    )


def test_job_machines_are_only_this_clusters_vms_and_reservations() -> None:
    spec = ClusterSpec.from_dict(GCP_SPEC)

    machines = gcloud.job_machines(spec, run=job_listing(SHARED_PROJECT, spec))

    assert machines == [OWN_VM, OWN_UNLABELLED_VM, OWN_RESERVATION]


def test_job_machines_of_an_empty_project_is_empty() -> None:
    spec = ClusterSpec.from_dict(GCP_SPEC)
    empty = {"instances": [], "reservations": []}

    assert gcloud.job_machines(spec, run=job_listing(empty, spec)) == []


def test_another_cluster_in_the_project_sees_none_of_this_clusters_machines() -> None:
    other = gcp_spec_with_prefix("byoc-c9z8y")

    machines = gcloud.job_machines(other, run=job_listing(SHARED_PROJECT, other))

    # The label decides: the VM named like ours but labelled byoc-c9z8y is its.
    assert machines == [
        f"{OWN_PREFIX}-1073741826-europe-west4-c-head-0",
        "byoc-c9z8y-1073741824-europe-west4-a-gpu-0",
        "byoc-c9z8y-1073741824-europe-west4-a",
    ]


def test_a_prefix_that_starts_another_clusters_prefix_does_not_match_it() -> None:
    shorter = gcp_spec_with_prefix(OWN_PREFIX[:-1])
    listed = {
        "instances": [{"name": OWN_VM}],
        "reservations": [{"name": OWN_RESERVATION}],
    }

    assert gcloud.job_machines(shorter, run=job_listing(listed, shorter)) == []


def test_destroy_waits_for_the_provisioners_job_vms(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    query = BeforeDestroy(ClusterSpec.from_dict(GCP_SPEC), tmp_path, StateRunner({}))

    monkeypatch.setattr(gcp_provider, "job_machines", lambda spec: [OWN_VM])
    with pytest.raises(click.ClickException, match=OWN_VM):
        get_provider("gcp").before_destroy(query)

    monkeypatch.setattr(gcp_provider, "job_machines", lambda spec: [])
    get_provider("gcp").before_destroy(query)


def test_a_gcp_spec_keeps_state_under_its_own_prefix() -> None:
    state = {**GCP_SPEC["terraform_state"], "key": "x"}
    spec = ClusterSpec.from_dict({**GCP_SPEC, "terraform_state": state})

    with pytest.raises(click.ClickException, match=r"terraform_state\.key"):
        get_provider("gcp").validate(spec)


def test_job_regions_are_the_regions_with_a_gpu_quota() -> None:
    listed = [
        {
            "name": "europe-west4",
            "quotas": [{"metric": "NVIDIA_H100_GPUS", "limit": 8.0}],
        },
        {"name": "us-east1", "quotas": [{"metric": "NVIDIA_L4_GPUS", "limit": 0.0}]},
        {"name": "us-central1", "quotas": [{"metric": "CPUS", "limit": 24.0}]},
        {
            "name": "asia-east1",
            "quotas": [{"metric": "PREEMPTIBLE_NVIDIA_A100_GPUS", "limit": 16.0}],
        },
    ]
    run = FakeGcloud(
        {
            (
                "compute",
                "regions",
                "list",
                "--project",
                "acme-arena-1",
                "--format=json",
            ): (0, json.dumps(listed))
        }
    )

    found = gcloud.regions_with_gpu_quota(
        "acme-arena-1", ["asia-east1", "us-east1", "us-central1", "europe-west4"], run
    )

    assert found == ["asia-east1", "europe-west4"]


class StateRunner:
    """A Terraform runner whose state holds *state*, by address."""

    def __init__(self, state: dict[str, dict[str, object]]) -> None:
        self.state = state

    def state_attributes(self, work_dir: Path) -> dict[str, dict[str, object]]:
        return self.state


LEGACY_STATE = {
    'google_compute_router.nat["europe-west4"]': {
        "id": "projects/acme-arena-1/regions/europe-west4/routers/arena-0a1b2c3d-europe-west4",
        "name": "arena-0a1b2c3d-europe-west4",
    },
    'google_compute_router_nat.nat["europe-west4"]': {
        "id": "acme-arena-1/europe-west4/arena-0a1b2c3d-europe-west4/arena-0a1b2c3d-europe-west4",
        "name": "arena-0a1b2c3d-europe-west4",
    },
    'google_compute_router.nat["us-east1"]': {
        "id": "projects/acme-arena-1/regions/us-east1/routers/arena-0a1b2c3d-us-east1",
        "name": "arena-0a1b2c3d-us-east1",
    },
}


def test_a_cluster_from_before_2_2_0_keeps_its_home_router_under_the_new_address(
    tmp_path: Path,
) -> None:
    query = AdoptResources(
        ClusterSpec.from_dict(GCP_SPEC), tmp_path, StateRunner(LEGACY_STATE)
    )

    ids = get_provider("gcp").import_ids(query)

    assert ids == {
        "google_compute_router.home": LEGACY_STATE[
            'google_compute_router.nat["europe-west4"]'
        ]["id"],
        "google_compute_router_nat.home": LEGACY_STATE[
            'google_compute_router_nat.nat["europe-west4"]'
        ]["id"],
    }


def test_a_new_cluster_adopts_no_router(tmp_path: Path) -> None:
    query = AdoptResources(ClusterSpec.from_dict(GCP_SPEC), tmp_path, StateRunner({}))

    assert get_provider("gcp").import_ids(query) == {}


def router_listing(routers: list[tuple[str, str]], deleted: list[str]) -> FakeGcloud:
    """gcloud listing *routers* (name, region) on the cluster's network, and deleting *deleted*."""
    listed = [
        {
            "name": name,
            "region": f"https://www.googleapis.com/compute/v1/projects/acme-arena-1/regions/{region}",
        }
        for name, region in routers
    ]
    regions = dict(routers)
    answers: dict[tuple[str, ...], tuple[int, str]] = {
        (
            "compute",
            "routers",
            "list",
            "--project",
            "acme-arena-1",
            "--filter=network ~ /arena-0a1b2c3d-vpc$",
            "--format=json(name,region)",
        ): (0, json.dumps(listed)),
    }
    for name in deleted:
        answers[
            (
                "compute",
                "routers",
                "delete",
                name,
                "--project",
                "acme-arena-1",
                "--region",
                regions[name],
                "--quiet",
            )
        ] = (0, "")
    return FakeGcloud(answers)


def test_destroy_deletes_the_job_routers_terraform_does_not_hold(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    state = {
        "google_compute_network.arena": {"name": "arena-0a1b2c3d-vpc"},
        "google_compute_router.home": {"name": "arena-0a1b2c3d-europe-west4"},
    }
    routers = [
        ("arena-0a1b2c3d-europe-west4", "europe-west4"),
        ("arena-0a1b2c3d-us-east1", "us-east1"),
        ("arena-0a1b2c3d-asia-east1", "asia-east1"),
    ]
    run = router_listing(
        routers, ["arena-0a1b2c3d-us-east1", "arena-0a1b2c3d-asia-east1"]
    )
    monkeypatch.setattr(gcp_provider, "job_machines", lambda spec: [])
    monkeypatch.setattr(
        gcp_provider,
        "delete_job_routers",
        lambda spec, network, keep: gcloud.delete_job_routers(spec, network, keep, run),
    )

    get_provider("gcp").before_destroy(
        BeforeDestroy(ClusterSpec.from_dict(GCP_SPEC), tmp_path, StateRunner(state))
    )

    deletes = [argv[4] for argv, _ in run.calls if argv[3] == "delete"]
    assert deletes == ["arena-0a1b2c3d-us-east1", "arena-0a1b2c3d-asia-east1"]


def test_destroy_of_a_cluster_from_before_2_2_0_deletes_every_router_on_its_network(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Its routers are still at the old addresses, which the destroy forgets.
    state = {
        "google_compute_network.arena": {"name": "arena-0a1b2c3d-vpc"},
        **LEGACY_STATE,
    }
    routers = [
        ("arena-0a1b2c3d-europe-west4", "europe-west4"),
        ("arena-0a1b2c3d-us-east1", "us-east1"),
    ]
    run = router_listing(routers, [name for name, _ in routers])
    monkeypatch.setattr(gcp_provider, "job_machines", lambda spec: [])
    monkeypatch.setattr(
        gcp_provider,
        "delete_job_routers",
        lambda spec, network, keep: gcloud.delete_job_routers(spec, network, keep, run),
    )

    get_provider("gcp").before_destroy(
        BeforeDestroy(ClusterSpec.from_dict(GCP_SPEC), tmp_path, StateRunner(state))
    )

    deletes = [argv[4] for argv, _ in run.calls if argv[3] == "delete"]
    assert deletes == ["arena-0a1b2c3d-europe-west4", "arena-0a1b2c3d-us-east1"]
