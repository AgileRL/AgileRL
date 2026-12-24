# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""The cluster specs Arena's ``GET /api/clusters/{id}/provision/spec`` returns load
as :class:`ClusterSpec`, so ``arena clusters create`` can provision them.

The specs below are the ones the API's own tests expect it to return.
"""

from __future__ import annotations

import copy
import re
from importlib.resources import files
from pathlib import Path
from typing import Any

import pytest
import yaml

from agilerl.byoc.provisioning.defaults import (
    CLUSTER_DEFAULTS,
    supported_kubernetes_version,
)
from agilerl.byoc.provisioning.spec import ClusterSpec, load_cluster_spec

ARENA = {
    "storage": {
        "endpoint": "https://storage.eu-west1.nebius.cloud",
        "bucket": "acme-gpu-0a1b2c3d-data",
        "prefix": None,
        "secret_name": "storage",
    },
    "inference": {
        "domain": "acme-gpu-0a1b2c3d.byoc.example.com",
        "tls_secret_name": None,
    },
    "gateway": {"enable": False, "name": "arena", "ingress_class_name": None},
}

NEBIUS_SPEC: dict[str, Any] = {
    "provider": "nebius",
    "name": "acme-gpu-0a1b2c3d",
    "terraform_state": {"bucket": "acme-gpu-0a1b2c3d-tfstate", "create_bucket": True},
    "values": {"byoc_scope": "customer", "placement": "ephemeral"},
    "arena": ARENA,
    "nebius": {
        "tenant_id": "tenant-e00abc",
        "region": "eu-west1",
        "project_id": None,
        "subnet_id": None,
        "system": {
            "min_node_count": 2,
            "max_node_count": 10,
            "platform": "cpu-d3",
            "preset": "2vcpu-8gb",
        },
        "workers": [],
        "object_storage": {"size_gib": 1000},
        "shared_filesystem": {
            "provision": False,
            "type": "NETWORK_SSD",
            "size_gib": 256,
            "mount_tag": "csi-storage",
        },
        "name_prefix": "byoc-c3d4",
    },
}

AWS_SPEC: dict[str, Any] = {
    "provider": "aws",
    "name": "acme-0a1b2c3d",
    "terraform_state": {"bucket": "acme-0a1b2c3d-tfstate", "create_bucket": True},
    "values": {"byoc_scope": "customer", "placement": "ephemeral"},
    "arena": {
        **ARENA,
        "storage": {
            "endpoint": "https://s3.eu-west-2.amazonaws.com",
            "bucket": "acme-0a1b2c3d-data",
            "prefix": None,
            "secret_name": "storage",
        },
    },
    "aws": {
        "account_id": "123456789012",
        "region": "eu-west-2",
        "system": {
            "min_node_count": 2,
            "max_node_count": 10,
            "instance_type": "t3.xlarge",
        },
        "workers": [],
        "object_storage": {"size_gib": 1000},
        "shared_filesystem": {"provision": False},
        "network_cidr": "10.128.0.0/12",
        "name_prefix": "byoc-c0a1b",
    },
}


GCP_SPEC: dict[str, Any] = {
    "provider": "gcp",
    "name": "acme-0a1b2c3d",
    "terraform_state": {"bucket": "acme-0a1b2c3d-tfstate", "create_bucket": True},
    "values": {"byoc_scope": "customer", "placement": "ephemeral"},
    "arena": {
        **ARENA,
        "storage": {
            "endpoint": "https://storage.googleapis.com",
            "bucket": "acme-0a1b2c3d-data",
            "prefix": None,
            "secret_name": "storage",
        },
    },
    "gcp": {
        "project_id": "acme-arena-1",
        "region": "europe-west4",
        "regions": ["europe-west4"],
        "name_prefix": "byoc-c0a1b",
        "system": {
            "min_node_count": 2,
            "max_node_count": 10,
            "machine_type": "e2-standard-4",
        },
        "network_cidr": "10.64.0.0/15",
    },
}


def test_arenas_nebius_spec_loads_with_its_defaults() -> None:
    spec = ClusterSpec.from_dict(NEBIUS_SPEC)

    nebius = spec.nebius_cloud()
    assert spec.terraform_state.create_bucket
    assert spec.arena.storage.resolved_secret_name() == "storage"
    assert nebius.workers == []
    assert spec.terraform_values()["workers"] == []
    assert nebius.shared_filesystem.size_gib == 256
    assert spec.terraform_values()["storage_bucket_name"] == "acme-gpu-0a1b2c3d-data"


def test_arenas_aws_spec_loads_with_the_account_it_is_for() -> None:
    spec = ClusterSpec.from_dict(AWS_SPEC)

    assert spec.aws_cloud().account_id == "123456789012"
    assert "account_id" not in spec.terraform_values()


@pytest.mark.parametrize(
    ("scope", "placement", "job_vms"),
    [
        ("customer", "ephemeral", True),
        ("customer", "in-cluster", False),
        ("platform", "ephemeral", False),
    ],
)
def test_an_aws_spec_asks_the_module_for_job_vms_only_for_an_ephemeral_customer(
    scope: str, placement: str, job_vms: bool
) -> None:
    raw = copy.deepcopy(AWS_SPEC)
    raw["values"] = {"byoc_scope": scope, "placement": placement}

    values = ClusterSpec.from_dict(raw).terraform_values()

    assert values["job_vms"] is job_vms


def test_an_aws_spec_with_job_vms_gives_the_module_arenas_name_prefix() -> None:
    values = ClusterSpec.from_dict(AWS_SPEC).terraform_values()

    assert values["name_prefix"] == "byoc-c0a1b"


def test_an_aws_spec_with_job_vms_and_no_name_prefix_is_refused() -> None:
    raw = copy.deepcopy(AWS_SPEC)
    del raw["aws"]["name_prefix"]

    with pytest.raises(ValueError, match=r"aws\.name_prefix is required"):
        ClusterSpec.from_dict(raw)


def test_a_nebius_spec_with_job_vms_and_no_name_prefix_is_refused() -> None:
    raw = copy.deepcopy(NEBIUS_SPEC)
    del raw["nebius"]["name_prefix"]

    with pytest.raises(ValueError, match=r"nebius\.name_prefix is required"):
        ClusterSpec.from_dict(raw)


@pytest.mark.parametrize("name_prefix", [None, "byoc-c0a1b"])
def test_an_aws_spec_without_job_vms_gives_the_module_no_name_prefix(
    name_prefix: str | None,
) -> None:
    raw = copy.deepcopy(AWS_SPEC)
    raw["values"] = {"byoc_scope": "customer", "placement": "in-cluster"}
    raw["aws"]["name_prefix"] = name_prefix

    assert "name_prefix" not in ClusterSpec.from_dict(raw).terraform_values()


@pytest.mark.parametrize(
    ("raw_spec", "cloud"), [(AWS_SPEC, "aws"), (NEBIUS_SPEC, "nebius")]
)
@pytest.mark.parametrize("version", ["1.29", "1.18", "latest", "1"])
def test_a_spec_below_the_minimum_kubernetes_is_refused(
    raw_spec: dict, cloud: str, version: str
) -> None:
    raw = copy.deepcopy(raw_spec)
    raw[cloud]["kubernetes_version"] = version

    with pytest.raises(ValueError, match=rf"{cloud}\.kubernetes_version"):
        ClusterSpec.from_dict(raw)


def test_the_default_kubernetes_releases_meet_the_minimum() -> None:
    aws = ClusterSpec.from_dict(AWS_SPEC).aws_cloud()
    nebius = ClusterSpec.from_dict(NEBIUS_SPEC).nebius_cloud()
    raw = copy.deepcopy(AWS_SPEC)
    raw["aws"]["kubernetes_version"] = " 1.30 "

    assert supported_kubernetes_version(aws.kubernetes_version)
    assert supported_kubernetes_version(nebius.kubernetes_version)
    assert ClusterSpec.from_dict(raw).aws_cloud().kubernetes_version == "1.30"


def test_an_aws_spec_gives_the_module_its_other_job_regions_only() -> None:
    raw = copy.deepcopy(AWS_SPEC)
    assert "regions" not in ClusterSpec.from_dict(raw).terraform_values()
    assert ClusterSpec.from_dict(raw).aws_cloud().regions == ["eu-west-2"]

    raw["aws"]["regions"] = ["eu-west-2", "us-east-1"]

    assert ClusterSpec.from_dict(raw).terraform_values()["regions"] == [
        "eu-west-2",
        "us-east-1",
    ]


@pytest.mark.parametrize("regions", [["eu-west-2", "eu-west-2"], ["us-east-1"]])
def test_an_aws_spec_refuses_repeated_regions_or_none_of_its_own(
    regions: list[str],
) -> None:
    raw = copy.deepcopy(AWS_SPEC)
    raw["aws"]["regions"] = regions

    with pytest.raises(ValueError, match=r"aws\.regions"):
        ClusterSpec.from_dict(raw)


def test_an_aws_spec_without_an_account_still_loads() -> None:
    raw = copy.deepcopy(AWS_SPEC)
    del raw["aws"]["account_id"]

    assert ClusterSpec.from_dict(raw).aws_cloud().account_id is None


@pytest.mark.parametrize(
    "account_id", ["12345678901", "12345678901a", " ", "\uff11" * 12, "123456789012\n"]
)
def test_an_aws_account_id_must_be_twelve_digits(account_id: str) -> None:
    raw = copy.deepcopy(AWS_SPEC)
    raw["aws"]["account_id"] = account_id

    with pytest.raises(ValueError, match="account_id"):
        ClusterSpec.from_dict(raw)


def test_arenas_gcp_spec_loads_and_gives_the_module_its_variables() -> None:
    spec = ClusterSpec.from_dict(GCP_SPEC)

    assert spec.values.placement == "ephemeral"
    assert not spec.arena.gateway.enable
    assert spec.terraform_values() == {
        "project_id": "acme-arena-1",
        "name_prefix": "byoc-c0a1b",
        "region": "europe-west4",
        "regions": ["europe-west4"],
        "machine_type": "e2-standard-4",
        "host_min_node_count": 2,
        "host_max_node_count": 10,
        "storage_bucket_name": "acme-0a1b2c3d-data",
        "network_cidr": "10.64.0.0/15",
    }


def test_an_aws_spec_gives_the_module_the_network_block_arena_picked() -> None:
    values = ClusterSpec.from_dict(AWS_SPEC).terraform_values()

    assert values["network_cidr"] == "10.128.0.0/12"


def test_a_new_aws_clusters_spec_asks_the_module_for_one_host_zone() -> None:
    aws = {**AWS_SPEC["aws"], "arena_single_zone": True}

    values = ClusterSpec.from_dict({**AWS_SPEC, "aws": aws}).terraform_values()

    assert values["arena_single_zone"] is True


def test_an_existing_aws_clusters_spec_does_not_mention_host_zones() -> None:
    values = ClusterSpec.from_dict(AWS_SPEC).terraform_values()

    assert "arena_single_zone" not in values


@pytest.mark.parametrize(("raw", "provider"), [(AWS_SPEC, "aws"), (GCP_SPEC, "gcp")])
def test_a_spec_from_before_arena_picked_network_blocks_gives_the_module_none(
    raw: dict, provider: str
) -> None:
    older = copy.deepcopy(raw)
    del older[provider]["network_cidr"]

    values = ClusterSpec.from_dict(older).terraform_values()

    assert "network_cidr" not in values


@pytest.mark.parametrize(
    ("raw", "provider"), [(AWS_SPEC, "aws"), (GCP_SPEC, "gcp"), (NEBIUS_SPEC, "nebius")]
)
def test_the_edge_admits_the_ranges_arena_names_and_anyone_without_them(
    raw: dict, provider: str
) -> None:
    named = copy.deepcopy(raw)
    named[provider]["edge_source_ranges"] = ["203.0.113.0/24"]

    assert ClusterSpec.from_dict(named).terraform_values()["edge_source_ranges"] == [
        "203.0.113.0/24"
    ]
    assert "edge_source_ranges" not in ClusterSpec.from_dict(raw).terraform_values()


@pytest.mark.parametrize("raw", [AWS_SPEC, GCP_SPEC, NEBIUS_SPEC])
def test_only_a_training_cluster_leaves_out_the_edge_node(raw: dict) -> None:
    def values(role: str | None) -> dict[str, object]:
        return ClusterSpec.from_dict({**raw, "role": role}).terraform_values()

    assert values("training")["edge_node"] is False
    for role in ("inference", "both", None):
        assert "edge_node" not in values(role)


@pytest.mark.parametrize(
    ("raw", "provider", "worker"),
    [
        (AWS_SPEC, "aws", {"name": "edge", "instance_type": "m6i.large"}),
        (AWS_SPEC, "aws", {"name": "arena", "instance_type": "m6i.large"}),
        (NEBIUS_SPEC, "nebius", {"name": "edge"}),
        (NEBIUS_SPEC, "nebius", {"name": "arena"}),
    ],
)
def test_a_worker_group_cannot_take_a_name_the_module_uses(
    raw: dict, provider: str, worker: dict
) -> None:
    named = copy.deepcopy(raw)
    named[provider]["workers"] = [worker]

    with pytest.raises(
        ValueError,
        match=rf"{provider}\.workers names must not use reserved group names",
    ):
        ClusterSpec.from_dict(named)


def test_a_gcp_spec_gives_the_module_its_reservations_rdma_zones() -> None:
    raw = copy.deepcopy(GCP_SPEC)
    raw["gcp"]["rdma_zones"] = ["europe-west4-c", "europe-west4-a"]

    values = ClusterSpec.from_dict(raw).terraform_values()

    assert values["rdma_zones"] == ["europe-west4-c", "europe-west4-a"]


def test_gcp_jobs_run_in_the_hosts_region_unless_the_spec_lists_regions() -> None:
    raw = copy.deepcopy(GCP_SPEC)
    del raw["gcp"]["regions"]
    del raw["gcp"]["system"]

    gcp = ClusterSpec.from_dict(raw).gcp_cloud()

    assert gcp.regions == ["europe-west4"]
    assert gcp.system.machine_type == "e2-standard-4"
    assert (gcp.system.min_node_count, gcp.system.max_node_count) == (2, 10)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("project_id", "Acme-Arena"),
        ("project_id", "acme"),
        ("project_id", "acme-arena-"),
        ("regions", ["europe-west4", "europe-west4"]),
    ],
)
def test_a_gcp_spec_refuses_a_bad_project_or_repeated_regions(
    key: str, value: object
) -> None:
    raw = copy.deepcopy(GCP_SPEC)
    raw["gcp"][key] = value

    with pytest.raises(ValueError, match=f"gcp.{key}"):
        ClusterSpec.from_dict(raw)


def test_a_gcp_spec_needs_its_own_block_and_no_other() -> None:
    missing = copy.deepcopy(GCP_SPEC)
    del missing["gcp"]
    both = {**copy.deepcopy(GCP_SPEC), "aws": AWS_SPEC["aws"]}

    with pytest.raises(ValueError, match="gcp block is required"):
        ClusterSpec.from_dict(missing)
    with pytest.raises(ValueError, match="aws block is not allowed"):
        ClusterSpec.from_dict(both)


def test_a_spec_that_still_sets_a_preprocessing_class_is_refused() -> None:
    raw = copy.deepcopy(NEBIUS_SPEC)
    raw["arena"]["workloads"] = {"preprocessing_resource_class": "cpu-small"}

    with pytest.raises(ValueError, match="preprocessing_resource_class"):
        ClusterSpec.from_dict(raw)


@pytest.mark.parametrize("raw", [NEBIUS_SPEC, AWS_SPEC, GCP_SPEC])
def test_the_saved_spec_loads_again_for_destroy(raw: dict, tmp_path: Path) -> None:
    spec = ClusterSpec.from_dict(raw)
    path = tmp_path / "cluster.yaml"
    path.write_text(
        yaml.safe_dump(spec.to_dict()),
        encoding="utf-8",
    )

    assert load_cluster_spec(path) == spec


def test_a_handwritten_spec_defaults_to_the_shared_host_and_v1_workers() -> None:
    raw = copy.deepcopy(NEBIUS_SPEC)
    del raw["nebius"]["system"]
    raw["nebius"]["workers"] = [
        {"platform": "gpu-l40s-a", "preset": "1gpu-16vcpu-64gb"}
    ]

    nebius = ClusterSpec.from_dict(raw).nebius_cloud()

    assert (nebius.system.min_node_count, nebius.system.max_node_count) == (2, 10)
    assert (nebius.system.platform, nebius.system.preset) == ("cpu-d3", "2vcpu-8gb")
    worker = nebius.workers[0]
    assert (worker.min_node_count, worker.max_node_count) == (0, 10)
    assert worker.gpu_drivers_preset == "cuda13.0"


API_COPY = (
    Path(__file__).parents[4]
    / "platform/crates/api/src/clusters/provision/cluster_defaults.json"
)


@pytest.mark.skipif(not API_COPY.is_file(), reason="Arena's API is not in this tree.")
def test_arenas_api_reads_the_same_cluster_defaults() -> None:
    shared = files("agilerl.byoc.provisioning").joinpath("cluster_defaults.json")

    assert API_COPY.read_text(encoding="utf-8") == shared.read_text(encoding="utf-8")


def test_the_aws_module_numbers_every_region_arena_offers() -> None:
    module = files("agilerl.byoc.provisioning").joinpath(
        "terraform_modules/aws/job_regions.tf"
    )
    numbered = re.findall(
        r'^\s+"([a-z0-9-]+)"\s+=\s+\d+$', module.read_text(), re.MULTILINE
    )
    offered = [region.name for region in CLUSTER_DEFAULTS.providers["aws"].regions]

    assert sorted(numbered) == sorted(offered)
