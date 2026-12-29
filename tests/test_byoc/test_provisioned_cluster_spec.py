# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""The cluster specs Arena's ``GET /api/clusters/{id}/provision/spec`` returns load
as :class:`ClusterSpec`, so ``arena clusters create`` can provision them.

The specs below are the ones the API's own tests expect it to return.
"""

from __future__ import annotations

import copy
import re
from dataclasses import FrozenInstanceError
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


@pytest.mark.parametrize(
    ("provider", "limit"), [("azure", 53), ("aws", 64), ("gcp", 64), ("nebius", 64)]
)
def test_same_cluster_defaults_include_the_job_region_limit(
    provider: str, limit: int
) -> None:
    assert CLUSTER_DEFAULTS.providers[provider].to_dict()["max_job_regions"] == limit


def test_the_aws_module_numbers_every_region_arena_offers() -> None:
    module = files("agilerl.byoc.provisioning").joinpath(
        "terraform_modules/aws/job_regions.tf"
    )
    numbered = re.findall(
        r'^\s+"([a-z0-9-]+)"\s+=\s+\d+$', module.read_text(), re.MULTILINE
    )
    offered = [region.name for region in CLUSTER_DEFAULTS.providers["aws"].regions]

    assert sorted(numbered) == sorted(offered)


AZURE_SPEC: dict[str, Any] = {
    "provider": "azure",
    "name": "acme-ab12cd34",
    "terraform_state": {"bucket": "acme-ab12cd34-tfstate", "create_bucket": True},
    "values": {"placement": "ephemeral", "byoc_scope": "customer"},
    "arena": {
        "storage": {
            "endpoint": "https://arenaab12cd34data.blob.core.windows.net",
            "bucket": "acme-ab12cd34-data",
            "secret_name": "storage",
        },
        "inference": {"domain": "acme.example.org"},
        "gateway": {"enable": False},
    },
    "azure": {
        "subscription_id": "11111111-1111-4111-8111-111111111111",
        "tenant_id": "22222222-2222-4222-8222-222222222222",
        "region": "eastus2",
        "regions": ["eastus2"],
        "storage_account": "arenaab12cd34data",
        "name_prefix": "byoc-c1a2b",
        "network_cidr": "10.128.0.0/12",
        "system": {
            "min_node_count": 2,
            "max_node_count": 10,
            "machine_type": "Standard_D4as_v7",
        },
        "workers": [],
        "object_storage": {"size_gib": 1000},
        "shared_filesystem": {"provision": False},
        "system_single_zone": True,
    },
}

AZURE_REQUIRED = (
    "subscription_id",
    "tenant_id",
    "region",
    "storage_account",
    "name_prefix",
    "network_cidr",
)
AZURE_TFVARS = {
    "subscription_id": "11111111-1111-4111-8111-111111111111",
    "tenant_id": "22222222-2222-4222-8222-222222222222",
    "name_prefix": "byoc-c1a2b",
    "region": "eastus2",
    "regions": ["eastus2"],
    "network_cidr": "10.128.0.0/12",
    "machine_type": "Standard_D4as_v7",
    "host_min_node_count": 2,
    "host_max_node_count": 10,
    "storage_account_name": "arenaab12cd34data",
    "storage_bucket_name": "acme-ab12cd34-data",
    "provision_shared_filesystem": False,
    "kubernetes_version": "1.35",
}


def test_azure_api_spec_survives_yaml_and_saved_spec_round_trip(tmp_path: Path) -> None:
    spec = ClusterSpec.from_dict(AZURE_SPEC)
    assert spec.provider == "azure"
    assert spec.name_prefix() == "byoc-c1a2b"
    assert spec.azure_cloud().system_single_zone is True
    assert spec.terraform_values() == {**AZURE_TFVARS, "system_single_zone": True}
    path = tmp_path / "cluster.yaml"
    for data in (AZURE_SPEC, spec.to_dict()):
        path.write_text(yaml.safe_dump(data), encoding="utf-8")
        assert load_cluster_spec(path) == spec


@pytest.mark.parametrize(
    "home", [r.name for r in CLUSTER_DEFAULTS.providers["azure"].regions]
)
def test_minimal_azure_spec_defaults_to_its_home_and_shared_sizes(home: str) -> None:
    block = {key: AZURE_SPEC["azure"][key] for key in AZURE_REQUIRED}
    block["region"] = home
    spec = ClusterSpec.from_dict({**AZURE_SPEC, "azure": block})
    azure = spec.azure_cloud()
    assert azure.regions == [home]
    assert azure.workers == []
    assert azure.object_storage.size_gib == 1000
    assert azure.shared_filesystem.size_gib is None
    assert azure.system_single_zone is False
    assert spec.terraform_values() == {
        **AZURE_TFVARS,
        "region": home,
        "regions": [home],
    }


@pytest.mark.parametrize("role", ["both", "inference", "training"])
def test_azure_tfvars_keep_stored_order_and_only_module_inputs(role: str) -> None:
    regions = [f"future{i}" for i in reversed(range(53))]
    ranges = [f"192.0.2.{i}/32" for i in reversed(range(25))]
    raw = copy.deepcopy(AZURE_SPEC)
    raw["role"] = role
    raw["azure"].update(
        region="future27",
        regions=regions.copy(),
        system_single_zone=False,
        name_prefix="byoc-a12",
        network_cidr="10.160.0.0/12",
        system={
            "min_node_count": 1,
            "max_node_count": 1,
            "machine_type": "Standard_D8as_v7",
        },
        object_storage={"size_gib": 2},
        shared_filesystem={"provision": True, "size_gib": 100},
        edge_source_ranges=ranges.copy(),
        kubernetes_version="1.30",
    )
    spec = ClusterSpec.from_dict(raw)
    expected = {
        **AZURE_TFVARS,
        "region": "future27",
        "regions": regions,
        "name_prefix": "byoc-a12",
        "network_cidr": "10.160.0.0/12",
        "machine_type": "Standard_D8as_v7",
        "host_min_node_count": 1,
        "host_max_node_count": 1,
        "provision_shared_filesystem": True,
        "filesystem_size_gib": 100,
        "edge_source_ranges": ranges,
        "kubernetes_version": "1.30",
    }
    assert spec.azure_cloud().terraform_values(storage_bucket_name="other") == {
        **expected,
        "storage_bucket_name": "other",
    }
    if role == "training":
        expected["edge_node"] = False
    assert spec.terraform_values() == expected


def test_azure_edge_ranges_trim_and_drop_repeats_in_order() -> None:
    raw = copy.deepcopy(AZURE_SPEC)
    raw["azure"]["edge_source_ranges"] = [
        " 203.0.113.0/24 ",
        "192.0.2.0/24",
        "203.0.113.0/24",
    ]
    assert ClusterSpec.from_dict(raw).terraform_values()["edge_source_ranges"] == [
        "203.0.113.0/24",
        "192.0.2.0/24",
    ]


@pytest.mark.parametrize("key", AZURE_REQUIRED)
@pytest.mark.parametrize("fault", ["missing", "non-string", "blank"])
def test_azure_requires_six_nonblank_strings(key: str, fault: str) -> None:
    raw = copy.deepcopy(AZURE_SPEC)
    if fault == "missing":
        del raw["azure"][key]
    else:
        raw["azure"][key] = 123 if fault == "non-string" else "  "
    with pytest.raises(ValueError, match=key):
        ClusterSpec.from_dict(raw)


@pytest.mark.parametrize(
    ("path", "value"),
    [
        ("name", "acme"),
        ("name", "acme-AB12CD34"),
        ("name", "1acme-ab12cd34"),
        ("name", "a" * 32 + "-ab12cd34"),
        ("azure.subscription_id", "bad"),
        ("azure.subscription_id", "AAAAAAAA-1111-4111-8111-111111111111"),
        ("azure.tenant_id", "22222222222242228222222222222222"),
        ("azure.tenant_id", "22222222-2222-4222-8222-22222222222B"),
        ("azure.name_prefix", "byoc-12a"),
        ("azure.name_prefix", "byoc-ab"),
        ("azure.name_prefix", "byoc-abcdef"),
        ("azure.name_prefix", "test-abc"),
        ("azure.network_cidr", "10.128.0.0/16"),
        ("azure.network_cidr", "10.129.0.0/12"),
        ("azure.network_cidr", "2000::/12"),
        ("azure.storage_account", "arenaabcd1234data"),
        ("arena.storage.endpoint", "http://arenaab12cd34data.blob.core.windows.net"),
        ("arena.storage.endpoint", "https://arenaabcd1234data.blob.core.windows.net"),
        ("arena.storage.bucket", "other-ab12cd34-data"),
        ("terraform_state.bucket", "other-ab12cd34-tfstate"),
        ("terraform_state.endpoint", "https://example.org"),
        ("terraform_state.key", "other"),
        ("azure.regions", []),
        ("azure.regions", ["westus"]),
        ("azure.regions", ["eastus2", "eastus2"]),
        ("azure.regions", ["eastus2", " eastus2 "]),
        ("azure.regions", ["eastus2", "  "]),
        ("azure.regions", ["eastus2", 1]),
        ("azure.regions", "eastus2"),
        ("azure.workers", [{"name": "pool"}]),
        ("azure.system.machine_type", " "),
        ("azure.system.min_node_count", 0),
        ("azure.system.min_node_count", 11),
        ("azure.system.min_node_count", True),
        ("azure.system.max_node_count", 2.5),
        ("azure.object_storage.size_gib", 0),
        ("azure.object_storage.size_gib", True),
        ("azure.object_storage.size_gib", 1.5),
        ("azure.shared_filesystem.provision", "true"),
        ("azure.shared_filesystem.size_gib", 99),
        ("azure.shared_filesystem.size_gib", 100.5),
        ("azure.extra", True),
        ("azure.system.system_single_zone", True),
        ("azure.object_storage.endpoint", "example"),
        ("azure.shared_filesystem.extra", True),
        *[("azure.system_single_zone", v) for v in ("true", "false", 0, 1, None)],
        *[
            ("azure.kubernetes_version", v)
            for v in ("1.29", "2.30", "1.35.1", "1.x", 1.35)
        ],
        *[
            ("azure.edge_source_ranges", v)
            for v in ([], ["::/0"], ["192.0.2.0"], ["192.0.2.1/24"], ["0.0.0.0/0"] * 26)
        ],
    ],
)
def test_azure_rejects_invalid_fields_by_name(path: str, value: object) -> None:
    raw = copy.deepcopy(AZURE_SPEC)
    *parents, key = path.split(".")
    block = raw
    for parent in parents:
        block = block[parent]
    block[key] = value
    field = (
        "min_node_count|max_node_count"
        if key == "min_node_count" and value == 11
        else key
    )
    with pytest.raises(ValueError, match=field):
        ClusterSpec.from_dict(raw)


@pytest.mark.parametrize("other", [AWS_SPEC, GCP_SPEC, NEBIUS_SPEC])
def test_azure_and_other_provider_blocks_are_mutually_exclusive(other: dict) -> None:
    provider = other["provider"]
    with pytest.raises(ValueError, match=provider):
        ClusterSpec.from_dict({**AZURE_SPEC, provider: other[provider]})
    with pytest.raises(ValueError, match="azure"):
        ClusterSpec.from_dict({**other, "azure": AZURE_SPEC["azure"]})


def test_azure_provider_requires_azure_block() -> None:
    raw = copy.deepcopy(AZURE_SPEC)
    del raw["azure"]
    with pytest.raises(ValueError, match="azure"):
        ClusterSpec.from_dict(raw)


def test_azure_records_require_keywords_and_are_frozen() -> None:
    azure = ClusterSpec.from_dict(AZURE_SPEC).azure_cloud()
    for record in (azure, azure.system, azure.object_storage):
        fields = record.to_dict()
        with pytest.raises(TypeError, match="positional"):
            type(record)(*fields.values())
        with pytest.raises(FrozenInstanceError, match="assign"):
            setattr(record, next(iter(fields)), None)


def test_azure_data_account_must_match_the_cluster_even_if_the_endpoint_matches() -> (
    None
):
    raw = copy.deepcopy(AZURE_SPEC)
    raw["azure"]["storage_account"] = "arenazzzzzzzzdata"
    raw["arena"]["storage"]["endpoint"] = (
        "https://arenazzzzzzzzdata.blob.core.windows.net"
    )
    with pytest.raises(ValueError, match="storage_account"):
        ClusterSpec.from_dict(raw)


def test_another_azure_cluster_uses_its_own_names_and_account() -> None:
    raw = copy.deepcopy(AZURE_SPEC)
    raw["name"] = "other-z12xy345"
    raw["terraform_state"]["bucket"] = "other-z12xy345-tfstate"
    raw["arena"]["storage"].update(
        bucket="other-z12xy345-data",
        endpoint="https://arenaz12xy345data.blob.core.windows.net",
    )
    raw["azure"].update(
        storage_account="arenaz12xy345data", shared_filesystem={"provision": True}
    )
    assert ClusterSpec.from_dict(raw).terraform_values() == {
        **AZURE_TFVARS,
        "system_single_zone": True,
        "provision_shared_filesystem": True,
        "storage_account_name": "arenaz12xy345data",
        "storage_bucket_name": "other-z12xy345-data",
    }


def test_azure_regions_trim_before_host_check_and_terraform() -> None:
    raw = copy.deepcopy(AZURE_SPEC)
    raw["azure"]["regions"] = [" westus ", " eastus2 "]
    assert ClusterSpec.from_dict(raw).terraform_values()["regions"] == [
        "westus",
        "eastus2",
    ]


def test_azure_reads_stored_regions_above_the_creation_limit() -> None:
    raw = copy.deepcopy(AZURE_SPEC)
    regions = ["eastus2", *[f"future{i}" for i in range(53)]]
    raw["azure"]["regions"] = regions
    assert ClusterSpec.from_dict(raw).terraform_values()["regions"] == regions
