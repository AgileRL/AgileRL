# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""MKT39t (docs/design/mkt39t-trace-disk-zone.md) promises 1 to 4, 6 and 14: a
new cluster's host nodes stay in one zone, with their disks, and an existing
cluster's Terraform plan does not change.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from agilerl.byoc.provisioning.defaults import CLUSTER_DEFAULTS
from agilerl.byoc.provisioning.spec import ClusterSpec
from agilerl.byoc.provisioning.terraform_modules import (
    __path__ as terraform_modules_path,
)

from .terraform_values import Module, Section
from .test_module_catalog import azure_plan
from .test_provisioned_cluster_spec import AZURE_SPEC

AWS_MODULE = Path(terraform_modules_path[0]) / "aws"
FIRST_ZONE, SECOND_ZONE, THIRD_ZONE = "eu-west-2a", "eu-west-2b", "eu-west-2c"
FIRST_SUBNET, SECOND_SUBNET = "aws_subnet.arena[0].id", "aws_subnet.arena[1].id"
HOST_MACHINE = "t3.xlarge"
GPU_MACHINE = "p5.48xlarge"
HOSTS = "aws_eks_node_group.arena"
GPU_WORKERS = {
    "name": "gpus",
    "min_node_count": 0,
    "max_node_count": 4,
    "instance_type": GPU_MACHINE,
    "num_gpus": 8,
}


def machine_offerings(
    zones: dict[str, list[str]],
) -> Callable[[Section], dict[str, list[str]]]:
    """Answer ``aws_ec2_instance_type_offerings`` as EC2 does.

    :param zones: The zones that offer each machine.
    """

    def answer(source: Section) -> dict[str, list[str]]:
        assert source["location_type"] == "availability-zone"
        wanted = {each["name"]: each["values"] for each in source.sections("filter")}
        # EC2 lists offerings in no particular order.
        found = [
            (machine, zone)
            for machine, offered in zones.items()
            for zone in reversed(offered)
            if machine in wanted.get("instance-type", [machine])
            and zone in wanted.get("location", [zone])
        ]
        return {
            "instance_types": [machine for machine, _ in found],
            "locations": [zone for _, zone in found],
            "location_types": ["availability-zone" for _ in found],
        }

    return answer


def aws_plan(host_zones: list[str], **changes: object) -> Module:
    """Return what the AWS module plans where ``host_zones`` offer the host machine."""
    text = "\n".join(
        path.read_text(encoding="utf-8") for path in sorted(AWS_MODULE.glob("*.tf"))
    )
    variables = {
        "cluster_name": "acme-c1a2b3d4",
        "region": "eu-west-2",
        "arena_instance_type": HOST_MACHINE,
        "workers": [GPU_WORKERS],
    }
    return Module(
        text,
        variables | changes,
        {
            "aws_availability_zones": lambda _: {
                "names": [FIRST_ZONE, SECOND_ZONE, THIRD_ZONE]
            },
            "aws_ec2_instance_type_offerings": machine_offerings(
                {
                    HOST_MACHINE: host_zones,
                    GPU_MACHINE: [FIRST_ZONE, SECOND_ZONE, THIRD_ZONE],
                }
            ),
        },
    )


def host_subnets(plan: Module) -> list[str]:
    return plan.resources("aws_eks_node_group")[HOSTS]["subnet_ids"]


@pytest.mark.parametrize(
    ("host_zones", "subnet"),
    [
        ([FIRST_ZONE, SECOND_ZONE, THIRD_ZONE], FIRST_SUBNET),
        ([FIRST_ZONE], FIRST_SUBNET),
        ([SECOND_ZONE, THIRD_ZONE], SECOND_SUBNET),
    ],
    ids=["both-zones", "first-zone-only", "second-zone-only"],
)
def test_a_new_aws_clusters_hosts_run_in_the_first_zone_with_their_machine(
    host_zones: list[str], subnet: str
) -> None:
    assert host_subnets(aws_plan(host_zones, arena_single_zone=True)) == [subnet]


def test_a_new_aws_clusters_control_plane_and_gpu_workers_keep_both_zones() -> None:
    plan = aws_plan([FIRST_ZONE, SECOND_ZONE], arena_single_zone=True)

    (control_plane,) = plan.resources("aws_eks_cluster").values()
    (network,) = control_plane.sections("vpc_config")
    workers = plan.resources("aws_eks_node_group")['aws_eks_node_group.worker["gpus"]']
    assert network["subnet_ids"] == [FIRST_SUBNET, SECOND_SUBNET]
    assert workers["subnet_ids"] == [FIRST_SUBNET, SECOND_SUBNET]


@pytest.mark.parametrize(
    "host_zones",
    [[FIRST_ZONE, SECOND_ZONE], [SECOND_ZONE], [THIRD_ZONE]],
    ids=["both-zones", "second-zone-only", "neither-zone"],
)
def test_an_existing_aws_clusters_hosts_keep_both_subnets(
    host_zones: list[str],
) -> None:
    plan = aws_plan(host_zones)

    assert host_subnets(plan) == [FIRST_SUBNET, SECOND_SUBNET]
    assert plan.failed_preconditions(HOSTS) == []


def test_a_new_aws_cluster_with_its_host_machine_in_neither_zone_is_refused() -> None:
    plan = aws_plan([THIRD_ZONE], arena_single_zone=True)

    # Terraform checks a resource's preconditions only once its locals have values.
    assert host_subnets(plan) not in ([FIRST_SUBNET], [SECOND_SUBNET])
    (message,) = plan.failed_preconditions(HOSTS)
    for named in ("arena_instance_type", FIRST_ZONE, SECOND_ZONE):
        assert named in message


def test_a_new_aws_cluster_with_its_host_machine_in_a_zone_is_not_refused() -> None:
    plan = aws_plan([SECOND_ZONE], arena_single_zone=True)

    assert plan.failed_preconditions(HOSTS) == []


@pytest.mark.parametrize(
    ("offered_when_made", "offered_later"),
    [
        ([SECOND_ZONE], [FIRST_ZONE, SECOND_ZONE]),
        ([FIRST_ZONE, SECOND_ZONE], [SECOND_ZONE]),
    ],
    ids=["an-earlier-zone-gains-it", "its-own-zone-loses-it"],
)
def test_a_later_run_does_not_move_the_hosts_of_a_new_aws_cluster(
    offered_when_made: list[str], offered_later: list[str]
) -> None:
    """Promise 14. EKS replaces a node group whose subnets change."""
    made = aws_plan(offered_when_made, arena_single_zone=True)

    later = aws_plan(offered_later, arena_single_zone=True)

    assert later.changes_since(made, HOSTS) == {}


def system_pool(plan: Module) -> Section:
    (cluster,) = plan.resources("azurerm_kubernetes_cluster").values()
    (pool,) = cluster.sections("default_node_pool")
    return pool


def test_a_new_azure_clusters_hosts_run_in_zone_1() -> None:
    assert system_pool(azure_plan(system_single_zone=True)).get("zones") == ["1"]


def test_an_existing_azure_clusters_hosts_are_given_no_zone() -> None:
    assert system_pool(azure_plan()).get("zones") is None


def test_the_defaults_name_the_azure_regions_without_zones() -> None:
    regions = CLUSTER_DEFAULTS.providers["azure"].regions

    assert {region.name for region in regions if not region.zones} == {
        "australiasoutheast",
        "northcentralus",
        "westus",
    }


@pytest.mark.parametrize(
    ("home", "flag", "zones"),
    [
        ("eastus2", True, ["1"]),
        ("westus", False, None),
        ("eastus2", False, None),
        ("eastus2", None, None),
    ],
)
def test_azure_host_zones_follow_the_saved_flag_only(
    home: str, flag: bool | None, zones: list[str] | None
) -> None:
    block = {**AZURE_SPEC["azure"], "region": home, "regions": [home]}
    if flag is None:
        del block["system_single_zone"]
    else:
        block["system_single_zone"] = flag
    values = ClusterSpec.from_dict({**AZURE_SPEC, "azure": block}).terraform_values()
    if flag is True:
        assert values["system_single_zone"] is True
    else:
        assert "system_single_zone" not in values
    assert system_pool(azure_plan(**values)).get("zones") == zones
