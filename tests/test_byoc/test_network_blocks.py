# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""The address blocks Arena gives a new cluster's network on each cloud.

Arena's API gives each new cluster the first block of its cloud's
``network_blocks`` (``cluster_defaults.json``) that no other cluster in the
same project or account holds, and the module places the cluster's network
in it. So the blocks must fit the module, never overlap each other, and never
overlap a range a cluster's network may meet: Arena's own networks, the ranges
clusters made before Arena picked blocks keep, and the fixed ranges every
cluster has.
"""

from __future__ import annotations

from importlib.resources import files
from ipaddress import IPv4Network
from pathlib import Path

import pytest

from agilerl.byoc.provisioning.defaults import CLUSTER_DEFAULTS

# Arena's own networks (agilerl/infra terraform/live): the AWS agent host and
# job VPCs, the GCP agent host, its job subnets and the peered BYOC job VPCs
# in arena-gke-02, and the older GCP and EKS networks.
ARENA_NETWORKS = (
    "10.0.0.0/16",
    "10.10.0.0/16",
    "10.11.0.0/16",
    "10.16.0.0/16",
    "10.18.0.0/16",
    "10.20.0.0/14",
    "10.48.0.0/12",
)
# What job VMs and the operator use on every cloud: k3s pods and services on
# each job VM, and the jobs WireGuard network.
JOB_VM_NETWORKS = ("10.42.0.0/16", "10.43.0.0/16", "10.200.0.0/16")
# Ranges a cluster keeps whatever block it takes, and the ranges clusters made
# before Arena picked blocks keep.
MODULE_NETWORKS = {
    "gcp": (
        # Before blocks: the job subnets and the agent host.
        "10.20.0.0/15",
        # GPU data and RDMA networks, the same in every cluster.
        "10.32.0.0/12",
        "10.48.0.0/12",
        # An auto-mode default network in the customer's project.
        "10.128.0.0/9",
    ),
    "aws": (
        # Before blocks: the cluster's VPC and the job regions' VPCs.
        "10.0.0.0/16",
        "10.64.0.0/10",
    ),
    "azure": (),
}
BLOCK_SIZES = {"gcp": 15, "aws": 12, "azure": 12}


def blocks(provider: str) -> list[IPv4Network]:
    return [
        IPv4Network(block)
        for block in CLUSTER_DEFAULTS.providers[provider].network_blocks
    ]


@pytest.mark.parametrize("provider", ["gcp", "aws", "azure"])
def test_each_block_is_the_size_its_module_takes_and_starts_on_its_boundary(
    provider: str,
) -> None:
    given = CLUSTER_DEFAULTS.providers[provider].network_blocks

    assert given
    for block in given:
        network = IPv4Network(block)
        assert str(network) == block
        assert network.prefixlen == BLOCK_SIZES[provider]
        assert network.is_private


@pytest.mark.parametrize("provider", ["gcp", "aws", "azure"])
def test_no_two_blocks_of_a_cloud_overlap(provider: str) -> None:
    given = blocks(provider)

    for index, block in enumerate(given):
        assert not any(block.overlaps(other) for other in given[index + 1 :]), block


@pytest.mark.parametrize("provider", ["gcp", "aws", "azure"])
def test_no_block_overlaps_arenas_own_networks_or_a_clusters_fixed_ranges(
    provider: str,
) -> None:
    taken = [
        IPv4Network(network)
        for network in (*ARENA_NETWORKS, *JOB_VM_NETWORKS, *MODULE_NETWORKS[provider])
    ]

    for block in blocks(provider):
        assert not [network for network in taken if block.overlaps(network)], block


def test_nebius_clusters_take_no_block() -> None:
    assert CLUSTER_DEFAULTS.providers["nebius"].network_blocks == ()


def test_azure_network_blocks_match_aws_in_both_cluster_defaults_copies() -> None:
    expected = (
        "10.128.0.0/12",
        "10.144.0.0/12",
        "10.160.0.0/12",
        "10.176.0.0/12",
        "10.208.0.0/12",
        "10.224.0.0/12",
        "10.240.0.0/12",
    )
    api_copy = (
        Path(__file__).parents[4]
        / "platform/crates/api/src/clusters/provision/cluster_defaults.json"
    )

    assert CLUSTER_DEFAULTS.providers["azure"].network_blocks == expected
    assert (
        CLUSTER_DEFAULTS.providers["azure"].network_blocks
        == CLUSTER_DEFAULTS.providers["aws"].network_blocks
    )
    if api_copy.is_file():
        cli_copy = files("agilerl.byoc.provisioning").joinpath("cluster_defaults.json")
        assert api_copy.read_bytes() == cli_copy.read_bytes()
