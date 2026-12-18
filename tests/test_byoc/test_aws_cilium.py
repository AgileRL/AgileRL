# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""Cilium on an AWS cluster routes traffic to its job regions' VPCs out of each
pod's own ENI, so the jobs WireGuard agent's replies reach job VMs in other
regions whichever ENI the agent pod's address is on.
"""

from __future__ import annotations

import re
from ipaddress import IPv4Network
from pathlib import Path

from agilerl.byoc.provisioning.providers.aws.cilium import (
    build_cilium_install_argv,
    native_routing_cidr,
)
from agilerl.byoc.provisioning.providers.aws.spec import AwsSpec
from agilerl.byoc.provisioning.terraform_modules import (
    __path__ as terraform_modules_path,
)

AWS_MAIN = Path(terraform_modules_path[0]) / "aws" / "main.tf"


def aws_spec(**extra: object) -> AwsSpec:
    return AwsSpec.from_dict(
        {
            "region": "us-east-2",
            "object_storage": {"size_gib": 100},
            **extra,
        }
    )


def module_unplaced_range(local: str) -> IPv4Network:
    """The range main.tf gives ``local`` when the cluster has no network_cidr."""
    match = re.search(
        rf'^\s*{local}\s*=.*var\.network_cidr.*"([0-9./]+)"',
        AWS_MAIN.read_text(encoding="utf-8"),
        re.MULTILINE,
    )
    assert match, f"main.tf has no {local} default"
    return IPv4Network(match.group(1))


def test_a_placed_network_routes_its_vpc_and_its_farthest_job_region() -> None:
    spec = aws_spec(network_cidr="10.128.0.0/12", regions=["us-east-2", "sa-east-1"])
    routed = IPv4Network(native_routing_cidr(spec))
    # The /12's last /16 is the cluster VPC; sa-east-1 is job region 11.
    assert IPv4Network("10.143.0.0/16").subnet_of(routed)
    assert IPv4Network("10.139.0.0/16").subnet_of(routed)


def test_an_unplaced_cluster_with_job_regions_routes_its_vpc_and_job_regions() -> None:
    routed = IPv4Network(
        native_routing_cidr(aws_spec(regions=["us-east-2", "us-west-2"]))
    )
    assert module_unplaced_range("vpc_cidr").subnet_of(routed)
    assert module_unplaced_range("job_regions_cidr").subnet_of(routed)


def test_an_unplaced_cluster_without_job_regions_routes_only_its_vpc() -> None:
    routed = IPv4Network(native_routing_cidr(aws_spec()))
    assert routed == module_unplaced_range("vpc_cidr")


def test_cilium_is_installed_with_the_native_routing_cidr() -> None:
    argv = build_cilium_install_argv("api.example", "10.128.0.0/12")
    assert "ipv4NativeRoutingCIDR=10.128.0.0/12" in argv


def test_cilium_is_installed_at_the_release_that_fixes_endpoint_restore() -> None:
    # 1.20.2 restored endpoints with no policy after an agent restart
    # (cilium/cilium#49019); 1.20.5 has the fix.
    argv = build_cilium_install_argv("api.example", "10.0.0.0/16")
    assert argv[argv.index("--version") + 1] == "1.20.5"


def test_helm_restarts_no_agent_or_envoy_pod() -> None:
    argv = build_cilium_install_argv("api.example", "10.0.0.0/16")
    values = {argv[i + 1] for i, arg in enumerate(argv) if arg == "--set"}
    assert {
        "updateStrategy.type=OnDelete",
        "envoy.updateStrategy.type=OnDelete",
    } <= values
