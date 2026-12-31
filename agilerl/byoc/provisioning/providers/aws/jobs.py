# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""The job network of an AWS cluster whose jobs run on per-job VMs."""

from __future__ import annotations

import json
import subprocess
import time
from typing import Any

import click

from agilerl.byoc.provisioning.kubectl import kubeconfig_env
from agilerl.byoc.provisioning.providers.aws.gateway import (
    WEBHOOK_CERT_DIRECTORY,
    install_aws_load_balancer_controller,
)
from agilerl.byoc.provisioning.providers.aws.terraform import (
    AwsRun,
    run_aws,
    run_aws_json,
    run_aws_ok,
)
from agilerl.byoc.provisioning.providers.base import (
    owns_job_machine,
    query_concurrently,
)
from agilerl.byoc.provisioning.terraform import ClusterOutputs, checked_job_network

# The module's job_network output, as Arena's install route takes it (aws).
JOB_NETWORK_KEYS = frozenset(
    {"instanceProfile", "subnetIds", "securityGroupId", "vpcCidr"}
)
# Modules from 2.2.0 add where the provisioner opens each region's egress,
# and the other job regions' networks.
JOB_NETWORK_OPTIONAL_KEYS = frozenset({"egress", "regions"})
# The on-demand vCPU quotas GPU job VMs count against: P, and G and VT.
GPU_QUOTA_CODES = ("L-417A185B", "L-DB2E81BA")
QUOTA_READ_TRIES = 3
QUOTA_RETRY_SECONDS = 2
UPGRADE_HINT = (
    " Clusters using per-job VMs require module 2.0.0 or later (which grants "
    "permissions for the Arena-assigned name prefix). Rerun the command with "
    "--module-version 2.0.0."
)
# The provisioner tags everything it makes with its name prefix, and as its own.
PROVISIONER_TAG = "arena:provisioner"
MANAGED_BY_TAG = "arena:managed-by"
MANAGED_BY = "arena-byoc-provisioner"


def legacy_name_prefix(cluster_name: str) -> str:
    """Return the tag modules before 2.0.0 granted, which older job VMs carry.

    :param cluster_name: The cluster's name.
    :return: ``byoc-<cluster name>``, lowercase, with hyphens for underscores.
    """
    return f"byoc-{cluster_name.lower().replace('_', '-')}"


def prepare_job_vms(outputs: ClusterOutputs, region: str) -> None:
    """Check the job network and install the AWS Load Balancer Controller for the jobs NLB.

    :param outputs: The cluster's Terraform outputs.
    :param region: The cluster's region.
    """
    checked_job_network(
        outputs.job_network, JOB_NETWORK_KEYS, UPGRADE_HINT, JOB_NETWORK_OPTIONAL_KEYS
    )
    if not outputs.vpc_id:
        msg = "Terraform did not return the VPC id."
        raise click.ClickException(msg)
    install_aws_load_balancer_controller(
        cluster_name=outputs.cluster_name,
        region=region,
        vpc_id=outputs.vpc_id,
        cert_dir=outputs.kubeconfig_path.parent / WEBHOOK_CERT_DIRECTORY,
        env=kubeconfig_env(outputs.kubeconfig_path),
        run=subprocess.run,
    )


def regions_with_gpu_quota(
    regions: list[str], run: AwsRun = subprocess.run
) -> list[str]:
    """Return those of *regions* where the account may run GPU instances.

    The regions are read a few at a time (:func:`query_concurrently`).

    :param regions: The regions to check, in order.
    :param run: Subprocess runner.
    :return: Those whose on-demand P or G vCPU quota is above 0.
    """
    has_quota = query_concurrently(
        lambda region: region_has_gpu_quota(region, run), regions
    )
    return [region for region, found in zip(regions, has_quota, strict=True) if found]


def region_has_gpu_quota(region: str, run: AwsRun) -> bool:
    """Return whether the account's on-demand P or G vCPU quota in *region* is above 0.

    One ``list-service-quotas`` call reads every applied EC2 quota in the
    region. A quota with no applied value is not listed; its value is AWS's
    default, which takes one more call.
    """
    listed = _read_quotas(["service-quotas", "list-service-quotas"], region, run)
    applied = {
        quota["QuotaCode"]: float(quota["Value"])
        for quota in listed["Quotas"]
        if quota["QuotaCode"] in GPU_QUOTA_CODES
    }
    return any(
        (applied[code] if code in applied else default_gpu_quota(region, code, run)) > 0
        for code in GPU_QUOTA_CODES
    )


def default_gpu_quota(region: str, code: str, run: AwsRun) -> float:
    """Return AWS's default value of EC2 quota *code* in *region*."""
    default = _read_quotas(
        ["service-quotas", "get-aws-default-service-quota", "--quota-code", code],
        region,
        run,
    )
    return float(default["Quota"]["Value"])


def _read_quotas(command: list[str], region: str, run: AwsRun) -> dict[str, Any]:
    """Read EC2 quotas in *region*, trying again unless AWS refuses the caller."""
    args = [*command, "--service-code", "ec2", "--region", region, "--output", "json"]
    for attempt in range(QUOTA_READ_TRIES):
        if attempt:
            time.sleep(QUOTA_RETRY_SECONDS)
        result = run_aws(args, run=run)
        if result.returncode == 0:
            return json.loads(result.stdout)
        detail = (result.stderr or result.stdout or "").strip()
        if "not authorized" in detail:
            break
    codes = ", ".join(GPU_QUOTA_CODES)
    msg = f"Could not read EC2 quotas {codes} in {region}. {detail}".strip()
    raise click.ClickException(msg)


def _tag(resource: dict[str, object], key: str) -> str | None:
    tags = resource.get("Tags") or []
    return next((tag["Value"] for tag in tags if tag.get("Key") == key), None)


def job_machines(
    name_prefixes: tuple[str, ...], region: str, run: AwsRun = subprocess.run
) -> list[str]:
    """Return this cluster's instances and reservations left in *region*.

    The provisioner tags them ``arena:provisioner=<name prefix>`` and names
    its instances ``<name prefix>-…``. Which count is
    :func:`owns_job_machine`: instances tagged with one of *name_prefixes*,
    or untagged and named with one; reservations, which have no name, by
    their tag.
    """
    live = (
        "Name=instance-state-name,Values=pending,running,shutting-down,stopping,stopped"
    )
    by_tag = f"Name=tag:{PROVISIONER_TAG},Values={','.join(name_prefixes)}"
    by_name = "Name=tag:Name,Values=" + ",".join(
        f"{prefix}-*" for prefix in name_prefixes
    )
    instances: dict[str, dict[str, object]] = {}
    for selector in (by_tag, by_name):
        listed = run_aws_json(
            [
                "ec2",
                "describe-instances",
                "--region",
                region,
                "--filters",
                selector,
                live,
                "--output",
                "json",
            ],
            run,
        )
        for group in listed.get("Reservations", []):
            for instance in group.get("Instances", []):
                instances[instance["InstanceId"]] = instance
    reservations = run_aws_json(
        [
            "ec2",
            "describe-capacity-reservations",
            "--region",
            region,
            "--filters",
            by_tag,
            "Name=state,Values=active,pending",
            "--output",
            "json",
        ],
        run,
    )
    return [
        *(
            instance_id
            for instance_id, instance in instances.items()
            if owns_job_machine(
                _tag(instance, "Name") or "",
                _tag(instance, PROVISIONER_TAG),
                name_prefixes,
            )
        ),
        *(
            reservation["CapacityReservationId"]
            for reservation in reservations.get("CapacityReservations", [])
            if owns_job_machine("", _tag(reservation, PROVISIONER_TAG), name_prefixes)
        ),
    ]


def _job_filters(name_prefixes: tuple[str, ...]) -> list[str]:
    return [
        f"Name=tag:{PROVISIONER_TAG},Values={','.join(name_prefixes)}",
        f"Name=tag:{MANAGED_BY_TAG},Values={MANAGED_BY}",
    ]


def has_job_egress(
    name_prefixes: tuple[str, ...], region: str, run: AwsRun = subprocess.run
) -> bool:
    """Check for the same paid resources a managed destroy would remove."""
    filters = _job_filters(name_prefixes)
    return bool(_nat_gateways(filters, region, run) or _addresses(filters, region, run))


def delete_job_leftovers(
    name_prefixes: tuple[str, ...], region: str, run: AwsRun = subprocess.run
) -> None:
    """Delete what the provisioner made in *region* that outlives its job VMs.

    A region's NAT gateway and Elastic IP stay for ``aws.egress_idle_mins``
    after its last job, and a job's security group and placement group are
    deleted just after its VMs. A NAT gateway or security group stops
    Terraform deleting the network, and nothing else would release the
    address. Call this only once no job VM or reservation is left. The
    provisioner may delete the same things meanwhile, so one already gone is
    not an error.

    :param name_prefixes: The ``arena:provisioner`` tags to delete by. Only
        what also carries ``arena:managed-by=arena-byoc-provisioner`` goes.
    :param region: The job region.
    :param run: Subprocess runner.
    """
    filters = _job_filters(name_prefixes)
    delete_security_groups(filters, region, run)
    delete_placement_groups(filters, region, run)
    delete_nat_gateways(filters, region, run)
    release_addresses(filters, region, run)


def delete_security_groups(filters: list[str], region: str, run: AwsRun) -> None:
    """Delete the security groups in *region* that match *filters*."""
    listed = run_aws_json(
        [
            "ec2",
            "describe-security-groups",
            "--region",
            region,
            "--filters",
            *filters,
            "--output",
            "json",
        ],
        run,
    )
    for group in listed["SecurityGroups"]:
        delete_unless_gone(
            [
                "ec2",
                "delete-security-group",
                "--region",
                region,
                "--group-id",
                group["GroupId"],
            ],
            "InvalidGroup.NotFound",
            run,
        )


def delete_placement_groups(filters: list[str], region: str, run: AwsRun) -> None:
    """Delete the placement groups in *region* that match *filters*."""
    listed = run_aws_json(
        [
            "ec2",
            "describe-placement-groups",
            "--region",
            region,
            "--filters",
            *filters,
            "--output",
            "json",
        ],
        run,
    )
    for group in listed["PlacementGroups"]:
        delete_unless_gone(
            [
                "ec2",
                "delete-placement-group",
                "--region",
                region,
                "--group-name",
                group["GroupName"],
            ],
            "InvalidPlacementGroup.Unknown",
            run,
        )


def _nat_gateways(filters: list[str], region: str, run: AwsRun) -> list[dict[str, str]]:
    listed = run_aws_json(
        [
            "ec2",
            "describe-nat-gateways",
            "--region",
            region,
            "--filter",
            *filters,
            "Name=state,Values=pending,available,deleting",
            "--output",
            "json",
        ],
        run,
    )
    return listed["NatGateways"]


def delete_nat_gateways(filters: list[str], region: str, run: AwsRun) -> None:
    """Delete the NAT gateways in *region* that match *filters*, and wait until they are deleted."""
    gateways = _nat_gateways(filters, region, run)
    if not gateways:
        return
    ids = [gateway["NatGatewayId"] for gateway in gateways]
    click.echo(f"Deleting NAT gateways {', '.join(ids)} in {region}.")
    for gateway in gateways:
        if gateway["State"] != "deleting":
            delete_unless_gone(
                [
                    "ec2",
                    "delete-nat-gateway",
                    "--region",
                    region,
                    "--nat-gateway-id",
                    gateway["NatGatewayId"],
                ],
                "NatGatewayNotFound",
                run,
            )
    run_aws_ok(
        [
            "ec2",
            "wait",
            "nat-gateway-deleted",
            "--region",
            region,
            "--nat-gateway-ids",
            *ids,
        ],
        run,
        failure=f"NAT gateways {', '.join(ids)} in {region} were not deleted.",
    )


def _addresses(filters: list[str], region: str, run: AwsRun) -> list[dict[str, str]]:
    listed = run_aws_json(
        [
            "ec2",
            "describe-addresses",
            "--region",
            region,
            "--filters",
            *filters,
            "--output",
            "json",
        ],
        run,
    )
    return listed["Addresses"]


def release_addresses(filters: list[str], region: str, run: AwsRun) -> None:
    """Release the Elastic IPs in *region* that match *filters*."""
    for address in _addresses(filters, region, run):
        delete_unless_gone(
            [
                "ec2",
                "release-address",
                "--region",
                region,
                "--allocation-id",
                address["AllocationId"],
            ],
            "InvalidAllocationID.NotFound",
            run,
        )


def delete_unless_gone(args: list[str], gone: str, run: AwsRun) -> None:
    """Run an AWS CLI delete, and raise unless it worked or failed with error code *gone*."""
    result = run_aws(args, run=run)
    detail = (result.stderr or result.stdout or "").strip()
    if result.returncode != 0 and f"({gone})" not in detail:
        msg = f"aws {' '.join(args)} failed. {detail}".strip()
        raise click.ClickException(msg)
