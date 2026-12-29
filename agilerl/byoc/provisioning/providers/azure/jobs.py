# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""Guard the jobs group and remove only verified regional egress pairs."""

from __future__ import annotations

import json
from dataclasses import dataclass

import click

from agilerl.byoc.provisioning.providers.azure.az import az_list, run_az
from agilerl.byoc.provisioning.providers.azure.resources import (
    arm_matches,
    check_resource,
    group_id,
    owned_group,
)
from agilerl.byoc.provisioning.providers.base import (
    BeforeDestroy,
    job_inventory_access,
    refuse_destroy_while_job_vms,
    run_with_region_progress,
)
from agilerl.byoc.provisioning.spec import ClusterSpec

NAT = "Microsoft.Network/natGateways"
IP = "Microsoft.Network/publicIPAddresses"
JOB_TYPES = {
    "Microsoft.Compute/virtualMachines",
    "Microsoft.Compute/capacityReservationGroups",
    "Microsoft.Compute/capacityReservationGroups/capacityReservations",
    "Microsoft.Compute/disks",
    "Microsoft.Compute/availabilitySets",
    "Microsoft.Network/networkInterfaces",
    "Microsoft.Network/applicationSecurityGroups",
}


def _check_egress(spec: ClusterSpec, row: object, region: str, kind: str) -> str:
    azure = spec.azure_cloud()
    group = f"{spec.name}-jobs"
    name = f"{azure.name_prefix}-egress-{region}"
    expected = f"{group_id(spec, group)}/providers/{kind}/{name}"
    if (
        not isinstance(row, dict)
        or not arm_matches(row.get("type"), kind)
        or not arm_matches(row.get("resourceGroup"), group)
        or region == azure.region
        or region not in azure.regions
    ):
        msg = f"Unrecognized egress resource in {group}."
        raise click.ClickException(msg)
    check_resource(
        row,
        expected,
        region,
        {
            "arena:managed-by": "arena-byoc-provisioner",
            "arena:provisioner": azure.name_prefix,
        },
    )
    return expected


def job_egress(spec: ClusterSpec) -> dict[str, dict[str, str]]:
    """Refuse jobs and unknown resources, returning just owned NAT and IP IDs."""
    group = f"{spec.name}-jobs"
    with job_inventory_access("Microsoft.Resources/subscriptions/resourceGroups/read"):
        if not owned_group(spec, group):
            return {}
    sub = spec.azure_cloud().subscription_id
    with job_inventory_access(
        "Microsoft.Resources/subscriptions/resourceGroups/resources/read"
    ):
        rows = az_list("resource list", sub, "--resource-group", group)
    with job_inventory_access("Microsoft.Compute/capacityReservationGroups/read"):
        rows.extend(
            az_list("capacity reservation group list", sub, "--resource-group", group)
        )
    jobs = set()
    regions: dict[str, dict[str, str]] = {}
    for row in rows:
        name, kind, region = row.get("name"), row.get("type"), row.get("location")
        if not isinstance(name, str) or not name or not isinstance(kind, str):
            msg = f"az resource list returned invalid resources in {group}."
            raise click.ClickException(msg)
        if any(arm_matches(kind, job_type) for job_type in JOB_TYPES):
            jobs.add(name)
        elif kind.lower() in (NAT.lower(), IP.lower()) and isinstance(region, str):
            kind = NAT if arm_matches(kind, NAT) else IP
            region = region.lower()
            pair = regions.setdefault(region, {})
            if kind in pair:
                msg = f"Duplicate egress in {region}."
                raise click.ClickException(msg)
            pair[kind] = _check_egress(spec, row, region, kind)
        else:
            msg = f"Unexpected resource {name} in {group}. Refusing to delete it."
            raise click.ClickException(msg)
    refuse_destroy_while_job_vms(sorted(jobs), "the subscription")
    return regions


def _attachment(value: object) -> str | None:
    if value is None:
        return None
    if (
        not isinstance(value, dict)
        or not isinstance(value.get("id"), str)
        or not value["id"]
    ):
        msg = "Invalid Azure network attachment."
        raise click.ClickException(msg)
    return value["id"]


@dataclass(frozen=True)
class RegionalEgress:
    """The verified Terraform subnet and provisioner resources in one region."""

    spec: ClusterSpec
    region: str
    subnet: str
    nat: str | None
    ip: str | None

    def _network(self, operation: str, resource: str, *args: str) -> object:
        return run_az(
            f"network {operation}",
            None,
            "--ids",
            resource,
            *args,
        )

    def _attached_nat(self) -> str | None:
        row = self._network("vnet subnet show", self.subnet)
        if not isinstance(row, dict) or not arm_matches(row.get("id"), self.subnet):
            msg = f"Cannot confirm the job subnet in {self.region}."
            raise click.ClickException(msg)
        return _attachment(row.get("natGateway"))

    def _check_ip(self, nat: str | None) -> None:
        if self.ip is None:
            return
        row = self._network("public-ip show", self.ip)
        _check_egress(self.spec, row, self.region, IP)
        if (
            not isinstance(row, dict)
            or row.get("ipConfiguration") is not None
            or row.get("linkedPublicIpAddress") is not None
            or row.get("publicIpPrefix") is not None
            or (
                (attached := _attachment(row.get("natGateway"))) is not None
                and (nat is None or not arm_matches(attached, nat))
            )
        ):
            msg = f"Public IP in {self.region} has another attachment."
            raise click.ClickException(msg)

    def _check_nat(self, subnet: str | None) -> None:
        if self.nat is None:
            return
        row = self._network("nat gateway show", self.nat)
        _check_egress(self.spec, row, self.region, NAT)
        if not isinstance(row, dict):
            msg = "Invalid az network nat gateway show response."
            raise click.ClickException(msg)
        for key, allowed in (
            ("subnets", subnet),
            ("publicIpAddresses", self.ip),
            ("publicIpPrefixes", None),
        ):
            links = row.get(key)
            if links is None or links == []:
                continue
            if (
                not isinstance(links, list)
                or len(links) != 1
                or allowed is None
                or not arm_matches(_attachment(links[0]), allowed)
            ):
                msg = f"NAT gateway in {self.region} has unexpected {key}."
                raise click.ClickException(msg)

    def delete(self) -> None:
        """Detach only this NAT, then confirm each resource is safe to delete."""
        self._check_ip(self.nat)
        self._check_nat(self.subnet)
        attached = self._attached_nat()
        if attached is not None:
            if self.nat is None or not arm_matches(attached, self.nat):
                msg = f"Another gateway is attached to the subnet in {self.region}."
                raise click.ClickException(msg)
            self._network("vnet subnet update", self.subnet, "--nat-gateway", "null")
            if self._attached_nat() is not None:
                msg = f"Could not confirm NAT detachment in {self.region}."
                raise click.ClickException(msg)
        if self.nat is not None:
            self._check_nat(None)
            self._network("nat gateway delete", self.nat)
        if self.ip is not None:
            self._check_ip(None)
            self._network("public-ip delete", self.ip)


def delete_job_egress(query: BeforeDestroy) -> None:
    """Check jobs again after disable and match the subnets against Terraform."""
    spec = query.spec
    regions = job_egress(spec)
    if not regions:
        return
    state = query.runner.state_attributes(query.work_dir)

    def delete_region(item: tuple[str, dict[str, str]]) -> None:
        region, pair = item
        subnet = (
            f"{group_id(spec, spec.name)}/providers/Microsoft.Network/"
            f"virtualNetworks/arena-{spec.name[-8:]}-{region}/subnets/jobs"
        )
        address = f"azurerm_subnet.jobs[{json.dumps(region)}]"
        if not arm_matches(state.get(address, {}).get("id"), subnet):
            msg = f"Cannot verify the Terraform job subnet in {region}."
            raise click.ClickException(msg)
        RegionalEgress(spec, region, subnet, pair.get(NAT), pair.get(IP)).delete()

    run_with_region_progress(
        "Cleaning up job network resources",
        list(regions.items()),
        delete_region,
        label=lambda item: item[0],
    )
    if job_egress(spec):
        msg = "Job egress remains in the subscription. Recheck before destroying the cluster."
        raise click.ClickException(msg)
