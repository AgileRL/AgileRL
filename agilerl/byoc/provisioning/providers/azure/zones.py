# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""Resolve AKS system pool placement before setting up Terraform state."""

from __future__ import annotations

import re
from typing import Any

import click

from agilerl.byoc.provisioning.providers.azure.aks import cluster_id
from agilerl.byoc.provisioning.providers.azure.az import (
    ClusterNotFound,
    az_list,
    run_az,
)
from agilerl.byoc.provisioning.providers.azure.resources import (
    arm_matches,
    check_resource,
    cluster_tags,
    named,
)
from agilerl.byoc.provisioning.providers.azure.spec import AZURE_DEFAULTS, AzureSpec
from agilerl.byoc.provisioning.spec import ClusterSpec


def _zones(value: object) -> set[str]:
    if not isinstance(value, list) or any(
        not isinstance(zone, str) or not re.fullmatch("[1-9][0-9]*", zone)
        for zone in value
    ):
        msg = "Azure returned invalid logical zones."
        raise click.ClickException(msg)
    return set(value)


def system_zone_candidates(spec: ClusterSpec) -> list[str]:
    """Keep the live system pool's placement, querying offerings only for new AKS."""
    azure = spec.azure_cloud()
    try:
        cluster = run_az(
            "aks show",
            azure.subscription_id,
            "--resource-group",
            spec.name,
            "--name",
            spec.name,
        )
    except ClusterNotFound:
        return _offered_zones(azure)

    check_resource(cluster, cluster_id(spec), azure.region, cluster_tags(spec))
    invalid = "Cannot confirm the placement of the AKS system pool."
    if (
        not isinstance(cluster, dict)
        or not arm_matches(cluster.get("resourceGroup"), spec.name)
        or not arm_matches(
            cluster.get("type"), "Microsoft.ContainerService/managedClusters"
        )
    ):
        raise click.ClickException(invalid)
    pools = cluster.get("agentPoolProfiles")
    if not isinstance(pools, list) or any(
        not isinstance(pool, dict) or pool.get("mode") not in ("System", "User")
        for pool in pools
    ):
        raise click.ClickException(invalid)
    system = named(pools, "system", "aks show")
    if (
        system is None
        or system["mode"] != "System"
        or sum(pool["mode"] == "System" for pool in pools) != 1
    ):
        raise click.ClickException(invalid)
    zones = system.get("availabilityZones")
    if zones is None:
        return []
    if not isinstance(zones, list) or len(zones) > 1:
        raise click.ClickException(invalid)
    return list(_zones(zones))


def _locations(value: object) -> set[str]:
    if (
        not isinstance(value, list)
        or not value
        or any(
            not isinstance(item, str) or not item or item != item.strip()
            for item in value
        )
    ):
        msg = "Azure returned invalid VM size locations."
        raise click.ClickException(msg)
    return {item.lower() for item in value}


def _regional_offer(sku: dict[str, Any], region: str) -> set[str]:
    invalid = f"Cannot confirm VM size location information for {region}."
    info = sku.get("locationInfo")
    if not isinstance(info, list) or any(
        not isinstance(item, dict) or not isinstance(item.get("location"), str)
        for item in info
    ):
        raise click.ClickException(invalid)
    home = [item for item in info if arm_matches(item["location"], region)]
    if len(home) != 1:
        raise click.ClickException(invalid)
    zones = home[0].get("zones")
    return set() if zones is None else _zones(zones)


def _restrictions(sku: dict[str, Any], region: str) -> tuple[bool, set[str]]:
    invalid = "Cannot confirm Azure VM size restrictions."
    restrictions = sku.get("restrictions")
    if not isinstance(restrictions, list):
        raise click.ClickException(invalid)
    blocked = False
    excluded = set()
    for restriction in restrictions:
        if not isinstance(restriction, dict):
            raise click.ClickException(invalid)
        info = restriction.get("restrictionInfo")
        if info is None:
            info = {}
        if not isinstance(info, dict):
            raise click.ClickException(invalid)
        values = restriction.get("values")
        locations = info.get("locations")
        if restriction.get("type") == "Location":
            regions = _locations(locations if locations is not None else values)
            if (
                locations is not None
                and values is not None
                and _locations(values) != regions
            ):
                raise click.ClickException(invalid)
            if region in regions:
                blocked = True
        elif restriction.get("type") == "Zone":
            regions = _locations(locations)
            # Azure can repeat either the region names or the logical zone IDs.
            repeated = _locations(values) if values is not None else regions
            if region not in regions and region not in repeated:
                continue
            zones = _zones(info.get("zones"))
            if not zones or repeated not in (regions, zones):
                raise click.ClickException(invalid)
            excluded.update(zones)
        else:
            raise click.ClickException(invalid)
    return blocked, excluded


def _offered_zones(azure: AzureSpec) -> list[str]:
    region = azure.region.lower()
    size = azure.system.machine_type
    rows = az_list(
        "vm list-skus",
        azure.subscription_id,
        "--location",
        azure.region,
        "--resource-type",
        "virtualMachines",
        "--size",
        size,
        "--all",
    )
    sku = named(rows, size, "vm list-skus")
    unavailable = f"Cannot confirm {size} in {azure.region} for subscription {azure.subscription_id}."
    if (
        sku is None
        or not arm_matches(sku.get("resourceType"), "virtualMachines")
        or region not in _locations(sku.get("locations"))
    ):
        msg = f"{unavailable} Excluded zones unknown. Choose another supported region."
        raise click.ClickException(msg)
    offered = _regional_offer(sku, region)
    blocked, excluded = _restrictions(sku, region)
    regional = any(r.name == region and not r.zones for r in AZURE_DEFAULTS.regions)
    if not blocked and regional and not offered and not excluded:
        return []
    available = offered - excluded
    if not blocked and not regional and available:
        return sorted(available, key=int)
    zones = ", ".join(sorted(offered | excluded, key=int)) or "none offered"
    msg = f"{unavailable} Excluded zones: {zones}. Choose another supported region."
    raise click.ClickException(msg)
