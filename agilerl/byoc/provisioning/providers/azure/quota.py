# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""Regional GPU quota by Azure VM family."""

from __future__ import annotations

import click

from agilerl.byoc.provisioning.providers.azure.az import az_list
from agilerl.byoc.provisioning.providers.azure.spec import AZURE_DEFAULTS
from agilerl.byoc.provisioning.providers.base import query_concurrently
from agilerl.byoc.provisioning.spec import ClusterSpec


def _gpu_families(subscription: str, region: str) -> set[str]:
    allowed = {
        size.name.lower()
        for size in AZURE_DEFAULTS.gpu_types
        if not size.regions or region in size.regions
    }
    skus = az_list(
        "vm list-skus",
        subscription,
        "--resource-type",
        "virtualMachines",
        "--location",
        region,
        "--all",
    )
    families = set()
    for sku in skus:
        name = sku.get("name")
        resource_type = sku.get("resourceType")
        if not isinstance(name, str) or not name.strip():
            msg = "az vm list-skus returned an invalid VM size."
            raise click.ClickException(msg)
        if not isinstance(resource_type, str) or not resource_type.strip():
            msg = "az vm list-skus returned an invalid resource type."
            raise click.ClickException(msg)
        if resource_type.lower() != "virtualmachines" or name.lower() not in allowed:
            continue
        family = sku.get("family")
        if not isinstance(family, str) or not family.strip():
            msg = "az vm list-skus returned an invalid VM family."
            raise click.ClickException(msg)
        families.add(family.lower())
    return families


def _has_quota(subscription: str, region: str) -> bool:
    families = _gpu_families(subscription, region)
    usage = az_list("vm list-usage", subscription, "--location", region)
    positive = set()
    for row in usage:
        name = row.get("name")
        limit = row.get("limit")
        # The Azure CLI prints limits as text, such as "65".
        if (
            not isinstance(name, dict)
            or not isinstance(name.get("value"), str)
            or not name["value"].strip()
            or not isinstance(limit, str)
            or not limit.removeprefix("-").isdecimal()
        ):
            msg = "az vm list-usage returned invalid quota data."
            raise click.ClickException(msg)
        if int(limit) > 0:
            positive.add(name["value"].lower())
    return not families.isdisjoint(positive)


def gpu_quota_regions(spec: ClusterSpec) -> list[str]:
    """Return positive quota in defaults order, regardless of current usage."""
    subscription = spec.azure_cloud().subscription_id

    def check(region: str) -> str | None:
        try:
            return region if _has_quota(subscription, region) else None
        except click.ClickException as exc:
            msg = f"Could not check GPU quota in {region}: {exc.message}"
            raise click.ClickException(msg) from exc

    regions = [r.name for r in AZURE_DEFAULTS.regions]
    return [r for r in query_concurrently(check, regions) if r is not None]
