# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""Azure resource ownership checks shared by state storage and job networks."""

from __future__ import annotations

from typing import Any

import click

from agilerl.byoc.provisioning.providers.azure.az import run_az
from agilerl.byoc.provisioning.spec import ClusterSpec


def group_id(spec: ClusterSpec, name: str) -> str:
    """Return the full ARM path in the cluster subscription."""
    return f"/subscriptions/{spec.azure_cloud().subscription_id}/resourceGroups/{name}"


def cluster_tags(spec: ClusterSpec) -> dict[str, str]:
    """Tags shared with the Terraform module."""
    return {"managed-by": "arena", "arena-cluster": spec.name}


def arm_matches(value: object, expected: str) -> bool:
    """Compare ARM identifiers and locations without relaxing tag or blob checks."""
    return isinstance(value, str) and value.lower() == expected.lower()


def check_resource(
    row: object, resource_id: str, region: str, tags: dict[str, str]
) -> None:
    """Refuse unowned resources even when the name matches."""
    invalid = f"Cannot confirm ownership or location of Azure resource {resource_id}."
    if (
        not isinstance(row, dict)
        or not arm_matches(row.get("id"), resource_id)
        or not arm_matches(row.get("name"), resource_id.rsplit("/", 1)[1])
        or not arm_matches(row.get("location"), region)
        or not isinstance(row.get("tags"), dict)
    ):
        raise click.ClickException(invalid)
    actual = {k.lower(): v for k, v in row["tags"].items()}
    if len(actual) != len(row["tags"]) or any(
        actual.get(k) != v for k, v in tags.items()
    ):
        raise click.ClickException(invalid)


def owned_group(spec: ClusterSpec, name: str, create: bool = False) -> bool:
    """Check the group before reading or changing anything inside it."""
    azure = spec.azure_cloud()
    exists = run_az("group exists", azure.subscription_id, "--name", name)
    if not isinstance(exists, bool):
        msg = "az group exists returned an invalid result."
        raise click.ClickException(msg)
    tags = cluster_tags(spec)
    if exists:
        group = run_az("group show", azure.subscription_id, "--name", name)
    elif create:
        group = run_az(
            "group create",
            azure.subscription_id,
            "--name",
            name,
            "--location",
            azure.region,
            "--tags",
            *[f"{k}={v}" for k, v in tags.items()],
        )
    else:
        return False
    check_resource(group, group_id(spec, name), azure.region, tags)
    return True


def named(
    rows: list[dict[str, Any]], name: str, operation: str
) -> dict[str, Any] | None:
    """Distinguish an absent resource from an unreadable or ambiguous inventory."""
    if any(not isinstance(row.get("name"), str) or not row["name"] for row in rows):
        msg = f"az {operation} returned a resource without a name."
        raise click.ClickException(msg)
    matches = [row for row in rows if row["name"].lower() == name.lower()]
    if len(matches) > 1:
        msg = f"az {operation} returned multiple resources named {name}."
        raise click.ClickException(msg)
    return matches[0] if matches else None
