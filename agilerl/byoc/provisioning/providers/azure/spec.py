# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""Azure cluster settings and inputs to the AKS module."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from ipaddress import IPv4Network

from agilerl.byoc.provisioning.defaults import (
    CLUSTER_DEFAULTS,
    SharedFilesystemDefaults,
    SystemNodeRange,
    supported_kubernetes_version,
)
from agilerl.byoc.provisioning.records import (
    Record,
    checked,
    matching,
    positive,
    required_text,
)

AZURE_DEFAULTS = CLUSTER_DEFAULTS.providers["azure"]
azure_id = matching(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}")


def network_block(value: str) -> str:
    """Require the aligned /12 the module divides among job regions."""
    if not value.endswith("/12") or str(IPv4Network(value)) != value:
        msg = "must be an aligned IPv4 /12."
        raise ValueError(msg)
    return value


def edge_ranges(values: list[str]) -> list[str]:
    """Keep distinct IPv4 networks in registration order."""
    if not 1 <= len(values) <= 25:
        msg = "expected 1 to 25 source ranges."
        raise ValueError(msg)
    ranges = []
    for value in values:
        cidr = value.strip()
        if not cidr.partition("/")[2].isdigit():
            msg = "expected an IPv4 network with a prefix length."
            raise ValueError(msg)
        ranges.append(str(IPv4Network(cidr)))
    return list(dict.fromkeys(ranges))


def aks_version(value: str) -> str:
    """AKS selects the patch release within a supported minor version."""
    return supported_kubernetes_version(matching(r"1\.[0-9]+")(value.strip()))


@dataclass(frozen=True, kw_only=True)
class AzureSystemSpec(SystemNodeRange):
    """The AKS system pool."""

    machine_type: str = checked(required_text, default=AZURE_DEFAULTS.host_machine)


@dataclass(frozen=True, kw_only=True)
class AzureObjectStorageSpec(Record):
    """Experiment storage capacity."""

    size_gib: int = checked(positive, default=CLUSTER_DEFAULTS.object_storage_gib)


@dataclass(frozen=True, kw_only=True)
class AzureSpec(Record):
    """Infrastructure defined by the registered Azure cluster."""

    subscription_id: str = checked(azure_id)
    tenant_id: str = checked(azure_id)
    region: str = checked(required_text)
    storage_account: str = checked(matching(r"arena[a-z0-9]{8}data"))
    name_prefix: str = checked(matching(r"byoc-[a-z][a-z0-9]{2,4}"))
    network_cidr: str = checked(network_block)
    regions: list[str]
    system: AzureSystemSpec = field(default_factory=AzureSystemSpec)
    workers: list[object] = field(default_factory=list)
    object_storage: AzureObjectStorageSpec = field(
        default_factory=AzureObjectStorageSpec
    )
    shared_filesystem: SharedFilesystemDefaults = AZURE_DEFAULTS.shared_filesystem
    system_single_zone: bool = False
    system_zone_candidates: list[str] | None = field(
        default=None, metadata={"internal": True}
    )
    edge_source_ranges: list[str] | None = None
    kubernetes_version: str = checked(aks_version, default="1.35")

    @classmethod
    def prepare(cls, data: Mapping[str, object]) -> Mapping[str, object]:
        """Default to the host region only when the list is omitted."""
        if "regions" not in data and "region" in data:
            return {**data, "regions": [data["region"]]}
        return data

    def __post_init__(self) -> None:
        """Validate the host, job regions and optional Azure Files share."""
        regions = [region.strip() for region in self.regions]
        if (
            self.region not in regions
            or "" in regions
            or len(set(regions)) != len(regions)
        ):
            msg = "regions must include the host and contain distinct nonblank names."
            raise ValueError(msg)
        object.__setattr__(self, "regions", regions)
        if self.edge_source_ranges is not None:
            try:
                ranges = edge_ranges(self.edge_source_ranges)
            except ValueError as exc:
                msg = f"edge_source_ranges: {exc}"
                raise ValueError(msg) from exc
            object.__setattr__(self, "edge_source_ranges", ranges)
        if self.workers:
            msg = "workers must be empty."
            raise ValueError(msg)
        size = self.shared_filesystem.size_gib
        if size is not None and size < 100:
            msg = "shared_filesystem.size_gib must be at least 100."
            raise ValueError(msg)

    def terraform_values(self, storage_bucket_name: str) -> dict[str, object]:
        """Return the Azure module variables, preserving the stored zone choice."""
        values: dict[str, object] = {
            "subscription_id": self.subscription_id,
            "tenant_id": self.tenant_id,
            "name_prefix": self.name_prefix,
            "region": self.region,
            "regions": self.regions,
            "network_cidr": self.network_cidr,
            "machine_type": self.system.machine_type,
            "host_min_node_count": self.system.min_node_count,
            "host_max_node_count": self.system.max_node_count,
            "storage_account_name": self.storage_account,
            "storage_bucket_name": storage_bucket_name,
            "provision_shared_filesystem": self.shared_filesystem.provision,
            "kubernetes_version": self.kubernetes_version,
        }
        if self.shared_filesystem.size_gib is not None:
            values["filesystem_size_gib"] = self.shared_filesystem.size_gib
        if self.edge_source_ranges is not None:
            values["edge_source_ranges"] = self.edge_source_ranges
        if self.system_single_zone:
            values["system_single_zone"] = True
        if self.system_zone_candidates is not None:
            values["system_zone_candidates"] = self.system_zone_candidates
        return values
