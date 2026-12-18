# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""GCP cluster values: the project, the agent host and the job VMs."""

from __future__ import annotations

from dataclasses import dataclass, field

from agilerl.byoc.provisioning.defaults import CLUSTER_DEFAULTS
from agilerl.byoc.provisioning.records import (
    Record,
    checked,
    matching,
    optional_text,
    positive,
    required_text,
)

# 6 to 30 lowercase letters, digits and hyphens, starting with a letter.
GCP_PROJECT_ID = r"^[a-z][a-z0-9-]{4,28}[a-z0-9]$"


@dataclass(frozen=True, kw_only=True)
class GcpSystemSpec(Record):
    """The agent host's node pool."""

    min_node_count: int = checked(
        positive, default=CLUSTER_DEFAULTS.host_nodes.min_node_count
    )
    max_node_count: int = checked(
        positive, default=CLUSTER_DEFAULTS.host_nodes.max_node_count
    )
    machine_type: str = CLUSTER_DEFAULTS.providers["gcp"].host_machine

    def __post_init__(self) -> None:
        """Autoscaling min must not exceed max."""
        if self.min_node_count > self.max_node_count:
            msg = "system min_node_count must be less than or equal to max_node_count."
            raise ValueError(msg)


@dataclass(frozen=True, kw_only=True)
class GcpSpec(Record):
    """GCP cloud infrastructure settings."""

    project_id: str = checked(matching(GCP_PROJECT_ID))
    region: str = checked(required_text)
    # What the provisioner names and labels its resources by, as Arena names
    # it for the cluster. The module grants only it.
    name_prefix: str = checked(required_text)
    # Regions job VMs may run in. Empty: the host's region.
    regions: list[str] = field(default_factory=list)
    # Zones of the cluster's A3 Ultra and A4 reservations, each of which gets
    # a RoCE network. Arena only appends to it.
    rdma_zones: list[str] = field(default_factory=list)
    # The /15 the cluster's network takes, which Arena picks so no other
    # Arena cluster in the project holds it. None: the range clusters had
    # before.
    network_cidr: str | None = checked(optional_text, default=None)
    # IPv4 ranges that may call the cluster's deployments: the edge node
    # admits TCP 443 and 80 from these only. None: the module's default,
    # anyone.
    edge_source_ranges: list[str] | None = None
    system: GcpSystemSpec = field(default_factory=GcpSystemSpec)

    def __post_init__(self) -> None:
        """Run jobs in the host's region unless the spec lists regions."""
        if not self.regions:
            object.__setattr__(self, "regions", [self.region])
        if len(set(self.regions)) != len(self.regions):
            msg = "gcp.regions must not repeat a region."
            raise ValueError(msg)

    def terraform_values(self, storage_bucket_name: str) -> dict[str, object]:
        """Return the module variables for this cluster."""
        values: dict[str, object] = {
            "project_id": self.project_id,
            "name_prefix": self.name_prefix,
            "region": self.region,
            "regions": self.regions,
            "machine_type": self.system.machine_type,
            "host_min_node_count": self.system.min_node_count,
            "host_max_node_count": self.system.max_node_count,
            "storage_bucket_name": storage_bucket_name,
        }
        # Only modules that make RoCE networks take the variable.
        if self.rdma_zones:
            values["rdma_zones"] = self.rdma_zones
        # Only modules that place the cluster's network take the variable.
        if self.network_cidr is not None:
            values["network_cidr"] = self.network_cidr
        if self.edge_source_ranges is not None:
            values["edge_source_ranges"] = self.edge_source_ranges
        return values
