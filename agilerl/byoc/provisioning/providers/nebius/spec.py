# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""Nebius cluster values and the Arena registration payload built from them."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

from agilerl.byoc.provisioning.defaults import (
    CLUSTER_DEFAULTS,
    RESERVED_GROUP_NAMES,
    supported_kubernetes_version,
)
from agilerl.byoc.provisioning.records import (
    Record,
    checked,
    not_empty,
    not_negative,
    optional_text,
    positive,
    required_text,
)

NEBIUS = CLUSTER_DEFAULTS.providers["nebius"]
NEBIUS_SYSTEM_PLATFORM, NEBIUS_SYSTEM_PRESET = NEBIUS.host_machine.split("/", 1)
NEBIUS_FILESYSTEM = NEBIUS.shared_filesystem
NEBIUS_PROFILE_NAME = "nebius-default"
# The agent chart mounts credentials.json here and selects NEBIUS_PROFILE_NAME.
NEBIUS_CREDENTIALS_PATH = "/etc/arena-byoc-nebius/credentials.json"


@dataclass(frozen=True, kw_only=True)
class SystemNodeGroupSpec(Record):
    """Nebius Kubernetes system node group settings."""

    min_node_count: int = checked(
        positive, default=CLUSTER_DEFAULTS.host_nodes.min_node_count
    )
    max_node_count: int = checked(
        positive, default=CLUSTER_DEFAULTS.host_nodes.max_node_count
    )
    platform: str = NEBIUS_SYSTEM_PLATFORM
    preset: str = NEBIUS_SYSTEM_PRESET

    def __post_init__(self) -> None:
        """Autoscaling min must not exceed max."""
        if self.min_node_count > self.max_node_count:
            msg = "system min_node_count must be less than or equal to max_node_count."
            raise ValueError(msg)


@dataclass(frozen=True, kw_only=True)
class WorkerNodeGroupSpec(Record):
    """Nebius Kubernetes GPU worker node group settings."""

    name: str = checked(required_text, default="workers")
    min_node_count: int = checked(not_negative, default=0)
    max_node_count: int = checked(positive, default=10)
    platform: str = "gpu-l40s-a"
    preset: str = "1gpu-16vcpu-64gb"
    gpu_drivers_preset: str = "cuda13.0"
    register_node_group: bool = False

    def __post_init__(self) -> None:
        """Autoscaling min must not exceed max."""
        if self.min_node_count > self.max_node_count:
            msg = "worker min_node_count must be less than or equal to max_node_count."
            raise ValueError(msg)


@dataclass(frozen=True, kw_only=True)
class ObjectStorageSpec(Record):
    """Nebius object storage settings."""

    size_gib: int = checked(positive)


@dataclass(frozen=True, kw_only=True)
class SharedFilesystemSpec(Record):
    """Nebius shared filesystem settings."""

    provision: bool = NEBIUS_FILESYSTEM.provision
    type: str = NEBIUS_FILESYSTEM.type or ""
    size_gib: int = checked(positive, default=NEBIUS_FILESYSTEM.size_gib)
    mount_tag: str = NEBIUS_FILESYSTEM.mount_tag or ""


@dataclass(frozen=True, kw_only=True)
class NebiusSpec(Record):
    """Nebius cloud infrastructure settings."""

    tenant_id: str = checked(not_empty)
    region: str | None = checked(optional_text, default=None)
    project_id: str | None = checked(optional_text, default=None)
    storage_project_id: str | None = checked(optional_text, default=None)
    subnet_id: str | None = checked(optional_text, default=None)
    service_account_id: str | None = checked(optional_text, default=None)
    kubernetes_version: str = checked(supported_kubernetes_version, default="1.35")
    etcd_cluster_size: int = checked(positive, default=3)
    system: SystemNodeGroupSpec = field(default_factory=SystemNodeGroupSpec)
    # Empty for a cluster whose GPU work runs on per-job VMs.
    workers: list[WorkerNodeGroupSpec] = field(
        default_factory=lambda: [WorkerNodeGroupSpec()],
    )
    object_storage: ObjectStorageSpec
    shared_filesystem: SharedFilesystemSpec = field(
        default_factory=SharedFilesystemSpec
    )
    # With job VMs, the start of each region project's name,
    # ``{name_prefix}-{region}``, as Arena names it for the cluster.
    name_prefix: str | None = checked(optional_text, default=None)
    # IPv4 ranges that may call the cluster's deployments: the edge node
    # admits TCP 443 and 80 from these only. None: the module's default,
    # anyone.
    edge_source_ranges: list[str] | None = None
    # The resource ids the spec set, before the CLI fills any in. replace()
    # carries them over, so ids filled from Terraform outputs never
    # become module inputs and the module keeps the projects it created.
    spec_ids: dict[str, str | None] = field(
        default_factory=dict, repr=False, metadata={"internal": True}
    )

    @classmethod
    def prepare(cls, data: Mapping[str, object]) -> Mapping[str, object]:
        """Require the workers list instead of a single worker mapping."""
        if "worker" in data:
            msg = "nebius.workers must be a list of worker node groups."
            raise ValueError(msg)
        if "head" in data:
            msg = "nebius.system must be used instead of head."
            raise ValueError(msg)
        return data

    def __post_init__(self) -> None:
        """Record the spec's own resource ids, and validate resource selection and unique, unreserved worker names."""
        if not self.spec_ids:
            object.__setattr__(
                self,
                "spec_ids",
                {
                    "project_id": self.project_id,
                    "storage_project_id": self.storage_project_id,
                    "subnet_id": self.subnet_id,
                },
            )
        if self.region is None and (
            self.project_id is None or self.storage_project_id is None
        ):
            msg = (
                "nebius.region is required when nebius.project_id or "
                "nebius.storage_project_id is omitted."
            )
            raise ValueError(msg)
        if self.subnet_id is not None and self.project_id is None:
            msg = "nebius.subnet_id requires nebius.project_id."
            raise ValueError(msg)
        names = [worker.name for worker in self.workers]
        duplicates = sorted({name for name in names if names.count(name) > 1})
        if duplicates:
            listed = ", ".join(repr(name) for name in duplicates)
            msg = f"nebius.workers names must be unique: {listed}."
            raise ValueError(msg)
        reserved = sorted(RESERVED_GROUP_NAMES.intersection(names))
        if reserved:
            listed = ", ".join(repr(name) for name in reserved)
            msg = f"nebius.workers names must not be the module's own groups: {listed}."
            raise ValueError(msg)

    def terraform_values(
        self, storage_bucket_name: str, storage_endpoint: str
    ) -> dict[str, object]:
        """Return the module variables for this Nebius cluster."""
        # Cycle: nebius.terraform imports ClusterSpec from provisioning.spec.
        from agilerl.byoc.provisioning.providers.nebius.terraform import (
            nebius_region_from_endpoint,
        )

        values: dict[str, object] = {
            "tenant_id": self.tenant_id,
            "region": self.region or "",
            "storage_region": nebius_region_from_endpoint(storage_endpoint),
            "project_id": self.spec_ids["project_id"] or "",
            "storage_project_id": self.spec_ids["storage_project_id"] or "",
            "subnet_id": self.spec_ids["subnet_id"] or "",
            "service_account_id": self.service_account_id or "",
            "storage_bucket_name": storage_bucket_name,
            "storage_endpoint": storage_endpoint,
            "kubernetes_version": self.kubernetes_version,
            "etcd_cluster_size": self.etcd_cluster_size,
            "arena_min_node_count": self.system.min_node_count,
            "arena_max_node_count": self.system.max_node_count,
            "arena_platform": self.system.platform,
            "arena_preset": self.system.preset,
            # The system group is built first in this region, so its machine exists here.
            "edge_platform": self.system.platform,
            "edge_preset": self.system.preset,
            "workers": [
                {
                    "name": worker.name,
                    "min_node_count": worker.min_node_count,
                    "max_node_count": worker.max_node_count,
                    "platform": worker.platform,
                    "preset": worker.preset,
                    "gpu_drivers_preset": worker.gpu_drivers_preset,
                }
                for worker in self.workers
            ],
            "object_storage_size_gib": self.object_storage.size_gib,
            "provision_shared_filesystem": self.shared_filesystem.provision,
            "filesystem_type": self.shared_filesystem.type,
            "filesystem_size_gib": self.shared_filesystem.size_gib,
            "filesystem_mount_tag": self.shared_filesystem.mount_tag,
        }
        if self.edge_source_ranges is not None:
            values["edge_source_ranges"] = self.edge_source_ranges
        return values


def provisioner_profile(project_id: str) -> str:
    """Return the Nebius CLI config the provisioner's pod signs in with.

    :param project_id: The project its service account lives in.
    :return: The YAML config, naming the key file the pod mounts.
    """
    return "\n".join(
        (
            f"default: {NEBIUS_PROFILE_NAME}",
            "profiles:",
            f"  {NEBIUS_PROFILE_NAME}:",
            "    endpoint: api.nebius.cloud",
            # The Nebius CLI rejects a profile without an auth type.
            "    auth-type: service account",
            f"    parent-id: {project_id}",
            f"    service-account-credentials-file-path: {NEBIUS_CREDENTIALS_PATH}",
            "",
        )
    )
