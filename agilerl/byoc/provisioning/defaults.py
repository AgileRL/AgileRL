# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""The cluster defaults every provider shares, from ``cluster_defaults.json``.

Clusters Arena creates are a small host, and the provisioner places GPU VMs
per job. Arena's API reads a copy of the file (a test keeps the two equal),
so a cluster spec and Arena agree on the host's node counts and machine, each
job VM's cache disk, the GPU types each cloud hunts, and the oldest Kubernetes
release any cluster Arena runs on may have.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from importlib.resources import files

from agilerl.byoc.provisioning.records import Record, checked, positive


@dataclass(frozen=True, kw_only=True)
class NodeRange(Record):
    """How far the host's node group autoscales."""

    min_node_count: int
    max_node_count: int


@dataclass(frozen=True, kw_only=True)
class SharedFilesystemDefaults(Record):
    """Whether a cluster gets a shared filesystem, and its shape."""

    provision: bool
    type: str | None = None
    size_gib: int | None = None
    mount_tag: str | None = None


@dataclass(frozen=True, kw_only=True)
class GpuType(Record):
    """A GPU machine the provisioner may place a job VM on."""

    name: str
    gpu: str
    gpus: int
    cpus: int
    memory_gib: int
    vram_gib: int
    regions: tuple[str, ...]


@dataclass(frozen=True, kw_only=True)
class RegionDefaults(Record):
    """A region a provider lists, and the GPU type it defaults to there."""

    name: str
    default_gpu_type: str
    # Whether the region has availability zones. Absent means it has them.
    zones: bool = True


@dataclass(frozen=True, kw_only=True)
class ProviderDefaults(Record):
    """What one cloud's clusters default to."""

    # Whether Arena lists the provider and registers clusters on it.
    offered: bool
    max_job_regions: int
    regions: tuple[RegionDefaults, ...]
    default_gpu_type: str | None
    gpu_types: tuple[GpuType, ...]
    host_machine: str
    shared_filesystem: SharedFilesystemDefaults
    # A public image job VMs boot from, for a cloud whose job VMs can't boot
    # Arena's own (GCP).
    boot_image: str | None = None
    # The address blocks Arena picks a new cluster's network from, each the
    # size the cloud's module takes. Empty: Arena picks none, and the module
    # keeps its own ranges.
    network_blocks: tuple[str, ...] = ()


@dataclass(frozen=True, kw_only=True)
class ClusterDefaults(Record):
    """The defaults every provider shares, and each provider's own."""

    job_vm_cache_disk_gib: int
    host_nodes: NodeRange
    # The experiment bucket's size. With the 1 GiB state bucket it fits a new
    # Nebius tenant's 1 TiB standard-storage quota.
    object_storage_gib: int
    # The oldest Kubernetes release, as "1.30", that any cluster Arena runs on
    # may have: platform and organization clusters, on every cloud. Arena
    # refuses a cluster whose operator reports an older one.
    min_kubernetes_version: str
    providers: dict[str, ProviderDefaults]


CLUSTER_DEFAULTS = ClusterDefaults.from_dict(
    json.loads(
        files("agilerl.byoc.provisioning")
        .joinpath("cluster_defaults.json")
        .read_text(encoding="utf-8")
    )
)

MIN_KUBERNETES_VERSION = tuple(
    int(part) for part in CLUSTER_DEFAULTS.min_kubernetes_version.split(".")
)

# The node groups the AWS and Nebius modules create themselves, which a worker
# group can't share a name with.
RESERVED_GROUP_NAMES = frozenset({"arena", "edge"})


def offered_provider_names() -> str:
    """List the clouds offered for new clusters in their configured order."""
    return ", ".join(
        name
        for name, provider in CLUSTER_DEFAULTS.providers.items()
        if provider.offered
    )


@dataclass(frozen=True, kw_only=True)
class SystemNodeRange(Record):
    """Autoscaling limits for the agent host."""

    min_node_count: int = checked(
        positive, default=CLUSTER_DEFAULTS.host_nodes.min_node_count
    )
    max_node_count: int = checked(
        positive, default=CLUSTER_DEFAULTS.host_nodes.max_node_count
    )

    def __post_init__(self) -> None:
        """Autoscaling min must not exceed max."""
        if self.min_node_count > self.max_node_count:
            msg = "system min_node_count must be less than or equal to max_node_count."
            raise ValueError(msg)


def supported_kubernetes_version(value: str) -> str:
    """Require a cluster spec's Kubernetes release, such as ``1.33``, to be the minimum or later.

    :param value: The spec's ``kubernetes_version``.
    :return: The value, stripped.
    :raises ValueError: When it is older than the minimum or not ``major.minor``.
    """
    stripped = value.strip()
    minimum = CLUSTER_DEFAULTS.min_kubernetes_version
    parts = stripped.split(".")
    if len(parts) < 2 or not all(part.isdigit() for part in parts):
        msg = f"must be a Kubernetes release such as {minimum}, not {value!r}."
        raise ValueError(msg)
    if (int(parts[0]), int(parts[1])) < MIN_KUBERNETES_VERSION:
        msg = f"must be Kubernetes {minimum} or later (minimum version supported by Arena)."
        raise ValueError(msg)
    return stripped
