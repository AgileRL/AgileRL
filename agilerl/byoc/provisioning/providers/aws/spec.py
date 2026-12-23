# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""AWS cluster values and the Arena registration payload built from them."""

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
    matching,
    not_negative,
    optional_text,
    positive,
    required_text,
)

AWS_ACCOUNT_ID_PATTERN = r"[0-9]{12}"


@dataclass(frozen=True, kw_only=True)
class AwsSystemNodeGroupSpec(Record):
    """EKS system node group settings."""

    min_node_count: int = checked(
        positive, default=CLUSTER_DEFAULTS.host_nodes.min_node_count
    )
    max_node_count: int = checked(
        positive, default=CLUSTER_DEFAULTS.host_nodes.max_node_count
    )
    instance_type: str = CLUSTER_DEFAULTS.providers["aws"].host_machine

    def __post_init__(self) -> None:
        """Autoscaling min must not exceed max."""
        if self.min_node_count > self.max_node_count:
            msg = "system min_node_count must be less than or equal to max_node_count."
            raise ValueError(msg)


@dataclass(frozen=True, kw_only=True)
class AwsWorkerNodeGroupSpec(Record):
    """EKS worker node group settings."""

    name: str = checked(required_text, default="workers")
    min_node_count: int = checked(not_negative, default=0)
    max_node_count: int = checked(positive, default=10)
    instance_type: str = checked(required_text)
    num_cpus: int | None = checked(positive, default=None)
    num_gpus: int = checked(not_negative, default=0)
    memory_gib: int | None = checked(positive, default=None)
    gpu_type: str | None = checked(optional_text, default=None)
    vram_gib: int | None = checked(positive, default=None)

    def __post_init__(self) -> None:
        """Autoscaling min must not exceed max, and GPU workers name their device."""
        if self.min_node_count > self.max_node_count:
            msg = "worker min_node_count must be less than or equal to max_node_count."
            raise ValueError(msg)
        if self.num_gpus > 0 and (
            self.num_cpus is None
            or self.memory_gib is None
            or self.vram_gib is None
            or not self.gpu_type
        ):
            msg = (
                f"GPU worker {self.name!r} requires num_cpus, memory_gib, "
                "gpu_type, and vram_gib."
            )
            raise ValueError(msg)


@dataclass(frozen=True, kw_only=True)
class AwsObjectStorageSpec(Record):
    """EKS experiment bucket capacity."""

    size_gib: int = checked(positive)


@dataclass(frozen=True, kw_only=True)
class AwsSharedFilesystemSpec(Record):
    """Whether provisioning creates an EFS file system."""

    provision: bool = CLUSTER_DEFAULTS.providers["aws"].shared_filesystem.provision


@dataclass(frozen=True, kw_only=True)
class AwsSpec(Record):
    """AWS cloud infrastructure settings."""

    region: str = checked(required_text)
    account_id: str | None = checked(matching(AWS_ACCOUNT_ID_PATTERN), default=None)
    kubernetes_version: str = checked(supported_kubernetes_version, default="1.36")
    system: AwsSystemNodeGroupSpec = field(default_factory=AwsSystemNodeGroupSpec)
    workers: list[AwsWorkerNodeGroupSpec] = field(default_factory=list)
    object_storage: AwsObjectStorageSpec
    shared_filesystem: AwsSharedFilesystemSpec = field(
        default_factory=AwsSharedFilesystemSpec
    )
    # With job VMs, what the provisioner names and tags its resources by, as
    # Arena names it for the cluster. The module grants only it.
    name_prefix: str | None = checked(optional_text, default=None)
    # Regions job VMs may run in. Each other than region gets a job VPC
    # peered with the cluster's. Empty: region alone.
    regions: list[str] = field(default_factory=list)
    # The /12 the cluster's VPCs take, which Arena picks so no other Arena
    # cluster in the account holds it. None: the ranges clusters had before.
    network_cidr: str | None = checked(optional_text, default=None)
    # IPv4 ranges that may call the cluster's deployments: the edge node
    # admits TCP 443 and 80 from these only. None: the module's default,
    # anyone.
    edge_source_ranges: list[str] | None = None
    # Keep the arena host node group in one availability zone so single-zone
    # EBS volumes always reattach after a node replacement. False omits the
    # variable so existing clusters are not replaced.
    arena_single_zone: bool = False

    @classmethod
    def prepare(cls, data: Mapping[str, object]) -> Mapping[str, object]:
        """Require the workers list instead of a single worker mapping."""
        if "worker" in data:
            msg = "aws.workers must be a list of worker node groups."
            raise ValueError(msg)
        return data

    def __post_init__(self) -> None:
        """Reject duplicate or reserved worker names and repeated regions; run jobs in region unless the spec lists regions."""
        if not self.regions:
            object.__setattr__(self, "regions", [self.region])
        if len(set(self.regions)) != len(self.regions):
            msg = "aws.regions must not repeat a region."
            raise ValueError(msg)
        if self.region not in self.regions:
            msg = "aws.regions must include aws.region."
            raise ValueError(msg)
        names = [worker.name for worker in self.workers]
        duplicates = sorted({name for name in names if names.count(name) > 1})
        if duplicates:
            listed = ", ".join(repr(name) for name in duplicates)
            msg = f"aws.workers names must be unique: {listed}."
            raise ValueError(msg)
        reserved = sorted(RESERVED_GROUP_NAMES.intersection(names))
        if reserved:
            listed = ", ".join(repr(name) for name in reserved)
            msg = f"aws.workers names must not be the module's own groups: {listed}."
            raise ValueError(msg)

    def terraform_values(
        self,
        storage_bucket_name: str,
        storage_endpoint: str,
        enable_gateway_api: bool,
        job_vms: bool,
    ) -> dict[str, object]:
        """Return the module variables for this EKS cluster."""
        values: dict[str, object] = {
            "region": self.region,
            "storage_bucket_name": storage_bucket_name,
            "storage_endpoint": storage_endpoint,
            "kubernetes_version": self.kubernetes_version,
            "arena_min_node_count": self.system.min_node_count,
            "arena_max_node_count": self.system.max_node_count,
            "arena_instance_type": self.system.instance_type,
            "provision_shared_filesystem": self.shared_filesystem.provision,
            "enable_gateway_api": enable_gateway_api,
            "job_vms": job_vms,
            "workers": [
                {
                    "name": worker.name,
                    "min_node_count": worker.min_node_count,
                    "max_node_count": worker.max_node_count,
                    "instance_type": worker.instance_type,
                    "num_gpus": worker.num_gpus,
                }
                for worker in self.workers
            ],
        }
        # Only job-VM modules take the variable.
        if job_vms:
            values["name_prefix"] = self.name_prefix
        # Only modules that make other regions' job networks take the variable.
        if job_vms and self.regions != [self.region]:
            values["regions"] = self.regions
        # Only modules that place the cluster's VPCs take the variable.
        if self.network_cidr is not None:
            values["network_cidr"] = self.network_cidr
        if self.edge_source_ranges is not None:
            values["edge_source_ranges"] = self.edge_source_ranges
        if self.arena_single_zone:
            values["arena_single_zone"] = True
        return values
