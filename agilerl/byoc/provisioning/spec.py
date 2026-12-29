# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""Cluster provisioning specification models."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml

from agilerl.byoc.provisioning.defaults import CLUSTER_DEFAULTS, offered_provider_names
from agilerl.byoc.provisioning.inference import (
    DEFAULT_INFERENCE_HOSTNAME_TEMPLATE,
    normalize_inference_domain,
)
from agilerl.byoc.provisioning.module_catalog import MODULE_VERSION_RE
from agilerl.byoc.provisioning.providers.aws.spec import AwsSpec
from agilerl.byoc.provisioning.providers.azure.spec import AzureSpec
from agilerl.byoc.provisioning.providers.gcp.spec import GcpSpec
from agilerl.byoc.provisioning.providers.nebius.spec import NebiusSpec
from agilerl.byoc.provisioning.records import (
    Record,
    checked,
    not_empty,
    optional_text,
    required_text,
)

DEFAULT_STORAGE_SECRET_NAME = "storage"
DEFAULT_LAB_STORAGE_SECRET_NAME = "arena-storage"


def pinned_module_version(value: str) -> str:
    """Require MAJOR.MINOR.PATCH when a module release is pinned in the spec."""
    stripped = value.strip()
    if MODULE_VERSION_RE.fullmatch(stripped) is None:
        msg = "module_version must be MAJOR.MINOR.PATCH."
        raise ValueError(msg)
    return stripped


@dataclass(frozen=True, kw_only=True)
class TerraformStateSpec(Record):
    """Dedicated bucket or container for Terraform state."""

    bucket: str = checked(required_text)
    key: str | None = checked(optional_text, default=None)
    endpoint: str | None = checked(optional_text, default=None)
    create_bucket: bool = False

    def object_key(self, cluster_name: str) -> str:
        """Return the state object key, defaulting to ``clusters/<name>/terraform.tfstate``."""
        return self.key or f"clusters/{cluster_name}/terraform.tfstate"

    def s3_endpoint(self, storage_endpoint: str) -> str:
        """Return the S3 API endpoint for this state bucket."""
        return self.endpoint or storage_endpoint


@dataclass(frozen=True, kw_only=True)
class ArenaStorageSpec(Record):
    """Object storage Arena registers for a cluster."""

    endpoint: str = checked(required_text)
    bucket: str = checked(required_text)
    prefix: str | None = checked(optional_text, default=None)
    secret_name: str | None = checked(optional_text, default=None)
    install: bool = False

    def resolved_secret_name(self) -> str:
        """Return the Kubernetes Secret name Arena should write."""
        if self.secret_name:
            return self.secret_name
        if self.install:
            return DEFAULT_LAB_STORAGE_SECRET_NAME
        return DEFAULT_STORAGE_SECRET_NAME


@dataclass(frozen=True, kw_only=True)
class ArenaInferenceSpec(Record):
    """Inference routing settings for a cluster."""

    domain: str = checked(normalize_inference_domain)
    hostname_template: str = DEFAULT_INFERENCE_HOSTNAME_TEMPLATE
    tls_secret_name: str | None = checked(optional_text, default=None)


@dataclass(frozen=True, kw_only=True)
class ArenaGatewaySpec(Record):
    """Gateway settings Arena and the cloud provider both read."""

    enable: bool = True
    name: str = checked(required_text, default="arena")
    ingress_class_name: str | None = checked(optional_text, default=None)
    parent_refs: list[dict[str, Any]] | None = None


@dataclass(frozen=True, kw_only=True)
class ArenaWorkloadsSpec(Record):
    """Scheduling settings passed to Arena at registration."""

    ray_data_storage_class_name: str | None = None
    ray_data_pvc_size: str | None = None


@dataclass(frozen=True, kw_only=True)
class ClusterValuesSpec(Record):
    """Registration values shared by every cloud."""

    placement: Literal["in-cluster", "ephemeral"] = "in-cluster"
    byoc_scope: Literal["customer", "platform"] | None = None

    @classmethod
    def prepare(cls, data: Mapping[str, object]) -> Mapping[str, object]:
        """Clean a blank scope, and use ephemeral placement when a platform cluster omits it."""
        raw_scope = data.get("byoc_scope")
        scope = raw_scope.strip() if isinstance(raw_scope, str) else raw_scope
        if scope == "":
            scope = None
        updated = data if scope == raw_scope else {**data, "byoc_scope": scope}
        if scope == "platform" and "placement" not in data:
            return {**updated, "placement": "ephemeral"}
        return updated

    @property
    def customer_job_vms(self) -> bool:
        """Whether the CLI sets up per-job VMs: customer clusters with ephemeral placement only."""
        return self.byoc_scope == "customer" and self.placement == "ephemeral"


@dataclass(frozen=True, kw_only=True)
class ArenaSpec(Record):
    """Arena settings. The same keys for every cloud."""

    storage: ArenaStorageSpec
    inference: ArenaInferenceSpec
    gateway: ArenaGatewaySpec = field(default_factory=ArenaGatewaySpec)
    workloads: ArenaWorkloadsSpec = field(default_factory=ArenaWorkloadsSpec)


@dataclass(frozen=True, kw_only=True)
class ClusterSpec(Record):
    """Cluster provisioning input: Arena settings plus one cloud block."""

    provider: Literal["nebius", "aws", "gcp", "azure"]
    name: str = checked(not_empty)
    module_version: str | None = checked(pinned_module_version, default=None)
    terraform_state: TerraformStateSpec
    arena: ArenaSpec
    values: ClusterValuesSpec = field(default_factory=ClusterValuesSpec)
    # The cluster's role in Arena. Arena's spec leaves it out and create sets
    # it from the cluster. A training cluster gets no edge node.
    role: Literal["training", "inference", "both"] | None = None
    nebius: NebiusSpec | None = None
    aws: AwsSpec | None = None
    gcp: GcpSpec | None = None
    azure: AzureSpec | None = None

    @classmethod
    def prepare(cls, data: Mapping[str, object]) -> Mapping[str, object]:
        """Keep stored providers readable and suggest only offered ones on errors."""
        values = data.get("values")
        if "registration" in data or (
            isinstance(values, dict) and set(values) - {"placement", "byoc_scope"}
        ):
            msg = (
                f"Use an 'arena' block and a provider block ({offered_provider_names()}). "
                "'values' and 'registration' are not accepted."
            )
            raise ValueError(msg)
        if "provider" in data and data["provider"] not in tuple(
            CLUSTER_DEFAULTS.providers
        ):
            msg = f"Choose a provider ({offered_provider_names()})."
            raise ValueError(msg)
        return data

    def _blocks(self) -> dict[str, NebiusSpec | AwsSpec | GcpSpec | AzureSpec | None]:
        return {
            "nebius": self.nebius,
            "aws": self.aws,
            "gcp": self.gcp,
            "azure": self.azure,
        }

    def __post_init__(self) -> None:
        """Require the cloud block named by provider and no other cloud block."""
        blocks = self._blocks()
        if blocks[self.provider] is None:
            msg = f"{self.provider} block is required when provider is {self.provider}."
            raise ValueError(msg)
        for name, block in blocks.items():
            if name != self.provider and block is not None:
                msg = f"{name} block is not allowed when provider is {self.provider}."
                raise ValueError(msg)
        if self.values.customer_job_vms:
            self.name_prefix()
        if self.terraform_state.bucket == self.arena.storage.bucket:
            msg = (
                "terraform_state.bucket must not be the experiment-data bucket "
                f"{self.arena.storage.bucket!r}."
            )
            raise ValueError(msg)

        if self.azure is not None:
            self._validate_azure_storage(self.azure)

    def _validate_azure_storage(self, azure: AzureSpec) -> None:
        if not re.fullmatch(r"[a-z][a-z0-9-]{0,30}-[a-z0-9]{8}", self.name):
            msg = "name must be a lowercase cluster slug ending in -<8 letters or digits>."
            raise ValueError(msg)
        if azure.storage_account != f"arena{self.name[-8:]}data":
            msg = "azure.storage_account must match the cluster name."
            raise ValueError(msg)
        if (
            self.arena.storage.endpoint
            != f"https://{azure.storage_account}.blob.core.windows.net"
        ):
            msg = (
                "arena.storage.endpoint must be the data account's HTTPS Blob endpoint."
            )
            raise ValueError(msg)
        if self.arena.storage.bucket != f"{self.name}-data":
            msg = "arena.storage.bucket must be the cluster data container."
            raise ValueError(msg)
        if self.terraform_state.bucket != f"{self.name}-tfstate":
            msg = "terraform_state.bucket must be the cluster state container."
            raise ValueError(msg)
        if self.terraform_state.endpoint or self.terraform_state.key:
            msg = "Azure does not allow terraform_state.endpoint or terraform_state.key overrides."
            raise ValueError(msg)

    def azure_cloud(self) -> AzureSpec:
        """Return the Azure block."""
        if self.azure is None:
            msg = f"Cluster {self.name!r} has no azure block."
            raise ValueError(msg)
        return self.azure

    def nebius_cloud(self) -> NebiusSpec:
        """Return the Nebius block."""
        if self.nebius is None:
            msg = f"Cluster {self.name!r} has no nebius block."
            raise ValueError(msg)
        return self.nebius

    def aws_cloud(self) -> AwsSpec:
        """Return the AWS block."""
        if self.aws is None:
            msg = f"Cluster {self.name!r} has no aws block."
            raise ValueError(msg)
        return self.aws

    def name_prefix(self) -> str:
        """Return the name prefix of the provisioner of a cluster with per-job VMs."""
        block = self._blocks()[self.provider]
        name_prefix = block.name_prefix if block is not None else None
        if name_prefix is None:
            msg = (
                f"{self.provider}.name_prefix is required for clusters using per-job "
                "VMs (provided by Arena's cluster spec)."
            )
            raise ValueError(msg)
        return name_prefix

    def gcp_cloud(self) -> GcpSpec:
        """Return the GCP block."""
        if self.gcp is None:
            msg = f"Cluster {self.name!r} has no gcp block."
            raise ValueError(msg)
        return self.gcp

    def terraform_values(self) -> dict[str, object]:
        """Return Terraform variables for this cluster."""
        storage = self.arena.storage
        if self.provider == "azure":
            values = self.azure_cloud().terraform_values(
                storage_bucket_name=storage.bucket
            )
        elif self.provider == "gcp":
            values = self.gcp_cloud().terraform_values(
                storage_bucket_name=storage.bucket
            )
        elif self.provider == "nebius":
            values = self.nebius_cloud().terraform_values(
                storage_bucket_name=storage.bucket,
                storage_endpoint=storage.endpoint,
            )
        else:
            values = self.aws_cloud().terraform_values(
                storage_bucket_name=storage.bucket,
                storage_endpoint=storage.endpoint,
                enable_gateway_api=self.arena.gateway.enable,
                job_vms=self.values.customer_job_vms,
            )
        # Older modules ignore edge_node, with a warning, and keep their edge node.
        if not self.has_edge:
            values["edge_node"] = False
        return values

    @property
    def has_edge(self) -> bool:
        """Whether the cluster serves deployments, and so gets the edge.

        :return: ``False`` for a training cluster.
        """
        return self.role != "training"


def load_cluster_spec(path: Path) -> ClusterSpec:
    """Load and validate a cluster provisioning YAML file."""
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except OSError as exc:
        msg = f"Could not read cluster spec {path}: {exc}"
        raise ValueError(msg) from exc
    except yaml.YAMLError as exc:
        msg = f"Invalid YAML in cluster spec {path}: {exc}"
        raise ValueError(msg) from exc
    if not isinstance(raw, dict):
        msg = "Cluster spec must contain a YAML mapping."
        raise ValueError(msg)
    try:
        return ClusterSpec.from_dict(raw)
    except ValueError as exc:
        msg = f"Invalid cluster spec {path}: {exc}"
        raise ValueError(msg) from exc
