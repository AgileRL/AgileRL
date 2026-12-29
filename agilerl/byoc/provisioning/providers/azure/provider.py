# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""AKS and Azure Blob storage for Arena clusters."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import click

from agilerl.byoc.provisioning.module_catalog import AZURE_STORAGE_RESOURCES
from agilerl.byoc.provisioning.providers.azure.aks import (
    cluster_id,
    cluster_outputs,
    ensure_caller_cluster_admin,
)
from agilerl.byoc.provisioning.providers.azure.az import require_az_login
from agilerl.byoc.provisioning.providers.azure.jobs import delete_job_egress, job_egress
from agilerl.byoc.provisioning.providers.azure.provisioner import require_azure_setup
from agilerl.byoc.provisioning.providers.azure.quota import gpu_quota_regions
from agilerl.byoc.provisioning.providers.azure.resources import group_id
from agilerl.byoc.provisioning.providers.azure.spec import azure_id
from agilerl.byoc.provisioning.providers.azure.state import (
    StateStorage,
    data_bucket_exists,
)
from agilerl.byoc.provisioning.providers.azure.zones import system_zone_candidates
from agilerl.byoc.provisioning.providers.base import (
    AdoptResources,
    DestroyDeferred,
    DestroyExclusions,
    ManagedHost,
    refuse_paid_leftovers,
)
from agilerl.byoc.provisioning.spec import ClusterSpec
from agilerl.byoc.provisioning.terraform import (
    CHILD_MODULE_PREFIX,
    ClusterOutputs,
    TerraformRunner,
    absolute_path,
)


def _check_local_state(spec: ClusterSpec, directory: Path, remote: bool) -> None:
    path = directory / "terraform.tfstate"
    if not path.is_file() or not path.stat().st_size:
        return
    invalid = "Cannot verify local Terraform state for this Azure cluster."
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
        managed = [item for item in state["resources"] if item["mode"] == "managed"]
    except (ValueError, KeyError, TypeError) as exc:
        raise click.ClickException(invalid) from exc
    if not managed:
        return
    if remote:
        msg = "Refusing to migrate nonempty local Terraform state into Azure Blob storage."
        raise click.ClickException(msg)
    _verify_local_resources(spec, managed)


def _local_resource_scope(
    resource: dict[str, Any], resource_id: str, subscription: str, groups: set[str]
) -> bool:
    """AzureRM stores role definitions as a subscription ID followed by the scope."""
    authorization = f"{subscription}/providers/microsoft.authorization/"
    read_role = resource.get("name") == "provisioner_read"
    if resource.get("type") == "azurerm_role_definition":
        definition, separator, scope = resource_id.partition("|")
        prefix = authorization + "roledefinitions/"
        if not definition.startswith(prefix):
            return False
        try:
            azure_id(definition[len(prefix) :])
        except ValueError:
            return False
        if read_role:
            return not separator or scope == subscription
        return scope.partition("/providers/")[0] in groups
    if resource_id.partition("/providers/")[0] in groups:
        return True
    return (
        read_role
        and resource.get("type") == "azurerm_role_assignment"
        and resource_id.startswith(authorization + "roleassignments/")
    )


def _verify_local_resources(spec: ClusterSpec, managed: list[dict[str, Any]]) -> None:
    invalid = "Local Terraform resources do not match the registered Azure cluster."
    groups = {
        group_id(spec, spec.name + suffix).lower() for suffix in ("", "-data", "-jobs")
    }
    subscription = f"/subscriptions/{spec.azure_cloud().subscription_id}"
    expected = cluster_id(spec).lower()
    matched = False
    for resource in managed:
        if "module" in resource or not isinstance(resource.get("instances"), list):
            raise click.ClickException(invalid)
        if (
            resource.get("type") == "terraform_data"
            and resource.get("name") == "system_zone"
        ):
            continue
        for instance in resource["instances"]:
            attributes = (
                instance.get("attributes") if isinstance(instance, dict) else None
            )
            resource_id = attributes.get("id") if isinstance(attributes, dict) else None
            if not isinstance(resource_id, str):
                raise click.ClickException(invalid)
            resource_id = resource_id.lower()
            if not _local_resource_scope(resource, resource_id, subscription, groups):
                raise click.ClickException(invalid)
            if resource.get("type") == "azurerm_kubernetes_cluster":
                if resource.get("name") != "arena" or resource_id != expected:
                    raise click.ClickException(invalid)
                matched = True
    if not matched:
        raise click.ClickException(invalid)


class AzureProvider(ManagedHost):
    """Provision AKS with a dedicated Blob backend and workload identity."""

    name = "azure"
    display_name = "Azure"
    terraform_module = "azure"
    edge_module_version = "1.0.0"
    minimum_module_version = "1.3.0"
    expected_deletions: frozenset[str] = frozenset()
    cluster_address = "azurerm_kubernetes_cluster.arena"
    provisioned_addresses = (cluster_address,)
    cluster_outputs = staticmethod(cluster_outputs)
    gpu_quota_regions = staticmethod(gpu_quota_regions)
    data_bucket_exists = staticmethod(data_bucket_exists)
    before_destroy = staticmethod(delete_job_egress)

    def check_account(self, spec: ClusterSpec, creating: bool = False) -> None:
        """Check the subscription before discovery, state access or teardown."""
        azure = spec.azure_cloud()
        if creating:
            require_azure_setup(azure)
        else:
            require_az_login(azure.tenant_id, azure.subscription_id)

    def validate(self, spec: ClusterSpec) -> None:
        """Check the login required to use this spec."""
        self.check_account(spec)

    def prepare(
        self,
        spec: ClusterSpec,
        runner: TerraformRunner,
        state_dir: Path,
        create_state_bucket: bool = False,
        prompt_create: bool = False,
        require_state_bucket: bool = True,
    ) -> tuple[ClusterSpec, Path]:
        """Prepare a local workspace and, when requested, the state container."""
        self.validate(spec)
        _check_local_state(spec, absolute_path(state_dir), remote=require_state_bucket)
        inputs = spec
        if prompt_create or (require_state_bucket and create_state_bucket):
            azure = replace(
                spec.azure_cloud(), system_zone_candidates=system_zone_candidates(spec)
            )
            inputs = replace(spec, azure=azure)
        work = runner.prepare(inputs, self.terraform_module, state_dir)
        if require_state_bucket:
            StateStorage(spec).ensure_terraform_state(create_state_bucket)
        return spec, work

    def open_state(
        self, spec: ClusterSpec, runner: TerraformRunner, state_dir: Path
    ) -> Path | None:
        """Open only an existing state blob, without changing role assignments."""
        if not self.remote_state_available(spec):
            return None
        _check_local_state(spec, absolute_path(state_dir), remote=True)
        work = runner.prepare(spec, self.terraform_module, state_dir)
        runner.initialize(work, spec)
        return work

    def write_backend(self, work_dir: Path, spec: ClusterSpec) -> None:
        """Prevent migration of local resources into the remote backend."""
        _check_local_state(spec, work_dir, remote=True)
        StateStorage(spec).write_backend(work_dir)

    def remote_state_available(self, spec: ClusterSpec) -> bool:
        """Check the cluster's own state key."""
        self.check_account(spec)
        return StateStorage(spec).remote_state_available()

    def post_apply(self, spec: ClusterSpec, outputs: ClusterOutputs) -> ClusterOutputs:
        """Allow this installer to use AKS without changing existing grants."""
        ensure_caller_cluster_admin(spec)
        return outputs

    def import_ids(self, query: AdoptResources) -> dict[str, str]:
        """Azure has no resources to adopt."""
        return {}

    def destroy_warning(self, spec: ClusterSpec) -> str:
        """Warn that retaining the data container does not keep Azure Files."""
        if spec.azure_cloud().shared_filesystem.provision:
            return "Azure Files and its contents will be deleted. "
        return ""

    def check_missing_state(self, spec: ClusterSpec) -> None:
        """Refuse to leave paid job resources behind without Terraform state."""
        refuse_paid_leftovers("Job NAT gateways or public IPs", list(job_egress(spec)))

    def refuse_while_job_vms(self, spec: ClusterSpec) -> None:
        """Block teardown while the jobs group is busy or has foreign resources."""
        job_egress(spec)

    def destroy_exclusions(self, query: DestroyExclusions) -> tuple[str, ...]:
        """Retain only the data container and operator access by default."""
        return () if query.delete_storage else AZURE_STORAGE_RESOURCES

    def destroy_deferred(self, query: DestroyDeferred) -> None:
        """Require Terraform to finish before deleting the state group."""
        if query.delete_storage:
            remaining = [
                address
                for address in query.runner.state_list(query.work_dir)
                if not CHILD_MODULE_PREFIX.sub("", address).startswith("data.")
            ]
            if remaining:
                msg = f"Terraform still manages {', '.join(remaining)}. Keeping the state group."
                raise click.ClickException(msg)

    def finish_destroy(
        self,
        spec: ClusterSpec,
        delete_compute_project: bool,
        delete_storage_project: bool,
        delete_storage: bool,
        state_dir: Path,
        state_missing: bool = False,
    ) -> bool:
        """Delete the dedicated state group last."""
        if not delete_storage:
            return False
        self.check_missing_state(spec)
        return StateStorage(spec).delete(state_missing=state_missing)


AZURE = AzureProvider()
