# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""GCP: a small GKE agent host whose provisioner creates a VM per job.

``arena clusters create`` is the only way to make one. Arena registers it
first, so the steps of the older register-from-the-CLI flow refuse GCP.
"""

from __future__ import annotations

import json
import subprocess
from collections.abc import Callable
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import click

from agilerl.byoc.provisioning.defaults import CLUSTER_DEFAULTS
from agilerl.byoc.provisioning.module_catalog import GCP_STORAGE_RESOURCES, GCP_V2
from agilerl.byoc.provisioning.providers.base import (
    AdoptResources,
    BeforeDestroy,
    DestroyDeferred,
    DestroyExclusions,
    ManagedHost,
    refuse_destroy_while_job_vms,
    refuse_paid_leftovers,
)
from agilerl.byoc.provisioning.providers.gcp.gcloud import (
    ConfirmFn,
    data_bucket_exists,
    delete_job_routers,
    delete_terraform_state_bucket,
    ensure_terraform_state_bucket,
    job_machines,
    job_nat_regions,
    regions_with_gpu_quota,
    require_gcloud_login,
    require_gcloud_tools,
    state_prefix,
    terraform_state_bucket_exists,
    write_kubeconfig,
)
from agilerl.byoc.provisioning.providers.volumes import (
    GCE_PD_CSI_DRIVER,
    release_deadline,
    release_volumes,
)
from agilerl.byoc.provisioning.spec import ClusterSpec
from agilerl.byoc.provisioning.storage import ensure_storage_secret
from agilerl.byoc.provisioning.terraform import (
    ClusterOutputs,
    TerraformRunner,
    absolute_path,
    checked_job_network,
)

GKE_CLUSTER_RESOURCE = "google_container_cluster.arena"
GKE_SYSTEM_NODE_POOL_RESOURCE = "google_container_node_pool.system"
GCP_APIS = "google_project_service.apis"
# The module's job_network output, as Arena's install route takes it (gcp).
JOB_NETWORK_KEYS = frozenset(
    {
        "provisionerServiceAccount",
        "jobServiceAccount",
        "network",
        "subnetworkPrefix",
        "networkTag",
    }
)
# Modules from 2.2.0 add where the provisioner opens each job region's Cloud
# Router and NAT.
JOB_NETWORK_OPTIONAL_KEYS = frozenset({"egress"})
GCP_NETWORK_RESOURCE = "google_compute_network.arena"
# The home region's router and NAT, and where modules before 2.2.0 kept them,
# keyed by region beside every other job region's.
HOME_ROUTER = "google_compute_router.home"
HOME_ROUTER_NAT = "google_compute_router_nat.home"
LEGACY_ROUTERS = {
    HOME_ROUTER: "google_compute_router.nat",
    HOME_ROUTER_NAT: "google_compute_router_nat.nat",
}


def disk_cleanup_hint(spec: ClusterSpec) -> str:
    """Identify this cluster's disks in a project that can host other clusters."""
    return (
        f"Check Compute Engine > Disks in project {spec.gcp_cloud().project_id} "
        f"for arena-cluster={spec.name} and goog-k8s-cluster-name={spec.name}. "
        "Delete only detached disks you confirm belong to this cluster and are safe to discard."
    )


class GcpProvider(ManagedHost):
    """Provision Arena clusters on GCP."""

    name = "gcp"
    display_name = "GCP"
    terraform_module = "gcp"
    edge_module_version = "2.4.0"
    minimum_module_version = None
    expected_deletions: frozenset[str] = frozenset()
    cluster_address = GKE_CLUSTER_RESOURCE
    provisioned_addresses = (GKE_CLUSTER_RESOURCE, GKE_SYSTEM_NODE_POOL_RESOURCE)

    def check_account(self, spec: ClusterSpec, creating: bool = False) -> None:
        """The cloud commands check their own credentials."""

    def validate(self, spec: ClusterSpec) -> None:
        """Reject a spec this provider cannot apply."""
        if spec.terraform_state.key is not None:
            msg = (
                "terraform_state.key is only valid for S3 backends. GCP stores state "
                f"under clusters/{spec.name}/ in the state bucket; omit "
                "terraform_state.key."
            )
            raise click.ClickException(msg)
        require_gcloud_tools()

    def prepare(
        self,
        spec: ClusterSpec,
        runner: TerraformRunner,
        state_dir: Path,
        create_state_bucket: bool = False,
        prompt_create: bool = False,
        require_state_bucket: bool = True,
    ) -> tuple[ClusterSpec, Path]:
        """Check the gcloud login, open a Terraform work dir and the state bucket."""
        self.validate(spec)
        require_gcloud_login(spec.gcp_cloud().project_id)
        work_dir = runner.prepare(
            spec, module_name=self.terraform_module, state_dir=state_dir
        )
        if require_state_bucket:
            prompt: ConfirmFn | None = click.confirm if prompt_create else None
            ensure_terraform_state_bucket(
                spec, create=create_state_bucket, prompt=prompt
            )
        return spec, work_dir

    def open_state(
        self,
        spec: ClusterSpec,
        runner: TerraformRunner,
        state_dir: Path,
    ) -> Path | None:
        """Initialize remote Terraform state, or ``None`` when nothing was provisioned."""
        if not terraform_state_bucket_exists(spec):
            return None
        work_dir = runner.prepare(
            spec, module_name=self.terraform_module, state_dir=state_dir
        )
        runner.initialize(work_dir, spec)
        return work_dir

    def write_backend(self, work_dir: Path, spec: ClusterSpec) -> None:
        """Keep Terraform state in the GCS state bucket, as the gcloud login."""
        lines = [
            "terraform {",
            '  backend "gcs" {',
            f"    bucket = {json.dumps(spec.terraform_state.bucket)}",
            f"    prefix = {json.dumps(state_prefix(spec))}",
            "  }",
            "}",
            "",
        ]
        (work_dir / "backend.tf").write_text("\n".join(lines), encoding="utf-8")

    def cluster_outputs(
        self,
        values: dict[str, object],
        output_dir: Path,
        run: Callable[..., subprocess.CompletedProcess[str]],
        spec: ClusterSpec | None = None,
    ) -> ClusterOutputs:
        """Turn Terraform outputs into a kubeconfig, storage keys and the job network."""
        missing = sorted(
            name for name in GCP_V2.required_outputs if not values.get(name)
        )
        if missing:
            msg = f"Terraform outputs missing required values: {', '.join(missing)}."
            raise click.ClickException(msg)
        job_network = checked_job_network(
            values["job_network"], JOB_NETWORK_KEYS, optional=JOB_NETWORK_OPTIONAL_KEYS
        )
        kubeconfig_path = absolute_path(output_dir) / "kubeconfig"
        kubeconfig_path.parent.mkdir(parents=True, exist_ok=True)
        write_kubeconfig(
            cluster_name=values["cluster_name"],
            region=values["region"],
            project_id=values["project_id"],
            kubeconfig_path=kubeconfig_path,
            run=run,
        )
        return ClusterOutputs(
            cluster_name=values["cluster_name"],
            context=values["context"],
            kubeconfig_path=kubeconfig_path,
            storage_access_key_id=values["storage_access_key_id"],
            storage_secret_access_key=values["storage_secret_access_key"],
            worker_node_group_ids={},
            project_id=values["project_id"],
            job_network=job_network,
        )

    def post_apply(self, spec: ClusterSpec, outputs: ClusterOutputs) -> ClusterOutputs:
        """Write the storage Secret. The host serves no inference Gateway."""
        storage = spec.arena.storage
        ensure_storage_secret(
            kubeconfig_path=outputs.kubeconfig_path,
            secret_name=storage.resolved_secret_name(),
            access_key_id=outputs.storage_access_key_id,
            secret_access_key=outputs.storage_secret_access_key,
            endpoint=storage.endpoint,
        )
        return outputs

    def import_ids(self, query: AdoptResources) -> dict[str, str]:
        """Return the home region's router and NAT a module before 2.2.0 made.

        Those modules kept a router and NAT in every job region. Module 2.2.0
        keeps only the home region's, under new addresses, and forgets the
        others for the provisioner to take over.
        """
        state = query.runner.state_attributes(query.work_dir)
        key = json.dumps(query.spec.gcp_cloud().region)
        return {
            address: state[f"{legacy}[{key}]"]["id"]
            for address, legacy in LEGACY_ROUTERS.items()
            if f"{legacy}[{key}]" in state
        }

    def gpu_quota_regions(self, spec: ClusterSpec) -> list[str]:
        """Return the regions Arena offers where the project has GPU quota."""
        project_id = spec.gcp_cloud().project_id
        require_gcloud_login(project_id)
        offered = [region.name for region in CLUSTER_DEFAULTS.providers["gcp"].regions]
        return regions_with_gpu_quota(project_id, offered)

    def destroy_warning(self, spec: ClusterSpec) -> str:
        """Return any extra warning for the destroy prompt."""
        return ""

    def check_missing_state(self, spec: ClusterSpec) -> None:
        """Refuse to leave paid job resources behind without Terraform state."""
        refuse_paid_leftovers("Cloud NAT gateways", job_nat_regions(spec))
        click.echo(
            f"Cannot check volumes without Terraform state. {disk_cleanup_hint(spec)}",
            err=True,
        )

    def refuse_while_job_vms(self, spec: ClusterSpec) -> None:
        """Refuse while the provisioner's job VMs or reservations remain in the project."""
        refuse_destroy_while_job_vms(job_machines(spec), "the project")

    def before_destroy(self, query: BeforeDestroy) -> None:
        """Check jobs, remove routers outside Terraform and release disks while GKE is up."""
        spec = query.spec
        self.refuse_while_job_vms(spec)
        state = query.runner.state_attributes(query.work_dir)
        network = state.get(GCP_NETWORK_RESOURCE)
        if network is not None:
            home = state.get(HOME_ROUTER)
            delete_job_routers(
                spec,
                str(network["name"]),
                None if home is None else str(home["name"]),
            )

        hint = disk_cleanup_hint(spec)
        gcp = spec.gcp_cloud()
        cluster = state.get(GKE_CLUSTER_RESOURCE, {})
        if (
            cluster.get("name") != spec.name
            or cluster.get("project") != gcp.project_id
            or cluster.get("location") != gcp.region
        ):
            click.echo(
                f"Terraform state does not match the GKE cluster. {hint}", err=True
            )
            return
        deadline = release_deadline()
        try:
            # Never fall back to a stale context if the cluster is already gone.
            with TemporaryDirectory(dir=query.work_dir) as directory:
                config = Path(directory) / "kubeconfig"
                write_kubeconfig(
                    spec.name,
                    gcp.region,
                    gcp.project_id,
                    config,
                    partial(query.runner.run, timeout=60),
                )
                release_volumes(
                    config, GCE_PD_CSI_DRIVER, hint, query.runner.run, deadline
                )
        except subprocess.TimeoutExpired:
            click.echo(f"GKE access timed out. {hint}", err=True)
        except (click.ClickException, OSError, subprocess.SubprocessError):
            click.echo(f"Could not access GKE to release volumes. {hint}", err=True)

    def destroy_exclusions(self, query: DestroyExclusions) -> tuple[str, ...]:
        """Keep the APIs, and the experiment bucket and its key unless asked.

        The APIs stay on anyway (``disable_on_destroy`` is false), and
        targeting them would also destroy the bucket, which depends on them.
        """
        if query.delete_storage:
            return (GCP_APIS,)
        return (GCP_APIS, *GCP_STORAGE_RESOURCES)

    def destroy_deferred(self, query: DestroyDeferred) -> None:
        """Nothing is deferred: one Terraform destroy removes the rest."""

    def remote_state_available(self, spec: ClusterSpec) -> bool:
        """Return whether the state bucket still exists."""
        return terraform_state_bucket_exists(spec)

    def data_bucket_exists(self, spec: ClusterSpec) -> bool:
        """Return whether the data bucket still exists."""
        return data_bucket_exists(spec)

    def finish_destroy(
        self,
        spec: ClusterSpec,
        delete_compute_project: bool,
        delete_storage_project: bool,
        delete_storage: bool,
        state_dir: Path,
        state_missing: bool = False,
    ) -> bool:
        """Delete the state bucket with the storage."""
        if not delete_storage:
            return False
        delete_terraform_state_bucket(spec)
        return not state_missing or not self.data_bucket_exists(spec)


GCP = GcpProvider()
