# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""Nebius Terraform auth, kubeconfig, and post-apply cluster setup."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from collections.abc import Callable, Mapping
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import click

from agilerl.byoc.provisioning.gateway_api import configure_gateway_api
from agilerl.byoc.provisioning.inference import (
    DEFAULT_INFERENCE_TLS_SECRET_NAME,
    normalize_inference_domain,
    resolve_inference_hostname_template,
)
from agilerl.byoc.provisioning.providers.base import (
    AdoptResources,
    BeforeDestroy,
    CreatedProjectsQuery,
    DestroyDeferred,
    DestroyExclusions,
    EnsureGateway,
    HandOver,
    InstallCni,
    job_inventory_access,
    refuse_destroy_while_job_vms,
    refuse_paid_leftovers,
)
from agilerl.byoc.provisioning.providers.nebius.ephemeral import (
    check_provisioner_identity,
    delete_ephemeral_regions,
    delete_provisioner_identity,
    ensure_ephemeral_regions,
    ensure_provisioner_identity,
    job_disk_projects,
    job_instances,
    refuse_another_clusters_account,
)
from agilerl.byoc.provisioning.providers.nebius.kubeconfig import (
    build_nebius_kubeconfig_argv,
    resolve_kubeconfig_executable,
)
from agilerl.byoc.provisioning.providers.nebius.terraform import (
    TerraformStateCredentials,
    bucket_exists,
    credentials_path,
    delete_bucket,
    delete_nebius_project,
    delete_project_compute_disks,
    delete_project_storage_buckets,
    delete_terraform_state_bucket,
    delete_tfstate_iam,
    ensure_terraform_state_bucket,
    experiment_storage_import_ids,
    fetch_terraform_state_credentials,
    find_storage_project_id,
    find_tenant_project_id,
    nebius_project_exists,
    nebius_project_name,
    nebius_region_from_endpoint,
    read_terraform_state_credentials,
    require_region_quotas,
    terraform_state_bucket_exists,
    write_terraform_state_credentials,
)
from agilerl.byoc.provisioning.runtime_class import ensure_gpu_runtime_class
from agilerl.byoc.provisioning.spec import ClusterSpec
from agilerl.byoc.provisioning.storage import ensure_storage_secret
from agilerl.byoc.provisioning.terraform import (
    ClusterOutputs,
    TerraformRunner,
    absolute_path,
    configured_backend_type,
    terraform_address_matches,
    worker_node_group_ids,
)

NEBIUS_SA_AUTH_ENV_VARS = (
    "AUTHKEY_PRIVATE_PATH",
    "AUTHKEY_PUBLIC_ID",
)
NEBIUS_PROVIDER_SERVICE_ACCOUNT = """\
provider "nebius" {
  service_account = {
    private_key_file_env = "AUTHKEY_PRIVATE_PATH"
    public_key_id_env    = "AUTHKEY_PUBLIC_ID"
    account_id_env       = "SA_ID"
  }
}
"""
NEBIUS_PROVIDER_PROFILE = """\
provider "nebius" {
  profile = {}
}
"""

NEBIUS_COMPUTE_PROJECT_RESOURCE = "nebius_iam_v2_project.arena"
NEBIUS_STORAGE_PROJECT_RESOURCE = "nebius_iam_v2_project.storage"
NEBIUS_MK8S_CLUSTER_RESOURCE = "nebius_mk8s_v1_cluster.arena"
NEBIUS_DATA_BUCKET_RESOURCE = "nebius_storage_v1_bucket.arena_data"

# Experiment data, metrics, and checkpoints live in these resources.
NEBIUS_OBJECT_STORAGE_RESOURCES = (
    NEBIUS_DATA_BUCKET_RESOURCE,
    "nebius_iam_v2_access_key.storage",
    "nebius_iam_v1_group_membership.storage_editor",
    "nebius_iam_v1_group.storage_editors",
    "nebius_iam_v1_service_account.storage",
)

# Modules before 1.5.0 made the account the nodes run as a tenant admin, and
# gave the provisioner a key of it from Terraform state.
NEBIUS_NODES_ADMIN_RESOURCE = "nebius_iam_v1_group_membership.arena_admin[0]"
NEBIUS_NODES_ADMIN_RESOURCES = frozenset(
    {
        NEBIUS_NODES_ADMIN_RESOURCE,
        "nebius_iam_v1_auth_public_key.arena[0]",
        "tls_private_key.arena[0]",
    }
)
# What the nodes pull images with instead.
NEBIUS_NODES_VIEWER_RESOURCES = (
    "nebius_iam_v1_group.nodes[0]",
    "nebius_iam_v1_group_membership.nodes[0]",
    "nebius_iam_v1_access_permit.nodes[0]",
)


def nebius_service_account_id() -> str:
    """Return the Terraform provider service-account ID, or empty if unset."""
    return os.environ.get("SA_ID", "").strip()


def write_nebius_provider_config(work_dir: Path) -> None:
    """Write Nebius provider auth: service-account keys, or the CLI profile."""
    work_dir.mkdir(parents=True, exist_ok=True)
    content = (
        NEBIUS_PROVIDER_SERVICE_ACCOUNT
        if nebius_service_account_id()
        else NEBIUS_PROVIDER_PROFILE
    )
    (work_dir / "provider.tf").write_text(content, encoding="utf-8")


def validate_nebius_spec(spec: ClusterSpec) -> None:
    """Validate inputs required by the packaged Nebius module."""
    if spec.values.customer_job_vms and (
        spec.nebius_cloud().service_account_id or nebius_service_account_id()
    ):
        msg = (
            "Arena creates the service accounts used by this cluster's nodes and "
            "provisioner. Unset SA_ID and nebius.service_account_id, sign in with "
            "the Nebius CLI, and rerun the command. To grant additional permissions "
            f"to nodes, add an access permit to group `{spec.name}-nodes`."
        )
        raise click.ClickException(msg)
    if nebius_service_account_id():
        missing = [
            name
            for name in NEBIUS_SA_AUTH_ENV_VARS
            if not os.environ.get(name, "").strip()
        ]
        if missing:
            msg = (
                "Nebius Terraform service-account auth env vars are not set: "
                f"{', '.join(missing)}. "
                "Export AUTHKEY_PRIVATE_PATH (private key file) and "
                "AUTHKEY_PUBLIC_ID, or unset SA_ID to authenticate with the "
                "Nebius CLI profile."
            )
            raise click.ClickException(msg)
        private_key = Path(os.environ["AUTHKEY_PRIVATE_PATH"]).expanduser()
        if not private_key.is_file():
            msg = (
                "AUTHKEY_PRIVATE_PATH is not a file: "
                f"{private_key}. Point it at the Nebius authorized-key PEM."
            )
            raise click.ClickException(msg)
    if resolve_kubeconfig_executable(["nebius"]) is None:
        msg = (
            "Nebius CLI not found. Install it, set NEBIUS_CLI to its path, "
            "or add ~/.nebius/bin to PATH."
        )
        raise click.ClickException(msg)
    if shutil.which("kubectl") is None:
        msg = (
            "kubectl not found on PATH; install kubectl before provisioning "
            "the GPU RuntimeClass and Gateway API."
        )
        raise click.ClickException(msg)


def nebius_bootstrap_targets(spec: ClusterSpec) -> tuple[str, ...]:
    """Return Nebius project resources the spec does not already name."""
    targets = []
    cloud = spec.nebius_cloud()
    if cloud.project_id is None:
        targets.append(NEBIUS_COMPUTE_PROJECT_RESOURCE)
    if cloud.storage_project_id is None:
        targets.append(NEBIUS_STORAGE_PROJECT_RESOURCE)
    return tuple(targets)


def terraform_project_id(value: object, name: str) -> str:
    """Return a project id from one Terraform output."""
    if not isinstance(value, str) or not value.strip():
        msg = f"Terraform did not return the Nebius {name}."
        raise click.ClickException(msg)
    return value.strip()


def _with_storage_project(spec: ClusterSpec) -> ClusterSpec | None:
    """*spec* naming its storage project, or ``None`` when there is none.

    Arena's spec never names the projects provisioning makes, so a folder
    that has not run for this cluster (``destroy`` from anywhere) finds the
    ``{cluster}-storage`` project by name.
    """
    project_id = find_storage_project_id(spec)
    if project_id is None:
        return None
    return replace(
        spec, nebius=replace(spec.nebius_cloud(), storage_project_id=project_id)
    )


def _earlier_state_credentials(
    spec: ClusterSpec,
    state_dir: Path,
    credentials: TerraformStateCredentials | None,
) -> TerraformStateCredentials | None:
    """Keys to the state bucket an earlier run made, or ``None`` when there is none.

    Keys this folder lacks are read back from Nebius, so a fresh folder opens
    the state instead of making the projects again.
    """
    located = _with_storage_project(spec)
    if located is None or not terraform_state_bucket_exists(located):
        return None
    if credentials is None:
        credentials = fetch_terraform_state_credentials(located)
        write_terraform_state_credentials(state_dir, credentials)
    return credentials


def _bootstrap_nebius_projects(
    spec: ClusterSpec,
    runner: TerraformRunner,
    work_dir: Path,
    state_dir: Path,
    create_state_bucket: bool,
    prompt: Callable[[str], bool] | None,
) -> tuple[ClusterSpec, bool]:
    """Create omitted Nebius projects and return whether remote state is open."""
    bootstrap_targets = nebius_bootstrap_targets(spec)
    if not bootstrap_targets:
        return spec, False
    credentials = read_terraform_state_credentials(state_dir)
    # Project ids may be omitted while this directory is already on the S3 backend.
    opened_remote = (
        credentials is not None and configured_backend_type(work_dir) == "s3"
    )
    if not opened_remote:
        earlier = _earlier_state_credentials(spec, state_dir, credentials)
        opened_remote = earlier is not None
        credentials = earlier or credentials
    if credentials is not None:
        runner.extra_env.update(credentials.environ())
    if opened_remote:
        if spec.nebius_cloud().storage_project_id is not None:
            runner.extra_env.update(
                ensure_terraform_state_bucket(
                    spec,
                    state_dir=state_dir,
                    create=create_state_bucket,
                    prompt=prompt,
                )
            )
        runner.initialize(work_dir, spec)
        present = runner.state_list(work_dir)
        missing_targets = tuple(
            target
            for target in bootstrap_targets
            if not any(
                terraform_address_matches(address, (target,)) for address in present
            )
        )
        if missing_targets:
            runner.apply_targets(work_dir, missing_targets)
    else:
        if not create_state_bucket and prompt is None:
            # destroy and status only read what create made; they never make it.
            project = spec.nebius_cloud().storage_project_id or f"{spec.name}-storage"
            msg = (
                f"Cluster {spec.name!r} has no Terraform state in Nebius: state "
                f"bucket {spec.terraform_state.bucket!r} was not found in project "
                f"{project!r}. The cluster was either never created or has already "
                "been destroyed."
            )
            raise click.ClickException(msg)
        # Nothing exists yet, so a short quota stops here with nothing to
        # clean up.
        require_region_quotas(spec)
        runner.initialize_without_backend(work_dir)
        runner.apply_targets(work_dir, bootstrap_targets)
    spec = replace(
        spec,
        nebius=replace(
            spec.nebius_cloud(),
            project_id=terraform_project_id(
                runner.terraform_output(work_dir, "project_id"),
                "project_id",
            ),
            storage_project_id=terraform_project_id(
                runner.terraform_output(work_dir, "storage_project_id"),
                "storage_project_id",
            ),
        ),
    )
    return spec, opened_remote


def _optional_string(value: object) -> str | None:
    """Return non-empty output strings, otherwise None."""
    return value.strip() if isinstance(value, str) and value.strip() else None


def _write_nebius_kubeconfig(
    cluster_id: str,
    context: str,
    kubeconfig_path: Path,
    run: Callable[..., subprocess.CompletedProcess[str]],
) -> None:
    """Write a kubeconfig for the Nebius cluster."""
    if resolve_kubeconfig_executable(["nebius"]) is None:
        msg = (
            "Nebius CLI not found. Install it, set NEBIUS_CLI to its path, "
            "or add ~/.nebius/bin to PATH."
        )
        raise click.ClickException(msg)
    argv = build_nebius_kubeconfig_argv(
        cluster_id=cluster_id,
        context_name=context,
        kubeconfig_path=kubeconfig_path,
    )
    try:
        result = run(argv, check=False, text=True)
    except FileNotFoundError as exc:
        msg = (
            f"Nebius CLI not found: {argv[0]!r}. "
            "Install it, set NEBIUS_CLI to its path, or add ~/.nebius/bin to PATH."
        )
        raise click.ClickException(msg) from exc
    if result.returncode != 0:
        msg = (
            "Could not retrieve kubeconfig from Nebius "
            f"({argv[0]} exited {result.returncode})."
        )
        raise click.ClickException(msg)
    if not kubeconfig_path.is_file():
        msg = "Nebius CLI did not write a kubeconfig file."
        raise click.ClickException(msg)


class NebiusProvider:
    """Provision Arena clusters on Nebius.

    Ephemeral GPU regions need the projects and tunnel-agent IAM in ephemeral.md.
    """

    name = "nebius"
    display_name = "Nebius"
    terraform_module = "nebius"
    edge_module_version = "1.3.0"
    # The first release whose nodes aren't tenant admins.
    minimum_module_version = "1.5.0"
    expected_deletions = NEBIUS_NODES_ADMIN_RESOURCES
    cluster_address = NEBIUS_MK8S_CLUSTER_RESOURCE
    provisioned_addresses = (NEBIUS_MK8S_CLUSTER_RESOURCE,)

    def check_account(self, spec: ClusterSpec, creating: bool = False) -> None:
        """The cloud commands check their own credentials."""

    def validate(self, spec: ClusterSpec) -> None:
        """Reject a spec this provider cannot apply."""
        validate_nebius_spec(spec)

    def prepare(
        self,
        spec: ClusterSpec,
        runner: TerraformRunner,
        state_dir: Path,
        create_state_bucket: bool = False,
        prompt_create: bool = False,
        require_state_bucket: bool = True,
    ) -> tuple[ClusterSpec, Path]:
        """Validate the spec, write provider auth, and open a Terraform work dir.

        :param require_state_bucket: When false, a missing state bucket is left alone.
        """
        validate_nebius_spec(spec)
        project_id = spec.nebius_cloud().project_id
        # Only create prompts. Destroy must run whoever owns the account.
        if prompt_create and spec.values.customer_job_vms and project_id is not None:
            refuse_another_clusters_account(spec, project_id)
        work_dir = runner.prepare(
            spec, module_name=self.terraform_module, state_dir=state_dir
        )
        write_nebius_provider_config(work_dir)
        if not require_state_bucket:
            return spec, work_dir
        prompt: Callable[[str], bool] | None = click.confirm if prompt_create else None
        spec, opened_remote = _bootstrap_nebius_projects(
            spec,
            runner,
            work_dir,
            state_dir,
            create_state_bucket=create_state_bucket,
            prompt=prompt,
        )
        if not opened_remote:
            runner.extra_env.update(
                ensure_terraform_state_bucket(
                    spec,
                    state_dir=state_dir,
                    create=create_state_bucket,
                    prompt=prompt,
                )
            )
        return spec, work_dir

    def open_state(
        self,
        spec: ClusterSpec,
        runner: TerraformRunner,
        state_dir: Path,
    ) -> Path | None:
        """Initialize remote Terraform state, or ``None`` when nothing was provisioned."""
        credentials = read_terraform_state_credentials(
            state_dir
        ) or _earlier_state_credentials(spec, state_dir, None)
        if credentials is None:
            return None
        runner.extra_env.update(credentials.environ())
        work_dir = runner.prepare(
            spec, module_name=self.terraform_module, state_dir=state_dir
        )
        write_nebius_provider_config(work_dir)
        runner.initialize(work_dir, spec)
        return work_dir

    def write_backend(self, work_dir: Path, spec: ClusterSpec) -> None:
        """Write the Nebius Object Storage S3 backend for Terraform state."""
        state = spec.terraform_state
        endpoint = state.s3_endpoint(spec.arena.storage.endpoint)
        region = nebius_region_from_endpoint(endpoint)
        key = state.object_key(spec.name)
        (work_dir / "backend.tf").write_text(
            "\n".join(
                [
                    "terraform {",
                    '  backend "s3" {',
                    f"    bucket                      = {json.dumps(state.bucket)}",
                    f"    key                         = {json.dumps(key)}",
                    f"    region                      = {json.dumps(region)}",
                    f"    endpoints                   = {{ s3 = {json.dumps(endpoint)} }}",
                    "    use_lockfile                = true",
                    "    skip_credentials_validation = true",
                    "    skip_region_validation      = true",
                    "    skip_requesting_account_id  = true",
                    "    skip_metadata_api_check     = true",
                    "  }",
                    "}",
                    "",
                ]
            ),
            encoding="utf-8",
        )

    def cluster_outputs(
        self,
        values: dict[str, object],
        output_dir: Path,
        run: Callable[..., subprocess.CompletedProcess[str]],
        spec: ClusterSpec | None = None,
    ) -> ClusterOutputs:
        """Turn Terraform outputs into a kubeconfig and storage credentials."""
        required = (
            "cluster_name",
            "context",
            "cluster_id",
            "storage_access_key_id",
            "storage_secret_access_key",
        )
        missing = [name for name in required if not values.get(name)]
        if missing:
            msg = f"Terraform outputs missing required values: {', '.join(missing)}."
            raise click.ClickException(msg)
        # Empty for a cluster whose GPU work runs on per-job VMs.
        worker_ids = worker_node_group_ids(values.get("worker_node_group_ids"))
        kubeconfig_path = absolute_path(output_dir) / "kubeconfig"
        kubeconfig_path.parent.mkdir(parents=True, exist_ok=True)
        cluster_id = values["cluster_id"]
        if not isinstance(cluster_id, str) or not cluster_id.strip():
            msg = "Terraform output cluster_id must be a non-empty string."
            raise click.ClickException(msg)
        context = str(values["context"])
        _write_nebius_kubeconfig(cluster_id, context, kubeconfig_path, run)
        return ClusterOutputs(
            cluster_name=str(values["cluster_name"]),
            context=str(values["context"]),
            kubeconfig_path=kubeconfig_path,
            storage_access_key_id=str(values["storage_access_key_id"]),
            storage_secret_access_key=str(values["storage_secret_access_key"]),
            worker_node_group_ids=worker_ids,
            storage_class_name=_optional_string(values.get("storage_class_name")),
            storage_endpoint=_optional_string(values.get("storage_endpoint")),
            storage_bucket=_optional_string(values.get("storage_bucket")),
            project_id=_optional_string(values.get("project_id")),
            storage_project_id=_optional_string(values.get("storage_project_id")),
            catalog_access_key_id=_optional_string(values.get("catalog_access_key_id")),
            catalog_secret_access_key=_optional_string(
                values.get("catalog_secret_access_key")
            ),
            catalog_group_id=_optional_string(values.get("catalog_group_id")),
        )

    def install_cni(self, query: InstallCni) -> None:
        """Nebius nodes join with the cluster CNI already running."""
        query.spec.nebius_cloud()

    def has_old_access(self, query: HandOver) -> bool:
        """Whether a customer cluster's nodes and provisioner are still tenant admins."""
        # Without its cluster there is no provisioner yet: a first create stopped early.
        return query.spec.values.customer_job_vms and {
            NEBIUS_NODES_ADMIN_RESOURCE,
            NEBIUS_MK8S_CLUSTER_RESOURCE,
        } <= set(query.runner.state_list(query.work_dir))

    def hand_over(self, query: HandOver) -> bool:
        """Move a customer cluster's nodes and provisioner off tenant admin.

        Terraform's state decides, whatever module release is pinned here. The
        nodes get their viewer permit and the provisioner its own account, and
        proves it, before the next apply removes the access both had.

        :return: Whether it made the provisioner a new key.
        :raises click.ClickException: While work is live, or when a step fails.
        """
        spec = query.spec
        runner = query.runner
        if not self.has_old_access(query):
            return False
        if query.work_is_live():
            msg = (
                "Active workloads are running on this cluster (such as a training "
                "run, evaluation, deployment, or dataset import). This upgrade "
                "restarts the provisioner that manages their VMs. Rerun the upgrade "
                "once those workloads have finished."
            )
            raise click.ClickException(msg)
        runner.apply_targets(query.work_dir, NEBIUS_NODES_VIEWER_RESOURCES)
        cluster = runner.state_attributes(query.work_dir)[NEBIUS_MK8S_CLUSTER_RESOURCE]
        with TemporaryDirectory() as folder:
            kubeconfig_path = Path(folder) / "kubeconfig"
            _write_nebius_kubeconfig(
                cluster["id"], spec.name, kubeconfig_path, runner.run
            )
            return ensure_provisioner_identity(
                spec, kubeconfig_path, old_access_goes_next=True
            )

    def cni_behind(self, cilium: Mapping[str, Any] | None) -> bool:
        """Nebius runs and upgrades its managed Cilium."""
        return False

    def upgrade_cni(
        self, spec: ClusterSpec, work_dir: Path, confirm: Callable[[str], None]
    ) -> None:
        """Nebius runs and upgrades its managed Cilium."""

    def post_apply(self, spec: ClusterSpec, outputs: ClusterOutputs) -> ClusterOutputs:
        """Install storage credentials, the GPU RuntimeClass, and Gateway API."""
        arena = spec.arena
        cloud = spec.nebius_cloud()
        inference = arena.inference
        inference_domain = normalize_inference_domain(inference.domain)
        hostname_template = resolve_inference_hostname_template(
            inference.hostname_template,
        )
        tls_secret_name = inference.tls_secret_name
        outputs = replace(
            outputs,
            project_id=cloud.project_id or outputs.project_id,
            storage_project_id=cloud.storage_project_id or outputs.storage_project_id,
            inference_domain=inference_domain,
            inference_hostname_template=hostname_template,
            inference_tls_secret_name=tls_secret_name
            or DEFAULT_INFERENCE_TLS_SECRET_NAME,
        )
        if not arena.storage.install:
            ensure_storage_secret(
                kubeconfig_path=outputs.kubeconfig_path,
                secret_name=arena.storage.resolved_secret_name(),
                access_key_id=outputs.storage_access_key_id,
                secret_access_key=outputs.storage_secret_access_key,
                endpoint=arena.storage.endpoint,
            )
        ensure_gpu_runtime_class(kubeconfig_path=outputs.kubeconfig_path)
        parent_refs = self.ensure_gateway(
            EnsureGateway(spec, outputs.kubeconfig_path, {})
        )
        if parent_refs is not None:
            outputs = replace(outputs, gateway_api_parent_refs=parent_refs)
        ensure_ephemeral_regions(spec)
        if spec.values.customer_job_vms and ensure_provisioner_identity(
            spec, outputs.kubeconfig_path
        ):
            outputs = replace(outputs, new_provisioner_key=True)
        return outputs

    def finish_create(self, spec: ClusterSpec, outputs: ClusterOutputs) -> None:
        """Check the running provisioner's own account from its pod."""
        if spec.values.customer_job_vms:
            check_provisioner_identity(
                spec, outputs.kubeconfig_path, new_key=outputs.new_provisioner_key
            )

    def ensure_gateway(self, query: EnsureGateway) -> list[dict[str, str]] | None:
        """Create the Cilium Gateway when the spec enables it."""
        spec = query.spec
        kubeconfig_path = query.kubeconfig_path
        arena = spec.arena
        if not arena.gateway.enable:
            return None
        return configure_gateway_api(
            kubeconfig_path=kubeconfig_path,
            gateway_name=arena.gateway.name,
            domain=normalize_inference_domain(arena.inference.domain),
            tls_secret_name=arena.inference.tls_secret_name,
        )

    def import_ids(self, query: AdoptResources) -> dict[str, str]:
        """Return existing experiment-storage resources Terraform should adopt."""
        return experiment_storage_import_ids(query.spec)

    def created_projects(self, query: CreatedProjectsQuery) -> tuple[bool, bool]:
        """Return whether this cluster created the compute and storage projects."""
        spec = query.spec
        cloud = spec.nebius_cloud()
        created_compute = cloud.project_id is None or any(
            terraform_address_matches(address, (NEBIUS_COMPUTE_PROJECT_RESOURCE,))
            for address in query.addresses
        )
        created_storage = cloud.storage_project_id is None or any(
            terraform_address_matches(address, (NEBIUS_STORAGE_PROJECT_RESOURCE,))
            for address in query.addresses
        )
        if query.state_missing and cloud.project_id is not None and not created_compute:
            created_compute = nebius_project_name(cloud.project_id) == spec.name
        if (
            query.state_missing
            and cloud.storage_project_id is not None
            and not created_storage
        ):
            created_storage = (
                nebius_project_name(cloud.storage_project_id) == f"{spec.name}-storage"
            )
        return (created_compute, created_storage)

    def destroy_warning(self, spec: ClusterSpec) -> str:
        """Return any extra warning for the destroy prompt."""
        return ""

    def check_missing_state(self, spec: ClusterSpec) -> None:
        """Refuse to leave paid job resources behind without Terraform state."""
        if spec.values.customer_job_vms:
            with job_inventory_access("the tenant project and compute disk lists"):
                projects = job_disk_projects(spec)
            refuse_paid_leftovers("Job disks", projects)

    def refuse_while_job_vms(self, spec: ClusterSpec) -> None:
        """Refuse while the provisioner's job VMs remain in the cluster's region projects."""
        spec.nebius_cloud()
        if spec.values.customer_job_vms:
            with job_inventory_access("the tenant project and compute instance lists"):
                machines = job_instances(spec)
            refuse_destroy_while_job_vms(machines, "the cluster's region projects")

    def before_destroy(self, query: BeforeDestroy) -> None:
        """Refuse while job VMs remain. The Gateway goes with the Kubernetes cluster."""
        self.refuse_while_job_vms(query.spec)

    def destroy_exclusions(self, query: DestroyExclusions) -> tuple[str, ...]:
        """Leave the storage to :meth:`destroy_deferred` and the projects to ``finish_destroy``."""
        return (
            *NEBIUS_OBJECT_STORAGE_RESOURCES,
            NEBIUS_COMPUTE_PROJECT_RESOURCE,
            NEBIUS_STORAGE_PROJECT_RESOURCE,
        )

    def destroy_deferred(self, query: DestroyDeferred) -> None:
        """With the storage, delete the data bucket and its IAM once the cluster is gone.

        Terraform can't delete a bucket that holds objects, so the Nebius CLI
        deletes it, objects and all, and Terraform forgets it once Nebius
        answers that it is gone.
        """
        query.spec.nebius_cloud()
        if not query.delete_storage:
            return
        state = query.runner.state_attributes(query.work_dir)
        bucket = state.get(NEBIUS_DATA_BUCKET_RESOURCE)
        if bucket is not None:
            delete_bucket(bucket["id"], query.spec.arena.storage.bucket)
            query.runner.state_rm(query.work_dir, NEBIUS_DATA_BUCKET_RESOURCE)
        query.runner.destroy(query.work_dir, only=NEBIUS_OBJECT_STORAGE_RESOURCES)

    def gpu_quota_regions(self, spec: ClusterSpec) -> list[str]:
        """Return none: the provisioner makes a region's network when a job first lands there."""
        return []

    def remote_state_available(self, spec: ClusterSpec) -> bool:
        """Return whether the storage project and its Terraform state bucket still exist."""
        located = _with_storage_project(spec)
        return located is not None and terraform_state_bucket_exists(located)

    def data_bucket_exists(self, spec: ClusterSpec) -> bool:
        """Return whether the data bucket still exists; it goes with its storage project."""
        located = _with_storage_project(spec)
        return located is not None and bucket_exists(
            located, located.arena.storage.bucket, "data"
        )

    def finish_destroy(
        self,
        spec: ClusterSpec,
        delete_compute_project: bool,
        delete_storage_project: bool,
        delete_storage: bool,
        state_dir: Path,
        state_missing: bool = False,
    ) -> bool:
        """Delete the provisioner's identity, the projects and the jobs' region projects; with the storage, the state too.

        Without Terraform state the spec may name no project, so each is looked
        up by name; one that is gone is already deleted. A project Nebius keeps
        for its default public IP pool is named at the end, after everything
        else is deleted.
        """
        cloud = spec.nebius_cloud()
        if spec.values.customer_job_vms:
            delete_provisioner_identity(spec, project_goes_next=delete_compute_project)
        kept: list[str | None] = []
        if delete_compute_project:
            project_id = cloud.project_id or find_tenant_project_id(
                cloud.tenant_id, spec.name
            )
            if project_id is not None and nebius_project_exists(project_id):
                # CSI disks are not Terraform resources, so cluster destroy leaves them.
                delete_project_compute_disks(project_id)
                kept.append(delete_nebius_project(project_id))
        kept.extend(delete_ephemeral_regions(spec))
        if delete_storage:
            located = _with_storage_project(spec)
            if located is not None:
                delete_tfstate_iam(located)
                delete_terraform_state_bucket(located)
            path = credentials_path(state_dir)
            if path.is_file():
                path.unlink()
            # The storage project contains the state bucket, so it follows the bucket.
            storage_project_id = (
                located.nebius_cloud().storage_project_id if located else None
            )
            if (
                delete_storage_project
                and storage_project_id is not None
                and nebius_project_exists(storage_project_id)
            ):
                delete_project_storage_buckets(storage_project_id)
                kept.append(delete_nebius_project(storage_project_id))
        echo_kept_projects([note for note in kept if note is not None], delete_storage)
        return delete_storage and (
            not state_missing or not self.data_bucket_exists(spec)
        )


def echo_kept_projects(kept: list[str], delete_storage: bool) -> None:
    """Name the projects Nebius keeps for their default public IP pool, and what to do.

    :param kept: One line per kept project, naming its pools.
    :param delete_storage: This destroy deleted the storage, so a re-run needs
        --delete-storage to find the projects again; otherwise the state still
        holds them.
    """
    if not kept:
        return
    for note in kept:
        click.echo(f"{note}.")
    again = " with --delete-storage" if delete_storage else ""
    click.echo(
        "Nebius creates a default public IP pool with a project's first network and "
        "retains it after the network is deleted. Tenants cannot delete this pool, "
        "and Nebius will not delete a project that still contains one. The pool "
        "incurs no charges. Contact Nebius support to delete the pool, then rerun "
        f"destroy{again} to delete the project."
    )


NEBIUS = NebiusProvider()
