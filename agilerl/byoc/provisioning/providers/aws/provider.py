# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""AWS Terraform auth, kubeconfig, and post-apply cluster setup."""

from __future__ import annotations

import json
import subprocess
from collections.abc import Callable, Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

import click

from agilerl.byoc.provisioning.defaults import CLUSTER_DEFAULTS
from agilerl.byoc.provisioning.inference import (
    DEFAULT_INFERENCE_TLS_SECRET_NAME,
    normalize_inference_domain,
    resolve_inference_hostname_template,
)
from agilerl.byoc.provisioning.kubectl import AGENT_RELEASE
from agilerl.byoc.provisioning.providers.aws.access import (
    caller_eks_principal,
    eks_cluster_is_active,
    ensure_caller_cluster_admin,
)
from agilerl.byoc.provisioning.providers.aws.autoscaler import (
    ensure_cluster_autoscaler,
)
from agilerl.byoc.provisioning.providers.aws.cilium import (
    api_server_host,
    cilium_behind,
    ensure_cilium,
    native_routing_cidr,
    upgrade_cilium,
)
from agilerl.byoc.provisioning.providers.aws.cilium_agents import (
    replace_outdated_agents,
)
from agilerl.byoc.provisioning.providers.aws.filesystem import (
    EBS_CSI_DRIVER,
    ensure_default_storage_class,
    ensure_efs_storage_class,
)
from agilerl.byoc.provisioning.providers.aws.gateway import (
    WEBHOOK_CERT_DIRECTORY,
    configure_eks_gateway,
    delete_eks_gateway,
    delete_load_balancer_service,
)
from agilerl.byoc.provisioning.providers.aws.gpu import (
    ensure_gpu_startup_taint,
    ensure_nvidia_device_plugin,
)
from agilerl.byoc.provisioning.providers.aws.jobs import (
    delete_job_leftovers,
    has_job_egress,
    job_machines,
    legacy_name_prefix,
    prepare_job_vms,
    regions_with_gpu_quota,
)
from agilerl.byoc.provisioning.providers.aws.kubeconfig import (
    kubeconfig_server,
    resolve_aws_executable,
    write_eks_kubeconfig,
)
from agilerl.byoc.provisioning.providers.aws.provisioner import require_caller_account
from agilerl.byoc.provisioning.providers.aws.spec import (
    AwsSpec,
)
from agilerl.byoc.provisioning.providers.aws.terraform import (
    TFSTATE_BACKEND_CREDENTIALS_FILE,
    TFSTATE_BACKEND_PROFILE,
    bucket_exists,
    coredns_import_ids,
    credentials_path,
    delete_access_keys,
    delete_terraform_state_bucket,
    delete_tfstate_user,
    ensure_terraform_state_bucket,
    ensure_terraform_state_credentials,
    iam_user_exists,
    read_terraform_state_credentials,
    route_import_ids,
    terraform_state_bucket_exists,
    write_terraform_state_profile,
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
    run_with_region_progress,
)
from agilerl.byoc.provisioning.providers.volumes import (
    release_deadline,
    release_volumes,
)
from agilerl.byoc.provisioning.runtime_class import ensure_gpu_runtime_class
from agilerl.byoc.provisioning.spec import ClusterSpec
from agilerl.byoc.provisioning.storage import ensure_storage_secret
from agilerl.byoc.provisioning.terraform import (
    ClusterOutputs,
    TerraformRunner,
    absolute_path,
    worker_node_group_ids,
)

AWS_EKS_CLUSTER_RESOURCE = "aws_eks_cluster.arena"
AWS_EKS_SYSTEM_NODE_GROUP_RESOURCE = "aws_eks_node_group.arena"
AWS_STORAGE_IAM_RESOURCES = (
    "aws_iam_user.storage",
    "aws_iam_access_key.storage",
    "aws_iam_user_policy.storage",
)
AWS_OBJECT_STORAGE_RESOURCES = (
    "aws_s3_bucket.arena_data",
    "aws_s3_bucket_public_access_block.arena_data",
    "aws_s3_bucket_lifecycle_configuration.arena_data",
    *AWS_STORAGE_IAM_RESOURCES,
)
# byoc-provisioner cannot list instance profiles or IAM user groups.
AWS_ROLE_IAM_RESOURCES = (
    "aws_iam_role.cluster",
    "aws_iam_role_policy_attachment.cluster",
    "aws_iam_role.node",
    "aws_iam_role_policy_attachment.node",
    "aws_iam_role_policy.cilium_eni",
    "aws_iam_role.efs_csi",
    "aws_iam_role_policy_attachment.efs_csi",
    "aws_iam_role.ebs_csi",
    "aws_iam_role_policy_attachment.ebs_csi",
    "aws_iam_role.load_balancer_controller",
    "aws_iam_policy.load_balancer_controller",
    "aws_iam_role_policy_attachment.load_balancer_controller",
    "aws_iam_role.cluster_autoscaler",
    "aws_iam_role_policy.cluster_autoscaler",
    "aws_iam_role.provisioner",
    "aws_iam_role_policy.provisioner",
    "aws_iam_instance_profile.job_vm",
    "aws_iam_role.job_vm",
)


def caller_iam_resources(delete_storage: bool) -> tuple[str, ...]:
    """Return IAM addresses destroyed after the infrastructure."""
    if delete_storage:
        return (*AWS_ROLE_IAM_RESOURCES, *AWS_STORAGE_IAM_RESOURCES)
    return AWS_ROLE_IAM_RESOURCES


def _aws_values(spec: ClusterSpec) -> AwsSpec:
    values = spec.aws
    if values is not None:
        return values
    msg = f"Cluster {spec.name!r} is not an AWS spec."
    raise click.ClickException(msg)


def _for_caller_account(
    spec: ClusterSpec, cluster_teardown: bool = False
) -> ClusterSpec:
    """Use the recorded account, or bind a legacy spec to this AWS identity."""
    values = _aws_values(spec)
    account = require_caller_account(
        values.account_id, cluster_teardown=cluster_teardown
    )
    if values.account_id is None:
        return replace(spec, aws=replace(values, account_id=account))
    return spec


def _optional_string(value: object) -> str | None:
    """Return non-empty output strings, otherwise None."""
    return value.strip() if isinstance(value, str) and value.strip() else None


class AwsProvider:
    """Provision Arena clusters on AWS."""

    name = "aws"
    display_name = "AWS"
    terraform_module = "aws"
    edge_module_version = "2.6.0"
    minimum_module_version = None
    expected_deletions: frozenset[str] = frozenset()
    cluster_address = AWS_EKS_CLUSTER_RESOURCE
    # The CNI install applies only the cluster. This node group marks a finished apply.
    provisioned_addresses = (
        AWS_EKS_CLUSTER_RESOURCE,
        AWS_EKS_SYSTEM_NODE_GROUP_RESOURCE,
    )

    def check_account(self, spec: ClusterSpec, creating: bool = False) -> None:
        """The cloud commands check their own credentials."""

    def validate(self, spec: ClusterSpec) -> None:
        """Reject a spec this provider cannot apply."""
        _aws_values(spec)
        if resolve_aws_executable() is None:
            msg = "AWS CLI not found. Install it and add aws to PATH."
            raise click.ClickException(msg)

    def prepare(
        self,
        spec: ClusterSpec,
        runner: TerraformRunner,
        state_dir: Path,
        create_state_bucket: bool = False,
        prompt_create: bool = False,
        require_state_bucket: bool = True,
    ) -> tuple[ClusterSpec, Path]:
        """Validate the spec and open a Terraform work dir.

        :param require_state_bucket: When false, a missing state bucket is left alone.
        """
        self.validate(spec)
        spec = _for_caller_account(spec)
        work_dir = runner.prepare(
            spec, module_name=self.terraform_module, state_dir=state_dir
        )
        if not require_state_bucket:
            return spec, work_dir
        prompt: Callable[[str], bool] | None = click.confirm if prompt_create else None
        ensure_terraform_state_bucket(
            spec,
            state_dir=state_dir,
            create=create_state_bucket,
            prompt=prompt,
        )
        return spec, work_dir

    def open_state(
        self,
        spec: ClusterSpec,
        runner: TerraformRunner,
        state_dir: Path,
    ) -> Path | None:
        """Initialize remote Terraform state, or ``None`` when nothing was provisioned."""
        spec = _for_caller_account(spec)
        if not terraform_state_bucket_exists(spec):
            return None
        ensure_terraform_state_credentials(spec, state_dir=state_dir)
        work_dir = runner.prepare(
            spec, module_name=self.terraform_module, state_dir=state_dir
        )
        runner.initialize(work_dir, spec)
        return work_dir

    def write_backend(self, work_dir: Path, spec: ClusterSpec) -> None:
        """Write the S3 backend for Terraform state, authenticated as the state IAM user."""
        values = _aws_values(spec)
        state = spec.terraform_state
        key = state.object_key(spec.name)
        credentials = read_terraform_state_credentials(work_dir)
        if credentials is None:
            msg = (
                "Terraform state credentials are missing. Restore "
                f"{credentials_path(work_dir)}."
            )
            raise click.ClickException(msg)
        # Keys stay out of backend.tf so rotating them does not change the backend config.
        write_terraform_state_profile(work_dir, credentials)
        lines = [
            "terraform {",
            '  backend "s3" {',
            f"    bucket       = {json.dumps(state.bucket)}",
            f"    key          = {json.dumps(key)}",
            f"    region       = {json.dumps(values.region)}",
            "    use_lockfile = true",
            f"    profile      = {json.dumps(TFSTATE_BACKEND_PROFILE)}",
            (
                "    shared_credentials_files = "
                f"[{json.dumps(TFSTATE_BACKEND_CREDENTIALS_FILE)}]"
            ),
        ]
        if state.endpoint:
            endpoint = state.s3_endpoint(spec.arena.storage.endpoint)
            lines.extend(
                [
                    f"    endpoints                   = {{ s3 = {json.dumps(endpoint)} }}",
                    "    skip_credentials_validation = true",
                    "    skip_region_validation      = true",
                    "    skip_requesting_account_id  = true",
                    "    skip_metadata_api_check     = true",
                ]
            )
        lines.extend(["  }", "}", ""])
        (work_dir / "backend.tf").write_text("\n".join(lines), encoding="utf-8")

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
            "region",
            "cluster_endpoint",
            "storage_access_key_id",
            "storage_secret_access_key",
        )
        missing = [name for name in required if not values.get(name)]
        if missing or "worker_node_group_ids" not in values:
            listed = missing or ["worker_node_group_ids"]
            msg = f"Terraform outputs missing required values: {', '.join(listed)}."
            raise click.ClickException(msg)
        worker_ids = worker_node_group_ids(values.get("worker_node_group_ids"))
        kubeconfig_path = absolute_path(output_dir) / "kubeconfig"
        kubeconfig_path.parent.mkdir(parents=True, exist_ok=True)
        cluster_name = values["cluster_name"]
        region = values["region"]
        if not isinstance(cluster_name, str) or not isinstance(region, str):
            msg = "Terraform outputs cluster_name and region must be strings."
            raise click.ClickException(msg)
        if resolve_aws_executable() is None:
            msg = "AWS CLI not found. Install it and add aws to PATH."
            raise click.ClickException(msg)
        write_eks_kubeconfig(cluster_name, region, kubeconfig_path, run)
        return ClusterOutputs(
            cluster_name=cluster_name,
            context=str(values["context"]),
            kubeconfig_path=kubeconfig_path,
            storage_access_key_id=str(values["storage_access_key_id"]),
            storage_secret_access_key=str(values["storage_secret_access_key"]),
            worker_node_group_ids=worker_ids,
            storage_class_name=_optional_string(values.get("storage_class_name")),
            storage_endpoint=_optional_string(values.get("storage_endpoint")),
            storage_bucket=_optional_string(values.get("storage_bucket")),
            efs_file_system_id=_optional_string(values.get("efs_file_system_id")),
            vpc_id=_optional_string(values.get("vpc_id")),
            cluster_endpoint=str(values["cluster_endpoint"]),
            job_network=values.get("job_network"),
        )

    def install_cni(self, query: InstallCni) -> None:
        """Install Cilium before node groups so nodes can become Ready."""
        spec = query.spec
        work_dir = query.work_dir
        runner = query.runner
        principal = caller_eks_principal(run=runner.run)
        runner.apply_targets(work_dir, (AWS_EKS_CLUSTER_RESOURCE,))
        endpoint = runner.terraform_output(work_dir, "cluster_endpoint")
        if not isinstance(endpoint, str) or not endpoint:
            msg = "Terraform did not return the EKS API endpoint."
            raise click.ClickException(msg)
        values = _aws_values(spec)
        kubeconfig_path = work_dir / "kubeconfig"
        write_eks_kubeconfig(spec.name, values.region, kubeconfig_path, runner.run)
        ensure_caller_cluster_admin(
            cluster_name=spec.name,
            region=values.region,
            kubeconfig_path=kubeconfig_path,
            principal_arn=principal,
        )
        ensure_cilium(
            kubeconfig_path=kubeconfig_path,
            api_server_host=api_server_host(endpoint),
            routed_cidr=native_routing_cidr(values),
            wait=False,
        )

    def has_old_access(self, _query: HandOver) -> bool:
        """No AWS module release moves access."""
        return False

    def hand_over(self, query: HandOver) -> bool:
        """No AWS module release moves access."""
        return False

    def cni_behind(self, cilium: Mapping[str, Any] | None) -> bool:
        """Cilium agents older than the pinned release, or a restart run that stopped part way."""
        return cilium_behind(cilium)

    def upgrade_cni(
        self, spec: ClusterSpec, work_dir: Path, confirm: Callable[[str], None]
    ) -> None:
        """Upgrade Cilium to the pinned release, restarting agents one node at a time.

        It uses the caller's AWS identity and gives it cluster admin, as
        ``install_cni`` does.
        """
        self.validate(spec)
        values = _aws_values(_for_caller_account(spec))
        kubeconfig_path = work_dir / "kubeconfig"
        write_eks_kubeconfig(spec.name, values.region, kubeconfig_path)
        ensure_caller_cluster_admin(
            cluster_name=spec.name,
            region=values.region,
            kubeconfig_path=kubeconfig_path,
        )
        upgrade_cilium(
            kubeconfig_path=kubeconfig_path,
            api_server_host=api_server_host(kubeconfig_server(kubeconfig_path)),
            routed_cidr=native_routing_cidr(values),
            confirm=confirm,
        )

    def post_apply(self, spec: ClusterSpec, outputs: ClusterOutputs) -> ClusterOutputs:
        """Install Cilium, the default StorageClass, storage, the device plugin, and Gateway API."""
        values = _aws_values(spec)
        endpoint = outputs.cluster_endpoint
        if not endpoint:
            msg = "Terraform did not return the EKS API endpoint."
            raise click.ClickException(msg)
        ensure_cilium(
            kubeconfig_path=outputs.kubeconfig_path,
            api_server_host=api_server_host(endpoint),
            routed_cidr=native_routing_cidr(values),
        )
        ensure_default_storage_class(outputs.kubeconfig_path)
        arena = spec.arena
        inference = arena.inference
        inference_domain = normalize_inference_domain(inference.domain)
        hostname_template = resolve_inference_hostname_template(
            inference.hostname_template,
        )
        tls_secret_name = inference.tls_secret_name
        outputs = replace(
            outputs,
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
        if any(worker.num_gpus > 0 for worker in values.workers):
            ensure_nvidia_device_plugin(kubeconfig_path=outputs.kubeconfig_path)
            ensure_gpu_startup_taint(kubeconfig_path=outputs.kubeconfig_path)
        if values.workers:
            ensure_cluster_autoscaler(
                kubeconfig_path=outputs.kubeconfig_path,
                cluster_name=outputs.cluster_name,
                region=values.region,
            )
        if values.shared_filesystem.provision:
            file_system_id = outputs.efs_file_system_id
            if not file_system_id:
                msg = "Terraform did not return the EFS file system id."
                raise click.ClickException(msg)
            ensure_efs_storage_class(
                kubeconfig_path=outputs.kubeconfig_path,
                file_system_id=file_system_id,
            )
        if spec.values.customer_job_vms:
            prepare_job_vms(outputs, values.region)
        parent_refs = self.ensure_gateway(
            EnsureGateway(
                spec,
                outputs.kubeconfig_path,
                {"vpc_id": outputs.vpc_id},
            )
        )
        # Helm and the Gateway API config only mark agents out of date.
        replace_outdated_agents(outputs.kubeconfig_path)
        if parent_refs is None:
            return outputs
        return replace(outputs, gateway_api_parent_refs=parent_refs)

    def finish_create(self, _spec: ClusterSpec, _outputs: ClusterOutputs) -> None:
        """AWS has nothing to check."""

    def ensure_gateway(self, query: EnsureGateway) -> list[dict[str, str]] | None:
        """Create the Cilium Gateway when the spec enables it."""
        spec = query.spec
        kubeconfig_path = query.kubeconfig_path
        terraform_outputs = query.terraform_outputs
        arena = spec.arena
        if not arena.gateway.enable:
            return None
        vpc_id = terraform_outputs.get("vpc_id")
        if not isinstance(vpc_id, str) or not vpc_id:
            msg = "Terraform did not return the VPC ID."
            raise click.ClickException(msg)
        values = _aws_values(spec)
        # Pinned kubeconfig is deleted with its directory. The webhook CA stays beside the durable one.
        cert_root = query.durable_kubeconfig or kubeconfig_path
        return configure_eks_gateway(
            kubeconfig_path=kubeconfig_path,
            gateway_name=arena.gateway.name,
            domain=normalize_inference_domain(arena.inference.domain),
            cluster_name=spec.name,
            region=values.region,
            vpc_id=vpc_id,
            tls_secret_name=arena.inference.tls_secret_name
            or DEFAULT_INFERENCE_TLS_SECRET_NAME,
            webhook_cert_dir=cert_root.parent / WEBHOOK_CERT_DIRECTORY,
        )

    def import_ids(self, query: AdoptResources) -> dict[str, str]:
        """Return existing resources Terraform should adopt.

        They are a CoreDNS add-on made outside it, and routes a module before
        2.2.1 declared inside its route tables.
        """
        spec = query.spec
        return {
            **coredns_import_ids(
                cluster_name=spec.name, region=_aws_values(spec).region
            ),
            **route_import_ids(query.runner.state_attributes(query.work_dir)),
        }

    def created_projects(self, query: CreatedProjectsQuery) -> tuple[bool, bool]:
        """Return whether compute and storage projects were omitted from the spec."""
        _aws_values(query.spec)
        return (False, False)

    def destroy_warning(self, spec: ClusterSpec) -> str:
        """Return any extra warning for the destroy prompt."""
        return ""

    def check_missing_state(self, spec: ClusterSpec) -> None:
        """Refuse to leave paid job resources behind without Terraform state."""
        if spec.values.customer_job_vms:
            prefixes = (spec.name_prefix(), legacy_name_prefix(spec.name))
            job_regions = _aws_values(spec).regions
            with job_inventory_access(
                "ec2:DescribeNatGateways and ec2:DescribeAddresses"
            ):
                found = run_with_region_progress(
                    "Checking for remaining job network resources",
                    job_regions,
                    lambda region: has_job_egress(prefixes, region),
                )
            regions = [
                region
                for region, has_egress in zip(job_regions, found, strict=True)
                if has_egress
            ]
            refuse_paid_leftovers("Job NAT gateways or Elastic IPs", regions)

    def refuse_while_job_vms(self, spec: ClusterSpec) -> None:
        """Refuse while the provisioner's job VMs or reservations remain in a job region."""
        if not spec.values.customer_job_vms:
            return
        prefixes = (spec.name_prefix(), legacy_name_prefix(spec.name))

        def check_region(region: str) -> None:
            with job_inventory_access(
                "ec2:DescribeInstances and ec2:DescribeCapacityReservations"
            ):
                machines = job_machines(prefixes, region)
            refuse_destroy_while_job_vms(machines, region)

        run_with_region_progress(
            "Checking for active job VMs", _aws_values(spec).regions, check_region
        )

    def before_destroy(self, query: BeforeDestroy) -> None:
        """Refuse while job VMs remain, then delete what would block or outlive destroy.

        That is the provisioner's NAT gateways, addresses and job groups in
        each job region, then the Gateway, the jobs NLB and the volumes.
        """
        spec = query.spec
        work_dir = query.work_dir
        runner = query.runner
        job_vms = spec.values.customer_job_vms
        if not spec.arena.gateway.enable and not job_vms:
            return
        values = _aws_values(spec)
        if job_vms:
            self.refuse_while_job_vms(spec)
            prefixes = (spec.name_prefix(), legacy_name_prefix(spec.name))
            run_with_region_progress(
                "Cleaning up job network resources",
                values.regions,
                lambda region: delete_job_leftovers(prefixes, region),
                concurrent=True,
            )
        if AWS_EKS_CLUSTER_RESOURCE not in runner.state_list(work_dir):
            return
        if not eks_cluster_is_active(spec.name, values.region, run=runner.run):
            return
        kubeconfig_path = work_dir / "kubeconfig"
        write_eks_kubeconfig(spec.name, values.region, kubeconfig_path, runner.run)
        if spec.arena.gateway.enable:
            delete_eks_gateway(
                kubeconfig_path=kubeconfig_path,
                gateway_name=spec.arena.gateway.name,
            )
        if job_vms:
            delete_load_balancer_service(kubeconfig_path, AGENT_RELEASE)
        release_volumes(
            kubeconfig_path,
            EBS_CSI_DRIVER,
            "Check EC2 for leftover EBS volumes and delete any you don't need.",
            runner.run,
            release_deadline(),
        )

    def destroy_exclusions(self, query: DestroyExclusions) -> tuple[str, ...]:
        """Return Terraform addresses removed separately from the infrastructure."""
        spec = query.spec
        delete_storage = query.delete_storage
        _aws_values(spec)
        deferred = caller_iam_resources(delete_storage)
        if delete_storage:
            return deferred
        return (*AWS_OBJECT_STORAGE_RESOURCES, *deferred)

    def destroy_deferred(self, query: DestroyDeferred) -> None:
        """Destroy cluster IAM after the infrastructure."""
        spec = query.spec
        work_dir = query.work_dir
        runner = query.runner
        delete_storage = query.delete_storage
        _aws_values(spec)
        click.echo("Deleting cluster IAM resources using the calling AWS identity.")
        storage_user = f"{spec.name}-storage"
        # IAM refuses to delete a user that still has keys Terraform does not track.
        if delete_storage and iam_user_exists(storage_user, run=subprocess.run):
            delete_access_keys(storage_user, run=subprocess.run)
        runner.destroy(work_dir, only=caller_iam_resources(delete_storage))

    def gpu_quota_regions(self, spec: ClusterSpec) -> list[str]:
        """Return the regions Arena offers where the account has GPU quota."""
        _for_caller_account(spec)
        offered = [region.name for region in CLUSTER_DEFAULTS.providers["aws"].regions]
        return regions_with_gpu_quota(offered)

    def remote_state_available(self, spec: ClusterSpec) -> bool:
        """Return whether this cluster's Terraform state bucket still exists."""
        return terraform_state_bucket_exists(
            _for_caller_account(spec, cluster_teardown=True)
        )

    def data_bucket_exists(self, spec: ClusterSpec) -> bool:
        """Return whether this cluster's data bucket still exists."""
        return bucket_exists(
            _for_caller_account(spec), spec.arena.storage.bucket, "data"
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
        """With the storage, delete this cluster's state IAM, then its state bucket."""
        _aws_values(spec)
        if not delete_storage:
            return False
        delete_tfstate_user(spec)
        delete_terraform_state_bucket(spec)
        path = credentials_path(state_dir)
        if path.is_file():
            path.unlink()
        return not state_missing or not self.data_bucket_exists(spec)


AWS = AwsProvider()
