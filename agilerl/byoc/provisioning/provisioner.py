# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""Cluster lifecycle orchestration across cloud providers."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import click

from agilerl.byoc.provisioning.module_catalog import save_module
from agilerl.byoc.provisioning.providers import get_provider
from agilerl.byoc.provisioning.providers.base import (
    AdoptResources,
    BeforeDestroy,
    CloudProvider,
    CreatedProjectsQuery,
    DestroyDeferred,
    DestroyExclusions,
    InstallCni,
)
from agilerl.byoc.provisioning.spec import ClusterSpec
from agilerl.byoc.provisioning.terraform import (
    PLAN_FILE,
    ClusterOutputs,
    TerraformRunner,
    absolute_path,
    local_terraform_state_has_resources,
    terraform_address_matches,
)

POST_APPLY_COMPLETE = "post-apply-complete"


def post_apply_marker(state_dir: Path) -> Path:
    """Return the file written after cluster setup finishes."""
    return absolute_path(state_dir).parent / POST_APPLY_COMPLETE


def mark_post_apply_complete(state_dir: Path) -> None:
    """Record that cluster setup finished."""
    post_apply_marker(state_dir).write_text("ok\n", encoding="utf-8")


def _finish_without_remote_state(
    provider: CloudProvider, spec: ClusterSpec, state_dir: Path
) -> None:
    """Finish destroying the storage once the state bucket is gone and local state is empty."""
    created_compute, created_storage = provider.created_projects(
        CreatedProjectsQuery(spec, state_missing=True)
    )
    provider.finish_destroy(
        spec,
        delete_compute_project=created_compute,
        delete_storage_project=created_storage,
        delete_storage=True,
        state_dir=state_dir,
    )


def echo_imports_to_forget(
    work_dir: Path, candidates: set[str], pinned: str, reason: str
) -> None:
    """Say which imported resources Terraform still has to forget, and how."""
    click.echo(
        f"Terraform couldn't forget the resources this run imported ({reason}). "
        f"Before running module {pinned} again, run `terraform state rm` in "
        f"{work_dir} for any of these it lists: {', '.join(sorted(candidates))}. "
        "If Terraform says the state is locked, run "
        "`terraform force-unlock <lock id>` there first.",
        err=True,
    )


class ClusterProvisioner:
    """Provision cloud Kubernetes clusters with Terraform."""

    def __init__(self, runner: TerraformRunner | None = None) -> None:
        self.runner = runner or TerraformRunner()

    def cluster_exists(self, spec: ClusterSpec, state_dir: Path) -> bool:
        """Return whether Terraform state records a finished cluster."""
        provider = get_provider(spec.provider)
        work_dir = provider.open_state(spec, runner=self.runner, state_dir=state_dir)
        if work_dir is None:
            return False
        addresses = self.runner.state_list(work_dir)
        return all(
            any(
                terraform_address_matches(address, (required,)) for address in addresses
            )
            for required in provider.provisioned_addresses
        )

    def write_kubeconfig(
        self, spec: ClusterSpec, state_dir: Path, output_dir: Path
    ) -> Path:
        """Write the kubeconfig for a cluster already recorded in Terraform state."""
        provider = get_provider(spec.provider)
        work_dir = provider.open_state(spec, runner=self.runner, state_dir=state_dir)
        if work_dir is None:
            msg = f"Terraform state for {spec.name!r} is not available."
            raise click.ClickException(msg)
        values = self.runner.terraform_outputs(work_dir)
        return provider.cluster_outputs(
            values, output_dir=output_dir, run=self.runner.run
        ).kubeconfig_path

    def plan(
        self, spec: ClusterSpec, state_dir: Path, create_state_bucket: bool = False
    ) -> None:
        """Initialize and plan a cluster without changing infrastructure."""
        spec, work_dir = self._prepare(
            spec, state_dir, create_state_bucket=create_state_bucket, prompt_create=True
        )
        self._init_state(spec, work_dir)
        self.runner.plan(work_dir)

    def provision(
        self,
        spec: ClusterSpec,
        state_dir: Path,
        output_dir: Path,
        create_state_bucket: bool = False,
        stop_on_delete: bool = False,
    ) -> ClusterOutputs:
        """Apply a cluster plan and retrieve its kubeconfig.

        :param stop_on_delete: The run moves the cluster off its pinned module
            release. Stop before applying a plan that deletes or replaces a
            resource, and put the pinned module back.
        """
        # Resolve while getcwd() still works. Terraform can outlive the process directory.
        output_dir = absolute_path(output_dir)
        state_dir = absolute_path(state_dir)
        provider = get_provider(spec.provider)
        if stop_on_delete:
            spec, work_dir = self._checked_upgrade(
                spec, state_dir, provider, create_state_bucket
            )
        else:
            spec, work_dir = self._prepare(
                spec,
                state_dir,
                create_state_bucket=create_state_bucket,
                prompt_create=True,
            )
            self._init_state(spec, work_dir)
            provider.install_cni(InstallCni(spec, work_dir, self.runner))
            self.runner.plan(work_dir)
        self.runner.apply(work_dir)
        values = self.runner.terraform_outputs(work_dir)
        outputs = provider.cluster_outputs(
            values, output_dir=output_dir, run=self.runner.run
        )
        outputs = provider.post_apply(spec, outputs)
        mark_post_apply_complete(state_dir)
        return outputs

    def status(
        self,
        spec: ClusterSpec,
        state_dir: Path,
    ) -> dict[str, object]:
        """Return raw Terraform outputs for the configured cluster."""
        spec, work_dir = self._prepare(spec, state_dir)
        self.runner.initialize(work_dir, spec)
        return self.runner.terraform_outputs(work_dir)

    def destroy(
        self,
        spec: ClusterSpec,
        state_dir: Path,
        delete_storage: bool = False,
        before_teardown: Callable[[], None] = lambda: None,
    ) -> bool:
        """Destroy the cluster. Keep its storage unless asked to delete it.

        The storage is the data bucket, its IAM and the Terraform state
        bucket, with a storage project this cluster created.

        :param before_teardown: Runs once the provider shows no job VMs left,
            before the provider or Terraform deletes anything.
        :return: Whether Terraform state was found, so the cluster was destroyed now.
        """
        provider = get_provider(spec.provider)
        local_state = absolute_path(state_dir) / "terraform.tfstate"
        has_local_state = local_state.is_file() and local_terraform_state_has_resources(
            local_state
        )
        remote_state_missing = not provider.remote_state_available(spec)
        # The state bucket goes last: without it or local state, Terraform has nothing left.
        if remote_state_missing and not has_local_state:
            if delete_storage:
                _finish_without_remote_state(provider, spec, state_dir)
            return False
        spec, work_dir = self._prepare(
            spec, state_dir, require_state_bucket=not remote_state_missing
        )
        if remote_state_missing:
            # Terraform state is the local file. The remote bucket is gone.
            self.runner.initialize_without_backend(work_dir)
        else:
            self.runner.initialize(work_dir, spec)
        created_compute, created_storage = provider.created_projects(
            CreatedProjectsQuery(spec, self.runner.state_list(work_dir))
        )
        provider.refuse_while_job_vms(spec)
        before_teardown()
        provider.before_destroy(BeforeDestroy(spec, work_dir, self.runner))
        self.runner.destroy(
            work_dir,
            exclude=provider.destroy_exclusions(
                DestroyExclusions(spec, delete_storage=delete_storage)
            ),
        )
        provider.destroy_deferred(
            DestroyDeferred(spec, work_dir, self.runner, delete_storage)
        )
        provider.finish_destroy(
            spec,
            delete_compute_project=created_compute,
            delete_storage_project=delete_storage and created_storage,
            delete_storage=delete_storage,
            state_dir=state_dir,
        )
        return True

    def _prepare(
        self,
        spec: ClusterSpec,
        state_dir: Path,
        create_state_bucket: bool = False,
        prompt_create: bool = False,
        require_state_bucket: bool = True,
    ) -> tuple[ClusterSpec, Path]:
        return get_provider(spec.provider).prepare(
            spec,
            runner=self.runner,
            state_dir=state_dir,
            create_state_bucket=create_state_bucket,
            prompt_create=prompt_create,
            require_state_bucket=require_state_bucket,
        )

    def _checked_upgrade(
        self,
        spec: ClusterSpec,
        state_dir: Path,
        provider: CloudProvider,
        create_state_bucket: bool,
    ) -> tuple[ClusterSpec, Path]:
        """Install the new module release and plan it, refusing a plan that deletes or replaces.

        Until both plans pass, any failure, a refusal or an interrupt puts the
        pinned module back and makes Terraform forget what this run imported,
        so state matches the pinned release and the next run is checked again.

        :return: The spec and the Terraform work directory, with a checked plan.
        """
        saved = save_module(state_dir)
        work_dir = state_dir
        held: set[str] | None = None
        adoptable: dict[str, str] = {}
        try:
            spec, work_dir = self._prepare(
                spec,
                state_dir,
                create_state_bucket=create_state_bucket,
                prompt_create=True,
            )
            self.runner.initialize(work_dir, spec)
            held = set(self.runner.state_list(work_dir))
            adoptable = provider.import_ids(AdoptResources(spec, work_dir, self.runner))
            self.runner.adopt_resources(work_dir, adoptable)
            # On AWS install_cni applies part of the module, so check the plan first.
            self.runner.plan(work_dir)
            self._refuse_deletions(work_dir, saved.pin.version)
            provider.install_cni(InstallCni(spec, work_dir, self.runner))
            self.runner.plan(work_dir)
            self._refuse_deletions(work_dir, saved.pin.version)
        except BaseException:
            saved.restore()
            if held is not None:
                self._forget_imports(
                    work_dir, adoptable.keys() - held, saved.pin.version
                )
            raise
        return spec, work_dir

    def _forget_imports(
        self, work_dir: Path, candidates: set[str], pinned: str
    ) -> None:
        """Make Terraform forget the *candidates* this run imported.

        If Terraform fails or is interrupted here, say what to forget. A
        failure leaves the run's own error to explain why it stopped; an
        interrupt goes on.
        """
        try:
            imported = candidates & set(self.runner.state_list(work_dir))
            for address in sorted(imported):
                self.runner.state_rm(work_dir, address)
        except click.ClickException as exc:
            echo_imports_to_forget(work_dir, candidates, pinned, exc.message)
        except KeyboardInterrupt:
            echo_imports_to_forget(work_dir, candidates, pinned, "interrupted")
            raise

    def _refuse_deletions(self, work_dir: Path, pinned: str) -> None:
        """Stop when the saved plan deletes or replaces a resource."""
        deletions = self.runner.planned_deletions(work_dir)
        if not deletions:
            return
        listed = "\n".join(
            f"  {address} ({change})" for address, change in deletions.items()
        )
        msg = (
            f"Upgrading the cluster module from {pinned} to "
            f"{self.runner.module_version} deletes or replaces these resources, "
            f"so it stopped before applying them:\n{listed}\n"
            f"The cluster keeps module {pinned}. The plan is in "
            f"{work_dir / PLAN_FILE}. To apply it anyway, run again with "
            f"--module-version {self.runner.module_version}."
        )
        raise click.ClickException(msg)

    def _init_state(self, spec: ClusterSpec, work_dir: Path) -> None:
        self.runner.initialize(work_dir, spec)
        self.runner.adopt_resources(
            work_dir,
            get_provider(spec.provider).import_ids(
                AdoptResources(spec, work_dir, self.runner)
            ),
        )
