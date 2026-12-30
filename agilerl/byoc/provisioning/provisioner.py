# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""Cluster lifecycle orchestration across cloud providers."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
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
    HandOver,
    InstallCni,
)
from agilerl.byoc.provisioning.spec import ClusterSpec
from agilerl.byoc.provisioning.terraform import (
    PLAN_FILE,
    UNSAVED_STATE,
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


def live_work_unknown() -> bool:
    """Stop: the caller of ``provision`` gave no way to ask Arena about live work."""
    msg = (
        "Cannot determine whether workloads are active on the cluster; "
        "leaving cluster access unchanged."
    )
    raise click.ClickException(msg)


@dataclass(frozen=True)
class DestroyResult:
    """What the destroy found and whether storage cleanup finished."""

    found_state: bool
    storage_deleted: bool


def echo_imports_to_forget(
    work_dir: Path, candidates: set[str], pinned: str, reason: str
) -> None:
    """Say which imported resources Terraform still has to forget, and how."""
    click.echo(
        f"Failed to remove newly imported resources from Terraform state ({reason}). "
        f"Before rerunning module {pinned}, run `terraform state rm` in {work_dir} "
        "for any of the following addresses present in state: "
        f"{', '.join(sorted(candidates))}. If the state is locked, run "
        "`terraform force-unlock <lock id>` in that directory first.",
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
            values, output_dir=output_dir, run=self.runner.run, spec=spec
        ).kubeconfig_path

    def plan(
        self, spec: ClusterSpec, state_dir: Path, create_state_bucket: bool = False
    ) -> None:
        """Initialize and plan a cluster without changing infrastructure."""
        spec, work_dir = self._prepare(
            get_provider(spec.provider),
            spec,
            state_dir,
            create_state_bucket=create_state_bucket,
            prompt_create=True,
        )
        self._init_state(spec, work_dir)
        self.runner.plan(work_dir)
        self._check_aks_plan(spec, work_dir)

    def _check_aks_plan(self, spec: ClusterSpec, work_dir: Path) -> None:
        """Protect AKS nodes even when a fresh directory has no module pin."""
        if spec.azure is not None:
            address = get_provider(spec.provider).cluster_address
            if address in self.runner.planned_deletions(work_dir):
                msg = f"Refusing to replace the system nodes of {address}. Check the saved plan and pool zones."
                raise click.ClickException(msg)

    def provision(
        self,
        spec: ClusterSpec,
        state_dir: Path,
        output_dir: Path,
        create_state_bucket: bool = False,
        stop_on_delete: bool = False,
        work_is_live: Callable[[], bool] = live_work_unknown,
        apply_any_plan: bool = False,
    ) -> ClusterOutputs:
        """Apply a cluster plan and retrieve its kubeconfig.

        :param stop_on_delete: The run moves the cluster off its pinned module
            release. Stop before applying a plan that deletes or replaces a
            resource the provider doesn't expect it to, and put the pinned
            module back.
        :param work_is_live: Asks Arena whether work is live on the cluster. It
            runs only when the provider has access to move.
        :param apply_any_plan: The person named the module release after
            reviewing the plan, so skip automatic replacement checks.
        """
        # Resolve while getcwd() still works. Terraform can outlive the process directory.
        output_dir = absolute_path(output_dir)
        state_dir = absolute_path(state_dir)
        provider = get_provider(spec.provider)
        if stop_on_delete:
            spec, work_dir, new_key = self._checked_upgrade(
                spec, state_dir, provider, create_state_bucket, work_is_live
            )
        else:
            spec, work_dir = self._prepare(
                provider,
                spec,
                state_dir,
                create_state_bucket=create_state_bucket,
                prompt_create=True,
            )
            self._init_state(spec, work_dir)
            access = HandOver(spec, work_dir, self.runner, work_is_live)
            # An upgrade too, though no older pin here says so.
            check_plans = not apply_any_plan and provider.has_old_access(access)
            if check_plans:
                self.runner.plan(work_dir)
                self._refuse_deletions(provider, work_dir, None)
            provider.install_cni(InstallCni(spec, work_dir, self.runner))
            new_key = provider.hand_over(access)
            self.runner.plan(work_dir)
            if check_plans:
                self._refuse_deletions(provider, work_dir, None)
            elif not apply_any_plan:
                self._check_aks_plan(spec, work_dir)
        self.runner.apply(work_dir)
        values = self.runner.terraform_outputs(work_dir)
        outputs = provider.cluster_outputs(
            values, output_dir=output_dir, run=self.runner.run, spec=spec
        )
        outputs = provider.post_apply(
            spec, replace(outputs, new_provisioner_key=new_key)
        )
        mark_post_apply_complete(state_dir)
        return outputs

    def status(
        self,
        spec: ClusterSpec,
        state_dir: Path,
    ) -> dict[str, object]:
        """Return raw Terraform outputs for the configured cluster."""
        spec, work_dir = self._prepare(get_provider(spec.provider), spec, state_dir)
        self.runner.initialize(work_dir, spec)
        return self.runner.terraform_outputs(work_dir)

    def destroy(
        self,
        spec: ClusterSpec,
        state_dir: Path,
        before_teardown: Callable[[], None],
        delete_storage: bool = False,
        delete_items: Callable[[], None] = lambda: None,
    ) -> DestroyResult:
        """Destroy the cluster. Keep its storage unless asked to delete it.

        :param before_teardown: Disable the cluster in Arena or raise on live work.
        :param delete_items: Delete confirmed Arena items after the final job check.
        :return: Whether Terraform had state and storage cleanup finished.
        """
        provider = get_provider(spec.provider)
        provider.refuse_while_job_vms(spec)
        local_state = absolute_path(state_dir) / "terraform.tfstate"
        has_local_state = local_state.is_file() and local_terraform_state_has_resources(
            local_state
        )
        remote_state_missing = not provider.remote_state_available(spec)
        work_dir = None
        if has_local_state or not remote_state_missing:
            spec, work_dir = self._prepare(
                provider, spec, state_dir, require_state_bucket=not remote_state_missing
            )
            if remote_state_missing:
                self.runner.initialize_without_backend(work_dir)
            else:
                self.runner.initialize(work_dir, spec)
        elif (local_state.parent / UNSAVED_STATE).is_file():
            msg = (
                f"Arena found {local_state.parent / UNSAVED_STATE} but no saved "
                "Terraform state. Keep the file and contact support before deleting the cluster."
            )
            raise click.ClickException(msg)

        before_teardown()
        provider.refuse_while_job_vms(spec)
        if work_dir is None:
            provider.check_missing_state(spec)
            if not delete_storage:
                return DestroyResult(found_state=False, storage_deleted=False)
            projects = CreatedProjectsQuery(spec, state_missing=True)
        else:
            projects = CreatedProjectsQuery(spec, self.runner.state_list(work_dir))
        created_compute, created_storage = provider.created_projects(projects)
        if delete_storage:
            delete_items()
        if work_dir is not None:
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
        deleted = provider.finish_destroy(
            spec,
            delete_compute_project=created_compute,
            delete_storage_project=delete_storage and created_storage,
            delete_storage=delete_storage,
            state_dir=state_dir,
            state_missing=remote_state_missing,
        )
        return DestroyResult(found_state=work_dir is not None, storage_deleted=deleted)

    def _prepare(
        self,
        provider: CloudProvider,
        spec: ClusterSpec,
        state_dir: Path,
        create_state_bucket: bool = False,
        prompt_create: bool = False,
        require_state_bucket: bool = True,
    ) -> tuple[ClusterSpec, Path]:
        return provider.prepare(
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
        work_is_live: Callable[[], bool],
    ) -> tuple[ClusterSpec, Path, bool]:
        """Install the new module release and plan it, refusing a plan that deletes or replaces.

        Until both plans pass, any failure, a refusal or an interrupt puts the
        pinned module back and makes Terraform forget what this run imported,
        so state matches the pinned release and the next run is checked again.

        :return: The spec, the Terraform work directory, with a checked plan,
            and whether ``hand_over`` made the provisioner a new key.
        """
        saved = save_module(state_dir)
        work_dir = state_dir
        held: set[str] | None = None
        adoptable: dict[str, str] = {}
        try:
            spec, work_dir = self._prepare(
                provider,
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
            self._refuse_deletions(provider, work_dir, saved.pin.version)
            provider.install_cni(InstallCni(spec, work_dir, self.runner))
            new_key = provider.hand_over(
                HandOver(spec, work_dir, self.runner, work_is_live)
            )
            self.runner.plan(work_dir)
            self._refuse_deletions(provider, work_dir, saved.pin.version)
        except BaseException:
            saved.restore()
            if held is not None:
                self._forget_imports(
                    work_dir, adoptable.keys() - held, saved.pin.version
                )
            raise
        return spec, work_dir, new_key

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

    def _refuse_deletions(
        self, provider: CloudProvider, work_dir: Path, pinned: str | None
    ) -> None:
        """Stop when the saved plan takes away a resource *provider* doesn't expect it to.

        :param pinned: The older release the cluster keeps, or ``None`` when no
            local pin names one.
        """
        deletions = {
            address: change
            for address, change in self.runner.planned_deletions(work_dir).items()
            if change == "replaced" or address not in provider.expected_deletions
        }
        if not deletions:
            return
        listed = "\n".join(
            f"  {address} ({change})" for address, change in deletions.items()
        )
        moved_from = "" if pinned is None else f" from {pinned}"
        keeps = (
            "" if pinned is None else f"The cluster remains pinned to module {pinned}. "
        )
        msg = (
            f"Upgrading the cluster module{moved_from} to "
            f"{self.runner.module_version} would delete or replace the following "
            f"resources; aborting before apply:\n{listed}\n"
            f"{keeps}Saved plan: {work_dir / PLAN_FILE}. Review the plan and rerun "
            f"with --module-version {self.runner.module_version} to apply it."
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
