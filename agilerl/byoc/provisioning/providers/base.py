# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""Cloud provider hooks used by cluster provisioning and ``arena cluster``."""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, TypeVar

import click

if TYPE_CHECKING:
    # Imported only for annotations. Loading these from the spec module would
    # cycle through this package.
    from agilerl.byoc.provisioning.spec import ClusterSpec
    from agilerl.byoc.provisioning.terraform import (
        ClusterOutputs,
        TerraformRunner,
    )

Item = TypeVar("Item")
Answer = TypeVar("Answer")
# The most cloud CLI processes a quota precheck runs at once.
QUOTA_QUERY_WORKERS = 12


class ProvisionerNotRunningError(click.ClickException):
    """The provisioner's Deployment isn't running, so its operator needs reinstalling."""


def owns_job_machine(
    name: str, owner: str | None, name_prefixes: tuple[str, ...]
) -> bool:
    """Return whether this cluster's provisioner made a job VM or reservation.

    Every cloud's rule: the provisioner's owner label or tag decides, so a
    resource another cluster made under a name that happens to start like
    ours is left out. One with no owner label counts when its name starts
    with one of the cluster's prefixes and a hyphen, so the destroy never
    runs under a VM of the cluster's that lost its label.

    :param name: The resource's name, or ``""`` when it has none.
    :param owner: Its owner label or tag value, or ``None`` when it has none.
    :param name_prefixes: The cluster's provisioner name prefixes.
    """
    if owner is not None:
        return owner in name_prefixes
    return any(name.startswith(f"{prefix}-") for prefix in name_prefixes)


def refuse_destroy_while_job_vms(left: list[str], where: str) -> None:
    """Refuse to destroy while the provisioner's VMs or reservations remain.

    :param left: The VMs and reservations still there.
    :param where: Where they are, for the message.
    :raises click.ClickException: When ``left`` is not empty.
    """
    # Destroy deletes their network and identity, and nothing would clean them up.
    if left:
        msg = (
            f"Job VMs or reservations still exist in {where}: {', '.join(left)}. "
            "Wait for the cluster's jobs to finish or cancel them in Arena, "
            "then rerun destroy."
        )
        raise click.ClickException(msg)


@contextmanager
def job_inventory_access(permission: str) -> Iterator[None]:
    """Name the access needed to retry a failed job inventory."""
    try:
        yield
    except click.ClickException as exc:
        msg = f"{exc.message} Check access to {permission}, then rerun destroy to finish cleanup."
        raise click.ClickException(msg) from exc


def refuse_paid_leftovers(resource: str, locations: list[str]) -> None:
    """Keep the cluster record while paid job resources need Terraform state."""
    if locations:
        msg = (
            f"{resource} still incur charges in {', '.join(sorted(set(locations)))}. "
            "Restore the cluster's Terraform state from a backup and rerun destroy."
        )
        raise click.ClickException(msg)


def query_concurrently(
    query: Callable[[Item], Answer], items: list[Item]
) -> list[Answer]:
    """Return ``query(item)`` for each of *items*, in order, a few at a time.

    Each query is one or more cloud CLI calls, so they run on threads, at most
    :data:`QUOTA_QUERY_WORKERS` at once. The first failure, in *items* order,
    is raised.
    """
    with ThreadPoolExecutor(max_workers=QUOTA_QUERY_WORKERS) as pool:
        return list(pool.map(query, items))


def run_with_region_progress(
    action: str,
    items: list[Item],
    work: Callable[[Item], Answer],
    label: Callable[[Item], str] = str,
    unit: str = "region",
    units: str = "regions",
    concurrent: bool = False,
) -> list[Answer]:
    """Run *work* over *items*, printing plain progress lines for logs and terminals.

    When *concurrent* is true, runs up to :data:`QUOTA_QUERY_WORKERS` items at
    once, prints each item as it finishes, and returns results in *items* order.
    """
    total = len(items)
    if total == 0:
        return []
    scope = f"in 1 {unit}" if total == 1 else f"across {total} {units}"
    click.echo(f"{action} {scope}.")
    if not concurrent:
        results: list[Answer] = []
        for index, item in enumerate(items, start=1):
            click.echo(f"  [{index}/{total}] {label(item)}")
            results.append(work(item))
        return results
    lock = threading.Lock()
    done = 0

    def tracked(item: Item) -> Answer:
        nonlocal done
        result = work(item)
        with lock:
            done += 1
            click.echo(f"  [{done}/{total}] {label(item)}")
        return result

    return query_concurrently(tracked, items)


@dataclass(frozen=True)
class CreatedProjectsQuery:
    """Inputs for deciding whether this cluster created its cloud projects."""

    spec: ClusterSpec
    # Resource addresses from Terraform state.
    addresses: tuple[str, ...] = ()
    # The state bucket is gone, so project names stand in for those addresses.
    state_missing: bool = False


@dataclass(frozen=True)
class InstallCni:
    """Terraform work dir for installing the CNI before nodes are created."""

    spec: ClusterSpec
    work_dir: Path
    runner: TerraformRunner


@dataclass(frozen=True)
class HandOver:
    """Terraform work dir for moving access before Terraform removes the old."""

    spec: ClusterSpec
    work_dir: Path
    runner: TerraformRunner
    # Asks Arena whether work is live on the cluster.
    work_is_live: Callable[[], bool]


@dataclass(frozen=True)
class AdoptResources:
    """Terraform work dir, with state open, for finding resources to adopt."""

    spec: ClusterSpec
    work_dir: Path
    runner: TerraformRunner


@dataclass(frozen=True)
class EnsureGateway:
    """Gateway settings, the kubeconfig kubectl uses, and the durable kubeconfig."""

    spec: ClusterSpec
    kubeconfig_path: Path
    terraform_outputs: dict[str, object]
    # Files that must outlive kubeconfig_path live beside this kubeconfig.
    durable_kubeconfig: Path | None = None


@dataclass(frozen=True)
class BeforeDestroy:
    """Terraform work dir for the step before destroy."""

    spec: ClusterSpec
    work_dir: Path
    runner: TerraformRunner


@dataclass(frozen=True)
class DestroyExclusions:
    """Which Terraform addresses destroy must leave in place."""

    spec: ClusterSpec
    delete_storage: bool


@dataclass(frozen=True)
class DestroyDeferred:
    """Resources the first Terraform destroy left for a second pass."""

    spec: ClusterSpec
    work_dir: Path
    runner: TerraformRunner
    delete_storage: bool


class ManagedHost:
    """GKE and AKS manage the host network and use the customer's own account."""

    def install_cni(self, query: InstallCni) -> None:
        """The service installs its own CNI."""

    def has_old_access(self, _query: HandOver) -> bool:
        """The module does not move access."""
        return False

    def hand_over(self, query: HandOver) -> bool:
        """The module does not move access."""
        return False

    def cni_behind(self, cilium: Mapping[str, Any] | None) -> bool:
        """The service upgrades its own CNI."""
        return False

    def upgrade_cni(
        self, spec: ClusterSpec, work_dir: Path, confirm: Callable[[str], None]
    ) -> None:
        """The service upgrades its own CNI."""

    def finish_create(self, _spec: ClusterSpec, _outputs: ClusterOutputs) -> None:
        """No further setup is required."""

    def ensure_gateway(self, query: EnsureGateway) -> list[dict[str, str]] | None:
        """The agent host has no Gateway: job VMs serve through the tunnel."""
        return None

    def created_projects(self, query: CreatedProjectsQuery) -> tuple[bool, bool]:
        """Provisioning does not create projects."""
        return (False, False)


class CloudProvider(Protocol):
    """One cloud that can provision an Arena Kubernetes cluster."""

    name: str
    display_name: str
    terraform_module: str
    # The first module release that makes the cluster's edge node.
    edge_module_version: str
    # The oldest module release ``create`` runs on a customer cluster, or
    # ``None`` for any.
    minimum_module_version: str | None
    # Terraform addresses a module upgrade may delete without being asked to.
    expected_deletions: frozenset[str]
    cluster_address: str
    provisioned_addresses: tuple[str, ...]

    def check_account(self, spec: ClusterSpec, creating: bool = False) -> None:
        """Check the caller before discovery or teardown can change Arena."""

    def validate(self, spec: ClusterSpec) -> None:
        """Reject a spec this provider cannot apply."""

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

    def open_state(
        self,
        spec: ClusterSpec,
        runner: TerraformRunner,
        state_dir: Path,
    ) -> Path | None:
        """Initialize remote Terraform state, or ``None`` when nothing was provisioned."""

    def write_backend(self, work_dir: Path, spec: ClusterSpec) -> None:
        """Write the Terraform state backend file."""

    def install_cni(self, query: InstallCni) -> None:
        """Install the CNI before Terraform creates nodes."""

    def has_old_access(self, query: HandOver) -> bool:
        """Whether ``hand_over`` has access to move, by Terraform's state."""

    def hand_over(self, query: HandOver) -> bool:
        """Give the cluster the access that replaces what the next apply deletes.

        It runs after ``install_cni`` and before the last plan.

        :return: Whether it made the provisioner a new key.
        :raises click.ClickException: When the new access isn't in place, so
            Terraform deletes nothing.
        """

    def cni_behind(self, cilium: Mapping[str, Any] | None) -> bool:
        """Whether ``upgrade_cni`` has work to do, from what the operator reports.

        ``arena clusters upgrade`` asks before it needs the caller's cloud
        sign-in, so a cluster whose CNI is current upgrades its operator only.

        :param cilium: The cluster health view's ``cilium``: the agents' image
            tags and whether their pods run mixed DaemonSet revisions. ``None``
            until the operator reports it.
        """

    def upgrade_cni(
        self, spec: ClusterSpec, work_dir: Path, confirm: Callable[[str], None]
    ) -> None:
        """Bring the CNI ``install_cni`` installed up to the release this CLI pins.

        ``arena clusters upgrade`` runs it, signed in to the cluster's cloud
        account, when ``cni_behind`` says so.

        :param work_dir: An empty directory for the kubeconfig.
        :param confirm: Asks a question and stops the command on no.
        """

    def ensure_gateway(self, query: EnsureGateway) -> list[dict[str, str]] | None:
        """Create the cluster Gateway when the spec enables it."""

    def cluster_outputs(
        self,
        values: dict[str, object],
        output_dir: Path,
        run: object,
        spec: ClusterSpec | None = None,
    ) -> ClusterOutputs:
        """Turn Terraform outputs into kubeconfig and storage credentials."""

    def post_apply(self, spec: ClusterSpec, outputs: ClusterOutputs) -> ClusterOutputs:
        """Configure the cluster after Terraform apply."""

    def finish_create(self, spec: ClusterSpec, outputs: ClusterOutputs) -> None:
        """End ``create`` once the operator is connected.

        :param outputs: What ``post_apply`` returned.
        :raises click.ClickException: When the cluster can't run jobs yet.
        """

    def import_ids(self, query: AdoptResources) -> dict[str, str]:
        """Return existing resources Terraform should adopt."""

    def gpu_quota_regions(self, spec: ClusterSpec) -> list[str]:
        """Return the regions Arena offers where the account has GPU quota.

        ``arena clusters create`` adds them to the cluster's job regions, so
        Terraform makes a job network in each.
        """

    def created_projects(self, query: CreatedProjectsQuery) -> tuple[bool, bool]:
        """Return whether compute and storage projects were created by this cluster."""

    def refuse_while_job_vms(self, spec: ClusterSpec) -> None:
        """Refuse to destroy while the cluster's provisioner still has job VMs or reservations."""

    def destroy_warning(self, spec: ClusterSpec) -> str:
        """Return any extra warning for the destroy prompt."""

    def check_missing_state(self, spec: ClusterSpec) -> None:
        """Refuse to leave paid job resources behind without Terraform state."""

    def before_destroy(self, query: BeforeDestroy) -> None:
        """Delete what Terraform can't, such as the Gateway, or refuse to destroy."""

    def destroy_exclusions(self, query: DestroyExclusions) -> tuple[str, ...]:
        """Return Terraform addresses ``destroy`` must leave in place."""

    def destroy_deferred(self, query: DestroyDeferred) -> None:
        """Destroy resources left out of the first Terraform destroy."""

    def remote_state_available(self, spec: ClusterSpec) -> bool:
        """Return whether destroy can open this cluster's remote Terraform state."""

    def data_bucket_exists(self, spec: ClusterSpec) -> bool:
        """Return whether the cluster's data bucket still exists in the cloud."""

    def finish_destroy(
        self,
        spec: ClusterSpec,
        delete_compute_project: bool,
        delete_storage_project: bool,
        delete_storage: bool,
        state_dir: Path,
        state_missing: bool = False,
    ) -> bool:
        """Finish cleanup and return whether storage deletion completed.

        The state_missing flag means the remote state was absent at discovery.

        With ``delete_storage``, delete state IAM and finally the state bucket.
        """
