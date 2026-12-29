# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""Clusters Arena creates in a cloud account: create, show and destroy them.

Registering a cluster with a provider in Arena stores everything the cluster
needs. ``arena clusters create`` reads it as a cluster spec, creates the
cluster in the signed-in cloud account with Terraform, installs the cluster
operator with a fresh enrollment token, and waits for the cluster to connect.
Run again on a connected cluster, it leaves the operator alone, upgrades a
module release that makes no edge node, and installs or upgrades the edge.
Either way it ends with the provider's check of the running cluster.
The spec and the Terraform state stay on disk for ``status``. ``destroy``
reads the spec from Arena by id and the state from the cluster's state bucket.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import click
import yaml
from packaging.version import Version

from agilerl.byoc.kube_target import read_cluster_uid
from agilerl.byoc.operator import (
    REGISTRY_LOGIN_TIMEOUT_SECONDS,
    cluster_path,
    echo_storage_notice,
    install_or_upgrade_edge,
    install_with,
    operator_is_live,
    require_install_tools,
    wait_until_connected,
)
from agilerl.byoc.preflight import CheckStatus, kubernetes_version_check
from agilerl.byoc.provisioning.kubectl import kubeconfig_env
from agilerl.byoc.provisioning.module_catalog import (
    CatalogUnavailable,
    ModuleFloor,
    open_module_catalog,
    read_module_pin,
    selected_module_version,
)
from agilerl.byoc.provisioning.providers import get_provider
from agilerl.byoc.provisioning.providers.aws.access import (
    require_cluster_cleanup_access,
)
from agilerl.byoc.provisioning.providers.aws.provisioner import require_caller_account
from agilerl.byoc.provisioning.providers.azure.az import require_az_login
from agilerl.byoc.provisioning.providers.azure.provisioner import require_azure_setup
from agilerl.byoc.provisioning.providers.base import ProvisionerNotRunningError
from agilerl.byoc.provisioning.provisioner import ClusterProvisioner
from agilerl.byoc.provisioning.spec import ClusterSpec
from agilerl.byoc.provisioning.terraform import (
    ClusterOutputs,
    TerraformApplyError,
    TerraformRunner,
    absolute_path,
    bundled_module_version,
)
from agilerl.client import ArenaClient
from agilerl.exceptions import (
    ArenaAPIError,
    ArenaConflictError,
    ArenaError,
    ArenaNotFoundError,
)

# Terraform outputs ``status`` never prints.
SENSITIVE_OUTPUTS = frozenset(
    {
        # Of a Nebius cluster on a module before 1.5.0.
        "service_account_private_key",
        "storage_secret_access_key",
        "catalog_secret_access_key",
    }
)


@dataclass(frozen=True)
class StoredItems:
    """The organization's items in a cluster's data bucket, as Arena lists them."""

    count: int
    # Not deleted yet: destroy --delete-storage deletes them before the bucket.
    live: int
    # The first few, each described by Arena.
    listed: list[str]


@dataclass(frozen=True)
class ModuleSource:
    """Which Terraform module release to run, and the signed catalog it may come from."""

    version: str | None = None
    catalog_url: str | None = None
    catalog_public_key: str | None = None


def cluster_dir(name: str, output_dir: Path | None = None) -> Path:
    """Where ``create``, ``status`` and ``destroy`` keep a cluster's files.

    :param name: The cluster's cloud name.
    :param output_dir: ``--output-dir``, or ``None`` for the default.
    :return: *output_dir*, or ``./arena-cluster-NAME``, absolute.
    """
    return absolute_path(output_dir or Path(f"./arena-cluster-{name}"))


def cluster_provisioner(
    spec: ClusterSpec,
    state_dir: Path,
    modules: ModuleSource,
) -> ClusterProvisioner:
    """A provisioner that runs the selected module release.

    :param spec: The cluster spec.
    :param state_dir: The Terraform state directory.
    :param modules: The module release and catalog.
    :return: The provisioner.
    """
    return provisioner_for(
        selected_module_version(
            read_module_pin(state_dir), spec.module_version, modules.version
        ),
        modules,
    )


def provisioner_for(version: str | None, modules: ModuleSource) -> ClusterProvisioner:
    """A provisioner that runs module release *version*.

    :param version: The release, or ``None`` for the newest available.
    :param modules: The module catalog.
    :return: The provisioner.
    """
    catalog = open_module_catalog(modules.catalog_url, modules.catalog_public_key)
    return ClusterProvisioner(
        runner=TerraformRunner(module_version=version, catalog=catalog)
    )


class ProvisionedClusterApi:
    """The Arena routes for a cluster Arena creates in a cloud account."""

    def __init__(self, client: ArenaClient, cluster_id: str) -> None:
        """Bind the routes to one cluster.

        :param client: The Arena client.
        :param cluster_id: The cluster's id.
        """
        self.client = client
        self.path = cluster_path(cluster_id)

    def cluster(self) -> dict[str, Any]:
        """The cluster as Arena shows it.

        :return: Arena's cluster view.
        """
        return self.client.request("GET", self.path)

    def reported_cilium(self) -> dict[str, Any] | None:
        """What the operator last reported of the cluster's Cilium pods.

        :return: The health view's ``cilium``, or ``None`` until the operator
            reports it.
        """
        try:
            health = self.client.request("GET", f"{self.path}/health")
        except ArenaNotFoundError:
            # The operator hasn't sent a health report yet.
            return None
        return health.get("cilium")

    def work_is_live(self) -> bool:
        """Whether training runs, evaluations or deployments are live on the cluster.

        :return: Arena's answer; suspended and idle deployments don't count.
        :raises click.ClickException: When Arena's reply doesn't say.
        """
        live = self.client.request("GET", f"{self.path}/operator-upgrade").get(
            "liveWork"
        )
        if not isinstance(live, bool):
            msg = (
                "Arena did not report whether workloads are active on this cluster, "
                "so no changes were made. Upgrade the Arena CLI and rerun the command."
            )
            raise click.ClickException(msg)
        return live

    def spec(self) -> ClusterSpec:
        """The cluster spec Arena stored when the cluster was registered.

        :return: The spec.
        :raises click.ClickException: When this CLI can't read it.
        """
        return self.spec_storage_and_items()[0]

    def spec_storage_and_items(
        self,
    ) -> tuple[ClusterSpec, str | None, StoredItems]:
        """The cluster spec, why Arena still needs its bucket, and what the bucket holds.

        :return: The spec, Arena's reason to keep the bucket or ``None``, and
            the organization's items in the bucket.
        :raises click.ClickException: When this CLI can't read the spec.
        """
        view = self.client.request("GET", f"{self.path}/provision/spec")
        try:
            spec = ClusterSpec.from_dict(view["spec"])
        except ValueError as exc:
            msg = (
                "Arena returned a cluster spec that this CLI cannot parse. "
                f"Upgrade the Arena CLI and rerun the command: {exc}"
            )
            raise click.ClickException(msg) from exc
        stored = view["storedItems"]
        items = StoredItems(stored["count"], stored["live"], stored["items"])
        return spec, view.get("storageInUse"), items

    def delete_stored_items(self) -> None:
        """Delete the items in the cluster's bucket that are not deleted yet."""
        self.client.request("DELETE", f"{self.path}/stored-items")

    def record_destroyed(self, storage_deleted: bool) -> None:
        """Tell Arena the cluster's cloud resources are gone.

        Arena then shows it as ``Destroyed (storage kept)``, or ``Destroyed``
        when its bucket went too, and stops expecting its operator.

        :param storage_deleted: The data bucket went too.
        """
        shown = "Destroyed" if storage_deleted else "Destroyed (storage kept)"
        self.tell(
            "POST",
            f"{self.path}/provision/destroyed",
            {"storageDeleted": storage_deleted},
            done=f"Recorded cluster status as {shown} in Arena.",
            refused="Arena did not record cluster destruction",
        )

    def remove(self) -> None:
        """Take the cluster out of Arena once its cloud resources and storage are gone."""
        self.tell(
            "DELETE",
            self.path,
            None,
            done="Removed the cluster from Arena.",
            refused="Arena did not remove the cluster",
        )

    def tell(
        self, method: str, path: str, body: object, done: str, refused: str
    ) -> None:
        """Tell Arena what a finished destroy did, saying how it answered.

        The cloud resources are gone either way, so a refusal is printed, not
        raised, and a cluster already removed from Arena is left as it is.

        :param method: The HTTP method.
        :param path: The route.
        :param body: The JSON body, or ``None``.
        :param done: What to print when Arena accepts.
        :param refused: What to print before Arena's reason when it refuses.
        """
        try:
            self.client.request(method, path, json=body)
        except ArenaNotFoundError:
            return
        except ArenaConflictError as exc:
            click.echo(f"{refused}: {exc}")
            return
        click.echo(done)

    def install(
        self, provider: str, outputs: ClusterOutputs, kube_system_uid: str
    ) -> dict[str, Any]:
        """A fresh enrollment token and the operator install that uses it.

        :param provider: The cluster's cloud, the key its job network goes under.
        :param outputs: What provisioning made: the Gateway parent refs, and the
            job network of an AWS or GCP cluster.
        :param kube_system_uid: The new Kubernetes cluster's ``kube-system`` UID.
        :return: Arena's provision install view.
        """
        body: dict[str, object] = {
            "gatewayApiParentRefs": outputs.gateway_api_parent_refs,
            "kubeSystemUid": kube_system_uid,
        }
        if outputs.job_network is not None:
            body[provider] = outputs.job_network
        return self.client.request(
            "POST",
            f"{self.path}/provision/install",
            json=body,
            min_timeout=REGISTRY_LOGIN_TIMEOUT_SECONDS,
        )

    def add_job_regions(self, regions: list[str]) -> None:
        """Give the cluster these job regions: every one it has, and new ones last.

        :param regions: The cluster's job regions and those to add.
        """
        self.client.request(
            "PUT", f"{self.path}/provision/job-regions", json={"jobRegions": regions}
        )


def with_quota_regions(
    api: ProvisionedClusterApi, spec: ClusterSpec, cluster: dict[str, Any]
) -> ClusterSpec:
    """The cluster's spec once every region where the account has GPU quota is a job region.

    Terraform then makes a job network in each. A cluster whose operator is
    connected takes no new regions, since its provisioner reads them only at
    install, so this names them instead.

    :param api: The cluster's routes.
    :param spec: The cluster spec Arena stored.
    :param cluster: Arena's cluster view.
    :return: The spec to provision.
    """
    if spec.provider not in ("aws", "gcp"):
        return spec
    regions = (
        spec.aws_cloud().regions if spec.provider == "aws" else spec.gcp_cloud().regions
    )
    added = [
        region
        for region in get_provider(spec.provider).gpu_quota_regions(spec)
        if region not in regions
    ]
    if not added:
        return spec
    listed = ", ".join(added)
    if operator_is_live(cluster):
        click.echo(
            f"Your cloud account also has GPU quota in {listed}. To add these job "
            "regions, rerun this command while the cluster operator is offline."
        )
        return spec
    click.echo(f"Adding the job regions where your account has GPU quota: {listed}.")
    api.add_job_regions([*regions, *added])
    return replace(api.spec(), role=spec.role)


@contextmanager
def naming_the_repair(cluster_id: str) -> Iterator[None]:
    """Add the commands that repair the cluster when Terraform or its provisioner fails.

    :param cluster_id: The cluster's id.
    """
    try:
        yield
    except TerraformApplyError as exc:
        msg = (
            f"{exc.message} The cluster may be partially provisioned and incurring "
            f"cloud charges. Resolve the issue and run 'arena clusters create "
            f"{cluster_id}' to resume, or 'arena clusters destroy {cluster_id}' to "
            "tear it down."
        )
        raise click.ClickException(msg) from exc
    except ProvisionerNotRunningError as exc:
        msg = (
            f"{exc.message} Run 'arena clusters reconnect {cluster_id}', then "
            f"'arena clusters create {cluster_id}'."
        )
        raise click.ClickException(msg) from exc


def run_cluster_create(
    client: ArenaClient,
    cluster_id: str,
    output_dir: Path | None,
    modules: ModuleSource,
    wait_timeout: float,
    confirm: bool,
) -> None:
    """Create cluster *cluster_id* in the cloud and connect it to Arena.

    :param client: The Arena client.
    :param cluster_id: The cluster's id.
    :param output_dir: Where the spec, Terraform state and kubeconfig go.
    :param modules: The Terraform module release and catalog.
    :param wait_timeout: Seconds to wait for the operator to connect.
    :param confirm: Ask before creating anything.
    """
    require_install_tools()
    api = ProvisionedClusterApi(client, cluster_id)
    # Arena still shows a removed cluster's spec, for destroy; the cluster
    # itself is gone from Arena, so this refuses one before Terraform runs.
    cluster = api.cluster()
    spec = replace(api.spec(), role=cluster["role"])
    if spec.azure is not None:
        require_azure_setup(spec.azure)
    out = cluster_dir(spec.name, output_dir)
    state_dir = out / "terraform"
    floor = edge_floor(spec)
    version, upgraded = confirm_create(spec, state_dir, modules, confirm)
    spec = with_quota_regions(api, spec, cluster)
    out.mkdir(parents=True, exist_ok=True)
    spec_path = out / "cluster.yaml"
    spec_path.write_text(yaml.safe_dump(spec.to_dict()), encoding="utf-8")
    click.echo(
        f"Creating {spec.provider} cluster {spec.name!r}. This takes 15 to 30 minutes."
    )
    with naming_the_repair(cluster_id):
        outputs = provisioner_for(version, modules).provision(
            spec,
            state_dir=state_dir,
            output_dir=out,
            create_state_bucket=spec.terraform_state.create_bucket,
            stop_on_delete=upgraded,
            work_is_live=api.work_is_live,
            apply_any_plan=modules.version is not None,
        )
    click.echo(f"Kubeconfig written to {outputs.kubeconfig_path}")
    cluster = api.cluster()
    edgeless = no_edge_node(spec.provider, version, floor)
    if operator_is_live(cluster):
        click.echo("The cluster's operator is already connected.")
        if edgeless is not None:
            click.echo(f"{edgeless}; skipping edge installation.")
        elif floor is not None:
            install_edge_after_terraform(
                client, cluster_id, spec.name, outputs.kubeconfig_path
            )
    else:
        if edgeless is not None:
            click.echo(
                f"{edgeless}, so the edge installed with the operator has no node to "
                "schedule on and requests cannot reach the cluster's agents."
            )
        require_supported_kubernetes(outputs.kubeconfig_path)
        uid = read_cluster_uid(outputs.kubeconfig_path)
        try:
            issued = api.install(spec.provider, outputs, uid)
        except ArenaAPIError as exc:
            # Unreachable (0) or failing on Arena's side: a later run may pass.
            if exc.status_code == 0 or exc.status_code >= 500:
                click.echo(
                    f"Terraform provisioned cluster {spec.name!r}, but the operator "
                    f"is not installed. Rerun 'arena clusters create {cluster_id}' to "
                    "complete setup.",
                    err=True,
                )
            raise
        install_with(client, cluster_id, issued["install"], outputs.kubeconfig_path)
        cluster = wait_until_connected(client, cluster_id, wait_timeout)
        click.echo(f"Cluster {spec.name!r} is {cluster['status']}.")
    with naming_the_repair(cluster_id):
        get_provider(spec.provider).finish_create(spec, outputs)
    echo_storage_notice(cluster)
    click.echo(f"To delete it from your cloud: arena clusters destroy {cluster_id}")


def run_cni_upgrade(
    client: ArenaClient, cluster_id: str, confirm: Callable[[str], None]
) -> None:
    """Upgrade the CNI Arena installed on cluster *cluster_id*, when it is behind.

    On AWS that is Cilium, upgraded to the release this CLI pins with its
    agents restarted one node at a time. Whether it is behind comes from the
    operator's health report, so a current cluster needs no cloud sign-in,
    kubectl or Helm. A behind one is upgraded with the caller's cloud sign-in,
    as ``create`` does.

    :param client: The Arena client.
    :param cluster_id: The cluster's id.
    :param confirm: Asks a question and stops the command on no.
    """
    api = ProvisionedClusterApi(client, cluster_id)
    name = api.cluster().get("provider")
    if name is None:
        return
    provider = get_provider(name)
    if not provider.cni_behind(api.reported_cilium()):
        return
    click.echo(
        "The cluster's CNI is older than the version pinned by this CLI. Upgrading "
        f"requires {provider.display_name} credentials, kubectl, and Helm."
    )
    require_install_tools()
    spec = api.spec()
    with TemporaryDirectory() as work_dir:
        provider.upgrade_cni(spec, Path(work_dir), confirm)


def no_edge_node(
    provider: str, version: str | None, floor: ModuleFloor | None
) -> str | None:
    """The clause saying the cluster's module release makes no edge node.

    :param provider: The cluster's cloud.
    :param version: The module release this run applies, or ``None`` for the
        catalog's newest.
    :param floor: The cloud's first release with the edge node, or ``None``
        for a training cluster, which has no edge.
    :return: The clause, or ``None`` when the release makes the edge node or
        the cluster has no edge.
    """
    if floor is None or floor.allows(version):
        return None
    return (
        f"Cluster module {provider} {version} does not provision an edge node "
        f"(use {floor.minimum} or later for edge support)"
    )


def module_release_sentence(
    provider: str, pinned: str | None, version: str | None
) -> str | None:
    """The sentence naming the cluster module release this run applies.

    :param provider: The cluster's cloud.
    :param pinned: The release the cluster is pinned to, or ``None`` with no pin.
    :param version: The release this run applies, or ``None`` for the catalog's
        newest.
    :return: The sentence, or ``None`` when the cluster keeps its pinned release.
    """
    if pinned is None and version is None:
        return f"This applies the latest {provider} cluster module from the catalog."
    if pinned is None:
        return f"This applies cluster module {provider} {version}."
    if version is None or version == pinned:
        return None
    verb = "upgrades" if Version(version) > Version(pinned) else "downgrades"
    return f"This {verb} the cluster module from {provider} {pinned} to {version}."


def confirm_create(
    spec: ClusterSpec,
    state_dir: Path,
    modules: ModuleSource,
    confirm: bool,
) -> tuple[str | None, bool]:
    """Choose the module release, and ask before creating, naming any module change.

    Without a catalog the release is always named: the bundled one when
    nothing else picks it. With ``--yes`` the change is printed instead,
    before Terraform runs.

    :param spec: The cluster spec, with the cluster's role.
    :param state_dir: The Terraform state directory, beside the module pin.
    :param modules: The module release and catalog from the command line.
    :param confirm: Ask first.
    :return: The module release to run, or ``None`` for the catalog's newest,
        and whether it upgrades the cluster's pin without ``--module-version``.
    :raises click.ClickException: When the release is older than the oldest
        ``create`` runs.
    """
    pin = read_module_pin(state_dir)
    floor = module_floor(spec)
    if modules.version is None:
        # Before the choice below says that it keeps the spec's old release.
        refuse_old_module(spec, spec.module_version)
    version = selected_module_version(pin, spec.module_version, modules.version, floor)
    if version is None and minimum_module(spec) is not None:
        version = newest_module(spec, modules)
    refuse_old_module(spec, version)
    if version is None and modules.catalog_url is None:
        version = (
            floor.upgrade_to
            if floor is not None
            else bundled_module_version(get_provider(spec.provider).terraform_module)
        )
    change = module_release_sentence(
        spec.provider, None if pin is None else pin.version, version
    )
    question = f"Create {spec.provider} cluster {spec.name!r} in your cloud account?"
    if confirm:
        click.confirm(" ".join(filter(None, [change, question])), abort=True)
    elif change is not None:
        click.echo(change)
    # Without --module-version a pinned cluster runs its pin (a spec pin must
    # match it), unless the module floor upgraded it.
    upgraded = pin is not None and modules.version is None and version != pin.version
    return version, upgraded


def minimum_module(spec: ClusterSpec) -> str | None:
    """The oldest module release ``create`` runs on the cluster.

    :param spec: The cluster spec.
    :return: The cloud's minimum for a customer cluster, or ``None`` for any release.
    """
    if not spec.values.customer_job_vms:
        return None
    return get_provider(spec.provider).minimum_module_version


def refuse_old_module(spec: ClusterSpec, version: str | None) -> None:
    """Stop before running a module release older than the cluster may have.

    :param spec: The cluster spec.
    :param version: The release, or ``None`` when nothing names one.
    :raises click.ClickException: Naming both releases.
    """
    minimum = minimum_module(spec)
    if minimum is None or version is None or Version(version) >= Version(minimum):
        return
    msg = (
        f"Cluster module {spec.provider} {version} grants cluster nodes admin "
        f"access to your cloud account. Use {minimum} or later."
    )
    raise click.ClickException(msg)


def newest_module(spec: ClusterSpec, modules: ModuleSource) -> str:
    """The release a run that names none applies, so it can be checked first.

    :param spec: The cluster spec.
    :param modules: The module catalog.
    :return: The catalog's newest release, or the bundled one with no catalog,
        or one that can't be read or lists none.
    """
    bundled = bundled_module_version(get_provider(spec.provider).terraform_module)
    catalog = open_module_catalog(modules.catalog_url, modules.catalog_public_key)
    if catalog is None:
        return bundled
    try:
        latest = catalog.latest(spec.provider)
    except CatalogUnavailable as exc:
        click.echo(f"{exc.message} Falling back to the bundled module ({bundled}).")
        return bundled
    return bundled if latest is None else latest.version


def module_floor(spec: ClusterSpec) -> ModuleFloor | None:
    """The module floor ``create`` upgrades a pinned cluster to.

    :param spec: The cluster spec, with the cluster's role.
    :return: The newer of the cloud's first release with the edge node, for a
        cluster that serves, and its :func:`minimum_module`, or ``None`` when
        neither applies.
    """
    edge = edge_floor(spec)
    minimum = minimum_module(spec)
    if minimum is None or (edge is not None and not edge.allows(minimum)):
        return edge
    provider = get_provider(spec.provider)
    return ModuleFloor(minimum, bundled_module_version(provider.terraform_module))


def edge_floor(spec: ClusterSpec) -> ModuleFloor | None:
    """The cluster's first module release with the edge node.

    :param spec: The cluster spec, with the cluster's role.
    :return: The cloud's first release with the edge node and the release this
        CLI bundles, or ``None`` for a training cluster, which has no edge.
    """
    if not spec.has_edge:
        return None
    provider = get_provider(spec.provider)
    return ModuleFloor(
        provider.edge_module_version, bundled_module_version(provider.terraform_module)
    )


def install_edge_after_terraform(
    client: ArenaClient, cluster_id: str, name: str, kubeconfig: Path
) -> None:
    """Install or upgrade a connected cluster's edge, saying Terraform finished if it fails.

    :param client: The Arena client.
    :param cluster_id: The cluster's id.
    :param name: The cluster's cloud name.
    :param kubeconfig: The cluster's kubeconfig.
    """
    try:
        install_or_upgrade_edge(client, cluster_id, kubeconfig)
    except (click.ClickException, ArenaError):
        click.echo(
            f"Terraform updated cluster {name!r}, but the edge was not installed. "
            "Resolve the error and rerun this command.",
            err=True,
        )
        raise


def require_supported_kubernetes(kubeconfig: Path) -> None:
    """Stop before installing the operator on a cluster Arena would refuse.

    :param kubeconfig: The created cluster's kubeconfig.
    :raises click.ClickException: When its Kubernetes release is older than
        Arena's minimum, or can't be read.
    """
    check = kubernetes_version_check(kubeconfig_env(kubeconfig))
    if check.status is CheckStatus.FAIL:
        msg = " ".join(filter(None, [f"{check.detail}.", check.fix]))
        raise click.ClickException(msg)


def run_cluster_outputs(
    client: ArenaClient,
    cluster_id: str,
    state_dir: Path | None,
    modules: ModuleSource,
) -> None:
    """Print the Terraform outputs of a created cluster, hiding the secret ones.

    :param client: The Arena client, to read the cluster's spec.
    :param cluster_id: The cluster's id.
    :param state_dir: The Terraform state directory, or ``None`` for ``./arena-cluster-NAME/terraform``.
    :param modules: The Terraform module release and catalog.
    """
    spec = ProvisionedClusterApi(client, cluster_id).spec()
    resolved = (
        absolute_path(state_dir) if state_dir else cluster_dir(spec.name) / "terraform"
    )
    outputs = cluster_provisioner(spec, resolved, modules).status(
        spec, state_dir=resolved
    )
    for key, value in outputs.items():
        shown = "<sensitive>" if key in SENSITIVE_OUTPUTS else value
        click.echo(f"{key}: {shown}")


def destroy_prompt(spec: ClusterSpec, delete_storage: bool, items: int = 0) -> str:
    """The question ``destroy`` asks first, naming what goes and what is kept.

    :param spec: The cluster spec.
    :param delete_storage: The storage goes too.
    :param items: How many of the organization's items the bucket holds,
        listed above the question when the storage goes.
    :return: The question.
    """
    cloud = get_provider(spec.provider).display_name
    bucket = spec.arena.storage.bucket
    state_bucket = spec.terraform_state.bucket
    if delete_storage:
        # Provisioning made the storage project when the spec names none.
        storage_project = (
            f" in Nebius storage project '{spec.name}-storage' (deletes the project "
            "and all buckets in it)"
            if spec.provider == "nebius"
            and spec.nebius_cloud().storage_project_id is None
            else ""
        )
        listed = f", including the {items} items listed above" if items else ""
        return (
            f"Destroy {cloud} cluster {spec.name!r} and force-delete its storage: "
            f"data bucket {bucket!r} (datasets, metrics, and checkpoints){listed}, "
            f"storage IAM resources, and finally Terraform state bucket "
            f"{state_bucket!r}{storage_project}?"
        )
    return (
        f"Destroy {cloud} cluster {spec.name!r}? Data bucket {bucket!r} and "
        f"Terraform state bucket {state_bucket!r} will be retained."
    )


def echo_stored_items(name: str, items: StoredItems) -> None:
    """List what the cluster's bucket holds, before destroy deletes it with them.

    :param name: The cluster's cloud name.
    :param items: What Arena lists.
    """
    click.echo(
        f"Data bucket for cluster {name!r} contains {items.count} organization items "
        "that will be deleted with the bucket:"
    )
    for item in items.listed:
        click.echo(f"  {item}")
    if items.count > len(items.listed):
        click.echo(f"  and {items.count - len(items.listed)} more")


def disable_in_arena(client: ArenaClient, cluster_id: str) -> None:
    """Disable cluster *cluster_id* in Arena before its cloud resources go.

    A disabled cluster takes no new work, Arena queues no storage op on it,
    and one already queued fails at once, so nothing waits for an operator
    that is about to disappear and ``arena clusters remove`` works as soon as
    the destroy ends. A cluster that is already disabled, being removed or
    removed is left as it is.

    :param client: The Arena client.
    :param cluster_id: The cluster's id.
    :raises ArenaConflictError: While work is live on the cluster.
    """
    try:
        client.request("POST", cluster_path(cluster_id, "disable"))
    except ArenaNotFoundError:
        return
    except ArenaConflictError as exc:
        if exc.body and exc.body.get("error") == "cluster_has_live_work":
            raise
        return
    click.echo("Disabled cluster in Arena; no new workloads will be scheduled on it.")


def run_cluster_destroy(
    client: ArenaClient,
    cluster_id: str,
    output_dir: Path | None,
    delete_storage: bool,
    modules: ModuleSource,
    confirm: bool,
) -> None:
    """Destroy what ``create`` made in the cloud for cluster *cluster_id*.

    The spec comes from Arena, also once ``arena clusters remove`` has taken the
    cluster out of Arena, and the Terraform state from the cluster's state
    bucket, so no local files are needed. The data bucket and the state bucket
    stay unless *delete_storage*: the state keeps track of the storage, so it
    goes with it. Before anything is deleted, the cluster is disabled in Arena
    (:func:`disable_in_arena`), which stops the destroy while work is live on
    it; after, Arena records the destroy, so it stops expecting the cluster's
    operator.

    With *delete_storage*, the organization's items in the bucket are listed
    and part of the question, and Arena deletes those not deleted yet before
    Terraform runs, once the cloud shows none of the cluster's job VMs left
    and the cluster is disabled. Once the bucket is gone the cluster is
    removed from Arena.

    :param client: The Arena client.
    :param cluster_id: The cluster's id.
    :param output_dir: The folder ``create`` was given, or ``None`` for the default.
    :param delete_storage: Also delete the data bucket, its IAM and the state bucket.
    :param modules: The Terraform module release and catalog.
    :param confirm: Ask first.
    :raises click.ClickException: With *delete_storage*, while Arena still needs
        the data bucket: it holds the organization's storage.
    :raises ArenaConflictError: While work is live on the cluster.
    """
    api = ProvisionedClusterApi(client, cluster_id)
    spec, storage_in_use, items = api.spec_storage_and_items()
    if delete_storage and storage_in_use is not None and items.live == 0:
        raise click.ClickException(storage_in_use)
    if delete_storage and items.count:
        echo_stored_items(spec.name, items)
    state_dir = cluster_dir(spec.name, output_dir) / "terraform"
    if spec.azure is not None:
        require_az_login(spec.azure.tenant_id, spec.azure.subscription_id)
    if confirm:
        click.confirm(destroy_prompt(spec, delete_storage, items.count), abort=True)
    if spec.aws is not None:
        require_caller_account(spec.aws.account_id, cluster_teardown=True)
        if spec.arena.gateway.enable or spec.values.customer_job_vms:
            require_cluster_cleanup_access(
                spec.name, spec.aws.region, delete_gateway=spec.arena.gateway.enable
            )
    deletes_items = delete_storage and items.live > 0
    if deletes_items:
        # The destroy refuses while job VMs remain or work is live: check both first,
        # so a refusal deletes nothing.
        refuse_while_job_vms(spec)
        disable_in_arena(client, cluster_id)
        api.delete_stored_items()
        click.echo(f"Deleted {items.live} items in Arena.")
    destroyed = cluster_provisioner(spec, state_dir, modules).destroy(
        spec,
        state_dir=state_dir,
        delete_storage=delete_storage,
        before_teardown=lambda: (
            None if deletes_items else disable_in_arena(client, cluster_id)
        ),
    )
    report_destroy(spec, cluster_id, destroyed, delete_storage)
    if delete_storage and not destroyed and data_bucket_exists(spec):
        click.echo(
            f"Data bucket {spec.arena.storage.bucket!r} still exists, but Terraform "
            "has no state for this cluster, so the CLI cannot delete it. Verify that "
            "you are authenticated to the cluster's cloud account; if so, delete the "
            "bucket in the cloud console and rerun "
            f"'arena clusters destroy {cluster_id} --delete-storage'."
        )
        api.record_destroyed(storage_deleted=False)
        return
    # Terraform deleted the bucket, or the cloud says it is already gone.
    api.record_destroyed(storage_deleted=delete_storage)
    if delete_storage:
        api.remove()


def refuse_while_job_vms(spec: ClusterSpec) -> None:
    """Stop the destroy while the cluster's provisioner still has job VMs in the cloud.

    :param spec: The cluster spec.
    :raises click.ClickException: Naming the VMs and reservations left.
    """
    get_provider(spec.provider).refuse_while_job_vms(spec)


def data_bucket_exists(spec: ClusterSpec) -> bool:
    """Whether the cluster's data bucket still exists, as its cloud says.

    :param spec: The cluster spec.
    :return: Whether the bucket exists.
    """
    return get_provider(spec.provider).data_bucket_exists(spec)


def report_destroy(
    spec: ClusterSpec, cluster_id: str, destroyed: bool, delete_storage: bool
) -> None:
    """Say what ``destroy`` deleted and what it kept.

    :param spec: The cluster spec.
    :param cluster_id: The cluster's id.
    :param destroyed: Terraform found the cluster's state and destroyed it.
    :param delete_storage: The storage went too.
    """
    state_bucket = spec.terraform_state.bucket
    if not destroyed:
        leftovers = (
            " Cleaned up remaining storage resources from an earlier destroy."
            if delete_storage
            else ""
        )
        click.echo(
            f"Cluster {spec.name!r} is already destroyed (Terraform state bucket "
            f"{state_bucket!r} does not exist).{leftovers}"
        )
        return
    bucket = spec.arena.storage.bucket
    if delete_storage:
        click.echo(
            f"Deleted data bucket {bucket!r} and finally Terraform state bucket "
            f"{state_bucket!r}."
        )
        return
    click.echo(
        f"Kept data bucket {bucket!r} and Terraform state bucket {state_bucket!r}. "
        f"To delete them: arena clusters destroy {cluster_id} --delete-storage"
    )
