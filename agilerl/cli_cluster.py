# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""``arena clusters``: your organization's own (BYOC) clusters."""

from __future__ import annotations

import json
import re
import shlex
from contextlib import suppress
from pathlib import Path

import click

from agilerl import console, error_console
from agilerl.byoc.cloud import (
    ModuleSource,
    run_cluster_create,
    run_cluster_destroy,
    run_cluster_outputs,
    run_cni_upgrade,
)
from agilerl.byoc.kube_target import kube_target, kube_target_options
from agilerl.byoc.operator import (
    AGENT_NAMESPACE,
    AGENT_RELEASE,
    REGISTRY_LOGIN_TIMEOUT_SECONDS,
    cluster_path,
    echo_storage_notice,
    install_with,
    offer_suggested_classes,
    require_install_tools,
    upgrade_step,
    wait_until_connected,
)
from agilerl.byoc.preflight import (
    any_failed,
    echo_checks,
    preflight_report,
    require_passed,
    run_preflight,
)
from agilerl.byoc.provisioning.defaults import CLUSTER_DEFAULTS
from agilerl.byoc.provisioning.providers.aws.provisioner import (
    PROVISIONER_POLICY,
    PROVISIONER_PROFILE,
    PROVISIONER_USER,
    bootstrap_provisioner,
)
from agilerl.byoc.provisioning.providers.aws.spec import AWS_ACCOUNT_ID_PATTERN
from agilerl.byoc.provisioning.providers.azure import provisioner as azure_provisioner
from agilerl.byoc.provisioning.providers.azure.spec import azure_id
from agilerl.cli_common import (
    CLUSTER_REF_META_KEY,
    F,
    SectionedGroup,
    Settings,
    arena,
    call,
    cluster_argument,
    confirm,
    file_option,
    is_interactive,
    manifest_file_option,
    must_ask,
    read_manifest,
    yes_option,
)
from agilerl.cli_views import CLUSTER_CLASS_COLUMNS, cluster_lines
from agilerl.client import segment
from agilerl.exceptions import ArenaError
from agilerl.formatting import moment, printable, yes
from agilerl.manifest_flags import merge
from agilerl.output import (
    Columns,
    emit_change,
    emit_done,
    emit_lines,
    emit_result,
    emit_rows,
    json_output_enabled,
    print_text,
    without_empty,
)
from agilerl.web_links import print_open

CLUSTER_SECTIONS = (
    ("Connect a cluster", ("preflight", "connect", "register", "create")),
    (
        "Inspect and manage",
        ("list", "show", "health", "providers", "update", "classes", "regions"),
    ),
    ("Operator", ("upgrade", "reconnect", "credential", "rbac")),
    ("Enable, disable, and remove", ("disable", "enable", "remove")),
    (
        "Provisioned cloud clusters",
        (
            "outputs",
            "reservations",
            "destroy",
            "bootstrap-aws-provisioner",
            "bootstrap-azure-provisioner",
        ),
    ),
)
DEFAULT_WAIT_SECONDS = 900.0
CILIUM_LIVE_WORK = (
    "Active training runs, evaluations, deployments, or dataset imports are running "
    "on this cluster. Wait for them to finish before upgrading Cilium and the "
    "operator."
)


def wait_option(func: F) -> F:
    """Add ``--wait-timeout``.

    :param func: The command callback; it takes ``wait_timeout: float``.
    :return: The decorated callback.
    """
    return click.option(
        "--wait-timeout",
        type=click.FloatRange(min=0),
        default=DEFAULT_WAIT_SECONDS,
        show_default=True,
        help="Seconds to wait for the operator to connect.",
    )(func)


def output_dir_option(func: F) -> F:
    """Add ``--output-dir``, the folder ``create`` and ``destroy`` keep a cluster's files in.

    :param func: The command callback; it takes ``output_dir: Path | None``.
    :return: The decorated callback.
    """
    return click.option(
        "--output-dir",
        type=click.Path(file_okay=False, path_type=Path),
        default=None,
        help="Directory for the spec, Terraform state and kubeconfig; default: ./arena-cluster-NAME.",
    )(func)


def registry_override_option(func: F) -> F:
    """Add ``--registry-override``.

    :param func: The command callback; it takes ``registry_override: str | None``.
    :return: The decorated callback.
    """
    return click.option(
        "--registry-override",
        metavar="REGISTRY[/PATH]",
        default=None,
        help=(
            "Mirror registry for pulling Arena images (e.g., "
            "registry.example.com/arena) in air-gapped or mirrored clusters. "
            "Applied to the operator, edge, and telemetry."
        ),
    )(func)


def module_options(func: F) -> F:
    """Add the Terraform module options of the cloud commands.

    :param func: The command callback; it takes ``module_version``,
        ``module_catalog_url`` and ``module_catalog_public_key``.
    :return: The decorated callback.
    """
    func = click.option(
        "--module-catalog-public-key",
        default=None,
        help="Ed25519 public key PEM that verifies the module catalog.",
    )(func)
    func = click.option(
        "--module-catalog-url",
        default=None,
        help="Base URL of the signed Terraform module catalog (default: modules bundled with this CLI).",
    )(func)
    return click.option(
        "--module-version",
        default=None,
        help="Terraform module version to run. Upgrades a cluster already pinned to another version.",
    )(func)


def sandbox_registry_option(func: F) -> F:
    """Add ``--sandbox-registry``, the cluster's ``sandboxRegistry``.

    :param func: The command callback; it takes ``sandbox_registry: str | None``.
    :return: The decorated callback.
    """
    return click.option(
        "--sandbox-registry",
        default=None,
        help=(
            "Container registry repository where the cluster pushes sandbox images "
            "for pip and upload environments. Requires the push Secret configured at "
            "registration."
        ),
    )(func)


def sandbox_push_secret_option(func: F) -> F:
    """Add ``--sandbox-push-secret-name``, the cluster's ``sandboxPushSecretName``.

    :param func: The command callback; it takes ``sandbox_push_secret_name: str | None``.
    :return: The decorated callback.
    """
    return click.option(
        "--sandbox-push-secret-name",
        default=None,
        help=(
            "Kubernetes Secret in the agent namespace used to authenticate with "
            "--sandbox-registry. Cannot be changed after registration."
        ),
    )(func)


@click.group("clusters", cls=SectionedGroup, sections=CLUSTER_SECTIONS)
def clusters_group() -> None:
    """Manage your organization's clusters (Enterprise)."""


@clusters_group.command("list")
@click.pass_obj
def cluster_list(settings: Settings) -> None:
    """List your organization's clusters."""
    with arena(settings) as client:
        clusters = client.request("GET", "clusters")
    emit_rows(
        clusters,
        clusters,
        {
            "Name": lambda cluster: cluster["name"],
            "Status": lambda cluster: cluster["status"],
            "Role": lambda cluster: cluster["role"],
            "Cloud": lambda cluster: cluster["provider"],
        },
    )


@clusters_group.command("show")
@cluster_argument
@click.pass_obj
def cluster_show(settings: Settings, cluster_id: str) -> None:
    """Show details for a cluster and any health checks that are not OK."""
    with arena(settings) as client:
        cluster = client.request("GET", cluster_path(cluster_id))
        if json_output_enabled():
            emit_result(cluster)
            return
        checks = []
        # A cluster whose operator never reported has no health to read.
        with suppress(ArenaError):
            checks = client.request("GET", cluster_path(cluster_id, "health"))["checks"]
    emit_lines(cluster, lambda: cluster_lines(cluster, checks))


@clusters_group.command("providers")
@click.pass_obj
def cluster_providers(settings: Settings) -> None:
    """List supported cloud providers and regions for Arena-provisioned clusters."""
    with arena(settings) as client:
        providers = client.request("GET", "clusters/providers")
    columns: Columns = {
        "Cloud": lambda option: option["provider"],
        "Regions": lambda option: ", ".join(r["name"] for r in option["regions"]),
        "Default machine": lambda option: option["defaultGpuInstanceType"],
    }
    emit_rows(
        providers, providers, without_empty(columns, providers, "Default machine")
    )


@clusters_group.command(
    "register",
    help="""Register a cluster from a manifest file (-f).

    Provide the cluster name, storage, and ingress settings for a self-managed
    cluster. For an Arena-provisioned cluster, choose a provider from
    'arena clusters providers'. After registration, run the follow-up command
    shown in the output.

    By default, a provisioned cluster's edge node accepts deployment requests
    from any IP address with a valid agent key. To restrict access, specify up
    to 25 IPv4 CIDR ranges in provider.edgeSourceRanges (e.g., ["203.0.113.0/24"]).
    Self-managed clusters are registered without installing the operator: run
    'arena clusters reconnect ID' to install it, or use 'arena clusters
    connect' to register and install in one step. Install commands obtain their
    own credentials.
    """,
)
@file_option
@sandbox_registry_option
@sandbox_push_secret_option
@click.option("--quiet", is_flag=True, help="Register without printing a result.")
@click.pass_obj
def cluster_register(
    settings: Settings,
    file: Path,
    sandbox_registry: str | None,
    sandbox_push_secret_name: str | None,
    quiet: bool,
) -> None:
    """Register a cluster from a manifest file (-f)."""
    body = merge(
        read_manifest(file),
        {
            "sandboxRegistry": sandbox_registry,
            "sandboxPushSecretName": sandbox_push_secret_name,
        },
    )
    with arena(settings) as client:
        registered = client.request(
            "POST", "clusters", json=body, min_timeout=REGISTRY_LOGIN_TIMEOUT_SECONDS
        )
    if quiet:
        return
    emit_change(
        {"cluster": registered["cluster"], "provision": registered["provision"]},
        f"Registered {registered['cluster']['name']}.",
    )
    cluster_id = registered["cluster"]["id"]
    # Under --json the next step goes to stderr, keeping stdout the result.
    if "provider" in body:
        click.echo(
            f"Provision the cluster in your cloud account with 'arena clusters create {cluster_id}'.",
            err=json_output_enabled(),
        )
        print_open(client, "compute")
        return
    click.echo(
        f"Cluster {cluster_id} is registered, but the operator is not installed. "
        f"Install it with 'arena clusters reconnect {cluster_id}' or via "
        "'Reinstall cluster operator' in the web app. To register and install in "
        "one step, use 'arena clusters connect'.",
        err=json_output_enabled(),
    )
    print_open(client, "compute")


@clusters_group.command("update")
@cluster_argument
@manifest_file_option
@sandbox_registry_option
@click.pass_obj
def cluster_update(
    settings: Settings,
    cluster_id: str,
    file: Path | None,
    sandbox_registry: str | None,
) -> None:
    """Update a cluster's settings from a manifest file (-f) and/or option flags.

    Pass --sandbox-registry "" to clear the sandbox registry.
    """
    if file is None and sandbox_registry is None:
        msg = "Specify -f with the fields to update, --sandbox-registry, or both."
        raise click.UsageError(msg)
    body = merge(
        read_manifest(file) if file else {}, {"sandboxRegistry": sandbox_registry}
    )
    with arena(settings) as client:
        updated = client.request("PATCH", cluster_path(cluster_id), json=body)
    emit_change(updated, f"Updated {updated['name']}.")
    # Older APIs send no llmUpgradePending.
    if "ownLlm" in body and updated.get("operator", {}).get("llmUpgradePending"):
        error_console.print(
            f"Run 'arena clusters upgrade {cluster_id}' to apply the change to ownLlm.",
            markup=False,
        )


@clusters_group.command("remove")
@cluster_argument
@click.option(
    "--abandon-storage",
    is_flag=True,
    help="Remove an unreachable cluster, leaving files in its bucket and abandoning stored items.",
)
@click.option(
    "--confirm-name",
    help="Cluster name confirmation required with --abandon-storage (prompted if omitted).",
)
@yes_option
@click.pass_obj
def cluster_remove(
    settings: Settings,
    cluster_id: str,
    abandon_storage: bool,
    confirm_name: str | None,
    yes: bool,
) -> None:
    """Remove a cluster from Arena after the operator cleans up job namespaces."""
    confirm(f"Remove cluster {cluster_id} from Arena?", yes)
    params = None
    with arena(settings) as client:
        if abandon_storage:
            # --yes alone never confirms: the name does.
            if confirm_name is None:
                name = client.request("GET", cluster_path(cluster_id))["name"]
                confirm_name = click.prompt(
                    f"Stored items in this cluster's bucket will be abandoned. "
                    f"Type the cluster name ({name}) to confirm",
                    err=True,
                )
            params = {"abandonStorage": "true", "confirmName": confirm_name}
        removed = client.request("DELETE", cluster_path(cluster_id), params=params)
    if json_output_enabled():
        emit_result(removed)
        return
    # The operator never uninstalls itself.
    uninstall = (
        f"helm uninstall {AGENT_RELEASE} --namespace {AGENT_NAMESPACE}, or "
        f"'arena clusters destroy {cluster_id}' for an Arena-provisioned cluster"
    )
    if removed["outcome"] == "deregistering":
        console.print(
            "The operator is removing job namespaces before removing the cluster "
            f"from Arena. Once complete, uninstall the operator: {uninstall}."
        )
    else:
        console.print(
            "Removed cluster from Arena. The operator could not run cleanup; "
            f"uninstall it manually: {uninstall}."
        )


@clusters_group.command("health")
@cluster_argument
@click.pass_obj
def cluster_health(settings: Settings, cluster_id: str) -> None:
    """Show the operator's latest health checks."""
    with arena(settings) as client:
        health = client.request("GET", cluster_path(cluster_id, "health"))
    emit_rows(
        health,
        health["checks"],
        {
            "Check": lambda check: check["title"],
            "Status": lambda check: check["status"],
            "Message": lambda check: check["message"],
            "Fix": lambda check: check["fix"],
        },
    )


@clusters_group.command("disable")
@cluster_argument
@yes_option
@click.pass_obj
def cluster_disable(settings: Settings, cluster_id: str, yes: bool) -> None:
    """Disable a cluster so it stops accepting new work and revoke its tokens."""
    confirm(f"Disable cluster {cluster_id} and stop sending work to it?", yes)
    with arena(settings) as client:
        cluster = client.request("POST", cluster_path(cluster_id, "disable"))
    emit_change(cluster, f"Disabled {cluster['name']}.")


@clusters_group.command("enable")
@cluster_argument
@click.pass_obj
def cluster_enable(settings: Settings, cluster_id: str) -> None:
    """Re-enable a disabled cluster to accept work; then run 'arena clusters reconnect'."""
    with arena(settings) as client:
        cluster = client.request("POST", cluster_path(cluster_id, "enable"))
    name = cluster["name"]
    emit_change(
        cluster,
        f"Enabled {name}. Next: arena clusters reconnect {shlex.quote(name)}",
    )


@clusters_group.group("credential")
def credential_group() -> None:
    """Manage the cluster operator's credential."""


@credential_group.command("renew")
@cluster_argument
@yes_option
@click.pass_obj
def credential_renew(settings: Settings, cluster_id: str, yes: bool) -> None:
    """Schedule the operator to replace its credential on its next poll."""
    confirm(
        f"Renew the operator credential for cluster {cluster_id}? "
        "The operator will replace it on its next poll.",
        yes,
    )
    with arena(settings) as client:
        cluster = client.request(
            "POST", cluster_path(cluster_id, "credential", "renewal")
        )
    if json_output_enabled():
        emit_result(cluster)
        return
    print_text(
        f"The operator for cluster {cluster['name']} will renew its credential "
        "on its next poll."
    )


@clusters_group.command("rbac")
@cluster_argument
@click.pass_obj
def cluster_rbac(settings: Settings, cluster_id: str) -> None:
    """Print the operator's RBAC manifest to apply with kubectl."""
    with arena(settings) as client:
        click.echo(
            client.request("GET", cluster_path(cluster_id, "operator-rbac-manifest")),
            nl=False,
        )


@clusters_group.group("classes")
def classes_group() -> None:
    """Manage a cluster's resource classes (machine configurations for scheduling workloads)."""


@classes_group.command("list")
@cluster_argument
@click.pass_obj
def classes_list(settings: Settings, cluster_id: str) -> None:
    """List a cluster's resource classes."""
    with arena(settings) as client:
        classes = client.request("GET", cluster_path(cluster_id, "resource-classes"))
    columns: Columns = {
        **CLUSTER_CLASS_COLUMNS,
        "Class": listed_class_label,
        "ID": lambda cls: cls["id"],
    }
    emit_rows(classes, classes, columns)


def listed_class_label(cls: dict) -> str:
    """Older servers omit shape. A null shape marks a class that cannot train."""
    shape = cls.get("shape", cls["name"])
    return shape if shape is not None else f"{cls['name']} (not for training)"


@classes_group.command("suggested")
@cluster_argument
@click.pass_obj
def classes_suggested(settings: Settings, cluster_id: str) -> None:
    """Show resource classes suggested from the operator's reported nodes."""
    with arena(settings) as client:
        suggested = client.request(
            "GET", cluster_path(cluster_id, "resource-classes", "suggested")
        )
    emit_rows(suggested, suggested["suggestions"], CLUSTER_CLASS_COLUMNS)
    if json_output_enabled():
        return
    unmatched = ", ".join(cls["name"] for cls in suggested["classesWithoutNodes"])
    if unmatched:
        print_text(f"No node matches: {unmatched}.")
    if suggested["needsOperatorUpgrade"]:
        click.echo(
            "Upgrade the operator so it can report cluster nodes: "
            f"arena clusters upgrade {cluster_id}"
        )


@classes_group.command("create")
@cluster_argument
@file_option
@click.pass_obj
def classes_create(settings: Settings, cluster_id: str, file: Path) -> None:
    """Create a resource class from a manifest file (-f)."""
    with arena(settings) as client:
        created = client.request(
            "POST",
            cluster_path(cluster_id, "resource-classes"),
            json=read_manifest(file),
        )
    emit_change(created, f"Created class {created['name']} ({created['id']}).")


@classes_group.command("update")
@cluster_argument
@click.argument("class_id")
@file_option
@click.pass_obj
def classes_update(
    settings: Settings, cluster_id: str, class_id: str, file: Path
) -> None:
    """Update a resource class from a manifest file (-f) containing the fields to change."""
    with arena(settings) as client:
        updated = client.request(
            "PATCH",
            cluster_path(cluster_id, "resource-classes", segment(class_id)),
            json=read_manifest(file),
        )
    emit_change(updated, f"Updated class {updated['name']} ({updated['id']}).")


@classes_group.command("archive")
@cluster_argument
@click.argument("class_id")
@yes_option
@click.pass_obj
def classes_archive(
    settings: Settings, cluster_id: str, class_id: str, yes: bool
) -> None:
    """Archive a resource class so no new workloads are scheduled on it."""
    confirm(f"Archive resource class {class_id}?", yes)
    with arena(settings) as client:
        client.request(
            "DELETE", cluster_path(cluster_id, "resource-classes", segment(class_id))
        )
    emit_done(f"Archived {class_id}.", archived=class_id)


@clusters_group.group("regions")
def regions_group() -> None:
    """Manage cloud regions detected for a cluster. Jobs are scheduled only in enabled regions, and at least one region must remain enabled."""


@regions_group.command("list")
@cluster_argument
@click.pass_obj
def regions_list(settings: Settings, cluster_id: str) -> None:
    """List regions for CLUSTER and their enabled status.

    A Quota value of "none" indicates the cloud account has no quota for the
    cluster's machine types in that region. Arena keeps these regions disabled
    until quota is available unless you enable them manually.
    """
    with arena(settings) as client:
        view = client.request("GET", cluster_path(cluster_id, "regions"))
    emit_rows(
        view,
        view["regions"],
        {
            "Region": lambda region: region["region"],
            "On": lambda region: yes(region["enabled"]),
            "Quota": lambda region: "none" if region["noQuota"] else "",
            "Detected": lambda region: moment(region["detectedAt"]),
        },
    )


@regions_group.command("enable")
@cluster_argument
@click.argument("region")
@click.pass_obj
def regions_enable(settings: Settings, cluster_id: str, region: str) -> None:
    """Enable REGION so new jobs can be scheduled there."""
    view = set_region(settings, cluster_id, region, enabled=True)
    if any(row["region"] == region and row["noQuota"] for row in view["regions"]):
        error_console.print(
            f"Warning: {region} is enabled, but the cloud account has no quota "
            "for this cluster's machine types in that region. Jobs will not be "
            "scheduled there until the quota is increased."
        )
    emit_change(view, f"Enabled region {region}.")


@regions_group.command("disable")
@cluster_argument
@click.argument("region")
@click.pass_obj
def regions_disable(settings: Settings, cluster_id: str, region: str) -> None:
    """Disable REGION for new jobs; running jobs continue until completion."""
    view = set_region(settings, cluster_id, region, enabled=False)
    emit_change(view, f"Disabled region {region}.")


def set_region(settings: Settings, cluster_id: str, region: str, enabled: bool) -> dict:
    """Switch one of a cluster's regions on or off.

    :param settings: The root options.
    :param cluster_id: The cluster's id.
    :param region: The region.
    :param enabled: On or off.
    :return: The cluster's regions after the change.
    """
    with arena(settings) as client:
        return client.request(
            "PATCH",
            cluster_path(cluster_id, "regions", segment(region)),
            json={"enabled": enabled},
        )


@clusters_group.command("preflight")
@kube_target_options
@click.option(
    "--reinstall",
    is_flag=True,
    help=(
        "Treat this cluster's existing operator release as an in-place reinstall "
        "rather than a conflicting agent."
    ),
)
@click.option(
    "--storage-class",
    default=None,
    help=(
        "StorageClass for the training data disk "
        "(defaults to the cluster's default StorageClass)."
    ),
)
def cluster_preflight(
    kubeconfig: Path | None,
    kube_context: str | None,
    reinstall: bool,
    storage_class: str | None,
) -> None:
    """Check that a Kubernetes cluster can run the Arena operator.

    Read-only: changes nothing in Arena or the cluster. Exits non-zero when a
    check fails.
    """
    with kube_target(kubeconfig, kube_context) as target:
        checks = run_preflight(
            target.kubeconfig,
            AGENT_NAMESPACE,
            AGENT_RELEASE if reinstall else None,
            storage_class,
        )
    if json_output_enabled():
        report = preflight_report(
            target.context, target.server, target.cluster_uid, checks
        )
        click.echo(json.dumps(report))
        if any_failed(checks):
            raise click.exceptions.Exit(1)
        return
    echo_checks(checks)
    require_passed(checks)


@clusters_group.command("connect")
@file_option
@sandbox_registry_option
@sandbox_push_secret_option
@kube_target_options
@registry_override_option
@wait_option
@yes_option
@click.pass_obj
def cluster_connect(
    settings: Settings,
    file: Path,
    sandbox_registry: str | None,
    sandbox_push_secret_name: str | None,
    kubeconfig: Path | None,
    kube_context: str | None,
    registry_override: str | None,
    wait_timeout: float,
    yes: bool,
) -> None:
    """Run preflight checks, register a Kubernetes cluster from -f, install the operator, and wait for it to connect.

    The manifest file (-f) specifies the cluster name, storage, and ingress
    settings. Arena records the Kubernetes cluster's identity and rejects
    tokens or installs targeting any other cluster.
    """
    body = merge(
        read_manifest(file),
        {
            "sandboxRegistry": sandbox_registry,
            "sandboxPushSecretName": sandbox_push_secret_name,
        },
    )
    require_install_tools()
    with kube_target(kubeconfig, kube_context) as target:
        disk = body.get("trainingDataDisk") or {}
        checks = run_preflight(
            target.kubeconfig, AGENT_NAMESPACE, None, disk.get("storageClassName")
        )
        echo_checks(checks)
        require_passed(checks)
        with arena(settings) as client:
            registered = client.request(
                "POST",
                "clusters",
                json={**body, "kubeSystemUid": target.cluster_uid},
                min_timeout=REGISTRY_LOGIN_TIMEOUT_SECONDS,
            )
            cluster_id = registered["cluster"]["id"]
            console.print(f"Registered cluster {cluster_id}.")
            try:
                install_with(
                    client,
                    cluster_id,
                    registered["install"],
                    target.kubeconfig,
                    registry_override,
                )
                cluster = wait_until_connected(client, cluster_id, wait_timeout)
            except (ArenaError, click.ClickException):
                echo_storage_notice(registered["cluster"])
                error_console.print(
                    f"Cluster {cluster_id} is registered. Fix the error, then run "
                    f"'arena clusters reconnect {cluster_id}'."
                )
                raise
            print_text(f"Cluster {cluster['name']} is {cluster['status']}.")
            echo_storage_notice(cluster)
            offer_suggested_classes(client, cluster_id, yes, is_interactive())
            print_open(client, "compute")


@clusters_group.command("upgrade")
@cluster_argument
@click.option(
    "--rbac-applied",
    is_flag=True,
    help=(
        "Confirm that a cluster admin has applied the updated RBAC manifest "
        "('arena clusters rbac')."
    ),
)
@yes_option
@click.pass_obj
def cluster_upgrade(
    settings: Settings, cluster_id: str, rbac_applied: bool, yes: bool
) -> None:
    """Trigger the operator's in-cluster upgrade Job to install the approved release.

    For Arena-provisioned AWS clusters running Cilium agents older than the
    version pinned by this CLI, this command first upgrades Cilium and
    restarts agents one node at a time, verifying network policy on each node
    before proceeding. That step requires AWS credentials for the cluster's
    account, kubectl, and Helm (as with 'create'). If a node fails
    verification, remaining nodes keep their existing agents until you rerun
    the command. Both Cilium restarts and operator upgrades require all active
    runs and deployments to finish first.
    """
    path = cluster_path(cluster_id, "operator-upgrade")
    with arena(settings) as client:
        view = client.request("GET", path)
        step = upgrade_step(view, rbac_applied)

        def ask_to_restart_cilium(question: str) -> None:
            if view["liveWork"]:
                raise click.ClickException(CILIUM_LIVE_WORK)
            confirm(question, yes)

        # Before RBAC is applied the command stops; the run after it upgrades Cilium.
        if step != "rbac":
            run_cni_upgrade(client, cluster_id, ask_to_restart_cilium)
        reported = (view.get("reported") or {}).get("chart_version")
        target = view["target"].get("chart_version")
        if step == "current" and json_output_enabled():
            emit_result(view)
            return
        if step == "current" and reported == target:
            print_text(f"The operator is already running chart {target}.")
            return
        if step == "current":
            msg = (
                f"The operator reports chart {reported or 'none'}; the approved chart "
                f"is {target}. The in-cluster upgrade Job cannot install this release "
                "(the operator has not reported yet, upgrades are managed by GitOps, "
                "or the chart predates the upgrade Job or relabels RBAC). Have a "
                "cluster admin upgrade it with Helm."
            )
            raise click.ClickException(printable(msg))
        if not json_output_enabled():
            print_text(f"Operator chart {reported} -> {target}")
            for role in view.get("rbacDiff", []):
                # Arena releases from before role kinds send ClusterRoles only.
                kind = role.get("kind", "ClusterRole")
                print_text(
                    f"RBAC {role['clusterRole']} {kind}: "
                    f"+{len(role['added'])} -{len(role['removed'])} grants"
                )
        if step == "rbac":
            msg = (
                "This release changes the upgrader's ClusterRole or Role, which the "
                "upgrade Job cannot grant itself. Have a cluster admin apply the "
                f"manifest from 'arena clusters rbac {cluster_id}', then rerun this "
                "command with --rbac-applied. If an upgrade fails, reapply the RBAC "
                "manifest before retrying."
            )
            raise click.ClickException(msg)
        if view.get("liveWork") and not json_output_enabled():
            console.print(
                "Active workloads are running on this cluster. Arena will reject the "
                "upgrade until all training runs, evaluations, deployments, and "
                "dataset imports have finished."
            )
        confirm(f"Upgrade the operator on cluster {cluster_id}?", yes)
        body = {"rbacApplied": True} if rbac_applied else {}
        ref = click.get_current_context().meta[CLUSTER_REF_META_KEY]
        emit_change(
            client.request("POST", path, json=body),
            f"Requested operator upgrade on {ref} to chart {target}.",
        )


@clusters_group.command("reconnect")
@cluster_argument
@kube_target_options
@registry_override_option
@wait_option
@yes_option
@click.pass_obj
def cluster_reconnect(
    settings: Settings,
    cluster_id: str,
    kubeconfig: Path | None,
    kube_context: str | None,
    registry_override: str | None,
    wait_timeout: float,
    yes: bool,
) -> None:
    """Reinstall the operator with a new enrollment token and revoke previous tokens.

    Use this if the operator lost its credential or after re-enabling a cluster.
    """
    confirm(
        f"Revoke existing tokens for cluster {cluster_id} and reinstall its operator with a new token?",
        yes,
    )
    require_install_tools()
    with kube_target(kubeconfig, kube_context) as target, arena(settings) as client:
        # Arena replaces the tokens in one step, after checking the Kubernetes
        # cluster; the wait counts only the operator that traded the new token.
        reinstalled = client.request(
            "POST",
            cluster_path(cluster_id, "reinstall"),
            params={"kubeSystemUid": target.cluster_uid},
            min_timeout=REGISTRY_LOGIN_TIMEOUT_SECONDS,
        )
        install_with(
            client,
            cluster_id,
            reinstalled["install"],
            target.kubeconfig,
            registry_override,
        )
        cluster = wait_until_connected(
            client,
            cluster_id,
            wait_timeout,
            token_id=reinstalled["enrollmentToken"]["id"],
        )
    print_text(f"Cluster {cluster['name']} is {cluster['status']}.")


@clusters_group.command("bootstrap-aws-provisioner")
@click.option("--account-id", required=True, help="The 12-digit AWS account to set up.")
@click.option(
    "--region", required=True, help="Default region for the local byoc profile."
)
@yes_option
def cluster_bootstrap_aws(account_id: str, region: str, yes: bool) -> None:
    """Set up the optional shared AWS provisioner user and the local byoc profile."""
    if not re.fullmatch(AWS_ACCOUNT_ID_PATTERN, account_id):
        msg = "Use a 12-digit AWS account ID."
        raise click.BadParameter(msg, param_hint="--account-id")
    scope = (
        f"In AWS account {account_id}, this updates the shared {PROVISIONER_USER} "
        f"IAM user and its {PROVISIONER_POLICY} inline policy. It may create an "
        f"access key and write the local AWS CLI profile {PROVISIONER_PROFILE}."
    )
    click.echo(scope, err=True)
    confirm("Set up the shared AWS provisioner?", yes)
    bootstrap_provisioner(account_id, region)


def _azure_id(value: str, flag: str) -> str:
    try:
        return azure_id(value.strip().lower())
    except ValueError as exc:
        msg = "Use a hyphenated UUID."
        raise click.BadParameter(msg, param_hint=flag) from exc


@clusters_group.command(
    "bootstrap-azure-provisioner",
    hidden=not CLUSTER_DEFAULTS.providers["azure"].offered,
)
@click.option("--subscription-id", required=True, help="Azure subscription to set up.")
@click.option("--tenant-id", required=True, help="Entra tenant of the subscription.")
@yes_option
def cluster_bootstrap_azure(subscription_id: str, tenant_id: str, yes: bool) -> None:
    """Register Azure resource providers and set up the cluster installer role."""
    subscription_id = _azure_id(subscription_id, "--subscription-id")
    tenant_id = _azure_id(tenant_id, "--tenant-id")
    click.echo(
        f"In Azure subscription {subscription_id} (tenant {tenant_id}), this will "
        f"register missing providers ({', '.join(azure_provisioner.PROVIDERS)}) "
        f"and create or update the {azure_provisioner.role_name(subscription_id)} role. "
        "This role can grant roles across the subscription. Assign it only to "
        "trusted installers in a dedicated subscription.",
        err=True,
    )
    confirm("Set up the Azure installer role?", yes)
    azure_provisioner.bootstrap_provisioner(subscription_id, tenant_id)


@clusters_group.command("create")
@cluster_argument
@output_dir_option
@module_options
@wait_option
@yes_option
@click.pass_obj
def cluster_create(
    settings: Settings,
    cluster_id: str,
    output_dir: Path | None,
    module_version: str | None,
    module_catalog_url: str | None,
    module_catalog_public_key: str | None,
    wait_timeout: float,
    yes: bool,
) -> None:
    """Provision a registered cloud cluster with Terraform and connect it to Arena.

    Requires active authentication to Arena and the target cloud account.
    Creates the cluster with Terraform, installs the Arena operator and edge,
    and waits for the operator to connect. The edge runs on a single node with
    a public IP address (see 'register' for provider.edgeSourceRanges);
    training-only clusters do not create an edge node. Rerunning resumes
    provisioning; on an already connected cluster, it updates the edge node
    and edge installation while preserving the operator credential. Any module
    version change is shown in the confirmation prompt. Automatic module
    upgrades abort if the Terraform plan deletes or replaces resources; pass
    --module-version to apply such a plan explicitly.
    """
    ask = must_ask(yes, f"Create cluster {cluster_id} in your cloud account?")
    modules = ModuleSource(
        module_version, module_catalog_url, module_catalog_public_key
    )
    with arena(settings) as client:
        run_cluster_create(client, cluster_id, output_dir, modules, wait_timeout, ask)


@clusters_group.command("outputs")
@cluster_argument
@click.option(
    "--state-dir",
    type=click.Path(file_okay=False, path_type=Path),
    default=None,
    help="Terraform state directory; default: ./arena-cluster-NAME/terraform.",
)
@module_options
@click.pass_obj
def cluster_outputs(
    settings: Settings,
    cluster_id: str,
    state_dir: Path | None,
    module_version: str | None,
    module_catalog_url: str | None,
    module_catalog_public_key: str | None,
) -> None:
    """Show Terraform outputs for an Arena-provisioned cluster, reading its spec from Arena."""
    modules = ModuleSource(
        module_version, module_catalog_url, module_catalog_public_key
    )
    with arena(settings) as client:
        run_cluster_outputs(client, cluster_id, state_dir, modules)


@clusters_group.command("reservations")
@cluster_argument
@file_option
@yes_option
@click.pass_obj
def cluster_reservations(
    settings: Settings, cluster_id: str, file: Path, yes: bool
) -> None:
    """Configure GPU reservations for an Arena-provisioned cluster from a manifest file (-f)."""
    body = read_manifest(file)
    confirm(
        f"Update GPU reservations for cluster {cluster_id}? Your cloud provider may bill for reserved capacity.",
        yes,
    )
    call(
        settings,
        "PUT",
        cluster_path(cluster_id, "provision", "reservations"),
        json=body,
    )


def destroy_retry_command(
    cluster_id: str,
    delete_storage: bool,
    output_dir: Path | None,
    yes: bool,
) -> str:
    """Format the ``arena clusters destroy`` command to rerun after an interrupt."""
    parts = ["arena", "clusters", "destroy", cluster_id]
    if delete_storage:
        parts.append("--delete-storage")
    if output_dir is not None:
        parts.extend(["--output-dir", str(output_dir)])
    if yes:
        parts.append("--yes")
    return shlex.join(parts)


def destroy_interrupted_message(command: str) -> str:
    """Explain how to finish a cluster deletion after Ctrl-C."""
    return (
        "The deletion stopped before it finished, and your cloud may still be "
        "deleting resources.\n"
        "Arena checks whether it needs to save state first. "
        "Run the same command again to finish:\n"
        f"  {command}\n"
        "Add any other options you used.\n"
        "If that reports a locked state, check that nobody else is changing this "
        "cluster before you unlock it."
    )


@clusters_group.command("destroy")
@cluster_argument
@click.option(
    "--delete-storage",
    is_flag=True,
    help=(
        "Also force-delete the cluster's storage: data bucket (datasets, "
        "metrics, and checkpoints), storage IAM resources, and Terraform state "
        "bucket. Lists items in the bucket, deletes them along with the bucket, "
        "and removes the cluster from Arena."
    ),
)
@output_dir_option
@module_options
@yes_option
@click.pass_obj
def cluster_destroy(
    settings: Settings,
    cluster_id: str,
    delete_storage: bool,
    output_dir: Path | None,
    module_version: str | None,
    module_catalog_url: str | None,
    module_catalog_public_key: str | None,
    yes: bool,
) -> None:
    """Destroy an Arena-provisioned cloud cluster, reading its spec from Arena.

    Requires active authentication to Arena and the target cloud account, and
    can be run from any directory (working files are stored in --output-dir,
    matching 'create'). Aborts if any job VMs are still running. Disables the
    cluster in Arena before teardown and marks it as Destroyed (storage kept).
    The data bucket and Terraform state bucket are retained unless
    --delete-storage is passed, which lists stored items, deletes them with
    the buckets after confirmation, and removes the cluster from Arena. Can be
    run before or after 'arena clusters remove'.
    """
    ask = must_ask(yes, f"Destroy cluster {cluster_id} in your cloud account?")
    modules = ModuleSource(
        module_version, module_catalog_url, module_catalog_public_key
    )
    retry = destroy_retry_command(cluster_id, delete_storage, output_dir, yes)
    try:
        with arena(settings) as client:
            run_cluster_destroy(
                client, cluster_id, output_dir, delete_storage, modules, ask
            )
    except KeyboardInterrupt as exc:
        click.echo(destroy_interrupted_message(retry), err=True)
        raise click.exceptions.Exit(1) from exc
