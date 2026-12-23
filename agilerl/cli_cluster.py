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
from agilerl.byoc.provisioning.providers.aws.provisioner import (
    PROVISIONER_POLICY,
    PROVISIONER_PROFILE,
    PROVISIONER_USER,
    bootstrap_provisioner,
)
from agilerl.byoc.provisioning.providers.aws.spec import AWS_ACCOUNT_ID_PATTERN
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
from agilerl.formatting import moment, yes
from agilerl.manifest_flags import merge
from agilerl.output import (
    emit_change,
    emit_done,
    emit_lines,
    emit_result,
    emit_rows,
    json_output_enabled,
)

CLUSTER_SECTIONS = (
    ("Connect a cluster", ("preflight", "connect", "register", "create")),
    (
        "See and change",
        ("list", "show", "health", "providers", "update", "classes", "regions"),
    ),
    ("Operator", ("upgrade", "reconnect", "credential", "rbac")),
    ("Stop", ("disable", "enable", "remove")),
    (
        "Cloud clusters Arena creates",
        ("outputs", "reservations", "destroy", "bootstrap-aws-provisioner"),
    ),
)
DEFAULT_WAIT_SECONDS = 900.0
CILIUM_LIVE_WORK = (
    "Training runs, evaluations, deployments or dataset imports are live on this "
    "cluster. Upgrade its Cilium and operator once they have ended."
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
            "Mirror registry the cluster pulls every Arena image from, such as "
            "registry.example.com/arena, for an air-gapped or mirrored cluster. "
            "Arena sets it for the operator, edge and telemetry."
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
        help="Base URL of the signed Terraform module catalog; default: the modules in this CLI.",
    )(func)
    return click.option(
        "--module-version",
        default=None,
        help="Terraform module release to run. Upgrades a cluster that already has a pin.",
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
            "Repository in your own registry the cluster pushes pip and upload "
            "environments' sandbox images to; needs the push Secret named at register."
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
            "Secret in the agent namespace that logs in to --sandbox-registry; "
            "fixed at register."
        ),
    )(func)


@click.group("clusters", cls=SectionedGroup, sections=CLUSTER_SECTIONS)
def clusters_group() -> None:
    """Your organization's own clusters (Enterprise)."""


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
    """Show one cluster, with the health checks that aren't OK."""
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
    """List the clouds Arena creates clusters in, with their regions."""
    with arena(settings) as client:
        providers = client.request("GET", "clusters/providers")
    emit_rows(
        providers,
        providers,
        {
            "Cloud": lambda option: option["provider"],
            "Regions": lambda option: ", ".join(r["name"] for r in option["regions"]),
            "Default machine": lambda option: option["defaultGpuInstanceType"],
        },
    )


@clusters_group.command("register")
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
    """Register a cluster from -f, a file with Arena's register body.

    The body names the cluster and its storage and ingress, or a provider
    (nebius, aws, gcp) for a cluster Arena creates; then run the command the
    response shows. A created cluster's edge node admits calls to its
    deployments from anyone, each with an agent key; to narrow that, list
    up to 25 IPv4 ranges under provider.edgeSourceRanges (e.g.
    ["203.0.113.0/24"]). A cluster you run yourself is registered but not
    installed: 'arena clusters reconnect ID' installs it, and 'arena clusters
    connect' registers and installs in one go. The install commands obtain
    their own credentials.
    """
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
            f"Create it in your cloud with 'arena clusters create {cluster_id}'.",
            err=json_output_enabled(),
        )
        return
    click.echo(
        f"Cluster {cluster_id} is registered but not installed. Install its operator "
        f"with 'arena clusters reconnect {cluster_id}', or Reinstall cluster operator "
        "in the web app. Next time, 'arena clusters connect' registers and installs "
        "in one go.",
        err=json_output_enabled(),
    )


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
    """Change a cluster's settings from -f, the fields to change, and the flags given.

    --sandbox-registry "" clears the registry.
    """
    if file is None and sandbox_registry is None:
        msg = "Give -f with the fields to change, --sandbox-registry, or both."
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
            soft_wrap=True,
        )


@clusters_group.command("remove")
@cluster_argument
@click.option(
    "--abandon-storage",
    is_flag=True,
    help="Remove a cluster you can't reach, leaving its files in the bucket "
    "and abandoning the items stored there.",
)
@click.option(
    "--confirm-name",
    help="With --abandon-storage: the cluster's name. Asked for when not given.",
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
    """Remove a cluster from Arena; its operator cleans up its job namespaces first."""
    confirm(f"Remove cluster {cluster_id} from Arena?", yes)
    params = None
    with arena(settings) as client:
        if abandon_storage:
            # --yes alone never confirms: the name does.
            if confirm_name is None:
                name = client.request("GET", cluster_path(cluster_id))["name"]
                confirm_name = click.prompt(
                    f"Its stored items are abandoned. Type the cluster name ({name})",
                    err=True,
                )
            params = {"abandonStorage": "true", "confirmName": confirm_name}
        removed = client.request("DELETE", cluster_path(cluster_id), params=params)
    if json_output_enabled():
        emit_result(removed)
        return
    # The operator never uninstalls itself.
    uninstall = (
        f"helm uninstall {AGENT_RELEASE} --namespace {AGENT_NAMESPACE}, or, for a "
        f"cluster Arena created, arena clusters destroy {cluster_id}"
    )
    if removed["outcome"] == "deregistering":
        console.print(
            "The operator is removing its job namespaces; then the cluster leaves "
            f"Arena. After that, uninstall the operator: {uninstall}"
        )
    else:
        console.print(
            "Removed. The operator could not clean up, so uninstall it yourself: "
            f"{uninstall}"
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
    """Stop sending work to a cluster, and revoke its tokens."""
    confirm(f"Stop sending work to cluster {cluster_id}?", yes)
    with arena(settings) as client:
        cluster = client.request("POST", cluster_path(cluster_id, "disable"))
    emit_change(cluster, f"Disabled {cluster['name']}.")


@clusters_group.command("enable")
@cluster_argument
@click.pass_obj
def cluster_enable(settings: Settings, cluster_id: str) -> None:
    """Send work to a disabled cluster again; then run 'arena clusters reconnect'."""
    with arena(settings) as client:
        cluster = client.request("POST", cluster_path(cluster_id, "enable"))
    name = cluster["name"]
    emit_change(
        cluster,
        f"Enabled {name}. Next: arena clusters reconnect {shlex.quote(name)}",
    )


@clusters_group.group("credential")
def credential_group() -> None:
    """The operator's own credential."""


@credential_group.command("renew")
@cluster_argument
@yes_option
@click.pass_obj
def credential_renew(settings: Settings, cluster_id: str, yes: bool) -> None:
    """Have the operator swap its credential for a new one on its next poll."""
    confirm(
        f"Renew {cluster_id}'s operator credential? The operator swaps it on its next poll.",
        yes,
    )
    with arena(settings) as client:
        cluster = client.request(
            "POST", cluster_path(cluster_id, "credential", "renewal")
        )
    if json_output_enabled():
        emit_result(cluster)
        return
    console.print(
        f"Cluster {cluster['name']}'s operator renews its credential on its next poll."
    )


@clusters_group.command("rbac")
@cluster_argument
@click.pass_obj
def cluster_rbac(settings: Settings, cluster_id: str) -> None:
    """Print the operator's RBAC manifest, to apply with kubectl."""
    with arena(settings) as client:
        click.echo(
            client.request("GET", cluster_path(cluster_id, "operator-rbac-manifest")),
            nl=False,
        )


@clusters_group.group("classes")
def classes_group() -> None:
    """A cluster's resource classes: the machine shapes work is placed on."""


@classes_group.command("list")
@cluster_argument
@click.pass_obj
def classes_list(settings: Settings, cluster_id: str) -> None:
    """List a cluster's resource classes."""
    with arena(settings) as client:
        classes = client.request("GET", cluster_path(cluster_id, "resource-classes"))
    emit_rows(classes, classes, {**CLUSTER_CLASS_COLUMNS, "ID": lambda cls: cls["id"]})


@classes_group.command("suggested")
@cluster_argument
@click.pass_obj
def classes_suggested(settings: Settings, cluster_id: str) -> None:
    """Show the classes Arena suggests from the operator's node report."""
    with arena(settings) as client:
        suggested = client.request(
            "GET", cluster_path(cluster_id, "resource-classes", "suggested")
        )
    emit_rows(suggested, suggested["suggestions"], CLUSTER_CLASS_COLUMNS)
    if json_output_enabled():
        return
    unmatched = ", ".join(cls["name"] for cls in suggested["classesWithoutNodes"])
    if unmatched:
        click.echo(f"No node matches: {unmatched}.")
    if suggested["needsOperatorUpgrade"]:
        click.echo(
            "Upgrade the operator first, so it reports its nodes: "
            f"arena clusters upgrade {cluster_id}"
        )


@classes_group.command("create")
@cluster_argument
@file_option
@click.pass_obj
def classes_create(settings: Settings, cluster_id: str, file: Path) -> None:
    """Create a resource class from -f, Arena's class body."""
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
    """Change a resource class from -f, the fields to change."""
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
    """Archive a resource class: nothing new is placed on it."""
    confirm(f"Archive resource class {class_id}?", yes)
    with arena(settings) as client:
        client.request(
            "DELETE", cluster_path(cluster_id, "resource-classes", segment(class_id))
        )
    emit_done(f"Archived {class_id}.", archived=class_id)


@clusters_group.group("regions")
def regions_group() -> None:
    """The regions Arena detected in a cluster's cloud account. Jobs on the cluster go only to regions that are on, and at least one stays on."""


@regions_group.command("list")
@cluster_argument
@click.pass_obj
def regions_list(settings: Settings, cluster_id: str) -> None:
    """List CLUSTER's regions and whether each is on.

    A quota of none marks a region where the cloud account has no quota for the
    cluster's machines: Arena keeps it off until quota appears, unless you
    switch it yourself.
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
    """Switch REGION on: new jobs may go there."""
    view = set_region(settings, cluster_id, region, enabled=True)
    if any(row["region"] == region and row["noQuota"] for row in view["regions"]):
        error_console.print(
            f"Warning: {region} is on, but the cloud account has no quota "
            "there for this cluster's machines: jobs won't be placed there until "
            "the quota is raised."
        )
    emit_change(view, f"{region} is on.")


@regions_group.command("disable")
@cluster_argument
@click.argument("region")
@click.pass_obj
def regions_disable(settings: Settings, cluster_id: str, region: str) -> None:
    """Switch REGION off: it takes no new jobs; jobs running there finish."""
    view = set_region(settings, cluster_id, region, enabled=False)
    emit_change(view, f"{region} is off.")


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
    help="The cluster already runs this cluster's operator, which is not a second one.",
)
@click.option(
    "--storage-class",
    default=None,
    help="StorageClass for the training data disk; default: the cluster's default.",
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
    """Check a Kubernetes cluster, register it from -f, install the operator and wait for it.

    -f holds Arena's register body: the cluster's name, storage and ingress.
    Arena records the Kubernetes cluster's identity and refuses tokens and
    installs for any other.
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
            console.print(f"Cluster {cluster['name']} is {cluster['status']}.")
            echo_storage_notice(cluster)
            offer_suggested_classes(client, cluster_id, yes, is_interactive())


@clusters_group.command("upgrade")
@cluster_argument
@click.option(
    "--rbac-applied",
    is_flag=True,
    help="A cluster admin has applied the new RBAC ('arena clusters rbac').",
)
@yes_option
@click.pass_obj
def cluster_upgrade(
    settings: Settings, cluster_id: str, rbac_applied: bool, yes: bool
) -> None:
    """Ask the operator's in-cluster upgrade Job to install the release staff approved.

    On a cluster Arena created in AWS whose operator reports Cilium agents
    older than the release this CLI pins, it first upgrades Cilium and restarts
    its agents one node at a time, checking each node's network policy before
    the next. Only then does it need you signed in to the cluster's AWS account,
    with kubectl and Helm, as for create. If a node fails the check, the rest
    keep their old agents until you run it again. Like the operator, Cilium
    restarts only once the cluster's runs and deployments have ended.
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
            console.print(f"The operator already runs chart {target}.")
            return
        if step == "current":
            msg = (
                f"The operator reports chart {reported or 'nothing yet'}; the approved "
                f"chart is {target}. Its upgrade Job can't install this one (no report "
                "yet, a GitOps tool owns upgrades, or the chart predates the Job or "
                "relabels RBAC): a cluster admin upgrades it with Helm."
            )
            raise click.ClickException(msg)
        if not json_output_enabled():
            console.print(f"Operator chart {reported} -> {target}")
            for role in view.get("rbacDiff", []):
                # Arena releases from before role kinds send ClusterRoles only.
                kind = role.get("kind", "ClusterRole")
                console.print(
                    f"RBAC {role['clusterRole']} {kind}: "
                    f"+{len(role['added'])} -{len(role['removed'])} grants"
                )
        if step == "rbac":
            msg = (
                "This release changes the upgrader's ClusterRole or the upgrader's "
                "Role, which the upgrade can't grant itself. Have a cluster admin "
                f"apply 'arena clusters rbac {cluster_id}', then run this again with "
                "--rbac-applied. If an upgrade fails, apply it again before you retry."
            )
            raise click.ClickException(msg)
        if view.get("liveWork") and not json_output_enabled():
            console.print(
                "Work is live on the cluster: Arena refuses the upgrade until its "
                "training runs, evaluations, deployments and dataset imports end."
            )
        confirm(f"Upgrade the operator on cluster {cluster_id}?", yes)
        body = {"rbacApplied": True} if rbac_applied else {}
        ref = click.get_current_context().meta[CLUSTER_REF_META_KEY]
        emit_change(
            client.request("POST", path, json=body),
            f"Asked the operator on {ref} to upgrade to chart {target}.",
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
    """Reinstall the operator with a new enrollment token, revoking its old ones.

    For an operator that lost its credential, or a cluster enabled again.
    """
    confirm(
        f"Revoke cluster {cluster_id}'s tokens and reinstall its operator with a new one?",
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
    console.print(f"Cluster {cluster['name']} is {cluster['status']}.")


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
    """Create a cluster you registered with a cloud provider, and connect it.

    Run it signed in to Arena and to the cloud account the cluster is for.
    It creates the cluster with Terraform, installs the Arena operator and
    its edge, and waits for the cluster to connect. The edge runs on one node
    with a public address (see register's provider.edgeSourceRanges); a
    training cluster gets none. Running it again resumes, and on a connected
    cluster it brings the edge node and the edge up to date; the operator
    keeps its credential. The question names any cluster module change. An
    upgrade it chooses itself stops before a plan that deletes or replaces a
    resource; --module-version applies one.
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
    """Show the Terraform outputs of a cluster 'create' made, reading its spec from Arena."""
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
    """Set the GPU reservations a cluster Arena creates uses, from -f, Arena's reservations body."""
    body = read_manifest(file)
    confirm(
        f"Change cluster {cluster_id}'s GPU reservations? Your cloud may bill for them.",
        yes,
    )
    call(
        settings,
        "PUT",
        cluster_path(cluster_id, "provision", "reservations"),
        json=body,
    )


@clusters_group.command("destroy")
@cluster_argument
@click.option(
    "--delete-storage",
    is_flag=True,
    help=(
        "Also force-delete the cluster's storage: the data bucket (datasets, "
        "metrics and checkpoints), its IAM and the Terraform state bucket. "
        "Lists the items the bucket holds and deletes them with it, then "
        "removes the cluster from Arena."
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
    """Destroy a cluster 'create' made in your cloud, reading its spec from Arena.

    Run it signed in to Arena and to the cloud account, from any folder; it
    keeps its working files in --output-dir, as create does. It refuses
    while the cluster's job VMs remain. It disables the cluster in Arena
    before deleting anything, and Arena then shows it as Destroyed
    (storage kept). The data bucket and the Terraform state bucket are kept
    unless you pass --delete-storage, which lists what the bucket holds,
    deletes it with the bucket once you confirm, and removes the cluster
    from Arena. It works before or after 'arena clusters remove' takes the
    cluster out of Arena.
    """
    ask = must_ask(yes, f"Destroy cluster {cluster_id} in your cloud account?")
    modules = ModuleSource(
        module_version, module_catalog_url, module_catalog_public_key
    )
    with arena(settings) as client:
        run_cluster_destroy(
            client, cluster_id, output_dir, delete_storage, modules, ask
        )
