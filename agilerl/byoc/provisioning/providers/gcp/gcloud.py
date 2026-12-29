# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""The Google Cloud CLI calls GCP provisioning makes.

They check the login, manage the Terraform state bucket and write the agent
host's kubeconfig.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path

import click

from agilerl.byoc.provisioning.providers.base import (
    job_inventory_access,
    owns_job_machine,
    run_with_region_progress,
)
from agilerl.byoc.provisioning.spec import ClusterSpec

GcloudRun = Callable[..., subprocess.CompletedProcess[str]]
ConfirmFn = Callable[[str], bool]
AUTH_PLUGIN = "gke-gcloud-auth-plugin"
# The label the provisioner puts on its VMs, holding its name prefix.
PROVISIONER_LABEL = "arena-provisioner"


def gcloud_executable() -> str:
    """Return the ``gcloud`` path, or fail when it is not on PATH."""
    executable = shutil.which("gcloud")
    if executable is None:
        msg = "Google Cloud CLI not found. Install it and add gcloud to PATH."
        raise click.ClickException(msg)
    return executable


def require_gcloud_tools() -> None:
    """Fail unless ``gcloud`` and the GKE auth plugin kubectl needs are on PATH."""
    gcloud_executable()
    if shutil.which(AUTH_PLUGIN) is None:
        msg = (
            f"{AUTH_PLUGIN} not found. Install it with "
            f"`gcloud components install {AUTH_PLUGIN}` and run the command again."
        )
        raise click.ClickException(msg)


def run_gcloud(
    args: list[str],
    run: GcloudRun = subprocess.run,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run ``gcloud`` and return the result without checking the exit code."""
    return run(
        [gcloud_executable(), *args],
        check=False,
        capture_output=True,
        text=True,
        env={**os.environ, **env} if env else None,
    )


def _failure(result: subprocess.CompletedProcess[str]) -> str:
    return (result.stderr or result.stdout or "").strip()


def _missing(result: subprocess.CompletedProcess[str]) -> bool:
    detail = _failure(result).lower()
    return any(
        marker in detail for marker in ("404", "not found", "matched no objects")
    )


def run_gcloud_ok(
    args: list[str],
    failure: str,
    run: GcloudRun = subprocess.run,
    allow_missing: bool = False,
) -> subprocess.CompletedProcess[str]:
    """Run ``gcloud`` and raise *failure* with its error unless it succeeds.

    :param allow_missing: Treat "not found" as success, for deletes.
    """
    result = run_gcloud(args, run)
    if result.returncode != 0 and not (allow_missing and _missing(result)):
        msg = f"{failure} {_failure(result)}".strip()
        raise click.ClickException(msg)
    return result


def require_gcloud_login(project_id: str, run: GcloudRun = subprocess.run) -> None:
    """Refuse to provision unless gcloud is signed in and set to *project_id*.

    Terraform signs in with the application default credentials, and the
    gcloud calls with gcloud's own login and project.

    :param project_id: The project the cluster was registered for.
    :param run: Subprocess runner.
    :raises click.ClickException: When either login is missing or gcloud is
        set to another project.
    """
    token = run_gcloud(["auth", "application-default", "print-access-token"], run)
    if token.returncode != 0:
        msg = (
            "GCP Application Default Credentials are not configured. Terraform uses "
            "them to authenticate with GCP; run "
            "`gcloud auth application-default login` and rerun the command."
        )
        raise click.ClickException(msg)
    configured = run_gcloud(["config", "get-value", "project"], run)
    current = configured.stdout.strip() if configured.returncode == 0 else ""
    if current != project_id:
        msg = (
            f"This cluster belongs to GCP project {project_id}, but gcloud is "
            f"configured for {f'project {current}' if current else 'no project'}. "
            f"Run `gcloud config set project {project_id}` and rerun the command."
        )
        raise click.ClickException(msg)


def regions_with_gpu_quota(
    project_id: str, regions: list[str], run: GcloudRun = subprocess.run
) -> list[str]:
    """Return those of *regions* where *project_id* may run GPUs.

    :param project_id: The cluster's project.
    :param regions: The regions to check, in order.
    :param run: Subprocess runner.
    :return: Those with a regional GPU quota (``…_GPUS``) above 0.
    """
    listed = run_gcloud_ok(
        ["compute", "regions", "list", "--project", project_id, "--format=json"],
        f"Could not read GPU quotas for project {project_id}.",
        run,
    )
    quotas = {
        region["name"]: region.get("quotas", []) for region in json.loads(listed.stdout)
    }
    return [
        region
        for region in regions
        if any(
            quota["metric"].endswith("_GPUS") and quota["limit"] > 0
            for quota in quotas.get(region, [])
        )
    ]


def _bucket_url(spec: ClusterSpec) -> str:
    return f"gs://{spec.terraform_state.bucket}"


def state_prefix(spec: ClusterSpec) -> str:
    """Return the GCS backend prefix that holds this cluster's state."""
    return f"clusters/{spec.name}"


def _state_bucket_versioned(spec: ClusterSpec, run: GcloudRun) -> bool | None:
    """Return whether the state bucket keeps versions, or ``None`` when it is missing."""
    result = run_gcloud(
        [
            "storage",
            "buckets",
            "describe",
            _bucket_url(spec),
            "--project",
            spec.gcp_cloud().project_id,
            "--format=value(versioning_enabled)",
        ],
        run,
    )
    if result.returncode == 0:
        return result.stdout.strip().lower() == "true"
    if _missing(result):
        return None
    msg = (
        f"Could not look up Terraform state bucket {spec.terraform_state.bucket!r}. "
        f"{_failure(result)}"
    ).strip()
    raise click.ClickException(msg)


def terraform_state_bucket_exists(
    spec: ClusterSpec, run: GcloudRun = subprocess.run
) -> bool:
    """Return whether the spec's Terraform state bucket exists."""
    return _state_bucket_versioned(spec, run) is not None


def data_bucket_exists(spec: ClusterSpec, run: GcloudRun = subprocess.run) -> bool:
    """Return whether the spec's data bucket exists in its project.

    :param spec: The cluster spec.
    :param run: Runs gcloud.
    :return: Whether it exists.
    :raises click.ClickException: When gcloud doesn't say.
    """
    bucket = spec.arena.storage.bucket
    result = run_gcloud(
        [
            "storage",
            "buckets",
            "describe",
            f"gs://{bucket}",
            "--project",
            spec.gcp_cloud().project_id,
            "--format=value(name)",
        ],
        run,
    )
    if result.returncode == 0:
        return True
    if _missing(result):
        return False
    msg = f"Could not look up data bucket {bucket!r}. {_failure(result)}".strip()
    raise click.ClickException(msg)


def ensure_terraform_state_bucket(
    spec: ClusterSpec,
    create: bool = False,
    prompt: ConfirmFn | None = None,
    run: GcloudRun = subprocess.run,
) -> None:
    """Create the private state bucket unless it exists, and keep it versioned."""
    bucket = spec.terraform_state.bucket
    versioned = _state_bucket_versioned(spec, run)
    if versioned is None:
        if not create and (
            prompt is None
            or not prompt(
                f"Terraform state bucket {bucket!r} does not exist. Create it?"
            )
        ):
            msg = (
                f"Terraform state bucket {bucket!r} is required. "
                "Set terraform_state.create_bucket, pass --create-state-bucket, "
                "or set terraform_state.bucket to an existing bucket."
            )
            raise click.ClickException(msg)
        gcp = spec.gcp_cloud()
        run_gcloud_ok(
            [
                "storage",
                "buckets",
                "create",
                _bucket_url(spec),
                "--project",
                gcp.project_id,
                "--location",
                gcp.region,
                "--uniform-bucket-level-access",
                "--public-access-prevention",
            ],
            f"Could not create Terraform state bucket {bucket!r}.",
            run,
        )
    if not versioned:
        run_gcloud_ok(
            ["storage", "buckets", "update", _bucket_url(spec), "--versioning"],
            f"Could not enable versioning for Terraform state bucket {bucket!r}.",
            run,
        )


def delete_terraform_state_bucket(
    spec: ClusterSpec, run: GcloudRun = subprocess.run
) -> None:
    """Delete the Terraform state bucket and everything in it."""
    run_gcloud_ok(
        ["storage", "rm", "--recursive", _bucket_url(spec)],
        f"Could not delete Terraform state bucket {spec.terraform_state.bucket!r}.",
        run,
        allow_missing=True,
    )


def _listed(kind: str, name_prefix: str) -> str:
    """The gcloud filter that lists *kind* named or, for VMs, labelled with *name_prefix*."""
    named = f"name ~ ^{name_prefix}-"
    if kind == "reservations":
        return named
    return f"{named} OR labels.{PROVISIONER_LABEL}={name_prefix}"


def job_machines(spec: ClusterSpec, run: GcloudRun = subprocess.run) -> list[str]:
    """Return this cluster's job VMs and reservations left in the project.

    The cluster's provisioner names them ``<name prefix>-…`` and labels its
    VMs ``arena-provisioner=<name prefix>``; reservations carry no labels.
    Which count is :func:`owns_job_machine`, so other clusters in the
    project, Arena's own among them, never hold up this cluster's destroy.
    """
    gcp = spec.gcp_cloud()
    machines: list[str] = []
    for kind in ("instances", "reservations"):
        with job_inventory_access(f"compute.{kind}.list"):
            result = run_gcloud_ok(
                [
                    "compute",
                    kind,
                    "list",
                    "--project",
                    gcp.project_id,
                    f"--filter={_listed(kind, gcp.name_prefix)}",
                    "--format=json(name,labels)",
                ],
                f"Could not list job {kind}.",
                run,
            )
        for item in json.loads(result.stdout or "[]"):
            name = str(item["name"])
            owner = (item.get("labels") or {}).get(PROVISIONER_LABEL)
            if owns_job_machine(name, owner, (gcp.name_prefix,)):
                machines.append(name)
    return machines


def _job_routers(
    spec: ClusterSpec, network: str, run: GcloudRun, include_nat: bool = False
) -> list[dict[str, object]]:
    gcp = spec.gcp_cloud()
    result = run_gcloud_ok(
        [
            "compute",
            "routers",
            "list",
            "--project",
            gcp.project_id,
            f"--filter=network ~ /{network}$",
            "--format=json(name,region,nats)"
            if include_nat
            else "--format=json(name,region)",
        ],
        f"Could not list the Cloud Routers on {network}.",
        run,
    )
    return json.loads(result.stdout or "[]")


def job_nat_regions(spec: ClusterSpec, run: GcloudRun = subprocess.run) -> list[str]:
    """Find Cloud NAT on the VPC named by the cluster module."""
    network = f"arena-{spec.name[-8:]}-vpc"
    with job_inventory_access("compute.routers.list"):
        routers = _job_routers(spec, network, run, include_nat=True)
    return [
        str(router["region"]).rsplit("/", 1)[-1]
        for router in routers
        if router.get("nats")
    ]


def delete_job_routers(
    spec: ClusterSpec, network: str, keep: str | None, run: GcloudRun = subprocess.run
) -> None:
    """Delete the Cloud Routers on the cluster's network, all but *keep*.

    The provisioner makes a job region's router for its first job, and
    modules before 2.2.0 made one in every job region, which Terraform has
    since forgotten. Terraform holds neither, and a network with a router on
    it can't be deleted.

    :param network: The cluster's network.
    :param keep: The router Terraform holds, which its destroy deletes.
    """
    gcp = spec.gcp_cloud()
    routers = [
        router
        for router in _job_routers(spec, network, run)
        if str(router["name"]) != keep
    ]

    def delete_router(router: dict[str, object]) -> None:
        name = str(router["name"])
        region = str(router["region"]).rsplit("/", 1)[-1]
        run_gcloud_ok(
            [
                "compute",
                "routers",
                "delete",
                name,
                "--project",
                gcp.project_id,
                "--region",
                region,
                "--quiet",
            ],
            f"Could not delete Cloud Router {name} in {region}.",
            run,
            allow_missing=True,
        )

    run_with_region_progress(
        "Deleting job Cloud Routers",
        routers,
        delete_router,
        label=lambda router: str(router["region"]).rsplit("/", 1)[-1],
    )


def write_kubeconfig(
    cluster_name: str,
    region: str,
    project_id: str,
    kubeconfig_path: Path,
    run: GcloudRun = subprocess.run,
) -> None:
    """Write the agent host's kubeconfig, which reaches it on its DNS endpoint."""
    result = run_gcloud(
        [
            "container",
            "clusters",
            "get-credentials",
            cluster_name,
            "--region",
            region,
            "--project",
            project_id,
            "--dns-endpoint",
        ],
        run,
        env={"KUBECONFIG": str(kubeconfig_path)},
    )
    if result.returncode != 0 or not kubeconfig_path.is_file():
        msg = f"Could not write the GKE kubeconfig. {_failure(result)}"
        raise click.ClickException(msg.strip())
