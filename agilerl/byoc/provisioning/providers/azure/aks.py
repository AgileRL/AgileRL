# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""Validate the AKS outputs before requesting a user kubeconfig."""

from __future__ import annotations

import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import click

from agilerl.byoc.provisioning.module_catalog import AZURE_V1
from agilerl.byoc.provisioning.providers.azure.az import (
    AzureRun,
    ensure_caller_role,
    run_az,
)
from agilerl.byoc.provisioning.providers.azure.resources import group_id
from agilerl.byoc.provisioning.spec import ClusterSpec
from agilerl.byoc.provisioning.terraform import (
    ClusterOutputs,
    absolute_path,
    checked_job_network,
)

REGIONAL_KEYS = frozenset({"subnetId", "networkSecurityGroupId", "vnetCidr"})
HOME_KEYS = REGIONAL_KEYS | {
    "resourceGroup",
    "provisionerClientId",
    "operatorClientId",
    "jobIdentityId",
}


def cluster_id(spec: ClusterSpec) -> str:
    """The only cluster on which this installer may receive access."""
    return f"{group_id(spec, spec.name)}/providers/Microsoft.ContainerService/managedClusters/{spec.name}"


def ensure_caller_cluster_admin(spec: ClusterSpec) -> None:
    """Keep the original creator's access when another installer applies."""
    ensure_caller_role(
        spec.azure_cloud(),
        cluster_id(spec),
        "Azure Kubernetes Service RBAC Cluster Admin",
    )


def _check_fields(
    network: dict[str, object], keys: frozenset[str], prefix: str
) -> None:
    for key in keys:
        value = network[key]
        if not isinstance(value, str) or not value.strip():
            msg = f"Terraform job_network requires a nonblank {key}."
            raise click.ClickException(msg)
        if key in (
            "subnetId",
            "networkSecurityGroupId",
            "jobIdentityId",
        ) and not value.lower().startswith(prefix.lower()):
            msg = f"Terraform job_network {key} is outside the cluster resource group."
            raise click.ClickException(msg)


def job_network(spec: ClusterSpec, value: object) -> dict[str, object]:
    """Check all subnet and identity references and exact regional coverage."""
    azure = spec.azure_cloud()
    prefix = group_id(spec, spec.name) + "/providers/"
    jobs = f"{spec.name}-jobs"
    network = checked_job_network(value, HOME_KEYS, optional=frozenset({"regions"}))
    _check_fields(network, HOME_KEYS, prefix)
    regions = network.get("regions", {})
    if (
        network["resourceGroup"] != jobs
        or not isinstance(regions, dict)
        or set(regions) != set(azure.regions) - {azure.region}
    ):
        msg = "Terraform job_network has the wrong jobs group or regions."
        raise click.ClickException(msg)
    for entry in regions.values():
        region = checked_job_network(entry, REGIONAL_KEYS | {"egress"})
        _check_fields(region, REGIONAL_KEYS, prefix)
        if region["egress"] != {"resourceGroup": jobs}:
            msg = "Terraform job_network has an unexpected egress group."
            raise click.ClickException(msg)
    return network


def _write_kubeconfig(spec: ClusterSpec, output_dir: Path, run: AzureRun) -> Path:
    directory = absolute_path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / "kubeconfig"
    with TemporaryDirectory(dir=directory) as work:
        path = Path(work) / "kubeconfig"
        run_az(
            "aks get-credentials",
            spec.azure_cloud().subscription_id,
            "--resource-group",
            spec.name,
            "--name",
            spec.name,
            "--format",
            "exec",
            "--file",
            str(path),
            run=run,
        )
        try:
            path.chmod(0o600)
            run(
                [
                    "kubelogin",
                    "convert-kubeconfig",
                    "-l",
                    "azurecli",
                    "--kubeconfig",
                    str(path),
                ],
                check=True,
                text=True,
                capture_output=True,
                timeout=60,
            )
            path.chmod(0o600)
            if not path.stat().st_size:
                msg = "kubelogin convert-kubeconfig produced an empty file."
                raise click.ClickException(msg)
            path.replace(target)
        except (OSError, subprocess.SubprocessError) as exc:
            msg = "kubelogin convert-kubeconfig failed. Check the Azure CLI login."
            raise click.ClickException(msg) from exc
    return target


def cluster_outputs(
    values: dict[str, object],
    output_dir: Path,
    run: AzureRun,
    spec: ClusterSpec | None = None,
) -> ClusterOutputs:
    """Bind the module outputs to the registered cluster before using credentials."""
    if spec is None:
        msg = "Azure outputs require the cluster spec."
        raise click.ClickException(msg)
    azure = spec.azure_cloud()
    missing = sorted(
        k
        for k in AZURE_V1.required_outputs
        if not values.get(k) or (isinstance(values[k], str) and not values[k].strip())
    )
    if missing:
        msg = f"Terraform outputs missing required values: {', '.join(missing)}."
        raise click.ClickException(msg)
    expected = {
        "cluster_name": spec.name,
        "resource_group": spec.name,
        "context": spec.name,
        "region": azure.region,
        "subscription_id": azure.subscription_id,
        "storage_bucket": spec.arena.storage.bucket,
        "cluster_id": cluster_id(spec),
        "storage_account": azure.storage_account,
    }
    for key, value in expected.items():
        if values.get(key, value) != value:
            msg = f"Terraform output {key} does not match the registered Azure cluster."
            raise click.ClickException(msg)
    for key in ("filesystem_id", "storage_class_name"):
        item = values.get(key)
        if item is not None and (not isinstance(item, str) or not item.strip()):
            msg = f"Terraform output {key} must be a nonblank string or null."
            raise click.ClickException(msg)
    network = job_network(spec, values["job_network"])
    return ClusterOutputs(
        context=spec.name,
        cluster_name=spec.name,
        kubeconfig_path=_write_kubeconfig(spec, output_dir, run),
        storage_bucket=spec.arena.storage.bucket,
        storage_class_name=values.get("storage_class_name"),
        storage_access_key_id=None,
        storage_secret_access_key=None,
        worker_node_group_ids={},
        job_network=network,
    )
