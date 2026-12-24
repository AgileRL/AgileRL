# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""Nebius object-storage bucket used as the Terraform S3 backend."""

from __future__ import annotations

import json
import os
import re
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import click

from agilerl.byoc.provisioning.providers.base import query_concurrently
from agilerl.byoc.provisioning.providers.nebius.kubeconfig import (
    resolve_kubeconfig_executable,
)
from agilerl.byoc.provisioning.spec import ClusterSpec

NebiusRun = Callable[..., subprocess.CompletedProcess[str]]
ConfirmFn = Callable[[str], bool]

TFSTATE_CREDENTIALS_FILE = "tfstate-credentials.json"
NEBIUS_STORAGE_HOST = re.compile(r"^storage\.(?P<region>[a-z0-9-]+)\.nebius\.cloud$")
DEFAULT_NEBIUS_REGION = "eu-north1"
# Nebius list commands default to 10 items and page with next_page_token.
NEBIUS_LIST_PAGE_SIZE = "100"
# Most list responses carry `items`; group memberships carry `memberships`.
NEBIUS_LIST_ITEM_KEYS = ("items", "memberships")
MISSING_BUCKET_MARKERS = (
    "nosuchbucket",
    "not_found",
    "not found",
    "code = notfound",
    "bucket doesn't exist",
    "bucket does not exist",
)
# The gRPC status the Nebius CLI prints for a resource that does not exist.
# --format sets only the output; errors are always text.
NEBIUS_NOT_FOUND = re.compile(r"\bcode = NotFound\b")
GIB = 1024 * 1024 * 1024
STORAGE_SIZE_QUOTA = "storage.bucket.size.standard"
STATE_BUCKET_MAX_BYTES = GIB
MK8S_CLUSTER_QUOTA = "mk8s.cluster.count"
NON_GPU_VCPU_QUOTA = "compute.instance.non-gpu.vcpu"
NETWORK_SSD_DISK_QUOTA = "compute.disk.size.network-ssd"
# Each bucket policy is one. The state bucket and the data bucket have one each.
STORAGE_ACCESS_POLICY_QUOTA = "iam.storageaccesspolicy.count"
CLUSTER_BUCKET_POLICIES = 2
# The module's host node group sets no boot disk, so Nebius gives each node
# its default: a 93 GiB NETWORK_SSD disk.
HOST_BOOT_DISK_BYTES = 93 * GIB
PRESET_VCPUS = re.compile(r"(?P<vcpus>\d+)vcpu")


@dataclass(frozen=True)
class TerraformStateCredentials:
    """AWS-compatible keys for the Terraform S3 backend."""

    access_key_id: str
    secret_access_key: str

    def environ(self) -> dict[str, str]:
        """Return subprocess environment updates for Terraform."""
        return {
            "AWS_ACCESS_KEY_ID": self.access_key_id,
            "AWS_SECRET_ACCESS_KEY": self.secret_access_key,
        }


def nebius_region_from_endpoint(endpoint: str) -> str:
    """Return the Nebius region encoded in an object-storage endpoint."""
    host = urlparse(endpoint).hostname or ""
    match = NEBIUS_STORAGE_HOST.fullmatch(host)
    return match["region"] if match else DEFAULT_NEBIUS_REGION


def storage_project_id(spec: ClusterSpec) -> str:
    """Return the Nebius project that owns the state and experiment buckets."""
    project_id = spec.nebius_cloud().storage_project_id
    if project_id is None:
        msg = (
            "The Nebius storage project is unknown. Provisioning creates it before "
            "the Terraform state bucket; set nebius.storage_project_id to use an "
            "existing project."
        )
        raise click.ClickException(msg)
    return project_id


def find_tenant_project_id(
    tenant_id: str, name: str, run: NebiusRun = subprocess.run
) -> str | None:
    """The id of the tenant's project called *name*, or ``None`` when there is none.

    :param tenant_id: The Nebius tenant.
    :param name: The project's name.
    :param run: Subprocess runner for the Nebius CLI.
    :return: The project id, or ``None``.
    """
    found = _find_named_resource(["iam", "v2", "project"], name, tenant_id, run=run)
    return _resource_id(found) if found is not None else None


def find_storage_project_id(
    spec: ClusterSpec, run: NebiusRun = subprocess.run
) -> str | None:
    """The storage project: the spec's, or the ``{cluster}-storage`` one provisioning made.

    :param spec: The cluster spec.
    :param run: Subprocess runner for the Nebius CLI.
    :return: The project id, or ``None`` when there is none yet.
    """
    cloud = spec.nebius_cloud()
    if cloud.storage_project_id is not None:
        return cloud.storage_project_id
    return find_tenant_project_id(cloud.tenant_id, f"{spec.name}-storage", run=run)


def credentials_path(state_dir: Path) -> Path:
    """Return the local file that caches Terraform state-bucket keys."""
    return state_dir.expanduser().resolve().parent / TFSTATE_CREDENTIALS_FILE


def is_missing_bucket_error(stdout: str, stderr: str) -> bool:
    """Return whether Nebius CLI output means the bucket does not exist."""
    combined = f"{stdout} {stderr}".lower()
    return any(marker in combined for marker in MISSING_BUCKET_MARKERS)


def terraform_state_bucket_exists(
    spec: ClusterSpec,
    run: NebiusRun = subprocess.run,
) -> bool:
    """Return whether the spec's Terraform state bucket exists in Nebius."""
    return bucket_exists(spec, spec.terraform_state.bucket, "Terraform state", run)


def bucket_exists(
    spec: ClusterSpec, bucket: str, what: str, run: NebiusRun = subprocess.run
) -> bool:
    """Return whether bucket *bucket* exists in the spec's storage project.

    :param spec: The cluster spec, naming its storage project.
    :param bucket: The bucket's name.
    :param what: The bucket in words for an error (``Terraform state``).
    :param run: Runs the Nebius CLI.
    :return: Whether it exists.
    :raises click.ClickException: When Nebius doesn't say.
    """
    result = _run_nebius(
        [
            "storage",
            "bucket",
            "get-by-name",
            "--name",
            bucket,
            "--parent-id",
            storage_project_id(spec),
        ],
        run=run,
        check=False,
    )
    if result.returncode == 0:
        return True
    if is_missing_bucket_error(result.stdout, result.stderr):
        return False
    detail = (result.stderr or result.stdout).strip()
    msg = f"Could not look up {what} bucket {bucket!r}.{f' {detail}' if detail else ''}"
    raise click.ClickException(msg)


def experiment_storage_import_ids(
    spec: ClusterSpec,
    run: NebiusRun = subprocess.run,
) -> dict[str, str]:
    """Return Terraform import ids for existing experiment storage, or empty."""
    bucket_name = spec.arena.storage.bucket
    sa_name = f"{spec.name}-storage"
    group_name = f"{spec.name}-storage-editors"
    project_id = storage_project_id(spec)
    bucket = _find_named_resource(
        ["storage", "bucket"],
        name=bucket_name,
        parent_id=project_id,
        run=run,
    )
    sa = _find_named_resource(
        ["iam", "service-account"],
        name=sa_name,
        parent_id=project_id,
        run=run,
    )
    group = _find_named_resource(
        ["iam", "group"],
        name=group_name,
        parent_id=spec.nebius_cloud().tenant_id,
        run=run,
    )
    if bucket is None and sa is None and group is None:
        return {}
    if bucket is None:
        msg = (
            f"Storage IAM for cluster {spec.name!r} still exists, but experiment "
            f"bucket {bucket_name!r} was not found. Restore the bucket, or pass "
            "--delete-storage and provision again."
        )
        raise click.ClickException(msg)
    if sa is None:
        msg = (
            f"Experiment bucket {bucket_name!r} exists, but service account "
            f"{sa_name!r} was not found. Restore it, or pass --delete-storage "
            "to delete the bucket and provision again."
        )
        raise click.ClickException(msg)
    if group is None:
        msg = (
            f"Experiment bucket {bucket_name!r} exists, but group "
            f"{group_name!r} was not found. Restore it, or pass --delete-storage "
            "to delete the bucket and provision again."
        )
        raise click.ClickException(msg)
    sa_id = _resource_id(sa)
    group_id = _resource_id(group)
    membership_id = _membership_id(group_id, sa_id, run=run)
    access_key_id = _storage_access_key_id(sa_id, sa_name, run=run)
    return {
        "nebius_iam_v1_service_account.storage": sa_id,
        "nebius_iam_v1_group.storage_editors": group_id,
        "nebius_iam_v1_group_membership.storage_editor": membership_id,
        "nebius_iam_v2_access_key.storage": access_key_id,
        "nebius_storage_v1_bucket.arena_data": _resource_id(bucket),
    }


def ensure_terraform_state_bucket(
    spec: ClusterSpec,
    state_dir: Path,
    create: bool = False,
    prompt: ConfirmFn | None = None,
    run: NebiusRun = subprocess.run,
) -> dict[str, str]:
    """Require a Terraform state bucket, creating it with the Nebius CLI if asked."""
    if terraform_state_bucket_exists(spec, run=run):
        _ensure_project_storage_quota(spec, run)
        _ensure_state_bucket_limit(spec, run)
        credentials = read_terraform_state_credentials(state_dir)
        if credentials is None:
            credentials = fetch_terraform_state_credentials(spec, run=run)
            write_terraform_state_credentials(state_dir, credentials)
        return credentials.environ()
    bucket = spec.terraform_state.bucket
    if not create:
        if prompt is None or not prompt(
            f"Terraform state bucket {bucket!r} does not exist. Create it in Nebius?"
        ):
            msg = (
                f"Terraform state bucket {bucket!r} is required. "
                "Set terraform_state.create_bucket, pass --create-state-bucket, "
                "or set terraform_state.bucket to an existing bucket and export "
                "AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY."
            )
            raise click.ClickException(msg)
    _ensure_project_storage_quota(spec, run)
    credentials = provision_terraform_state_bucket(spec, run=run)
    write_terraform_state_credentials(state_dir, credentials)
    return credentials.environ()


def _storage_quota_bytes(spec: ClusterSpec) -> int:
    """Return the standard-storage quota for the experiment bucket and state."""
    data_bytes = spec.nebius_cloud().object_storage.size_gib * GIB
    return data_bytes + STATE_BUCKET_MAX_BYTES


def _storage_region(spec: ClusterSpec) -> str:
    """Return the region of the state and experiment buckets."""
    return nebius_region_from_endpoint(
        spec.terraform_state.s3_endpoint(spec.arena.storage.endpoint)
    )


def _ensure_project_storage_quota(spec: ClusterSpec, run: NebiusRun) -> None:
    """Set the project standard-storage quota when it is below the buckets."""
    region = _storage_region(spec)
    limit = _storage_quota_bytes(spec)
    _raise_quota_allowance(storage_project_id(spec), region, limit, run)
    _require_tenant_storage_quota(spec, region, limit, run)


def cluster_quota_needs(spec: ClusterSpec) -> list[tuple[str, str, int]]:
    """Return the tenant quotas a new cluster uses, as (quota, region, amount).

    The host node group starts at its minimum size. GPU worker groups are
    left out: they start empty by default and use GPU quotas.
    """
    cloud = spec.nebius_cloud()
    storage_region = _storage_region(spec)
    # A spec that names both projects may omit the region; Arena's specs
    # give one region for the cluster and its buckets.
    region = cloud.region or storage_region
    hosts = cloud.system.min_node_count
    needs = [
        (MK8S_CLUSTER_QUOTA, region, 1),
        (NON_GPU_VCPU_QUOTA, region, hosts * _preset_vcpus(cloud.system.preset)),
        (NETWORK_SSD_DISK_QUOTA, region, hosts * HOST_BOOT_DISK_BYTES),
        (STORAGE_SIZE_QUOTA, storage_region, _storage_quota_bytes(spec)),
        (STORAGE_ACCESS_POLICY_QUOTA, storage_region, CLUSTER_BUCKET_POLICIES),
    ]
    filesystem = cloud.shared_filesystem
    if filesystem.provision:
        kind = filesystem.type.lower().replace("_", "-")
        needs.append(
            (f"compute.filesystem.size.{kind}", region, filesystem.size_gib * GIB)
        )
    return needs


def require_region_quotas(spec: ClusterSpec, run: NebiusRun = subprocess.run) -> None:
    """Stop when the tenant has too little free quota for a new cluster.

    It runs before anything is created, so a short quota stops ``create``
    with nothing to clean up. A quota Nebius has no allowance for is not
    checked. The allowances are read a few at a time
    (:func:`query_concurrently`).
    """
    tenant_id = spec.nebius_cloud().tenant_id
    needs = cluster_quota_needs(spec)
    allowances = query_concurrently(
        lambda need: _quota_allowance(need[0], tenant_id, need[1], run), needs
    )
    short = []
    for (name, region, needed), allowance in zip(needs, allowances, strict=True):
        if allowance is None:
            continue
        limit = _spec_int(allowance, "limit")
        if limit is None:
            continue
        free = max(limit - (_section_int(allowance, "status", "usage") or 0), 0)
        if free < needed:
            unit = _section_text(allowance, "status", "unit")
            short.append(
                f"{name} in {region}: requires {_quota_amount(needed, unit)}, "
                f"{_quota_amount(free, unit)} available of {_quota_amount(limit, unit)}"
            )
    if short:
        listed = "\n".join(f"  - {line}" for line in short)
        msg = (
            f"Nebius tenant {tenant_id} has insufficient quota for this cluster:\n"
            f"{listed}\n"
            "Nothing was created. Ask a tenant admin to increase these quotas, or "
            "register the cluster in another region."
        )
        raise click.ClickException(msg)


def _preset_vcpus(preset: str) -> int:
    """Return the vCPUs of a Nebius preset such as ``2vcpu-8gb``."""
    match = PRESET_VCPUS.search(preset)
    if match is None:
        msg = f"Could not determine vCPU count from Nebius preset {preset!r}."
        raise click.ClickException(msg)
    return int(match["vcpus"])


def _quota_amount(amount: int, unit: str) -> str:
    """Return a quota amount for a message, in GiB when the unit is bytes."""
    if unit == "byte":
        return f"{amount / GIB:g} GiB"
    return str(amount)


def _quota_allowance(
    name: str, parent_id: str, region: str, run: NebiusRun
) -> dict[str, Any] | None:
    """Return one quota allowance, if Nebius has it."""
    return _get_by_name(
        [
            "quotas",
            "quota-allowance",
            "get-by-name",
            "--name",
            name,
            "--parent-id",
            parent_id,
            "--region",
            region,
        ],
        run=run,
    )


def _raise_quota_allowance(
    parent_id: str, region: str, limit: int, run: NebiusRun
) -> None:
    """Replace a standard-storage allowance that is below ``limit`` bytes."""
    current = _quota_allowance(STORAGE_SIZE_QUOTA, parent_id, region, run)
    granted = _spec_int(current, "limit") if current is not None else None
    if granted is not None and granted >= limit:
        return
    _run_nebius_json(
        [
            "quotas",
            "quota-allowance",
            "create",
            "--parent-id",
            parent_id,
            "--name",
            STORAGE_SIZE_QUOTA,
            "--region",
            region,
            "--limit",
            str(limit),
        ],
        run=run,
    )


def _require_tenant_storage_quota(
    spec: ClusterSpec, region: str, limit: int, run: NebiusRun
) -> None:
    """Stop when the tenant standard-storage quota is below the buckets."""
    tenant_id = spec.nebius_cloud().tenant_id
    current = _quota_allowance(STORAGE_SIZE_QUOTA, tenant_id, region, run)
    granted = _spec_int(current, "limit") if current is not None else None
    if granted is None or granted >= limit:
        return
    msg = (
        f"Nebius tenant {tenant_id} standard storage quota in {region} "
        f"is {granted} bytes, but this cluster requires {limit} bytes. "
        f"Ask a tenant admin to increase {STORAGE_SIZE_QUOTA} in {region}."
    )
    raise click.ClickException(msg)


def _ensure_state_bucket_limit(spec: ClusterSpec, run: NebiusRun) -> None:
    """Set a state-bucket max size when the current max is zero."""
    bucket = _find_named_resource(
        ["storage", "bucket"],
        name=spec.terraform_state.bucket,
        parent_id=storage_project_id(spec),
        run=run,
    )
    if bucket is None:
        return
    current = _spec_int(bucket, "max_size_bytes")
    if current is None or current >= STATE_BUCKET_MAX_BYTES:
        return
    _run_nebius(
        [
            "storage",
            "bucket",
            "update",
            "--id",
            _resource_id(bucket),
            "--max-size-bytes",
            str(STATE_BUCKET_MAX_BYTES),
        ],
        run=run,
        check=True,
    )


def _spec_int(payload: dict[str, Any], field: str) -> int | None:
    """Return one non-negative integer from a Nebius resource spec."""
    return _section_int(payload, "spec", field)


def _section_text(payload: dict[str, Any], section: str, field: str) -> str:
    """Return one text field from a Nebius resource section, or ``""``."""
    values = payload.get(section)
    raw = values.get(field) if isinstance(values, dict) else None
    return raw if isinstance(raw, str) else ""


def _section_int(payload: dict[str, Any], section: str, field: str) -> int | None:
    """Return one non-negative integer from a Nebius resource section."""
    values = payload.get(section)
    if not isinstance(values, dict) or field not in values:
        return None
    raw = values[field]
    if isinstance(raw, int) and not isinstance(raw, bool) and raw >= 0:
        return raw
    if isinstance(raw, str) and raw.strip().isdigit():
        return int(raw.strip())
    return None


def read_terraform_state_credentials(
    state_dir: Path,
) -> TerraformStateCredentials | None:
    """Return S3 backend keys from the environment or the local credentials file."""
    access_key_id = os.environ.get("AWS_ACCESS_KEY_ID", "").strip()
    secret_access_key = os.environ.get("AWS_SECRET_ACCESS_KEY", "").strip()
    if access_key_id and secret_access_key:
        return TerraformStateCredentials(access_key_id, secret_access_key)
    path = credentials_path(state_dir)
    if path.is_file():
        raw = json.loads(path.read_text(encoding="utf-8"))
        file_id = str(raw.get("aws_access_key_id", "")).strip()
        file_secret = str(raw.get("aws_secret_access_key", "")).strip()
        if file_id and file_secret:
            return TerraformStateCredentials(file_id, file_secret)
    return None


def fetch_terraform_state_credentials(
    spec: ClusterSpec,
    run: NebiusRun = subprocess.run,
) -> TerraformStateCredentials:
    """Read the cluster's Terraform state access key back from Nebius."""
    name = f"{spec.name}-tfstate"
    sa = _find_named_resource(
        ["iam", "service-account"],
        name=name,
        parent_id=storage_project_id(spec),
        run=run,
    )
    access_key_id = (
        _find_access_key_id(_resource_id(sa), name, run=run) if sa is not None else None
    )
    if access_key_id is None:
        msg = (
            f"Terraform state bucket {spec.terraform_state.bucket!r} exists, but no "
            f"access key named {name!r} was found in Nebius. Export "
            "AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY for that bucket."
        )
        raise click.ClickException(msg)
    payload = _run_nebius_json(
        ["iam", "v2", "access-key", "get-secret", "--id", access_key_id], run=run
    )
    return _credentials_from_fields(payload)


def delete_tfstate_iam(spec: ClusterSpec, run: NebiusRun = subprocess.run) -> None:
    """Delete the state service account, access key, group, and membership."""
    name = f"{spec.name}-tfstate"
    service_account = _find_named_resource(
        ["iam", "service-account"],
        name=name,
        parent_id=storage_project_id(spec),
        run=run,
    )
    group = _find_named_resource(
        ["iam", "group"],
        name=f"{name}-editors",
        parent_id=spec.nebius_cloud().tenant_id,
        run=run,
    )
    service_account_id = (
        _resource_id(service_account) if service_account is not None else None
    )
    group_id = _resource_id(group) if group is not None else None
    if service_account_id is not None and group_id is not None:
        membership_id = _find_membership_id(group_id, service_account_id, run=run)
        if membership_id is not None:
            _delete_nebius_resource(
                ["iam", "group-membership", "delete", "--id", membership_id], run
            )
    if service_account_id is not None:
        access_key_id = _find_access_key_id(service_account_id, name, run=run)
        if access_key_id is not None:
            _delete_nebius_resource(
                ["iam", "v2", "access-key", "delete", "--id", access_key_id], run
            )
        _delete_nebius_resource(
            ["iam", "service-account", "delete", "--id", service_account_id], run
        )
    if group_id is not None:
        _delete_nebius_resource(["iam", "group", "delete", "--id", group_id], run)


def _delete_nebius_resource(args: list[str], run: NebiusRun) -> None:
    """Delete one Nebius resource. A missing resource is already gone."""
    result = _run_nebius(args, run=run, check=False)
    if result.returncode == 0 or is_missing_bucket_error(result.stdout, result.stderr):
        return
    detail = (result.stderr or result.stdout).strip()
    msg = f"nebius {' '.join(args)} failed.{f' {detail}' if detail else ''}"
    raise click.ClickException(msg)


def delete_terraform_state_bucket(
    spec: ClusterSpec,
    run: NebiusRun = subprocess.run,
) -> None:
    """Delete the Terraform state bucket. Nebius keeps it out of Terraform state."""
    bucket = _find_named_resource(
        ["storage", "bucket"],
        name=spec.terraform_state.bucket,
        parent_id=storage_project_id(spec),
        run=run,
    )
    if bucket is None:
        return
    # A zero TTL deletes an active bucket instead of scheduling it.
    _run_nebius(
        ["storage", "bucket", "delete", "--id", _resource_id(bucket), "--ttl", "0s"],
        run=run,
        check=True,
    )


def nebius_project_exists(
    project_id: str,
    run: NebiusRun = subprocess.run,
) -> bool:
    """Return whether a Nebius project still exists."""
    result = _run_nebius(
        ["iam", "v2", "project", "get", "--id", project_id], run=run, check=False
    )
    if result.returncode == 0:
        return True
    if is_missing_bucket_error(result.stdout, result.stderr):
        return False
    detail = (result.stderr or result.stdout).strip()
    msg = f"Could not look up Nebius project {project_id!r}.{f' {detail}' if detail else ''}"
    raise click.ClickException(msg)


def nebius_project_name(
    project_id: str,
    run: NebiusRun = subprocess.run,
) -> str | None:
    """Return a Nebius project's name, or ``None`` when the project is gone."""
    result = _run_nebius(
        ["iam", "v2", "project", "get", "--id", project_id], run=run, check=False
    )
    if result.returncode != 0:
        if is_missing_bucket_error(result.stdout, result.stderr):
            return None
        detail = (result.stderr or result.stdout).strip()
        msg = (
            f"Could not look up Nebius project {project_id!r}."
            f"{f' {detail}' if detail else ''}"
        )
        raise click.ClickException(msg)
    payload = _parse_nebius_json(result.stdout)
    if not isinstance(payload, dict):
        msg = "Nebius CLI returned invalid JSON."
        raise click.ClickException(msg)
    return _resource_name(payload)


def delete_project_storage_buckets(
    project_id: str,
    run: NebiusRun = subprocess.run,
) -> None:
    """Delete object-storage buckets in a project, including ones already scheduled."""
    for item in _nebius_list_items(
        ["storage", "bucket", "list", "--parent-id", project_id],
        run=run,
    ):
        _delete_and_purge_bucket(item, run)


def delete_bucket(bucket_id: str, name: str, run: NebiusRun = subprocess.run) -> None:
    """Delete a bucket with everything in it, and check that it is gone.

    Terraform's delete refuses a bucket that holds objects; a delete with a
    zero TTL, then a purge, does not.

    :param bucket_id: The bucket's id.
    :param name: The name the bucket must have.
    :param run: Runs the Nebius CLI.
    :raises click.ClickException: When the bucket has another name, the CLI
        fails other than with NotFound, or the bucket is still there after
        the purge.
    """
    bucket = _bucket_by_id(bucket_id, run)
    if bucket is None:
        return
    if _resource_name(bucket) != name:
        msg = (
            f"Nebius storage bucket {bucket_id} is named "
            f"{_resource_name(bucket)!r}, not {name!r}, so it was not deleted."
        )
        raise click.ClickException(msg)
    _delete_and_purge_bucket(bucket, run)
    if _bucket_by_id(bucket_id, run) is not None:
        msg = f"Nebius storage bucket {bucket_id} still exists after being purged."
        raise click.ClickException(msg)


def _bucket_by_id(bucket_id: str, run: NebiusRun) -> dict[str, Any] | None:
    """The bucket, or ``None`` only when Nebius answers NotFound."""
    return _get_by_name(
        ["storage", "bucket", "get", "--id", bucket_id], run=run, missing=is_not_found
    )


def is_not_found(stdout: str, stderr: str) -> bool:
    """Whether the Nebius CLI failed with the gRPC NotFound status."""
    return NEBIUS_NOT_FOUND.search(f"{stdout} {stderr}") is not None


def _delete_and_purge_bucket(bucket: dict[str, Any], run: NebiusRun) -> None:
    """Delete a bucket now, objects and all, unless already scheduled, then purge it."""
    bucket_id = _resource_id(bucket)
    status = bucket.get("status")
    state = status.get("state") if isinstance(status, dict) else ""
    scheduled = (
        isinstance(state, str)
        and state.upper().replace("_", "") == "SCHEDULEDFORDELETION"
    )
    if not scheduled:
        click.echo(f"Deleting storage bucket {bucket_id}.")
        _delete_nebius_resource(
            ["storage", "bucket", "delete", "--id", bucket_id, "--ttl", "0s"],
            run,
        )
    # A scheduled bucket still belongs to the project until it is purged.
    click.echo(f"Purging storage bucket {bucket_id}.")
    _delete_nebius_resource(["storage", "bucket", "purge", "--id", bucket_id], run)


def delete_project_compute_disks(
    project_id: str,
    run: NebiusRun = subprocess.run,
) -> None:
    """Delete compute disks left in a project by Kubernetes PVCs."""
    for item in _nebius_list_items(
        ["compute", "disk", "list", "--parent-id", project_id],
        run=run,
    ):
        disk_id = _resource_id(item)
        click.echo(f"Deleting compute disk {disk_id}.")
        _delete_nebius_resource(["compute", "disk", "delete", "--id", disk_id], run)


def delete_nebius_project(
    project_id: str,
    run: NebiusRun = subprocess.run,
) -> str | None:
    """Delete a Nebius project that Terraform created for a cluster.

    Nebius gives a project a default public IP pool with its first network,
    keeps the pool when the network goes, refuses to delete a project that
    holds one, and lets no tenant delete it. Such a project is kept.

    :param project_id: The project's id.
    :param run: Runs the Nebius CLI.
    :return: The project and the pools that keep it, or ``None`` once it is deleted.
    :raises click.ClickException: When the delete fails for any other reason,
        or anything but default public pools blocks it.
    """
    args = ["iam", "v2", "project", "delete", "--id", project_id]
    result = _run_nebius(args, run=run, check=False)
    if result.returncode == 0 or is_missing_bucket_error(result.stdout, result.stderr):
        return None
    # A delete only VPC pools block: the error names them and nothing else.
    blocking = re.search(
        r"desc = Project \S+ has VPC pools: (?P<pools>[\w, -]+)$",
        f"{result.stdout}\n{result.stderr}",
        re.MULTILINE,
    )
    if blocking is not None:
        named = {pool_id.strip() for pool_id in blocking["pools"].split(",")}
        pools = [
            pool
            for pool in _nebius_list_items(
                ["vpc", "pool", "list", "--parent-id", project_id], run=run
            )
            if _resource_id(pool) in named and _is_default_public_pool(pool)
        ]
        if {_resource_id(pool) for pool in pools} == named:
            names = ", ".join(
                f"{_resource_name(pool)} ({_resource_id(pool)})" for pool in pools
            )
            return (
                f"Nebius project {project_id} could not be deleted because of "
                f"default public IP pool {names}"
            )
    detail = (result.stderr or result.stdout).strip()
    msg = f"nebius {' '.join(args)} failed.{f' {detail}' if detail else ''}"
    raise click.ClickException(msg)


def _is_default_public_pool(pool: dict[str, Any]) -> bool:
    """Whether *pool* is the public pool Nebius makes with a project's first network."""
    spec = pool.get("spec")
    return (
        _resource_name(pool).startswith("default-public-pool")
        and isinstance(spec, dict)
        and spec.get("visibility") == "PUBLIC"
    )


def write_terraform_state_credentials(
    state_dir: Path, credentials: TerraformStateCredentials
) -> Path:
    """Write Terraform state-bucket keys next to the Terraform work directory."""
    path = credentials_path(state_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "aws_access_key_id": credentials.access_key_id,
                "aws_secret_access_key": credentials.secret_access_key,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    path.chmod(0o600)
    return path


def provision_terraform_state_bucket(
    spec: ClusterSpec,
    run: NebiusRun = subprocess.run,
) -> TerraformStateCredentials:
    """Create the Terraform state bucket, service account, and access key.

    Each step reuses what an earlier attempt left behind. The group lives at
    tenant scope, so its name collides across attempts even for a new project.
    """
    cluster_name = spec.name
    project_id = storage_project_id(spec)
    sa_name = f"{cluster_name}-tfstate"
    sa_id = _ensure_named_resource(
        ["iam", "service-account"],
        name=sa_name,
        parent_id=project_id,
        run=run,
    )
    group_id = _ensure_named_resource(
        ["iam", "group"],
        name=f"{cluster_name}-tfstate-editors",
        parent_id=spec.nebius_cloud().tenant_id,
        run=run,
    )
    if _find_membership_id(group_id, sa_id, run=run) is None:
        _run_nebius_json(
            [
                "iam",
                "group-membership",
                "create",
                "--parent-id",
                group_id,
                "--member-id",
                sa_id,
            ],
            run=run,
        )
    policy = json.dumps(
        [{"paths": ["*"], "roles": ["storage.editor"], "group_id": group_id}]
    )
    _run_nebius_json(
        [
            "storage",
            "bucket",
            "create",
            "--name",
            spec.terraform_state.bucket,
            "--parent-id",
            project_id,
            "--max-size-bytes",
            str(STATE_BUCKET_MAX_BYTES),
            "--bucket-policy-rules",
            policy,
        ],
        run=run,
    )
    return _ensure_state_access_key(sa_id, name=sa_name, project_id=project_id, run=run)


def _ensure_named_resource(
    service_args: list[str],
    name: str,
    parent_id: str,
    run: NebiusRun,
) -> str:
    """Return the id of a named Nebius resource, creating it when absent."""
    existing = _find_named_resource(
        service_args, name=name, parent_id=parent_id, run=run
    )
    if existing is not None:
        return _resource_id(existing)
    created = _run_nebius_json(
        [*service_args, "create", "--name", name, "--parent-id", parent_id],
        run=run,
    )
    return _resource_id(created)


def _ensure_state_access_key(
    sa_id: str,
    name: str,
    project_id: str,
    run: NebiusRun,
) -> TerraformStateCredentials:
    """Return the service account's state access key, creating it when absent."""
    access_key_id = _find_access_key_id(sa_id, name, run=run)
    if access_key_id is not None:
        return _credentials_from_fields(
            _run_nebius_json(
                ["iam", "v2", "access-key", "get-secret", "--id", access_key_id],
                run=run,
            )
        )
    created = _run_nebius_json(
        [
            "iam",
            "v2",
            "access-key",
            "create",
            "--name",
            name,
            "--parent-id",
            project_id,
            "--account-service-account-id",
            sa_id,
            "--secret-delivery-mode",
            "inline",
        ],
        run=run,
    )
    return _access_key_credentials(created)


def _nebius_cmd(*args: str) -> list[str]:
    executable = resolve_kubeconfig_executable(["nebius"])
    if executable is None:
        msg = (
            "Nebius CLI not found. Install it, set NEBIUS_CLI to its path, "
            "or add ~/.nebius/bin to PATH."
        )
        raise click.ClickException(msg)
    return [str(executable), *args]


def _run_nebius(
    args: list[str],
    run: NebiusRun,
    check: bool,
) -> subprocess.CompletedProcess[str]:
    result = run(
        [*_nebius_cmd(*args), "--format", "json"],
        check=False,
        capture_output=True,
        text=True,
    )
    if check and result.returncode:
        detail = (result.stderr or result.stdout).strip()
        msg = f"nebius {' '.join(args)} failed.{f' {detail}' if detail else ''}"
        raise click.ClickException(msg)
    return result


def _run_nebius_json(args: list[str], run: NebiusRun) -> dict[str, Any]:
    payload = _parse_nebius_json(_run_nebius(args, run=run, check=True).stdout)
    if not isinstance(payload, dict):
        msg = "Nebius CLI returned invalid JSON."
        raise click.ClickException(msg)
    return payload


def _get_by_name(
    args: list[str],
    run: NebiusRun,
    missing: Callable[[str, str], bool] = is_missing_bucket_error,
) -> dict[str, Any] | None:
    """Run a Nebius ``get``; ``None`` when *missing* reads the error as not found."""
    result = _run_nebius(args, run=run, check=False)
    if result.returncode == 0:
        payload = _parse_nebius_json(result.stdout)
        if not isinstance(payload, dict):
            msg = "Nebius CLI returned invalid JSON."
            raise click.ClickException(msg)
        return payload
    if missing(result.stdout, result.stderr):
        return None
    detail = (result.stderr or result.stdout).strip()
    msg = f"nebius {' '.join(args)} failed.{f' {detail}' if detail else ''}"
    raise click.ClickException(msg)


def _find_named_resource(
    service_args: list[str],
    name: str,
    parent_id: str,
    run: NebiusRun,
) -> dict[str, Any] | None:
    found = _get_by_name(
        [*service_args, "get-by-name", "--name", name, "--parent-id", parent_id],
        run=run,
    )
    if found is not None:
        return found
    for item in _nebius_list_items(
        [*service_args, "list", "--parent-id", parent_id], run=run
    ):
        if _resource_name(item) == name:
            return item
    return None


def _resource_name(payload: dict[str, Any]) -> str:
    metadata = payload.get("metadata")
    if isinstance(metadata, dict):
        name = metadata.get("name")
        if isinstance(name, str) and name.strip():
            return name.strip()
    name = payload.get("name")
    if isinstance(name, str) and name.strip():
        return name.strip()
    return ""


def _parse_nebius_json(stdout: str) -> object:
    try:
        return json.loads(stdout)
    except json.JSONDecodeError as exc:
        msg = "Nebius CLI returned invalid JSON."
        raise click.ClickException(msg) from exc


def _nebius_list_items(args: list[str], run: NebiusRun) -> list[dict[str, Any]]:
    """Return every item of a Nebius list command, following page tokens."""
    items: list[dict[str, Any]] = []
    page_token = ""
    while True:
        page_args = [*args, "--page-size", NEBIUS_LIST_PAGE_SIZE]
        if page_token:
            page_args.extend(["--page-token", page_token])
        result = _run_nebius(page_args, run=run, check=False)
        if result.returncode != 0:
            if is_missing_bucket_error(result.stdout, result.stderr):
                return items
            detail = (result.stderr or result.stdout).strip()
            msg = f"nebius {' '.join(args)} failed.{f' {detail}' if detail else ''}"
            raise click.ClickException(msg)
        payload = _parse_nebius_json(result.stdout)
        items.extend(_payload_items(payload))
        page_token = _next_page_token(payload)
        if not page_token:
            return items


def _payload_items(payload: object) -> list[dict[str, Any]]:
    if isinstance(payload, list):
        return [item for item in payload if isinstance(item, dict)]
    if not isinstance(payload, dict):
        msg = "Nebius CLI returned invalid JSON."
        raise click.ClickException(msg)
    for key in NEBIUS_LIST_ITEM_KEYS:
        value = payload.get(key)
        if isinstance(value, list):
            return [item for item in value if isinstance(item, dict)]
    # A list with no results is `{}`.
    return []


def _next_page_token(payload: object) -> str:
    if not isinstance(payload, dict):
        return ""
    token = payload.get("next_page_token")
    return token.strip() if isinstance(token, str) else ""


def _find_membership_id(group_id: str, sa_id: str, run: NebiusRun) -> str | None:
    for item in _nebius_list_items(
        ["iam", "group-membership", "list-members", "--parent-id", group_id],
        run=run,
    ):
        if _member_id(item) == sa_id:
            return _resource_id(item)
    return None


def _membership_id(group_id: str, sa_id: str, run: NebiusRun) -> str:
    membership_id = _find_membership_id(group_id, sa_id, run=run)
    if membership_id is not None:
        return membership_id
    msg = (
        f"Group {group_id!r} has no membership for service account {sa_id!r}. "
        "Restore it, or pass --delete-storage to delete the bucket and provision again."
    )
    raise click.ClickException(msg)


def _member_id(item: dict[str, Any]) -> str:
    value = item.get("member_id")
    if isinstance(value, str) and value.strip():
        return value.strip()
    spec = item.get("spec")
    if isinstance(spec, dict):
        nested = spec.get("member_id")
        if isinstance(nested, str) and nested.strip():
            return nested.strip()
    return ""


def _find_access_key_id(sa_id: str, name: str, run: NebiusRun) -> str | None:
    for item in _nebius_list_items(
        [
            "iam",
            "v2",
            "access-key",
            "list-by-account",
            "--account-service-account-id",
            sa_id,
        ],
        run=run,
    ):
        if _resource_name(item) == name:
            return _resource_id(item)
    return None


def _storage_access_key_id(sa_id: str, name: str, run: NebiusRun) -> str:
    access_key_id = _find_access_key_id(sa_id, name, run=run)
    if access_key_id is not None:
        return access_key_id
    msg = (
        f"No access key named {name!r} was found for service account {sa_id!r}. "
        "Restore it, or pass --delete-storage to delete the bucket and provision again."
    )
    raise click.ClickException(msg)


def _resource_id(payload: dict[str, Any]) -> str:
    metadata = payload.get("metadata")
    if isinstance(metadata, dict):
        resource_id = metadata.get("id")
        if isinstance(resource_id, str) and resource_id.strip():
            return resource_id.strip()
    msg = "Nebius CLI response missing metadata.id."
    raise click.ClickException(msg)


def _access_key_credentials(payload: dict[str, Any]) -> TerraformStateCredentials:
    status = payload.get("status")
    return _credentials_from_fields(status if isinstance(status, dict) else {})


def _credentials_from_fields(payload: dict[str, Any]) -> TerraformStateCredentials:
    access_key_id = payload.get("aws_access_key_id")
    secret_access_key = payload.get("secret")
    if (
        isinstance(access_key_id, str)
        and access_key_id.strip()
        and isinstance(secret_access_key, str)
        and secret_access_key.strip()
    ):
        return TerraformStateCredentials(
            access_key_id.strip(), secret_access_key.strip()
        )
    msg = "Nebius CLI access-key response missing AWS credentials."
    raise click.ClickException(msg)
