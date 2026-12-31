# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""AWS CLI helpers for the Terraform state bucket."""

from __future__ import annotations

import json
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import click

from agilerl.byoc.provisioning.environment import access_key_environ
from agilerl.byoc.provisioning.providers.aws.kubeconfig import (
    resolve_aws_executable,
)

if TYPE_CHECKING:
    from agilerl.byoc.provisioning.spec import ClusterSpec

TFSTATE_CREDENTIALS_FILE = "tfstate-credentials.json"
TFSTATE_BACKEND_CREDENTIALS_FILE = "tfstate-backend-credentials"
TFSTATE_BACKEND_PROFILE = "arena-tfstate"
# State addresses of the job regions' peerings and egress route tables, before
# the region key.
JOB_REGION_ACCEPTER = "aws_vpc_peering_connection_accepter.job_region"
JOB_REGION_NAT_TABLE = "aws_route_table.job_region_nat"
# Checks of a new state access key, two seconds apart, before giving up on it, and
# how many in a row AWS must accept.
ACCESS_KEY_CHECKS = 45
ACCESS_KEY_ACCEPTED_IN_A_ROW = 5
AwsRun = Callable[..., subprocess.CompletedProcess[str]]
ConfirmFn = Callable[[str], bool]


@dataclass(frozen=True)
class TerraformStateCredentials:
    """Keys for the IAM user that can read and write this cluster's state."""

    access_key_id: str
    secret_access_key: str

    def environ(self) -> dict[str, str]:
        """Return this key as the AWS CLI reads it from the environment."""
        return {
            "AWS_ACCESS_KEY_ID": self.access_key_id,
            "AWS_SECRET_ACCESS_KEY": self.secret_access_key,
        }


def credentials_path(state_dir: Path) -> Path:
    """Return the local file that caches Terraform state-bucket keys."""
    return state_dir.expanduser().resolve().parent / TFSTATE_CREDENTIALS_FILE


def run_aws(
    args: list[str],
    run: AwsRun,
    env: dict[str, str] | None = None,
    stdin: str | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run the AWS CLI and return the result without checking the exit code.

    :param env: The whole environment to run in; ``None`` runs as the caller.
    :param stdin: What the command reads, for a secret: other users of the machine
        can see a command's arguments.
    """
    executable = resolve_aws_executable()
    if executable is None:
        msg = "AWS CLI not found. Install it and add aws to PATH."
        raise click.ClickException(msg)
    return run(
        [executable, *args],
        check=False,
        capture_output=True,
        text=True,
        env=env,
        input=stdin,
    )


def coredns_import_ids(
    cluster_name: str,
    region: str,
    run: AwsRun = subprocess.run,
) -> dict[str, str]:
    """Return the Terraform import id of the cluster's CoreDNS add-on, or none.

    Clusters created before the module managed CoreDNS have the add-on
    already, and Terraform must adopt it rather than create it again.
    """
    result = run_aws(
        [
            "eks",
            "describe-addon",
            "--cluster-name",
            cluster_name,
            "--addon-name",
            "coredns",
            "--region",
            region,
        ],
        run=run,
    )
    if result.returncode == 0:
        return {"aws_eks_addon.coredns": f"{cluster_name}:coredns"}
    detail = (result.stderr or result.stdout or "").strip()
    if "ResourceNotFoundException" in detail:
        return {}
    msg = f"aws eks describe-addon failed. {detail}".strip()
    raise click.ClickException(msg)


def route_import_ids(state: dict[str, dict[str, Any]]) -> dict[str, str]:
    """Return the Terraform import ids of routes a module before 2.2.1 made inside its route tables.

    Those modules declared each table's routes inline, so every apply removed
    routes AWS services add, such as GuardDuty's. The routes are ``aws_route``
    resources now. A cluster made before has them in AWS but not in state, and
    Terraform must adopt them rather than create them again.

    :param state: Resource attributes from Terraform state, by address.
    :return: Import ids by ``aws_route`` address.
    """
    ids: dict[str, str] = {}
    arena = state.get("aws_route_table.arena")
    if arena is not None:
        if _has_route(arena, "0.0.0.0/0"):
            ids["aws_route.arena_internet"] = _route_import_id(arena, "0.0.0.0/0")
        peerings = {
            attributes["id"]: address.removeprefix(JOB_REGION_ACCEPTER)
            for address, attributes in state.items()
            if address.startswith(JOB_REGION_ACCEPTER)
        }
        for route in arena["route"]:
            key = peerings.get(route["vpc_peering_connection_id"])
            if key is not None:
                ids[f"aws_route.arena_to_job_region{key}"] = _route_import_id(
                    arena, route["cidr_block"]
                )
    for address, attributes in state.items():
        if address.startswith(JOB_REGION_NAT_TABLE) and _has_route(
            attributes, "0.0.0.0/0"
        ):
            key = address.removeprefix(JOB_REGION_NAT_TABLE)
            ids[f"aws_route.job_region_nat_internet{key}"] = _route_import_id(
                attributes, "0.0.0.0/0"
            )
    return ids


def _has_route(table: dict[str, Any], cidr_block: str) -> bool:
    return any(route["cidr_block"] == cidr_block for route in table["route"])


def _route_import_id(table: dict[str, Any], cidr_block: str) -> str:
    # The @region suffix lets Terraform import a route outside the provider's region.
    return f"{table['id']}_{cidr_block}@{table['region']}"


def _bucket_missing(stdout: str, stderr: str) -> bool:
    combined = f"{stdout} {stderr}".lower()
    return any(
        marker in combined
        for marker in ("404", "not found", "nosuchbucket", "notfound")
    )


def terraform_state_bucket_exists(
    spec: ClusterSpec,
    run: AwsRun = subprocess.run,
) -> bool:
    """Return whether the spec's Terraform state bucket exists in AWS."""
    return bucket_exists(spec, spec.terraform_state.bucket, "Terraform state", run)


def bucket_exists(
    spec: ClusterSpec, bucket: str, what: str, run: AwsRun = subprocess.run
) -> bool:
    """Return whether S3 bucket *bucket* exists in the spec's region.

    :param spec: The cluster spec.
    :param bucket: The bucket's name.
    :param what: The bucket in words for an error (``Terraform state``).
    :param run: Runs the AWS CLI.
    :return: Whether it exists.
    :raises click.ClickException: When AWS doesn't say.
    """
    aws = spec.aws_cloud()
    args = ["s3api", "head-bucket", "--bucket", bucket, "--region", aws.region]
    if aws.account_id is not None:
        args.extend(("--expected-bucket-owner", aws.account_id))
    result = run_aws(args, run=run)
    if result.returncode == 0:
        return True
    if _bucket_missing(result.stdout or "", result.stderr or ""):
        return False
    detail = (result.stderr or result.stdout or "").strip()
    msg = f"Could not look up {what} bucket {bucket!r}.{f' {detail}' if detail else ''}"
    raise click.ClickException(msg)


def ensure_terraform_state_bucket(
    spec: ClusterSpec,
    state_dir: Path,
    create: bool = False,
    prompt: ConfirmFn | None = None,
    run: AwsRun = subprocess.run,
) -> TerraformStateCredentials:
    """Require the state bucket and the IAM user Terraform uses to reach it."""
    if not terraform_state_bucket_exists(spec, run=run):
        _create_terraform_state_bucket(spec, create=create, prompt=prompt, run=run)
    return ensure_terraform_state_credentials(spec, state_dir, run=run)


def ensure_terraform_state_credentials(
    spec: ClusterSpec,
    state_dir: Path,
    run: AwsRun = subprocess.run,
) -> TerraformStateCredentials:
    """Return keys for the state IAM user: the saved ones while IAM still has them, else a new key.

    A run from another folder has no saved keys. When the user already holds
    IAM's two, the older one is deleted before a new one is made.
    """
    credentials = read_terraform_state_credentials(state_dir)
    user_name = tfstate_user_name(spec)
    if (
        credentials is not None
        and iam_user_exists(user_name, run=run)
        and credentials.access_key_id in access_key_ids(user_name, run=run)
    ):
        return credentials
    credentials = provision_tfstate_user(spec, run=run)
    write_terraform_state_credentials(state_dir, credentials)
    return credentials


def tfstate_user_name(spec: ClusterSpec) -> str:
    """Return the IAM user that reads and writes this cluster's Terraform state."""
    return f"{spec.name}-tfstate"


def read_terraform_state_credentials(
    state_dir: Path,
) -> TerraformStateCredentials | None:
    """Return state-bucket keys from the local credentials file."""
    path = credentials_path(state_dir)
    if not path.is_file():
        return None
    raw = json.loads(path.read_text(encoding="utf-8"))
    access_key_id = str(raw.get("aws_access_key_id", "")).strip()
    secret_access_key = str(raw.get("aws_secret_access_key", "")).strip()
    if access_key_id and secret_access_key:
        return TerraformStateCredentials(access_key_id, secret_access_key)
    return None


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


def write_terraform_state_profile(
    work_dir: Path, credentials: TerraformStateCredentials
) -> None:
    """Write the shared-credentials file the S3 backend reads its keys from."""
    path = work_dir / TFSTATE_BACKEND_CREDENTIALS_FILE
    path.write_text(
        f"[{TFSTATE_BACKEND_PROFILE}]\n"
        f"aws_access_key_id = {credentials.access_key_id}\n"
        f"aws_secret_access_key = {credentials.secret_access_key}\n",
        encoding="utf-8",
    )
    path.chmod(0o600)


def provision_tfstate_user(
    spec: ClusterSpec,
    run: AwsRun = subprocess.run,
) -> TerraformStateCredentials:
    """Create the state IAM user and a new access key, deleting its oldest at IAM's limit of two."""
    user_name = tfstate_user_name(spec)
    if not iam_user_exists(user_name, run=run):
        run_aws_json(["iam", "create-user", "--user-name", user_name], run=run)
    run_aws_ok(
        [
            "iam",
            "put-user-policy",
            "--user-name",
            user_name,
            "--policy-name",
            user_name,
            "--policy-document",
            json.dumps(_state_bucket_policy(spec.terraform_state.bucket)),
        ],
        run=run,
    )
    existing = access_key_ids(user_name, run=run)
    # IAM allows two keys. At the limit the oldest goes, so a run elsewhere on the newest keeps working.
    older = existing[:-1] if len(existing) >= 2 else []
    for access_key_id in older:
        _delete_access_key(user_name, access_key_id, run)
    if older:
        click.echo(
            f"Deleted {len(older)} older Terraform state access key(s) for IAM user "
            f"{user_name!r}; any working directory using a deleted key will generate "
            "a new one on its next run."
        )
    credentials = create_access_key(user_name, run=run)
    _wait_for_access_key(credentials, spec.aws_cloud().region, run=run)
    return credentials


def access_key_ids(user_name: str, run: AwsRun = subprocess.run) -> list[str]:
    """Return the ids of an IAM user's access keys, oldest first."""
    listed = run_aws_json(
        ["iam", "list-access-keys", "--user-name", user_name], run=run
    )
    metadata = listed.get("AccessKeyMetadata", [])
    if not isinstance(metadata, list):
        msg = f"IAM user {user_name!r} returned an unexpected access key list."
        raise click.ClickException(msg)
    # IAM's CreateDate is ISO 8601 in UTC, so it sorts as text.
    keys = sorted(
        (str(item.get("CreateDate", "")), item.get("AccessKeyId"))
        for item in metadata
        if isinstance(item, dict)
    )
    return [key_id for _, key_id in keys if isinstance(key_id, str) and key_id]


def delete_access_keys(user_name: str, run: AwsRun = subprocess.run) -> None:
    """Delete every access key on an IAM user."""
    for access_key_id in access_key_ids(user_name, run=run):
        _delete_access_key(user_name, access_key_id, run)


def _delete_access_key(user_name: str, access_key_id: str, run: AwsRun) -> None:
    run_aws_ok(
        [
            "iam",
            "delete-access-key",
            "--user-name",
            user_name,
            "--access-key-id",
            access_key_id,
        ],
        run=run,
        failure=f"Could not delete an access key for IAM user {user_name!r}.",
    )


def delete_tfstate_user(spec: ClusterSpec, run: AwsRun = subprocess.run) -> None:
    """Delete the IAM user that owns this cluster's Terraform state keys."""
    user_name = tfstate_user_name(spec)
    if not iam_user_exists(user_name, run=run):
        return
    delete_access_keys(user_name, run=run)
    policy = run_aws(
        [
            "iam",
            "delete-user-policy",
            "--user-name",
            user_name,
            "--policy-name",
            user_name,
        ],
        run=run,
    )
    if (
        policy.returncode != 0
        and "NoSuchEntity" not in f"{policy.stderr} {policy.stdout}"
    ):
        detail = (policy.stderr or policy.stdout or "").strip()
        msg = f"Could not delete the policy on IAM user {user_name!r}. {detail}".strip()
        raise click.ClickException(msg)
    run_aws_ok(
        ["iam", "delete-user", "--user-name", user_name],
        run=run,
        failure=f"Could not delete IAM user {user_name!r}.",
    )


def delete_terraform_state_bucket(
    spec: ClusterSpec, run: AwsRun = subprocess.run
) -> None:
    """Delete the Terraform state bucket after its objects are removed."""
    bucket = spec.terraform_state.bucket
    result = run_aws(
        [
            "s3",
            "rb",
            f"s3://{bucket}",
            "--force",
            "--region",
            spec.aws_cloud().region,
        ],
        run=run,
    )
    if result.returncode == 0:
        return
    detail = f"{result.stderr or ''} {result.stdout or ''}"
    if "NoSuchBucket" in detail or "does not exist" in detail.lower():
        return
    msg = (
        f"Could not delete Terraform state bucket {bucket!r}. {detail.strip()}".strip()
    )
    raise click.ClickException(msg)


def _create_terraform_state_bucket(
    spec: ClusterSpec,
    create: bool,
    prompt: ConfirmFn | None,
    run: AwsRun,
) -> None:
    bucket = spec.terraform_state.bucket
    if not create:
        if prompt is None or not prompt(
            f"Terraform state bucket {bucket!r} does not exist. Create it in AWS?"
        ):
            msg = (
                f"Terraform state bucket {bucket!r} is required. "
                "Set terraform_state.create_bucket, pass --create-state-bucket, "
                "or set terraform_state.bucket to an existing bucket."
            )
            raise click.ClickException(msg)
    region = spec.aws_cloud().region
    args = ["s3api", "create-bucket", "--bucket", bucket, "--region", region]
    if region != "us-east-1":
        args.extend(
            [
                "--create-bucket-configuration",
                f"LocationConstraint={region}",
            ]
        )
    run_aws_ok(
        args, run=run, failure=f"Could not create Terraform state bucket {bucket!r}."
    )


def _state_bucket_policy(bucket: str) -> dict[str, object]:
    arn = f"arn:aws:s3:::{bucket}"
    return {
        "Version": "2012-10-17",
        "Statement": [
            {
                "Effect": "Allow",
                "Action": "s3:*",
                "Resource": [arn, f"{arn}/*"],
            }
        ],
    }


def iam_user_exists(user_name: str, run: AwsRun) -> bool:
    """Return whether the IAM user exists."""
    result = run_aws(["iam", "get-user", "--user-name", user_name], run=run)
    if result.returncode == 0:
        return True
    if "NoSuchEntity" in f"{result.stderr or ''} {result.stdout or ''}":
        return False
    detail = (result.stderr or result.stdout or "").strip()
    msg = f"Could not look up IAM user {user_name!r}. {detail}".strip()
    raise click.ClickException(msg)


def create_access_key(user_name: str, run: AwsRun) -> TerraformStateCredentials:
    """Create an access key for an IAM user."""
    created = run_aws_json(
        ["iam", "create-access-key", "--user-name", user_name], run=run
    )
    access_key = created.get("AccessKey")
    if not isinstance(access_key, dict):
        msg = f"IAM did not return an access key for user {user_name!r}."
        raise click.ClickException(msg)
    access_key_id = access_key.get("AccessKeyId")
    secret_access_key = access_key.get("SecretAccessKey")
    if not isinstance(access_key_id, str) or not isinstance(secret_access_key, str):
        msg = f"IAM did not return an access key for user {user_name!r}."
        raise click.ClickException(msg)
    return TerraformStateCredentials(access_key_id, secret_access_key)


def _wait_for_access_key(
    credentials: TerraformStateCredentials, region: str, run: AwsRun
) -> None:
    # A new access key reaches a region's servers one by one, so one that was
    # just accepted can still be refused by the next request.
    accepted = 0
    refusal = ""
    for _ in range(ACCESS_KEY_CHECKS):
        result = run_aws(
            ["sts", "get-caller-identity", "--region", region],
            run=run,
            env=access_key_environ(credentials.environ()),
        )
        if result.returncode == 0:
            accepted += 1
            if accepted == ACCESS_KEY_ACCEPTED_IN_A_ROW:
                return
        else:
            accepted = 0
            refusal = (result.stderr or result.stdout or "").strip()
        time.sleep(2)
    msg = f"New Terraform state access key was not accepted by AWS. {refusal}".strip()
    raise click.ClickException(msg)


def run_aws_ok(
    args: list[str],
    run: AwsRun,
    failure: str | None = None,
    stdin: str | None = None,
) -> None:
    """Run the AWS CLI and raise when it fails."""
    result = run_aws(args, run=run, stdin=stdin)
    if result.returncode == 0:
        return
    detail = (result.stderr or result.stdout or "").strip()
    prefix = failure or f"aws {' '.join(args)} failed."
    msg = f"{prefix} {detail}".strip()
    raise click.ClickException(msg)


def run_aws_json(args: list[str], run: AwsRun) -> dict[str, object]:
    """Run the AWS CLI and return its JSON object output."""
    result = run_aws(args, run=run)
    if result.returncode != 0:
        detail = (result.stderr or result.stdout or "").strip()
        msg = f"aws {' '.join(args)} failed. {detail}".strip()
        raise click.ClickException(msg)
    try:
        payload = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        msg = f"aws {' '.join(args)} returned invalid JSON."
        raise click.ClickException(msg) from exc
    if not isinstance(payload, dict):
        msg = f"aws {' '.join(args)} returned invalid JSON."
        raise click.ClickException(msg)
    return payload
