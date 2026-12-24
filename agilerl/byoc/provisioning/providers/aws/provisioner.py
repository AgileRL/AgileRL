# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""Dedicated IAM user that runs AWS cluster provisioning."""

from __future__ import annotations

import json
import os
import re
import subprocess
import time

import click

from agilerl.byoc.provisioning.providers.aws.spec import AWS_ACCOUNT_ID_PATTERN
from agilerl.byoc.provisioning.providers.aws.terraform import (
    AwsRun,
    run_aws,
    run_aws_json,
    run_aws_ok,
)

PROVISIONER_USER = "byoc-provisioner"
PROVISIONER_POLICY = "byoc-provision"
PROVISIONER_PROFILE = "byoc"
PROVISIONER_IAM_ACTIONS = (
    "iam:AddRoleToInstanceProfile",
    "iam:AttachRolePolicy",
    "iam:CreateAccessKey",
    "iam:CreateInstanceProfile",
    "iam:CreatePolicy",
    "iam:CreatePolicyVersion",
    "iam:CreateRole",
    "iam:CreateServiceLinkedRole",
    "iam:CreateUser",
    "iam:DeleteAccessKey",
    "iam:DeletePolicy",
    "iam:DeletePolicyVersion",
    "iam:DeleteRole",
    "iam:DeleteRolePolicy",
    "iam:DeleteUser",
    "iam:DeleteUserPolicy",
    "iam:DetachRolePolicy",
    "iam:GetInstanceProfile",
    "iam:GetPolicy",
    "iam:GetPolicyVersion",
    "iam:GetRole",
    "iam:GetRolePolicy",
    "iam:GetServiceLinkedRoleDeletionStatus",
    "iam:GetUser",
    "iam:GetUserPolicy",
    "iam:ListAccessKeys",
    "iam:ListAttachedRolePolicies",
    "iam:ListPolicies",
    "iam:ListPolicyVersions",
    "iam:ListRolePolicies",
    "iam:ListRoleTags",
    "iam:ListRoles",
    "iam:ListUserPolicies",
    "iam:ListUserTags",
    "iam:PassRole",
    "iam:PutRolePolicy",
    "iam:PutUserPolicy",
    "iam:TagInstanceProfile",
    "iam:TagPolicy",
    "iam:TagRole",
    "iam:TagUser",
    "iam:UntagRole",
    "iam:UntagUser",
    "iam:UpdateAssumeRolePolicy",
    "iam:UpdateRole",
)
# The GPU quota reads that pick a cluster's job regions. Service Quotas has no
# resource-level permissions for them. Older CLIs read each quota with
# GetServiceQuota, so they keep working under a policy this CLI writes.
GPU_QUOTA_ACTIONS = (
    "servicequotas:GetAWSDefaultServiceQuota",
    "servicequotas:GetServiceQuota",
    "servicequotas:ListServiceQuotas",
)
# What the calling identity does to the provisioner user before switching to it.
CALLER_SETUP_ACTIONS = (
    "iam:CreateAccessKey",
    "iam:CreateUser",
    "iam:PutUserPolicy",
    "iam:TagUser",
)
# The calling identity looks up the provisioner user and its keys, and destroy
# deletes, as that identity, the cluster's roles, policies and instance profile
# and the storage and state-bucket users.
CALLER_IAM_ACTIONS = (
    "iam:DeleteAccessKey",
    "iam:DeleteInstanceProfile",
    "iam:DeletePolicy",
    "iam:DeletePolicyVersion",
    "iam:DeleteRole",
    "iam:DeleteRolePolicy",
    "iam:DeleteUser",
    "iam:DeleteUserPolicy",
    "iam:DetachRolePolicy",
    "iam:GetInstanceProfile",
    "iam:GetPolicy",
    "iam:GetPolicyVersion",
    "iam:GetRole",
    "iam:GetRolePolicy",
    "iam:GetUser",
    "iam:GetUserPolicy",
    "iam:ListAccessKeys",
    "iam:ListAttachedRolePolicies",
    "iam:ListGroupsForUser",
    "iam:ListInstanceProfilesForRole",
    "iam:ListPolicyVersions",
    "iam:ListRolePolicies",
    "iam:RemoveRoleFromInstanceProfile",
)
# Destroy looks up the state bucket as the calling identity, and with the
# storage deletes it last.
CALLER_STATE_BUCKET_ACTIONS = (
    "s3:DeleteBucket",
    "s3:DeleteObject",
    "s3:ListBucket",
)


def provisioner_policy(user_arn: str) -> dict[str, object]:
    """Return the inline policy for the provisioner user.

    It creates cluster roles, the storage user, and the state-bucket user, but
    cannot change its own policies or keys.

    :param user_arn: ARN of the provisioner user.
    :return: IAM policy document.
    """
    return {
        "Version": "2012-10-17",
        "Statement": [
            {
                "Sid": "ClusterResources",
                "Effect": "Allow",
                "Action": [
                    "autoscaling:*",
                    "ec2:*",
                    "eks:*",
                    "elasticfilesystem:*",
                    "elasticloadbalancing:*",
                    "s3:*",
                ],
                "Resource": "*",
            },
            {
                "Sid": "IamForProvisionedResources",
                "Effect": "Allow",
                "Action": list(PROVISIONER_IAM_ACTIONS),
                "Resource": "*",
            },
            {
                "Sid": "CallerIdentity",
                "Effect": "Allow",
                "Action": "sts:GetCallerIdentity",
                "Resource": "*",
            },
            {
                "Sid": "GpuQuota",
                "Effect": "Allow",
                "Action": list(GPU_QUOTA_ACTIONS),
                "Resource": "*",
            },
            {
                "Sid": "DenyChangingThisUser",
                "Effect": "Deny",
                "Action": [
                    "iam:AddUserToGroup",
                    "iam:AttachUserPolicy",
                    "iam:CreateAccessKey",
                    "iam:DeleteUser",
                    "iam:DeleteUserPolicy",
                    "iam:DetachUserPolicy",
                    "iam:PutUserPolicy",
                ],
                "Resource": user_arn,
            },
        ],
    }


def caller_policy() -> dict[str, object]:
    """Return permissions for AWS bootstrap, quota lookup and deferred cleanup.

    :return: IAM policy document.
    """
    return {
        "Version": "2012-10-17",
        "Statement": [
            {
                "Sid": "CallerIdentity",
                "Effect": "Allow",
                "Action": "sts:GetCallerIdentity",
                "Resource": "*",
            },
            {
                "Sid": "GpuQuota",
                "Effect": "Allow",
                "Action": list(GPU_QUOTA_ACTIONS),
                "Resource": "*",
            },
            {
                "Sid": "SetUpProvisioner",
                "Effect": "Allow",
                "Action": list(CALLER_SETUP_ACTIONS),
                "Resource": f"arn:aws:iam::*:user/{PROVISIONER_USER}",
            },
            {
                "Sid": "ClusterIam",
                "Effect": "Allow",
                "Action": list(CALLER_IAM_ACTIONS),
                "Resource": "*",
            },
            {
                "Sid": "StateBucket",
                "Effect": "Allow",
                "Action": list(CALLER_STATE_BUCKET_ACTIONS),
                "Resource": "*",
            },
        ],
    }


def require_caller_account(
    account_id: str | None,
    run: AwsRun = subprocess.run,
    cluster_teardown: bool = False,
) -> str:
    """Verify the selected AWS identity, using its account for legacy specs."""
    profile = os.getenv("AWS_PROFILE")
    default_profile = os.getenv("AWS_DEFAULT_PROFILE")
    if profile and default_profile and profile != default_profile:
        msg = (
            "Set only one of AWS_PROFILE or AWS_DEFAULT_PROFILE, or set both to "
            "the same value."
        )
        raise click.ClickException(msg)
    if (profile or default_profile) and any(
        os.getenv(name)
        for name in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN")
    ):
        msg = "Use either an AWS profile or AWS environment credentials, not both."
        raise click.ClickException(msg)
    identity = run_aws_json(["sts", "get-caller-identity", "--output", "json"], run)
    caller = str(identity.get("Account", ""))
    if not re.fullmatch(AWS_ACCOUNT_ID_PATTERN, caller):
        msg = "AWS STS did not return a valid caller account."
        raise click.ClickException(msg)
    arn = identity.get("Arn")
    if isinstance(arn, str) and arn.endswith(":root"):
        msg = "Use an AWS IAM role or user. EKS cannot authenticate the root user."
        raise click.ClickException(msg)
    if isinstance(arn, str) and f":sts::{caller}:federated-user/" in arn:
        msg = (
            "Use an AWS IAM user or an assumed IAM role. EKS cannot create an access "
            "entry for an STS GetFederationToken session."
        )
        raise click.ClickException(msg)
    if not isinstance(arn, str) or not re.fullmatch(
        rf"arn:[^:]+:(?:iam::{caller}:(?:role|user)|sts::{caller}:assumed-role)/[^:]+",
        arn,
    ):
        msg = "AWS STS did not return an IAM user or role ARN for the caller account."
        raise click.ClickException(msg)
    if cluster_teardown and arn.endswith(f":user/{PROVISIONER_USER}"):
        msg = (
            "The shared byoc-provisioner user cannot delete cluster IAM roles. "
            "Select a same-account identity with EKS access and IAM cleanup permissions."
        )
        raise click.ClickException(msg)
    if account_id is not None and caller != account_id:
        msg = (
            f"This cluster belongs to AWS account {account_id}, but the current AWS "
            f"credentials are for account {caller}. Sign in to account {account_id} "
            "and rerun the command."
        )
        raise click.ClickException(msg)
    return caller


def bootstrap_provisioner(
    account_id: str, region: str, run: AwsRun = subprocess.run
) -> None:
    """Set up the shared AWS provisioner and its local profile for this account."""
    require_caller_account(account_id, run)
    user_arn = _ensure_user(run)
    run_aws_ok(
        [
            "iam",
            "put-user-policy",
            "--user-name",
            PROVISIONER_USER,
            "--policy-name",
            PROVISIONER_POLICY,
            "--policy-document",
            json.dumps(provisioner_policy(user_arn)),
        ],
        run=run,
    )
    _ensure_profile_key(region, run)


def _ensure_user(run: AwsRun) -> str:
    """Return the provisioner user ARN, creating the user when it is missing."""
    found = run_aws(["iam", "get-user", "--user-name", PROVISIONER_USER], run=run)
    if found.returncode != 0:
        detail = (found.stderr or found.stdout or "").strip()
        if "NoSuchEntity" not in detail:
            msg = f"Could not look up IAM user {PROVISIONER_USER!r}. {detail}".strip()
            raise click.ClickException(msg)
        payload = run_aws_json(
            [
                "iam",
                "create-user",
                "--user-name",
                PROVISIONER_USER,
                "--tags",
                "Key=Purpose,Value=byoc-provisioning",
            ],
            run=run,
        )
    else:
        payload = json.loads(found.stdout)
    user = payload.get("User")
    arn = user.get("Arn") if isinstance(user, dict) else None
    if not isinstance(arn, str) or not arn:
        msg = f"IAM did not return an ARN for user {PROVISIONER_USER!r}."
        raise click.ClickException(msg)
    return arn


def _ensure_profile_key(region: str, run: AwsRun) -> None:
    """Keep the profile key when it belongs to the user, otherwise create one."""
    saved = run_aws(
        ["configure", "get", "aws_access_key_id", "--profile", PROVISIONER_PROFILE],
        run=run,
    )
    saved_key_id = saved.stdout.strip() if saved.returncode == 0 else ""
    listed = run_aws_json(
        ["iam", "list-access-keys", "--user-name", PROVISIONER_USER], run=run
    )
    metadata = listed.get("AccessKeyMetadata", [])
    if not isinstance(metadata, list):
        msg = f"IAM user {PROVISIONER_USER!r} returned an unexpected access key list."
        raise click.ClickException(msg)
    active = {
        item.get("AccessKeyId")
        for item in metadata
        if isinstance(item, dict) and item.get("Status") == "Active"
    }
    if saved_key_id and saved_key_id in active:
        return
    if len(metadata) >= 2:
        msg = (
            f"IAM user {PROVISIONER_USER!r} already has two access keys, and neither "
            f"matches AWS profile {PROVISIONER_PROFILE!r}. Delete an unused key and "
            "retry."
        )
        raise click.ClickException(msg)
    created = run_aws_json(
        ["iam", "create-access-key", "--user-name", PROVISIONER_USER], run=run
    )
    access_key = created.get("AccessKey")
    if not isinstance(access_key, dict):
        msg = f"IAM did not return an access key for user {PROVISIONER_USER!r}."
        raise click.ClickException(msg)
    for name, value in (
        ("aws_access_key_id", access_key.get("AccessKeyId")),
        ("aws_secret_access_key", access_key.get("SecretAccessKey")),
        ("region", region),
    ):
        run_aws_ok(
            ["configure", "set", name, str(value), "--profile", PROVISIONER_PROFILE],
            run=run,
            failure=f"Could not write AWS profile {PROVISIONER_PROFILE!r}.",
        )
    _wait_for_profile(run)


def _wait_for_profile(run: AwsRun) -> None:
    # IAM rejects a new access key for several seconds after it is created.
    for _ in range(30):
        result = run_aws(
            ["sts", "get-caller-identity", "--profile", PROVISIONER_PROFILE], run=run
        )
        if result.returncode == 0:
            return
        time.sleep(2)
    detail = (result.stderr or result.stdout or "").strip()
    msg = f"New provisioner access key was not accepted by AWS. {detail}".strip()
    raise click.ClickException(msg)
