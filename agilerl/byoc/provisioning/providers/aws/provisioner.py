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
    create_access_key,
    run_aws,
    run_aws_json,
    run_aws_ok,
)

PROVISIONER_USER = "byoc-provisioner"
PROVISIONER_POLICY = "byoc-provision"
PROVISIONER_PROFILE = "byoc"
PROFILE_NOT_WRITTEN = f"Could not write AWS profile {PROVISIONER_PROFILE!r}."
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

CLUSTER_RESOURCE_ACTIONS = (
    "autoscaling:*",
    "ec2:*",
    "eks:*",
    "elasticfilesystem:*",
    "elasticloadbalancing:*",
)
# IAM a cluster's own identity reads anywhere in the account, and changes only on
# names that start with the cluster's.
CLUSTER_IAM_READ_ACTIONS = (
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
    "iam:ListGroupsForUser",
    "iam:ListInstanceProfilesForRole",
    "iam:ListPolicies",
    "iam:ListPolicyVersions",
    "iam:ListRolePolicies",
    "iam:ListRoleTags",
    "iam:ListRoles",
    "iam:ListUserPolicies",
    "iam:ListUserTags",
)
CLUSTER_IAM_WRITE_ACTIONS = (
    "iam:AddRoleToInstanceProfile",
    "iam:AttachRolePolicy",
    "iam:CreateAccessKey",
    "iam:CreateInstanceProfile",
    "iam:CreatePolicy",
    "iam:CreatePolicyVersion",
    "iam:CreateRole",
    "iam:CreateUser",
    "iam:DeleteAccessKey",
    "iam:DeleteInstanceProfile",
    "iam:DeletePolicy",
    "iam:DeletePolicyVersion",
    "iam:DeleteRole",
    "iam:DeleteRolePolicy",
    "iam:DeleteUser",
    "iam:DeleteUserPolicy",
    "iam:DetachRolePolicy",
    "iam:PassRole",
    "iam:PutRolePolicy",
    "iam:PutUserPolicy",
    "iam:RemoveRoleFromInstanceProfile",
    "iam:TagInstanceProfile",
    "iam:TagPolicy",
    "iam:TagRole",
    "iam:TagUser",
    "iam:UntagRole",
    "iam:UntagUser",
    "iam:UpdateAssumeRolePolicy",
    "iam:UpdateRole",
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
                "Action": [*CLUSTER_RESOURCE_ACTIONS, "s3:*"],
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


def cluster_policy(account_id: str, cluster_name: str) -> dict[str, object]:
    """Return the policy of a customer identity that creates and destroys one cluster.

    It reads all IAM, but changes only roles, users, policies and instance
    profiles named after the cluster, as Terraform and the CLI name them.

    :param account_id: The AWS account the cluster is in.
    :param cluster_name: The cluster's name in that account.
    :return: IAM policy document.
    """
    iam = f"arn:aws:iam::{account_id}"
    bucket = f"arn:aws:s3:::{cluster_name}-*"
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
                "Sid": "ClusterResources",
                "Effect": "Allow",
                "Action": list(CLUSTER_RESOURCE_ACTIONS),
                "Resource": "*",
            },
            {
                "Sid": "ClusterBuckets",
                "Effect": "Allow",
                "Action": "s3:*",
                "Resource": [bucket, f"{bucket}/*"],
            },
            {
                "Sid": "ClusterIamRead",
                "Effect": "Allow",
                "Action": list(CLUSTER_IAM_READ_ACTIONS),
                "Resource": "*",
            },
            {
                "Sid": "ClusterIamWrite",
                "Effect": "Allow",
                "Action": list(CLUSTER_IAM_WRITE_ACTIONS),
                "Resource": [
                    f"{iam}:{kind}/{cluster_name}-*"
                    for kind in ("role", "user", "policy", "instance-profile")
                ],
            },
            {
                "Sid": "ServiceLinkedRoles",
                "Effect": "Allow",
                "Action": "iam:CreateServiceLinkedRole",
                "Resource": f"{iam}:role/aws-service-role/*",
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
    # AWS still signs with the token under this older name, which other sign-in
    # tools write and ``aws configure set`` can't change.
    if _profile_value("aws_security_token", run):
        msg = (
            f"AWS profile {PROVISIONER_PROFILE!r} holds temporary credentials. In "
            "~/.aws/credentials, or the file AWS_SHARED_CREDENTIALS_FILE names, "
            f"delete the aws_security_token line under [{PROVISIONER_PROFILE}]. "
            "Then run this command again."
        )
        raise click.ClickException(msg)
    saved_key_id = _profile_value("aws_access_key_id", run)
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
    if saved_key_id not in active:
        _write_new_key(len(metadata), region, run)
    _clear_session_token(run)
    _wait_for_profile(run)


def _write_new_key(existing: int, region: str, run: AwsRun) -> None:
    """Make the user an access key and save it in the profile, with *region*.

    :param existing: How many keys the user has; IAM allows two.
    """
    if existing >= 2:
        msg = (
            f"IAM user {PROVISIONER_USER!r} already has two access keys, and neither "
            f"matches AWS profile {PROVISIONER_PROFILE!r}. Delete an unused key and "
            "retry."
        )
        raise click.ClickException(msg)
    key = create_access_key(PROVISIONER_USER, run=run)
    # ``aws configure`` asks for the key, its secret, the region and the output
    # format. An empty answer keeps the profile's own.
    answers = (key.access_key_id, key.secret_access_key, region, "")
    run_aws_ok(
        ["configure", "--profile", PROVISIONER_PROFILE],
        run=run,
        failure=PROFILE_NOT_WRITTEN,
        stdin="".join(f"{answer}\n" for answer in answers),
    )


def _profile_value(name: str, run: AwsRun) -> str:
    saved = run_aws(
        ["configure", "get", name, "--profile", PROVISIONER_PROFILE], run=run
    )
    return saved.stdout.strip() if saved.returncode == 0 else ""


def _clear_session_token(run: AwsRun) -> None:
    """Empty the session token temporary credentials left; AWS refuses the user's key with it."""
    if _profile_value("aws_session_token", run):
        run_aws_ok(
            [
                "configure",
                "set",
                "aws_session_token",
                "",
                "--profile",
                PROVISIONER_PROFILE,
            ],
            run=run,
            failure=PROFILE_NOT_WRITTEN,
        )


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
    msg = (
        f"AWS did not accept profile {PROVISIONER_PROFILE!r}. {detail} Delete any "
        f"session token line under [profile {PROVISIONER_PROFILE}] in ~/.aws/config, "
        "then run this command again."
    )
    raise click.ClickException(msg)
