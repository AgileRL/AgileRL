# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""The policy for a customer's own AWS identity allows all ``arena clusters create`` and
``destroy`` do, and lets that identity change no IAM or S3 resource but the cluster's.
"""

from __future__ import annotations

import pytest

from agilerl.byoc.provisioning.providers.aws.provider import caller_iam_resources
from agilerl.byoc.provisioning.providers.aws.provisioner import cluster_policy

from .test_aws_install_policy import (
    ACCOUNT,
    TERRAFORM_CREATE_ACTIONS,
    TERRAFORM_DESTROY_ACTIONS,
    allows,
    aws_cli_calls,
    iam_actions,
    terraform_types,
)

CLUSTER = "lab-aws-0a1b2c3d"
POLICY = cluster_policy(ACCOUNT, CLUSTER)


def resource_of(action: str, cluster: str) -> str:
    """A resource of *cluster* that *action* works on, or ``*`` where any will do."""
    service, name = action.split(":")
    if service == "s3":
        return f"arn:aws:s3:::{cluster}-tfstate"
    if service != "iam":
        return "*"
    if name == "CreateServiceLinkedRole":
        return f"arn:aws:iam::{ACCOUNT}:role/aws-service-role/eks.amazonaws.com/x"
    if "InstanceProfile" in name:
        return f"arn:aws:iam::{ACCOUNT}:instance-profile/{cluster}-job-vm"
    if "User" in name or "AccessKey" in name:
        return f"arn:aws:iam::{ACCOUNT}:user/{cluster}-tfstate"
    if "Role" in name:
        return f"arn:aws:iam::{ACCOUNT}:role/{cluster}-eks-node"
    return f"arn:aws:iam::{ACCOUNT}:policy/{cluster}-lbc"


def test_it_allows_every_aws_cli_call_the_provider_makes() -> None:
    denied = [
        f"{where}: aws {service} {command} needs {action}"
        for where, service, command in aws_cli_calls()
        for action in iam_actions(service, command)
        if not allows(POLICY, action, resource_of(action, CLUSTER))
    ]

    assert not denied, "\n".join(denied)


def test_it_allows_terraform_to_create_the_cluster_and_delete_its_iam() -> None:
    created = {
        action
        for kind in terraform_types()
        for action in TERRAFORM_CREATE_ACTIONS[kind]
    }
    deleted = {
        action
        for address in caller_iam_resources(delete_storage=True)
        for action in TERRAFORM_DESTROY_ACTIONS[address.split(".")[0]]
    }

    denied = [
        action
        for action in sorted(created | deleted)
        if not allows(POLICY, action, resource_of(action, CLUSTER))
    ]

    assert not denied, "\n".join(denied)


@pytest.mark.parametrize(
    "action",
    [
        "iam:CreateAccessKey",
        "iam:PutUserPolicy",
        "iam:DeleteRole",
        "iam:PassRole",
        "iam:DeletePolicy",
        "iam:DeleteInstanceProfile",
        "s3:GetObject",
        "s3:DeleteBucket",
    ],
)
@pytest.mark.parametrize("name", ["payroll", f"{CLUSTER}2"])
def test_it_refuses_changes_to_anything_named_otherwise(action: str, name: str) -> None:
    assert not allows(POLICY, action, resource_of(action, name))
