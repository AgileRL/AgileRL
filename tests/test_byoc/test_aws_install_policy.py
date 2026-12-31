# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""Every AWS call ``arena clusters create`` and ``destroy`` make is allowed by
the policy of the identity that makes it.

The policies cover shared account bootstrap, cluster provisioning and deferred
cleanup. A new AWS CLI call or Terraform resource type fails here until a
policy allows it.
"""

from __future__ import annotations

import ast
import re
from fnmatch import fnmatchcase
from importlib.resources import files
from pathlib import Path

from agilerl.byoc.provisioning.providers.aws import provider as aws_provider
from agilerl.byoc.provisioning.providers.aws.provider import caller_iam_resources
from agilerl.byoc.provisioning.providers.aws.provisioner import (
    caller_policy,
    provisioner_policy,
)

ACCOUNT = "123456789012"
AWS_PROVIDER_DIR = Path(aws_provider.__file__).parent
TERRAFORM_MODULE = (
    Path(str(files("agilerl.byoc.provisioning.terraform_modules"))) / "aws"
)
PROVISIONER_ARN = f"arn:aws:iam::{ACCOUNT}:user/byoc-provisioner"

# The IAM service prefix of each AWS CLI service the provider calls.
IAM_PREFIXES = {
    "autoscaling": "autoscaling",
    "ec2": "ec2",
    "efs": "elasticfilesystem",
    "eks": "eks",
    "elbv2": "elasticloadbalancing",
    "iam": "iam",
    "s3": "s3",
    "s3api": "s3",
    "service-quotas": "servicequotas",
    "sts": "sts",
}
# Commands whose IAM actions are not their own name. ``configure`` only edits
# the local AWS config.
IAM_ACTIONS_OF = {
    ("configure", "--profile"): (),
    ("configure", "get"): (),
    ("configure", "set"): (),
    ("ec2", "wait"): ("ec2:DescribeNatGateways",),
    ("eks", "update-kubeconfig"): ("eks:DescribeCluster",),
    ("iam", "create-user"): ("iam:CreateUser", "iam:TagUser"),
    ("s3", "rb"): ("s3:ListBucket", "s3:DeleteObject", "s3:DeleteBucket"),
    ("s3api", "head-bucket"): ("s3:ListBucket",),
}
AWS_RUNNERS = {"run_aws", "run_aws_json", "run_aws_ok"}
COMMAND = re.compile(r"[a-z][a-z0-9-]*\Z")

# What the provisioner user needs to create each Terraform type in the module.
TERRAFORM_CREATE_ACTIONS = {
    "aws_autoscaling_group_tag": ("autoscaling:CreateOrUpdateTags",),
    "aws_availability_zones": ("ec2:DescribeAvailabilityZones",),
    "aws_caller_identity": ("sts:GetCallerIdentity",),
    "aws_ec2_instance_type_offerings": ("ec2:DescribeInstanceTypeOfferings",),
    "aws_efs_file_system": ("elasticfilesystem:CreateFileSystem",),
    "aws_efs_mount_target": ("elasticfilesystem:CreateMountTarget",),
    "aws_eks_addon": ("eks:CreateAddon",),
    "aws_eks_cluster": (
        "eks:CreateCluster",
        "iam:CreateServiceLinkedRole",
        "iam:PassRole",
    ),
    "aws_eks_node_group": ("eks:CreateNodegroup", "iam:PassRole"),
    "aws_eks_pod_identity_association": (
        "eks:CreatePodIdentityAssociation",
        "iam:PassRole",
    ),
    "aws_iam_access_key": ("iam:CreateAccessKey",),
    "aws_iam_instance_profile": (
        "iam:AddRoleToInstanceProfile",
        "iam:CreateInstanceProfile",
    ),
    "aws_iam_policy": ("iam:CreatePolicy",),
    "aws_iam_policy_document": (),
    "aws_iam_role": ("iam:CreateRole",),
    "aws_iam_role_policy": ("iam:PutRolePolicy",),
    "aws_iam_role_policy_attachment": ("iam:AttachRolePolicy",),
    "aws_iam_user": ("iam:CreateUser",),
    "aws_iam_user_policy": ("iam:PutUserPolicy",),
    "aws_internet_gateway": ("ec2:CreateInternetGateway",),
    "aws_launch_template": ("ec2:CreateLaunchTemplate",),
    "aws_route": ("ec2:CreateRoute",),
    "aws_route_table": ("ec2:CreateRouteTable",),
    "aws_route_table_association": ("ec2:AssociateRouteTable",),
    "aws_s3_bucket": ("s3:CreateBucket",),
    "aws_s3_bucket_lifecycle_configuration": ("s3:PutLifecycleConfiguration",),
    "aws_s3_bucket_public_access_block": ("s3:PutBucketPublicAccessBlock",),
    "aws_security_group": ("ec2:CreateSecurityGroup",),
    "aws_subnet": ("ec2:CreateSubnet",),
    "aws_vpc": ("ec2:CreateVpc",),
    "aws_vpc_endpoint": ("ec2:CreateVpcEndpoint",),
    "aws_vpc_peering_connection": ("ec2:CreateVpcPeeringConnection",),
    "aws_vpc_peering_connection_accepter": ("ec2:AcceptVpcPeeringConnection",),
    "aws_vpc_security_group_egress_rule": ("ec2:AuthorizeSecurityGroupEgress",),
    "aws_vpc_security_group_ingress_rule": ("ec2:AuthorizeSecurityGroupIngress",),
}
# What Terraform needs, as the calling identity, to read and delete the IAM
# types destroy leaves to that identity.
TERRAFORM_DESTROY_ACTIONS = {
    "aws_iam_access_key": ("iam:ListAccessKeys", "iam:DeleteAccessKey"),
    "aws_iam_instance_profile": (
        "iam:GetInstanceProfile",
        "iam:RemoveRoleFromInstanceProfile",
        "iam:DeleteInstanceProfile",
    ),
    "aws_iam_policy": (
        "iam:GetPolicy",
        "iam:GetPolicyVersion",
        "iam:ListPolicyVersions",
        "iam:DeletePolicyVersion",
        "iam:DeletePolicy",
    ),
    "aws_iam_role": (
        "iam:GetRole",
        "iam:ListAttachedRolePolicies",
        "iam:ListRolePolicies",
        "iam:ListInstanceProfilesForRole",
        "iam:DeleteRole",
    ),
    "aws_iam_role_policy": ("iam:GetRolePolicy", "iam:DeleteRolePolicy"),
    "aws_iam_role_policy_attachment": (
        "iam:ListAttachedRolePolicies",
        "iam:DetachRolePolicy",
    ),
    "aws_iam_user": ("iam:GetUser", "iam:ListGroupsForUser", "iam:DeleteUser"),
    "aws_iam_user_policy": ("iam:GetUserPolicy", "iam:DeleteUserPolicy"),
}


def iam_actions(service: str, command: str) -> tuple[str, ...]:
    """The IAM actions one AWS CLI command needs."""
    if (service, command) in IAM_ACTIONS_OF:
        return IAM_ACTIONS_OF[(service, command)]
    name = "".join(word.capitalize() for word in command.split("-"))
    return (f"{IAM_PREFIXES[service]}:{name}",)


def allows(policy: dict, action: str, resource: str = "*") -> bool:
    """Whether an Allow statement covers *action* on *resource*.

    IAM matches actions ignoring case. A resource of ``*`` stands for one the
    caller can't name, which only a ``*`` statement covers.
    """
    for statement in policy["Statement"]:
        if statement["Effect"] != "Allow":
            continue
        actions = statement["Action"]
        resources = statement["Resource"]
        if isinstance(actions, str):
            actions = [actions]
        if isinstance(resources, str):
            resources = [resources]
        if any(
            fnmatchcase(action.lower(), pattern.lower()) for pattern in actions
        ) and any(fnmatchcase(resource, pattern) for pattern in resources):
            return True
    return False


def string_words(node: ast.List) -> list[str | None]:
    return [
        element.value
        if isinstance(element, ast.Constant) and isinstance(element.value, str)
        else None
        for element in node.elts[:3]
    ]


def aws_cli_calls() -> list[tuple[str, str, str]]:
    """Each AWS CLI command line written in the AWS provider, as (where, service, command).

    A command line is a list of strings starting with the service and command,
    after the ``aws`` executable or not.
    """
    calls = []
    for path in sorted(AWS_PROVIDER_DIR.glob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.List):
                continue
            words = string_words(node)
            start = 1 if words and words[0] is None else 0
            service, command = [*words[start : start + 2], None, None][:2]
            if (
                service in {*IAM_PREFIXES, "configure"}
                and command
                and COMMAND.match(command)
            ):
                calls.append((f"{path.name}:{node.lineno}", service, command))
    return calls


def unknown_services() -> list[str]:
    """AWS CLI services passed straight to an AWS runner that have no IAM prefix here."""
    unknown = []
    for path in sorted(AWS_PROVIDER_DIR.glob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id in AWS_RUNNERS
                and node.args
                and isinstance(node.args[0], ast.List)
            ):
                continue
            service = string_words(node.args[0])[0]
            if service not in {*IAM_PREFIXES, "configure"}:
                unknown.append(f"{path.name}:{node.lineno}: {service}")
    return unknown


def terraform_types() -> set[str]:
    """Every resource and data source type in the AWS Terraform module."""
    found: set[str] = set()
    for path in TERRAFORM_MODULE.glob("*.tf"):
        text = path.read_text(encoding="utf-8")
        found.update(
            re.findall(r'^(?:resource|data) "([a-z0-9_]+)"', text, re.MULTILINE)
        )
    return found


def test_every_aws_cli_service_the_provider_calls_has_an_iam_prefix() -> None:
    assert not unknown_services()


def test_the_provisioner_user_may_make_every_aws_cli_call_in_the_provider() -> None:
    calls = aws_cli_calls()
    policy = provisioner_policy(PROVISIONER_ARN)

    denied = [
        f"{where}: aws {service} {command} needs {action}"
        for where, service, command in calls
        for action in iam_actions(service, command)
        if not allows(policy, action)
    ]

    assert ("service-quotas", "list-service-quotas") in {(s, c) for _, s, c in calls}
    assert not denied, "\n".join(denied)


def test_both_policies_still_allow_the_quota_read_older_clis_make() -> None:
    policies = (provisioner_policy(PROVISIONER_ARN), caller_policy())

    assert all(
        allows(policy, action)
        for policy in policies
        for action in iam_actions("service-quotas", "get-service-quota")
    )


def test_the_provisioner_user_may_create_every_terraform_type_in_the_module() -> None:
    types = terraform_types()
    policy = provisioner_policy(PROVISIONER_ARN)

    unlisted = sorted(types - TERRAFORM_CREATE_ACTIONS.keys())
    denied = [
        f"{kind} needs {action}"
        for kind in sorted(types & TERRAFORM_CREATE_ACTIONS.keys())
        for action in TERRAFORM_CREATE_ACTIONS[kind]
        if not allows(policy, action)
    ]

    assert not unlisted, f"say what these need in TERRAFORM_CREATE_ACTIONS: {unlisted}"
    assert not denied, "\n".join(denied)


def test_the_install_policy_may_delete_the_iam_destroy_leaves_to_the_caller() -> None:
    kinds = {
        address.split(".")[0] for address in caller_iam_resources(delete_storage=True)
    }

    denied = [
        f"{kind} needs {action}"
        for kind in sorted(kinds)
        for action in TERRAFORM_DESTROY_ACTIONS[kind]
        if not allows(caller_policy(), action)
    ]

    assert not denied, "\n".join(denied)
