# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""Per-job VM setup: the AWS job network and destroy check, and the Nebius nodes' account."""

from __future__ import annotations

import copy
import json
import re
import subprocess
import threading
import time
from dataclasses import replace
from pathlib import Path

import click
import pytest

from agilerl.byoc import cloud
from agilerl.byoc.cloud import with_quota_regions
from agilerl.byoc.provisioning.defaults import CLUSTER_DEFAULTS
from agilerl.byoc.provisioning.providers import get_provider
from agilerl.byoc.provisioning.providers.aws import provider as aws_provider
from agilerl.byoc.provisioning.providers.aws import terraform as aws_terraform
from agilerl.byoc.provisioning.providers.aws.jobs import (
    GPU_QUOTA_CODES,
    JOB_NETWORK_KEYS,
    JOB_NETWORK_OPTIONAL_KEYS,
    UPGRADE_HINT,
    delete_job_leftovers,
    job_machines,
    regions_with_gpu_quota,
)
from agilerl.byoc.provisioning.providers.azure.provider import AZURE
from agilerl.byoc.provisioning.providers.base import BeforeDestroy
from agilerl.byoc.provisioning.providers.nebius import ephemeral
from agilerl.byoc.provisioning.providers.nebius import provider as nebius_provider
from agilerl.byoc.provisioning.providers.nebius import terraform as nebius_terraform
from agilerl.byoc.provisioning.providers.nebius.provider import validate_nebius_spec
from agilerl.byoc.provisioning.spec import ClusterSpec
from agilerl.byoc.provisioning.terraform import (
    TerraformRunner,
    checked_job_network,
)

from .azure_world import GPU, AzureWorld
from .azure_world import HOME as AZ_HOME
from .azure_world import WEST as AZ_WEST
from .nebius_world import ACCOUNT, NAME, World
from .test_azure_lifecycle import spec as azure_spec
from .test_module_catalog import MOST_REGIONS, azure_plan
from .test_provisioned_cluster_spec import AWS_SPEC, NEBIUS_SPEC

JOB_NETWORK = {
    "instanceProfile": "acme-0a1b2c3d-job-vm",
    "subnetIds": ["subnet-0a", "subnet-0b"],
    "securityGroupId": "sg-0c",
    "vpcCidr": "10.0.0.0/16",
}


def tagged(prefix: str | None, name: str | None = None) -> list[dict[str, str]]:
    """The tags of a resource with *prefix* as its ``arena:provisioner`` tag and *name*."""
    tags = [] if prefix is None else [{"Key": "arena:provisioner", "Value": prefix}]
    return tags if name is None else [*tags, {"Key": "Name", "Value": name}]


class FakeAws:
    """Answers ``aws ec2 describe-*`` with all the account has, and records the calls.

    It ignores the filters, as a listing of everything would come back.
    """

    def __init__(
        self,
        instances: dict[str, list[dict[str, str]]],
        reservations: dict[str, list[dict[str, str]]],
    ) -> None:
        self.answers = {
            "describe-instances": {
                "Reservations": [
                    {
                        "Instances": [
                            {"InstanceId": item, "Tags": tags}
                            for item, tags in instances.items()
                        ]
                    }
                ]
            },
            "describe-capacity-reservations": {
                "CapacityReservations": [
                    {"CapacityReservationId": item, "Tags": tags}
                    for item, tags in reservations.items()
                ]
            },
        }
        self.calls: list[list[str]] = []

    def __call__(self, argv: list[str], **_: object) -> subprocess.CompletedProcess:
        self.calls.append(argv)
        return subprocess.CompletedProcess(
            argv, 0, json.dumps(self.answers[argv[2]]), ""
        )


# An account shared with another customer cluster (byoc-c9z8y) and Arena's
# own platform (byoc-d69), as the AWS CLI lists it.
SHARED_ACCOUNT_INSTANCES = {
    "i-own": tagged("byoc-c0a1b", "byoc-c0a1b-1073741824-eu-west-2a-gpu-0"),
    "i-own-untagged": tagged(None, "byoc-c0a1b-1073741825-eu-west-2b-head-0"),
    "i-old-module": tagged("byoc-acme-0a1b2c3d", "byoc-acme-0a1b2c3d-7-head-0"),
    "i-other-cluster": tagged("byoc-c9z8y", "byoc-c0a1b-1073741826-eu-west-2a-head-0"),
    "i-other": tagged("byoc-c9z8y", "byoc-c9z8y-1073741824-eu-west-2a-gpu-0"),
    "i-platform": tagged("byoc-d69", "byoc-d69-5848-eu-west-2a-head-0"),
    "i-unrelated": tagged(None, "web-0"),
}
SHARED_ACCOUNT_RESERVATIONS = {
    "cr-own": tagged("byoc-c0a1b"),
    "cr-other": tagged("byoc-c9z8y"),
    "cr-untagged": tagged(None),
}


@pytest.fixture(autouse=True)
def aws_cli(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(aws_terraform, "resolve_aws_executable", lambda: "aws")


def test_a_job_network_from_an_old_module_names_the_upgrade() -> None:
    assert checked_job_network(JOB_NETWORK, JOB_NETWORK_KEYS) == JOB_NETWORK
    for value in (None, {**JOB_NETWORK, "namePrefix": "byoc-acme-0a1b2c3d"}):
        with pytest.raises(click.ClickException, match=r"--module-version 2\.0\.0"):
            checked_job_network(value, JOB_NETWORK_KEYS, UPGRADE_HINT)


def test_a_job_network_may_hold_its_egress_and_the_other_job_regions_networks() -> None:
    egress = {"natSubnetId": "subnet-0p", "routeTableIds": ["rtb-0"]}
    regions = {
        "egress": egress,
        "regions": {
            "us-east-1": {
                "subnetIds": ["subnet-1a"],
                "securityGroupId": "sg-1c",
                "vpcCidr": "10.64.0.0/16",
                "egress": egress,
            }
        },
    }
    for value in (JOB_NETWORK, {**JOB_NETWORK, **regions}):
        assert (
            checked_job_network(
                value, JOB_NETWORK_KEYS, UPGRADE_HINT, JOB_NETWORK_OPTIONAL_KEYS
            )
            == value
        )


def test_only_this_clusters_vms_and_reservations_are_found() -> None:
    run = FakeAws(SHARED_ACCOUNT_INSTANCES, SHARED_ACCOUNT_RESERVATIONS)

    found = job_machines(("byoc-c0a1b", "byoc-acme-0a1b2c3d"), "eu-west-2", run)

    assert found == ["i-own", "i-own-untagged", "i-old-module", "cr-own"]


def test_another_cluster_in_the_account_finds_none_of_this_clusters_machines() -> None:
    run = FakeAws(SHARED_ACCOUNT_INSTANCES, SHARED_ACCOUNT_RESERVATIONS)

    found = job_machines(("byoc-c9z8y",), "eu-west-2", run)

    assert found == ["i-other-cluster", "i-other", "cr-other"]


def test_instances_are_listed_by_tag_and_by_name() -> None:
    run = FakeAws({}, {})

    job_machines(("byoc-c0a1b", "byoc-acme-0a1b2c3d"), "eu-west-2", run)

    selectors = [call[6] for call in run.calls if call[2] == "describe-instances"]
    assert selectors == [
        "Name=tag:arena:provisioner,Values=byoc-c0a1b,byoc-acme-0a1b2c3d",
        "Name=tag:Name,Values=byoc-c0a1b-*,byoc-acme-0a1b2c3d-*",
    ]


class FakeRunner:
    """A Terraform runner whose state lists *state*, by default the EKS cluster."""

    def __init__(self, state: tuple[str, ...] = ("aws_eks_cluster.arena",)) -> None:
        self.state = state

    def state_list(self, _work_dir: Path) -> tuple[str, ...]:
        return self.state


def test_aws_destroy_refuses_while_job_vms_remain(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spec = ClusterSpec.from_dict(AWS_SPEC)
    asked: list[tuple[tuple[str, ...], str]] = []

    def left(name_prefixes: tuple[str, ...], region: str) -> list[str]:
        asked.append((name_prefixes, region))
        return ["i-0a"]

    monkeypatch.setattr(aws_provider, "job_machines", left)

    with pytest.raises(click.ClickException, match="i-0a"):
        get_provider("aws").before_destroy(
            BeforeDestroy(spec, Path("unused"), runner=FakeRunner())
        )
    assert asked == [(("byoc-c0a1b", "byoc-acme-0a1b2c3d"), "eu-west-2")]


def test_aws_destroy_looks_for_job_vms_in_every_job_region(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw = copy.deepcopy(AWS_SPEC)
    raw["aws"]["regions"] = ["eu-west-2", "us-east-1"]
    spec = ClusterSpec.from_dict(raw)
    asked: list[str] = []

    def left(_name_prefixes: tuple[str, ...], region: str) -> list[str]:
        asked.append(region)
        return ["i-0a"] if region == "us-east-1" else []

    monkeypatch.setattr(aws_provider, "job_machines", left)

    with pytest.raises(click.ClickException, match="i-0a"):
        get_provider("aws").before_destroy(
            BeforeDestroy(spec, Path("unused"), runner=FakeRunner())
        )
    assert asked == ["eu-west-2", "us-east-1"]


def test_aws_destroy_refuses_job_vms_after_the_eks_cluster_is_gone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spec = ClusterSpec.from_dict(AWS_SPEC)
    monkeypatch.setattr(aws_provider, "job_machines", lambda *_: ["i-0a"])

    with pytest.raises(click.ClickException, match="i-0a"):
        get_provider("aws").before_destroy(
            BeforeDestroy(spec, Path("unused"), runner=FakeRunner(state=()))
        )


class FakeLeftovers:
    """Answers the AWS CLI for one region with the provisioner's leftovers, and records the calls.

    *nat_states* maps each NAT gateway to its state. ``wait`` exits
    *wait_code*. Each command in *errors* fails with that AWS error code;
    every other call succeeds.
    """

    def __init__(
        self,
        nat_states: dict[str, str],
        wait_code: int = 0,
        errors: dict[str, str] | None = None,
    ) -> None:
        self.answers = {
            "describe-security-groups": {"SecurityGroups": [{"GroupId": "sg-peers"}]},
            "describe-placement-groups": {
                "PlacementGroups": [{"GroupName": "byoc-c0a1b-7-eu-west-2a"}]
            },
            "describe-nat-gateways": {
                "NatGateways": [
                    {"NatGatewayId": item, "State": state}
                    for item, state in nat_states.items()
                ]
            },
            "describe-addresses": {"Addresses": [{"AllocationId": "eipalloc-0a"}]},
        }
        self.wait_code = wait_code
        self.errors = errors or {}
        self.calls: list[list[str]] = []

    def __call__(self, argv: list[str], **_: object) -> subprocess.CompletedProcess:
        args = argv[1:]
        self.calls.append(args)
        if args[1] == "wait":
            return subprocess.CompletedProcess(argv, self.wait_code, "", "timed out")
        if args[1] in self.errors:
            error = f"An error occurred ({self.errors[args[1]]}) when calling it"
            return subprocess.CompletedProcess(argv, 254, "", error)
        return subprocess.CompletedProcess(
            argv, 0, json.dumps(self.answers.get(args[1], {})), ""
        )

    def changes(self) -> list[list[str]]:
        """The calls that are not ``describe-*``, without ``ec2`` and the region."""
        return [
            [word for word in args[1:] if word not in ("--region", "eu-west-2")]
            for args in self.calls
            if not args[1].startswith("describe-")
        ]


def test_destroy_deletes_the_provisioners_nat_gateways_before_their_addresses() -> None:
    run = FakeLeftovers({"nat-0a": "available", "nat-0b": "deleting"})

    delete_job_leftovers(("byoc-c0a1b", "byoc-acme-0a1b2c3d"), "eu-west-2", run)

    assert run.changes() == [
        ["delete-security-group", "--group-id", "sg-peers"],
        ["delete-placement-group", "--group-name", "byoc-c0a1b-7-eu-west-2a"],
        ["delete-nat-gateway", "--nat-gateway-id", "nat-0a"],
        ["wait", "nat-gateway-deleted", "--nat-gateway-ids", "nat-0a", "nat-0b"],
        ["release-address", "--allocation-id", "eipalloc-0a"],
    ]
    assert all(args[args.index("--region") + 1] == "eu-west-2" for args in run.calls)
    lists = [args for args in run.calls if args[1].startswith("describe-")]
    assert all(
        "Name=tag:arena:provisioner,Values=byoc-c0a1b,byoc-acme-0a1b2c3d" in args
        and "Name=tag:arena:managed-by,Values=arena-byoc-provisioner" in args
        for args in lists
    )
    nat_list = next(args for args in lists if args[1] == "describe-nat-gateways")
    assert "Name=state,Values=pending,available,deleting" in nat_list


def test_destroy_waits_for_no_nat_gateway_when_the_region_has_none() -> None:
    run = FakeLeftovers({})

    delete_job_leftovers(("byoc-c0a1b",), "eu-west-2", run)

    assert [args[0] for args in run.changes()] == [
        "delete-security-group",
        "delete-placement-group",
        "release-address",
    ]


def test_destroy_stops_before_releasing_addresses_when_a_nat_gateway_stays() -> None:
    run = FakeLeftovers({"nat-0a": "available"}, wait_code=255)

    with pytest.raises(click.ClickException, match="nat-0a in eu-west-2"):
        delete_job_leftovers(("byoc-c0a1b",), "eu-west-2", run)

    assert "release-address" not in [args[0] for args in run.changes()]


def test_destroy_goes_on_when_the_provisioner_deleted_a_leftover_first() -> None:
    run = FakeLeftovers(
        {"nat-0a": "available"},
        errors={
            "delete-security-group": "InvalidGroup.NotFound",
            "delete-placement-group": "InvalidPlacementGroup.Unknown",
            "delete-nat-gateway": "NatGatewayNotFound",
            "release-address": "InvalidAllocationID.NotFound",
        },
    )

    delete_job_leftovers(("byoc-c0a1b",), "eu-west-2", run)

    assert [args[0] for args in run.changes()] == [
        "delete-security-group",
        "delete-placement-group",
        "delete-nat-gateway",
        "wait",
        "release-address",
    ]


def test_destroy_stops_when_a_leftover_cannot_be_deleted() -> None:
    run = FakeLeftovers({}, errors={"delete-security-group": "DependencyViolation"})

    with pytest.raises(click.ClickException, match="DependencyViolation"):
        delete_job_leftovers(("byoc-c0a1b",), "eu-west-2", run)


def test_aws_destroy_deletes_the_leftovers_in_every_job_region_once_no_job_vm_is_left(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw = copy.deepcopy(AWS_SPEC)
    raw["aws"]["regions"] = ["eu-west-2", "us-east-1"]
    spec = ClusterSpec.from_dict(raw)
    deleted: list[tuple[tuple[str, ...], str]] = []
    monkeypatch.setattr(aws_provider, "job_machines", lambda *_: [])
    monkeypatch.setattr(
        aws_provider,
        "delete_job_leftovers",
        lambda prefixes, region: deleted.append((prefixes, region)),
    )

    get_provider("aws").before_destroy(
        BeforeDestroy(spec, Path("unused"), runner=FakeRunner(state=()))
    )

    assert sorted(deleted) == [
        (("byoc-c0a1b", "byoc-acme-0a1b2c3d"), "eu-west-2"),
        (("byoc-c0a1b", "byoc-acme-0a1b2c3d"), "us-east-1"),
    ]


def test_aws_destroy_deletes_no_leftovers_while_job_vms_remain(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw = copy.deepcopy(AWS_SPEC)
    raw["aws"]["regions"] = ["eu-west-2", "us-east-1"]
    spec = ClusterSpec.from_dict(raw)
    deleted: list[str] = []
    monkeypatch.setattr(
        aws_provider,
        "job_machines",
        lambda _prefixes, region: ["i-0a"] if region == "us-east-1" else [],
    )
    monkeypatch.setattr(
        aws_provider,
        "delete_job_leftovers",
        lambda _prefixes, region: deleted.append(region),
    )

    with pytest.raises(click.ClickException, match="i-0a"):
        get_provider("aws").before_destroy(
            BeforeDestroy(spec, Path("unused"), runner=FakeRunner(state=()))
        )
    assert deleted == []


def test_a_key_terraform_still_outputs_never_reaches_the_provisioner(
    world: World,
) -> None:
    spec, outputs = world.applied_cluster()
    nodes = world.add("service-account", outputs.project_id or "", "arena")
    key_id, _ = world.signing_key(nodes, outputs.project_id or "")
    values = {
        "cluster_name": NAME,
        "context": NAME,
        "cluster_id": f"mk8scluster-{NAME}",
        "storage_access_key_id": "k",
        "storage_secret_access_key": "s",
        "project_id": outputs.project_id,
        "service_account_id": nodes,
        "service_account_public_key_id": key_id,
        "service_account_private_key": world.private_keys[key_id],
    }

    nebius = get_provider("nebius")
    nebius.post_apply(
        spec, nebius.cluster_outputs(values, world.root, run=subprocess.run)
    )

    account = world.id_of("service-account", outputs.project_id or "", ACCOUNT)
    assert world.signs_in_as(world.secret) == account


def test_nebius_destroy_refuses_while_job_vms_remain(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spec = ClusterSpec.from_dict(NEBIUS_SPEC)
    monkeypatch.setattr(nebius_provider, "job_instances", lambda _spec: ["byoc-7-head"])

    with pytest.raises(click.ClickException, match="byoc-7-head"):
        get_provider("nebius").before_destroy(
            BeforeDestroy(spec, Path("unused"), runner=None)
        )


def test_the_nebius_job_vms_are_listed_in_the_region_projects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        nebius_terraform, "_nebius_cmd", lambda *args: ["nebius", *args]
    )
    spec = ClusterSpec.from_dict(NEBIUS_SPEC)
    answers = {
        ("iam", "v2", "project", "list"): [
            {
                "metadata": {"id": "project-r1", "name": "byoc-c3d4-eu-north1"},
                "spec": {"region": "eu-north1"},
            },
            {
                "metadata": {"id": "project-d", "name": "default-project-eu-north1"},
                "spec": {"region": "eu-north1"},
            },
        ],
        ("compute", "instance", "list"): [
            {"metadata": {"id": "computeinstance-1", "name": "byoc-7-head"}}
        ],
    }
    calls: list[list[str]] = []

    def run(argv: list[str], **_: object) -> subprocess.CompletedProcess:
        calls.append(argv)
        payload = {"items": answers[tuple(argv[1 : argv.index("--parent-id")])]}
        return subprocess.CompletedProcess(argv, 0, json.dumps(payload), "")

    assert ephemeral.job_instances(spec, run) == ["byoc-7-head"]
    assert len(calls) == 2
    assert "project-r1" in calls[-1]


def test_the_nebius_region_projects_include_those_named_before_the_prefix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        nebius_terraform, "_nebius_cmd", lambda *args: ["nebius", *args]
    )
    spec = ClusterSpec.from_dict(NEBIUS_SPEC)
    items = [
        {"metadata": {"id": project_id, "name": name}, "status": {"region": region}}
        for project_id, name, region in (
            ("project-prefix", "byoc-c3d4-eu-north1", "eu-north1"),
            ("project-legacy", "acme-gpu-0a1b2c3d-eu-west1", "eu-west1"),
            ("project-other", "byoc-c9z9-eu-north1", "eu-north1"),
        )
    ]

    def run(argv: list[str], **_: object) -> subprocess.CompletedProcess:
        return subprocess.CompletedProcess(argv, 0, json.dumps({"items": items}), "")

    assert ephemeral.cluster_region_project_ids(spec, run) == [
        "project-prefix",
        "project-legacy",
    ]


SUPPLIED_ACCOUNT = "serviceaccount-e00x"


def test_a_nebius_customer_cluster_cannot_sign_terraform_in_as_an_account(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SA_ID", SUPPLIED_ACCOUNT)

    with pytest.raises(click.ClickException) as raised:
        validate_nebius_spec(ClusterSpec.from_dict(NEBIUS_SPEC))

    assert_account_refused(raised.value.message)


def test_a_nebius_customer_cluster_cannot_name_its_nodes_account() -> None:
    raw = copy.deepcopy(NEBIUS_SPEC)
    raw["nebius"]["service_account_id"] = SUPPLIED_ACCOUNT

    with pytest.raises(click.ClickException) as raised:
        validate_nebius_spec(ClusterSpec.from_dict(raw))

    assert_account_refused(raised.value.message)


def assert_account_refused(message: str) -> None:
    """The refusal says what to unset, and which group gives the nodes more access."""
    said, _, group = " ".join(message.split()).rpartition(" ")
    assert said == (
        "Arena creates the service accounts used by this cluster's nodes and "
        "provisioner. Unset SA_ID and nebius.service_account_id, sign in with the "
        "Nebius CLI, and rerun the command. To grant additional permissions to nodes, "
        "add an access permit to group"
    )
    assert group.strip("`.") == f"{NEBIUS_SPEC['name']}-nodes"


def test_the_account_terraform_signs_in_as_never_runs_the_nodes(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    key_file = world.root / "terraform-key.pem"
    key_file.touch()
    monkeypatch.setenv("SA_ID", SUPPLIED_ACCOUNT)
    monkeypatch.setenv("AUTHKEY_PRIVATE_PATH", str(key_file))
    monkeypatch.setenv("AUTHKEY_PUBLIC_ID", "publickey-e00x")
    hosted, _ = world.applied_cluster()
    hosted = replace(hosted, values=replace(hosted.values, byoc_scope="platform"))
    world.add(
        "bucket",
        hosted.nebius_cloud().storage_project_id or "",
        hosted.terraform_state.bucket,
    )

    _, work_dir = get_provider("nebius").prepare(
        hosted, runner=TerraformRunner(), state_dir=world.state_dir
    )

    variables = json.loads((work_dir / "terraform.tfvars.json").read_text())
    assert variables["service_account_id"] == ""


class FakeQuotas:
    """Answers ``aws service-quotas``: *applied* values are listed by region, the rest have only AWS's default.

    With *together*, every ``list-service-quotas`` call waits until that many
    are in flight, so reading the regions one at a time times out.
    """

    def __init__(
        self,
        applied: dict[tuple[str, str], float],
        defaults: dict[tuple[str, str], float],
        together: int = 1,
    ) -> None:
        self.applied = applied
        self.defaults = defaults
        self.barrier = threading.Barrier(together, timeout=10)
        self.calls: list[tuple[str, str]] = []

    def __call__(self, argv: list[str], **_: object) -> subprocess.CompletedProcess:
        command = argv[2]
        region = argv[argv.index("--region") + 1]
        self.calls.append((command, region))
        if command == "list-service-quotas":
            self.barrier.wait()
            quotas = [
                {"QuotaCode": code, "Value": value}
                for (where, code), value in self.applied.items()
                if where == region
            ]
            return subprocess.CompletedProcess(
                argv, 0, json.dumps({"Quotas": quotas}), ""
            )
        value = self.defaults[(region, argv[argv.index("--quota-code") + 1])]
        return subprocess.CompletedProcess(
            argv, 0, json.dumps({"Quota": {"Value": value}}), ""
        )


def test_job_regions_are_the_regions_with_p_or_g_quota() -> None:
    run = FakeQuotas(
        applied={("us-east-1", "L-417A185B"): 192.0, ("eu-west-2", "L-417A185B"): 0.0},
        defaults={
            ("eu-west-2", "L-DB2E81BA"): 0.0,
            ("us-west-2", "L-417A185B"): 0.0,
            ("us-west-2", "L-DB2E81BA"): 8.0,
        },
    )

    found = regions_with_gpu_quota(["eu-west-2", "us-east-1", "us-west-2"], run)

    assert found == ["us-east-1", "us-west-2"]


def test_each_region_is_one_quota_list_plus_defaults_for_unlisted_quotas() -> None:
    run = FakeQuotas(
        applied={
            ("us-east-1", "L-417A185B"): 192.0,
            ("eu-west-2", "L-417A185B"): 0.0,
            ("eu-west-2", "L-DB2E81BA"): 0.0,
        },
        defaults={("us-west-2", "L-417A185B"): 0.0, ("us-west-2", "L-DB2E81BA"): 0.0},
    )

    regions_with_gpu_quota(["eu-west-2", "us-east-1", "us-west-2"], run)

    assert sorted(run.calls) == [
        ("get-aws-default-service-quota", "us-west-2"),
        ("get-aws-default-service-quota", "us-west-2"),
        ("list-service-quotas", "eu-west-2"),
        ("list-service-quotas", "us-east-1"),
        ("list-service-quotas", "us-west-2"),
    ]


def test_regions_are_read_at_the_same_time_and_answered_in_order() -> None:
    regions = ["sa-east-1", "us-east-1", "ap-south-1", "eu-west-2"]
    run = FakeQuotas(
        applied={
            (region, code): 8.0 if region != "ap-south-1" else 0.0
            for region in regions
            for code in GPU_QUOTA_CODES
        },
        defaults={},
        together=len(regions),
    )

    found = regions_with_gpu_quota(regions, run)

    assert found == ["sa-east-1", "us-east-1", "eu-west-2"]


def test_a_refused_quota_read_names_the_region_and_is_not_tried_again() -> None:
    read = []

    def refused(argv: list[str], **_: object) -> subprocess.CompletedProcess:
        region = argv[argv.index("--region") + 1]
        read.append(region)
        if region == "eu-west-2":
            return subprocess.CompletedProcess(
                argv,
                254,
                "",
                "not authorized to perform: servicequotas:ListServiceQuotas",
            )
        applied = {"Quotas": [{"QuotaCode": "L-417A185B", "Value": 8.0}]}
        return subprocess.CompletedProcess(argv, 0, json.dumps(applied), "")

    with pytest.raises(
        click.ClickException,
        match=re.escape(
            "Could not read EC2 quotas L-417A185B, L-DB2E81BA in eu-west-2. "
            "not authorized"
        ),
    ):
        regions_with_gpu_quota(["us-east-1", "eu-west-2"], refused)

    assert sorted(read) == ["eu-west-2", "us-east-1"]


class FlakyQuotas(FakeQuotas):
    """Service Quotas that times out on the first *timeouts* tries of *command* in ap-south-1."""

    def __init__(self, command: str, timeouts: int) -> None:
        super().__init__(
            applied={("us-east-1", code): 8.0 for code in GPU_QUOTA_CODES},
            defaults={("ap-south-1", code): 8.0 for code in GPU_QUOTA_CODES},
        )
        self.command = command
        self.timeouts = timeouts

    def __call__(
        self, argv: list[str], **options: object
    ) -> subprocess.CompletedProcess:
        answer = super().__call__(argv, **options)
        slow = (self.command, "ap-south-1")
        if self.calls[-1] != slow or self.calls.count(slow) > self.timeouts:
            return answer
        return subprocess.CompletedProcess(
            argv, 254, "", f"An error occurred (408) when calling {self.command}:"
        )


QUOTA_READS = ("list-service-quotas", "get-aws-default-service-quota")


@pytest.mark.parametrize("command", QUOTA_READS)
def test_a_quota_read_that_times_out_is_tried_again(
    monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    monkeypatch.setattr(time, "sleep", lambda _seconds: None)

    found = regions_with_gpu_quota(["ap-south-1"], FlakyQuotas(command, timeouts=2))

    assert found == ["ap-south-1"]


@pytest.mark.parametrize("command", QUOTA_READS)
def test_a_region_whose_quotas_stay_unreadable_stops_the_create_by_name(
    monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    monkeypatch.setattr(time, "sleep", lambda _seconds: None)
    run = FlakyQuotas(command, timeouts=1000)

    with pytest.raises(
        click.ClickException,
        match=r"Could not read EC2 quotas .* in ap-south-1\. .*408",
    ):
        regions_with_gpu_quota(["us-east-1", "ap-south-1"], run)

    assert run.calls.count((command, "ap-south-1")) == 3


class FakeClusterApi:
    """The cluster's routes, holding its stored job regions."""

    def __init__(self, raw: dict) -> None:
        self.raw = raw
        self.added: list[list[str]] = []

    def add_job_regions(self, regions: list[str]) -> None:
        self.added.append(regions)
        self.raw["aws"]["regions"] = regions

    def spec(self) -> ClusterSpec:
        return ClusterSpec.from_dict(self.raw)


@pytest.mark.parametrize("live", [False, True])
def test_create_adds_every_region_with_gpu_quota_unless_the_operator_is_connected(
    monkeypatch: pytest.MonkeyPatch, live: bool
) -> None:
    raw = copy.deepcopy(AWS_SPEC)
    raw["aws"]["regions"] = ["eu-west-2", "us-east-2"]
    api = FakeClusterApi(raw)

    class Quotas:
        def gpu_quota_regions(self, _spec: ClusterSpec) -> list[str]:
            return ["us-east-1", "us-east-2"]

    monkeypatch.setattr(cloud, "get_provider", lambda _name: Quotas())
    cluster = {
        "status": "Connected" if live else "Pending",
        "operator": {"offline": False},
    }

    spec = with_quota_regions(api, api.spec(), cluster)

    if live:
        assert api.added == []
        assert spec.aws_cloud().regions == ["eu-west-2", "us-east-2"]
    else:
        assert api.added == [["eu-west-2", "us-east-2", "us-east-1"]]
        assert spec.aws_cloud().regions == ["eu-west-2", "us-east-2", "us-east-1"]


@pytest.mark.parametrize("size", [63, 64])
def test_aws_quota_append_uses_the_aws_region_limit(
    monkeypatch: pytest.MonkeyPatch, size: int
) -> None:
    raw = copy.deepcopy(AWS_SPEC)
    stored = [raw["aws"]["region"], *[f"region{i}" for i in range(size - 1)]]
    raw["aws"]["regions"] = stored
    api = FakeClusterApi(raw)

    class Quotas:
        display_name = "AWS"

        def gpu_quota_regions(self, _spec: ClusterSpec) -> list[str]:
            return ["us-east-1"]

    monkeypatch.setattr(cloud, "get_provider", lambda _name: Quotas())
    cluster = {"status": "Pending"}
    if size == 64:
        with pytest.raises(click.ClickException, match=r"AWS.*64"):
            with_quota_regions(api, api.spec(), cluster)
        assert not api.added
    else:
        with_quota_regions(api, api.spec(), cluster)
        assert api.added == [[*stored, "us-east-1"]]


def test_azure_registry_even_while_hidden() -> None:
    assert get_provider("azure") is AZURE
    with pytest.raises(ValueError, match="unlisted"):
        get_provider("unlisted")


def test_azure_quota_joins_only_offered_gpu_families_in_defaults_order(
    subscription: AzureWorld,
) -> None:
    az = subscription
    az.quota(AZ_WEST)
    az.skus[AZ_WEST][0]["resourceType"] = "VirtualMachines"
    az.quota("uksouth")
    az.quota("uksouth", machine="Standard_NC40ads_H100_v5", family="other")
    az.quota("centralus", limit=0)
    az.quota("japaneast", machine="Standard_D4as_v7", family="cpu")
    az.quota("koreacentral", machine="Standard_unlisted_GPU", family="unlisted")
    az.quota("mexicocentral", machine=GPU)
    az.quota("westus")
    az.usage["westus"][0]["name"] = {
        "value": "cores",
        "localizedValue": "NCadsA100v4Family",
    }
    az.quota("eastus")
    az.usage.pop("eastus")
    az.quota(AZ_HOME)
    az.skus.pop(AZ_HOME)
    assert get_provider("azure").gpu_quota_regions(azure_spec()) == ["uksouth", AZ_WEST]
    expected = [
        (op, r.name)
        for r in CLUSTER_DEFAULTS.providers["azure"].regions
        for op in ("vm list-skus", "vm list-usage")
    ]
    assert sorted(az.queries) == sorted(expected)
    assert len(az.workers) <= 12
    assert not az.writes


@pytest.mark.parametrize("limit", ["many", "1.5", "", None, True])
def test_azure_quota_refuses_a_limit_that_is_not_a_whole_number(
    subscription: AzureWorld, limit: object
) -> None:
    subscription.quota("uksouth")
    subscription.usage["uksouth"][0]["limit"] = limit
    with pytest.raises(click.ClickException, match=r"uksouth.*invalid quota data"):
        get_provider("azure").gpu_quota_regions(azure_spec())


def test_azure_create_adds_only_networks_and_permissions_outside_home() -> None:
    plan = azure_plan(regions=MOST_REGIONS)
    for kind in (
        "azurerm_virtual_machine",
        "azurerm_linux_virtual_machine",
        "azurerm_windows_virtual_machine",
        "azurerm_managed_disk",
        "azurerm_capacity_reservation",
        "azurerm_capacity_reservation_group",
    ):
        assert not plan.resources(kind)
    for kind in ("azurerm_nat_gateway", "azurerm_public_ip"):
        assert [item["location"] for item in plan.resources(kind).values()] == [AZ_HOME]
    assert len(plan.resources("azurerm_virtual_network")) == 53
