# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""The Nebius provisioner's own identity: its account, group, permits and key.

``arena clusters create`` gives each customer cluster its own, on a new cluster
and on one whose nodes and provisioner were tenant admins. A failure or a Ctrl-C
leaves the provisioner one identity that works. Clusters Arena hosts keep the
tenant's shared group.
"""

from __future__ import annotations

import copy
import json
import math
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import pytest
import yaml
from click.testing import Result
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.serialization import (
    BestAvailableEncryption,
    Encoding,
    PrivateFormat,
    PublicFormat,
)

from agilerl.byoc.provisioning.providers import get_provider
from agilerl.byoc.provisioning.providers.nebius.ephemeral import (
    PROVISIONER_SERVICE_ACCOUNT,
    ensure_ephemeral_regions,
)
from agilerl.byoc.provisioning.spec import ClusterSpec

from .nebius_world import (
    ACCOUNT,
    CLUSTER_ID,
    DEPLOYMENT,
    DESTROYED,
    KEY_FILE,
    KEY_NOT_ACCEPTED,
    NAME,
    SECRET,
    SHARED_GROUP,
    TENANT,
    TIMED_OUT,
    WRONG_PRIVATE_KEY,
    Fault,
    Killed,
    World,
    pem_private_key,
)
from .test_provisioned_cluster_spec import NEBIUS_SPEC

SPEC = ClusterSpec.from_dict(NEBIUS_SPEC)
# A cluster Arena hosts, whose jobs run on per-job VMs.
HOSTED = ClusterSpec.from_dict(
    {**NEBIUS_SPEC, "values": {"byoc_scope": "platform", "placement": "ephemeral"}}
)
CLUSTER_PROJECT = "project-cluster"
OWN_GROUP = f"{NAME}-provisioner"
QUOTAS = "quotas quota-allowance list"


@dataclass
class FakeTenant:
    """The Nebius CLI against one tenant, which refuses a tenant as a service account's parent."""

    profile_parent: str
    # (kind, parent id) -> resources as the CLI prints them.
    resources: dict[tuple[str, str], list[dict[str, Any]]] = field(default_factory=dict)
    created: list[tuple[str, str, str]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.resources[("project", TENANT)] = [
            {
                "metadata": {
                    "id": "project-default",
                    "name": "default-project-eu-west1",
                },
                "status": {"region": "eu-west1"},
            },
            {
                "metadata": {"id": CLUSTER_PROJECT, "name": SPEC.name},
                "status": {"region": "eu-west1"},
            },
        ]

    def __call__(self, argv: list[str], **_: object) -> subprocess.CompletedProcess:
        args = argv[1 : argv.index("--format")]
        if args == ["config", "get", "parent-id"]:
            return self._ok(self.profile_parent)
        if args[0] == "iam" and args[1] == "v2":
            args = ["iam", *args[2:]]
        kind, verb = args[1], args[2]
        options = dict(zip(args[3::2], args[4::2], strict=False))
        parent = options["--parent-id"]
        if kind == "service-account" and parent.startswith("tenant-"):
            return self._fail(f"{parent} can't be parent of serviceaccount")
        items = self.resources.setdefault((kind, parent), [])
        if verb == "get-by-name":
            for item in items:
                if item["metadata"]["name"] == options["--name"]:
                    return self._ok(item)
            return self._fail("code = NotFound")
        if verb in ("list", "list-members"):
            return self._ok({"items": items})
        if verb == "create":
            name = options.get("--name", options.get("--member-id", ""))
            made: dict[str, Any] = {
                "metadata": {"id": f"{kind}-{len(self.created)}", "name": name},
                "spec": {
                    "role": options.get("--role"),
                    "resource_id": options.get("--resource-id"),
                },
                "member_id": options.get("--member-id"),
            }
            items.append(made)
            self.created.append((kind, parent, name))
            return self._ok(made)
        msg = f"unexpected nebius call: {args}"
        raise AssertionError(msg)

    @staticmethod
    def _ok(payload: object) -> subprocess.CompletedProcess:
        stdout = payload if isinstance(payload, str) else json.dumps(payload)
        return subprocess.CompletedProcess([], 0, stdout=stdout, stderr="")

    @staticmethod
    def _fail(stderr: str) -> subprocess.CompletedProcess:
        return subprocess.CompletedProcess([], 1, stdout="", stderr=stderr)


@pytest.fixture
def nebius_cli(monkeypatch: pytest.MonkeyPatch) -> None:
    """Any existing file stands in for the Nebius CLI; the fake runner answers."""
    monkeypatch.setenv("NEBIUS_CLI", sys.executable)


def provisioner_parents(tenant: FakeTenant) -> list[str]:
    return [
        parent
        for kind, parent, name in tenant.created
        if kind == "service-account" and name == PROVISIONER_SERVICE_ACCOUNT
    ]


@pytest.mark.usefixtures("nebius_cli")
def test_a_tenant_profile_makes_the_hosted_provisioner_in_the_cluster_project() -> None:
    tenant = FakeTenant(profile_parent=TENANT)

    ensure_ephemeral_regions(HOSTED, run=tenant)

    assert provisioner_parents(tenant) == [CLUSTER_PROJECT]


@pytest.mark.usefixtures("nebius_cli")
def test_a_second_run_from_a_tenant_profile_finds_the_hosted_provisioner_it_made() -> (
    None
):
    tenant = FakeTenant(profile_parent=TENANT)
    ensure_ephemeral_regions(HOSTED, run=tenant)

    ensure_ephemeral_regions(HOSTED, run=tenant)

    assert provisioner_parents(tenant) == [CLUSTER_PROJECT]


@pytest.mark.usefixtures("nebius_cli")
def test_a_project_profile_finds_the_hosted_provisioner_already_in_that_project() -> (
    None
):
    tenant = FakeTenant(profile_parent="project-own")
    tenant.resources[("service-account", "project-own")] = [
        {"metadata": {"id": "serviceaccount-own", "name": PROVISIONER_SERVICE_ACCOUNT}}
    ]

    ensure_ephemeral_regions(HOSTED, run=tenant)

    assert provisioner_parents(tenant) == []


@pytest.mark.usefixtures("nebius_cli")
def test_region_projects_are_named_by_the_spec_name_prefix() -> None:
    tenant = FakeTenant(profile_parent=TENANT)

    ensure_ephemeral_regions(SPEC, run=tenant)

    projects = [name for kind, _, name in tenant.created if kind == "project"]
    assert projects == ["byoc-c3d4-eu-west1"]


# A new cluster, once Terraform has applied its module.


def test_a_new_clusters_secret_holds_a_key_of_its_provisioners_account(
    world: World,
) -> None:
    spec, outputs = world.applied_cluster()

    get_provider("nebius").post_apply(spec, outputs)

    assert world.secret is not None
    assert set(world.secret) == {"credentials.json", "config.yaml"}
    account = world.id_of("service-account", outputs.project_id or "", ACCOUNT)
    key = json.loads(world.secret["credentials.json"])["subject-credentials"]
    assert (key["iss"], key["sub"]) == (account, account)
    assert world.keys(account) == [key["kid"]]
    profiles = yaml.safe_load(world.secret["config.yaml"])
    assert profiles["default"] == "nebius-default"
    assert profiles["profiles"]["nebius-default"] == {
        "endpoint": "api.nebius.cloud",
        "auth-type": "service account",
        "parent-id": outputs.project_id,
        "service-account-credentials-file-path": KEY_FILE,
    }
    assert world.works(world.secret), "Nebius accepts the key for every region project"


def test_a_new_clusters_provisioner_manages_its_region_projects_and_views_the_tenant(
    world: World,
) -> None:
    world.add("project", TENANT, "default-project-eu-north1", region="eu-north1")
    spec, outputs = world.applied_cluster()

    get_provider("nebius").post_apply(spec, outputs)

    account = world.id_of("service-account", outputs.project_id or "", ACCOUNT)
    projects = world.region_projects()
    assert len(projects) == 2, "one in each of the tenant's regions"
    assert world.groups_of(account) == {OWN_GROUP}
    assert world.permits(OWN_GROUP) == {
        ("viewer", TENANT),
        *(("admin", project) for project in projects),
    }


@pytest.mark.parametrize("old", [False, True], ids=["new", "upgraded"])
def test_the_tenants_viewer_permit_is_made_last(world: World, old: bool) -> None:
    if old:
        world.old_cluster()
    else:
        world.add("project", TENANT, "default-project-eu-north1", region="eu-north1")

    result = world.create()

    assert_ready(world, result)
    group = world.id_of("group", TENANT, OWN_GROUP)
    permits = [permit.spec for permit in world.find("access-permit", group)]
    assert len(permits) >= 3
    assert {permit["role"] for permit in permits[:-1]} == {"admin"}
    assert (permits[-1]["role"], permits[-1]["resource_id"]) == ("viewer", TENANT)


def test_two_clusters_in_a_tenant_share_no_account_group_or_project(
    world: World,
) -> None:
    # An account of the same name in the project the CLI looks in by default.
    shared = world.add(
        "service-account", world.project("default-project-eu-west1"), ACCOUNT
    )
    names = {"acme-one-0a1b2c3d": "byoc-one1", "acme-two-4e5f6a7b": "byoc-two2"}
    accounts = {}
    for name, prefix in names.items():
        spec, outputs = world.applied_cluster(name, prefix)
        get_provider("nebius").post_apply(spec, outputs)
        accounts[name] = world.id_of(
            "service-account", outputs.project_id or "", ACCOUNT
        )

    assert len({shared, *accounts.values()}) == 3
    assert world.groups_of(shared) == set()
    for name, prefix in names.items():
        assert world.groups_of(accounts[name]) == {f"{name}-provisioner"}
        assert world.permits(f"{name}-provisioner") == {
            ("viewer", TENANT),
            *(("admin", project) for project in world.region_projects(name, prefix)),
        }


def test_before_the_operator_is_installed_nothing_is_restarted_or_checked(
    world: World,
) -> None:
    spec, outputs = world.applied_cluster()

    get_provider("nebius").post_apply(spec, outputs)

    assert world.works(world.secret)
    assert [
        command
        for command in world.commands
        if command.startswith(("kubectl rollout", "kubectl exec"))
    ] == []


def assert_ready(world: World, result: Result) -> None:
    """The command succeeded, and the running provisioner works on its account's only key."""
    assert result.exit_code == 0, result.output
    assert world.signs_in_as(world.secret) == world.account
    assert world.provisioner_works()
    assert world.keys(world.account) == [world.secret_key]


def test_a_new_cluster_is_checked_once_its_operator_is_installed(world: World) -> None:
    result = world.create()

    assert_ready(world, result)
    assert world.steps()[-3:] == [
        "write the Secret",
        "install the operator",
        "check from the pod",
    ]
    assert world.restarted_at == []


def test_a_new_cluster_waits_for_a_provisioner_that_starts_after_the_operator(
    world: World,
) -> None:
    world.starts_in = 300.0

    result = world.create()

    assert_ready(world, result)
    assert world.restarted_at == []


def test_create_fails_on_a_new_cluster_whose_provisioner_fails_the_check(
    world: World,
) -> None:
    world.refused_reads = (QUOTAS,)

    result = world.create()

    assert result.exit_code != 0
    assert "quota" in result.stderr.lower(), "it says what the provisioner can't do"
    assert world.keys(world.account) == [world.secret_key]


def new_cluster_with_a_leftover_key(world: World) -> str:
    """Stop a first create just after Nebius made the key, and return that key's id."""
    world.faults = [
        Fault("iam auth-public-key generate", KeyboardInterrupt, after=True)
    ]
    assert world.create().exit_code != 0
    (leftover,) = world.keys(world.account)
    assert world.secret is None
    return leftover


def test_a_new_clusters_leftover_key_goes_after_the_check(world: World) -> None:
    leftover = new_cluster_with_a_leftover_key(world)

    result = world.create()

    assert_ready(world, result)
    assert leftover != world.secret_key
    assert world.steps()[-2:] == ["check from the pod", "delete a key"]


def test_a_new_clusters_leftover_key_stays_while_the_provisioner_fails_the_check(
    world: World,
) -> None:
    leftover = new_cluster_with_a_leftover_key(world)
    world.refused_reads = (QUOTAS,)

    result = world.create()

    assert result.exit_code != 0
    assert set(world.keys(world.account)) == {leftover, world.secret_key}
    assert_names_keys(result, [leftover])


# An existing cluster, whose nodes and provisioner are tenant admins.


def assert_upgraded(world: World, result: Result) -> None:
    """The nodes and the provisioner each have their own access, and no admin is left."""
    assert_ready(world, result)
    assert world.state.terraform.keys().isdisjoint(DESTROYED)
    assert world.nodes_can_pull()
    nodes = world.id_of("service-account", world.cluster_project, "arena")
    assert world.groups_of(nodes) == {f"{NAME}-nodes"}


def upgraded(world: World) -> None:
    """Make an old cluster and upgrade it."""
    world.old_cluster()
    assert_upgraded(world, world.create())


def assert_old_identity_works(world: World, old: dict[str, str]) -> None:
    """The provisioner runs on its old Secret, and nothing was destroyed."""
    assert world.secret == old
    assert world.kubernetes.mounted == old
    assert world.provisioner_works()
    assert world.outages == []
    assert set(DESTROYED) <= world.state.terraform.keys()


def old_secret(world: World) -> dict[str, str]:
    """Make an old cluster and return what its provisioner's Secret holds."""
    world.old_cluster()
    assert world.secret is not None
    return dict(world.secret)


def test_an_upgraded_clusters_provisioner_has_only_its_own_groups_permits(
    world: World,
) -> None:
    world.old_cluster()

    result = world.create()

    assert_upgraded(world, result)
    assert world.groups_of(world.account) == {OWN_GROUP}
    projects = world.region_projects()
    assert len(projects) == 2, "the one named before the prefix counts"
    assert world.permits(OWN_GROUP) == {
        ("viewer", TENANT),
        *(("admin", project) for project in projects),
    }


@pytest.mark.parametrize(
    "own_account", [True, False], ids=["own-account", "only-a-default-projects-account"]
)
def test_an_upgrade_leaves_the_shared_group_to_accounts_in_other_projects(
    world: World, own_account: bool
) -> None:
    world.old_cluster()
    if not own_account:
        world.remove(world.account)
    other_project = world.project("byoc-c9z9-eu-west1")
    others = [
        world.id_of(
            "service-account", world.project("default-project-eu-west1"), ACCOUNT
        ),
        world.add("service-account", other_project, ACCOUNT),
    ]
    shared = world.id_of("group", TENANT, SHARED_GROUP)
    world.add("group-membership", shared, member_id=others[1])

    result = world.create()

    assert_upgraded(world, result)
    assert world.permits(SHARED_GROUP) == {("admin", other_project)}
    assert world.groups_of(world.account) == {OWN_GROUP}
    assert [world.groups_of(other) for other in others] == [{SHARED_GROUP}] * 2


def test_an_upgrade_never_leaves_the_nodes_or_the_provisioner_without_access(
    world: World,
) -> None:
    world.old_cluster()

    result = world.create()

    assert_upgraded(world, result)
    assert world.outages == []


def test_running_again_after_an_upgrade_changes_nothing(world: World) -> None:
    upgraded(world)
    before = world.cloud()
    plans = len(world.plans)
    steps = len(world.timeline)

    result = world.create()

    assert result.exit_code == 0, result.output
    assert "check from the pod" in world.timeline[steps:]
    assert world.cloud() == before
    assert world.timeline.count("make the key") == 1
    assert world.timeline.count("restart the provisioner") == 1
    assert world.plans[plans:] == [{}]


@pytest.mark.parametrize("state", ["deleted", "INACTIVE"])
def test_running_again_replaces_a_key_nebius_does_not_list_as_active(
    world: World, state: str
) -> None:
    upgraded(world)
    (old,) = world.keys(world.account)
    if state == "deleted":
        world.remove(old)
    else:
        world.state.resources[old].status["state"] = state

    result = world.create()

    assert_upgraded(world, result)
    (new,) = world.keys(world.account)
    assert new != old


def test_a_secret_naming_another_account_gets_a_new_key_and_the_other_key_stays(
    world: World,
) -> None:
    secret_naming_another_account(world)
    other_key = world.secret_key

    result = world.create()

    assert_upgraded(world, result)
    assert other_key in world.state.resources


def test_an_upgrade_leaves_terraforms_key_for_terraform_to_delete(
    world: World,
) -> None:
    world.old_cluster()
    nodes = world.id_of("service-account", world.cluster_project, "arena")
    terraforms = world.keys(nodes)
    world.apply_fails_after = 0

    result = world.create()

    assert result.exit_code != 0
    assert "leave the shared group" in world.timeline
    assert len(terraforms) == 1
    assert world.keys(nodes) == terraforms


def leftover_key(world: World) -> str:
    """Make a key an interrupted run left, its account in its group, and return its id."""
    join_own_group(world)
    key_id, _ = world.signing_key(world.account, world.cluster_project)
    return key_id


def join_own_group(world: World) -> None:
    """Put the provisioner's account in this cluster's own group."""
    if OWN_GROUP in world.groups_of(world.account):
        return
    found = world.find("group", TENANT, OWN_GROUP)
    group = found[0].id if found else world.add("group", TENANT, OWN_GROUP)
    world.add("group-membership", group, member_id=world.account)


def test_an_upgrade_deletes_leftover_keys_after_its_last_check(world: World) -> None:
    world.old_cluster()
    leftovers = {leftover_key(world), leftover_key(world)}

    result = world.create()

    assert_upgraded(world, result)
    assert leftovers.isdisjoint(world.state.resources)
    steps = world.steps()
    assert steps[-2:] == ["check from the pod", "delete a key"]
    assert steps.count("delete a key") == 1


@pytest.mark.parametrize("after", [False, True], ids=["before-it", "after-it"])
def test_ctrl_c_while_deleting_a_leftover_key_is_finished_by_the_next_run(
    world: World, after: bool
) -> None:
    world.old_cluster()
    leftover_key(world)
    fault = Fault("iam auth-public-key delete", KeyboardInterrupt, after=after)
    world.faults = [fault]

    result = world.create()

    assert fault.times == 0, "the command ran"
    assert result.exit_code != 0
    assert world.provisioner_works()
    assert_upgraded(world, world.create())
    assert world.outages == []


def test_running_again_makes_a_key_for_a_missing_secret(world: World) -> None:
    upgraded(world)
    world.kubernetes.secrets.clear()

    result = world.create()

    assert_upgraded(world, result)


def test_running_again_restores_permits_someone_deleted(world: World) -> None:
    upgraded(world)
    before = world.permits(OWN_GROUP)
    group = world.id_of("group", TENANT, OWN_GROUP)
    for permit in world.find("access-permit", group):
        world.remove(permit.id)

    result = world.create()

    assert_upgraded(world, result)
    assert world.permits(OWN_GROUP) == before


def test_a_cluster_whose_operator_has_no_provisioner_is_not_checked(
    world: World,
) -> None:
    world.old_cluster()
    world.kubernetes.mounted = None
    world.kubernetes.secrets.clear()

    result = world.create()

    assert result.exit_code == 0, result.output
    assert world.signs_in_as(world.secret) == world.account
    assert world.state.terraform.keys().isdisjoint(DESTROYED)
    assert "restart the provisioner" not in world.timeline
    assert "check from the pod" not in world.timeline


# Failures.


@pytest.mark.parametrize(
    ("command", "step"),
    [
        ("iam group create", "group"),
        ("iam group-membership create", "member"),
        ("iam access-permit create", "permit"),
        ("iam auth-public-key generate", "key"),
    ],
)
def test_a_person_who_may_not_make_the_access_sees_nebius_error_and_the_step(
    world: World, command: str, step: str
) -> None:
    old = old_secret(world)
    denied = "code = PermissionDenied desc = ask your tenant admin"
    fault = Fault(command, f"Error: rpc error: {denied}")
    world.faults = [fault]

    result = world.create()

    assert fault.times == 0, "the command ran"
    assert result.exit_code != 0
    output = " ".join(result.output.split())
    assert denied in output
    assert step in output.replace(denied, "").lower()
    assert_old_identity_works(world, old)


@pytest.mark.parametrize("written", [False, True], ids=["refused", "answer-lost"])
def test_a_secret_that_cannot_be_written_deletes_the_new_key(
    world: World, written: bool
) -> None:
    old = old_secret(world)
    refusal = "Error from server (Forbidden): secrets is forbidden"
    fault = Fault("<Secret/arena-byoc-provisioner-nebius>", refusal, after=written)
    world.faults = [fault]

    result = world.create()

    assert fault.times == 0, "the Secret was written"
    assert "make the key" in world.timeline
    assert result.exit_code != 0
    assert world.keys(world.account) == []
    assert_old_identity_works(world, old)


@pytest.mark.parametrize("command", ["rollout restart", "rollout status"])
def test_a_failed_restart_puts_the_old_secret_back(world: World, command: str) -> None:
    old = old_secret(world)
    fault = Fault(command, "error: timed out waiting for the condition")
    world.faults = [fault]

    result = world.create()

    assert fault.times == 0, "the provisioner was restarted"
    assert result.exit_code != 0
    assert world.keys(world.account) == []
    assert_old_identity_works(world, old)


@pytest.mark.parametrize(
    "read",
    [
        "iam project list",
        "quotas quota-allowance list",
        "capacity resource-advice list",
        "compute instance list",
    ],
)
def test_a_new_pod_refused_any_read_it_needs_puts_the_old_secret_back(
    world: World, read: str
) -> None:
    old = old_secret(world)
    world.refused_reads = (read,)

    result = world.create()

    assert result.exit_code != 0
    assert world.keys(world.account) == []
    assert_old_identity_works(world, old)


@pytest.mark.parametrize(
    ("refused_reads", "fault"),
    [
        (("iam project list",), Fault("rollout restart", TIMED_OUT, skip=1)),
        (
            ("iam project list",),
            Fault("rollout status", TIMED_OUT, times=-1, skip=1),
        ),
        ((), Fault("rollout status", TIMED_OUT, times=-1)),
    ],
    ids=["restart-refused", "restart-never-ends", "neither-restart-ends"],
)
def test_a_provisioner_that_does_not_restart_on_the_old_secret_keeps_both_keys(
    world: World, refused_reads: tuple[str, ...], fault: Fault
) -> None:
    old = old_secret(world)
    old_key = world.secret_key
    world.refused_reads = refused_reads
    world.faults = [copy.copy(fault)]

    result = world.create()

    assert world.timeline.count("write the Secret") == 2, "the old Secret went back"
    assert world.secret == old
    assert result.exit_code != 0
    assert DEPLOYMENT in result.output
    assert old_key in world.state.resources
    assert len(world.keys(world.account)) == 1, "the new key stays"
    assert_names_keys(result, world.keys(world.account))
    assert world.provisioner_works()
    assert set(DESTROYED) <= world.state.terraform.keys()
    world.refused_reads = ()
    world.faults = []
    assert_upgraded(world, world.create())
    assert world.outages == []


def assert_names_keys(result: Result, key_ids: list[str]) -> None:
    """The error output names each key, and says when it goes."""
    said = " ".join(result.stderr.split())
    assert [key_id for key_id in key_ids if key_id not in said] == []
    assert "next successful run" in said


@pytest.mark.parametrize(
    "fault",
    [
        Fault("iam access-permit create", TIMED_OUT),
        Fault("iam auth-public-key generate", TIMED_OUT),
        Fault("<Secret/arena-byoc-provisioner-nebius>", TIMED_OUT),
        Fault("rollout restart", TIMED_OUT),
        Fault("rollout status", TIMED_OUT),
        Fault("kubectl exec", TIMED_OUT, times=-1),
    ],
    ids=["permit", "key", "secret", "restart", "new-pod", "check"],
)
def test_a_failed_upgrade_keeps_and_names_each_leftover_active_key(
    world: World, fault: Fault
) -> None:
    old = old_secret(world)
    leftovers = [leftover_key(world), leftover_key(world)]
    world.faults = [copy.copy(fault)]

    result = world.create()

    assert result.exit_code != 0
    assert world.keys(world.account) == leftovers
    assert_names_keys(result, leftovers)
    assert_old_identity_works(world, old)


@pytest.mark.parametrize("edited", [False, True], ids=["untouched", "edited"])
def test_a_failed_upgrade_says_the_old_secret_was_put_back_and_no_more(
    world: World, edited: bool
) -> None:
    world.old_cluster()
    assert world.secret is not None
    if edited:
        credentials = json.loads(world.secret["credentials.json"])
        credentials["subject-credentials"]["private-key"] = pem_private_key()
        world.secret["credentials.json"] = json.dumps(credentials)
    old = dict(world.secret)
    world.refused_reads = (QUOTAS,)

    result = world.create()

    assert result.exit_code != 0
    assert world.secret == old
    said = " ".join(result.stderr.split())
    assert "previous Secret" in said
    assert "Restored" in said
    assert "reverted" not in said, "nobody checked that the old Secret works"


@pytest.mark.parametrize(
    "edits",
    [
        {"iss": "", "sub": ""},
        {"iss": "   ", "sub": "   "},
        {"iss": 123, "sub": 123},
        {"kid": ""},
        {"kid": "   "},
        {"kid": 123},
        {"private-key": "damaged"},
        {"private-key": ""},
    ],
    ids=[
        "empty-iss-sub",
        "whitespace-iss-sub",
        "non-string-iss-sub",
        "empty-kid",
        "whitespace-kid",
        "non-string-kid",
        "garbage-private-key",
        "empty-private-key",
    ],
)
def test_a_failed_upgrade_does_not_put_back_an_old_secret_with_unreadable_fields(
    world: World, edits: dict[str, object]
) -> None:
    world.old_cluster()
    assert world.secret is not None
    credentials = json.loads(world.secret["credentials.json"])
    credentials["subject-credentials"].update(edits)
    world.secret["credentials.json"] = json.dumps(credentials)
    world.refused_reads = (QUOTAS,)
    unanswered = Fault("auth-public-key list-by-account", TIMED_OUT, times=-1)
    world.meanwhile = [("rollout restart", lambda: world.faults.append(unanswered))]

    result = world.create()

    assert result.exit_code != 0
    assert "quota" in result.stderr.lower()
    assert world.signs_in_as(world.secret) == world.account
    assert "previous Secret" not in result.stderr


def test_the_old_secret_goes_back_when_nebius_cannot_say_if_its_key_works(
    world: World,
) -> None:
    old = old_secret(world)
    world.refused_reads = (QUOTAS,)
    unanswered = Fault("auth-public-key list-by-account", TIMED_OUT, times=-1)
    world.meanwhile = [("rollout restart", lambda: world.faults.append(unanswered))]

    result = world.create()

    assert unanswered.times < -1, "Nebius was asked"
    assert result.exit_code != 0
    assert_old_identity_works(world, old)


def test_a_new_key_nebius_will_not_delete_after_a_failure_is_named(
    world: World,
) -> None:
    old = old_secret(world)
    world.refused_reads = ("iam project list",)
    fault = Fault("iam auth-public-key delete", TIMED_OUT)
    world.faults = [fault]

    result = world.create()

    assert fault.times == 0, "the command ran"
    assert result.exit_code != 0
    assert len(world.keys(world.account)) == 1
    assert_names_keys(result, world.keys(world.account))
    assert_old_identity_works(world, old)


def test_the_check_lists_the_vms_of_every_region_project(world: World) -> None:
    old = old_secret(world)
    last = max(world.region_projects())
    world.refused_reads = (f"compute instance list {last}",)

    result = world.create()

    assert result.exit_code != 0
    assert_old_identity_works(world, old)


def test_a_new_pod_still_signed_in_as_the_old_account_fails_the_check(
    world: World,
) -> None:
    old = old_secret(world)
    world.stale_mount = True

    result = world.create()

    assert "the provisioner restarted" in world.timeline
    assert result.exit_code != 0
    assert_old_identity_works(world, old)


@pytest.mark.parametrize("slow", ["key_delay", "permit_delay"])
def test_the_check_waits_for_a_key_or_permit_to_take_effect(
    world: World, slow: str
) -> None:
    world.old_cluster()
    setattr(world, slow, 90.0)

    result = world.create()

    assert_upgraded(world, result)
    assert world.waited >= 90


def test_the_check_gives_up_after_two_minutes(world: World) -> None:
    old = old_secret(world)
    world.key_delay = 3600.0

    result = world.create()

    assert result.exit_code != 0
    # One pause between tries either side of the two minutes.
    assert 90 <= world.waited <= 180
    # The new pod had no access while it waited for a key that never worked.
    world.outages.clear()
    assert_old_identity_works(world, old)


def test_an_unreachable_kubernetes_stops_before_anything_is_destroyed(
    world: World,
) -> None:
    old = old_secret(world)
    refused = "The connection to the server k8s.test was refused"
    world.faults = [Fault("^kubectl", refused, times=-1)]

    result = world.create()

    assert any(command.startswith("kubectl") for command in world.commands)
    assert result.exit_code != 0
    assert world.keys(world.account) == []
    assert_old_identity_works(world, old)


@pytest.mark.parametrize("destroyed", [0, 1, 2])
def test_a_last_apply_that_fails_part_way_is_finished_by_the_next_run(
    world: World, destroyed: int
) -> None:
    world.old_cluster()
    world.apply_fails_after = destroyed

    result = world.create()

    assert result.exit_code != 0
    left = world.state.terraform.keys() & set(DESTROYED)
    assert len(left) == len(DESTROYED) - destroyed
    assert world.signs_in_as(world.secret) == world.account
    assert world.provisioner_works()
    assert_upgraded(world, world.create())
    assert world.outages == []
    assert world.timeline.count("make the key") == 1


# Every command of the upgrade that changes something, or that proves the change.
INTERRUPTED = [
    "terraform apply",
    "iam group create",
    "iam group-membership create",
    "iam access-permit create",
    "iam auth-public-key generate",
    "<Secret/arena-byoc-provisioner-nebius>",
    "rollout restart",
    "rollout status",
    "kubectl exec",
    "iam access-permit delete",
    "iam group-membership delete",
]
# Those between making the key and the end of the check.
KEY_SWAP = INTERRUPTED[4:9]


@pytest.mark.parametrize("after", [False, True], ids=["before-it", "after-it"])
@pytest.mark.parametrize("command", INTERRUPTED)
def test_ctrl_c_leaves_one_identity_and_the_next_run_finishes(
    world: World, command: str, after: bool
) -> None:
    world.old_cluster()
    fault = Fault(command, KeyboardInterrupt, after=after)
    world.faults = [fault]

    result = world.create()

    assert fault.times == 0, "the command ran"
    assert result.exit_code != 0
    assert world.provisioner_works()
    assert world.nodes_can_pull()
    assert set(DESTROYED) <= world.state.terraform.keys()
    assert_upgraded(world, world.create())
    assert world.outages == []


@pytest.mark.parametrize("command", KEY_SWAP)
def test_ctrl_c_during_the_key_swap_puts_the_old_secret_back(
    world: World, command: str
) -> None:
    old = old_secret(world)
    fault = Fault(command, KeyboardInterrupt, after=True)
    world.faults = [fault]

    result = world.create()

    assert fault.times == 0, "the command ran"
    assert result.exit_code != 0
    assert world.secret == old
    assert world.provisioner_works()


# create exits 0 only once the running provisioner has passed the check.


def old_cluster_with_a_leftover_key(world: World) -> None:
    world.old_cluster()
    leftover_key(world)


def upgraded_with_a_leftover_key(world: World) -> None:
    upgraded(world)
    leftover_key(world)


def key_deleted(world: World) -> None:
    upgraded(world)
    world.remove(world.secret_key)


def key_inactive(world: World) -> None:
    upgraded(world)
    world.state.resources[world.secret_key].status["state"] = "INACTIVE"


def secret_missing(world: World) -> None:
    upgraded(world)
    world.kubernetes.secrets.clear()


def secret_and_key_missing(world: World) -> None:
    key_deleted(world)
    world.kubernetes.secrets.clear()


def secret_naming_another_account(world: World) -> None:
    upgraded(world)
    project = world.project("default-project-eu-west1")
    other = world.id_of("service-account", project, ACCOUNT)
    _, credentials = world.signing_key(other, project)
    assert world.secret is not None
    world.secret["credentials.json"] = credentials
    world.kubernetes.mounted = dict(world.secret)


def half_upgraded(world: World) -> None:
    """Stop an upgrade at its last apply: the provisioner has moved, the nodes haven't."""
    world.old_cluster()
    world.apply_fails_after = 0
    assert world.create().exit_code != 0
    assert set(DESTROYED) <= world.state.terraform.keys()
    assert world.signs_in_as(world.secret) == world.account


def old_cluster_without_a_secret(world: World) -> None:
    world.old_cluster()
    world.kubernetes.secrets.clear()


def half_upgraded_key_deleted(world: World) -> None:
    half_upgraded(world)
    world.remove(world.secret_key)


def half_upgraded_key_inactive(world: World) -> None:
    half_upgraded(world)
    world.state.resources[world.secret_key].status["state"] = "INACTIVE"


def half_upgraded_secret_missing(world: World) -> None:
    half_upgraded(world)
    world.kubernetes.secrets.clear()


def old_cluster_without_a_profile(world: World) -> None:
    world.old_cluster()
    assert world.secret is not None
    del world.secret["config.yaml"]


def half_upgraded_without_a_profile(world: World) -> None:
    half_upgraded(world)
    assert world.secret is not None
    del world.secret["config.yaml"]


# Upgrades whose provisioner has no old Secret that works.
NOTHING_TO_PUT_BACK = [
    old_cluster_without_a_secret,
    old_cluster_without_a_profile,
    half_upgraded_without_a_profile,
    half_upgraded_key_deleted,
    half_upgraded_key_inactive,
    half_upgraded_secret_missing,
]
# Upgraded clusters that need a new key.
NEEDS_A_KEY = [
    key_deleted,
    key_inactive,
    secret_missing,
    secret_and_key_missing,
    secret_naming_another_account,
]
WRITES_A_SECRET = [
    World.old_cluster,
    old_cluster_with_a_leftover_key,
    *NOTHING_TO_PUT_BACK,
    *NEEDS_A_KEY,
]


def kill_after_the_secret(world: World) -> None:
    """Run create, and kill it between writing the Secret and restarting."""
    fault = Fault("<Secret/arena-byoc-provisioner-nebius>", Killed, after=True)
    world.faults = [fault]
    with pytest.raises(Killed):
        world.create()
    assert world.timeline[-1] == "write the Secret"


@pytest.mark.parametrize("prepare", WRITES_A_SECRET)
def test_a_run_killed_before_the_restart_is_finished_by_the_next_run(
    world: World, prepare: Callable[[World], None]
) -> None:
    prepare(world)
    kill_after_the_secret(world)
    key = world.secret_key
    steps = len(world.timeline)

    result = world.create()

    assert_upgraded(world, result)
    assert world.secret_key == key
    assert "check from the pod" in world.timeline[steps:]


@pytest.mark.parametrize("prepare", WRITES_A_SECRET)
def test_after_a_killed_run_create_fails_while_the_provisioner_fails_the_check(
    world: World, prepare: Callable[[World], None]
) -> None:
    prepare(world)
    kill_after_the_secret(world)
    written = dict(world.secret or {})
    terraform = dict(world.state.terraform)
    world.refused_reads = (QUOTAS,)

    result = world.create()

    assert result.exit_code != 0
    assert "quota" in result.stderr.lower(), "it says what the provisioner can't do"
    assert world.secret == written
    assert world.secret_key in world.keys(world.account)
    kept = set(DESTROYED) & terraform.keys()
    assert kept <= world.state.terraform.keys(), "the old access stays"


@pytest.mark.parametrize(
    "fault",
    [
        Fault("rollout restart", TIMED_OUT),
        Fault("rollout status", TIMED_OUT),
        Fault("kubectl exec", TIMED_OUT, times=-1),
        Fault("kubectl exec", KeyboardInterrupt),
    ],
    ids=["restart", "new-pod", "check", "ctrl-c-at-the-check"],
)
@pytest.mark.parametrize("prepare", [*NOTHING_TO_PUT_BACK, *NEEDS_A_KEY])
def test_a_new_secret_stays_after_a_failure(
    world: World, prepare: Callable[[World], None], fault: Fault
) -> None:
    prepare(world)
    steps = len(world.timeline)
    terraform = dict(world.state.terraform)
    world.faults = [copy.copy(fault)]

    result = world.create()

    assert world.faults[0].times < fault.times, "the command ran"
    assert result.exit_code != 0
    assert world.timeline[steps:].count("write the Secret") == 1
    assert world.signs_in_as(world.secret) == world.account
    assert "previous Secret" not in result.output, "it isn't back on its old key"
    assert "reverted" not in result.output, "it isn't back on its old key"
    assert set(DESTROYED) & terraform.keys() <= world.state.terraform.keys()
    key = world.secret_key
    world.faults = []
    assert_upgraded(world, world.create())
    assert world.secret_key == key


@pytest.mark.parametrize("prepare", [*NOTHING_TO_PUT_BACK, *NEEDS_A_KEY])
def test_create_fails_every_time_the_provisioner_fails_the_check(
    world: World, prepare: Callable[[World], None]
) -> None:
    prepare(world)
    world.refused_reads = (QUOTAS,)

    results = [world.create(), world.create()]

    assert [result.exit_code != 0 for result in results] == [True, True]
    assert ["quota" in result.stderr.lower() for result in results] == [True, True]
    world.refused_reads = ()
    assert_upgraded(world, world.create())


@pytest.mark.parametrize(
    "prepare",
    [upgraded_with_a_leftover_key, secret_missing, half_upgraded_secret_missing],
)
def test_another_active_key_is_named_until_a_run_passes_the_check(
    world: World, prepare: Callable[[World], None]
) -> None:
    prepare(world)
    world.refused_reads = (QUOTAS,)

    result = world.create()

    assert result.exit_code != 0
    others = [key for key in world.keys(world.account) if key != world.secret_key]
    assert len(others) == 1
    assert_names_keys(result, others)
    world.refused_reads = ()
    assert_upgraded(world, world.create())


@pytest.mark.parametrize(
    ("fault", "permit_delay"),
    [(Fault("kubectl exec", "Error: code = Unavailable", times=3), 0.0), (None, 90.0)],
    ids=["nebius-unavailable", "permits-not-yet-in-effect"],
)
def test_a_brief_failure_of_the_check_does_not_restart_a_healthy_provisioner(
    world: World, fault: Fault | None, permit_delay: float
) -> None:
    upgraded(world)
    key = world.secret_key
    restarts = len(world.restarted_at)
    world.faults = [copy.copy(fault)] if fault is not None else []
    world.permit_delay = permit_delay

    result = world.create()

    assert_upgraded(world, result)
    assert world.waited > 0, "the check failed at first"
    assert len(world.restarted_at) == restarts
    assert world.secret_key == key


def test_a_kept_key_gets_two_minutes_before_the_provisioner_restarts(
    world: World,
) -> None:
    key_inactive(world)
    kill_after_the_secret(world)
    started = world.waited
    restarts = len(world.restarted_at)

    result = world.create()

    assert_upgraded(world, result)
    (restarted,) = world.restarted_at[restarts:]
    # One pause between tries either side of the two minutes.
    assert 90 <= restarted - started <= 180


def test_with_another_active_key_the_provisioner_restarts_before_the_check(
    world: World,
) -> None:
    upgraded_with_a_leftover_key(world)
    steps = len(world.timeline)

    result = world.create()

    assert_upgraded(world, result)
    ran = world.timeline[steps:]
    assert ran.index("the provisioner restarted") < ran.index("check from the pod")
    assert world.outages == []


def test_an_inactive_leftover_key_goes_without_a_restart(world: World) -> None:
    upgraded(world)
    world.state.resources[leftover_key(world)].status["state"] = "INACTIVE"
    restarts = len(world.restarted_at)

    result = world.create()

    assert_upgraded(world, result)
    assert len(world.restarted_at) == restarts


# A Secret somebody damaged.


def damage_profile(world: World, damage: str) -> None:
    """Remove or edit the Secret's profile; the running pod keeps its own copy."""
    assert world.secret is not None
    if damage == "missing":
        del world.secret["config.yaml"]
    else:
        config = world.secret["config.yaml"]
        world.secret["config.yaml"] = config.replace("api.nebius.cloud", "api.example")
        assert world.secret["config.yaml"] != config


@pytest.mark.parametrize("damage", ["missing", "edited"])
@pytest.mark.parametrize("prepare", [upgraded, half_upgraded])
def test_a_secret_with_a_damaged_profile_is_written_again_with_a_new_key(
    world: World, prepare: Callable[[World], None], damage: str
) -> None:
    prepare(world)
    good = dict(world.secret or {})
    old_key = world.secret_key
    damage_profile(world, damage)

    result = world.create()

    assert_upgraded(world, result)
    assert world.secret is not None
    assert world.secret["config.yaml"] == good["config.yaml"]
    assert world.secret_key != old_key


def bad_private_key(kind: str) -> object:
    """Return one unreadable ``private-key`` value for a credentials file."""
    if kind == "garbage":
        return "damaged"
    if kind == "empty":
        return ""
    if kind == "whitespace":
        return "   "
    if kind == "none":
        return None
    if kind == "integer":
        return 123
    key = ec.generate_private_key(ec.SECP256R1())
    if kind == "public-key-pem":
        return (
            key.public_key()
            .public_bytes(Encoding.PEM, PublicFormat.SubjectPublicKeyInfo)
            .decode()
        )
    if kind == "encrypted-pem":
        return key.private_bytes(
            Encoding.PEM, PrivateFormat.PKCS8, BestAvailableEncryption(b"secret")
        ).decode()
    msg = f"unknown kind: {kind}"
    raise AssertionError(msg)


@pytest.mark.parametrize(
    "damage",
    [
        "garbage",
        "empty",
        "whitespace",
        "none",
        "integer",
        "missing",
        "public-key-pem",
        "encrypted-pem",
    ],
)
def test_a_secret_with_an_unreadable_private_key_is_replaced_with_a_new_key(
    world: World, damage: str
) -> None:
    upgraded(world)
    assert world.secret is not None
    old_key = world.secret_key
    credentials = json.loads(world.secret["credentials.json"])
    if damage == "missing":
        del credentials["subject-credentials"]["private-key"]
    else:
        credentials["subject-credentials"]["private-key"] = bad_private_key(damage)
    world.secret["credentials.json"] = json.dumps(credentials)
    world.kubernetes.mounted = dict(world.secret)

    result = world.create()

    assert_upgraded(world, result)
    assert world.secret_key != old_key


@pytest.mark.parametrize("mounted", [True, False], ids=["mounted", "unmounted"])
@pytest.mark.parametrize("prepare", [upgraded, half_upgraded])
def test_a_secret_with_a_garbage_private_key_is_replaced_regardless_of_pod_mount(
    world: World, prepare: Callable[[World], None], mounted: bool
) -> None:
    prepare(world)
    assert world.secret is not None
    old_key = world.secret_key
    credentials = json.loads(world.secret["credentials.json"])
    credentials["subject-credentials"]["private-key"] = "damaged"
    world.secret["credentials.json"] = json.dumps(credentials)
    if mounted:
        world.kubernetes.mounted = dict(world.secret)

    result = world.create()

    assert_upgraded(world, result)
    assert world.secret_key != old_key


@pytest.mark.parametrize("prepare", [upgraded, half_upgraded])
def test_a_kept_key_that_cannot_sign_in_says_to_delete_the_secret(
    world: World, prepare: Callable[[World], None]
) -> None:
    prepare(world)
    assert world.secret is not None
    old_key = world.secret_key
    credentials = json.loads(world.secret["credentials.json"])
    credentials["subject-credentials"]["private-key"] = pem_private_key()
    world.secret["credentials.json"] = json.dumps(credentials)
    world.kubernetes.mounted = dict(world.secret)

    result = world.create()

    assert result.exit_code != 0
    assert world.secret_key == old_key
    said = " ".join(result.stderr.split())
    before, found, after = said.partition(SECRET)
    assert found
    assert "delete" in before.lower()
    assert "create" in after
    world.kubernetes.secrets.clear()
    assert_upgraded(world, world.create())


def assert_advice_to_delete_the_secret(result: Result, given: bool) -> None:
    """The command failed, and its error does or doesn't say to delete the Secret."""
    assert result.exit_code != 0
    said = " ".join(result.stderr.split())
    assert (SECRET in said and "delete" in said.lower()) is given, said


def test_a_kept_key_whose_pod_is_another_account_says_to_delete_the_secret(
    world: World,
) -> None:
    upgraded(world)
    project = world.project("default-project-eu-west1")
    other = world.id_of("service-account", project, ACCOUNT)
    _, credentials = world.signing_key(other, project)
    world.kubernetes.mounted = {
        **(world.secret or {}),
        "credentials.json": credentials,
    }
    world.stale_mount = True

    assert_advice_to_delete_the_secret(world.create(), given=True)


@pytest.mark.parametrize(
    "error",
    [
        KEY_NOT_ACCEPTED,
        "Error: reason: JwtKeyNotExists",
        WRONG_PRIVATE_KEY,
        "Error: reason: IncorrectJwt",
        "Error: rpc error: code = Unauthenticated desc = bad key",
    ],
    ids=[
        "not-listed-text",
        "not-listed-reason",
        "wrong-private-key-text",
        "wrong-private-key-reason",
        "unauthenticated",
    ],
)
def test_a_kept_key_nebius_refuses_says_to_delete_the_secret_and_not_which_key(
    world: World, error: str
) -> None:
    upgraded(world)
    refused = error.format(key_id=world.secret_key)
    world.faults = [Fault("kubectl exec", refused, times=-1)]

    result = world.create()

    assert_advice_to_delete_the_secret(result, given=True)
    assert world.secret_key not in result.output
    assert "not exists" not in result.output
    assert "Invalid signature" not in result.output


@pytest.mark.parametrize(
    "error",
    [
        'Error from server (Forbidden): pods "x" is forbidden',
        "error: You must be logged in to the server (Unauthorized)",
        "The connection to the server k8s.test was refused",
        TIMED_OUT,
        "Error: rpc error: code = Unavailable desc = try again",
        "Error: rpc error: code = InvalidArgument desc = wrong parent id",
    ],
    ids=[
        "forbidden",
        "kubernetes-login",
        "unreachable",
        "timeout",
        "nebius-is-down",
        "another-invalid-argument",
    ],
)
def test_a_check_that_says_nothing_about_the_key_never_says_to_delete_the_secret(
    world: World, error: str
) -> None:
    upgraded(world)
    world.faults = [Fault("kubectl exec", error, times=-1)]

    assert_advice_to_delete_the_secret(world.create(), given=False)


@pytest.mark.parametrize(
    ("prepare", "restarts"),
    [(World.supply_project, 0), (World.old_cluster, 1)],
    ids=["new-cluster", "upgrade"],
)
def test_a_new_key_nebius_accepts_late_needs_no_advice_or_extra_restart(
    world: World, prepare: Callable[[World], object], restarts: int
) -> None:
    prepare(world)
    world.key_delay = 90.0

    result = world.create()

    assert_upgraded(world, result)
    assert world.waited >= 90
    assert "delete secret" not in " ".join(result.output.split()).lower()
    assert len(world.restarted_at) == restarts


@pytest.mark.parametrize("prepare", [World.supply_project, key_deleted])
def test_only_a_later_run_says_to_delete_the_secret_of_a_refused_new_key(
    world: World, prepare: Callable[[World], object]
) -> None:
    prepare(world)
    world.key_delay = 3600.0

    first, second = world.create(), world.create()

    assert world.timeline[-1] == "check from the pod"
    assert_advice_to_delete_the_secret(first, given=False)
    assert_advice_to_delete_the_secret(second, given=True)


@pytest.mark.parametrize("pinned", ["1.4.1", None], ids=["pinned", "a-new-folder"])
def test_only_a_run_after_the_upgrade_says_to_delete_the_secret_of_its_key(
    world: World, pinned: str | None
) -> None:
    world.old_cluster(pinned)

    def nebius_stops_accepting_the_key() -> None:
        world.key_delay = math.inf

    # The key has passed the upgrade's own check by its last apply.
    last_apply = "terraform apply (?!.*-target=)"
    world.meanwhile = [(last_apply, nebius_stops_accepting_the_key)]

    upgrade = world.create()
    key = world.secret_key
    later = world.create()

    assert world.meanwhile == [], "the upgrade got to its last apply"
    assert world.state.terraform.keys().isdisjoint(DESTROYED)
    assert world.keys(world.account) == [key], "neither run made another key"
    assert_advice_to_delete_the_secret(upgrade, given=False)
    assert_advice_to_delete_the_secret(later, given=True)


def test_a_kept_key_that_signs_in_but_lacks_access_keeps_its_secret(
    world: World,
) -> None:
    upgraded(world)
    world.refused_reads = (QUOTAS,)

    result = world.create()

    assert result.exit_code != 0
    assert "quota" in result.stderr.lower()
    assert SECRET not in result.stderr, "deleting it wouldn't help"


# An account of the provisioner's name that may be another cluster's.


def someone_elses_account(world: World) -> None:
    """Have the customer's own project hold such an account, with a group and a key."""
    project = world.supply_project()
    account = world.add("service-account", project, ACCOUNT)
    group = world.add("group", TENANT, "acme-other-provisioner")
    world.add("group-membership", group, member_id=account)
    world.signing_key(account, project)


def old_cluster_with_keys_outside_its_group(world: World) -> None:
    """Make an old cluster whose provisioner's account has a key the CLI didn't make."""
    world.old_cluster()
    world.signing_key(world.account, world.cluster_project)


def assert_refused_as_somebody_elses(result: Result) -> None:
    """The error names the account, and what to do about it."""
    assert result.exit_code != 0
    said = " ".join(result.stderr.split())
    assert ACCOUNT in said
    assert OWN_GROUP in said, "the group to add it to, if it is this cluster's"
    assert "different project" in said


def someone_elses_account_with_an_inactive_key(world: World) -> None:
    someone_elses_account(world)
    (key,) = world.keys(world.account)
    world.state.resources[key].status["state"] = "INACTIVE"


FOREIGN_ACCOUNTS = [
    someone_elses_account,
    someone_elses_account_with_an_inactive_key,
    old_cluster_with_keys_outside_its_group,
]


@pytest.mark.parametrize("prepare", FOREIGN_ACCOUNTS)
def test_an_account_with_keys_outside_the_clusters_group_is_refused_unchanged(
    world: World, prepare: Callable[[World], None]
) -> None:
    prepare(world)
    account = world.account
    keys = world.keys(account)
    groups = world.groups_of(account)
    old_access = set(DESTROYED) & world.state.terraform.keys()

    results = [world.create(), world.create()]

    for result in results:
        assert_refused_as_somebody_elses(result)
    assert world.keys(account) == keys
    assert world.groups_of(account) == groups
    assert old_access <= world.state.terraform.keys()
    assert "write the Secret" not in world.timeline
    assert "restart the provisioner" not in world.timeline


@pytest.mark.parametrize("prepare", FOREIGN_ACCOUNTS)
def test_adding_the_refused_account_to_the_clusters_group_lets_create_pass(
    world: World, prepare: Callable[[World], None]
) -> None:
    prepare(world)
    assert world.create().exit_code != 0
    join_own_group(world)

    result = world.create()

    assert_ready(world, result)
    assert OWN_GROUP in world.groups_of(world.account)


def old_cluster_in_a_shared_project(world: World) -> None:
    """Make an old cluster in the customer's project, whose account has a key."""
    world.supply_project()
    old_cluster_with_keys_outside_its_group(world)


def old_cluster_in_a_new_folder(world: World) -> None:
    """Make the same cluster, with nothing here that says its release."""
    world.supply_project()
    world.old_cluster(None)
    world.signing_key(world.account, world.cluster_project)


def upgraded_then_taken_out_of_its_group(world: World) -> None:
    """Upgrade a cluster in the customer's project, then empty its group."""
    world.supply_project()
    upgraded(world)
    group = world.id_of("group", TENANT, OWN_GROUP)
    for membership in world.find("group-membership", group):
        world.remove(membership.id)


@pytest.mark.parametrize("flags", [(), ("--module-version", "1.5.0")])
@pytest.mark.parametrize(
    "prepare",
    [
        someone_elses_account,
        old_cluster_in_a_shared_project,
        old_cluster_in_a_new_folder,
        upgraded_then_taken_out_of_its_group,
    ],
)
def test_somebody_elses_account_in_a_supplied_project_stops_create_before_terraform(
    world: World, prepare: Callable[[World], None], flags: tuple[str, ...]
) -> None:
    prepare(world)
    terraform = dict(world.state.terraform)
    ran = len(world.commands)

    result = world.create(*flags)

    assert_refused_as_somebody_elses(result)
    applies = [
        command
        for command in world.commands[ran:]
        if command.startswith("terraform apply")
    ]
    assert applies == []
    assert world.state.terraform == terraform


def test_a_hosted_clusters_account_with_keys_does_not_stop_create(
    world: World,
) -> None:
    someone_elses_account(world)
    world.raw_spec["values"]["byoc_scope"] = "platform"
    keys = world.keys(world.account)

    result = world.create()

    assert result.exit_code == 0, result.output
    assert "nebius_mk8s_v1_cluster.arena" in world.state.terraform
    assert world.keys(world.account) == keys


def supplied_project_without_an_account(world: World) -> None:
    world.supply_project()


def supplied_project_with_a_keyless_account(world: World) -> None:
    world.add("service-account", world.supply_project(), ACCOUNT)


def supplied_project_with_this_clusters_account(world: World) -> None:
    supplied_project_with_a_keyless_account(world)
    leftover_key(world)


@pytest.mark.parametrize(
    "prepare",
    [
        supplied_project_without_an_account,
        supplied_project_with_a_keyless_account,
        supplied_project_with_this_clusters_account,
    ],
)
def test_create_builds_in_a_supplied_project_nobody_else_uses(
    world: World, prepare: Callable[[World], None]
) -> None:
    prepare(world)

    result = world.create()

    assert_ready(world, result)
    assert "nebius_mk8s_v1_cluster.arena" in world.state.terraform


def test_an_account_somebody_starts_using_during_the_build_is_still_refused(
    world: World,
) -> None:
    supplied_project_with_a_keyless_account(world)
    account, project = world.account, world.cluster_project
    world.meanwhile = [("terraform apply", lambda: world.signing_key(account, project))]

    result = world.create()

    assert "nebius_mk8s_v1_cluster.arena" in world.state.terraform
    assert_refused_as_somebody_elses(result)
    assert len(world.keys(account)) == 1
    assert world.groups_of(account) == set()
    assert "write the Secret" not in world.timeline


# Two people running create at once.


def test_leftover_keys_stay_when_another_run_changes_the_secret(world: World) -> None:
    upgraded_with_a_leftover_key(world)
    before = world.keys(world.account)

    def another_run_writes_the_secret() -> None:
        assert world.secret is not None
        _, credentials = world.signing_key(world.account, world.cluster_project)
        world.secret["credentials.json"] = credentials

    # While this run's last check is going on.
    world.meanwhile = [("exec .* compute instance list", another_run_writes_the_secret)]

    result = world.create()

    assert world.meanwhile == [], "the other run wrote its key"
    assert result.exit_code != 0
    assert world.keys(world.account) == [*before, world.secret_key]
    said = " ".join(result.stderr.split())
    assert "Rerun" in said
    assert "create" in said
    assert_upgraded(world, world.create())


# An operator that is offline, or a provisioner that isn't running.


@pytest.mark.parametrize("prepare", [upgraded, *NEEDS_A_KEY])
def test_an_offline_operator_is_reinstalled_before_the_check(
    world: World, prepare: Callable[[World], None]
) -> None:
    prepare(world)
    world.take_offline()
    steps = len(world.timeline)

    result = world.create()

    assert_upgraded(world, result)
    ran = world.timeline[steps:]
    installed = ran.index("install the operator")
    assert "check from the pod" not in ran[:installed]
    assert "check from the pod" in ran[installed:]


def test_create_waits_for_a_provisioner_recovering_from_a_failed_rollout(
    world: World,
) -> None:
    upgraded(world)
    world.take_offline()
    world.starts_in = 300.0
    restarts = len(world.restarted_at)

    result = world.create()

    assert_upgraded(world, result)
    assert len(world.restarted_at) == restarts


def assert_says_to_reconnect(result: Result) -> None:
    """The error names the Deployment, and the two commands that repair it."""
    said = " ".join(result.stderr.split())
    assert DEPLOYMENT in said
    _, found, then = said.partition(f"arena clusters reconnect {CLUSTER_ID}")
    assert found
    assert "create" in then


@pytest.mark.parametrize("connected", [True, False], ids=["connected", "reinstalled"])
def test_a_provisioner_that_never_becomes_available_fails_without_a_restart(
    world: World, connected: bool
) -> None:
    upgraded(world)
    key = world.secret_key
    world.take_offline()
    world.kubernetes.connected = connected
    world.starts_in = math.inf
    started = world.waited
    restarts = len(world.restarted_at)

    result = world.create()

    assert result.exit_code != 0
    assert_says_to_reconnect(result)
    assert len(world.restarted_at) == restarts
    # Ten minutes, and the pauses of anything else that waits.
    assert 600 <= world.waited - started <= 660
    assert world.secret_key == key
    assert world.keys(world.account) == [key]


def test_an_upgrade_whose_provisioner_does_not_restart_says_how_to_repair_it(
    world: World,
) -> None:
    old = old_secret(world)
    world.take_offline()

    result = world.create()

    assert result.exit_code != 0
    assert_says_to_reconnect(result)
    assert world.secret == old
    assert set(DESTROYED) <= world.state.terraform.keys()
    assert "install the operator" not in world.timeline
    world.install_operator(world.kubernetes)
    assert_upgraded(world, world.create())


def test_an_upgrade_that_kept_its_key_stops_when_the_provisioner_is_unavailable(
    world: World,
) -> None:
    half_upgraded(world)
    key = world.secret_key
    world.take_offline()
    restarts = len(world.restarted_at)

    result = world.create()

    assert result.exit_code != 0
    assert_says_to_reconnect(result)
    assert len(world.restarted_at) == restarts
    assert world.secret_key == key
    assert set(DESTROYED) <= world.state.terraform.keys()


def test_an_upgrade_goes_ahead_when_only_the_operator_is_offline(world: World) -> None:
    world.old_cluster()
    world.take_offline(provisioner_runs=True)

    result = world.create()

    assert_upgraded(world, result)
    assert world.outages == []
    assert world.steps()[-2:] == ["install the operator", "check from the pod"]


def test_an_upgrade_leaves_a_kept_keys_leftovers_until_the_end(world: World) -> None:
    half_upgraded(world)
    leftover = leftover_key(world)
    world.apply_fails_after = 0

    result = world.create()

    assert result.exit_code != 0
    assert leftover in world.state.resources
    assert_upgraded(world, world.create())
    assert leftover not in world.state.resources


# The private key. The world fixture also checks the terminal, the log and every
# file after each test.

QUOTED = "Error from server (BadRequest): cannot read this manifest:"


@pytest.mark.parametrize(
    "fault",
    [
        None,
        Fault("iam auth-public-key generate", "Error: code = Unavailable", after=True),
        Fault("iam auth-public-key generate", KeyboardInterrupt, after=True),
        Fault("<Secret/arena-byoc-provisioner-nebius>", QUOTED),
        Fault("<Secret/arena-byoc-provisioner-nebius>", KeyboardInterrupt, after=True),
        Fault("kubectl exec", "Error: code = Unauthenticated", times=-1),
        Fault("kubectl exec", KeyboardInterrupt),
    ],
    ids=[
        "success",
        "generate-fails",
        "ctrl-c-at-generate",
        "kubectl-quotes-the-secret",
        "ctrl-c-at-the-secret",
        "check-fails",
        "ctrl-c-at-the-check",
    ],
)
def test_the_private_key_is_never_shown_or_left_in_a_file(
    world: World, fault: Fault | None
) -> None:
    world.old_cluster()
    world.faults = [copy.copy(fault)] if fault is not None else []

    result = world.create()

    assert "make the key" in world.timeline
    assert (result.exit_code == 0) is (fault is None), result.output
    assert world.private_key_copies(result, printed="") == []


def test_the_key_is_made_in_a_folder_only_its_user_can_open(world: World) -> None:
    spec, outputs = world.applied_cluster()

    get_provider("nebius").post_apply(spec, outputs)

    assert [oct(mode & 0o077) for mode in world.key_folder_modes] == ["0o0"]
