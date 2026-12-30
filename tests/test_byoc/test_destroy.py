# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""``arena clusters destroy``: one storage flag, and the state found from Arena's spec.

The cluster, its network and its job projects always go. The data bucket, its
IAM and the Terraform state bucket go only with ``--delete-storage``; the
state goes last, since it tracks the storage. AWS callers are checked before
using state or Kubernetes.
"""

from __future__ import annotations

import copy
import json
import os
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import cast

import click
import pytest

from agilerl.byoc.provisioning import provisioner as provisioner_module
from agilerl.byoc.provisioning.module_catalog import read_module_pin
from agilerl.byoc.provisioning.providers import get_provider
from agilerl.byoc.provisioning.providers.aws import access as aws_access
from agilerl.byoc.provisioning.providers.aws import provider as aws_provider
from agilerl.byoc.provisioning.providers.aws import terraform as aws_terraform
from agilerl.byoc.provisioning.providers.aws.jobs import regions_with_gpu_quota
from agilerl.byoc.provisioning.providers.aws.provisioner import (
    bootstrap_provisioner,
    caller_policy,
    require_caller_account,
)
from agilerl.byoc.provisioning.providers.aws.terraform import (
    bucket_exists,
    delete_access_keys,
    delete_terraform_state_bucket,
    delete_tfstate_user,
    terraform_state_bucket_exists,
)
from agilerl.byoc.provisioning.providers.base import (
    BeforeDestroy,
    CreatedProjectsQuery,
    DestroyDeferred,
    DestroyExclusions,
    InstallCni,
)
from agilerl.byoc.provisioning.providers.gcp import gcloud as gcp_gcloud
from agilerl.byoc.provisioning.providers.gcp import provider as gcp_provider
from agilerl.byoc.provisioning.providers.nebius import provider as nebius_provider
from agilerl.byoc.provisioning.providers.nebius import terraform as nebius_terraform
from agilerl.byoc.provisioning.provisioner import ClusterProvisioner
from agilerl.byoc.provisioning.spec import ClusterSpec
from agilerl.byoc.provisioning.terraform import TerraformApplyError, TerraformRunner

from .azure_world import (
    ADMIN,
    AKS,
    KEPT,
    STATE,
    USER,
    AzureWorld,
)
from .azure_world import (
    CLUSTER as AKS_ADDRESS,
)
from .nebius_world import ACCOUNT as PROVISIONER
from .nebius_world import (
    CLUSTER_ID,
    SHARED_GROUP,
    TENANT,
    Fault,
    World,
)
from .test_aws_install_policy import ACCOUNT, PROVISIONER_ARN, allows, iam_actions
from .test_azure_lifecycle import spec as azure_spec
from .test_module_catalog import catalogue
from .test_nebius_ephemeral import leftover_key
from .test_provisioned_cluster_spec import AWS_SPEC, GCP_SPEC, NEBIUS_SPEC

NEBIUS = ClusterSpec.from_dict(NEBIUS_SPEC)
AWS = ClusterSpec.from_dict(AWS_SPEC)
GCP = ClusterSpec.from_dict(GCP_SPEC)
STORAGE_PROJECT = "project-storage"
# What the cluster spec holds once provisioning has made both projects.
MADE = replace(
    NEBIUS,
    nebius=replace(
        NEBIUS.nebius_cloud(),
        project_id="project-arena",
        storage_project_id=STORAGE_PROJECT,
    ),
)
KEYS = nebius_terraform.TerraformStateCredentials("state-key", "state-secret")


@dataclass
class FakeProvider:
    """A cloud that records the destroy steps; it made both of its projects."""

    steps: list[tuple[str, object]] = field(default_factory=list)
    state_bucket: bool = True

    def remote_state_available(self, _spec: ClusterSpec) -> bool:
        return self.state_bucket

    def prepare(
        self, spec: ClusterSpec, state_dir: Path, **_: object
    ) -> tuple[ClusterSpec, Path]:
        return spec, state_dir

    def created_projects(self, _query: CreatedProjectsQuery) -> tuple[bool, bool]:
        return (True, True)

    def refuse_while_job_vms(self, _spec: ClusterSpec) -> None:
        self.steps.append(("refuse", None))

    def check_missing_state(self, _spec: ClusterSpec) -> None:
        self.steps.append(("missing", None))

    def before_destroy(self, _query: BeforeDestroy) -> None:
        self.steps.append(("before", None))

    def destroy_exclusions(self, query: DestroyExclusions) -> tuple[str, ...]:
        return () if query.delete_storage else ("bucket",)

    def destroy_deferred(self, query: DestroyDeferred) -> None:
        self.steps.append(("deferred", query.delete_storage))

    def finish_destroy(self, _spec: ClusterSpec, **kwargs: object) -> bool:
        self.steps.append(("finish", kwargs))
        return bool(kwargs["delete_storage"])


@dataclass
class FakeRunner:
    """Terraform as far as destroy uses it."""

    destroyed: list[tuple[str, ...]] = field(default_factory=list)

    def initialize(self, _work_dir: Path, _spec: ClusterSpec) -> None:
        return None

    def state_list(self, _work_dir: Path) -> tuple[str, ...]:
        return ("cluster", "bucket")

    def destroy(self, _work_dir: Path, exclude: tuple[str, ...] = ()) -> None:
        self.destroyed.append(exclude)


@pytest.mark.parametrize("delete_storage", [False, True])
def test_destroy_keeps_the_storage_and_its_project_unless_asked(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, delete_storage: bool
) -> None:
    cloud = FakeProvider()
    runner = FakeRunner()
    monkeypatch.setattr(provisioner_module, "get_provider", lambda _name: cloud)

    destroyed = ClusterProvisioner(cast("TerraformRunner", runner)).destroy(
        NEBIUS, tmp_path, delete_storage=delete_storage, before_teardown=lambda: None
    )

    assert destroyed.found_state
    assert destroyed.storage_deleted is delete_storage
    assert runner.destroyed == [() if delete_storage else ("bucket",)]
    assert cloud.steps == [
        ("refuse", None),
        ("refuse", None),
        ("before", None),
        ("deferred", delete_storage),
        (
            "finish",
            {
                "delete_compute_project": True,
                "delete_storage_project": delete_storage,
                "delete_storage": delete_storage,
                "state_dir": tmp_path,
                "state_missing": False,
            },
        ),
    ]


def test_destroy_checks_for_job_vms_then_tears_down_then_lets_the_provider_delete(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cloud = FakeProvider()
    runner = FakeRunner()
    monkeypatch.setattr(provisioner_module, "get_provider", lambda _name: cloud)

    def teardown() -> None:
        assert runner.destroyed == []
        cloud.steps.append(("teardown", None))

    ClusterProvisioner(cast("TerraformRunner", runner)).destroy(
        NEBIUS, tmp_path, before_teardown=teardown
    )

    assert [step for step, _ in cloud.steps][:4] == [
        "refuse",
        "teardown",
        "refuse",
        "before",
    ]
    assert runner.destroyed == [("bucket",)]


@pytest.mark.parametrize("state_bucket", [False, True])
def test_a_refused_teardown_leaves_the_provider_with_nothing_deleted(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, state_bucket: bool
) -> None:
    cloud = FakeProvider(state_bucket=state_bucket)
    runner = FakeRunner()
    monkeypatch.setattr(provisioner_module, "get_provider", lambda _name: cloud)

    def refused() -> None:
        msg = "Work is live."
        raise click.ClickException(msg)

    with pytest.raises(click.ClickException, match="Work is live"):
        ClusterProvisioner(cast("TerraformRunner", runner)).destroy(
            NEBIUS, tmp_path, before_teardown=refused
        )

    assert [step for step, _ in cloud.steps] == ["refuse"]
    assert runner.destroyed == []


def test_a_destroy_the_provider_refuses_never_tears_down(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    class Refusing(FakeProvider):
        def refuse_while_job_vms(self, _spec: ClusterSpec) -> None:
            msg = "Job VMs remain."
            raise click.ClickException(msg)

    torn_down: list[bool] = []
    monkeypatch.setattr(provisioner_module, "get_provider", lambda _name: Refusing())

    with pytest.raises(click.ClickException, match="Job VMs remain"):
        ClusterProvisioner(cast("TerraformRunner", FakeRunner())).destroy(
            NEBIUS, tmp_path, before_teardown=lambda: torn_down.append(True)
        )

    assert torn_down == []


@pytest.mark.parametrize("delete_storage", [False, True])
def test_destroy_again_deletes_only_storage_an_earlier_destroy_left_when_asked(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, delete_storage: bool
) -> None:
    cloud = FakeProvider(state_bucket=False)
    runner = FakeRunner()
    monkeypatch.setattr(provisioner_module, "get_provider", lambda _name: cloud)

    destroyed = ClusterProvisioner(cast("TerraformRunner", runner)).destroy(
        NEBIUS,
        tmp_path,
        delete_storage=delete_storage,
        before_teardown=lambda: cloud.steps.append(("disable", None)),
    )

    assert not destroyed.found_state
    assert destroyed.storage_deleted is delete_storage
    assert runner.destroyed == []
    finish = {
        "delete_compute_project": True,
        "delete_storage_project": True,
        "delete_storage": True,
        "state_dir": tmp_path,
        "state_missing": True,
    }
    assert cloud.steps[:3] == [("refuse", None), ("disable", None), ("refuse", None)]
    assert cloud.steps[3] == ("missing", None)
    assert cloud.steps[4:] == ([("finish", finish)] if delete_storage else [])


@pytest.mark.parametrize("exists", [True, False])
def test_aws_destroy_opens_the_state_only_while_its_bucket_exists(
    monkeypatch: pytest.MonkeyPatch, exists: bool
) -> None:
    monkeypatch.setattr(
        aws_provider,
        "require_caller_account",
        lambda _account, cluster_teardown=False: None,
    )
    monkeypatch.setattr(
        aws_provider, "terraform_state_bucket_exists", lambda _spec: exists
    )

    assert get_provider("aws").remote_state_available(AWS) is exists


@pytest.fixture
def nebius_calls(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> list[tuple[str, str]]:
    """The Nebius deletes ``finish_destroy`` makes, in order.

    Anything else it looks up in Nebius, *world* answers: nothing is there.
    """
    assert world.region_projects() == set()
    calls: list[tuple[str, str]] = []
    monkeypatch.setattr(nebius_provider, "nebius_project_exists", lambda _id: True)
    for name in (
        "delete_project_compute_disks",
        "delete_nebius_project",
        "delete_project_storage_buckets",
    ):
        monkeypatch.setattr(
            nebius_provider,
            name,
            lambda project_id, name=name: calls.append((name, project_id)),
        )
    for name in (
        "delete_ephemeral_regions",
        "delete_tfstate_iam",
        "delete_terraform_state_bucket",
    ):
        monkeypatch.setattr(
            nebius_provider,
            name,
            lambda spec, name=name: calls.append((name, spec.name)) or [],
        )
    return calls


def test_nebius_destroy_deletes_everything_else_past_a_project_nebius_keeps(
    nebius_calls: list[tuple[str, str]],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    kept = "Nebius project project-arena, kept by its default public IP pool pool-1"

    def delete_project(project_id: str) -> str | None:
        nebius_calls.append(("delete_nebius_project", project_id))
        return kept if project_id == "project-arena" else None

    monkeypatch.setattr(nebius_provider, "delete_nebius_project", delete_project)

    get_provider("nebius").finish_destroy(
        MADE,
        delete_compute_project=True,
        delete_storage_project=True,
        delete_storage=True,
        state_dir=tmp_path,
    )

    assert nebius_calls == [
        ("delete_project_compute_disks", "project-arena"),
        ("delete_nebius_project", "project-arena"),
        ("delete_ephemeral_regions", NEBIUS.name),
        ("delete_tfstate_iam", NEBIUS.name),
        ("delete_terraform_state_bucket", NEBIUS.name),
        ("delete_project_storage_buckets", STORAGE_PROJECT),
        ("delete_nebius_project", STORAGE_PROJECT),
    ]
    output = " ".join(capsys.readouterr().out.split())
    assert f"{kept}." in output
    assert (
        "Contact Nebius support to delete the pool, then rerun destroy with --delete-storage"
        in output
    )


def test_nebius_destroy_takes_the_job_projects_and_keeps_the_storage(
    nebius_calls: list[tuple[str, str]], tmp_path: Path
) -> None:

    get_provider("nebius").finish_destroy(
        MADE,
        delete_compute_project=True,
        delete_storage_project=False,
        delete_storage=False,
        state_dir=tmp_path,
    )

    assert nebius_calls == [
        ("delete_project_compute_disks", "project-arena"),
        ("delete_nebius_project", "project-arena"),
        ("delete_ephemeral_regions", NEBIUS.name),
    ]


def test_nebius_destroy_with_the_storage_deletes_the_state_last(
    nebius_calls: list[tuple[str, str]], tmp_path: Path
) -> None:
    keys = nebius_terraform.credentials_path(tmp_path / "terraform")
    keys.write_text("{}")

    get_provider("nebius").finish_destroy(
        MADE,
        delete_compute_project=False,
        delete_storage_project=True,
        delete_storage=True,
        state_dir=tmp_path / "terraform",
    )

    assert nebius_calls == [
        ("delete_ephemeral_regions", NEBIUS.name),
        ("delete_tfstate_iam", NEBIUS.name),
        ("delete_terraform_state_bucket", NEBIUS.name),
        ("delete_project_storage_buckets", STORAGE_PROJECT),
        ("delete_nebius_project", STORAGE_PROJECT),
    ]
    assert not keys.exists()


def test_nebius_destroy_with_the_storage_again_finds_nothing_left(
    nebius_calls: list[tuple[str, str]],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(nebius_provider, "find_tenant_project_id", lambda *_: None)
    monkeypatch.setattr(nebius_provider, "find_storage_project_id", lambda _spec: None)

    assert not get_provider("nebius").remote_state_available(NEBIUS)
    get_provider("nebius").finish_destroy(
        NEBIUS,
        delete_compute_project=True,
        delete_storage_project=True,
        delete_storage=True,
        state_dir=tmp_path,
    )

    assert nebius_calls == [("delete_ephemeral_regions", NEBIUS.name)]


# The provisioner's own identity.

OWN_GROUP = f"{NEBIUS.name}-provisioner"
OTHER = "acme-other-4e5f6a7b"


def another_cluster(world: World) -> tuple[str, set[tuple[str, str]]]:
    """Make a second cluster in the tenant.

    :return: Its provisioner's account, and its group's permits.
    """
    spec, outputs = world.applied_cluster(OTHER, "byoc-other")
    get_provider("nebius").post_apply(spec, outputs)
    account = world.id_of("service-account", outputs.project_id or "", PROVISIONER)
    permits = world.permits(f"{OTHER}-provisioner")
    assert permits
    return account, permits


@pytest.mark.parametrize("supplied", [False, True], ids=["arenas", "customers"])
def test_nebius_destroy_deletes_the_provisioners_account_key_and_group(
    world: World, supplied: bool
) -> None:
    project = world.supply_project() if supplied else None
    world.old_cluster()
    created = world.create()
    assert created.exit_code == 0, created.output
    account = world.account
    (key,) = world.keys(account)
    assert world.groups_of(account) == {OWN_GROUP}

    result = world.arena("destroy", CLUSTER_ID)

    assert result.exit_code == 0, result.output
    assert world.find("group", TENANT, OWN_GROUP) == []
    assert world.state.resources.keys().isdisjoint({account, key})
    assert (project in world.state.resources) is supplied


def test_nebius_destroy_leaves_another_clusters_provisioner_alone(
    world: World,
) -> None:
    world.supply_project()
    world.old_cluster()
    created = world.create()
    assert created.exit_code == 0, created.output
    account, permits = another_cluster(world)
    shared = world.permits(SHARED_GROUP)
    sharing = world.id_of(
        "service-account", world.project("default-project-eu-west1"), PROVISIONER
    )

    result = world.arena("destroy", CLUSTER_ID)

    assert result.exit_code == 0, result.output
    assert world.groups_of(account) == {f"{OTHER}-provisioner"}
    assert world.permits(f"{OTHER}-provisioner") == permits
    assert len(world.keys(account)) == 1
    assert world.groups_of(sharing) == {SHARED_GROUP}
    assert world.permits(SHARED_GROUP) == shared


def cluster_whose_account_another_took(world: World) -> None:
    """Have another cluster take the project's account while create builds this one."""
    project = world.supply_project()
    account = world.add("service-account", project, PROVISIONER)

    def another_cluster_takes_it() -> None:
        group = world.add("group", TENANT, f"{OTHER}-provisioner")
        world.add("group-membership", group, member_id=account)
        world.signing_key(account, project)

    world.meanwhile = [("terraform apply", another_cluster_takes_it)]
    assert world.create().exit_code != 0
    assert world.groups_of(account) == {f"{OTHER}-provisioner"}
    assert "nebius_mk8s_v1_cluster.arena" in world.state.terraform


def old_cluster_beside_another_clusters_keys(
    world: World, state: str = "ACTIVE"
) -> None:
    """Make an old cluster whose project's account, in the shared group, has a key."""
    project = world.supply_project()
    world.old_cluster(None)
    key, _ = world.signing_key(world.account, project)
    world.state.resources[key].status["state"] = state
    assert world.groups_of(world.account) == {SHARED_GROUP}


def old_cluster_beside_an_inactive_key(world: World) -> None:
    old_cluster_beside_another_clusters_keys(world, "INACTIVE")


@pytest.mark.parametrize(
    "prepare",
    [
        cluster_whose_account_another_took,
        old_cluster_beside_another_clusters_keys,
        old_cluster_beside_an_inactive_key,
    ],
)
def test_nebius_destroy_leaves_somebody_elses_account_alone_and_names_it(
    world: World, prepare: Callable[[World], None]
) -> None:
    prepare(world)
    account = world.account
    keys, groups = world.keys(account), world.groups_of(account)
    if not world.find("group", TENANT, OWN_GROUP):
        group = world.add("group", TENANT, OWN_GROUP)
        world.add("access-permit", group, role="viewer", resource_id=TENANT)

    result = world.arena("destroy", CLUSTER_ID)

    assert result.exit_code == 0, result.output
    assert PROVISIONER in result.output
    assert account in world.state.resources
    assert world.keys(account) == keys
    assert world.groups_of(account) == groups
    assert "nebius_mk8s_v1_cluster.arena" not in world.state.terraform
    assert world.region_projects() == set()
    assert world.find("group", TENANT, OWN_GROUP) == []


def test_nebius_destroy_keeps_no_account_in_a_project_arena_made(
    world: World,
) -> None:
    world.old_cluster(None)
    project, account = world.cluster_project, world.account
    key, _ = world.signing_key(account, project)

    result = world.arena("destroy", CLUSTER_ID)

    assert result.exit_code == 0, result.output
    assert world.state.resources.keys().isdisjoint({project, account, key})
    assert PROVISIONER not in result.output, "it isn't kept"


def test_nebius_destroy_deletes_an_older_clusters_account_which_has_no_keys(
    world: World,
) -> None:
    world.supply_project()
    world.old_cluster()
    account = world.account
    assert world.keys(account) == []
    (membership,) = [
        each.id
        for each in world.find("group-membership")
        if each.spec["member_id"] == account
    ]
    assert world.groups_of(account) == {SHARED_GROUP}

    result = world.arena("destroy", CLUSTER_ID, *catalogue(world, "1.4.1"))

    assert result.exit_code == 0, result.output
    assert account not in world.state.resources
    # Its group membership isn't left for Nebius to clear up.
    left = f"nebius iam group-membership delete --id {membership}"
    assert [each for each in world.commands if each.startswith(left)]


@pytest.mark.parametrize("after", [False, True], ids=["refused", "answer-lost"])
@pytest.mark.parametrize(
    "step", ["first-key", "second-key", "account", "permit", "group"]
)
def test_a_nebius_destroy_that_stops_part_way_is_finished_by_the_next_one(
    world: World, step: str, after: bool
) -> None:
    world.supply_project()
    world.old_cluster()
    created = world.create()
    assert created.exit_code == 0, created.output
    leftover_key(world)
    account = world.account
    keys = world.keys(account)
    group = world.id_of("group", TENANT, OWN_GROUP)
    (viewer,) = [
        permit.id
        for permit in world.find("access-permit", group)
        if permit.spec["role"] == "viewer"
    ]
    deleted = {
        "first-key": rf"auth-public-key delete .*({'|'.join(keys)})\b",
        "second-key": rf"auth-public-key delete .*({'|'.join(keys)})\b",
        "account": rf"service-account delete .*{account}\b",
        "permit": rf"access-permit delete .*{viewer}\b",
        "group": rf"iam group delete .*{group}\b",
    }
    unavailable = "Error: rpc error: code = Unavailable"
    fault = Fault(deleted[step], unavailable, after=after, skip=step == "second-key")
    world.faults = [fault]

    stopped = world.arena("destroy", CLUSTER_ID)

    assert fault.times == 0, "the command ran"
    assert stopped.exit_code != 0
    if account in world.state.resources:
        assert OWN_GROUP in world.groups_of(account), "still known as this cluster's"

    result = world.arena("destroy", CLUSTER_ID)

    assert result.exit_code == 0, result.output
    assert world.state.resources.keys().isdisjoint({account, *keys, group, viewer})


@pytest.mark.parametrize("gone", ["account", "project"])
def test_nebius_destroy_deletes_the_group_when_its_account_is_already_gone(
    world: World, gone: str
) -> None:
    project = world.supply_project()
    world.old_cluster()
    created = world.create()
    assert created.exit_code == 0, created.output
    world.watching = False
    world.remove(world.account if gone == "account" else project)

    result = world.arena("destroy", CLUSTER_ID)

    assert result.exit_code == 0, result.output
    assert world.find("group", TENANT, OWN_GROUP) == []


def test_nebius_destroy_leaves_a_hosted_clusters_provisioner_alone(
    world: World,
) -> None:
    project = world.supply_project()
    world.raw_spec["values"]["byoc_scope"] = "platform"
    world.old_cluster()
    account = world.account
    group = world.add("group", TENANT, OWN_GROUP)
    world.add("group-membership", group, member_id=account)
    world.add("access-permit", group, role="viewer", resource_id=TENANT)
    key, _ = world.signing_key(account, project)

    result = world.arena("destroy", CLUSTER_ID, *catalogue(world, "1.4.1"))

    assert result.exit_code == 0, result.output
    assert "nebius_mk8s_v1_cluster.arena" not in world.state.terraform
    assert world.keys(account) == [key]
    assert OWN_GROUP in world.groups_of(account)
    assert world.permits(OWN_GROUP) == {("viewer", TENANT)}


@pytest.mark.parametrize("version", ["1.2.0", "1.4.1"])
def test_nebius_destroy_takes_a_release_create_refuses(
    world: World, version: str
) -> None:
    world.old_cluster(version)

    result = world.arena("destroy", CLUSTER_ID, *catalogue(world, version))

    assert result.exit_code == 0, result.output
    assert "nebius_mk8s_v1_cluster.arena" not in world.state.terraform
    assert world.region_projects() == set()


NEBIUS_STORAGE = nebius_provider.NEBIUS_OBJECT_STORAGE_RESOURCES


@pytest.mark.parametrize("delete_storage", [False, True])
def test_nebius_first_pass_leaves_the_storage_and_the_projects(
    delete_storage: bool,
) -> None:
    kept = get_provider("nebius").destroy_exclusions(
        DestroyExclusions(NEBIUS, delete_storage=delete_storage)
    )

    assert set(kept) == {
        *NEBIUS_STORAGE,
        "nebius_iam_v2_project.arena",
        "nebius_iam_v2_project.storage",
    }


@dataclass
class StorageRunner:
    """Terraform as the storage pass uses it, over the addresses in state."""

    state: tuple[str, ...] = NEBIUS_STORAGE
    calls: list[tuple[str, object]] = field(default_factory=list)

    def state_attributes(self, _work_dir: Path) -> dict[str, dict[str, str]]:
        return {address: {"id": f"id-{address}"} for address in self.state}

    def state_rm(self, _work_dir: Path, address: str) -> None:
        self.calls.append(("state rm", address))

    def destroy(self, _work_dir: Path, only: tuple[str, ...] = ()) -> None:
        self.calls.append(("destroy", only))


@pytest.fixture
def deleted_buckets(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The ids of the buckets the Nebius CLI was asked to delete."""
    deleted: list[str] = []
    monkeypatch.setattr(
        nebius_provider,
        "delete_bucket",
        lambda bucket_id, name: deleted.append(f"{bucket_id} {name}"),
    )
    return deleted


def destroy_storage(runner: StorageRunner, delete_storage: bool) -> None:
    get_provider("nebius").destroy_deferred(
        DestroyDeferred(
            NEBIUS, Path("unused"), cast("TerraformRunner", runner), delete_storage
        )
    )


def test_nebius_storage_pass_deletes_the_bucket_with_its_objects_then_its_iam(
    deleted_buckets: list[str],
) -> None:
    runner = StorageRunner()

    destroy_storage(runner, delete_storage=True)

    bucket = "nebius_storage_v1_bucket.arena_data"
    assert deleted_buckets == [f"id-{bucket} {NEBIUS.arena.storage.bucket}"]
    assert runner.calls == [("state rm", bucket), ("destroy", NEBIUS_STORAGE)]


def test_nebius_storage_pass_deletes_no_bucket_its_state_does_not_hold(
    deleted_buckets: list[str],
) -> None:
    runner = StorageRunner(state=NEBIUS_STORAGE[1:])

    destroy_storage(runner, delete_storage=True)

    assert deleted_buckets == []
    assert runner.calls == [("destroy", NEBIUS_STORAGE)]


def test_nebius_destroy_keeping_the_storage_leaves_the_bucket_and_its_iam(
    deleted_buckets: list[str],
) -> None:
    runner = StorageRunner()

    destroy_storage(runner, delete_storage=False)

    assert deleted_buckets == []
    assert runner.calls == []


NOT_FOUND = (1, "", "Error: rpc error: code = NotFound desc = bucket not found")
GET = ["storage", "bucket", "get", "--id", "bucket-data"]


def bucket_answer(state: str, name: str = NEBIUS.arena.storage.bucket) -> tuple:
    payload = {
        "metadata": {"id": "bucket-data", "name": name},
        "status": {"state": state},
    }
    return (0, json.dumps(payload), "")


def fake_nebius_bucket(
    gets: list[tuple], calls: list[list[str]]
) -> nebius_terraform.NebiusRun:
    """A Nebius CLI answering each ``bucket get`` in turn, recording every call."""

    def run(argv: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        args = argv[1 : argv.index("--format")]
        calls.append(args)
        if args[2] != "get":
            return subprocess.CompletedProcess(argv, 0, "{}", "")
        return subprocess.CompletedProcess(argv, *gets.pop(0))

    return run


def delete_data_bucket(gets: list[tuple]) -> list[list[str]]:
    calls: list[list[str]] = []
    nebius_terraform.delete_bucket(
        "bucket-data", NEBIUS.arena.storage.bucket, run=fake_nebius_bucket(gets, calls)
    )
    return calls


@pytest.fixture
def nebius_cli(monkeypatch: pytest.MonkeyPatch) -> None:
    """Call the ``nebius`` CLI whether or not one is installed."""
    monkeypatch.setattr(
        nebius_terraform, "_nebius_cmd", lambda *args: ["nebius", *args]
    )


@pytest.mark.usefixtures("nebius_cli")
@pytest.mark.parametrize(
    ("state", "deletes"),
    [
        (
            "ACTIVE",
            [
                ["storage", "bucket", "delete", "--id", "bucket-data", "--ttl", "0s"],
                ["storage", "bucket", "purge", "--id", "bucket-data"],
            ],
        ),
        (
            "SCHEDULED_FOR_DELETION",
            [["storage", "bucket", "purge", "--id", "bucket-data"]],
        ),
    ],
)
def test_nebius_bucket_is_deleted_now_with_its_objects(
    state: str, deletes: list[list[str]]
) -> None:
    calls = delete_data_bucket([bucket_answer(state), NOT_FOUND])

    assert calls == [GET, *deletes, GET]


NOT_SAFE = (
    1,
    "",
    (
        "Error: rpc error: code = FailedPrecondition desc = Project project-arena has "
        "VPC pools: pool-1\ncaused by service error:\n"
        "  Service iam error ProjectDeletionNotSafe"
    ),
)


def pool(name: str, visibility: str = "PUBLIC") -> dict[str, object]:
    """A Nebius VPC pool ``pool-1`` as ``vpc pool list`` shows it."""
    return {
        "metadata": {"id": "pool-1", "name": name},
        "spec": {"visibility": visibility},
    }


def delete_project(
    answer: tuple[int, str, str], pools: list[dict[str, object]]
) -> str | None:
    """Delete project-arena with a Nebius CLI that answers the delete with *answer*.

    :param answer: The delete's exit code, stdout and stderr.
    :param pools: The pools ``vpc pool list`` shows in the project.
    :return: What :func:`delete_nebius_project` returns.
    """

    def run(argv: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        if argv[1:4] == ["vpc", "pool", "list"]:
            return subprocess.CompletedProcess(
                argv, 0, json.dumps({"items": pools}), ""
            )
        return subprocess.CompletedProcess(argv, *answer)

    return nebius_terraform.delete_nebius_project("project-arena", run=run)


@pytest.mark.usefixtures("nebius_cli")
def test_a_nebius_project_kept_by_its_default_public_pool_is_named() -> None:
    kept = delete_project(NOT_SAFE, [pool("default-public-pool-g9fja4lv")])

    assert kept == (
        "Nebius project project-arena could not be deleted because of "
        "default public IP pool default-public-pool-g9fja4lv (pool-1)"
    )


@pytest.mark.usefixtures("nebius_cli")
@pytest.mark.parametrize(
    ("answer", "pools"),
    [
        (NOT_SAFE, [pool("my-pool")]),
        (NOT_SAFE, [pool("default-public-pool-x", visibility="PRIVATE")]),
        (NOT_SAFE, []),
        (
            (1, "", "desc = Project p has VPC pools: pool-1; has networks: n-1"),
            [pool("default-public-pool-x")],
        ),
        ((1, "", "Error: code = PermissionDenied"), [pool("default-public-pool-x")]),
    ],
    ids=["own-pool", "private", "no-pool", "other-blocker", "other-error"],
)
def test_a_nebius_project_delete_fails_for_anything_else(
    answer: tuple[int, str, str], pools: list[dict[str, object]]
) -> None:
    with pytest.raises(click.ClickException, match="project delete"):
        delete_project(answer, pools)


@pytest.mark.usefixtures("nebius_cli")
def test_nebius_bucket_already_gone_is_left_alone() -> None:
    assert delete_data_bucket([NOT_FOUND]) == [GET]


@pytest.mark.usefixtures("nebius_cli")
@pytest.mark.parametrize(
    ("gets", "error"),
    [
        ([(1, "", "Error: profile 'default' not found")], "profile 'default'"),
        ([bucket_answer("ACTIVE"), bucket_answer("ACTIVE")], "still exists"),
        ([bucket_answer("ACTIVE", name="someone-elses")], "not 'acme-gpu"),
    ],
    ids=["other-error", "still-there", "other-name"],
)
def test_nebius_bucket_delete_fails_unless_nebius_says_it_is_gone(
    gets: list[tuple], error: str
) -> None:
    with pytest.raises(click.ClickException, match=error):
        delete_data_bucket(gets)


def test_the_byoc_pass_leaves_the_roles_its_data_sources_feed(tmp_path: Path) -> None:
    state = (
        "data.aws_caller_identity.current[0]",
        "data.aws_iam_policy_document.provisioner[0]",
        "aws_eks_cluster.arena",
        "aws_iam_role.provisioner[0]",
        "aws_iam_role_policy.provisioner[0]",
    )
    calls: list[list[str]] = []

    def terraform(argv: list[str], **_: object) -> subprocess.CompletedProcess:
        calls.append(argv[1:])
        return subprocess.CompletedProcess(argv, 0, stdout="\n".join(state), stderr="")

    TerraformRunner(run=terraform).destroy(
        tmp_path, exclude=aws_provider.caller_iam_resources(delete_storage=False)
    )

    assert calls[-1] == [
        "destroy",
        "-input=false",
        "-auto-approve",
        "-target=aws_eks_cluster.arena",
    ]


@pytest.mark.parametrize("delete_storage", [False, True])
def test_aws_destroy_deletes_the_state_iam_and_bucket_only_with_the_storage(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, delete_storage: bool
) -> None:
    deleted: list[str] = []
    monkeypatch.setattr(
        aws_provider, "delete_tfstate_user", lambda _spec: deleted.append("user")
    )
    monkeypatch.setattr(
        aws_provider,
        "delete_terraform_state_bucket",
        lambda _spec: deleted.append("bucket"),
    )

    get_provider("aws").finish_destroy(
        AWS,
        delete_compute_project=False,
        delete_storage_project=False,
        delete_storage=delete_storage,
        state_dir=tmp_path,
    )

    assert deleted == (["user", "bucket"] if delete_storage else [])


@pytest.mark.parametrize("delete_storage", [False, True])
def test_gcp_destroy_deletes_the_state_bucket_only_with_the_storage(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, delete_storage: bool
) -> None:
    deleted: list[str] = []
    monkeypatch.setattr(
        gcp_provider,
        "delete_terraform_state_bucket",
        lambda spec: deleted.append(spec.terraform_state.bucket),
    )

    get_provider("gcp").finish_destroy(
        ClusterSpec.from_dict(GCP_SPEC),
        delete_compute_project=False,
        delete_storage_project=False,
        delete_storage=delete_storage,
        state_dir=tmp_path,
    )

    assert bool(deleted) is delete_storage


@dataclass
class BootstrapRunner:
    """Terraform as far as the Nebius project bootstrap uses it."""

    present: tuple[str, ...] = ()
    extra_env: dict[str, str] = field(default_factory=dict)
    steps: list[object] = field(default_factory=list)

    def initialize(self, _work_dir: Path, _spec: ClusterSpec) -> None:
        self.steps.append("initialize")

    def initialize_without_backend(self, _work_dir: Path) -> None:
        self.steps.append("local state")

    def state_list(self, _work_dir: Path) -> tuple[str, ...]:
        return self.present

    def apply_targets(self, _work_dir: Path, targets: tuple[str, ...]) -> None:
        self.steps.append(("apply", targets))

    def terraform_output(self, _work_dir: Path, name: str) -> str:
        return {"project_id": "project-arena", "storage_project_id": STORAGE_PROJECT}[
            name
        ]


@pytest.fixture
def nebius_state(monkeypatch: pytest.MonkeyPatch) -> dict[str, str | None]:
    """A tenant where the storage project and its state bucket may exist."""
    tenant: dict[str, str | None] = {"storage_project": STORAGE_PROJECT}
    monkeypatch.delenv("AWS_ACCESS_KEY_ID", raising=False)
    monkeypatch.delenv("AWS_SECRET_ACCESS_KEY", raising=False)

    def found(spec: ClusterSpec) -> str | None:
        tenant["looked_up"] = spec.nebius_cloud().storage_project_id
        return tenant["storage_project"]

    def bucket_exists(spec: ClusterSpec) -> bool:
        return spec.nebius_cloud().storage_project_id == STORAGE_PROJECT

    def fetch(spec: ClusterSpec) -> nebius_terraform.TerraformStateCredentials:
        tenant["fetched_from"] = spec.nebius_cloud().storage_project_id
        return KEYS

    monkeypatch.setattr(nebius_provider, "find_storage_project_id", found)
    monkeypatch.setattr(nebius_provider, "terraform_state_bucket_exists", bucket_exists)

    def quotas(spec: ClusterSpec) -> None:
        tenant["quotas_checked"] = spec.name

    monkeypatch.setattr(nebius_provider, "fetch_terraform_state_credentials", fetch)
    monkeypatch.setattr(nebius_provider, "require_region_quotas", quotas)
    return tenant


def test_an_empty_folder_opens_the_state_an_earlier_run_made(
    nebius_state: dict[str, str | None], tmp_path: Path
) -> None:
    runner = BootstrapRunner(
        present=(
            "nebius_iam_v2_project.arena[0]",
            "nebius_iam_v2_project.storage[0]",
        )
    )
    state_dir = tmp_path / "terraform"

    spec, opened_remote = nebius_provider._bootstrap_nebius_projects(
        NEBIUS,
        cast("TerraformRunner", runner),
        tmp_path,
        state_dir,
        create_state_bucket=False,
        prompt=None,
    )

    assert opened_remote
    assert runner.steps == ["initialize"], "no projects are made again"
    assert nebius_state["fetched_from"] == STORAGE_PROJECT
    assert runner.extra_env == KEYS.environ()
    assert nebius_terraform.read_terraform_state_credentials(state_dir) == KEYS
    assert spec.nebius_cloud().storage_project_id == STORAGE_PROJECT


def test_a_first_create_makes_the_projects_in_local_state(
    nebius_state: dict[str, str | None], tmp_path: Path
) -> None:
    nebius_state["storage_project"] = None
    runner = BootstrapRunner()

    _spec, opened_remote = nebius_provider._bootstrap_nebius_projects(
        NEBIUS,
        cast("TerraformRunner", runner),
        tmp_path,
        tmp_path / "terraform",
        create_state_bucket=True,
        prompt=None,
    )

    assert not opened_remote
    assert runner.steps == [
        "local state",
        (
            "apply",
            ("nebius_iam_v2_project.arena", "nebius_iam_v2_project.storage"),
        ),
    ]
    assert "fetched_from" not in nebius_state
    assert nebius_state["quotas_checked"] == NEBIUS.name


def test_a_short_quota_stops_create_before_the_projects(
    nebius_state: dict[str, str | None],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    nebius_state["storage_project"] = None
    runner = BootstrapRunner()

    def short(_spec: ClusterSpec) -> None:
        msg = "mk8s.cluster.count in eu-west1: needs 1"
        raise click.ClickException(msg)

    monkeypatch.setattr(nebius_provider, "require_region_quotas", short)

    with pytest.raises(click.ClickException, match=r"mk8s\.cluster\.count"):
        nebius_provider._bootstrap_nebius_projects(
            NEBIUS,
            cast("TerraformRunner", runner),
            tmp_path,
            tmp_path / "terraform",
            create_state_bucket=True,
            prompt=None,
        )

    assert runner.steps == []


def test_a_resumed_create_does_not_check_quotas_again(
    nebius_state: dict[str, str | None], tmp_path: Path
) -> None:
    runner = BootstrapRunner(
        present=(
            "nebius_iam_v2_project.arena[0]",
            "nebius_iam_v2_project.storage[0]",
        )
    )

    nebius_provider._bootstrap_nebius_projects(
        NEBIUS,
        cast("TerraformRunner", runner),
        tmp_path,
        tmp_path / "terraform",
        create_state_bucket=True,
        prompt=None,
    )

    assert "quotas_checked" not in nebius_state


def test_destroy_never_makes_the_projects_it_cannot_find(
    nebius_state: dict[str, str | None], tmp_path: Path
) -> None:
    nebius_state["storage_project"] = None
    runner = BootstrapRunner()

    with pytest.raises(
        click.ClickException, match="never created or has already been destroyed"
    ):
        nebius_provider._bootstrap_nebius_projects(
            NEBIUS,
            cast("TerraformRunner", runner),
            tmp_path,
            tmp_path / "terraform",
            create_state_bucket=False,
            prompt=None,
        )

    assert runner.steps == []


def test_the_storage_project_is_found_by_its_name_in_the_tenant(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asked: list[tuple[str, str]] = []

    def find(
        _service: list[str], name: str, parent_id: str, run: object
    ) -> dict[str, object]:
        asked.append((name, parent_id))
        return {"metadata": {"id": STORAGE_PROJECT}}

    monkeypatch.setattr(nebius_terraform, "_find_named_resource", find)

    assert nebius_terraform.find_storage_project_id(NEBIUS) == STORAGE_PROJECT
    assert asked == [(f"{NEBIUS.name}-storage", "tenant-e00abc")]


def cli_answering(returncode: int, stderr: str = "") -> Callable[..., object]:
    """A cloud CLI that answers every call with *returncode* and *stderr*."""

    def run(args: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(args, returncode, "", stderr)

    return run


@pytest.mark.parametrize(
    ("returncode", "stderr", "exists"),
    [
        (0, "", True),
        (1, "error: bucket not found", False),
    ],
)
@pytest.mark.usefixtures("nebius_cli")
def test_each_cloud_says_whether_the_data_bucket_still_exists(
    monkeypatch: pytest.MonkeyPatch, returncode: int, stderr: str, exists: bool
) -> None:
    monkeypatch.setattr(aws_terraform, "resolve_aws_executable", lambda: "aws")
    monkeypatch.setattr(gcp_gcloud, "gcloud_executable", lambda: "gcloud")
    run = cli_answering(returncode, stderr)
    nebius = replace(
        NEBIUS, nebius=replace(NEBIUS.nebius_cloud(), storage_project_id="project-e00s")
    )

    assert (
        aws_terraform.bucket_exists(AWS, AWS.arena.storage.bucket, "data", run)
        is exists
    )
    assert gcp_gcloud.data_bucket_exists(GCP, run) is exists
    assert (
        nebius_terraform.bucket_exists(nebius, nebius.arena.storage.bucket, "data", run)
        is exists
    )


def test_a_cloud_that_cannot_say_whether_the_data_bucket_exists_stops_the_destroy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(aws_terraform, "resolve_aws_executable", lambda: "aws")
    run = cli_answering(255, "An error occurred (403) Forbidden")

    with pytest.raises(click.ClickException, match="Could not look up data bucket"):
        aws_terraform.bucket_exists(AWS, AWS.arena.storage.bucket, "data", run)


def test_a_nebius_data_bucket_is_gone_with_its_storage_project(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(nebius_provider, "find_storage_project_id", lambda _spec: None)

    assert not get_provider("nebius").data_bucket_exists(NEBIUS)


AWS_WITH_ACCOUNT = ClusterSpec.from_dict(
    {**AWS_SPEC, "aws": {**AWS_SPEC["aws"], "account_id": ACCOUNT}}
)


class RecordingAws:
    """The AWS CLI for a new account: no provisioner user yet, and only AWS's default GPU quotas."""

    def __init__(self, arn: str = f"arn:aws:iam::{ACCOUNT}:user/admin") -> None:
        self.arn = arn
        self.calls: list[list[str]] = []

    def __call__(self, argv: list[str], **_: object) -> subprocess.CompletedProcess:
        args = argv[1:]
        self.calls.append(args)
        options = dict(zip(args[2::2], args[3::2], strict=False))
        user = options.get("--user-name")
        replies = {
            ("sts", "get-caller-identity"): {
                "Account": ACCOUNT,
                "Arn": self.arn,
            },
            ("iam", "create-user"): {"User": {"Arn": PROVISIONER_ARN}},
            ("iam", "list-access-keys"): {
                "AccessKeyMetadata": []
                if user == "byoc-provisioner"
                else [{"AccessKeyId": "AKIA1"}]
            },
            ("iam", "create-access-key"): {
                "AccessKey": {"AccessKeyId": "AKIA2", "SecretAccessKey": "secret"}
            },
            ("service-quotas", "list-service-quotas"): {"Quotas": []},
            ("service-quotas", "get-aws-default-service-quota"): {
                "Quota": {"Value": 0.0}
            },
        }
        command = tuple(args[:2])
        if command == ("iam", "get-user") and user == "byoc-provisioner":
            return subprocess.CompletedProcess(argv, 254, "", "NoSuchEntity")
        if command == ("configure", "get"):
            return subprocess.CompletedProcess(argv, 1, "", "")
        return subprocess.CompletedProcess(
            argv, 0, json.dumps(replies.get(command, {})), ""
        )


def resource_of(args: list[str]) -> str:
    """The resource a recorded call acts on, when it names an IAM user."""
    options = dict(zip(args[2::2], args[3::2], strict=False))
    if args[0] == "iam" and "--user-name" in options:
        return f"arn:aws:iam::{ACCOUNT}:user/{options['--user-name']}"
    return "*"


def test_eks_apply_checks_the_callers_role_first(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(aws_access, "resolve_aws_executable", lambda: "aws")

    def run(argv: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        command = argv[1:3]
        if command == ["sts", "get-caller-identity"]:
            arn = f"arn:aws:sts::{ACCOUNT}:assumed-role/scoped/session"
            return subprocess.CompletedProcess(argv, 0, json.dumps({"Arn": arn}), "")
        assert command == ["iam", "get-role"]
        return subprocess.CompletedProcess(argv, 254, "", "AccessDenied")

    with pytest.raises(click.ClickException, match="Allow iam:GetRole"):
        aws_provider.AwsProvider().install_cni(
            InstallCni(AWS_WITH_ACCOUNT, tmp_path, TerraformRunner(run=run))
        )


def test_the_install_policy_covers_bootstrap_quota_and_state_cleanup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(aws_terraform, "resolve_aws_executable", lambda: "aws")
    monkeypatch.setenv("AWS_PROFILE", "admin")
    for name in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    aws = RecordingAws()

    # Quota lookup and explicit bootstrap
    require_caller_account(ACCOUNT, run=aws)
    regions_with_gpu_quota(["eu-west-2"], run=aws)
    bootstrap_provisioner(ACCOUNT, "eu-west-2", run=aws)
    # Cluster-specific cleanup
    terraform_state_bucket_exists(AWS_WITH_ACCOUNT, run=aws)
    bucket_exists(
        AWS_WITH_ACCOUNT, AWS_WITH_ACCOUNT.arena.storage.bucket, "data", run=aws
    )
    delete_access_keys(f"{AWS_WITH_ACCOUNT.name}-storage", run=aws)
    delete_tfstate_user(AWS_WITH_ACCOUNT, run=aws)
    delete_terraform_state_bucket(AWS_WITH_ACCOUNT, run=aws)

    denied = [
        f"aws {' '.join(args[:2])} on {resource_of(args)} needs {action}"
        for args in aws.calls
        for action in iam_actions(args[0], args[1])
        if not allows(caller_policy(), action, resource_of(args))
    ]
    assert ("service-quotas", "get-aws-default-service-quota") in {
        (args[0], args[1]) for args in aws.calls
    }
    assert not denied, "\n".join(denied)


@pytest.mark.parametrize("has_account", [True, False])
def test_cluster_lifecycle_uses_the_selected_account_without_shared_bootstrap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, has_account: bool
) -> None:
    log = tmp_path / "aws-calls"
    executable = tmp_path / "aws"
    executable.write_text(
        "#!/usr/bin/env python3\n"
        "import json, sys\n"
        f"with open({str(log)!r}, 'a') as stream:\n"
        "    print(json.dumps(sys.argv[1:]), file=stream)\n"
        "if sys.argv[1:3] == ['sts', 'get-caller-identity']:\n"
        f"    print(json.dumps({{'Account': {ACCOUNT!r}, 'Arn': 'arn:aws:iam::{ACCOUNT}:role/cluster'}}))\n"
        "elif sys.argv[1:3] == ['s3api', 'head-bucket']:\n"
        "    print('404 Not Found', file=sys.stderr)\n"
        "    sys.exit(254)\n"
        "else:\n"
        "    sys.exit(255)\n"
    )
    executable.chmod(0o700)
    monkeypatch.setattr(aws_provider, "resolve_aws_executable", lambda: str(executable))
    monkeypatch.setattr(
        aws_terraform, "resolve_aws_executable", lambda: str(executable)
    )
    monkeypatch.setenv("AWS_PROFILE", "scoped-cluster")
    for name in (
        "AWS_DEFAULT_PROFILE",
        "AWS_ACCESS_KEY_ID",
        "AWS_SECRET_ACCESS_KEY",
        "AWS_SESSION_TOKEN",
    ):
        monkeypatch.delenv(name, raising=False)
    spec = AWS_WITH_ACCOUNT if has_account else ClusterSpec.from_dict(AWS_SPEC)

    class Runner:
        def prepare(self, spec, module_name, state_dir):
            assert spec.aws_cloud().account_id == ACCOUNT
            assert module_name == "aws"
            return state_dir

    provider = aws_provider.AwsProvider()
    prepared, _ = provider.prepare(spec, Runner(), tmp_path, require_state_bucket=False)
    assert prepared.aws_cloud().account_id == ACCOUNT
    assert provider.open_state(spec, Runner(), tmp_path) is None
    assert provider.remote_state_available(spec) is False
    calls = [json.loads(line) for line in log.read_text().splitlines()]
    assert [call[:2] for call in calls] == [
        ["sts", "get-caller-identity"],
        ["sts", "get-caller-identity"],
        ["s3api", "head-bucket"],
        ["sts", "get-caller-identity"],
        ["s3api", "head-bucket"],
    ]
    assert all(
        call[-2:] == ["--expected-bucket-owner", ACCOUNT]
        for call in calls
        if call[0] == "s3api"
    )


def test_explicit_bootstrap_declines_the_wrong_account(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(aws_terraform, "resolve_aws_executable", lambda: "aws")
    for name in (
        "AWS_DEFAULT_PROFILE",
        "AWS_ACCESS_KEY_ID",
        "AWS_SECRET_ACCESS_KEY",
        "AWS_SESSION_TOKEN",
    ):
        monkeypatch.delenv(name, raising=False)
    aws = RecordingAws()
    with pytest.raises(
        click.ClickException, match="current AWS credentials are for account"
    ):
        bootstrap_provisioner("123456789013", "eu-west-2", run=aws)
    assert [call[:2] for call in aws.calls] == [["sts", "get-caller-identity"]]


@pytest.mark.parametrize(
    ("arn", "error"),
    [
        (PROVISIONER_ARN, "cannot delete cluster IAM roles"),
        ("", "did not return an IAM user or role ARN"),
    ],
)
def test_aws_teardown_refuses_unsuitable_identity_before_state_lookup(
    monkeypatch: pytest.MonkeyPatch, arn: str, error: str
) -> None:
    monkeypatch.setattr(aws_terraform, "resolve_aws_executable", lambda: "aws")
    for name in (
        "AWS_DEFAULT_PROFILE",
        "AWS_ACCESS_KEY_ID",
        "AWS_SECRET_ACCESS_KEY",
        "AWS_SESSION_TOKEN",
    ):
        monkeypatch.delenv(name, raising=False)
    aws = RecordingAws(arn)
    monkeypatch.setattr(
        aws_provider,
        "require_caller_account",
        lambda account, cluster_teardown: require_caller_account(
            account, run=aws, cluster_teardown=cluster_teardown
        ),
    )
    with pytest.raises(click.ClickException, match=error):
        aws_provider.AwsProvider().remote_state_available(AWS_WITH_ACCOUNT)
    assert [call[:2] for call in aws.calls] == [["sts", "get-caller-identity"]]


def test_profile_with_static_aws_credentials_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AWS_PROFILE", "scoped-cluster")
    monkeypatch.delenv("AWS_DEFAULT_PROFILE", raising=False)
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "static-access-key")
    aws = RecordingAws()
    with pytest.raises(
        click.ClickException, match="Use either an AWS profile or AWS environment"
    ):
        require_caller_account(ACCOUNT, run=aws)
    assert not aws.calls


@pytest.mark.parametrize(
    ("status", "can_delete", "delete_gateway"),
    [
        ("MISSING", False, True),
        ("FAILED", False, True),
        ("ACTIVE", False, False),
        ("ACTIVE", True, False),
        ("UPDATING", True, True),
    ],
)
def test_cleanup_preflight_requires_existing_eks_access(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    status: str,
    can_delete: bool,
    delete_gateway: bool,
) -> None:
    aws = tmp_path / "aws"
    aws.write_text(
        "#!/bin/sh\n"
        'test "$1 $2" = "eks describe-cluster" || exit 2\n'
        + (
            f"echo {status}\n"
            if status != "MISSING"
            else "echo ResourceNotFoundException >&2\nexit 254\n"
        )
    )
    aws.chmod(0o700)
    monkeypatch.setattr(aws_access, "resolve_aws_executable", lambda: str(aws))
    calls = tmp_path / "kubectl-calls"
    kubectl = tmp_path / "kubectl"
    kubectl.write_text(
        "#!/bin/sh\n"
        'test -f "$KUBECONFIG" || exit 2\n'
        f'echo "$*" >> "{calls}"\n'
        + ("echo yes\n" if can_delete else "echo no\nexit 1\n")
    )
    kubectl.chmod(0o700)
    monkeypatch.setenv("PATH", str(tmp_path), prepend=":")
    writes = []

    def write_kubeconfig(_name: str, _region: str, path: Path) -> None:
        path.touch()
        writes.append(path)

    monkeypatch.setattr(aws_access, "write_eks_kubeconfig", write_kubeconfig)
    active = status in ("ACTIVE", "UPDATING")
    if active and not can_delete:
        with pytest.raises(click.ClickException, match="cannot delete services"):
            aws_access.require_cluster_cleanup_access(
                "fixture-eks", "us-east-2", delete_gateway=delete_gateway
            )
    else:
        aws_access.require_cluster_cleanup_access(
            "fixture-eks", "us-east-2", delete_gateway=delete_gateway
        )

    if active:
        resources = ["services"]
        if delete_gateway:
            resources.append("gateways.gateway.networking.k8s.io")
        assert calls.read_text().splitlines() == [
            f"auth can-i delete {resource} --namespace arena --request-timeout=15s"
            for resource in resources
        ]
    assert bool(writes) is active
    assert all(not path.exists() for path in writes)


def test_eks_access_uses_the_iam_role_and_preserves_its_path(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    role = f"arn:aws:iam::{ACCOUNT}:role/sandbox/path/scoped-cluster"
    session = f"arn:aws:sts::{ACCOUNT}:assumed-role/scoped-cluster/session"
    principals = []
    monkeypatch.setattr(aws_access, "resolve_aws_executable", lambda: "aws")
    monkeypatch.setattr(aws_access.time, "sleep", lambda _seconds: None)

    def run(argv: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        if argv[0] == "kubectl":
            return subprocess.CompletedProcess(argv, 0, "yes", "")
        if argv[1:3] == ["sts", "get-caller-identity"]:
            return subprocess.CompletedProcess(
                argv, 0, json.dumps({"Arn": session}), ""
            )
        if argv[1:3] == ["iam", "get-role"]:
            return subprocess.CompletedProcess(argv, 0, role, "")
        principals.append(argv[argv.index("--principal-arn") + 1])
        return subprocess.CompletedProcess(argv, 0, "{}", "")

    aws_access.ensure_caller_cluster_admin(
        "fixture-eks", "us-east-2", tmp_path / "kubeconfig", run
    )
    assert principals == [role, role]


@pytest.mark.parametrize("remote", [False, True])
def test_azure_local_only_destroy_never_migrates_into_remote_state(
    subscription: AzureWorld, tmp_path: Path, remote: bool
) -> None:
    az = subscription
    local = tmp_path / "terraform.tfstate"
    local.write_text(
        json.dumps(
            {
                "resources": [
                    {
                        "mode": "managed",
                        "type": "azurerm_kubernetes_cluster",
                        "name": "arena",
                        "instances": [{"attributes": {"id": AKS}}],
                    }
                ]
            }
        )
    )
    if remote:
        with pytest.raises(click.ClickException, match=r"(?i)local"):
            ClusterProvisioner().destroy(
                azure_spec(), tmp_path, before_teardown=lambda: None
            )
        assert not az.tf
    else:
        az.blobs.clear()
        assert (
            ClusterProvisioner()
            .destroy(azure_spec(), tmp_path, before_teardown=lambda: None)
            .found_state
        )
        assert "-backend=false" in az.tf[0]
        assert az.addresses == list(KEPT)
    assert not az.writes


def test_azure_state_probe_and_kubeconfig_read_dont_grant_access(
    subscription: AzureWorld, tmp_path: Path
) -> None:
    runner = ClusterProvisioner()
    parsed = azure_spec()
    subscription.addresses.remove(AKS_ADDRESS)
    assert not runner.cluster_exists(parsed, tmp_path)
    subscription.addresses.append(AKS_ADDRESS)
    assert runner.cluster_exists(parsed, tmp_path)
    config = runner.write_kubeconfig(parsed, tmp_path, tmp_path)
    assert config.read_text() == "converted"
    assert not subscription.writes


@pytest.mark.parametrize("failure", ["plan", "apply"])
def test_azure_retry_after_lock_or_partial_apply_uses_saved_state(
    subscription: AzureWorld, tmp_path: Path, failure: str
) -> None:
    az = subscription
    az.tf_error = failure
    state = tmp_path / "terraform"
    az.grants.append((USER, ADMIN, AKS))
    if failure == "apply":
        az.blobs.clear()
    with pytest.raises(
        TerraformApplyError if failure == "apply" else click.ClickException,
        match=failure,
    ):
        ClusterProvisioner().provision(
            azure_spec(), state, tmp_path, create_state_bucket=True
        )
    pin = read_module_pin(state)
    assert pin
    assert az.blobs
    assert all(cmd[0] not in ("destroy", "force-unlock") for cmd in az.tf)
    assert not az.config
    az.tf_error = ""
    result = ClusterProvisioner().provision(
        azure_spec(), state, tmp_path, create_state_bucket=True
    )
    assert result.kubeconfig_path.read_text() == "converted"
    assert read_module_pin(state) == pin
    assert [op for op, _ in az.writes] == ["role assignment create"]
    assert STATE in az.groups


@pytest.mark.parametrize("leftover", ["NatGateways", "Addresses"])
def test_missing_state_refuses_tagged_aws_job_egress(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, leftover: str
) -> None:
    def aws(args: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        assert args[1] in ("describe-nat-gateways", "describe-addresses")
        assert "Name=tag:arena:managed-by,Values=arena-byoc-provisioner" in args
        assert any("byoc-c0a1b" in arg for arg in args)
        resources = {"NatGateways": [], "Addresses": [], leftover: [{"id": "left"}]}
        return subprocess.CompletedProcess(args, 0, json.dumps(resources), "")

    monkeypatch.setattr(aws_terraform, "run_aws", aws)
    monkeypatch.setattr(aws_provider, "job_machines", lambda *_: [])
    monkeypatch.setattr(get_provider("aws"), "remote_state_available", lambda _: False)
    with pytest.raises(click.ClickException, match="eu-west-2"):
        ClusterProvisioner().destroy(AWS, tmp_path, before_teardown=lambda: None)


def test_missing_state_refuses_gcp_cloud_nat(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def google(args: list[str], run: object) -> subprocess.CompletedProcess[str]:
        assert args[:3] == ["compute", "routers", "list"]
        assert "--filter=network ~ /arena-0a1b2c3d-vpc$" in args
        routers = [
            {
                "name": name,
                "region": "regions/us-central1",
                "nats": [{"name": "job-nat"}],
            }
            for name in ("job-router", "job-router-2")
        ]
        return subprocess.CompletedProcess(args, 0, json.dumps(routers), "")

    monkeypatch.setattr(gcp_gcloud, "run_gcloud", google)
    monkeypatch.setattr(gcp_provider, "job_machines", lambda _: [])
    monkeypatch.setattr(get_provider("gcp"), "remote_state_available", lambda _: False)
    with pytest.raises(click.ClickException, match=r"charges in us-central1\."):
        ClusterProvisioner().destroy(GCP, tmp_path, before_teardown=lambda: None)


def test_missing_state_refuses_nebius_job_disks(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def nebius(args: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        if args[:4] == ["iam", "v2", "project", "list"]:
            item = {
                "metadata": {"id": "project-job", "name": "byoc-c3d4-eu-north1"},
                "spec": {"region": "eu-north1"},
            }
        else:
            assert args[:5] == ["compute", "disk", "list", "--parent-id", "project-job"]
            item = {"metadata": {"id": "disk-job", "name": "byoc-job-1"}}
        return subprocess.CompletedProcess(args, 0, json.dumps({"items": [item]}), "")

    monkeypatch.setattr(nebius_terraform, "_run_nebius", nebius)
    monkeypatch.setattr(nebius_provider, "job_instances", lambda _: [])
    monkeypatch.setattr(
        get_provider("nebius"), "remote_state_available", lambda _: False
    )
    with pytest.raises(click.ClickException, match="project-job"):
        ClusterProvisioner().destroy(NEBIUS, tmp_path, before_teardown=lambda: None)


def test_aws_destroy_prints_region_count_and_each_region_while_checking_job_vms(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    raw = copy.deepcopy(AWS_SPEC)
    raw["aws"]["regions"] = ["eu-west-2", "us-east-1", "ap-south-1"]
    spec = ClusterSpec.from_dict(raw)
    monkeypatch.setattr(aws_provider, "job_machines", lambda *_: [])

    get_provider("aws").refuse_while_job_vms(spec)

    out = capsys.readouterr().out
    assert "\r" not in out
    assert "3 regions" in out
    assert "[1/3] eu-west-2" in out
    assert "[2/3] us-east-1" in out
    assert "[3/3] ap-south-1" in out


def test_aws_destroy_prints_region_progress_while_cleaning_job_leftovers_and_missing_state(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    raw = copy.deepcopy(AWS_SPEC)
    raw["aws"]["regions"] = ["eu-west-2", "us-east-1"]
    spec = ClusterSpec.from_dict(raw)
    monkeypatch.setattr(aws_provider, "job_machines", lambda *_: [])
    monkeypatch.setattr(aws_provider, "delete_job_leftovers", lambda *_: None)
    monkeypatch.setattr(aws_provider, "has_job_egress", lambda *_: False)

    class EmptyRunner:
        def state_list(self, _work_dir: Path) -> tuple[str, ...]:
            return ()

    get_provider("aws").before_destroy(
        BeforeDestroy(spec, tmp_path, cast("TerraformRunner", EmptyRunner()))
    )
    before_out = capsys.readouterr().out
    assert "\r" not in before_out
    assert "2 regions" in before_out
    assert "eu-west-2" in before_out
    assert "us-east-1" in before_out

    get_provider("aws").check_missing_state(spec)
    missing_out = capsys.readouterr().out
    assert "\r" not in missing_out
    assert "2 regions" in missing_out
    assert "[1/2] eu-west-2" in missing_out
    assert "[2/2] us-east-1" in missing_out


def test_gcp_destroy_prints_region_progress_while_deleting_job_routers(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    routers = [
        {"name": "home-router", "region": "regions/us-central1"},
        {"name": "job-r1", "region": "regions/europe-west1"},
        {"name": "job-r2", "region": "regions/asia-east1"},
    ]

    def google(args: list[str], run: object) -> subprocess.CompletedProcess[str]:
        if args[:3] == ["compute", "routers", "list"]:
            return subprocess.CompletedProcess(args, 0, json.dumps(routers), "")
        return subprocess.CompletedProcess(args, 0, "", "")

    monkeypatch.setattr(gcp_gcloud, "run_gcloud", google)

    gcp_gcloud.delete_job_routers(GCP, "arena-vpc", keep="home-router")

    out = capsys.readouterr().out
    assert "\r" not in out
    assert "2 regions" in out
    assert "[1/2] europe-west1" in out
    assert "[2/2] asia-east1" in out


def test_nebius_destroy_prints_region_project_progress_while_checking_job_vms(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    projects = [
        {
            "metadata": {"id": "project-r1", "name": "byoc-c3d4-eu-north1"},
            "spec": {"region": "eu-north1"},
        },
        {
            "metadata": {"id": "project-r2", "name": "byoc-c3d4-eu-west1"},
            "spec": {"region": "eu-west1"},
        },
    ]

    def nebius(args: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        items = projects if args[:4] == ["iam", "v2", "project", "list"] else []
        return subprocess.CompletedProcess(args, 0, json.dumps({"items": items}), "")

    monkeypatch.setattr(nebius_terraform, "_run_nebius", nebius)

    get_provider("nebius").refuse_while_job_vms(NEBIUS)

    out = capsys.readouterr().out
    assert "\r" not in out
    assert "2 region projects" in out
    assert "[1/2] project-r1" in out
    assert "[2/2] project-r2" in out


def test_azure_destroy_prints_region_progress_while_cleaning_job_egress(
    subscription: AzureWorld,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    subscription.pair()

    get_provider("azure").before_destroy(
        BeforeDestroy(azure_spec("westus2"), tmp_path, TerraformRunner())
    )

    out = capsys.readouterr().out
    assert "\r" not in out
    assert "1 region" in out
    assert "[1/1] westus2" in out


@pytest.mark.parametrize("mode", ["exclude", "only", "all"])
def test_staged_terraform_destroy_explains_targeting_before_and_after_success(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], mode: str
) -> None:
    seen_before_destroy: list[str] = []

    def terraform(argv: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        if argv[1:3] == ["state", "list"]:
            return subprocess.CompletedProcess(
                argv, 0, stdout="aws_eks_cluster.arena\naws_iam_role.node\n", stderr=""
            )
        seen_before_destroy.append(capsys.readouterr().out)
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

    runner = TerraformRunner(run=terraform)
    if mode == "exclude":
        runner.destroy(tmp_path, exclude=("aws_iam_role.node",))
    elif mode == "only":
        runner.destroy(tmp_path, only=("aws_iam_role.node",))
    else:
        runner.destroy(tmp_path)

    assert len(seen_before_destroy) == 1
    after = capsys.readouterr().out.splitlines()
    if mode == "all":
        assert "Deleting in stages." not in seen_before_destroy[0]
        assert not after
    else:
        assert "Deleting in stages." in seen_before_destroy[0]
        assert "resource targeting is in effect" in seen_before_destroy[0].lower()
        assert after == [
            "The two targeting warnings above are expected. No action needed."
        ]


def test_failed_targeted_destroy_does_not_reassure_the_user(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def terraform(argv: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        if argv[1:3] == ["state", "list"]:
            return subprocess.CompletedProcess(argv, 0, stdout="aws_iam_role.node\n")
        capsys.readouterr()
        return subprocess.CompletedProcess(argv, 1, stderr="destroy failed")

    with pytest.raises(click.ClickException, match="destroy"):
        TerraformRunner(run=terraform).destroy(tmp_path, only=("aws_iam_role.node",))

    assert not capsys.readouterr().out


def test_injected_terraform_executor_receives_every_state_changing_call(
    tmp_path: Path,
) -> None:
    (tmp_path / "main.tf").write_text(
        'resource "aws_eks_cluster" "arena" {}\n', encoding="utf-8"
    )
    calls: list[list[str]] = []

    def fake(argv: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        calls.append(argv[1:])
        if argv[1:3] == ["state", "list"]:
            return subprocess.CompletedProcess(
                argv, 0, stdout="aws_iam_role.node\n", stderr=""
            )
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

    runner = TerraformRunner(terraform="/nonexistent/terraform", run=fake)
    runner.apply(tmp_path)
    runner.apply_targets(tmp_path, ("aws_eks_cluster.arena",))
    runner.destroy(tmp_path)
    runner.destroy(tmp_path, only=("aws_iam_role.node",))
    runner.adopt_resources(tmp_path, {"aws_eks_cluster.arena": "arena"})
    runner.state_rm(tmp_path, "aws_iam_role.node")

    verbs = [call[0] for call in calls if call[:2] != ["state", "list"]]
    assert verbs == ["apply", "apply", "destroy", "destroy", "import", "state"]


def write_fake_terraform(tmp_path: Path, body: str) -> Path:
    """Write an executable fake ``terraform`` script in *tmp_path*."""
    script = tmp_path / "terraform"
    script.write_text(f"#!{sys.executable}\n{body}", encoding="utf-8")
    script.chmod(0o700)
    return script


def run_sigint_driver(fake_tf: Path, work_dir: Path, operation: str) -> str:
    """Python snippet invoking a state-changing Terraform call and reporting interrupt + handler state."""
    invoke = (
        f"runner.apply(Path({str(work_dir)!r}))"
        if operation == "apply"
        else f"runner.destroy(Path({str(work_dir)!r}), only=('aws_iam_role.node',))"
    )
    return (
        "import signal\n"
        "from pathlib import Path\n"
        "from agilerl.byoc.provisioning.terraform import TerraformRunner\n"
        "def sentinel(_s, _f):\n"
        "    raise KeyboardInterrupt\n"
        "signal.signal(signal.SIGINT, sentinel)\n"
        f"runner = TerraformRunner(terraform={str(fake_tf)!r})\n"
        "try:\n"
        f"    {invoke}\n"
        "    print('RESULT:OK', flush=True)\n"
        "except KeyboardInterrupt:\n"
        "    print('RESULT:KeyboardInterrupt', flush=True)\n"
        "except Exception as exc:\n"
        "    print(f'RESULT:{type(exc).__name__}', flush=True)\n"
        "print(f'HANDLER_RESTORED:{signal.getsignal(signal.SIGINT) is sentinel}', flush=True)\n"
    )


@pytest.mark.parametrize("operation", ["apply", "destroy"])
def test_state_changing_terraform_waits_for_clean_exit_on_single_sigint(
    tmp_path: Path, operation: str
) -> None:
    marker = tmp_path / "clean-exit"
    fake_tf = write_fake_terraform(
        tmp_path,
        f"""
import signal, sys, time
from pathlib import Path

if sys.argv[1:3] == ["state", "list"]:
    print("aws_iam_role.node")
    sys.exit(0)

def handle(_signum, _frame):
    print("tf-trapped-sigint", flush=True)
    time.sleep(0.3)
    Path({str(marker)!r}).write_text("clean\\n", encoding="utf-8")
    print("tf-clean-exit", flush=True)
    sys.exit(0)

signal.signal(signal.SIGINT, handle)
print("tf-ready", flush=True)
# Python runs a handler between calls, so one long sleep could miss a signal.
for _ in range(200):
    time.sleep(0.05)
""",
    )
    driver = run_sigint_driver(fake_tf, tmp_path, operation)
    with subprocess.Popen(
        [sys.executable, "-c", driver],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    ) as proc:
        assert proc.stdout is not None
        out_lines: list[str] = []
        for line in proc.stdout:
            out_lines.append(line)
            if "tf-ready" in line:
                os.killpg(proc.pid, signal.SIGINT)
                break
        rest_out, err = proc.communicate(timeout=30)
        out = "".join(out_lines) + rest_out

    assert proc.returncode == 0, err
    assert marker.read_text(encoding="utf-8") == "clean\n"
    assert "tf-trapped-sigint" in out
    assert "tf-clean-exit" in out
    assert "RESULT:KeyboardInterrupt" in out
    assert "HANDLER_RESTORED:True" in out
    assert err.count("waiting for Terraform to stop") == 1


def test_state_changing_terraform_passes_two_rapid_sigints_to_child(
    tmp_path: Path,
) -> None:
    fake_tf = write_fake_terraform(
        tmp_path,
        """
import signal, sys, time

if sys.argv[1:3] == ["state", "list"]:
    print("aws_iam_role.node")
    sys.exit(0)

hits = 0

def handle(_signum, _frame):
    global hits
    hits += 1
    print(f"tf-sigint-{hits}", flush=True)
    if hits >= 2:
        sys.exit(1)

signal.signal(signal.SIGINT, handle)
print("tf-ready", flush=True)
# Python runs a handler between calls, so one long sleep could miss a signal.
for _ in range(200):
    time.sleep(0.05)
""",
    )
    driver = run_sigint_driver(fake_tf, tmp_path, "destroy")
    with subprocess.Popen(
        [sys.executable, "-c", driver],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    ) as proc:
        assert proc.stdout is not None
        out_lines: list[str] = []
        for line in proc.stdout:
            out_lines.append(line)
            if "tf-ready" in line:
                os.killpg(proc.pid, signal.SIGINT)
                time.sleep(0.06)
                os.killpg(proc.pid, signal.SIGINT)
                break
        rest_out, err = proc.communicate(timeout=30)
        out = "".join(out_lines) + rest_out

    assert proc.returncode == 0, err
    assert "tf-sigint-1" in out
    assert "tf-sigint-2" in out
    assert "RESULT:KeyboardInterrupt" in out
    assert "HANDLER_RESTORED:True" in out
    assert err.count("waiting for Terraform to stop") == 1


def test_state_changing_terraform_waits_when_sigint_sent_only_to_parent(
    tmp_path: Path,
) -> None:
    marker = tmp_path / "finished"
    fake_tf = write_fake_terraform(
        tmp_path,
        f"""
import signal, sys, time
from pathlib import Path

if sys.argv[1:3] == ["state", "list"]:
    print("aws_iam_role.node")
    sys.exit(0)

signal.signal(signal.SIGINT, lambda _s, _f: print("tf-got-sigint", flush=True))
print("tf-ready", flush=True)
time.sleep(0.25)
Path({str(marker)!r}).write_text("finished\\n", encoding="utf-8")
print("tf-finished", flush=True)
""",
    )
    driver = run_sigint_driver(fake_tf, tmp_path, "destroy")
    with subprocess.Popen(
        [sys.executable, "-c", driver],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    ) as proc:
        assert proc.stdout is not None
        out_lines: list[str] = []
        for line in proc.stdout:
            out_lines.append(line)
            if "tf-ready" in line:
                os.kill(proc.pid, signal.SIGINT)
                break
        rest_out, err = proc.communicate(timeout=30)
        out = "".join(out_lines) + rest_out

    assert proc.returncode == 0, err
    assert marker.read_text(encoding="utf-8") == "finished\n"
    assert "tf-got-sigint" not in out
    assert "tf-finished" in out
    assert "RESULT:KeyboardInterrupt" in out
    assert "HANDLER_RESTORED:True" in out


def test_state_changing_terraform_raises_keyboard_interrupt_when_failing_while_stopping(
    tmp_path: Path,
) -> None:
    fake_tf = write_fake_terraform(
        tmp_path,
        """
import signal, sys, time

if sys.argv[1:3] == ["state", "list"]:
    print("aws_iam_role.node")
    sys.exit(0)

def handle(_signum, _frame):
    print("tf-save-error", file=sys.stderr, flush=True)
    sys.exit(7)

signal.signal(signal.SIGINT, handle)
print("tf-ready", flush=True)
# Python runs a handler between calls, so one long sleep could miss a signal.
for _ in range(200):
    time.sleep(0.05)
""",
    )
    driver = run_sigint_driver(fake_tf, tmp_path, "destroy")
    with subprocess.Popen(
        [sys.executable, "-c", driver],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    ) as proc:
        assert proc.stdout is not None
        out_lines: list[str] = []
        for line in proc.stdout:
            out_lines.append(line)
            if "tf-ready" in line:
                os.killpg(proc.pid, signal.SIGINT)
                break
        rest_out, err = proc.communicate(timeout=30)
        out = "".join(out_lines) + rest_out

    assert proc.returncode == 0, err
    assert "tf-save-error" in err
    assert "RESULT:KeyboardInterrupt" in out
    assert "HANDLER_RESTORED:True" in out
