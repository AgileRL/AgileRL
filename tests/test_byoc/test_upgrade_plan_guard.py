# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""A module upgrade ``create`` chooses stops before a plan that deletes or replaces anything.

Terraform's saved plan, read with ``terraform show -json``, decides. When it
stops, the cluster keeps the module release it was pinned to. The one exception
is what takes a Nebius cluster's nodes off tenant admin, which goes only once
the nodes and the provisioner have their own access.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import cast

import click
import pytest
from click.testing import Result

from agilerl.byoc.provisioning import provisioner as provisioner_module
from agilerl.byoc.provisioning.module_catalog import (
    ModulePin,
    read_module_pin,
    write_module_pin,
)
from agilerl.byoc.provisioning.providers.aws.provider import AwsProvider
from agilerl.byoc.provisioning.providers.base import AdoptResources, InstallCni
from agilerl.byoc.provisioning.providers.gcp.provider import GcpProvider
from agilerl.byoc.provisioning.provisioner import ClusterProvisioner
from agilerl.byoc.provisioning.spec import ClusterSpec
from agilerl.byoc.provisioning.terraform import ClusterOutputs, TerraformRunner

from .azure_world import CLUSTER as AKS_ADDRESS
from .azure_world import KEPT, AzureWorld
from .nebius_world import (
    ADDED,
    DESTROYED,
    EDGE_NODES,
    SYSTEM_NODES,
    Kubernetes,
    World,
)
from .test_azure_lifecycle import spec as azure_spec
from .test_provisioned_cluster_spec import AWS_SPEC, GCP_SPEC

AWS = ClusterSpec.from_dict(AWS_SPEC)
GCP = ClusterSpec.from_dict(GCP_SPEC)
OLD = ModulePin("arena-cluster-aws", "1.2.0", "sha256:old", "aws.v1", ("main.tf",))
NEW = ModulePin(
    "arena-cluster-aws",
    "1.4.0",
    "sha256:new",
    "aws.v1",
    ("main.tf", "edge.tf"),
    previous_version="1.2.0",
)


def change(address: str, *actions: str) -> dict[str, object]:
    """One entry of a plan's ``resource_changes``."""
    return {"address": address, "change": {"actions": list(actions)}}


DELETE = change("nebius_vpc_v1_subnet.jobs", "delete")
REPLACE = change("nebius_mk8s_v1_node_group.cpu", "delete", "create")
REPLACE_FIRST_CREATE = change("nebius_mk8s_v1_node_group.gpu", "create", "delete")
CREATE = change("nebius_mk8s_v1_node_group.edge", "create")
UPDATE = change("nebius_mk8s_v1_cluster.this", "update")
NO_OP = change("nebius_vpc_v1_network.this", "no-op")


def shown_plan(plan: dict[str, object], calls: list[list[str]]) -> object:
    """Terraform that prints *plan* for ``show -json``."""

    def run(argv: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        calls.append(argv)
        return subprocess.CompletedProcess(argv, 0, stdout=json.dumps(plan), stderr="")

    return run


@pytest.mark.parametrize(
    ("plan", "deletions"),
    [
        ({"resource_changes": [DELETE]}, {DELETE["address"]: "deleted"}),
        ({"resource_changes": [REPLACE]}, {REPLACE["address"]: "replaced"}),
        (
            {"resource_changes": [REPLACE_FIRST_CREATE]},
            {REPLACE_FIRST_CREATE["address"]: "replaced"},
        ),
        ({"resource_changes": [CREATE, UPDATE, NO_OP]}, {}),
        ({"format_version": "1.2"}, {}),
    ],
    ids=["delete", "replace", "create-before-destroy", "create-only", "no-changes"],
)
def test_the_plan_names_what_it_deletes_or_replaces(
    tmp_path: Path, plan: dict[str, object], deletions: dict[str, str]
) -> None:
    calls: list[list[str]] = []

    found = TerraformRunner(run=shown_plan(plan, calls)).planned_deletions(tmp_path)

    assert found == deletions
    assert calls == [["terraform", "show", "-json", "arena.tfplan"]]


# The cluster is in state; the gateway is a resource the new release adopts.
CLUSTER = "nebius_mk8s_v1_cluster.this"
GATEWAY = "nebius_vpc_v1_gateway.home"


class RecordedSteps:
    """A provider's calls into its cloud, recorded; the rest is the real provider's.

    ``prepare`` installs module 1.4.0 over the pinned 1.2.0.
    """

    def __init__(self, steps: list[str]) -> None:
        self.steps = steps

    def prepare(
        self, spec: ClusterSpec, state_dir: Path, **_: object
    ) -> tuple[ClusterSpec, Path]:
        (state_dir / "main.tf").write_text("# 1.4.0\n", encoding="utf-8")
        (state_dir / "edge.tf").write_text("# edge\n", encoding="utf-8")
        write_module_pin(state_dir, NEW)
        return spec, state_dir

    def import_ids(self, _query: AdoptResources) -> dict[str, str]:
        return {CLUSTER: "cluster-id", GATEWAY: "gateway-id"}

    def install_cni(self, _query: InstallCni) -> None:
        self.steps.append("install_cni")

    def cluster_outputs(self, _values: object, **_: object) -> ClusterOutputs:
        return ClusterOutputs("c", "ctx", Path("kubeconfig"), "k", "s", {})

    def post_apply(self, _spec: ClusterSpec, outputs: ClusterOutputs) -> ClusterOutputs:
        self.steps.append("post_apply")
        return outputs


class RecordedAws(RecordedSteps, AwsProvider):
    """AWS."""


class RecordedGcp(RecordedSteps, GcpProvider):
    """Google Cloud."""


CLOUDS = [
    pytest.param(AWS, RecordedAws, id="aws"),
    pytest.param(GCP, RecordedGcp, id="gcp"),
]


@dataclass
class FakeRunner:
    """Terraform whose saved plans make *plans*, one per ``show``, in order.

    *failure*, when set, is raised by every ``plan``, and *state_rm_failure*
    by every ``state rm``.
    """

    plans: list[dict[str, str]]
    failure: BaseException | None = None
    state_rm_failure: BaseException | None = None
    state: set[str] = field(default_factory=lambda: {CLUSTER})
    steps: list[str] = field(default_factory=list)
    module_version: str = "1.4.0"
    run: object = None

    def initialize(self, _work_dir: Path, _spec: ClusterSpec) -> None:
        return None

    def state_list(self, _work_dir: Path) -> tuple[str, ...]:
        return tuple(sorted(self.state))

    def adopt_resources(self, _work_dir: Path, resources: dict[str, str]) -> None:
        for address in resources.keys() - self.state:
            self.steps.append(f"import {address}")
            self.state.add(address)

    def state_rm(self, _work_dir: Path, address: str) -> None:
        if self.state_rm_failure is not None:
            raise self.state_rm_failure
        self.steps.append(f"state rm {address}")
        self.state.remove(address)

    def plan(self, _work_dir: Path) -> None:
        if self.failure is not None:
            raise self.failure
        self.steps.append("plan")

    def planned_deletions(self, _work_dir: Path) -> dict[str, str]:
        self.steps.append("show")
        return self.plans[self.steps.count("show") - 1]

    def apply(self, _work_dir: Path) -> None:
        self.steps.append("apply")

    def terraform_outputs(self, _work_dir: Path) -> dict[str, object]:
        return {}


def provision(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    runner: FakeRunner,
    stop_on_delete: bool,
    spec: ClusterSpec = AWS,
    provider: type[RecordedSteps] = RecordedAws,
) -> Path:
    """Provision a cluster pinned to module 1.2.0 with *runner*'s plans.

    The Terraform and provider steps go to ``runner.steps`` in order.

    :return: The state directory.
    """
    state_dir = tmp_path / "terraform"
    state_dir.mkdir()
    (state_dir / "main.tf").write_text("# 1.2.0\n", encoding="utf-8")
    write_module_pin(state_dir, OLD)
    monkeypatch.setattr(
        provisioner_module, "get_provider", lambda _name: provider(runner.steps)
    )
    ClusterProvisioner(cast("TerraformRunner", runner)).provision(
        spec, state_dir, tmp_path, stop_on_delete=stop_on_delete
    )
    return state_dir


def assert_pinned_module_back(state_dir: Path) -> None:
    """The 1.2.0 pin and files are back, and the file 1.4.0 added is gone."""
    assert read_module_pin(state_dir) == OLD
    assert (state_dir / "main.tf").read_text(encoding="utf-8") == "# 1.2.0\n"
    assert not (state_dir / "edge.tf").exists()


DELETES = {REPLACE["address"]: "replaced", DELETE["address"]: "deleted"}


@pytest.mark.parametrize(
    ("plans", "checked"),
    [
        ([DELETES], ["plan", "show"]),
        ([{}, DELETES], ["plan", "show", "install_cni", "plan", "show"]),
    ],
    ids=["first-check", "after-install-cni"],
)
def test_an_upgrade_that_deletes_stops_before_applying_and_keeps_the_pinned_module(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    plans: list[dict[str, str]],
    checked: list[str],
) -> None:
    runner = FakeRunner(plans)

    with pytest.raises(click.ClickException) as raised:
        provision(monkeypatch, tmp_path, runner, stop_on_delete=True)

    assert runner.steps == [f"import {GATEWAY}", *checked, f"state rm {GATEWAY}"]
    assert runner.state == {CLUSTER}, "state matches the pinned release again"
    message = raised.value.message
    assert (
        "from 1.2.0 to 1.4.0 would delete or replace the following resources" in message
    )
    assert f"  {REPLACE['address']} (replaced)\n" in message
    assert f"  {DELETE['address']} (deleted)\n" in message
    assert "rerun with --module-version 1.4.0 to apply it." in message
    assert_pinned_module_back(tmp_path / "terraform")


@pytest.mark.parametrize(
    "failure",
    [click.ClickException("terraform plan failed."), KeyboardInterrupt()],
    ids=["plan-fails", "interrupted"],
)
def test_an_upgrade_that_fails_before_its_check_keeps_the_pinned_module(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, failure: BaseException
) -> None:
    runner = FakeRunner([], failure=failure)

    with pytest.raises(type(failure)):
        provision(monkeypatch, tmp_path, runner, stop_on_delete=True)

    assert runner.steps == [f"import {GATEWAY}", f"state rm {GATEWAY}"]
    assert runner.state == {CLUSTER}
    assert_pinned_module_back(tmp_path / "terraform")


@pytest.mark.parametrize(
    ("state_rm_failure", "raised", "match", "reason"),
    [
        # A failure leaves the run's own refusal as the error.
        (
            click.ClickException("terraform state rm failed."),
            click.ClickException,
            "would delete or replace",
            "terraform state rm failed.",
        ),
        (KeyboardInterrupt(), KeyboardInterrupt, None, "interrupted"),
    ],
    ids=["fails", "interrupted"],
)
def test_a_state_rm_that_does_not_finish_names_what_to_forget(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    state_rm_failure: BaseException,
    raised: type[BaseException],
    match: str | None,
    reason: str,
) -> None:
    runner = FakeRunner([DELETES], state_rm_failure=state_rm_failure)

    with pytest.raises(raised, match=match):
        provision(monkeypatch, tmp_path, runner, stop_on_delete=True)

    said = " ".join(capsys.readouterr().err.split())
    assert f"from Terraform state ({reason})." in said
    assert f"for any of the following addresses present in state: {GATEWAY}." in said
    assert "terraform force-unlock <lock id>" in said
    assert_pinned_module_back(tmp_path / "terraform")


@pytest.mark.parametrize(("spec", "provider"), CLOUDS)
def test_an_upgrade_that_only_adds_applies_and_checks_before_and_after_install_cni(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    spec: ClusterSpec,
    provider: type[RecordedSteps],
) -> None:
    runner = FakeRunner([{}, {}])

    state_dir = provision(monkeypatch, tmp_path, runner, True, spec, provider)

    assert runner.steps == [
        f"import {GATEWAY}",
        "plan",
        "show",
        "install_cni",
        "plan",
        "show",
        "apply",
        "post_apply",
    ]
    assert read_module_pin(state_dir) == NEW
    assert runner.state == {CLUSTER, GATEWAY}


@pytest.mark.parametrize(("spec", "provider"), CLOUDS)
def test_without_an_upgrade_the_plan_is_applied_unread(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    spec: ClusterSpec,
    provider: type[RecordedSteps],
) -> None:
    runner = FakeRunner([{DELETE["address"]: "deleted"}])

    provision(monkeypatch, tmp_path, runner, False, spec, provider)

    assert runner.steps == [
        f"import {GATEWAY}",
        "install_cni",
        "plan",
        "apply",
        "post_apply",
    ]


# Taking a Nebius cluster off tenant admin: the real provider, runner and module.

HAND_OVER = [
    "ask Arena about live work",
    "give the nodes their viewer permit",
    "give the provisioner's account its access",
    "make the key",
    "write the Secret",
    "restart the provisioner",
    "the provisioner restarted",
    "check from the pod",
    "leave the shared group",
]
DESTROY = "destroy the nodes' tenant admin and its key"
LAST = ["plan", DESTROY, "check from the pod"]
REMOVED = dict.fromkeys(DESTROYED, "deleted")


def test_the_new_access_is_proven_before_the_old_access_is_destroyed(
    world: World,
) -> None:
    world.old_cluster()

    result = world.create()

    assert result.exit_code == 0, result.output
    assert world.steps() == ["plan", *HAND_OVER, *LAST]


def test_the_first_plan_adds_three_and_the_last_one_only_destroys(
    world: World,
) -> None:
    world.old_cluster()

    result = world.create()

    assert result.exit_code == 0, result.output
    assert world.plans == [dict.fromkeys(ADDED, "created") | REMOVED, REMOVED]


@pytest.mark.parametrize(
    ("pinned", "flags"),
    [("1.4.1", ("--module-version", "1.5.0")), (None, ()), ("1.5.0", ())],
    ids=["module-version", "a-new-machine", "stopped-after-its-upgrade"],
)
def test_terraforms_state_decides_the_hand_over_whatever_the_pin_says(
    world: World, pinned: str | None, flags: tuple[str, ...]
) -> None:
    world.old_cluster(pinned)

    result = world.create(*flags)

    assert result.exit_code == 0, result.output
    steps = world.steps()
    # A run with no upgrade to check need not plan first.
    assert steps[steps.index(HAND_OVER[0]) :] == [*HAND_OVER, *LAST]


def test_a_first_create_that_failed_before_its_cluster_has_nothing_to_hand_over(
    world: World,
) -> None:
    world.old_cluster()
    for address in ("nebius_mk8s_v1_cluster.arena", SYSTEM_NODES):
        del world.state.terraform[address]
    (cluster_id,) = world.state.clusters
    world.state.clusters[cluster_id] = Kubernetes()
    world.live_work = True

    result = world.create()

    assert result.exit_code == 0, result.output
    assert world.live_work_asked == 0
    steps = world.steps()
    assert steps.index(DESTROY) < steps.index("write the Secret")
    assert world.signs_in_as(world.secret) == world.account


def assert_nothing_destroyed(world: World) -> None:
    """The three resources, and the access they give, are still there."""
    assert set(DESTROYED) <= world.state.terraform.keys()
    assert world.provisioner_works()
    assert world.nodes_can_pull()


@pytest.mark.parametrize(
    ("address", "change"),
    [
        ("nebius_storage_v1_bucket.arena_data", "deleted"),
        ("nebius_iam_v1_service_account.arena[0]", "replaced"),
        (SYSTEM_NODES, "replaced"),
        *((address, "replaced") for address in DESTROYED),
    ],
)
def test_the_first_plan_may_not_delete_or_replace_anything_else(
    world: World, address: str, change: str
) -> None:
    world.old_cluster()
    before = world.cloud()
    world.drift = [{address: change}]

    result = world.create()

    assert result.exit_code != 0
    assert f"{address} ({change})" in result.output
    assert world.cloud() == before
    assert world.live_work_asked == 0
    assert_nothing_destroyed(world)
    pin = world.pin()
    assert pin is not None
    assert pin.version == "1.4.1"


@pytest.mark.parametrize("address", [SYSTEM_NODES, DESTROYED[0]])
def test_the_last_plan_is_held_to_the_same_deletions(
    world: World, address: str
) -> None:
    world.old_cluster()
    world.drift = [{}, {address: "replaced"}]

    result = world.create()

    assert len(world.plans) == 2
    assert result.exit_code != 0
    assert f"{address} (replaced)" in result.output
    assert_nothing_destroyed(world)


# Terraform shows the same change for a new size, which replaces no node.
NODES_MAY_GO = ["may be replaced one at a time", "Review the plan"]


def assert_names_the_way_past(result: Result, changes: list[str]) -> None:
    """The refusal names each resource change, and the flag that applies it anyway."""
    assert result.exit_code != 0
    output = " ".join(result.output.split())
    assert [change for change in changes if change not in output] == []
    assert "--module-version 1.5.0" in output


@pytest.mark.parametrize("address", [SYSTEM_NODES, EDGE_NODES])
@pytest.mark.parametrize("pinned", ["1.1.0", None], ids=["pinned", "a-new-folder"])
def test_an_upgrade_may_not_change_a_node_group(
    world: World, pinned: str | None, address: str
) -> None:
    world.old_cluster(pinned)
    before = world.cloud()
    world.drift = [{address: "updated"}]

    result = world.create()

    assert_names_the_way_past(result, [address, *NODES_MAY_GO])
    assert world.cloud() == before
    assert world.live_work_asked == 0


def test_the_last_plan_of_an_upgrade_may_not_change_a_node_group(world: World) -> None:
    world.old_cluster()
    world.drift = [{}, {SYSTEM_NODES: "updated"}]

    result = world.create()

    assert_names_the_way_past(result, [SYSTEM_NODES, *NODES_MAY_GO])
    assert_nothing_destroyed(world)


def test_with_the_flag_a_node_group_changes(world: World) -> None:
    world.old_cluster("1.1.0")
    world.drift = [{SYSTEM_NODES: "updated"}]

    result = world.create("--module-version", "1.5.0")

    assert result.exit_code == 0, result.output
    assert f"update {SYSTEM_NODES}" in world.timeline
    assert world.state.terraform.keys().isdisjoint(DESTROYED)


def test_an_upgrade_may_change_something_else(world: World) -> None:
    cluster = "nebius_mk8s_v1_cluster.arena"
    world.old_cluster()
    world.drift = [{}, {cluster: "updated"}]

    result = world.create()

    assert result.exit_code == 0, result.output
    assert f"update {cluster}" in world.timeline


def test_a_cluster_with_nothing_to_move_applies_a_node_group_change(
    world: World,
) -> None:
    world.old_cluster()
    first = world.create()
    assert first.exit_code == 0, first.output
    world.drift = [{SYSTEM_NODES: "updated"}]

    result = world.create()

    assert result.exit_code == 0, result.output
    assert f"update {SYSTEM_NODES}" in world.timeline


@pytest.mark.parametrize("pinned", ["1.2.0", None], ids=["pinned", "a-new-folder"])
def test_an_upgrade_may_give_a_serving_cluster_its_edge_node(
    world: World, pinned: str | None
) -> None:
    world.role = "both"
    world.old_cluster(pinned)
    del world.state.terraform[EDGE_NODES]

    result = world.create()

    assert result.exit_code == 0, result.output
    assert EDGE_NODES in world.state.terraform
    assert world.state.terraform.keys().isdisjoint(DESTROYED)


@pytest.mark.parametrize(
    ("pinned", "spec_version"),
    [(None, None), (None, "1.5.0"), ("1.5.0", None)],
    ids=["a-new-folder", "the-spec-names-it", "killed-after-pinning"],
)
def test_without_an_older_pin_the_guard_still_holds_an_upgrade(
    world: World, pinned: str | None, spec_version: str | None
) -> None:
    world.old_cluster(pinned)
    world.raw_spec["module_version"] = spec_version
    give_an_edge_node(world)
    before = world.cloud()

    results = [world.create(), world.create()]

    for result in results:
        assert_names_the_way_past(result, [f"{EDGE_NODES} (deleted)"])
    assert world.cloud() == before
    assert world.live_work_asked == 0


def test_without_a_pin_the_guard_names_no_release_the_cluster_keeps(
    world: World,
) -> None:
    world.old_cluster(None)
    give_an_edge_node(world)

    result = world.create()

    assert_names_the_way_past(result, [f"{EDGE_NODES} (deleted)"])
    output = " ".join(result.output.split())
    assert "remains pinned to module" not in output
    assert "None" not in output
    pin = world.pin()
    assert pin is not None
    assert pin.version == "1.5.0"


def test_without_a_pin_the_last_plan_is_checked_too(world: World) -> None:
    world.old_cluster(None)
    world.drift = [{}, {"nebius_storage_v1_bucket.arena_data": "deleted"}]

    result = world.create()

    assert_names_the_way_past(result, ["nebius_storage_v1_bucket.arena_data (deleted)"])
    assert_nothing_destroyed(world)


def give_an_edge_node(world: World) -> None:
    """Give the training cluster the edge node a module before 1.4.0 made."""
    world.state.terraform[EDGE_NODES] = "edge-made"


def test_an_old_training_clusters_edge_node_stops_the_upgrade_and_names_the_flag(
    world: World,
) -> None:
    world.old_cluster("1.3.0")
    give_an_edge_node(world)
    before = world.cloud()

    result = world.create()

    assert result.exit_code != 0
    output = " ".join(result.output.split())
    assert f"{EDGE_NODES} (deleted)" in output
    assert "--module-version 1.5.0" in output
    assert world.cloud() == before


def test_with_the_flag_the_edge_node_goes_after_the_hand_over(world: World) -> None:
    world.old_cluster("1.3.0")
    give_an_edge_node(world)

    result = world.create("--module-version", "1.5.0")

    assert result.exit_code == 0, result.output
    assert EDGE_NODES not in world.state.terraform
    steps = world.steps()
    assert steps[steps.index(HAND_OVER[0]) :] == [*HAND_OVER, *LAST]


@pytest.mark.parametrize(
    ("address", "actions"),
    [
        (KEPT[2], ["delete"]),
        (AKS_ADDRESS, ["delete", "create"]),
        ("azurerm_role_assignment.caller_cluster_admin", ["create", "delete"]),
    ],
)
def test_azure_auto_upgrade_restores_the_old_pin_and_files_on_any_deletion(
    subscription: AzureWorld, world: World, address: str, actions: list[str]
) -> None:
    state = world.root / "out" / "terraform"
    state.mkdir(parents=True)
    previous = ModulePin(
        "arena-cluster-azure", "1.1.2", "sha256:old", "azure.v1", ("main.tf",)
    )
    write_module_pin(state, previous)
    (state / "main.tf").write_text("old release")
    world.raw_spec = azure_spec().to_dict()
    subscription.changes = [change(address, *actions)]
    result = world.create()
    assert result.exit_code == 1, result.output
    assert address in result.output
    assert "1.3.0" in result.output
    assert "apply" not in [cmd[0] for cmd in subscription.tf]
    assert read_module_pin(state) == previous
    assert (state / "main.tf").read_text() == "old release"
