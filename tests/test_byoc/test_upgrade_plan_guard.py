# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""A module upgrade ``create`` chooses stops before a plan that deletes or replaces anything.

Terraform's saved plan, read with ``terraform show -json``, decides. When it
stops, the cluster keeps the module release it was pinned to.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import cast

import click
import pytest

from agilerl.byoc.provisioning import provisioner as provisioner_module
from agilerl.byoc.provisioning.module_catalog import (
    ModulePin,
    read_module_pin,
    write_module_pin,
)
from agilerl.byoc.provisioning.providers.base import AdoptResources, InstallCni
from agilerl.byoc.provisioning.provisioner import ClusterProvisioner
from agilerl.byoc.provisioning.spec import ClusterSpec
from agilerl.byoc.provisioning.terraform import ClusterOutputs, TerraformRunner

from .test_provisioned_cluster_spec import NEBIUS_SPEC

NEBIUS = ClusterSpec.from_dict(NEBIUS_SPEC)
OLD = ModulePin(
    "arena-cluster-nebius", "1.2.0", "sha256:old", "nebius.v1", ("main.tf",)
)
NEW = ModulePin(
    "arena-cluster-nebius",
    "1.4.0",
    "sha256:new",
    "nebius.v1",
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


@dataclass
class FakeProvider:
    """A cloud whose prepare installs module 1.4.0 over the pinned 1.2.0."""

    steps: list[str]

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
        return outputs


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
        provisioner_module, "get_provider", lambda _name: FakeProvider(runner.steps)
    )
    ClusterProvisioner(cast("TerraformRunner", runner)).provision(
        NEBIUS, state_dir, tmp_path, stop_on_delete=stop_on_delete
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
    assert "from 1.2.0 to 1.4.0 deletes or replaces these resources" in message
    assert f"  {REPLACE['address']} (replaced)\n" in message
    assert f"  {DELETE['address']} (deleted)\n" in message
    assert "run again with --module-version 1.4.0." in message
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
            "deletes or replaces",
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
    assert f"imported ({reason})." in said
    assert f"for any of these it lists: {GATEWAY}." in said
    assert "terraform force-unlock <lock id>" in said
    assert_pinned_module_back(tmp_path / "terraform")


def test_an_upgrade_that_only_adds_applies_and_checks_before_and_after_install_cni(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    runner = FakeRunner([{}, {}])

    state_dir = provision(monkeypatch, tmp_path, runner, stop_on_delete=True)

    assert runner.steps == [
        f"import {GATEWAY}",
        "plan",
        "show",
        "install_cni",
        "plan",
        "show",
        "apply",
    ]
    assert read_module_pin(state_dir) == NEW
    assert runner.state == {CLUSTER, GATEWAY}


def test_without_an_upgrade_the_plan_is_applied_unread(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    runner = FakeRunner([{DELETE["address"]: "deleted"}])

    provision(monkeypatch, tmp_path, runner, stop_on_delete=False)

    assert runner.steps == [f"import {GATEWAY}", "install_cni", "plan", "apply"]
