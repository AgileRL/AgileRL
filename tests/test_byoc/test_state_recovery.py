# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""Recovering Terraform's ``errored.tfstate`` by comparing managed resources."""

from __future__ import annotations

import json
import logging
import os
import re
import signal
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import click
import pytest

from agilerl.byoc.provisioning.providers.aws.terraform import (
    TerraformStateCredentials,
    write_terraform_state_credentials,
)
from agilerl.byoc.provisioning.spec import ClusterSpec
from agilerl.byoc.provisioning.terraform import (
    PLAN_FILE,
    TerraformApplyError,
    TerraformRunner,
)

from .test_provisioned_cluster_spec import AWS_SPEC, AZURE_SPEC, GCP_SPEC, NEBIUS_SPEC

LINEAGE = "93ab595c-df38-2a09-37bd-b629645d1433"
OTHER_LINEAGE = "4f87f67c-8107-aa73-9696-d17af6463024"
SECRET_SENTINEL = "SENTINEL-STATE-SECRET-99421-DO-NOT-PRINT"

ARM_ENV = {
    "ARM_SUBSCRIPTION_ID": "11111111-1111-4111-8111-111111111111",
    "ARM_TENANT_ID": "22222222-2222-4222-8222-222222222222",
    "ARM_CLIENT_ID": "33333333-3333-4333-8333-333333333333",
    "ARM_CLIENT_SECRET": "synthetic-arm-secret",
    "ARM_ACCESS_KEY": "synthetic-arm-key",
}
NEBIUS_STATE_KEYS = {
    "AWS_ACCESS_KEY_ID": "nebius-state-key-id",
    "AWS_SECRET_ACCESS_KEY": "nebius-state-secret-key",
}

LOCK_STDERR = (
    "\nError: Error acquiring the state lock\n\n"
    "Error message: HTTP remote state already locked: ID=lock-123\n"
    "Lock Info:\n"
    "  ID:        lock-123\n"
    "  Operation: OperationTypeApply\n"
    "  Who:       colleague@host\n\n"
    "Terraform acquires a state lock to protect the state from being written\n"
    "by multiple users at the same time. Please resolve the issue above and try\n"
    'again. For most commands, you can disable locking with the "-lock=false"\n'
    "flag, but this is not recommended.\n"
)

UNSET = object()


def managed_resource(
    kind: str,
    name: str,
    cloud_id: object = "id-1",
    module: str | None = None,
    index_key: object = UNSET,
    deposed: str | None = None,
    mode: str = "managed",
    extra_attrs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build one Terraform v4 state resource block with a single instance."""
    attrs: dict[str, Any] = dict(extra_attrs or {})
    if cloud_id is not UNSET:
        attrs["id"] = cloud_id
    instance: dict[str, Any] = {
        "schema_version": 0,
        "attributes": attrs,
        "sensitive_attributes": [],
    }
    if index_key is not UNSET:
        instance["index_key"] = index_key
    if deposed is not None:
        instance["deposed"] = deposed
    block: dict[str, Any] = {
        "mode": mode,
        "type": kind,
        "name": name,
        "provider": 'provider["registry.terraform.io/hashicorp/example"]',
        "instances": [instance],
    }
    if module is not None:
        block["module"] = module
    return block


def make_state(
    serial: int = 2,
    lineage: str = LINEAGE,
    value: str = "v2",
    terraform_version: str = "1.16.4",
    resources: list[dict[str, Any]] | None = None,
    outputs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a Terraform v4 state payload."""
    default_resources = [
        managed_resource(
            "terraform_data",
            "x",
            cloud_id="35f1157f-fd07-cfab-87c2-1cb4c7a1dc5e",
            extra_attrs={
                "input": {"value": value, "type": "string"},
                "output": {"value": value, "type": "string"},
            },
        )
    ]
    return {
        "version": 4,
        "terraform_version": terraform_version,
        "serial": serial,
        "lineage": lineage,
        "outputs": (
            {"cluster_name": {"value": value, "type": "string"}}
            if outputs is None
            else outputs
        ),
        "resources": default_resources if resources is None else resources,
        "check_results": None,
    }


def empty_state(serial: int = 0, lineage: str = "") -> dict[str, Any]:
    """Build an empty Terraform v4 state payload with no managed resources."""
    return make_state(serial=serial, lineage=lineage, resources=[], outputs={})


def write_errored_state(work_dir: Path, payload: dict[str, Any] | str) -> Path:
    """Write ``errored.tfstate`` inside *work_dir* and return its path."""
    path = work_dir / "errored.tfstate"
    text = payload if isinstance(payload, str) else json.dumps(payload, indent=2) + "\n"
    path.write_text(text, encoding="utf-8")
    return path


def assert_state_push_args(args: list[str]) -> None:
    """Verify *args* is ``state push -`` and never forces or disables locking."""
    assert args[:2] == ["state", "push"], args
    assert args[-1] == "-", args
    flags = set(args[2:-1])
    assert flags <= {"-no-color"}, args
    assert all("force" not in arg.lower() for arg in args), args


def assert_saved_notice(output: str, exact_lines: bool = True) -> None:
    """Verify the one-line notice saying the interrupted run's state was saved (Case A)."""
    lines = [line for line in output.splitlines() if line.strip()]
    if exact_lines:
        assert len(lines) == 1, output
        matched = lines
    else:
        matched = [
            line
            for line in lines
            if "saved" in line.lower() and "state" in line.lower()
        ]
        assert len(matched) == 1, output
    line = matched[0].lower()
    assert "saved" in line, output
    assert "state" in line, output
    assert "interrupted" in line, output


def assert_already_covered_notice(output: str, exact_lines: bool = True) -> None:
    """Verify the one-line notice saying the saved state already covers the interrupted run (Case B)."""
    lines = [line for line in output.splitlines() if line.strip()]
    if exact_lines:
        assert len(lines) == 1, output
        matched = lines
    else:
        matched = [
            line
            for line in lines
            if "saved" in line.lower() and "state" in line.lower()
        ]
        assert len(matched) == 1, output
    line = matched[0].lower()
    assert "saved" in line, output
    assert "state" in line, output
    assert re.search(r"\b(already|cover|covers|covered|includes)\b", line), output
    assert "interrupted" in line, output


def assert_diverged_message(message: str) -> None:
    """Verify Case C's error contract when saved state and file each have distinct resources."""
    lower = " ".join(message.lower().split())
    assert "errored.tfstate" in lower, message
    assert re.search(r"another run|changed.*since|replaced", lower), message
    assert "support" in lower, message
    assert "terraform" in lower, message
    assert re.search(
        r"(delete|remove).{0,50}(repeat|rerun|run .{0,20} again)", lower
    ), message
    assert "force" not in lower, message


def assert_push_failure_message(message: str, reason: str) -> None:
    """Verify Case D's error contract: reason, repeat/support guidance, never force."""
    if reason:
        assert reason in message, message
    assert re.search(r"\b(repeat|rerun|run .{0,30} again)\b", message, re.IGNORECASE), (
        message
    )
    assert re.search(r"\b(connection|network)\b", message, re.IGNORECASE), message
    assert re.search(r"\bsupport\b", message, re.IGNORECASE), message
    assert "force" not in message.lower(), message


def assert_lock_failure_message(message: str) -> None:
    """Verify M3's error contract when a held state lock blocks recovery."""
    lower = " ".join(message.lower().split())
    assert "state lock" in lower or "lock-123" in lower, message
    assert re.search(r"another run|using this cluster", lower), message
    assert re.search(
        r"\bwait\b.{0,40}\b(repeat|rerun|try again|run .{0,20} again)\b", lower
    ), message
    assert "support" in lower, message
    assert re.search(r"\b(nobody|no one)\b", lower), message
    assert "-lock=false" not in lower, message
    assert "disable locking" not in lower, message
    assert "force" not in lower, message


def assert_state_change_failure_message(message: str) -> None:
    """Verify Promise 6's error contract when a failed state change leaves ``errored.tfstate``."""
    assert re.search(r"\b(repeat|rerun|run .{0,30} again)\b", message, re.IGNORECASE), (
        message
    )
    assert "state" in message.lower(), message
    assert re.search(r"\bsave[sd]?\b.{0,40}\bfirst\b", message, re.IGNORECASE), message
    assert "fix that first" not in message.lower(), message
    assert "force" not in message.lower(), message


@dataclass
class RecordedCall:
    """One Terraform invocation recorded by :class:`FakeTerraform`."""

    args: list[str]
    cwd: Path
    env: dict[str, str]
    stdin: object = field(repr=False)


@dataclass
class FakeTerraform:
    """Fake Terraform executor tracking calls, env, backend state, and injected faults."""

    calls: list[RecordedCall] = field(default_factory=list)
    push_rc: int = 0
    push_stderr: str = ""
    init_rc: int = 0
    init_stderr: str = ""
    pull_rc: int = 0
    pull_stdout: str | None = None
    pull_stderr: str = ""
    state_list_stdout: str = "aws_iam_role.node\n"
    on_call: (
        Callable[[list[str], Path], subprocess.CompletedProcess[str] | None] | None
    ) = None

    def __call__(
        self,
        argv: list[str],
        cwd: Path | None = None,
        env: dict[str, str] | None = None,
        **kwargs: object,
    ) -> subprocess.CompletedProcess[str]:
        args = argv[1:]
        work_dir = cwd if cwd is not None else Path(".")
        self.calls.append(
            RecordedCall(
                args=args, cwd=work_dir, env=dict(env or {}), stdin=kwargs.get("input")
            )
        )
        if self.on_call is not None:
            override = self.on_call(args, work_dir)
            if override is not None:
                return override
        if args[:1] == ["init"]:
            return subprocess.CompletedProcess(
                argv, self.init_rc, stdout="", stderr=self.init_stderr
            )
        if args[:2] == ["state", "push"]:
            return subprocess.CompletedProcess(
                argv, self.push_rc, stdout="", stderr=self.push_stderr
            )
        if args[:2] == ["state", "pull"]:
            stdout = (
                json.dumps(empty_state())
                if self.pull_stdout is None
                else self.pull_stdout
            )
            return subprocess.CompletedProcess(
                argv, self.pull_rc, stdout=stdout, stderr=self.pull_stderr
            )
        if args[:2] == ["state", "list"]:
            return subprocess.CompletedProcess(
                argv, 0, stdout=self.state_list_stdout, stderr=""
            )
        if args[:2] == ["output", "-json"] and len(args) == 3:
            return subprocess.CompletedProcess(
                argv, 0, stdout=json.dumps("acme-0a1b2c3d"), stderr=""
            )
        if args[:2] == ["output", "-json"]:
            payload = {"cluster_name": {"value": "acme-0a1b2c3d"}}
            return subprocess.CompletedProcess(
                argv, 0, stdout=json.dumps(payload), stderr=""
            )
        if args[:2] == ["show", "-json"]:
            return subprocess.CompletedProcess(
                argv, 0, stdout=json.dumps({"resource_changes": []}), stderr=""
            )
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")


def cloud_spec(cloud_name: str) -> ClusterSpec:
    """Return a valid :class:`ClusterSpec` for *cloud_name*."""
    specs = {
        "aws": AWS_SPEC,
        "gcp": GCP_SPEC,
        "nebius": NEBIUS_SPEC,
        "azure": AZURE_SPEC,
    }
    return ClusterSpec.from_dict(specs[cloud_name])


def prepare_cloud(
    cloud_name: str,
    work_dir: Path,
    extra_env: dict[str, str] | None = None,
    terraform: str = "terraform",
) -> tuple[ClusterSpec, TerraformRunner, FakeTerraform]:
    """Build a spec, work dir, and runner for *cloud_name* with its backend prerequisites."""
    spec = cloud_spec(cloud_name)
    env: dict[str, str] = {}
    if cloud_name == "aws":
        write_terraform_state_credentials(
            work_dir,
            TerraformStateCredentials(
                access_key_id="AKIASTATEKEY",
                secret_access_key="state-secret-key",
            ),
        )
    elif cloud_name == "nebius":
        env.update(NEBIUS_STATE_KEYS)
    elif cloud_name == "azure":
        env.update(ARM_ENV)
    if extra_env:
        env.update(extra_env)
    fake = FakeTerraform()
    runner = TerraformRunner(terraform=terraform, run=fake, extra_env=env)
    return spec, runner, fake


def assert_cloud_env(cloud_name: str, env: dict[str, str]) -> None:
    """Verify Nebius state keys are kept and Azure strips all ``ARM_*`` variables."""
    if cloud_name == "nebius":
        assert env.get("AWS_ACCESS_KEY_ID") == NEBIUS_STATE_KEYS["AWS_ACCESS_KEY_ID"]
        assert (
            env.get("AWS_SECRET_ACCESS_KEY")
            == NEBIUS_STATE_KEYS["AWS_SECRET_ACCESS_KEY"]
        )
    elif cloud_name == "azure":
        assert {k for k in env if k.startswith("ARM_")} == set()


def invoke_state_path(runner: TerraformRunner, work_dir: Path, path: str) -> None:
    """Call one :class:`TerraformRunner` state method named by *path*."""
    (work_dir / "main.tf").write_text(
        'resource "aws_eks_cluster" "arena" {}\n', encoding="utf-8"
    )
    (work_dir / PLAN_FILE).write_text("plan", encoding="utf-8")
    if path == "adopt_resources":
        runner.adopt_resources(work_dir, {"aws_eks_cluster.arena": "arena"})
    elif path == "plan":
        runner.plan(work_dir)
    elif path == "apply":
        runner.apply(work_dir)
    elif path == "apply_targets":
        runner.apply_targets(work_dir, ("aws_eks_cluster.arena",))
    elif path == "destroy_all":
        runner.destroy(work_dir)
    elif path == "destroy_exclude":
        runner.destroy(work_dir, exclude=("aws_eks_cluster.arena",))
    elif path == "destroy_only":
        runner.destroy(work_dir, only=("aws_iam_role.node",))
    elif path == "state_list":
        runner.state_list(work_dir)
    elif path == "state_rm":
        runner.state_rm(work_dir, "aws_iam_role.node")
    elif path == "state_attributes":
        runner.state_attributes(work_dir)
    elif path == "terraform_output":
        runner.terraform_output(work_dir, "cluster_name")
    elif path == "terraform_outputs":
        runner.terraform_outputs(work_dir)
    else:
        msg = f"unknown runner path: {path}"
        raise AssertionError(msg)


# ---------------------------------------------------------------------------
# New rule after review: Cases A, B, C, and D as one table
# ---------------------------------------------------------------------------

R_NET = managed_resource("aws_vpc", "network", cloud_id="vpc-1")
R_CLUSTER_A = managed_resource("aws_eks_cluster", "cluster_a", cloud_id="eks-a")
R_AFTER_A = managed_resource("aws_iam_role", "after_a", cloud_id="role-a")
R_PAID_B = managed_resource("aws_nat_gateway", "paid_b", cloud_id="nat-b")
R_CLUSTER_OLD = managed_resource("aws_eks_cluster", "arena", cloud_id="eks-old")
R_CLUSTER_NEW = managed_resource("aws_eks_cluster", "arena", cloud_id="eks-new")

R_SUB_EU = managed_resource(
    "aws_subnet", "jobs", cloud_id="sub-eu", index_key="eu-west-2"
)
R_SUB_US = managed_resource(
    "aws_subnet", "jobs", cloud_id="sub-us", index_key="us-east-1"
)
R_IDX_INT_0 = managed_resource("aws_subnet", "jobs", cloud_id="sub-0", index_key=0)
R_IDX_STR_0 = managed_resource("aws_subnet", "jobs", cloud_id="sub-0", index_key="0")

R_MOD_NET = managed_resource(
    "aws_vpc", "main", cloud_id="vpc-mod", module="module.network"
)
R_MOD_EDGE = managed_resource(
    "aws_instance", "edge", cloud_id="i-edge", module="module.edge[0]"
)
R_MOD_A_ROLE = managed_resource(
    "aws_iam_role", "node", cloud_id="role-1", module="module.a"
)
R_MOD_B_ROLE = managed_resource(
    "aws_iam_role", "node", cloud_id="role-1", module="module.b"
)
R_ROOT_ROLE = managed_resource("aws_iam_role", "node", cloud_id="role-1")

R_ADDON = managed_resource(
    "aws_eks_addon", "pod_identity", "arena:eks-pod-identity-agent"
)
R_ADDON_OLD = managed_resource(
    "aws_eks_addon", "pod_identity", "arena:eks-pod-identity-agent", index_key=0
)


R_DATA_A = managed_resource(
    "aws_caller_identity", "current", cloud_id="123456789012", mode="data"
)
R_DATA_B = managed_resource(
    "aws_caller_identity", "current", cloud_id="999999999999", mode="data"
)

R_DEPOSED = managed_resource(
    "aws_eks_cluster", "arena", cloud_id="eks-1", deposed="deadbeef"
)
R_LIVE = managed_resource("aws_eks_cluster", "arena", cloud_id="eks-1")
R_NO_ID = managed_resource("null_resource", "hook", cloud_id=UNSET)
R_NONE_ID = managed_resource("null_resource", "hook", cloud_id=None)
R_EMPTY_ID = managed_resource("null_resource", "hook", cloud_id="")


@dataclass(frozen=True)
class RecoveryCase:
    """One row of the Cases A-D decision table."""

    case: str
    errored: dict[str, Any] | str
    pull_stdout: str
    pull_rc: int = 0
    pull_stderr: str = ""
    push_rc: int = 0
    push_stderr: str = ""
    expected_reason: str = ""


CASES_A_TO_D: list[tuple[str, RecoveryCase]] = [
    # --- Case A: push the file, remove it, print saved notice, carry on ---
    (
        "A-empty-saved-state",
        RecoveryCase(
            case="A",
            errored=make_state(serial=1, resources=[R_NET]),
            pull_stdout=json.dumps(empty_state()),
        ),
    ),
    (
        "A-empty-pull-stdout",
        RecoveryCase(
            case="A",
            errored=make_state(serial=1, resources=[R_NET]),
            pull_stdout="",
        ),
    ),
    (
        "A-missing-state-error-on-pull",
        RecoveryCase(
            case="A",
            errored=make_state(serial=1, resources=[R_NET]),
            pull_stdout="",
            pull_rc=1,
            pull_stderr="No state file was found!",
        ),
    ),
    (
        "A-saved-subset-file-adds-resource",
        RecoveryCase(
            case="A",
            errored=make_state(serial=2, resources=[R_NET, R_CLUSTER_A]),
            pull_stdout=json.dumps(make_state(serial=1, resources=[R_NET])),
        ),
    ),
    (
        "A-indexed-and-module-resources-added",
        RecoveryCase(
            case="A",
            errored=make_state(
                serial=2,
                resources=[R_MOD_NET, R_SUB_EU, R_SUB_US, R_MOD_EDGE, R_DATA_A],
            ),
            pull_stdout=json.dumps(
                make_state(serial=1, resources=[R_MOD_NET, R_SUB_EU, R_DATA_B])
            ),
        ),
    ),
    (
        "A-file-with-lower-serial-adds-resources",
        RecoveryCase(
            case="A",
            errored=make_state(serial=1, resources=[R_NET, R_CLUSTER_A]),
            pull_stdout=json.dumps(make_state(serial=9, resources=[R_NET])),
        ),
    ),
    (
        "A-moved-addon-and-new-resource",
        RecoveryCase(
            case="A",
            errored=make_state(resources=[R_ADDON, R_AFTER_A]),
            pull_stdout=json.dumps(make_state(resources=[R_ADDON_OLD])),
        ),
    ),
    (
        "A-duplicate-id-adds-one-address",
        RecoveryCase(
            case="A",
            errored=make_state(resources=[R_MOD_A_ROLE, R_MOD_B_ROLE]),
            pull_stdout=json.dumps(make_state(resources=[R_MOD_A_ROLE])),
        ),
    ),
    # --- Case B: do NOT push, remove file, say saved state already covers it ---
    (
        "B-identical-same-lineage",
        RecoveryCase(
            case="B",
            errored=make_state(serial=2, lineage=LINEAGE, resources=[R_NET]),
            pull_stdout=json.dumps(
                make_state(serial=3, lineage=LINEAGE, resources=[R_NET])
            ),
        ),
    ),
    (
        "B-M1-same-resources-under-another-lineage",
        RecoveryCase(
            case="B",
            errored=make_state(
                serial=1, lineage=LINEAGE, resources=[R_NET, R_CLUSTER_A]
            ),
            pull_stdout=json.dumps(
                make_state(
                    serial=1, lineage=OTHER_LINEAGE, resources=[R_NET, R_CLUSTER_A]
                )
            ),
        ),
    ),
    (
        "B-saved-has-more-resources-interrupted-destroy",
        RecoveryCase(
            case="B",
            errored=make_state(serial=4, resources=[R_NET]),
            pull_stdout=json.dumps(
                make_state(serial=3, resources=[R_NET, R_CLUSTER_A])
            ),
        ),
    ),
    (
        "B-indexed-and-module-subset-other-lineage-ignores-data",
        RecoveryCase(
            case="B",
            errored=make_state(
                serial=2,
                lineage=LINEAGE,
                resources=[R_MOD_NET, R_SUB_EU, R_DATA_A],
            ),
            pull_stdout=json.dumps(
                make_state(
                    serial=2,
                    lineage=OTHER_LINEAGE,
                    resources=[R_MOD_NET, R_SUB_EU, R_SUB_US, R_MOD_EDGE, R_DATA_B],
                )
            ),
        ),
    ),
    (
        "B-empty-file-when-saved-state-empty-and-readable",
        RecoveryCase(
            case="B",
            errored=empty_state(serial=5, lineage=LINEAGE),
            pull_stdout=json.dumps(empty_state(serial=4, lineage=LINEAGE)),
        ),
    ),
    (
        "B-empty-file-when-saved-state-has-resources",
        RecoveryCase(
            case="B",
            errored=empty_state(serial=5, lineage=LINEAGE),
            pull_stdout=json.dumps(make_state(serial=4, resources=[R_NET])),
        ),
    ),
    (
        "B-indexed-resource-int-vs-str-key",
        RecoveryCase(
            case="B",
            errored=make_state(serial=3, resources=[R_IDX_INT_0]),
            pull_stdout=json.dumps(make_state(serial=2, resources=[R_IDX_STR_0])),
        ),
    ),
    (
        "B-module-resource-different-module-path",
        RecoveryCase(
            case="B",
            errored=make_state(serial=3, resources=[R_MOD_A_ROLE]),
            pull_stdout=json.dumps(make_state(serial=2, resources=[R_MOD_B_ROLE])),
        ),
    ),
    (
        "B-module-vs-root-same-address-and-id",
        RecoveryCase(
            case="B",
            errored=make_state(serial=3, resources=[R_MOD_A_ROLE]),
            pull_stdout=json.dumps(make_state(serial=2, resources=[R_ROOT_ROLE])),
        ),
    ),
    (
        "B-moved-addon-only",
        RecoveryCase(
            case="B",
            errored=make_state(resources=[R_ADDON]),
            pull_stdout=json.dumps(make_state(resources=[R_ADDON_OLD])),
        ),
    ),
    (
        "B-duplicate-id-in-saved-state-covers-one-address",
        RecoveryCase(
            case="B",
            errored=make_state(resources=[R_MOD_B_ROLE]),
            pull_stdout=json.dumps(make_state(resources=[R_MOD_A_ROLE, R_MOD_B_ROLE])),
        ),
    ),
    # --- Case C: each has something the other lacks -> stop, keep file, do not push ---
    (
        "C-H1-two-folders-file-higher-serial-would-drop-colleague-resource",
        RecoveryCase(
            case="C",
            errored=make_state(
                serial=3, lineage=LINEAGE, resources=[R_NET, R_CLUSTER_A, R_AFTER_A]
            ),
            pull_stdout=json.dumps(
                make_state(serial=2, lineage=LINEAGE, resources=[R_NET, R_PAID_B])
            ),
        ),
    ),
    (
        "C-replaced-resource-different-cloud-id",
        RecoveryCase(
            case="C",
            errored=make_state(serial=3, resources=[R_NET, R_CLUSTER_NEW]),
            pull_stdout=json.dumps(
                make_state(serial=2, resources=[R_NET, R_CLUSTER_OLD])
            ),
        ),
    ),
    (
        "C-indexed-resource-different-key",
        RecoveryCase(
            case="C",
            errored=make_state(serial=3, resources=[R_SUB_US]),
            pull_stdout=json.dumps(make_state(serial=2, resources=[R_SUB_EU])),
        ),
    ),
    (
        "C-same-id-under-two-resource-types",
        RecoveryCase(
            case="C",
            errored=make_state(resources=[R_ROOT_ROLE, R_AFTER_A]),
            pull_stdout=json.dumps(
                make_state(
                    resources=[managed_resource("aws_iam_user", "node", "role-1")]
                )
            ),
        ),
    ),
    (
        "C-duplicate-id-only-in-file-no-shared-address",
        RecoveryCase(
            case="C",
            errored=make_state(resources=[R_MOD_A_ROLE, R_MOD_B_ROLE]),
            pull_stdout=json.dumps(make_state(resources=[R_ROOT_ROLE])),
        ),
    ),
    (
        "C-duplicate-id-only-in-saved-state-no-shared-address",
        RecoveryCase(
            case="C",
            errored=make_state(resources=[R_ROOT_ROLE, R_AFTER_A]),
            pull_stdout=json.dumps(make_state(resources=[R_MOD_A_ROLE, R_MOD_B_ROLE])),
        ),
    ),
    (
        "C-duplicate-id-both-sides-distinct-typed-indices",
        RecoveryCase(
            case="C",
            errored=make_state(
                resources=[
                    R_IDX_INT_0,
                    managed_resource("aws_subnet", "other", "sub-0"),
                ]
            ),
            pull_stdout=json.dumps(
                make_state(
                    resources=[
                        R_IDX_STR_0,
                        managed_resource("aws_subnet", "other", "sub-0"),
                    ]
                )
            ),
        ),
    ),
    (
        "C-removed-router-and-new-resource",
        RecoveryCase(
            case="C",
            errored=make_state(
                resources=[managed_resource("google_compute_network", "jobs", "net")]
            ),
            pull_stdout=json.dumps(
                make_state(
                    resources=[
                        managed_resource("google_compute_router", "nat", "router")
                    ]
                )
            ),
        ),
    ),
    (
        "C-deposed-resource-in-file",
        RecoveryCase(
            case="C",
            errored=make_state(serial=3, resources=[R_NET, R_DEPOSED]),
            pull_stdout=json.dumps(make_state(serial=2, resources=[R_NET, R_LIVE])),
        ),
    ),
    (
        "C-deposed-resource-in-saved-state",
        RecoveryCase(
            case="C",
            errored=make_state(serial=3, resources=[R_NET, R_LIVE]),
            pull_stdout=json.dumps(make_state(serial=2, resources=[R_NET, R_DEPOSED])),
        ),
    ),
    (
        "C-deposed-resource-on-both-sides",
        RecoveryCase(
            case="C",
            errored=make_state(serial=3, resources=[R_NET, R_DEPOSED]),
            pull_stdout=json.dumps(make_state(serial=2, resources=[R_NET, R_DEPOSED])),
        ),
    ),
    (
        "C-idless-resource-missing-id-on-both-sides",
        RecoveryCase(
            case="C",
            errored=make_state(serial=3, resources=[R_NET, R_NO_ID]),
            pull_stdout=json.dumps(make_state(serial=2, resources=[R_NET, R_NO_ID])),
        ),
    ),
    (
        "C-idless-resource-none-id-on-both-sides",
        RecoveryCase(
            case="C",
            errored=make_state(serial=3, resources=[R_NET, R_NONE_ID]),
            pull_stdout=json.dumps(make_state(serial=2, resources=[R_NET, R_NONE_ID])),
        ),
    ),
    (
        "C-idless-resource-empty-id-on-both-sides",
        RecoveryCase(
            case="C",
            errored=make_state(serial=3, resources=[R_NET, R_EMPTY_ID]),
            pull_stdout=json.dumps(make_state(serial=2, resources=[R_NET, R_EMPTY_ID])),
        ),
    ),
    # --- Case D: unreadable pull/file, or push refused -> stop, keep file ---
    (
        "D-unreadable-pull-connection-down",
        RecoveryCase(
            case="D",
            errored=make_state(serial=2, resources=[R_NET]),
            pull_stdout="",
            pull_rc=1,
            pull_stderr="Failed to load state: dial tcp 10.0.0.1:443: connection refused",
            expected_reason="connection refused",
        ),
    ),
    (
        "D-unreadable-pull-access-denied",
        RecoveryCase(
            case="D",
            errored=make_state(serial=2, resources=[R_NET]),
            pull_stdout="",
            pull_rc=1,
            pull_stderr="Failed to load state: HTTP error: 403",
            expected_reason="HTTP error: 403",
        ),
    ),
    (
        "D-unreadable-pull-invalid-json",
        RecoveryCase(
            case="D",
            errored=make_state(serial=2, resources=[R_NET]),
            pull_stdout="not valid json",
        ),
    ),
    (
        "D-unreadable-pull-bad-structure",
        RecoveryCase(
            case="D",
            errored=make_state(serial=2, resources=[R_NET]),
            pull_stdout=json.dumps({"version": 4, "resources": "bad"}),
        ),
    ),
    (
        "D-empty-file-when-pull-fails-is-not-case-B",
        RecoveryCase(
            case="D",
            errored=empty_state(serial=5, lineage=LINEAGE),
            pull_stdout="",
            pull_rc=1,
            pull_stderr="Failed to load state: dial tcp: connection refused",
            expected_reason="connection refused",
        ),
    ),
    (
        "D-corrupt-errored-file-invalid-json",
        RecoveryCase(
            case="D",
            errored="not valid json",
            pull_stdout=json.dumps(empty_state()),
        ),
    ),
    (
        "D-corrupt-errored-file-bad-resources",
        RecoveryCase(
            case="D",
            errored=json.dumps({"version": 4, "resources": "bad"}),
            pull_stdout=json.dumps(empty_state()),
        ),
    ),
    (
        "D-push-refused-connection-down",
        RecoveryCase(
            case="D",
            errored=make_state(serial=2, resources=[R_NET]),
            pull_stdout=json.dumps(empty_state()),
            push_rc=1,
            push_stderr="Failed to persist state: dial tcp: connection refused",
            expected_reason="connection refused",
        ),
    ),
    (
        "D-push-refused-no-access",
        RecoveryCase(
            case="D",
            errored=make_state(serial=2, resources=[R_NET]),
            pull_stdout=json.dumps(empty_state()),
            push_rc=1,
            push_stderr="Failed to persist state: HTTP error: 403",
            expected_reason="HTTP error: 403",
        ),
    ),
    (
        "D-push-refused-by-terraform",
        RecoveryCase(
            case="D",
            errored=make_state(serial=1, resources=[R_NET, R_CLUSTER_A]),
            pull_stdout=json.dumps(make_state(serial=9, resources=[R_NET])),
            push_rc=1,
            push_stderr=(
                "Failed to write state: cannot import state with serial 1 "
                "over newer state with serial 9"
            ),
            expected_reason="cannot import state with serial 1 over newer state with serial 9",
        ),
    ),
]


@pytest.mark.parametrize(
    ("moved", "before", "after"),
    [
        pytest.param(
            False, {"arn": "arn-old"}, {"arn": "arn-rebuilt"}, id="rebuilt-node-group"
        ),
        pytest.param(False, {}, {"region": "us-east-1"}, id="added-region"),
        pytest.param(False, {"arn": ""}, {"arn": "arn-ready"}, id="filled-arn"),
        pytest.param(
            False,
            {"provider": "aws.old"},
            {"provider": "aws.new"},
            id="changed-provider",
        ),
        pytest.param(True, {}, {"region": "us-east-1"}, id="move-added-region"),
        pytest.param(True, {"arn": ""}, {"arn": "arn-ready"}, id="move-filled-arn"),
        pytest.param(True, {"region": "us-east-1"}, {}, id="move-dropped-region"),
        pytest.param(True, {"arn": "arn-ready"}, {"arn": ""}, id="move-cleared-arn"),
    ],
)
def test_recovery_accepts_scope_changes_at_the_same_address_and_partial_scope_on_moves(
    tmp_path: Path, moved: bool, before: dict[str, str], after: dict[str, str]
) -> None:
    """A repeated create can rebuild the same node group and add another resource."""

    def node_group(name: str, fields: dict[str, str]) -> dict[str, Any]:
        resource = managed_resource(
            "aws_eks_node_group",
            name,
            "cluster:workers",
            index_key=0,
            extra_attrs={k: v for k, v in fields.items() if k != "provider"},
        )
        if "provider" in fields:
            resource["provider"] = fields["provider"]
        return resource

    saved = make_state(serial=1, resources=[node_group("workers", before)])
    current = node_group("nodes" if moved else "workers", after)
    local = make_state(serial=2, resources=[current, R_AFTER_A])
    path = write_errored_state(tmp_path, local)
    fake = FakeTerraform(pull_stdout=json.dumps(saved))

    TerraformRunner(run=fake).state_list(tmp_path)

    assert [call.args[:2] for call in fake.calls] == [
        ["state", "pull"],
        ["state", "push"],
        ["state", "list"],
    ]
    sent = fake.calls[1].stdin
    assert isinstance(sent, str)
    assert json.loads(sent) == local
    assert not path.exists()


def test_duplicate_ids_match_by_full_address_despite_changed_scope(
    tmp_path: Path,
) -> None:
    """Both exact addresses still match when a shared ID rules out moves."""
    updated = managed_resource(
        "aws_iam_role",
        "node",
        "role-1",
        module="module.a",
        extra_attrs={"unique_id": "replacement"},
    )
    fake = FakeTerraform(
        pull_stdout=json.dumps(make_state(resources=[R_MOD_A_ROLE, R_MOD_B_ROLE]))
    )
    path = write_errored_state(tmp_path, make_state(resources=[R_MOD_B_ROLE, updated]))
    TerraformRunner(run=fake).state_list(tmp_path)
    assert [call.args[:2] for call in fake.calls] == [
        ["state", "pull"],
        ["state", "list"],
    ]
    assert not path.exists()


def test_moved_resource_with_one_missing_field_still_checks_shared_scope(
    tmp_path: Path,
) -> None:
    """An added region cannot mask conflicting ARNs at different addresses."""
    old = managed_resource(
        "aws_eks_addon", "old", "cluster:addon", extra_attrs={"arn": "arn-old"}
    )
    new = managed_resource(
        "aws_eks_addon",
        "new",
        "cluster:addon",
        extra_attrs={"arn": "arn-new", "region": "us-east-1"},
    )
    fake = FakeTerraform(pull_stdout=json.dumps(make_state(resources=[old])))
    path = write_errored_state(tmp_path, make_state(resources=[new, R_AFTER_A]))
    original = path.read_bytes()
    with pytest.raises(click.ClickException) as caught:
        TerraformRunner(run=fake).state_list(tmp_path)
    assert_diverged_message(caught.value.message)
    assert [call.args[:2] for call in fake.calls] == [["state", "pull"]]
    assert path.read_bytes() == original


@pytest.mark.parametrize(
    ("kind", "field", "old", "new"),
    [
        (
            "aws_eks_addon",
            "arn",
            "arn:aws:eks:us-east-1:111:addon/demo/a/1",
            "arn:aws:eks:us-east-1:222:addon/demo/a/1",
        ),
        ("aws_eks_cluster", "region", "us-east-1", "us-west-2"),
        ("azurerm_subnet_nat_gateway_association", "nat_gateway_id", "nat-a", "nat-b"),
        (
            "azurerm_subnet_network_security_group_association",
            "network_security_group_id",
            "nsg-a",
            "nsg-b",
        ),
        ("aws_iam_role", "provider", "aws.primary", "aws.secondary"),
    ],
)
def test_same_id_under_different_scope_or_association_is_not_a_move(
    tmp_path: Path, kind: str, field: str, old: str, new: str
) -> None:
    """An ID shared by distinct targets must not authorize dropping the old address."""

    def resource(name: str, value: str) -> dict[str, Any]:
        if field == "provider":
            return {**managed_resource(kind, name), "provider": value}
        return managed_resource(kind, name, extra_attrs={field: value})

    fake = FakeTerraform(
        pull_stdout=json.dumps(make_state(resources=[resource("old", old)]))
    )
    path = write_errored_state(
        tmp_path, make_state(resources=[resource("new", new), R_AFTER_A])
    )
    original = path.read_bytes()
    with pytest.raises(click.ClickException) as caught:
        TerraformRunner(run=fake).state_list(tmp_path)
    assert_diverged_message(caught.value.message)
    assert [call.args[:2] for call in fake.calls] == [["state", "pull"]]
    assert path.read_bytes() == original


@pytest.mark.parametrize(
    "scenario",
    [case for _, case in CASES_A_TO_D],
    ids=[name for name, _ in CASES_A_TO_D],
)
def test_state_recovery_cases_a_through_d(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    scenario: RecoveryCase,
) -> None:
    """Cases A-D table: pull saved state first, compare managed instances, then act."""
    spec, runner, fake = prepare_cloud("gcp", tmp_path)
    fake.pull_rc = scenario.pull_rc
    fake.pull_stdout = scenario.pull_stdout
    fake.pull_stderr = scenario.pull_stderr
    fake.push_rc = scenario.push_rc
    fake.push_stderr = scenario.push_stderr
    errored = write_errored_state(tmp_path, scenario.errored)
    original = errored.read_bytes()

    if scenario.case in ("A", "B"):
        runner.initialize(tmp_path, spec)
        out = capsys.readouterr().out
        addresses = runner.state_list(tmp_path)
        assert addresses == ("aws_iam_role.node",)
        assert not errored.exists()
        verbs = [call.args[:2] for call in fake.calls]
        if scenario.case == "A":
            assert verbs == [
                ["init", "-input=false"],
                ["state", "pull"],
                ["state", "push"],
                ["state", "list"],
            ]
            assert_state_push_args(fake.calls[2].args)
            assert_saved_notice(out)
        else:
            assert verbs == [
                ["init", "-input=false"],
                ["state", "pull"],
                ["state", "list"],
            ]
            assert_already_covered_notice(out)
        return

    with pytest.raises(click.ClickException) as caught:
        runner.initialize(tmp_path, spec)

    assert not isinstance(caught.value, TerraformApplyError)
    assert errored.read_bytes() == original
    verbs = [call.args[:2] for call in fake.calls]
    assert all(
        verb in (["init", "-input=false"], ["state", "pull"], ["state", "push"])
        for verb in verbs
    ), verbs
    assert all("force" not in arg.lower() for call in fake.calls for arg in call.args)
    if scenario.case == "C":
        assert ["state", "push"] not in verbs
        assert_diverged_message(caught.value.message)
    else:
        assert_push_failure_message(caught.value.message, scenario.expected_reason)


# ---------------------------------------------------------------------------
# Promises 1 & 2: initialize, initialize_without_backend, and every runner path
# ---------------------------------------------------------------------------


def test_initialize_pulls_then_pushes_errored_state_removes_file_and_prints_one_line(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Case A + Promise 2: initialize pulls, pushes without -force, removes file, prints one line."""
    spec, runner, fake = prepare_cloud("gcp", tmp_path)
    errored = write_errored_state(tmp_path, make_state())

    runner.initialize(tmp_path, spec)
    out = capsys.readouterr().out
    addresses = runner.state_list(tmp_path)

    assert addresses == ("aws_iam_role.node",)
    assert [call.args[:2] for call in fake.calls] == [
        ["init", "-input=false"],
        ["state", "pull"],
        ["state", "push"],
        ["state", "list"],
    ]
    assert_state_push_args(fake.calls[2].args)
    assert not errored.exists()
    assert_saved_notice(out)


def test_initialize_without_backend_pulls_then_pushes_errored_state(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Case A + Promise 2: initialize_without_backend also pulls then pushes errored.tfstate."""
    fake = FakeTerraform()
    runner = TerraformRunner(run=fake)
    errored = write_errored_state(tmp_path, make_state())

    runner.initialize_without_backend(tmp_path)
    out = capsys.readouterr().out
    runner.state_list(tmp_path)

    assert [call.args[:2] for call in fake.calls] == [
        ["init", "-input=false"],
        ["state", "pull"],
        ["state", "push"],
        ["state", "list"],
    ]
    assert fake.calls[0].args == ["init", "-input=false", "-backend=false"]
    assert_state_push_args(fake.calls[2].args)
    assert not errored.exists()
    assert_saved_notice(out)


def test_failed_init_never_pulls_or_pushes_errored_state_and_keeps_file(
    tmp_path: Path,
) -> None:
    """Failed init stops immediately before state pull or push and keeps errored.tfstate."""
    spec, runner, fake = prepare_cloud("gcp", tmp_path)
    fake.init_rc = 1
    fake.init_stderr = "backend unreachable"
    errored = write_errored_state(tmp_path, make_state())
    original = errored.read_bytes()

    with pytest.raises(click.ClickException, match="init"):
        runner.initialize(tmp_path, spec)

    assert [call.args[0] for call in fake.calls] == ["init"]
    assert errored.read_bytes() == original


ALL_STATE_PATHS = [
    "adopt_resources",
    "plan",
    "apply",
    "apply_targets",
    "destroy_all",
    "destroy_exclude",
    "destroy_only",
    "state_list",
    "state_rm",
    "state_attributes",
    "terraform_output",
    "terraform_outputs",
]


@pytest.mark.parametrize("path", ALL_STATE_PATHS)
def test_every_runner_state_path_recovers_errored_state_first(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], path: str
) -> None:
    """Every runner method that reads or changes state pulls then pushes errored.tfstate first."""
    fake = FakeTerraform()
    runner = TerraformRunner(run=fake)
    errored = write_errored_state(tmp_path, make_state())

    invoke_state_path(runner, tmp_path, path)
    out = capsys.readouterr().out

    assert len(fake.calls) >= 3
    assert fake.calls[0].args == ["state", "pull"]
    assert_state_push_args(fake.calls[1].args)
    assert not errored.exists()
    assert_saved_notice(
        out,
        exact_lines=path not in ("adopt_resources", "destroy_exclude", "destroy_only"),
    )


@pytest.mark.parametrize(
    "path",
    [
        "plan",
        "apply",
        "apply_targets",
        "destroy_all",
        "state_list",
        "terraform_outputs",
    ],
)
def test_failed_state_push_blocks_subsequent_state_operation(
    tmp_path: Path, path: str
) -> None:
    """Case D: when recovery push fails before a state call, that call never runs."""
    reason = "Failed to persist state: dial tcp: connection refused"
    fake = FakeTerraform(push_rc=1, push_stderr=reason)
    runner = TerraformRunner(run=fake)
    errored = write_errored_state(tmp_path, make_state())
    original = errored.read_bytes()

    with pytest.raises(click.ClickException) as caught:
        invoke_state_path(runner, tmp_path, path)

    assert errored.read_bytes() == original
    assert_push_failure_message(caught.value.message, reason)
    assert [call.args[:2] for call in fake.calls] == [
        ["state", "pull"],
        ["state", "push"],
    ] * 2


# ---------------------------------------------------------------------------
# M2: reused folder belonging to a different cluster with errored.tfstate
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cloud_name", ["aws", "gcp", "nebius", "azure"])
def test_prepare_refuses_reused_folder_when_errored_state_belongs_to_another_cluster(
    tmp_path: Path, cloud_name: str
) -> None:
    """M2: stop before rewriting working files if errored.tfstate sits in another cluster's folder."""
    spec, runner, fake = prepare_cloud(cloud_name, tmp_path, terraform=sys.executable)
    other_cluster = "other-cluster-a"
    tfvars = tmp_path / "terraform.tfvars.json"
    tfvars_text = json.dumps({"cluster_name": other_cluster}, indent=2) + "\n"
    tfvars.write_text(tfvars_text, encoding="utf-8")
    main_tf = tmp_path / "main.tf"
    main_tf.write_text("# existing cluster-a module\n", encoding="utf-8")
    errored = write_errored_state(tmp_path, make_state(value=SECRET_SENTINEL))
    original_errored = errored.read_bytes()

    with pytest.raises(click.ClickException) as caught:
        runner.prepare(spec, cloud_name, tmp_path)

    message = caught.value.message
    assert other_cluster in message, message
    assert spec.name in message, message
    assert "errored.tfstate" in message, message
    assert SECRET_SENTINEL not in message
    assert errored.read_bytes() == original_errored
    assert tfvars.read_text(encoding="utf-8") == tfvars_text
    assert main_tf.read_text(encoding="utf-8") == "# existing cluster-a module\n"
    assert fake.calls == []


def test_prepare_allows_errored_state_for_same_cluster_and_reused_folder_without_file(
    tmp_path: Path,
) -> None:
    """M2 guard: same cluster with errored.tfstate or different cluster without errored.tfstate proceeds."""
    spec, runner, _fake = prepare_cloud("gcp", tmp_path, terraform=sys.executable)
    tfvars = tmp_path / "terraform.tfvars.json"

    # Same cluster with errored.tfstate is allowed so recovery can run after init.
    tfvars.write_text(json.dumps({"cluster_name": spec.name}), encoding="utf-8")
    errored = write_errored_state(tmp_path, make_state())
    runner.prepare(spec, "gcp", tmp_path)
    assert errored.is_file()

    # Different cluster with no errored.tfstate is allowed.
    errored.unlink()
    tfvars.write_text(json.dumps({"cluster_name": "other-cluster-a"}), encoding="utf-8")
    runner.prepare(spec, "gcp", tmp_path)
    assert json.loads(tfvars.read_text(encoding="utf-8"))["cluster_name"] == spec.name


# ---------------------------------------------------------------------------
# M3: held state lock advice without Terraform's -lock=false hint
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cloud_name", ["aws", "gcp", "nebius", "azure"])
@pytest.mark.parametrize("where", ["push", "pull"])
def test_held_state_lock_advises_wait_and_repeat_without_disable_locking_hint(
    tmp_path: Path, cloud_name: str, where: str
) -> None:
    """M3: lock error says another run may be using cluster, wait/repeat, contact support, omits -lock=false."""
    spec, runner, fake = prepare_cloud(cloud_name, tmp_path)
    if where == "push":
        fake.push_rc = 1
        fake.push_stderr = LOCK_STDERR
    else:
        fake.pull_rc = 1
        fake.pull_stdout = ""
        fake.pull_stderr = LOCK_STDERR
    errored = write_errored_state(tmp_path, make_state(value=SECRET_SENTINEL))
    original = errored.read_bytes()

    with pytest.raises(click.ClickException) as caught:
        runner.initialize(tmp_path, spec)

    assert errored.read_bytes() == original
    assert SECRET_SENTINEL not in caught.value.message
    assert_lock_failure_message(caught.value.message)
    assert_cloud_env(cloud_name, fake.calls[1].env)


# ---------------------------------------------------------------------------
# L1 & L2: Ctrl-C around state push waits, deletes file inside protected block, truthful text
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("sigints", [1, 2], ids=["single-sigint", "double-sigint"])
def test_sigint_during_state_push_finishes_push_removes_file_and_prints_truthful_text(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], sigints: int
) -> None:
    """L1 & L2: Ctrl-C during push waits for push + unlink inside protected block, never claims second Ctrl-C stops it."""
    spec, runner, fake = prepare_cloud("gcp", tmp_path)
    errored = write_errored_state(tmp_path, make_state())
    push_completed: list[bool] = []

    def interrupt_during_push(
        args: list[str], _cwd: Path
    ) -> subprocess.CompletedProcess[str] | None:
        if args[:2] == ["state", "push"]:
            for _ in range(sigints):
                os.kill(os.getpid(), signal.SIGINT)
            push_completed.append(True)
            return subprocess.CompletedProcess(["terraform", *args], 0, "", "")
        return None

    fake.on_call = interrupt_during_push
    previous = signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        with pytest.raises(KeyboardInterrupt):
            runner.initialize(tmp_path, spec)
    finally:
        restored = signal.getsignal(signal.SIGINT)
        signal.signal(signal.SIGINT, previous)

    captured = capsys.readouterr()
    assert restored is signal.default_int_handler
    assert push_completed == [True]
    assert not errored.exists()
    assert "waiting" in captured.err.lower()
    assert captured.err.lower().count("waiting") == 1
    assert "press ctrl-c again" not in captured.err.lower()
    assert "stop it at once" not in captured.err.lower()


def test_sigint_during_failed_state_push_keeps_file_and_raises_keyboard_interrupt(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """L2: if state push fails while interrupted, errored.tfstate stays intact and KeyboardInterrupt propagates."""
    spec, runner, fake = prepare_cloud("gcp", tmp_path)
    errored = write_errored_state(tmp_path, make_state())
    original = errored.read_bytes()

    def interrupt_and_fail_push(
        args: list[str], _cwd: Path
    ) -> subprocess.CompletedProcess[str] | None:
        if args[:2] == ["state", "push"]:
            os.kill(os.getpid(), signal.SIGINT)
            return subprocess.CompletedProcess(
                ["terraform", *args], 1, "", "Failed to persist state: HTTP error: 500"
            )
        return None

    fake.on_call = interrupt_and_fail_push
    previous = signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        with pytest.raises(KeyboardInterrupt):
            runner.initialize(tmp_path, spec)
    finally:
        restored = signal.getsignal(signal.SIGINT)
        signal.signal(signal.SIGINT, previous)

    captured = capsys.readouterr()
    assert restored is signal.default_int_handler
    assert errored.read_bytes() == original
    assert "press ctrl-c again" not in captured.err.lower()
    assert "stop it at once" not in captured.err.lower()


# ---------------------------------------------------------------------------
# Promise 5 (guard test): with no errored.tfstate, nothing changes
# ---------------------------------------------------------------------------


def test_without_errored_state_no_extra_calls_or_output(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Promise 5 (guard): absent errored.tfstate, every runner call behaves identically."""
    spec, runner, fake = prepare_cloud("gcp", tmp_path)
    (tmp_path / "main.tf").write_text(
        'resource "aws_eks_cluster" "arena" {}\n', encoding="utf-8"
    )
    (tmp_path / PLAN_FILE).write_text("plan", encoding="utf-8")

    runner.initialize(tmp_path, spec)
    runner.initialize_without_backend(tmp_path)
    runner.plan(tmp_path)
    runner.apply(tmp_path)
    runner.apply_targets(tmp_path, ("aws_eks_cluster.arena",))
    runner.destroy(tmp_path)
    runner.state_list(tmp_path)
    runner.state_rm(tmp_path, "aws_iam_role.node")
    runner.state_attributes(tmp_path)
    runner.terraform_output(tmp_path, "cluster_name")
    runner.terraform_outputs(tmp_path)

    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == ""
    assert [call.args[:2] for call in fake.calls] == [
        ["init", "-input=false"],
        ["init", "-input=false"],
        ["plan", "-input=false"],
        ["apply", "-input=false"],
        ["apply", "-input=false"],
        ["destroy", "-input=false"],
        ["state", "list"],
        ["state", "rm"],
        ["state", "pull"],
        ["output", "-json"],
        ["output", "-json"],
    ]


# ---------------------------------------------------------------------------
# Promise 6: failed state change leaving errored.tfstate tells user to repeat
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("operation", "failing_verb", "expected_error"),
    [
        ("apply", "apply", TerraformApplyError),
        ("apply_targets", "apply", click.ClickException),
        ("destroy_all", "destroy", click.ClickException),
        ("adopt_resources", "import", click.ClickException),
        ("state_rm", "state", click.ClickException),
    ],
)
def test_failed_state_change_leaving_errored_state_tells_user_to_repeat_command(
    tmp_path: Path,
    operation: str,
    failing_verb: str,
    expected_error: type[click.ClickException],
) -> None:
    """Promise 6: when a state change fails and writes errored.tfstate, explain repeat saves it first."""

    def fail_leaving_errored(
        args: list[str], cwd: Path
    ) -> subprocess.CompletedProcess[str] | None:
        if args[0] == failing_verb and args[:2] != ["state", "list"]:
            write_errored_state(cwd, make_state(value=SECRET_SENTINEL))
            return subprocess.CompletedProcess(
                ["terraform", *args], 1, stdout="", stderr="Failed to save state"
            )
        return None

    fake = FakeTerraform(on_call=fail_leaving_errored)
    runner = TerraformRunner(run=fake)

    with pytest.raises(expected_error) as caught:
        invoke_state_path(runner, tmp_path, operation)

    assert (tmp_path / "errored.tfstate").is_file()
    assert_state_change_failure_message(caught.value.message)
    assert SECRET_SENTINEL not in caught.value.message


def test_failed_state_change_without_errored_state_does_not_mention_unsaved_state_file(
    tmp_path: Path,
) -> None:
    """Promise 6 guard: when no errored.tfstate is left, the error stays unchanged."""

    def fail_cleanly(
        args: list[str], _cwd: Path
    ) -> subprocess.CompletedProcess[str] | None:
        if args[0] == "apply":
            return subprocess.CompletedProcess(
                ["terraform", *args], 1, stdout="", stderr=""
            )
        return None

    runner = TerraformRunner(run=FakeTerraform(on_call=fail_cleanly))

    with pytest.raises(TerraformApplyError) as caught:
        runner.apply(tmp_path)

    assert "errored.tfstate" not in caught.value.message
    assert "saves the state first" not in caught.value.message.lower()


# ---------------------------------------------------------------------------
# Promise 7: errored.tfstate contents never appear in output, errors or logs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "scenario",
    [
        "case-A-push-succeeds",
        "case-B-already-covered",
        "case-C-diverged",
        "case-D-pull-fails",
        "case-D-corrupt-file",
        "case-D-push-fails",
        "M3-locked",
        "state-change-leaves-file",
    ],
)
def test_errored_state_contents_never_appear_in_output_errors_or_logs(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
    scenario: str,
) -> None:
    """Promise 7: secrets inside errored.tfstate never appear in stdout, stderr, errors, or logs."""
    caplog.set_level(logging.DEBUG)
    spec, runner, fake = prepare_cloud("gcp", tmp_path)
    secret_state = make_state(serial=2, value=SECRET_SENTINEL, resources=[R_CLUSTER_A])
    error_text = ""

    if scenario == "case-A-push-succeeds":
        write_errored_state(tmp_path, secret_state)
        runner.initialize(tmp_path, spec)
    elif scenario == "case-B-already-covered":
        write_errored_state(tmp_path, secret_state)
        fake.pull_stdout = json.dumps(
            make_state(serial=3, lineage=OTHER_LINEAGE, resources=[R_CLUSTER_A])
        )
        runner.initialize(tmp_path, spec)
    elif scenario == "case-C-diverged":
        write_errored_state(tmp_path, secret_state)
        fake.pull_stdout = json.dumps(make_state(serial=2, resources=[R_PAID_B]))
        with pytest.raises(click.ClickException) as caught:
            runner.initialize(tmp_path, spec)
        error_text = caught.value.message
    elif scenario == "case-D-pull-fails":
        write_errored_state(tmp_path, secret_state)
        fake.pull_rc = 1
        fake.pull_stdout = ""
        fake.pull_stderr = "Failed to load state: connection refused"
        with pytest.raises(click.ClickException) as caught:
            runner.initialize(tmp_path, spec)
        error_text = caught.value.message
    elif scenario == "case-D-corrupt-file":
        write_errored_state(tmp_path, f"corrupt {{{SECRET_SENTINEL}}}")
        with pytest.raises(click.ClickException) as caught:
            runner.initialize(tmp_path, spec)
        error_text = caught.value.message
    elif scenario == "case-D-push-fails":
        write_errored_state(tmp_path, secret_state)
        fake.push_rc = 1
        fake.push_stderr = "Failed to persist state: dial tcp: connection refused"
        with pytest.raises(click.ClickException) as caught:
            runner.initialize(tmp_path, spec)
        error_text = caught.value.message
    elif scenario == "M3-locked":
        write_errored_state(tmp_path, secret_state)
        fake.push_rc = 1
        fake.push_stderr = LOCK_STDERR
        with pytest.raises(click.ClickException) as caught:
            runner.initialize(tmp_path, spec)
        error_text = caught.value.message
    elif scenario == "state-change-leaves-file":

        def leave_secret(
            args: list[str], cwd: Path
        ) -> subprocess.CompletedProcess[str] | None:
            if args[0] == "apply":
                write_errored_state(cwd, secret_state)
                return subprocess.CompletedProcess(
                    ["terraform", *args], 1, stdout="", stderr="Failed to save state"
                )
            return None

        fake.on_call = leave_secret
        with pytest.raises(TerraformApplyError) as caught:
            runner.apply(tmp_path)
        error_text = caught.value.message

    captured = capsys.readouterr()
    combined = f"{captured.out}\n{captured.err}\n{caplog.text}\n{error_text}"
    assert SECRET_SENTINEL not in combined


# ---------------------------------------------------------------------------
# Promise 8: errored.tfstate left by an earlier stage of the same command
# ---------------------------------------------------------------------------


def test_errored_state_left_by_earlier_stage_is_recovered_before_later_stage(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Promise 8: a file left by stage 1 is pulled and pushed before stage 2 runs."""
    spec, runner, fake = prepare_cloud("aws", tmp_path)

    def stage_one_leaves_file(
        args: list[str], cwd: Path
    ) -> subprocess.CompletedProcess[str] | None:
        if args[0] == "apply" and any(a.startswith("-target=") for a in args):
            write_errored_state(cwd, make_state(serial=2))
            return subprocess.CompletedProcess(["terraform", *args], 0, "", "")
        return None

    fake.on_call = stage_one_leaves_file
    runner.initialize(tmp_path, spec)
    runner.apply_targets(tmp_path, ("aws_eks_cluster.arena",))
    assert (tmp_path / "errored.tfstate").is_file()
    capsys.readouterr()

    runner.plan(tmp_path)
    out = capsys.readouterr().out

    assert not (tmp_path / "errored.tfstate").exists()
    assert_saved_notice(out)
    assert [call.args[:2] for call in fake.calls] == [
        ["init", "-input=false"],
        ["apply", "-input=false"],
        ["state", "pull"],
        ["state", "push"],
        ["plan", "-input=false"],
    ]
    assert_state_push_args(fake.calls[3].args)


def test_mid_command_errored_state_between_imports_is_recovered_before_next_import(
    tmp_path: Path,
) -> None:
    """Promise 8: inside adopt_resources, a file left by import 1 is recovered before import 2."""
    (tmp_path / "main.tf").write_text(
        'resource "aws_eks_cluster" "a" {}\nresource "aws_eks_cluster" "b" {}\n',
        encoding="utf-8",
    )

    def first_import_leaves_file(
        args: list[str], cwd: Path
    ) -> subprocess.CompletedProcess[str] | None:
        if args[:1] == ["import"] and "aws_eks_cluster.a" in args:
            write_errored_state(cwd, make_state(serial=2))
            return subprocess.CompletedProcess(["terraform", *args], 0, "", "")
        return None

    fake = FakeTerraform(state_list_stdout="", on_call=first_import_leaves_file)
    runner = TerraformRunner(run=fake)

    runner.adopt_resources(
        tmp_path,
        {"aws_eks_cluster.a": "id-a", "aws_eks_cluster.b": "id-b"},
    )

    assert not (tmp_path / "errored.tfstate").exists()
    verbs = [call.args[:2] for call in fake.calls]
    pull_index = verbs.index(["state", "pull"])
    push_index = verbs.index(["state", "push"])
    import_a = next(
        i for i, call in enumerate(fake.calls) if "aws_eks_cluster.a" in call.args
    )
    import_b = next(
        i for i, call in enumerate(fake.calls) if "aws_eks_cluster.b" in call.args
    )
    assert import_a < pull_index < push_index < import_b


def test_failed_mid_command_recovery_stops_before_later_stage(
    tmp_path: Path,
) -> None:
    """Promise 8 + Case D: if pushing stage 1's file fails, stage 2 never runs."""
    reason = "Failed to persist state: HTTP error: 500"
    spec, runner, fake = prepare_cloud("gcp", tmp_path)
    fake.push_rc = 1
    fake.push_stderr = reason

    def stage_one_leaves_file(
        args: list[str], cwd: Path
    ) -> subprocess.CompletedProcess[str] | None:
        if args[0] == "destroy" and any(a.startswith("-target=") for a in args):
            write_errored_state(cwd, make_state(serial=3))
            return subprocess.CompletedProcess(["terraform", *args], 0, "", "")
        return None

    fake.on_call = stage_one_leaves_file
    runner.initialize(tmp_path, spec)
    runner.destroy(tmp_path, exclude=("aws_eks_cluster.arena",))
    assert (tmp_path / "errored.tfstate").is_file()

    with pytest.raises(click.ClickException) as caught:
        runner.destroy(tmp_path, only=("aws_iam_role.node",))

    assert (tmp_path / "errored.tfstate").is_file()
    assert_push_failure_message(caught.value.message, reason)
    assert fake.calls[-1].args[:2] == ["state", "push"]


# ---------------------------------------------------------------------------
# Promise 9: four-cloud parity across Cases A, B (M1), C (H1), and D
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cloud_name", ["aws", "gcp", "nebius", "azure"])
@pytest.mark.parametrize(
    "case",
    ["A", "B-M1", "C-H1", "D-pull-fail", "D-push-fail"],
)
def test_all_four_clouds_follow_cases_a_through_d_with_cloud_env(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    cloud_name: str,
    case: str,
) -> None:
    """Promise 9: Cases A, B (M1), C (H1), and D behave identically across all four clouds."""
    spec, runner, fake = prepare_cloud(cloud_name, tmp_path)
    if case == "A":
        errored = write_errored_state(
            tmp_path, make_state(serial=2, resources=[R_NET, R_CLUSTER_A])
        )
        fake.pull_stdout = json.dumps(make_state(serial=1, resources=[R_NET]))
        runner.initialize(tmp_path, spec)
        out = capsys.readouterr().out
        runner.state_list(tmp_path)
        assert [call.args[:2] for call in fake.calls] == [
            ["init", "-input=false"],
            ["state", "pull"],
            ["state", "push"],
            ["state", "list"],
        ]
        assert_state_push_args(fake.calls[2].args)
        assert_cloud_env(cloud_name, fake.calls[1].env)
        assert_cloud_env(cloud_name, fake.calls[2].env)
        assert not errored.exists()
        assert_saved_notice(out)
        return

    if case == "B-M1":
        errored = write_errored_state(
            tmp_path, make_state(serial=1, lineage=LINEAGE, resources=[R_NET])
        )
        fake.pull_stdout = json.dumps(
            make_state(serial=1, lineage=OTHER_LINEAGE, resources=[R_NET])
        )
        runner.initialize(tmp_path, spec)
        out = capsys.readouterr().out
        runner.state_list(tmp_path)
        assert [call.args[:2] for call in fake.calls] == [
            ["init", "-input=false"],
            ["state", "pull"],
            ["state", "list"],
        ]
        assert_cloud_env(cloud_name, fake.calls[1].env)
        assert not errored.exists()
        assert_already_covered_notice(out)
        return

    if case == "C-H1":
        errored = write_errored_state(
            tmp_path,
            make_state(serial=3, resources=[R_NET, R_CLUSTER_A, R_AFTER_A]),
        )
        fake.pull_stdout = json.dumps(make_state(serial=2, resources=[R_NET, R_PAID_B]))
        original = errored.read_bytes()
        with pytest.raises(click.ClickException) as caught:
            runner.initialize(tmp_path, spec)
        assert errored.read_bytes() == original
        assert [call.args[:2] for call in fake.calls] == [
            ["init", "-input=false"],
            ["state", "pull"],
        ]
        assert_cloud_env(cloud_name, fake.calls[1].env)
        assert_diverged_message(caught.value.message)
        return

    errored = write_errored_state(tmp_path, make_state(serial=2, resources=[R_NET]))
    original = errored.read_bytes()
    reason = "Failed to persist state: AccessDenied"
    if case == "D-pull-fail":
        fake.pull_rc = 1
        fake.pull_stdout = ""
        fake.pull_stderr = reason
        expected_verbs = [["init", "-input=false"], ["state", "pull"]]
    else:
        fake.push_rc = 1
        fake.push_stderr = reason
        expected_verbs = [["init", "-input=false"]] + [
            ["state", "pull"],
            ["state", "push"],
        ] * 2

    with pytest.raises(click.ClickException) as caught:
        runner.initialize(tmp_path, spec)

    assert errored.read_bytes() == original
    assert [call.args[:2] for call in fake.calls] == expected_verbs
    for call in fake.calls[1:]:
        assert_cloud_env(cloud_name, call.env)
    assert_push_failure_message(caught.value.message, reason)


@pytest.mark.parametrize("saved_serial", [None, 0, 5, 90])
def test_push_sends_only_a_serial_adjusted_copy_on_stdin(
    tmp_path: Path, saved_serial: int | None
) -> None:
    """Use the compared serial plus one, even if the file is many saves ahead."""
    local = make_state(serial=45, value=SECRET_SENTINEL, resources=[R_NET, R_CLUSTER_A])
    local["outputs"]["serial"] = {"value": 45, "type": "number"}
    path = write_errored_state(tmp_path, local)
    original = path.read_bytes()

    def inspect_push(args: list[str], cwd: Path) -> None:
        if args[:2] == ["state", "push"]:
            assert path.read_bytes() == original
            assert list(cwd.iterdir()) == [path]

    saved = (
        ""
        if saved_serial is None
        else json.dumps(make_state(serial=saved_serial, resources=[R_NET]))
    )
    fake = FakeTerraform(pull_stdout=saved, on_call=inspect_push)
    TerraformRunner(run=fake).state_list(tmp_path)

    push = fake.calls[1]
    assert_state_push_args(push.args)
    assert isinstance(push.stdin, str)
    assert json.loads(push.stdin) == {**local, "serial": (saved_serial or 0) + 1}
    assert not list(tmp_path.iterdir())
    assert all(call.stdin is None for call in (fake.calls[0], fake.calls[2]))


@pytest.mark.parametrize("bad_serial", [None, True, -1, 1.5, "1"])
def test_unusable_saved_serial_cannot_authorize_a_push(
    tmp_path: Path, bad_serial: object
) -> None:
    """An unreadable serial cannot be treated as an empty backend."""
    saved = empty_state()
    saved["serial"] = bad_serial
    fake = FakeTerraform(pull_stdout=json.dumps(saved))
    path = write_errored_state(tmp_path, make_state())
    original = path.read_bytes()
    with pytest.raises(click.ClickException) as caught:
        TerraformRunner(run=fake).state_list(tmp_path)
    assert_push_failure_message(caught.value.message, "serial")
    assert [call.args[:2] for call in fake.calls] == [["state", "pull"]]
    assert path.read_bytes() == original


@pytest.mark.parametrize("first_save", [True, False])
def test_save_between_pull_and_push_preserves_both_sides(
    tmp_path: Path, first_save: bool
) -> None:
    """A competing save during recovery turns a refused push into a conflict."""
    local = make_state(serial=7, resources=[R_NET, R_CLUSTER_A])
    path = write_errored_state(tmp_path, local)
    original = path.read_bytes()
    saved = "" if first_save else json.dumps(make_state(serial=1, resources=[R_NET]))
    fake = FakeTerraform(pull_stdout=saved, push_rc=1, push_stderr="State changed")

    def competing_save(args: list[str], _cwd: Path) -> None:
        if args[:2] == ["state", "push"]:
            fake.pull_stdout = json.dumps(
                make_state(
                    serial=1 if first_save else 2,
                    lineage=OTHER_LINEAGE if first_save else LINEAGE,
                    resources=[R_PAID_B] if first_save else [R_NET, R_PAID_B],
                )
            )

    fake.on_call = competing_save
    with pytest.raises(click.ClickException) as caught:
        TerraformRunner(run=fake).state_list(tmp_path)
    assert_diverged_message(caught.value.message)
    assert [call.args[:2] for call in fake.calls] == [
        ["state", "pull"],
        ["state", "push"],
        ["state", "pull"],
    ]
    payload = fake.calls[1].stdin
    assert isinstance(payload, str)
    assert json.loads(payload) == {**local, "serial": 1 if first_save else 2}
    assert path.read_bytes() == original
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("outcome", ["covered", "saved", "refused"])
def test_refused_push_recompares_once_before_continuing_or_stopping(
    tmp_path: Path, outcome: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """A second push, if needed, must use the fresh snapshot's serial."""
    local = make_state(serial=10, resources=[R_NET, R_CLUSTER_A], value=SECRET_SENTINEL)
    path = write_errored_state(tmp_path, local)
    original = path.read_bytes()
    fake = FakeTerraform(
        pull_stdout=json.dumps(make_state(serial=1, resources=[R_NET]))
    )
    attempts = []

    def refuse_push(
        args: list[str], cwd: Path
    ) -> subprocess.CompletedProcess[str] | None:
        if args[:2] != ["state", "push"]:
            return None
        assert path.read_bytes() == original
        assert list(cwd.iterdir()) == [path]
        payload = fake.calls[-1].stdin
        assert isinstance(payload, str)
        attempts.append(json.loads(payload))
        if len(attempts) == 1:
            fake.pull_stdout = json.dumps(
                local
                if outcome == "covered"
                else make_state(serial=4, resources=[R_NET])
            )
            return subprocess.CompletedProcess(args, 1, "", "First refusal")
        if outcome == "refused":
            return subprocess.CompletedProcess(args, 1, "", "Second refusal")
        return None

    fake.on_call = refuse_push
    runner = TerraformRunner(run=fake)
    if outcome == "refused":
        with pytest.raises(click.ClickException) as caught:
            runner.state_list(tmp_path)
        assert_push_failure_message(caught.value.message, "Second refusal")
        assert path.read_bytes() == original
        assert list(tmp_path.iterdir()) == [path]
        assert all(call.args[:2] != ["state", "list"] for call in fake.calls)
    else:
        runner.state_list(tmp_path)
        assert not list(tmp_path.iterdir())
        notice = capsys.readouterr().out
        if outcome == "covered":
            assert_already_covered_notice(notice)
        else:
            assert_saved_notice(notice)
    assert sum(call.args[:2] == ["state", "pull"] for call in fake.calls) == 2
    assert attempts == [
        {**local, "serial": serial}
        for serial in ([2] if outcome == "covered" else [2, 5])
    ]
