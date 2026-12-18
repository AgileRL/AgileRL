# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""An AWS cluster gets CoreDNS before the add-ons that need DNS, such as the
EBS CSI driver, and Terraform adopts a CoreDNS add-on made before it managed one.
"""

from __future__ import annotations

import re
import subprocess
from collections.abc import Callable
from pathlib import Path

import click
import pytest

from agilerl.byoc.provisioning.providers.aws import terraform as aws_terraform
from agilerl.byoc.provisioning.providers.aws.terraform import coredns_import_ids
from agilerl.byoc.provisioning.terraform import TerraformRunner
from agilerl.byoc.provisioning.terraform_modules import (
    __path__ as terraform_modules_path,
)

AWS_MAIN = Path(terraform_modules_path[0]) / "aws" / "main.tf"


@pytest.fixture(autouse=True)
def aws_cli(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(aws_terraform, "resolve_aws_executable", lambda: "aws")


def resource_block(text: str, kind: str, name: str) -> str:
    """Resource ``kind.name`` in ``text``, up to the next top-level resource."""
    for block in re.split(r"(?m)^(?=resource\s)", text):
        if re.match(rf'resource\s+"{kind}"\s+"{name}"', block):
            return block
    msg = f"{kind}.{name} is not in the module"
    raise AssertionError(msg)


def depends_on(block: str) -> set[str]:
    match = re.search(r"depends_on\s*=\s*\[([^\]]*)\]", block)
    assert match, "the resource has no depends_on"
    return {address.strip() for address in match.group(1).split(",") if address.strip()}


@pytest.mark.parametrize("add_on", ["ebs_csi", "efs_csi"])
def test_csi_add_ons_wait_for_coredns(add_on: str) -> None:
    text = AWS_MAIN.read_text(encoding="utf-8")
    assert "aws_eks_addon.coredns" in depends_on(
        resource_block(text, "aws_eks_addon", add_on)
    )


def test_coredns_is_an_add_on_created_once_nodes_join() -> None:
    block = resource_block(
        AWS_MAIN.read_text(encoding="utf-8"), "aws_eks_addon", "coredns"
    )
    assert "aws_eks_node_group.arena" in depends_on(block)


def describe(code: int, stderr: str = "") -> Callable[..., subprocess.CompletedProcess]:
    def run(argv: list[str], **_: object) -> subprocess.CompletedProcess:
        assert argv[:3] == ["aws", "eks", "describe-addon"]
        return subprocess.CompletedProcess(argv, code, stdout="", stderr=stderr)

    return run


def test_terraform_adopts_a_coredns_add_on_made_outside_it() -> None:
    ids = coredns_import_ids("arena-a", "eu-west-2", run=describe(0))
    assert ids == {"aws_eks_addon.coredns": "arena-a:coredns"}


def test_a_new_cluster_has_no_coredns_add_on_to_adopt() -> None:
    missing = (
        "An error occurred (ResourceNotFoundException) when calling the "
        "DescribeAddon operation: No cluster found for name: arena-a."
    )
    assert coredns_import_ids("arena-a", "eu-west-2", run=describe(254, missing)) == {}


def test_a_failed_add_on_lookup_stops_the_create() -> None:
    denied = "An error occurred (AccessDeniedException) when calling DescribeAddon"
    with pytest.raises(click.ClickException, match="AccessDeniedException"):
        coredns_import_ids("arena-a", "eu-west-2", run=describe(254, denied))


def terraform_with_state(state: tuple[str, ...], calls: list[list[str]]) -> object:
    def run(argv: list[str], **_: object) -> subprocess.CompletedProcess:
        calls.append(argv[1:])
        stdout = "\n".join(state) if argv[1:3] == ["state", "list"] else ""
        return subprocess.CompletedProcess(argv, 0, stdout=stdout, stderr="")

    return run


def test_terraform_imports_a_resource_the_module_declares_and_state_lacks(
    tmp_path: Path,
) -> None:
    (tmp_path / "main.tf").write_text(
        'resource "aws_eks_addon" "coredns" {\n}\n', encoding="utf-8"
    )
    calls: list[list[str]] = []
    runner = TerraformRunner(
        run=terraform_with_state(("aws_eks_cluster.arena",), calls)
    )

    runner.adopt_resources(tmp_path, {"aws_eks_addon.coredns": "arena-a:coredns"})

    assert calls[-1] == [
        "import",
        "-input=false",
        "aws_eks_addon.coredns",
        "arena-a:coredns",
    ]


@pytest.mark.parametrize(
    ("module", "state"),
    [
        ('resource "aws_eks_addon" "ebs_csi" {\n}\n', ()),
        ('resource "aws_eks_addon" "coredns" {\n}\n', ("aws_eks_addon.coredns",)),
    ],
    ids=["an older module without it", "already in state"],
)
def test_terraform_imports_nothing_the_module_lacks_or_state_holds(
    tmp_path: Path, module: str, state: tuple[str, ...]
) -> None:
    (tmp_path / "main.tf").write_text(module, encoding="utf-8")
    calls: list[list[str]] = []
    runner = TerraformRunner(run=terraform_with_state(state, calls))

    runner.adopt_resources(tmp_path, {"aws_eks_addon.coredns": "arena-a:coredns"})

    assert not any(call[0] == "import" for call in calls), calls
