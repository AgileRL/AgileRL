# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""An AWS cluster Arena creates has a default StorageClass, so the
provisioner's state volume binds, and destroy releases those volumes first.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import pytest
import yaml

from agilerl.byoc.provisioning.providers.aws import filesystem
from agilerl.byoc.provisioning.providers.aws.filesystem import (
    ensure_default_storage_class,
    release_volumes,
)


@pytest.fixture(autouse=True)
def kubectl(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(filesystem, "require_kubectl", lambda: None)


def test_the_default_storage_class_is_gp3_on_the_ebs_csi_driver(
    tmp_path: Path,
) -> None:
    applied: list[dict] = []

    def run(argv: list[str], input: str, **_: object) -> subprocess.CompletedProcess:
        applied.extend(yaml.safe_load_all(input))
        return subprocess.CompletedProcess(argv, 0, "", "")

    ensure_default_storage_class(tmp_path / "kubeconfig", run)

    [storage_class] = applied
    assert storage_class["kind"] == "StorageClass"
    assert (
        storage_class["metadata"]["annotations"][
            "storageclass.kubernetes.io/is-default-class"
        ]
        == "true"
    )
    assert storage_class["provisioner"] == "ebs.csi.aws.com"
    assert storage_class["parameters"]["type"] == "gp3"


@dataclass
class FakeCluster:
    """Volume claims as (namespace, EBS volume); a kept volume outlives its claim."""

    claims: list[tuple[str, str]]
    kept: set[str] = field(default_factory=set)
    deleted: list[str] = field(default_factory=list)

    def __call__(self, argv: list[str], **_: object) -> subprocess.CompletedProcess:
        args = argv[1:]
        if args[:2] == ["get", "pvc"]:
            return self._out("".join(f"{ns}   {pv}\n" for ns, pv in self.claims))
        if args[:2] == ["delete", "namespace"]:
            gone = set(args[2 : args.index("--wait=true")])
            self.deleted.extend(sorted(gone))
            self.claims = [(ns, pv) for ns, pv in self.claims if ns not in gone]
            return self._out("")
        if args[:3] == ["delete", "pvc", "--all"]:
            namespace = args[args.index("--namespace") + 1]
            self.deleted.append(f"claims in {namespace}")
            self.claims = [(ns, pv) for ns, pv in self.claims if ns != namespace]
            return self._out("")
        volumes = {pv for _, pv in self.claims} | self.kept
        if args[:2] == ["wait", "--for=delete"]:
            return self._out("", 1 if volumes else 0)
        if args[0] == "get" and args[1].startswith("pv/"):
            asked = {arg.removeprefix("pv/") for arg in args if arg.startswith("pv/")}
            return self._out(
                "".join(f"ebs.csi.aws.com   {pv}\n" for pv in sorted(volumes & asked))
            )
        msg = f"unexpected kubectl call: {args}"
        raise AssertionError(msg)

    @staticmethod
    def _out(stdout: str, code: int = 0) -> subprocess.CompletedProcess:
        return subprocess.CompletedProcess([], code, stdout=stdout, stderr="")


def test_destroy_deletes_its_own_namespaces_and_only_the_claims_in_built_in_ones(
    tmp_path: Path,
) -> None:
    cluster = FakeCluster(claims=[("arena", "vol-0a"), ("default", "vol-0b")])

    release_volumes(tmp_path / "kubeconfig", cluster)

    assert cluster.deleted == ["claims in default", "arena"]


def test_destroy_says_nothing_once_every_volume_is_released(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    release_volumes(tmp_path / "kubeconfig", FakeCluster(claims=[("arena", "vol-0a")]))

    assert capsys.readouterr().err == ""


def test_destroy_names_a_volume_that_outlives_its_claim(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cluster = FakeCluster(claims=[("arena", "vol-0a")], kept={"vol-0a"})

    release_volumes(tmp_path / "kubeconfig", cluster)

    assert "vol-0a" in capsys.readouterr().err


def test_destroy_goes_on_when_the_cluster_cannot_be_reached(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def unreachable(argv: list[str], **_: object) -> subprocess.CompletedProcess:
        return subprocess.CompletedProcess(argv, 1, stdout="", stderr="no route")

    release_volumes(tmp_path / "kubeconfig", unreachable)

    assert "remain after deletion" in capsys.readouterr().err
