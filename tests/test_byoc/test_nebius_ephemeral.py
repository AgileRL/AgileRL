# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""``arena clusters create`` on Nebius makes the provisioner's service account
in a project, whether the Nebius CLI profile's parent is a project or the tenant.
"""

from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import dataclass, field
from typing import Any

import pytest

from agilerl.byoc.provisioning.providers.nebius.ephemeral import (
    PROVISIONER_SERVICE_ACCOUNT,
    ensure_ephemeral_regions,
)
from agilerl.byoc.provisioning.spec import ClusterSpec

from .test_provisioned_cluster_spec import NEBIUS_SPEC

SPEC = ClusterSpec.from_dict(NEBIUS_SPEC)
TENANT = SPEC.nebius_cloud().tenant_id
CLUSTER_PROJECT = "project-cluster"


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


@pytest.fixture(autouse=True)
def nebius_cli(monkeypatch: pytest.MonkeyPatch) -> None:
    """Any existing file stands in for the Nebius CLI; the fake runner answers."""
    monkeypatch.setenv("NEBIUS_CLI", sys.executable)


def provisioner_parents(tenant: FakeTenant) -> list[str]:
    return [
        parent
        for kind, parent, name in tenant.created
        if kind == "service-account" and name == PROVISIONER_SERVICE_ACCOUNT
    ]


def test_a_tenant_profile_makes_the_provisioner_in_the_cluster_project() -> None:
    tenant = FakeTenant(profile_parent=TENANT)

    ensure_ephemeral_regions(SPEC, run=tenant)

    assert provisioner_parents(tenant) == [CLUSTER_PROJECT]


def test_a_second_run_from_a_tenant_profile_finds_the_provisioner_it_made() -> None:
    tenant = FakeTenant(profile_parent=TENANT)
    ensure_ephemeral_regions(SPEC, run=tenant)

    ensure_ephemeral_regions(SPEC, run=tenant)

    assert provisioner_parents(tenant) == [CLUSTER_PROJECT]


def test_a_project_profile_finds_the_provisioner_already_in_that_project() -> None:
    tenant = FakeTenant(profile_parent="project-own")
    tenant.resources[("service-account", "project-own")] = [
        {"metadata": {"id": "serviceaccount-own", "name": PROVISIONER_SERVICE_ACCOUNT}}
    ]

    ensure_ephemeral_regions(SPEC, run=tenant)

    assert provisioner_parents(tenant) == []


def test_region_projects_are_named_by_the_spec_name_prefix() -> None:
    tenant = FakeTenant(profile_parent=TENANT)

    ensure_ephemeral_regions(SPEC, run=tenant)

    projects = [name for kind, _, name in tenant.created if kind == "project"]
    assert projects == ["byoc-c3d4-eu-west1"]
