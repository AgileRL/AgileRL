# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""``arena clusters create`` on Nebius checks the tenant's region quotas first.

Each test fakes the Nebius CLI's ``quotas quota-allowance get-by-name`` answers.
"""

from __future__ import annotations

import json
import re
import subprocess
import threading
from dataclasses import replace
from importlib.resources import files

import click
import pytest

from agilerl.byoc.provisioning.providers.nebius import terraform as nebius_terraform
from agilerl.byoc.provisioning.spec import ClusterSpec

from .test_provisioned_cluster_spec import NEBIUS_SPEC

NEBIUS = ClusterSpec.from_dict(NEBIUS_SPEC)
GIB = 1024**3
TIB = 1024 * GIB
# A new tenant's quotas in a region where nothing runs yet.
FRESH_TENANT = {
    "mk8s.cluster.count": (2, 0, "count"),
    "compute.instance.non-gpu.vcpu": (14, 0, "count"),
    "compute.disk.size.network-ssd": (4 * TIB, 0, "byte"),
    "storage.bucket.size.standard": (TIB, 0, "byte"),
    "iam.storageaccesspolicy.count": (10, 0, "count"),
}


@pytest.fixture(autouse=True)
def nebius_on_path(monkeypatch: pytest.MonkeyPatch) -> None:
    """Find a ``nebius`` CLI whether or not one is installed."""
    monkeypatch.setattr(
        nebius_terraform, "_nebius_cmd", lambda *args: ["nebius", *args]
    )


def fake_nebius(
    quotas: dict[str, tuple[int, int, str]], asked: list[tuple[str, str]]
) -> nebius_terraform.NebiusRun:
    """A Nebius CLI that answers quota lookups from *quotas* (limit, usage, unit)."""

    def run(argv: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        name = argv[argv.index("--name") + 1]
        region = argv[argv.index("--region") + 1]
        asked.append((name, region))
        if name not in quotas:
            return subprocess.CompletedProcess(argv, 1, "", "code = NotFound")
        limit, usage, unit = quotas[name]
        status: dict[str, str] = {"unit": unit}
        # Nebius leaves usage out while nothing uses the quota.
        if usage:
            status["usage"] = str(usage)
        payload = {"spec": {"limit": str(limit), "region": region}, "status": status}
        return subprocess.CompletedProcess(argv, 0, json.dumps(payload), "")

    return run


def check(quotas: dict[str, tuple[int, int, str]]) -> list[tuple[str, str]]:
    asked: list[tuple[str, str]] = []
    nebius_terraform.require_region_quotas(NEBIUS, run=fake_nebius(quotas, asked))
    return asked


class TestRegionQuotas:
    def test_a_new_tenant_fits_the_default_cluster(self) -> None:
        asked = check(FRESH_TENANT)

        assert sorted(asked) == sorted((name, "eu-west1") for name in FRESH_TENANT)

    def test_the_allowances_are_read_at_the_same_time(self) -> None:
        together = threading.Barrier(len(FRESH_TENANT), timeout=10)
        answer = fake_nebius(FRESH_TENANT, [])

        def run(argv: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
            together.wait()
            return answer(argv, **kwargs)

        nebius_terraform.require_region_quotas(NEBIUS, run=run)

    def test_the_default_buckets_fit_the_default_storage_quota(self) -> None:
        defaults = json.loads(
            files("agilerl.byoc.provisioning")
            .joinpath("cluster_defaults.json")
            .read_text(encoding="utf-8")
        )

        assert defaults["object_storage_gib"] * GIB + GIB <= TIB

    def test_a_used_cluster_count_names_the_quota_and_region(self) -> None:
        quotas = {**FRESH_TENANT, "mk8s.cluster.count": (2, 2, "count")}

        with pytest.raises(click.ClickException) as raised:
            check(quotas)

        message = raised.value.message
        assert "mk8s.cluster.count in eu-west1: requires 1, 0 available of 2" in message
        assert "Nothing was created" in message
        assert "vcpu" not in message

    def test_zero_vcpu_quota_stops_before_the_node_group(self) -> None:
        quotas = {**FRESH_TENANT, "compute.instance.non-gpu.vcpu": (0, 0, "count")}

        with pytest.raises(
            click.ClickException,
            match=re.escape(
                "compute.instance.non-gpu.vcpu in eu-west1: requires 4, 0 available of 0"
            ),
        ):
            check(quotas)

    def test_storage_short_by_other_buckets_is_shown_in_gib(self) -> None:
        quotas = {
            **FRESH_TENANT,
            "storage.bucket.size.standard": (TIB, 128 * GIB, "byte"),
        }

        with pytest.raises(
            click.ClickException,
            match=re.escape(
                "storage.bucket.size.standard in eu-west1: requires 1001 GiB, "
                "896 GiB available of 1024 GiB"
            ),
        ):
            check(quotas)

    def test_bucket_policies_need_two_free_storage_access_policies(self) -> None:
        quotas = {**FRESH_TENANT, "iam.storageaccesspolicy.count": (10, 9, "count")}

        with pytest.raises(
            click.ClickException,
            match=re.escape(
                "iam.storageaccesspolicy.count in eu-west1: requires 2, 1 available of 10"
            ),
        ):
            check(quotas)

    def test_every_short_quota_is_listed_at_once(self) -> None:
        quotas = {
            **FRESH_TENANT,
            "mk8s.cluster.count": (0, 0, "count"),
            "compute.disk.size.network-ssd": (100 * GIB, 0, "byte"),
        }

        with pytest.raises(click.ClickException) as raised:
            check(quotas)

        message = raised.value.message
        assert "mk8s.cluster.count in eu-west1" in message
        assert "compute.disk.size.network-ssd in eu-west1: requires 186 GiB" in message

    def test_a_quota_nebius_has_no_allowance_for_is_not_checked(self) -> None:
        quotas = dict(FRESH_TENANT)
        del quotas["compute.disk.size.network-ssd"]

        asked = check(quotas)

        assert ("compute.disk.size.network-ssd", "eu-west1") in asked

    def test_a_shared_filesystem_needs_its_filesystem_quota(self) -> None:
        cloud = NEBIUS.nebius_cloud()
        spec = replace(
            NEBIUS,
            nebius=replace(
                cloud,
                shared_filesystem=replace(cloud.shared_filesystem, provision=True),
            ),
        )
        quotas = {
            **FRESH_TENANT,
            "compute.filesystem.size.network-ssd": (100 * GIB, 0, "byte"),
        }

        with pytest.raises(
            click.ClickException,
            match=re.escape(
                "compute.filesystem.size.network-ssd in eu-west1: requires 256 GiB"
            ),
        ):
            nebius_terraform.require_region_quotas(spec, run=fake_nebius(quotas, []))
