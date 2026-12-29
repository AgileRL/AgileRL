# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""Azure cluster defaults and the host zones available at create."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import click
import pytest

from agilerl.byoc.provisioning.defaults import CLUSTER_DEFAULTS
from agilerl.byoc.provisioning.provisioner import ClusterProvisioner
from agilerl.byoc.provisioning.spec import ClusterSpec
from agilerl.byoc.provisioning.terraform import TerraformApplyError

from .azure_cli import PRIVATE, SUB
from .azure_world import HOME, STATE, WEST, AzureWorld
from .test_azure_lifecycle import spec

AZURE = CLUSTER_DEFAULTS.providers["azure"]
REGIONS_BY_DEFAULT_MACHINE = {
    "Standard_NC24ads_A100_v4": [
        "australiaeast",
        "brazilsouth",
        "canadacentral",
        "centralindia",
        "centralus",
        "eastus",
        "eastus2",
        "francecentral",
        "germanywestcentral",
        "italynorth",
        "japaneast",
        "koreacentral",
        "northeurope",
        "polandcentral",
        "southcentralus",
        "southeastasia",
        "swedencentral",
        "switzerlandnorth",
        "uksouth",
        "westeurope",
        "westus",
        "westus2",
        "westus3",
    ],
    "Standard_NC40ads_H100_v5": [
        "spaincentral",
        "uaenorth",
    ],
    "Standard_ND96isr_H100_v5": [
        "northcentralus",
        "southafricanorth",
    ],
    "Standard_ND96isr_H200_v5": [
        "australiasoutheast",
        "mexicocentral",
    ],
}


def test_every_cloud_but_azure_is_offered() -> None:
    offered = {
        name: provider.offered for name, provider in CLUSTER_DEFAULTS.providers.items()
    }

    assert offered == {"nebius": True, "aws": True, "gcp": True, "azure": False}


def test_an_azure_host_is_a_standard_d4as_v7_without_a_shared_filesystem() -> None:
    assert AZURE.host_machine == "Standard_D4as_v7"
    assert AZURE.shared_filesystem.provision is False


def test_azure_has_seven_network_blocks() -> None:
    assert AZURE.network_blocks == (
        "10.128.0.0/12",
        "10.144.0.0/12",
        "10.160.0.0/12",
        "10.176.0.0/12",
        "10.208.0.0/12",
        "10.224.0.0/12",
        "10.240.0.0/12",
    )


def test_azure_offers_29_regions_each_with_its_default_machine() -> None:
    regions: dict[str, list[str]] = {}
    for region in sorted(AZURE.regions, key=lambda region: region.name):
        regions.setdefault(region.default_gpu_type, []).append(region.name)

    assert regions == REGIONS_BY_DEFAULT_MACHINE
    assert AZURE.default_gpu_type is None


def test_every_azure_regions_default_machine_is_offered_there() -> None:
    offered = {(gpu.name, region) for gpu in AZURE.gpu_types for region in gpu.regions}

    for region in AZURE.regions:
        assert (region.default_gpu_type, region.name) in offered


def test_azure_gpu_machines_have_their_published_sizes() -> None:
    sizes = {
        gpu.name: (gpu.cpus, gpu.memory_gib, gpu.gpus, gpu.vram_gib)
        for gpu in AZURE.gpu_types
    }

    assert sizes == {
        "Standard_NC40ads_H100_v5": (40, 320, 1, 94),
        "Standard_ND96isr_H100_v5": (96, 1900, 8, 80),
        "Standard_ND96isr_H200_v5": (96, 1850, 8, 141),
        "Standard_NC24ads_A100_v4": (24, 220, 1, 80),
    }


def test_azure_gpu_names_are_nvidias_product_labels() -> None:
    names = {gpu.name: gpu.gpu for gpu in AZURE.gpu_types}

    assert names == {
        "Standard_NC40ads_H100_v5": "nvidia-h100-nvl",
        "Standard_ND96isr_H100_v5": "nvidia-h100-80gb",
        "Standard_ND96isr_H200_v5": "nvidia-h200",
        "Standard_NC24ads_A100_v4": "nvidia-a100-80gb",
    }


def test_a_gpu_has_one_memory_size_on_every_cloud() -> None:
    memory: dict[str, set[int]] = {}
    for provider in CLUSTER_DEFAULTS.providers.values():
        for gpu in provider.gpu_types:
            memory.setdefault(gpu.gpu, set()).add(gpu.vram_gib)

    assert {gpu: sizes for gpu, sizes in memory.items() if len(sizes) > 1} == {}


HOST = "Standard_D8as_v7"
REGIONAL = "westus"


def host_spec(region: str = HOME, size: str = HOST) -> ClusterSpec:
    raw = spec().to_dict()
    raw["azure"].update(
        region=region,
        regions=[region],
        system_single_zone=region not in (REGIONAL, "northcentralus"),
    )
    raw["azure"]["system"]["machine_type"] = size
    return ClusterSpec.from_dict(raw)


def sku(*zones: str, region: str = HOME, size: str = HOST) -> dict[str, Any]:
    return {
        "name": size,
        "resourceType": "virtualMachines",
        "locations": [region],
        "locationInfo": [{"location": region, "zones": list(zones)}],
        "restrictions": [],
    }


def restriction(
    *zones: str, region: str = HOME, reason: str = "NotAvailableForSubscription"
) -> dict[str, Any]:
    return {
        "type": "Zone" if zones else "Location",
        "values": [region],
        "reasonCode": reason,
        "restrictionInfo": {
            "locations": [region],
            **({"zones": list(zones)} if zones else {}),
        },
    }


@pytest.fixture
def new_host(subscription: AzureWorld) -> AzureWorld:
    az = subscription
    az.aks = None
    del az.groups[STATE]
    az.accounts.clear()
    az.containers.clear()
    az.blobs.clear()
    az.addresses.clear()
    return az


def create_host(
    az: AzureWorld, directory: Path, region: str = HOME, size: str = HOST
) -> None:
    parsed = host_spec(region, size)
    before = parsed.terraform_values()
    az.values["region"] = region
    ClusterProvisioner().provision(
        parsed, directory / "terraform", directory, create_state_bucket=True
    )
    assert parsed.terraform_values() == before


def test_create_sorts_only_the_stored_sizes_unrestricted_home_zones(
    new_host: AzureWorld, tmp_path: Path
) -> None:
    az = new_host
    host = sku("3", "1", "2", region=HOME.upper(), size=HOST.lower())
    host["locationInfo"].insert(0, {"location": WEST, "zones": ["1"]})
    host["locations"].append(WEST)
    host["restrictions"] = [
        restriction("1", region=HOME.upper()),
        restriction("2", region=WEST),
        restriction(region=WEST),
    ]
    az.skus[HOME] = [sku("1", size=HOST + "0"), host]

    create_host(az, tmp_path)

    assert az.inputs.get("system_zone_candidates") == ["2", "3"]
    assert az.inputs["machine_type"] == HOST
    assert az.queries == [("vm list-skus", HOME)]
    assert az.sku_sizes == [HOST]
    calls = [op for op, _ in az.calls]
    read = next(i for i, op in enumerate(calls) if op in ("aks show", "aks list"))
    assert (
        calls.index("account show")
        < read
        < calls.index("vm list-skus")
        < calls.index("group create")
    )


def test_a_zonal_catalog_region_cannot_fall_back_to_regional_hosts(
    new_host: AzureWorld, tmp_path: Path
) -> None:
    raw = host_spec().to_dict()
    raw["azure"]["system_single_zone"] = False
    new_host.skus[HOME] = [sku()]
    with pytest.raises(click.ClickException, match=r"."):
        ClusterProvisioner().provision(
            ClusterSpec.from_dict(raw),
            tmp_path / "terraform",
            tmp_path,
            create_state_bucket=True,
        )
    assert ("vm list-skus", SUB) in new_host.calls
    assert not new_host.writes
    assert not new_host.tf


def test_create_orders_logical_zone_ids_numerically(
    new_host: AzureWorld, tmp_path: Path
) -> None:
    new_host.skus[HOME] = [sku("10", "3", "2")]
    create_host(new_host, tmp_path)
    assert new_host.inputs.get("system_zone_candidates") == ["2", "3", "10"]


def test_create_uses_regional_supply_only_in_a_region_without_zones(
    new_host: AzureWorld, tmp_path: Path
) -> None:
    new_host.skus[REGIONAL] = [sku(region=REGIONAL)]
    create_host(new_host, tmp_path, REGIONAL)
    assert new_host.inputs.get("system_zone_candidates") == []
    assert new_host.queries == [("vm list-skus", REGIONAL)]


def refused(az: AzureWorld, directory: Path, region: str = HOME) -> str:
    with pytest.raises(click.ClickException, match=r".") as error:
        create_host(az, directory, region)
    assert not az.writes
    assert not az.tf
    assert PRIVATE not in str(error.value)
    return str(error.value)


@pytest.mark.parametrize("block", ["location", "all-zones"])
def test_no_available_zone_names_the_exclusions_before_any_write(
    new_host: AzureWorld, tmp_path: Path, block: str
) -> None:
    host = sku("2", "3", "1")
    host["restrictions"] = (
        [restriction()]
        if block == "location"
        else [restriction("3", "1"), restriction("2", reason="QuotaId")]
    )
    new_host.skus[HOME] = [host]
    message = refused(new_host, tmp_path)
    for part in (SUB, HOME, HOST, "Choose another supported region."):
        assert part in message
    details = message.replace(SUB, "").replace(HOME, "").replace(HOST, "")
    for zone in ("1", "2", "3"):
        assert zone in details


@pytest.mark.parametrize(
    ("region", "offers"),
    [
        (HOME, []),
        (HOME, [sku("1", size=HOST + "0")]),
        (HOME, [sku("2", region=WEST)]),
        (HOME, [sku()]),
        (HOME, [sku("1") | {"locationInfo": None}]),
        (HOME, [sku("1") | {"restrictions": [{"type": "Zone", "values": [HOME]}]}]),
        (HOME, [sku("1"), sku("2")]),
        (REGIONAL, []),
        (
            REGIONAL,
            [sku(region=REGIONAL) | {"restrictions": [restriction(region=REGIONAL)]}],
        ),
    ],
    ids=[
        "missing",
        "near-size",
        "elsewhere",
        "no-zones",
        "missing-location",
        "incomplete-restriction",
        "conflict",
        "regional-missing",
        "regional-blocked",
    ],
)
def test_unconfirmed_supply_stops_before_state_creation(
    new_host: AzureWorld, tmp_path: Path, region: str, offers: list[dict[str, Any]]
) -> None:
    new_host.skus[region] = offers
    refused(new_host, tmp_path, region)
    assert ("vm list-skus", SUB) in new_host.calls


@pytest.mark.parametrize("read", ["aks", "vm list-skus"])
@pytest.mark.parametrize("fault", ["denied", "timeout", "malformed"])
def test_failed_host_read_never_creates_state(
    new_host: AzureWorld, tmp_path: Path, read: str, fault: str
) -> None:
    new_host.skus[HOME] = [sku("2")]
    new_host.fault = (read, fault)
    refused(new_host, tmp_path)
    if read == "aks":
        assert any(op in ("aks show", "aks list") for op, _ in new_host.calls)
        assert not new_host.queries
    else:
        assert (read, SUB) in new_host.calls


def test_retry_from_a_fresh_directory_supplies_current_offerings_to_saved_state(
    new_host: AzureWorld, tmp_path: Path
) -> None:
    az = new_host
    az.skus[HOME] = [sku("3", "2")]
    az.tf_error = "apply"
    with pytest.raises(TerraformApplyError, match="apply"):
        create_host(az, tmp_path)
    assert az.blobs
    first = az.inputs.get("system_zone_candidates")
    az.tf_error = ""
    az.skus[HOME] = [sku("2", "1")]
    fresh = tmp_path / "fresh"
    fresh.mkdir()
    create_host(az, fresh)
    assert (first, az.inputs.get("system_zone_candidates")) == (["2", "3"], ["1", "2"])
    assert [op for op, _ in az.writes].count("group create") == 1


@pytest.mark.parametrize(
    ("region", "expected"),
    [
        ("centralus", ["1", "2", "3"]),
        ("northcentralus", []),
        ("westeurope", ["2"]),
        ("germanywestcentral", None),
    ],
)
def test_host_placement_from_captured_vm_skus(
    new_host: AzureWorld, tmp_path: Path, region: str, expected: list[str] | None
) -> None:
    """Trimmed az vm list-skus rows with the query alias info restored to locationInfo."""
    captures = json.loads(Path(__file__).with_name("azure_host_skus.json").read_text())
    new_host.skus[region] = [captures[region]]
    if expected is None:
        with pytest.raises(
            click.ClickException, match="Choose another supported region"
        ):
            create_host(new_host, tmp_path, region, "Standard_D4as_v7")
        assert not new_host.writes
        assert not new_host.tf
    else:
        create_host(new_host, tmp_path, region, "Standard_D4as_v7")
        assert new_host.inputs["system_zone_candidates"] == expected


@pytest.mark.parametrize("fields", [{"zones": None}, {}], ids=["null", "omitted"])
@pytest.mark.parametrize("region", ["northcentralus", HOME])
def test_unset_sku_zones_require_a_non_zonal_region(
    new_host: AzureWorld, tmp_path: Path, region: str, fields: dict[str, None]
) -> None:
    host = sku(region=region)
    host["locationInfo"] = [{"location": region, **fields}]
    new_host.skus[region] = [host]
    if region == HOME:
        refused(new_host, tmp_path, region)
    else:
        create_host(new_host, tmp_path, region)
        assert new_host.inputs["system_zone_candidates"] == []


@pytest.mark.parametrize(
    "rule",
    [
        {"type": "Location", "values": [WEST]},
        {"type": "Location", "values": [WEST], "restrictionInfo": None},
        {"type": "Location", "restrictionInfo": {"locations": [WEST]}},
    ],
)
def test_other_region_location_restrictions_need_only_one_location_list(
    new_host: AzureWorld, tmp_path: Path, rule: dict[str, Any]
) -> None:
    new_host.skus[HOME] = [sku("2") | {"restrictions": [rule]}]
    create_host(new_host, tmp_path)
    assert new_host.inputs["system_zone_candidates"] == ["2"]


def test_zone_ids_in_values_do_not_hide_the_restricted_zones(
    new_host: AzureWorld, tmp_path: Path
) -> None:
    rule = restriction("1", "3") | {"values": ["3", "1"], "extra": True}
    new_host.skus[HOME] = [sku("3", "2", "1") | {"restrictions": [rule]}]
    create_host(new_host, tmp_path)
    assert new_host.inputs["system_zone_candidates"] == ["2"]


@pytest.mark.parametrize(
    "rule",
    [
        {"type": "Location", "values": [HOME]},
        {"type": "Location", "restrictionInfo": {"locations": [HOME]}},
        restriction(region=WEST) | {"values": [HOME]},
        restriction("1") | {"values": ["2"]},
        restriction("1") | {"values": [WEST]},
        {"type": "Zone", "values": ["1"], "restrictionInfo": {"locations": [HOME]}},
    ],
)
def test_blocked_or_conflicting_restrictions_stop_before_writes(
    new_host: AzureWorld, tmp_path: Path, rule: dict[str, Any]
) -> None:
    new_host.skus[HOME] = [sku("1", "2") | {"restrictions": [rule]}]
    refused(new_host, tmp_path)


@pytest.mark.parametrize("code", ["ResourceNotFound", "ResourceGroupNotFound"])
def test_aks_warning_before_confirmed_absence_allows_discovery(
    new_host: AzureWorld, tmp_path: Path, code: str
) -> None:
    new_host.aks_error = f"WARNING: extension active\n\nERROR: ({code}) Missing."
    new_host.skus[HOME] = [sku("2")]
    create_host(new_host, tmp_path)
    assert new_host.inputs["system_zone_candidates"] == ["2"]


@pytest.mark.parametrize(
    "stderr",
    [
        "WARNING: (ResourceNotFound) from extension\nERROR: (AuthorizationFailed) denied",
        "ERROR: (ResourceNotFound) missing\nERROR: (AuthorizationFailed) denied",
    ],
)
def test_aks_permission_errors_never_establish_absence(
    new_host: AzureWorld, tmp_path: Path, stderr: str
) -> None:
    new_host.aks_error = stderr
    new_host.skus[HOME] = [sku("1")]
    refused(new_host, tmp_path)
    assert not new_host.queries
