# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""The cluster defaults ``arena clusters`` reads for Azure."""

from __future__ import annotations

from agilerl.byoc.provisioning.defaults import CLUSTER_DEFAULTS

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
