# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""The edge node of a Nebius cluster runs on the machine its system nodes use (AF14.196b P1-P5)."""

from __future__ import annotations

import copy
import re
from importlib.resources import files

from agilerl.byoc.provisioning.spec import ClusterSpec

from .test_provisioned_cluster_spec import NEBIUS_SPEC


def edge_machine(raw: dict) -> tuple[object, object]:
    values = ClusterSpec.from_dict(raw).terraform_values()
    return values["edge_platform"], values["edge_preset"]


def test_a_default_nebius_spec_puts_the_edge_on_the_default_host_machine() -> None:
    raw = copy.deepcopy(NEBIUS_SPEC)
    del raw["nebius"]["system"]

    assert edge_machine(raw) == ("cpu-d3", "2vcpu-8gb")


def test_a_nebius_spec_puts_the_edge_on_the_machine_its_system_nodes_use() -> None:
    raw = copy.deepcopy(NEBIUS_SPEC)
    raw["nebius"]["system"]["platform"] = "cpu-e2"
    raw["nebius"]["system"]["preset"] = "4vcpu-16gb"

    assert edge_machine(raw) == ("cpu-e2", "4vcpu-16gb")


def test_a_training_nebius_cluster_has_no_edge_node_and_still_names_the_machine() -> (
    None
):
    values = ClusterSpec.from_dict(
        {**NEBIUS_SPEC, "role": "training"}
    ).terraform_values()

    assert values["edge_node"] is False
    assert (values["edge_platform"], values["edge_preset"]) == ("cpu-d3", "2vcpu-8gb")


def test_the_nebius_module_defaults_its_edge_platform_to_cpu_d3() -> None:
    variables = files("agilerl.byoc.provisioning").joinpath(
        "terraform_modules/nebius/variables.tf"
    )
    declared = re.search(
        r'variable "edge_platform" \{.*?default\s*=\s*"([^"]+)"',
        variables.read_text(encoding="utf-8"),
        re.DOTALL,
    )

    assert declared is not None
    assert declared.group(1) == "cpu-d3"
