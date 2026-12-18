# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""Rerunning ``arena clusters create`` on AWS leaves routes it didn't make alone.

GuardDuty adds routes to every route table in the VPC. The module's tables
own no routes, its routes are ``aws_route`` resources, and a cluster made by an
older module adopts the routes that module made inside its tables.
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from typing import Any

from agilerl.byoc.provisioning.providers.aws.terraform import route_import_ids
from agilerl.byoc.provisioning.terraform import TerraformRunner
from agilerl.byoc.provisioning.terraform_modules import (
    __path__ as terraform_modules_path,
)

from .test_aws_coredns import resource_block, terraform_with_state

AWS_MODULE = Path(terraform_modules_path[0]) / "aws"
GUARDDUTY_ROUTE = {
    "cidr_block": "169.254.170.248/29",
    "gateway_id": "GuardDuty",
    "vpc_peering_connection_id": "",
}


def route_tables() -> list[str]:
    tables = []
    for path in sorted(AWS_MODULE.glob("*.tf")):
        text = path.read_text(encoding="utf-8")
        tables += [
            resource_block(text, "aws_route_table", name)
            for name in re.findall(r'resource\s+"aws_route_table"\s+"([^"]+)"', text)
        ]
    return tables


def test_every_route_table_leaves_its_routes_to_aws_route() -> None:
    tables = route_tables()

    assert len(tables) == 4
    for block in tables:
        assert not re.search(
            r'^\s*(route\s*\{|dynamic\s+"route")', block, re.MULTILINE
        ), block
        assert re.search(r"ignore_changes\s*=\s*\[route\]", block), block


def internet_route(gateway_id: str) -> dict[str, str]:
    return {
        "cidr_block": "0.0.0.0/0",
        "gateway_id": gateway_id,
        "vpc_peering_connection_id": "",
    }


# Attributes from the state of a cluster made by module 2.2.0, with one other
# job region, after GuardDuty added its routes.
STATE_2_2_0 = {
    "aws_route_table.arena": {
        "id": "rtb-arena",
        "region": "us-east-2",
        "route": [
            internet_route("igw-arena"),
            {
                "cidr_block": "10.66.0.0/16",
                "gateway_id": "",
                "vpc_peering_connection_id": "pcx-west",
            },
            GUARDDUTY_ROUTE,
        ],
    },
    'aws_vpc_peering_connection_accepter.job_region["us-west-2"]': {
        "id": "pcx-west",
        "region": "us-east-2",
    },
    'aws_route_table.job_region_nat["us-west-2"]': {
        "id": "rtb-west-nat",
        "region": "us-west-2",
        "route": [internet_route("igw-west"), GUARDDUTY_ROUTE],
    },
    'aws_route_table.job_region["us-west-2"]': {
        "id": "rtb-west-jobs",
        "region": "us-west-2",
        "route": [],
    },
}


class TestRouteImportIds:
    def test_a_cluster_from_an_older_module_adopts_the_routes_it_made(self) -> None:
        assert route_import_ids(STATE_2_2_0) == {
            "aws_route.arena_internet": "rtb-arena_0.0.0.0/0@us-east-2",
            'aws_route.arena_to_job_region["us-west-2"]': (
                "rtb-arena_10.66.0.0/16@us-east-2"
            ),
            'aws_route.job_region_nat_internet["us-west-2"]': (
                "rtb-west-nat_0.0.0.0/0@us-west-2"
            ),
        }

    def test_a_new_cluster_has_no_routes_to_adopt(self) -> None:
        assert route_import_ids({}) == {}

    def test_a_route_aws_added_is_never_adopted(self) -> None:
        state = {
            "aws_route_table.arena": {
                "id": "rtb-arena",
                "region": "us-east-2",
                "route": [GUARDDUTY_ROUTE],
            }
        }

        assert route_import_ids(state) == {}


def pulled_state(resources: list[dict[str, Any]]) -> object:
    def run(argv: list[str], **_: object) -> subprocess.CompletedProcess:
        assert argv[1:] == ["state", "pull"]
        stdout = json.dumps({"version": 4, "resources": resources})
        return subprocess.CompletedProcess(argv, 0, stdout=stdout, stderr="")

    return run


def test_state_attributes_are_read_by_terraform_address(tmp_path: Path) -> None:
    resources = [
        {
            "mode": "managed",
            "type": "aws_route_table",
            "name": "arena",
            "instances": [{"attributes": {"id": "rtb-arena"}}],
        },
        {
            "mode": "managed",
            "type": "aws_route_table",
            "name": "jobs",
            "instances": [{"index_key": 0, "attributes": {"id": "rtb-jobs"}}],
        },
        {
            "mode": "managed",
            "type": "aws_route_table",
            "name": "job_region_nat",
            "instances": [
                {"index_key": "us-west-2", "attributes": {"id": "rtb-west-nat"}}
            ],
        },
        {
            "mode": "data",
            "type": "aws_availability_zones",
            "name": "available",
            "instances": [{"attributes": {"id": "us-east-2"}}],
        },
        {
            "module": "module.child",
            "mode": "managed",
            "type": "aws_route_table",
            "name": "arena",
            "instances": [{"attributes": {"id": "rtb-child"}}],
        },
    ]
    runner = TerraformRunner(run=pulled_state(resources))

    assert runner.state_attributes(tmp_path) == {
        "aws_route_table.arena": {"id": "rtb-arena"},
        "aws_route_table.jobs[0]": {"id": "rtb-jobs"},
        'aws_route_table.job_region_nat["us-west-2"]': {"id": "rtb-west-nat"},
    }


def test_an_empty_backend_has_no_state_attributes(tmp_path: Path) -> None:
    def run(argv: list[str], **_: object) -> subprocess.CompletedProcess:
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

    assert TerraformRunner(run=run).state_attributes(tmp_path) == {}


def test_terraform_imports_a_for_each_route_the_module_declares(
    tmp_path: Path,
) -> None:
    (tmp_path / "main.tf").write_text(
        'resource "aws_route" "arena_to_job_region" {\n}\n', encoding="utf-8"
    )
    calls: list[list[str]] = []
    runner = TerraformRunner(
        run=terraform_with_state(("aws_route_table.arena",), calls)
    )
    address = 'aws_route.arena_to_job_region["us-west-2"]'

    runner.adopt_resources(tmp_path, {address: "rtb-arena_10.66.0.0/16@us-east-2"})

    assert calls[-1] == [
        "import",
        "-input=false",
        address,
        "rtb-arena_10.66.0.0/16@us-east-2",
    ]
