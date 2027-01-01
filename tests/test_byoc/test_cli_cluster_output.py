# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""What ``arena clusters`` prints (docs/design/af14-760-cli-output.md, "MR 1 in detail")."""

from __future__ import annotations

import json
import shlex
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from tests.test_cli_command_cleanup import FakeArena, dropped, refused, serve

from .test_cli_cluster import (
    CLASS_VIEW,
    CLUSTER,
    CLUSTER_VIEW,
    OPERATOR_UPGRADE,
    REGIONS,
    registered,
    write,
)

ROOT = f"clusters/{CLUSTER}"
CLASSES = f"{ROOT}/resource-classes"
HEALTH = {
    "reportedAt": "2026-12-22T09:25:41Z",
    "checks": [
        {
            "id": "report",
            "title": "Operator report",
            "status": "ok",
            "message": "Received.",
            "fix": None,
        },
        {
            "id": "storage_class",
            "title": "Storage class",
            "status": "warning",
            "message": "No default storage class.",
            "fix": "Set one with `kubectl patch`.",
        },
        {
            "id": "image_pull",
            "title": "Image pull",
            "status": "failing",
            "message": "The registry refused the login.",
            "fix": None,
        },
    ],
    "cilium": None,
    "report": {},
}
SUGGESTED = {
    "reportedAt": "2026-12-22T09:25:41Z",
    "suggestions": [
        {
            "shape": "l40sx4",
            "name": "l40s-4",
            "machine": {
                "numCpus": 64,
                "memoryBytes": 1,
                "numGpus": 4,
                "gpuType": "nvidia-l40s-48gb",
            },
            "numNodes": 3,
            "nodeSelector": {},
        },
        {
            "shape": None,
            "name": "cpu-16",
            "enabled": False,
            "machine": {"numCpus": 16, "memoryBytes": 1, "numGpus": 0},
            "numNodes": 1,
            "nodeSelector": {},
        },
    ],
    "classesWithoutNodes": [],
    "needsOperatorUpgrade": False,
}
SUGGESTED_LINES = [
    "Class\tHardware\tNodes\tEnabled",
    "l40s-4\t4\u00d7 nvidia-l40s-48gb\t3\tyes",
    "cpu-16\t16 CPUs\t1\t",
]
PROVIDERS = [
    {
        "provider": "aws",
        "regions": [
            {"name": "eu-west-1", "defaultGpuInstanceType": "g6e.xlarge"},
            {"name": "us-east-1", "defaultGpuInstanceType": "g6e.xlarge"},
        ],
        "gpuInstanceTypes": [],
        "defaultGpuInstanceType": "g6e.xlarge",
        "jobVmCacheDiskGib": 500,
    },
    {
        "provider": "nebius",
        "regions": [],
        "gpuInstanceTypes": [],
        "defaultGpuInstanceType": None,
        "jobVmCacheDiskGib": 500,
    },
]


@pytest.fixture
def arena() -> Iterator[FakeArena]:
    fake = FakeArena()
    fake.routes |= {
        ("GET", "clusters"): [CLUSTER_VIEW, {**CLUSTER_VIEW, "provider": "nebius"}],
        ("GET", ROOT): CLUSTER_VIEW,
        ("GET", f"{ROOT}/health"): HEALTH,
        ("GET", "clusters/providers"): PROVIDERS,
        ("GET", CLASSES): [CLASS_VIEW],
        ("GET", f"{CLASSES}/suggested"): SUGGESTED,
        ("GET", f"{ROOT}/regions"): REGIONS,
        ("GET", f"{ROOT}/operator-upgrade"): OPERATOR_UPGRADE,
        ("POST", f"{ROOT}/operator-upgrade"): OPERATOR_UPGRADE,
        ("POST", "clusters"): registered(),
        ("PATCH", ROOT): CLUSTER_VIEW,
        ("POST", f"{ROOT}/disable"): CLUSTER_VIEW,
        ("POST", f"{ROOT}/enable"): CLUSTER_VIEW,
        ("POST", CLASSES): CLASS_VIEW,
        ("PATCH", f"{CLASSES}/cls-1"): CLASS_VIEW,
        ("PATCH", f"{ROOT}/regions/eu-north1"): REGIONS,
        ("PATCH", f"{ROOT}/regions/eu-west1"): REGIONS,
    }
    yield from serve(fake)


def printed(arena: FakeArena, *args: str) -> list[str]:
    """The lines ``arena clusters ARGS`` prints on stdout, once it exits 0."""
    result = arena.cli("clusters", *args)
    assert result.exit_code == 0, result.output
    return result.stdout.splitlines()


def test_list_prints_name_status_role_and_cloud(arena: FakeArena) -> None:
    assert printed(arena, "list") == [
        "Name\tStatus\tRole\tCloud",
        "acme-gpu\tConnected\tboth\t",
        "acme-gpu\tConnected\tboth\tnebius",
    ]


def test_show_prints_every_field_a_cluster_can_have(arena: FakeArena) -> None:
    arena.routes[("GET", ROOT)] = {
        **CLUSTER_VIEW,
        "provider": "nebius",
        "lastError": "The operator restarted.",
        "orgStorage": True,
        "operator": {"version": "1.2.3", "targetVersion": "1.2.4", "offline": False},
        "sandboxRegistry": "ghcr.io/acme/envs",
    }

    assert printed(arena, "show", CLUSTER) == [
        "name: acme-gpu",
        "status: Connected",
        "role: both",
        "cloud: nebius",
        "error: The operator restarted.",
        "storage: acme-data (stores your organization's data)",
        "operator: 1.2.3 (update to 1.2.4 available)",
        "sandbox registry: ghcr.io/acme/envs",
        "check: Storage class: No default storage class. Set one with `kubectl patch`.",
        "check: Image pull: The registry refused the login.",
        f"id: {CLUSTER}",
    ]


@pytest.mark.parametrize("fault", [refused, dropped])
def test_show_prints_the_cluster_without_checks_when_its_health_cannot_be_read(
    arena: FakeArena, fault: Callable[[dict[str, str]], tuple[int, Any]]
) -> None:
    """Fields the cluster doesn't have are left out too."""
    arena.routes[("GET", f"{ROOT}/health")] = fault

    assert printed(arena, "show", CLUSTER) == [
        "name: acme-gpu",
        "status: Connected",
        "role: both",
        "storage: acme-data",
        "operator: 1.0.0",
        f"id: {CLUSTER}",
    ]


def test_health_prints_each_check(arena: FakeArena) -> None:
    assert printed(arena, "health", CLUSTER) == [
        "Check\tStatus\tMessage\tFix",
        "Operator report\tok\tReceived.\t",
        (
            "Storage class\twarning\tNo default storage class.\t"
            "Set one with `kubectl patch`."
        ),
        "Image pull\tfailing\tThe registry refused the login.\t",
    ]


def test_providers_prints_each_clouds_regions_and_default_machine(
    arena: FakeArena,
) -> None:
    assert printed(arena, "providers") == [
        "Cloud\tRegions\tDefault machine",
        "aws\teu-west-1, us-east-1\tg6e.xlarge",
        "nebius\t\t",
    ]


def test_classes_list_prints_hardware_and_the_id_other_commands_take(
    arena: FakeArena,
) -> None:
    arena.routes[("GET", CLASSES)] = [
        CLASS_VIEW,
        {
            **CLASS_VIEW,
            "id": "cls-2",
            "name": "cpu",
            "enabled": False,
            "machine": {"numCpus": 16, "memoryBytes": 1, "numGpus": 0, "gpuType": None},
            "numNodes": None,
        },
    ]

    assert printed(arena, "classes", "list", CLUSTER) == [
        "Class\tHardware\tNodes\tEnabled\tID",
        "h100x8\t8\u00d7 nvidia-h100-80gb\t2\tyes\tcls-1",
        "cpu\t16 CPUs\t\t\tcls-2",
    ]


@pytest.mark.parametrize(
    ("shape", "label"),
    [
        ("l4x1", "l4x1"),
        ("l4x1-32c", "l4x1-32c"),
        (None, "g6-8xlarge (not for training)"),
    ],
)
@pytest.mark.parametrize("output", ["compact", "table"])
def test_classes_list_labels_training_choices_without_changing_json(
    arena: FakeArena, output: str, shape: str | None, label: str
) -> None:
    row = {
        **CLASS_VIEW,
        "name": "g6-8xlarge",
        "slug": "pool-1",
        "shape": shape,
        "machine": {
            "numCpus": 32,
            "memoryBytes": 128 << 30,
            "numGpus": 1,
            "gpuType": "nvidia-l4",
            "gpuMemoryGib": 24,
        },
    }
    arena.routes[("GET", CLASSES)] = [row]
    args = ("clusters", "classes", "list", CLUSTER)

    raw = arena.cli("--json", *args)
    assert raw.exit_code == 0, raw.output
    assert json.loads(raw.stdout) == [row]

    result = arena.cli("--output", output, *args)
    assert result.exit_code == 0, result.output
    _, line = result.stdout.splitlines()
    separator = "\t" if output == "compact" else "  "
    assert line.partition(separator)[0] == label


def test_classes_suggested_prints_each_suggestion_alone_when_nothing_is_wrong(
    arena: FakeArena,
) -> None:
    assert printed(arena, "classes", "suggested", CLUSTER) == SUGGESTED_LINES


def test_classes_suggested_then_names_the_classes_no_node_matches(
    arena: FakeArena,
) -> None:
    arena.routes[("GET", f"{CLASSES}/suggested")] = {
        **SUGGESTED,
        "classesWithoutNodes": [
            {"id": "cls-8", "name": "old-a100", "nodeSelector": {}},
            {"id": "cls-9", "name": "old-t4", "nodeSelector": {}},
        ],
    }

    lines = printed(arena, "classes", "suggested", CLUSTER)

    assert lines[:3] == SUGGESTED_LINES
    assert [line for line in lines[3:] if "old-a100" in line and "old-t4" in line]


def test_classes_suggested_says_when_the_operator_must_be_upgraded_first(
    arena: FakeArena,
) -> None:
    arena.routes[("GET", f"{CLASSES}/suggested")] = {
        **SUGGESTED,
        "needsOperatorUpgrade": True,
    }

    lines = printed(arena, "classes", "suggested", CLUSTER)

    assert lines[:3] == SUGGESTED_LINES
    assert "upgrade" in " ".join(lines[3:]).lower()


# Commands that change something print one line.


@pytest.mark.parametrize(
    ("body", "command"),
    [({}, "reconnect"), ({"provider": "nebius"}, "create")],
    ids=["your own", "one Arena creates"],
)
def test_register_says_what_it_registered_then_the_next_command_and_the_link(
    arena: FakeArena, tmp_path: Path, body: dict[str, str], command: str
) -> None:
    arena.routes[("POST", "clusters")] = registered(body.get("provider"))
    file = write(tmp_path, {"name": "acme-gpu", **body})

    lines = printed(arena, "register", "-f", file)

    assert lines[0] == "Registered acme-gpu."
    assert f"arena clusters {command} {CLUSTER}" in " ".join(lines[1:-1])
    assert lines[-1] == f"Open: {arena.open_url('compute')}"
    assert "tok-1" not in " ".join(lines)


@pytest.mark.parametrize(
    ("args", "line"),
    [
        (("update", CLUSTER, "--sandbox-registry", ""), "Updated acme-gpu."),
        (("disable", CLUSTER, "--yes"), "Disabled acme-gpu."),
        (
            ("enable", CLUSTER),
            "Enabled acme-gpu. Next: arena clusters reconnect acme-gpu",
        ),
        (("regions", "enable", CLUSTER, "eu-north1"), "Enabled region eu-north1."),
        (("regions", "disable", CLUSTER, "eu-west1"), "Disabled region eu-west1."),
    ],
    ids=["update", "disable", "enable", "region on", "region off"],
)
def test_a_change_prints_one_line(
    arena: FakeArena, args: tuple[str, ...], line: str
) -> None:
    assert printed(arena, *args) == [line]


@pytest.mark.parametrize(
    ("args", "line"),
    [
        (("create", CLUSTER), "Created class h100x8 (cls-1)."),
        (("update", CLUSTER, "cls-1"), "Updated class h100x8 (cls-1)."),
    ],
    ids=["create", "update"],
)
def test_a_class_change_prints_its_name_and_id(
    arena: FakeArena, tmp_path: Path, args: tuple[str, ...], line: str
) -> None:
    file = write(tmp_path, {"name": "h100x8"})

    assert printed(arena, "classes", *args, "-f", file) == [line]


def test_enable_quotes_a_name_with_a_space_in_the_next_command(
    arena: FakeArena,
) -> None:
    arena.routes[("POST", f"{ROOT}/enable")] = {**CLUSTER_VIEW, "name": "GPU east"}

    [line] = printed(arena, "enable", CLUSTER)

    said, command = line.split(" Next: ")
    assert said == "Enabled GPU east."
    assert shlex.split(command) == ["arena", "clusters", "reconnect", "GPU east"]


def test_the_quota_warning_stays_on_stderr(arena: FakeArena) -> None:
    result = arena.cli("clusters", "regions", "enable", CLUSTER, "eu-west1")

    assert result.exit_code == 0, result.output
    assert result.stdout == "Enabled region eu-west1.\n"
    assert "the cloud account has no quota" in " ".join(result.stderr.split())


@pytest.mark.parametrize("ref", [CLUSTER, "acme-gpu"], ids=["id", "name"])
def test_an_accepted_upgrade_names_the_cluster_as_given_and_the_chart(
    arena: FakeArena, ref: str
) -> None:
    arena.routes[("GET", "clusters")] = [CLUSTER_VIEW]

    assert (
        printed(arena, "upgrade", ref, "--yes")[-1]
        == f"Requested operator upgrade on {ref} to chart 1.1.2."
    )


# Failures


@pytest.mark.parametrize(
    ("args", "path"),
    [
        (("list",), "clusters"),
        (("show", CLUSTER), ROOT),
        (("health", CLUSTER), f"{ROOT}/health"),
        (("providers",), "clusters/providers"),
        (("classes", "list", CLUSTER), CLASSES),
        (("classes", "suggested", CLUSTER), f"{CLASSES}/suggested"),
        (("regions", "list", CLUSTER), f"{ROOT}/regions"),
    ],
    ids=lambda value: " ".join(value[:2]) if isinstance(value, tuple) else "",
)
def test_a_failed_request_prints_arenas_error_and_nothing_on_stdout(
    arena: FakeArena, args: tuple[str, ...], path: str
) -> None:
    arena.routes[("GET", path)] = refused

    result = arena.cli("clusters", *args)

    assert result.exit_code == 1, result.output
    assert "Not allowed here." in result.stderr
    assert result.stdout == ""


# --json


@pytest.mark.parametrize(
    ("args", "method", "path"),
    [
        (("list",), "GET", "clusters"),
        (("show", CLUSTER), "GET", ROOT),
        (("health", CLUSTER), "GET", f"{ROOT}/health"),
        (("providers",), "GET", "clusters/providers"),
        (("classes", "list", CLUSTER), "GET", CLASSES),
        (("classes", "suggested", CLUSTER), "GET", f"{CLASSES}/suggested"),
        (("update", CLUSTER, "--sandbox-registry", ""), "PATCH", ROOT),
        (("disable", CLUSTER, "--yes"), "POST", f"{ROOT}/disable"),
        (("enable", CLUSTER), "POST", f"{ROOT}/enable"),
        (
            ("regions", "enable", CLUSTER, "eu-north1"),
            "PATCH",
            f"{ROOT}/regions/eu-north1",
        ),
    ],
    ids=lambda value: " ".join(value[:2]) if isinstance(value, tuple) else "",
)
def test_json_is_arenas_reply_from_one_request(
    arena: FakeArena, args: tuple[str, ...], method: str, path: str
) -> None:
    result = arena.cli("--json", "clusters", *args)

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == arena.routes[(method, path)]
    assert arena.paths() == [(method, path)]


@pytest.mark.parametrize(
    ("args", "method", "path"),
    [
        (("create", CLUSTER), "POST", CLASSES),
        (("update", CLUSTER, "cls-1"), "PATCH", f"{CLASSES}/cls-1"),
    ],
    ids=["create", "update"],
)
def test_a_class_change_as_json_is_arenas_reply(
    arena: FakeArena, tmp_path: Path, args: tuple[str, ...], method: str, path: str
) -> None:
    file = write(tmp_path, {"name": "h100x8"})

    result = arena.cli("--json", "clusters", "classes", *args, "-f", file)

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == arena.routes[(method, path)]


def test_regions_list_as_json_is_what_it_prints_today(arena: FakeArena) -> None:
    result = arena.cli("--json", "clusters", "regions", "list", CLUSTER)

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == REGIONS


def test_upgrade_as_json_is_arenas_reply(arena: FakeArena) -> None:
    result = arena.cli("--json", "clusters", "upgrade", CLUSTER, "--yes")

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == OPERATOR_UPGRADE
