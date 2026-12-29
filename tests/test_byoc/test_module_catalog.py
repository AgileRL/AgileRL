# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""Signed Terraform module releases and the modules bundled with the CLI."""

from __future__ import annotations

import base64
import io
import json
import re
import tarfile
from ipaddress import IPv4Network
from itertools import combinations
from pathlib import Path
from typing import TypedDict

import click
import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

from agilerl.byoc.provisioning import module_catalog
from agilerl.byoc.provisioning.defaults import (
    CLUSTER_DEFAULTS,
    supported_kubernetes_version,
)
from agilerl.byoc.provisioning.module_catalog import (
    CONTRACTS,
    MODULE_NAMES,
    ModuleCatalog,
    ModuleFloor,
    ModulePin,
    check_module,
    install_pinned_module,
    load_manifest,
    module_digest,
    module_file_names,
    selected_module_version,
)
from agilerl.byoc.provisioning.spec import ClusterSpec
from agilerl.byoc.provisioning.terraform import TerraformRunner
from agilerl.byoc.provisioning.terraform_modules import (
    __path__ as terraform_modules_path,
)

from .nebius_world import World
from .terraform_values import Module, Section, evaluate, statements
from .test_provisioned_cluster_spec import AZURE_SPEC, AZURE_TFVARS, NEBIUS_SPEC

MODULES = Path(terraform_modules_path[0])


@pytest.fixture
def keypair() -> tuple[Ed25519PrivateKey, bytes]:
    private = Ed25519PrivateKey.generate()
    public = private.public_key().public_bytes(
        Encoding.PEM, PublicFormat.SubjectPublicKeyInfo
    )
    return private, public


def sign(private: Ed25519PrivateKey, payload: bytes) -> bytes:
    return base64.b64encode(private.sign(payload)) + b"\n"


def publish_aws(root: Path, private: Ed25519PrivateKey) -> None:
    """Publish the bundled AWS module as a signed catalog release under ``root``."""
    source = MODULES / "aws"
    manifest = load_manifest(source / "manifest.json")
    release = root / "modules" / "aws" / manifest.version
    release.mkdir(parents=True)
    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode="w:gz") as tar:
        for name in manifest.files:
            tar.add(source / name, arcname=name)
    (release / "module.tar.gz").write_bytes(archive.getvalue())
    manifest_bytes = (source / "manifest.json").read_bytes()
    (release / "manifest.json").write_bytes(manifest_bytes)
    (release / "manifest.json.sig").write_bytes(sign(private, manifest_bytes))
    index = {
        "provider": "aws",
        "releases": [
            {
                "version": manifest.version,
                "orchestration": manifest.orchestration,
                "digest": manifest.digest,
                "yanked": False,
            },
            {
                "version": "9.0.0",
                "orchestration": "aws.v1",
                "digest": manifest.digest,
                "yanked": True,
            },
        ],
    }
    index_bytes = json.dumps(index).encode()
    index_path = root / "modules" / "aws" / "index.json"
    index_path.write_bytes(index_bytes)
    index_path.with_name("index.json.sig").write_bytes(sign(private, index_bytes))


def publish_release(
    root: Path, private: Ed25519PrivateKey, provider: str, version: str
) -> None:
    """Publish the bundled *provider* module as signed release *version*, the only one."""
    source = MODULES / provider
    manifest = load_manifest(source / "manifest.json")
    release = root / "modules" / provider / version
    release.mkdir(parents=True)
    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode="w:gz") as tar:
        for name in manifest.files:
            tar.add(source / name, arcname=name)
    (release / "module.tar.gz").write_bytes(archive.getvalue())
    index = {
        "provider": provider,
        "releases": [
            {
                "version": version,
                "orchestration": manifest.orchestration,
                "digest": manifest.digest,
                "yanked": False,
            }
        ],
    }
    body = json.loads((source / "manifest.json").read_text()) | {"version": version}
    for path, content in (
        (release / "manifest.json", body),
        (release.parent / "index.json", index),
    ):
        payload = json.dumps(content).encode()
        path.write_bytes(payload)
        path.with_name(f"{path.name}.sig").write_bytes(sign(private, payload))


def catalogue(world: World, version: str, provider: str = "nebius") -> tuple[str, ...]:
    """Publish the bundled module as *version* and return the flags that name the catalogue."""
    private = Ed25519PrivateKey.generate()
    root = world.root / "catalogue"
    publish_release(root, private, provider, version)
    public_key = world.root / "catalogue.pem"
    public_key.write_bytes(
        private.public_key().public_bytes(
            Encoding.PEM, PublicFormat.SubjectPublicKeyInfo
        )
    )
    return (
        "--module-catalog-url",
        root.as_uri(),
        "--module-catalog-public-key",
        str(public_key),
    )


@pytest.mark.parametrize("provider", ["aws", "nebius", "gcp", "azure"])
def test_bundled_modules_match_their_manifests(provider: str) -> None:
    directory = MODULES / provider
    manifest = load_manifest(directory / "manifest.json")

    assert manifest.files == module_file_names(directory)
    check_module(directory, manifest)


# What EC2 takes in a security group or rule description.
EC2_DESCRIPTION = re.compile(r"[a-zA-Z0-9. _\-:/()#,@\[\]+=&;{}!$*]{0,255}")


def test_aws_module_descriptions_are_ones_ec2_accepts() -> None:
    directory = MODULES / "aws"
    descriptions = [
        match.group(1)
        for name in module_file_names(directory)
        if name.endswith(".tf") and name not in ("variables.tf", "outputs.tf")
        for match in re.finditer(
            r'^\s*description\s*=\s*"([^"]*)"',
            (directory / name).read_text(),
            re.MULTILINE,
        )
    ]

    assert descriptions
    assert [d for d in descriptions if not EC2_DESCRIPTION.fullmatch(d)] == []


def test_module_digest_treats_crlf_as_lf(tmp_path: Path) -> None:
    (tmp_path / "lf").mkdir()
    (tmp_path / "crlf").mkdir()
    (tmp_path / "lf" / "main.tf").write_bytes(b'resource "x" {}\n')
    (tmp_path / "crlf" / "main.tf").write_bytes(b'resource "x" {}\r\n')

    assert module_digest(tmp_path / "lf", ("main.tf",)) == module_digest(
        tmp_path / "crlf", ("main.tf",)
    )


def test_a_signed_release_is_fetched_and_yanked_ones_are_skipped(
    tmp_path: Path, keypair: tuple[Ed25519PrivateKey, bytes]
) -> None:
    private, public = keypair
    publish_aws(tmp_path / "catalog", private)
    catalog = ModuleCatalog(
        (tmp_path / "catalog").as_uri(), public, cache_dir=tmp_path / "cache"
    )

    bundled = load_manifest(MODULES / "aws" / "manifest.json").version

    latest = catalog.latest("aws")
    fetched = catalog.fetch("aws", bundled)

    assert latest is not None
    assert latest.version == bundled
    check_module(fetched, load_manifest(fetched / "manifest.json"))


def test_a_bad_signature_is_rejected(
    tmp_path: Path, keypair: tuple[Ed25519PrivateKey, bytes]
) -> None:
    private, public = keypair
    publish_aws(tmp_path / "catalog", private)
    signature = tmp_path / "catalog" / "modules" / "aws" / "index.json.sig"
    signature.write_bytes(base64.b64encode(b"x" * 64) + b"\n")
    catalog = ModuleCatalog(
        (tmp_path / "catalog").as_uri(), public, cache_dir=tmp_path / "cache"
    )

    with pytest.raises(click.ClickException, match="signature is invalid"):
        catalog.index("aws")


def test_an_unreachable_catalog_falls_back_to_the_bundled_module(
    tmp_path: Path, keypair: tuple[Ed25519PrivateKey, bytes]
) -> None:
    catalog = ModuleCatalog(
        (tmp_path / "missing").as_uri(), keypair[1], cache_dir=tmp_path / "cache"
    )

    pin = install_pinned_module(
        MODULES / "aws", tmp_path / "terraform", requested_version=None, catalog=catalog
    )

    assert pin.version == load_manifest(MODULES / "aws" / "manifest.json").version
    assert (tmp_path / "terraform" / "main.tf").is_file()


@pytest.mark.parametrize("name", ["../main.tf", "nested/main.tf"])
def test_a_module_archive_cannot_write_outside_its_directory(
    tmp_path: Path, keypair: tuple[Ed25519PrivateKey, bytes], name: str
) -> None:
    private, public = keypair
    root = tmp_path / "catalog"
    publish_aws(root, private)
    bundled = load_manifest(MODULES / "aws" / "manifest.json").version
    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode="w:gz") as tar:
        info = tarfile.TarInfo(name=name)
        info.size = 1
        tar.addfile(info, io.BytesIO(b"x"))
    (root / "modules" / "aws" / bundled / "module.tar.gz").write_bytes(
        archive.getvalue()
    )
    catalog = ModuleCatalog(root.as_uri(), public, cache_dir=tmp_path / "cache")

    with pytest.raises(
        click.ClickException, match=r"escapes the archive|is not a module file"
    ):
        catalog.fetch("aws", bundled)

    assert not (tmp_path / "cache" / "aws" / "main.tf").exists()
    assert not (tmp_path / "cache" / "aws" / bundled).exists()


FLOOR = ModuleFloor(minimum="1.3.0", upgrade_to="1.4.0")


@pytest.mark.parametrize(
    ("pinned", "spec", "flag", "chosen", "said"),
    [
        (None, None, None, None, ""),
        ("1.2.0", None, None, "1.4.0", ""),
        ("1.3.1", None, None, "1.3.1", ""),
        ("1.2.0", None, "1.2.1", "1.2.1", ""),
        ("1.2.0", "1.2.0", None, "1.2.0", "Keeping the pinned version."),
        (None, "1.4.0", None, "1.4.0", ""),
    ],
    ids=[
        "no-pin",
        "old-pin-goes-to-the-floor",
        "pin-at-or-past-the-floor",
        "flag-decides",
        "spec-pin-below-the-floor-stays",
        "spec-pin-past-the-floor",
    ],
)
def test_a_pin_below_the_floor_moves_to_it_unless_the_spec_pins_one(
    capsys: pytest.CaptureFixture[str],
    pinned: str | None,
    spec: str | None,
    flag: str | None,
    chosen: str | None,
    said: str,
) -> None:
    pin = (
        None
        if pinned is None
        else ModulePin("arena-cluster-nebius", pinned, "sha256:x", "nebius.v1", ())
    )

    assert selected_module_version(pin, spec, flag, FLOOR) == chosen
    out = capsys.readouterr().out
    assert said in out
    assert said or not out.strip()


def test_a_spec_pin_that_disagrees_with_an_old_pin_still_stops() -> None:
    pin = ModulePin("arena-cluster-nebius", "1.2.0", "sha256:x", "nebius.v1", ())

    with pytest.raises(click.ClickException, match="Pass --module-version"):
        selected_module_version(pin, "1.1.0", None, FLOOR)


def nebius_tf_text() -> str:
    """Return every ``.tf`` file of the bundled Nebius module concatenated."""
    return "\n".join(
        path.read_text() for path in sorted((MODULES / "nebius").glob("*.tf"))
    )


def nebius_plan(role: str = "both", **variables: object) -> Module:
    """Return the bundled Nebius module planned for Arena's own cluster spec."""
    spec = ClusterSpec.from_dict({**NEBIUS_SPEC, "role": role})
    values = {"cluster_name": spec.name, **spec.terraform_values(), **variables}
    return Module(nebius_tf_text(), values)


NEBIUS_WORKER = {
    "name": "gpu",
    "min_node_count": 0,
    "max_node_count": 1,
    "platform": "gpu-h200-sxm",
    "preset": "8gpu-128vcpu-1600gb",
    "gpu_drivers_preset": "cuda12",
}


def test_every_nebius_node_can_only_view_the_cluster_project() -> None:
    plan = nebius_plan(workers=[NEBIUS_WORKER])
    node_groups = plan.resources("nebius_mk8s_v1_node_group")
    (account,) = {
        group["template"]["service_account_id"] for group in node_groups.values()
    }

    assert node_groups.keys() == {
        "nebius_mk8s_v1_node_group.arena",
        "nebius_mk8s_v1_node_group.edge[0]",
        'nebius_mk8s_v1_node_group.worker["gpu"]',
    }
    assert account == "nebius_iam_v1_service_account.arena[0].id"
    groups = [
        membership["parent_id"]
        for membership in plan.resources("nebius_iam_v1_group_membership").values()
        if membership["member_id"] == account
    ]
    assert groups == ["nebius_iam_v1_group.nodes[0].id"]
    nodes = plan.resources("nebius_iam_v1_group")["nebius_iam_v1_group.nodes[0]"]
    assert (nodes["name"], nodes["parent_id"]) == (
        f"{NEBIUS_SPEC['name']}-nodes",
        NEBIUS_SPEC["nebius"]["tenant_id"],
    )
    assert [
        (permit["role"], permit["resource_id"])
        for permit in plan.resources("nebius_iam_v1_access_permit").values()
        if permit["parent_id"] in groups
    ] == [("viewer", "nebius_iam_v2_project.arena[0].id")]


@pytest.mark.parametrize("group", ["arena", "edge", "worker"])
def test_nebius_nodes_wait_for_the_permit_they_pull_images_with(group: str) -> None:
    waited_for = nebius_plan().waits_for(f"nebius_mk8s_v1_node_group.{group}")

    assert {
        "nebius_iam_v1_access_permit.nodes",
        "nebius_iam_v1_group_membership.nodes",
    } <= waited_for


def test_nebius_nodes_with_a_supplied_account_get_no_group_from_arena() -> None:
    plan = nebius_plan(service_account_id="serviceaccount-e00x")

    assert [
        address
        for kind in ("group", "group_membership", "access_permit", "service_account")
        for address in plan.resources(f"nebius_iam_v1_{kind}")
        if re.search(r"\.(nodes|arena)\b", address)
    ] == []


def test_the_nebius_module_never_names_the_tenant_admins() -> None:
    assert re.findall(r"\badmins?\b", nebius_tf_text()) == []


def test_the_nebius_module_makes_and_outputs_no_private_key() -> None:
    plan = nebius_plan()

    assert plan.resources("tls_private_key") == {}
    assert plan.resources("nebius_iam_v1_auth_public_key") == {}
    assert "private_key" not in nebius_tf_text()
    assert "service_account_id" in plan.outputs
    assert "service_account_public_key_id" not in plan.outputs


def test_the_nebius_release_without_tenant_admin_is_1_5_0_of_the_same_contract() -> (
    None
):
    manifest = load_manifest(MODULES / "nebius" / "manifest.json")

    assert (manifest.version, manifest.orchestration) == ("1.5.0", "nebius.v1")


AZURE_REQUIRED_VARIABLES = frozenset(
    {
        "cluster_name",
        "name_prefix",
        "subscription_id",
        "tenant_id",
        "region",
        "regions",
        "network_cidr",
        "machine_type",
        "host_min_node_count",
        "host_max_node_count",
        "storage_account_name",
        "storage_bucket_name",
    }
)
AZURE_ALL_VARIABLES = AZURE_REQUIRED_VARIABLES | frozenset(
    {
        "kubernetes_version",
        "provision_shared_filesystem",
        "filesystem_size_gib",
        "edge_node",
        "edge_machine_type",
        "edge_source_ranges",
        "system_single_zone",
        "system_zone_candidates",
    }
)
AZURE_EXPECTED_STORAGE_RESOURCES = frozenset(
    {
        "azurerm_resource_group.data",
        "azurerm_storage_account.arena_data",
        "azurerm_storage_container.arena_data",
        "azurerm_user_assigned_identity.operator",
        "azurerm_role_assignment.operator_data",
        "azurerm_role_assignment.operator_delegator",
    }
)


def azure_tf_text() -> str:
    """Return every ``.tf`` file of the bundled Azure module concatenated."""
    directory = MODULES / "azure"
    assert directory.is_dir(), "bundled azure module directory is missing"
    files = sorted(directory.glob("*.tf"))
    assert files, "bundled azure module has no .tf files"
    return "\n".join(path.read_text(encoding="utf-8") for path in files)


def find_matching_brace(text: str, open_index: int) -> int:
    depth = 0
    index = open_index
    in_string = False
    escaped = False
    length = len(text)
    while index < length:
        ch = text[index]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
        elif ch == "#" or (ch == "/" and index + 1 < length and text[index + 1] == "/"):
            newline = text.find("\n", index)
            index = length if newline == -1 else newline
        elif ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return index
        index += 1
    msg = "unbalanced braces in Terraform block"
    raise AssertionError(msg)


def hcl_blocks(text: str, keyword: str, label_count: int) -> dict[tuple[str, ...], str]:
    """Return ``{labels: body}`` for top-level HCL blocks of ``keyword``."""
    labels_re = r"\s+".join(r'"([^"]+)"' for _ in range(label_count))
    pattern = re.compile(rf"^{keyword}\s+{labels_re}\s*\{{", re.MULTILINE)
    found: dict[tuple[str, ...], str] = {}
    for match in pattern.finditer(text):
        open_brace = match.end() - 1
        close_brace = find_matching_brace(text, open_brace)
        found[match.groups()] = text[open_brace + 1 : close_brace]
    return found


def hcl_variable_default(body: str) -> tuple[bool, object]:
    """Return ``(has_default, parsed_value)`` for a ``variable`` block body."""
    depth = 0
    lines = body.splitlines()
    for idx, line in enumerate(lines):
        stripped = line.strip()
        if depth == 0:
            match = re.match(r"default\s*=\s*(.+)$", stripped)
            if match:
                raw = match.group(1).strip()
                if raw.startswith("[") and "]" not in raw:
                    parts = [raw]
                    for cont in lines[idx + 1 :]:
                        parts.append(cont.strip())
                        if "]" in cont:
                            break
                    raw = " ".join(parts)
                raw = re.sub(r"\s+#.*$", "", raw).strip()
                if raw == "true":
                    return True, True
                if raw == "false":
                    return True, False
                if raw.isdigit():
                    return True, int(raw)
                if raw.startswith('"') and raw.endswith('"'):
                    return True, raw[1:-1]
                if raw.startswith("[") and raw.endswith("]"):
                    items = re.findall(r'"([^"]*)"', raw)
                    return True, items
                return True, raw
        depth += stripped.count("{") - stripped.count("}")
    return False, None


def hcl_named_blocks(text: str, keyword: str) -> dict[str, str]:
    """Return ``{name: body}`` for single-label HCL blocks such as variable or output."""
    return {labels[0]: body for labels, body in hcl_blocks(text, keyword, 1).items()}


def hcl_resources(text: str) -> dict[tuple[str, str], str]:
    """Return ``{(kind, name): body}`` for every ``resource`` block."""
    return {
        (labels[0], labels[1]): body
        for labels, body in hcl_blocks(text, "resource", 2).items()
    }


HOME = "eastus2"
CLUSTER = "acme-c1a2b3d4"
SUBSCRIPTION = "00000000-0000-4000-8000-000000000000"
EDGE_SOURCES = ["198.51.100.0/24", "203.0.113.0/24"]
# The home region is not first, so a mix-up with the first region shows.
AZURE_INPUTS = {
    "cluster_name": CLUSTER,
    "name_prefix": "byoc-c1a2b",
    "subscription_id": SUBSCRIPTION,
    "tenant_id": "11111111-1111-4111-8111-111111111111",
    "region": HOME,
    "regions": ["uksouth", HOME, "westus3"],
    "network_cidr": "10.128.0.0/12",
    "machine_type": "Standard_D4as_v7",
    "host_min_node_count": 1,
    "host_max_node_count": 2,
    "storage_account_name": "arenac1a2b3d4data",
    "storage_bucket_name": f"{CLUSTER}-data",
    "edge_source_ranges": EDGE_SOURCES,
}
HOST_SUBNET = "azurerm_subnet.host"
EDGE_SUBNET = "azurerm_subnet.edge[0]"
JOB_REGIONS = (HOME, "uksouth", "westus3")
JOB_RANGES = ["10.128.32.0/19", "10.128.96.0/19", "10.143.128.0/17"]
# The 52 other regions the block has room for, region99 to region48: their list
# order is not their name order, so ranges given out by name show.
OTHER_REGIONS = [f"region{number}" for number in range(99, 47, -1)]
MOST_REGIONS = [*OTHER_REGIONS[:20], HOME, *OTHER_REGIONS[20:]]


# What an NSG rule matches and does. ``from`` is a keyword, so no class body.
Rule = TypedDict(
    "Rule",
    {
        "priority": int,
        "direction": str,
        "access": str,
        "protocol": str,
        "from": list[str],
        "from_ports": list[str],
        "to": list[str],
        "ports": list[str],
    },
)


def azure_plan(**changes: object) -> Module:
    """Return what the bundled Azure module plans for a three-region cluster."""
    return Module(azure_tf_text(), AZURE_INPUTS | changes)


def planned_ranges(plan: Module) -> dict[str, IPv4Network]:
    """Return the one range of every VNet and subnet, by address."""
    ranges = {}
    for kind, argument in (
        ("azurerm_virtual_network", "address_space"),
        ("azurerm_subnet", "address_prefixes"),
    ):
        for address, network in plan.resources(kind).items():
            (cidr,) = network[argument]
            ranges[address] = IPv4Network(cidr)
    return ranges


def cluster_ranges(plan: Module) -> dict[str, IPv4Network]:
    """Return the AKS pod and service ranges."""
    (cluster,) = plan.resources("azurerm_kubernetes_cluster").values()
    (network,) = cluster.sections("network_profile")
    return {name: IPv4Network(network[name]) for name in ("pod_cidr", "service_cidr")}


def job_resource(kind: str, region: str) -> str:
    return f'{kind}.jobs["{region}"]'


def subnet_rules(plan: Module, subnet: str) -> list[Rule]:
    """Return every rule on the subnet's one NSG, by priority, whichever spelling each uses."""
    guarding = [
        association["network_security_group_id"]
        for association in plan.resources(
            "azurerm_subnet_network_security_group_association"
        ).values()
        if association["subnet_id"] == f"{subnet}.id"
    ]
    assert len(guarding) == 1, f"{subnet} needs one NSG, has {guarding}"
    nsg = plan.resources("azurerm_network_security_group")[
        guarding[0].removesuffix(".id")
    ]
    # Terraform deletes the provisioner's rules from an NSG that has inline ones.
    assert nsg.get("security_rule") is None
    assert nsg.sections("security_rule") == []
    own_range = plan.resources("azurerm_subnet")[subnet]["address_prefixes"]

    def items(rule: Section, *names: str) -> list[str]:
        values = [rule.get(name) for name in names]
        return sorted(
            str(item)
            for value in values
            if value is not None
            for item in (value if isinstance(value, list) else [value])
        )

    rules: list[Rule] = [
        {
            "priority": rule["priority"],
            "direction": rule["direction"],
            "access": rule["access"],
            "protocol": rule["protocol"],
            "from": items(
                rule,
                "source_address_prefix",
                "source_address_prefixes",
                "source_application_security_group_ids",
            ),
            "from_ports": items(rule, "source_port_range", "source_port_ranges"),
            "to": [
                "*" if item in own_range else item
                for item in items(
                    rule,
                    "destination_address_prefix",
                    "destination_address_prefixes",
                    "destination_application_security_group_ids",
                )
            ],
            "ports": items(rule, "destination_port_range", "destination_port_ranges"),
        }
        for rule in plan.resources("azurerm_network_security_rule").values()
        if rule["network_security_group_name"] == nsg["name"]
    ]
    return sorted(rules, key=lambda rule: rule["priority"])


def role_grants(
    plan: Module, identity: str | None = None
) -> list[tuple[str, str | frozenset[str]]]:
    """Return ``(scope, role)`` for an identity's role assignments, or for all of them.

    A built-in role is its name and a custom one is the set of its actions.
    """
    grants: list[tuple[str, str | frozenset[str]]] = []
    for assignment in plan.resources("azurerm_role_assignment").values():
        holder = f"azurerm_user_assigned_identity.{identity}.principal_id"
        if identity is not None and assignment["principal_id"] != holder:
            continue
        role = assignment.get("role_definition_name")
        if role is None:
            definition = assignment["role_definition_id"].rpartition(".")[0]
            role = custom_roles(plan)[definition]
        grants.append((assignment["scope"], role))
    return grants


def custom_roles(plan: Module) -> dict[str, frozenset[str]]:
    """Return ``{address: actions}`` for every custom role the module defines."""
    roles = {}
    for address, role in plan.resources("azurerm_role_definition").items():
        (permissions,) = role.sections("permissions")
        assert set(permissions.body.attributes) == {"actions"}, address
        roles[address] = frozenset(permissions["actions"])
    return roles


def copy_azure_module(dest: Path) -> Path:
    """Copy the bundled Azure module into ``dest`` for mutation tests."""
    source = MODULES / "azure"
    assert source.is_dir(), "bundled azure module directory is missing"
    dest.mkdir(parents=True, exist_ok=True)
    for path in source.iterdir():
        if path.is_file():
            (dest / path.name).write_bytes(path.read_bytes())
    return dest


@pytest.mark.parametrize(
    "text", ['"%{ if var.on }a%{ endif }"', '"a-%{ for x in var.xs }${x}%{ endfor }"']
)
def test_terraform_values_refuses_template_directives(text: str) -> None:
    with pytest.raises(AssertionError, match="cannot read the template"):
        evaluate(text, {"var": {"on": True, "xs": ["b"]}})


def test_azure_v1_contract_and_module_name_match_design() -> None:
    required_outputs = frozenset(
        {
            "cluster_name",
            "context",
            "region",
            "subscription_id",
            "resource_group",
            "storage_bucket",
            "job_network",
        }
    )
    required_resources = frozenset(
        {
            "azurerm_kubernetes_cluster.arena",
            "azurerm_resource_group.arena",
            "azurerm_resource_group.jobs",
            "azurerm_resource_group.data",
            *AZURE_EXPECTED_STORAGE_RESOURCES,
        }
    )

    assert MODULE_NAMES["azure"] == "arena-cluster-azure"
    assert "azure.v1" in CONTRACTS
    contract = CONTRACTS["azure.v1"]
    assert contract == module_catalog.AZURE_V1
    assert contract.name == "azure.v1"
    assert contract.provider == "azure"
    assert contract.required_outputs == required_outputs
    assert set(module_catalog.AZURE_STORAGE_RESOURCES) == (
        AZURE_EXPECTED_STORAGE_RESOURCES
    )
    assert set(contract.required_resources) == required_resources
    assert contract.retain_on_destroy == module_catalog.AZURE_STORAGE_RESOURCES
    assert contract.pre_apply_targets == ()
    assert contract.always_destroy_excluded == ()
    assert AZURE_REQUIRED_VARIABLES <= contract.variables <= AZURE_ALL_VARIABLES


def test_azure_bundled_manifest_declares_v1_release_and_module_files() -> None:
    manifest = load_manifest(MODULES / "azure" / "manifest.json")

    assert manifest.name == "arena-cluster-azure"
    assert manifest.provider == "azure"
    assert manifest.version == "1.3.0"
    assert manifest.orchestration == "azure.v1"
    assert manifest.terraform_version == ">= 1.10.0"
    assert {"main.tf", "network.tf", "identity.tf", "outputs.tf", "variables.tf"} == (
        set(manifest.files)
    )


def test_check_module_rejects_azure_module_when_required_output_is_removed(
    tmp_path: Path,
) -> None:
    directory = copy_azure_module(tmp_path / "azure")
    outputs_path = directory / "outputs.tf"
    text = outputs_path.read_text(encoding="utf-8")
    match = re.search(r'^output\s+"job_network"\s*\{', text, re.MULTILINE)
    assert match is not None
    end = find_matching_brace(text, match.end() - 1)
    outputs_path.write_text(text[: match.start()] + text[end + 1 :], encoding="utf-8")
    raw = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    raw["digest"] = module_digest(directory, tuple(raw["files"]))
    (directory / "manifest.json").write_text(json.dumps(raw), encoding="utf-8")

    with pytest.raises(click.ClickException, match="missing outputs: job_network"):
        check_module(directory, load_manifest(directory / "manifest.json"))


def test_check_module_rejects_azure_module_when_required_resource_is_removed(
    tmp_path: Path,
) -> None:
    directory = copy_azure_module(tmp_path / "azure")
    removed = False
    for path in sorted(directory.glob("*.tf")):
        text = path.read_text(encoding="utf-8")
        match = re.search(
            r'^resource\s+"azurerm_storage_account"\s+"arena_data"\s*\{',
            text,
            re.MULTILINE,
        )
        if match is not None:
            end = find_matching_brace(text, match.end() - 1)
            path.write_text(text[: match.start()] + text[end + 1 :], encoding="utf-8")
            removed = True
            break
    assert removed, "azurerm_storage_account.arena_data not found in bundled module"
    raw = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    raw["digest"] = module_digest(directory, tuple(raw["files"]))
    (directory / "manifest.json").write_text(json.dumps(raw), encoding="utf-8")

    with pytest.raises(
        click.ClickException,
        match=r"missing resources: azurerm_storage_account\.arena_data",
    ):
        check_module(directory, load_manifest(directory / "manifest.json"))


def test_check_module_rejects_azure_module_when_digest_changes(tmp_path: Path) -> None:
    directory = copy_azure_module(tmp_path / "azure")
    main_tf = directory / "main.tf"
    main_tf.write_text(
        main_tf.read_text(encoding="utf-8") + "\n# tampered\n", encoding="utf-8"
    )

    with pytest.raises(click.ClickException, match="Digest mismatch for module"):
        check_module(directory, load_manifest(directory / "manifest.json"))


def test_azure_module_declares_design_variables_defaults_and_gcp_parity() -> None:
    shared_gcp_variables = frozenset(
        {
            "cluster_name",
            "name_prefix",
            "region",
            "regions",
            "network_cidr",
            "machine_type",
            "host_min_node_count",
            "host_max_node_count",
            "storage_bucket_name",
            "edge_node",
            "edge_machine_type",
            "edge_source_ranges",
        }
    )
    text = azure_tf_text()
    variables = hcl_named_blocks(text, "variable")
    gcp_variables = hcl_named_blocks(
        (MODULES / "gcp" / "variables.tf").read_text(encoding="utf-8"), "variable"
    )

    assert set(variables) == AZURE_ALL_VARIABLES
    assert shared_gcp_variables <= set(gcp_variables) & set(variables)

    for name in AZURE_REQUIRED_VARIABLES:
        has_default, _ = hcl_variable_default(variables[name])
        assert not has_default, f"{name} must not have a default"

    expected_defaults = {
        "provision_shared_filesystem": False,
        "filesystem_size_gib": 256,
        "edge_node": True,
        "edge_machine_type": "Standard_D2as_v7",
        "edge_source_ranges": ["0.0.0.0/0"],
        "system_single_zone": False,
        "system_zone_candidates": "null",
    }
    for name, expected in expected_defaults.items():
        has_default, value = hcl_variable_default(variables[name])
        assert has_default, f"{name} must have a default"
        assert value == expected, f"{name} default {value!r} != {expected!r}"

    assert "^[a-z][a-z0-9-]{0,30}-[a-z0-9]{8}$" in variables["cluster_name"]
    assert "^byoc-[a-z][a-z0-9]{2,4}$" in variables["name_prefix"]
    assert "[0-9a-f]{8}" in variables["subscription_id"]
    assert "[0-9a-f]{8}" in variables["tenant_id"]
    assert '"/12"' in variables["network_cidr"]
    assert "cidrsubnet" in variables["network_cidr"]
    assert "var.host_min_node_count" in variables["host_max_node_count"]
    assert "^arena[a-z0-9]{8}data$" in variables["storage_account_name"]
    assert "100" in variables["filesystem_size_gib"]
    assert "cidrnetmask" in variables["edge_source_ranges"]


def test_azure_shared_filesystem_is_off_by_default_and_gated() -> None:
    text = azure_tf_text()
    variables = hcl_named_blocks(text, "variable")
    resources = hcl_resources(text)
    outputs = hcl_named_blocks(text, "output")

    assert hcl_variable_default(variables["provision_shared_filesystem"]) == (
        True,
        False,
    )
    for address in (
        ("azurerm_storage_account", "files"),
        ("azurerm_storage_share", "shared"),
    ):
        assert address in resources, f"{address[0]}.{address[1]} is missing"
        assert re.search(
            r"count\s*=\s*var\.provision_shared_filesystem\s*\?\s*1\s*:\s*0",
            resources[address],
        ), f"{address[0]}.{address[1]} must be gated by var.provision_shared_filesystem"

    assert "storage_class_name" in outputs
    assert "var.provision_shared_filesystem" in outputs["storage_class_name"]
    assert "null" in outputs["storage_class_name"]


def test_azure_edge_resources_are_gated_with_expected_label_and_taint() -> None:
    text = azure_tf_text()
    resources = hcl_resources(text)
    edge_resources = {
        address: body
        for address, body in resources.items()
        if "edge" in address[1]
        or (
            address[0] == "azurerm_kubernetes_cluster_node_pool"
            and '"arena.agilerl.com/role"' in body
        )
    }

    assert edge_resources, "no edge resources declared"
    for address, body in edge_resources.items():
        assert re.search(r"\b(count|for_each)\s*=.*var\.edge_node", body), (
            f"{address[0]}.{address[1]} must be gated on var.edge_node"
        )

    edge_pools = [
        body
        for (kind, _), body in edge_resources.items()
        if kind == "azurerm_kubernetes_cluster_node_pool"
    ]
    edge_subnets = [
        body for (kind, _), body in edge_resources.items() if kind == "azurerm_subnet"
    ]
    assert edge_pools, "edge node pool is missing"
    assert edge_subnets, "edge subnet is missing"

    pool_body = "\n".join(edge_pools)
    assert re.search(r'"arena\.agilerl\.com/role"\s*=\s*"edge"', pool_body)
    assert "arena.agilerl.com/pool=edge:NoSchedule" in pool_body


def test_azure_edge_subnet_admits_only_80_and_443_from_edge_source_ranges() -> None:
    rules = [
        rule
        for rule in subnet_rules(azure_plan(), EDGE_SUBNET)
        if rule["access"] == "Allow" and rule["protocol"] != "Udp"
    ]

    assert sorted(port for rule in rules for port in rule["ports"]) == ["443", "80"]
    for rule in rules:
        assert rule == {
            "priority": rule["priority"],
            "direction": "Inbound",
            "access": "Allow",
            "protocol": "Tcp",
            "from": EDGE_SOURCES,
            "from_ports": ["*"],
            "to": ["*"],
            "ports": rule["ports"],
        }


def test_azure_edge_node_has_a_public_address() -> None:
    (pool,) = azure_plan().resources("azurerm_kubernetes_cluster_node_pool").values()

    assert pool.get("node_public_ip_enabled") is True


@pytest.mark.parametrize("subnet", [HOST_SUBNET, EDGE_SUBNET])
def test_azure_host_and_edge_subnets_admit_only_the_tunnel_from_job_networks(
    subnet: str,
) -> None:
    rules = [
        rule
        for rule in subnet_rules(azure_plan(), subnet)
        if subnet == HOST_SUBNET or rule["from"] != EDGE_SOURCES
    ]

    assert len(rules) == 2
    allow, deny = rules
    assert allow["priority"] < deny["priority"]
    assert allow == {
        "priority": allow["priority"],
        "direction": "Inbound",
        "access": "Allow",
        "protocol": "Udp",
        "from": JOB_RANGES,
        "from_ports": ["*"],
        "to": ["*"],
        "ports": ["51820"],
    }
    # Every other region's whole VNet; at home the host shares the job VNet.
    assert deny == {
        "priority": deny["priority"],
        "direction": "Inbound",
        "access": "Deny",
        "protocol": "*",
        "from": ["10.128.0.0/18", "10.128.64.0/18", "10.143.128.0/17"],
        "from_ports": ["*"],
        "to": ["*"],
        "ports": ["*"],
    }


@pytest.mark.parametrize("subnet", [HOST_SUBNET, EDGE_SUBNET])
@pytest.mark.parametrize("regions", [[HOME], MOST_REGIONS], ids=["one", "53"])
def test_azure_host_and_edge_rules_name_exactly_the_job_ranges_in_use(
    regions: list[str], subnet: str
) -> None:
    plan = azure_plan(regions=regions)
    ranges = planned_ranges(plan)
    home_jobs = ranges[job_resource("azurerm_subnet", HOME)]
    others = [region for region in regions if region != HOME]

    allow, deny = (
        rule for rule in subnet_rules(plan, subnet) if rule["from"] != EDGE_SOURCES
    )

    assert (allow["access"], deny["access"]) == ("Allow", "Deny")
    assert allow["from"] == sorted(
        str(ranges[job_resource("azurerm_subnet", region)]) for region in regions
    )
    assert deny["from"] == sorted(
        [
            str(home_jobs),
            *(
                str(ranges[f'azurerm_virtual_network.job_region["{region}"]'])
                for region in others
            ),
        ]
    )


def test_azure_edge_denies_job_networks_before_it_admits_edge_source_ranges() -> None:
    rules = subnet_rules(azure_plan(), EDGE_SUBNET)

    # The default edge_source_ranges holds every address, job VMs' included.
    denied = [rule["priority"] for rule in rules if rule["access"] == "Deny"]
    public = [rule["priority"] for rule in rules if "443" in rule["ports"]]
    assert denied
    assert public
    assert max(denied) < min(public)


@pytest.mark.parametrize("region", JOB_REGIONS)
def test_azure_job_nsgs_admit_only_ssh_and_k3s_from_the_host_subnet(
    region: str,
) -> None:
    assert subnet_rules(azure_plan(), job_resource("azurerm_subnet", region)) == [
        {
            "priority": 100,
            "direction": "Inbound",
            "access": "Allow",
            "protocol": "Tcp",
            "from": ["10.143.0.0/20"],
            "from_ports": ["*"],
            "to": ["*"],
            "ports": ["22", "6443"],
        },
        {
            "priority": 4000,
            "direction": "Inbound",
            "access": "Deny",
            "protocol": "*",
            "from": ["VirtualNetwork"],
            "from_ports": ["*"],
            "to": ["*"],
            "ports": ["*"],
        },
    ]


def test_azure_subnets_have_no_default_outbound_access() -> None:
    subnets = azure_plan().resources("azurerm_subnet")

    assert {
        address: subnet.get("default_outbound_access_enabled")
        for address, subnet in subnets.items()
    } == {
        HOST_SUBNET: False,
        EDGE_SUBNET: False,
        **{job_resource("azurerm_subnet", region): False for region in JOB_REGIONS},
    }


def test_azure_home_nat_gateway_serves_the_host_edge_and_home_job_subnets() -> None:
    plan = azure_plan()
    served = {
        association["subnet_id"]: association["nat_gateway_id"]
        for association in plan.resources(
            "azurerm_subnet_nat_gateway_association"
        ).values()
    }
    addressed = {
        association["nat_gateway_id"]
        for association in plan.resources(
            "azurerm_nat_gateway_public_ip_association"
        ).values()
    }

    # The provisioner opens and closes the other job regions' gateways.
    assert set(served) == {
        f"{HOST_SUBNET}.id",
        f"{EDGE_SUBNET}.id",
        f"{job_resource('azurerm_subnet', HOME)}.id",
    }
    assert set(served.values()) == addressed
    assert len(addressed) == 1


def test_azure_cluster_sends_its_egress_through_the_nat_gateway() -> None:
    (network,) = (
        azure_plan()
        .resources("azurerm_kubernetes_cluster")["azurerm_kubernetes_cluster.arena"]
        .sections("network_profile")
    )

    assert network.get("outbound_type") == "userAssignedNATGateway"


@pytest.mark.parametrize(
    "kind",
    [
        "azurerm_subnet_nat_gateway_association",
        "azurerm_nat_gateway_public_ip_association",
    ],
)
def test_azure_cluster_is_created_after_its_nat_gateway_is_ready(kind: str) -> None:
    plan = azure_plan()
    needed = {
        address
        for address, association in plan.resources(kind).items()
        if association.get("subnet_id") in (None, f"{HOST_SUBNET}.id")
    }

    assert needed
    assert needed <= plan.waits_for("azurerm_kubernetes_cluster.arena")


@pytest.mark.parametrize("account", ["arena_data", "files[0]"])
def test_azure_storage_accounts_take_no_shared_keys(account: str) -> None:
    accounts = azure_plan(provision_shared_filesystem=True).resources(
        "azurerm_storage_account"
    )

    assert (
        accounts[f"azurerm_storage_account.{account}"].get("shared_access_key_enabled")
        is False
    )


def test_azure_storage_accounts_forbid_public_access_to_anything_in_them() -> None:
    accounts = azure_plan(provision_shared_filesystem=True).resources(
        "azurerm_storage_account"
    )

    # azurerm allows public access when the argument is left out.
    assert {
        address: account.get("allow_nested_items_to_be_public")
        for address, account in accounts.items()
    } == {
        "azurerm_storage_account.arena_data": False,
        "azurerm_storage_account.files[0]": False,
    }


def test_azure_data_account_has_hierarchical_storage_and_its_exact_settings() -> None:
    account = azure_plan().resources("azurerm_storage_account")[
        "azurerm_storage_account.arena_data"
    ]

    assert {name: account[name] for name in account.body.attributes} == {
        "name": "arenac1a2b3d4data",
        "resource_group_name": f"{CLUSTER}-data",
        "location": HOME,
        "account_kind": "StorageV2",
        "account_tier": "Standard",
        "account_replication_type": "LRS",
        "is_hns_enabled": True,
        "min_tls_version": "TLS1_2",
        "shared_access_key_enabled": False,
        "allow_nested_items_to_be_public": False,
        "tags": {"managed-by": "arena", "arena-cluster": CLUSTER},
    }
    assert account.body.blocks == []


def test_azure_data_container_is_private() -> None:
    (container,) = azure_plan().resources("azurerm_storage_container").values()

    assert container.get("container_access_type") == "private"


@pytest.mark.parametrize(
    ("edge_node", "subnets"),
    [(True, [EDGE_SUBNET, HOST_SUBNET]), (False, [HOST_SUBNET])],
    ids=["with-edge", "without-edge"],
)
def test_azure_shared_filesystem_admits_exactly_the_host_and_edge_subnets(
    edge_node: bool, subnets: list[str]
) -> None:
    plan = azure_plan(provision_shared_filesystem=True, edge_node=edge_node)
    account = plan.resources("azurerm_storage_account")[
        "azurerm_storage_account.files[0]"
    ]

    (rules,) = account.sections("network_rules")

    assert rules.get("default_action") == "Deny"
    assert not rules.get("ip_rules")
    assert rules.sections("private_link_access") == []
    assert sorted(rules["virtual_network_subnet_ids"]) == [
        f"{subnet}.id" for subnet in subnets
    ]


@pytest.mark.parametrize(
    "subnet",
    [
        HOST_SUBNET,
        EDGE_SUBNET,
        *(job_resource("azurerm_subnet", region) for region in JOB_REGIONS),
    ],
)
def test_azure_every_subnet_has_the_storage_endpoint(subnet: str) -> None:
    subnets = azure_plan().resources("azurerm_subnet")

    assert "Microsoft.Storage" in (subnets[subnet].get("service_endpoints") or [])


@pytest.mark.parametrize(
    ("argument", "value"),
    [("local_account_disabled", True), ("run_command_enabled", False)],
)
def test_azure_cluster_has_no_second_way_in(argument: str, value: bool) -> None:
    (cluster,) = azure_plan().resources("azurerm_kubernetes_cluster").values()

    assert cluster.get(argument) is value


def test_azure_every_node_pool_sets_max_surge() -> None:
    plan = azure_plan()
    (cluster,) = plan.resources("azurerm_kubernetes_cluster").values()
    pools = [
        *cluster.sections("default_node_pool"),
        *plan.resources("azurerm_kubernetes_cluster_node_pool").values(),
    ]

    surges = {
        pool["name"]: [
            settings.get("max_surge") for settings in pool.sections("upgrade_settings")
        ]
        for pool in pools
    }

    assert surges.keys() == {"system", "edge"}
    for surge in surges.values():
        assert len(surge) == 1
        assert surge[0]


def test_azure_edge_pool_can_change_machine_type() -> None:
    (pool,) = azure_plan().resources("azurerm_kubernetes_cluster_node_pool").values()

    temporary = pool.get("temporary_name_for_rotation")

    # What AKS takes as a Linux pool name.
    assert temporary is not None
    assert re.fullmatch(r"[a-z][a-z0-9]{0,11}", temporary)
    assert temporary not in (pool["name"], "system")


def test_azure_module_takes_azurerm_4_65_up_to_5() -> None:
    (terraform,) = (
        body for kind, _, body in azure_plan().body.blocks if kind == "terraform"
    )
    (providers,) = (
        body for kind, _, body in terraform.blocks if kind == "required_providers"
    )

    version = re.search(r'\bversion\s*=\s*"([^"]+)"', providers.attributes["azurerm"])

    assert version is not None
    assert {part.strip() for part in version[1].split(",")} == {">= 4.65", "< 5.0"}


def test_azure_kubernetes_version_is_pinned_above_minimum_with_no_region_lookup() -> (
    None
):
    text = azure_tf_text()
    variables = hcl_named_blocks(text, "variable")
    data_sources = hcl_blocks(text, "data", 2)

    has_default, default_version = hcl_variable_default(variables["kubernetes_version"])
    assert has_default
    assert isinstance(default_version, str)
    assert re.fullmatch(r"1\.[0-9]+", default_version)
    assert supported_kubernetes_version(default_version) == default_version
    assert not any(
        kind == "azurerm_kubernetes_service_versions" for kind, _ in data_sources
    )


def test_azure_kubernetes_version_floor_is_min_kubernetes_version() -> None:
    variables = hcl_named_blocks(azure_tf_text(), "variable")
    code = "\n".join(statements(variables["kubernetes_version"]))

    floors = re.findall(r">=\s*(\d+)", code)

    assert [f"1.{minor}" for minor in floors] == [
        CLUSTER_DEFAULTS.min_kubernetes_version
    ]


def test_azure_resource_groups_are_terraform_managed_from_cluster_name() -> None:
    text = azure_tf_text()
    variables = hcl_named_blocks(text, "variable")
    resources = hcl_resources(text)
    data_sources = hcl_blocks(text, "data", 2)
    providers = hcl_named_blocks(text, "provider")

    assert [name for name in variables if "group" in name.lower()] == []
    assert not any(kind == "azurerm_resource_group" for kind, _ in data_sources)
    assert re.search(
        r'name\s*=\s*"?(\$\{)?var\.cluster_name(\})?"?',
        resources[("azurerm_resource_group", "arena")],
    )
    assert re.search(
        r'name\s*=\s*"\$\{var\.cluster_name\}-jobs"',
        resources[("azurerm_resource_group", "jobs")],
    )
    assert re.search(
        r'name\s*=\s*"\$\{var\.cluster_name\}-data"',
        resources[("azurerm_resource_group", "data")],
    )
    assert re.search(
        r'node_resource_group\s*=\s*"\$\{var\.cluster_name\}-nodes"',
        resources[("azurerm_kubernetes_cluster", "arena")],
    )
    assert "azurerm" in providers
    assert not re.search(
        r"prevent_deletion_if_contains_resources\s*=\s*false", providers["azurerm"]
    )


def test_azure_outputs_match_contract_and_expose_no_secrets() -> None:
    expected_outputs = frozenset(
        {
            "cluster_name",
            "cluster_id",
            "context",
            "region",
            "subscription_id",
            "resource_group",
            "storage_account",
            "storage_bucket",
            "storage_class_name",
            "filesystem_id",
            "job_network",
        }
    )
    text = azure_tf_text()
    outputs = hcl_named_blocks(text, "output")

    assert set(outputs) == expected_outputs
    forbidden_name_parts = (
        "key",
        "secret",
        "sas",
        "token",
        "connection_string",
        "kubeconfig",
        "kube_config",
        "password",
    )
    forbidden_refs = (
        "primary_access_key",
        "secondary_access_key",
        "primary_connection_string",
        "secondary_connection_string",
        "primary_blob_connection_string",
        "kube_config",
        "kube_admin_config",
        "sas_token",
        "client_key",
        "password",
    )
    for name, body in outputs.items():
        lowered = name.lower()
        assert not any(part in lowered for part in forbidden_name_parts), name
        assert not any(ref in body for ref in forbidden_refs), (
            f"output {name} must not expose credentials"
        )


def test_azure_resource_group_output_is_the_main_group() -> None:
    plan = azure_plan()

    main = plan.resources("azurerm_resource_group")["azurerm_resource_group.arena"]
    assert plan.outputs["resource_group"] == main["name"] == CLUSTER


@pytest.mark.parametrize(
    ("provisioned", "filesystem_id"),
    [(True, "azurerm_storage_share.shared[0].id"), (False, None)],
    ids=["on", "off"],
)
def test_azure_filesystem_id_is_the_shares_id_or_null(
    provisioned: bool, filesystem_id: str | None
) -> None:
    plan = azure_plan(provision_shared_filesystem=provisioned)

    assert "filesystem_id" in plan.outputs
    assert plan.outputs["filesystem_id"] == filesystem_id


@pytest.mark.parametrize(
    ("regions", "others"),
    [
        ([HOME], {}),
        (
            ["uksouth", HOME, "westus3"],
            {"uksouth": "10.128.0.0/18", "westus3": "10.128.64.0/18"},
        ),
    ],
    ids=["home-only", "three-regions"],
)
def test_azure_job_network_output_describes_every_job_region(
    regions: list[str], others: dict[str, str]
) -> None:
    def network(region: str, vnet: str) -> dict[str, object]:
        nsg = job_resource("azurerm_network_security_group", region)
        return {
            "subnetId": f"{job_resource('azurerm_subnet', region)}.id",
            "networkSecurityGroupId": f"{nsg}.id",
            "vnetCidr": vnet,
        }

    egress = {"egress": {"resourceGroup": f"{CLUSTER}-jobs"}}
    identity = "azurerm_user_assigned_identity"

    assert azure_plan(regions=regions).outputs["job_network"] == {
        "provisionerClientId": f"{identity}.provisioner.client_id",
        "operatorClientId": f"{identity}.operator.client_id",
        "jobIdentityId": f"{identity}.job.id",
        "resourceGroup": f"{CLUSTER}-jobs",
        **network(HOME, "10.143.0.0/16"),
        "regions": {
            region: network(region, vnet) | egress for region, vnet in others.items()
        },
    }


def test_azure_networks_take_their_places_in_network_cidr() -> None:
    plan = azure_plan()
    (cluster,) = plan.resources("azurerm_kubernetes_cluster").values()
    (network,) = cluster.sections("network_profile")

    assert {
        address: vnet["address_space"]
        for address, vnet in plan.resources("azurerm_virtual_network").items()
    } == {
        "azurerm_virtual_network.host": ["10.143.0.0/16"],
        'azurerm_virtual_network.job_region["uksouth"]': ["10.128.0.0/18"],
        'azurerm_virtual_network.job_region["westus3"]': ["10.128.64.0/18"],
    }
    assert {
        address: subnet["address_prefixes"]
        for address, subnet in plan.resources("azurerm_subnet").items()
    } == {
        HOST_SUBNET: ["10.143.0.0/20"],
        EDGE_SUBNET: ["10.143.16.0/24"],
        job_resource("azurerm_subnet", HOME): ["10.143.128.0/17"],
        job_resource("azurerm_subnet", "uksouth"): ["10.128.32.0/19"],
        job_resource("azurerm_subnet", "westus3"): ["10.128.96.0/19"],
    }
    assert network["network_plugin_mode"] == "overlay"
    assert network["pod_cidr"] == "10.142.0.0/16"
    assert network["service_cidr"] == "10.141.0.0/20"


def test_azure_module_region_limit_matches_shared_default() -> None:
    limit = CLUSTER_DEFAULTS.providers["azure"].max_job_regions
    regions = [HOME, *[f"region{i}" for i in range(limit - 1)]]
    assert azure_plan(regions=regions).refusals("regions") == []
    assert azure_plan(regions=[*regions, "extra"]).refusals("regions")


@pytest.mark.parametrize("regions", [[HOME], MOST_REGIONS], ids=["one", "53"])
def test_azure_module_accepts_1_to_53_regions(regions: list[str]) -> None:
    assert azure_plan(regions=regions).refusals("regions") == []


@pytest.mark.parametrize(
    "regions",
    [[*MOST_REGIONS, "region47"], [HOME, "uksouth", "uksouth"], [], ["uksouth"]],
    ids=["54", "duplicate", "none", "without-home"],
)
def test_azure_module_refuses_other_region_lists_and_gives_the_limit(
    regions: list[str],
) -> None:
    (message,) = azure_plan(regions=regions).refusals("regions")

    assert re.search(r"\b53\b", message), message


@pytest.mark.parametrize(
    "regions",
    [[HOME], ["uksouth", HOME, "westus3"], MOST_REGIONS],
    ids=["one", "three", "53"],
)
def test_azure_home_layout_is_the_same_for_any_number_of_regions(
    regions: list[str],
) -> None:
    plan = azure_plan(regions=regions)
    ranges = planned_ranges(plan) | cluster_ranges(plan)

    expected = {
        "azurerm_virtual_network.host": "10.143.0.0/16",
        HOST_SUBNET: "10.143.0.0/20",
        EDGE_SUBNET: "10.143.16.0/24",
        job_resource("azurerm_subnet", HOME): "10.143.128.0/17",
        "pod_cidr": "10.142.0.0/16",
        "service_cidr": "10.141.0.0/20",
    }
    assert {name: str(ranges[name]) for name in expected} == expected


@pytest.mark.parametrize(
    ("place", "vnet", "jobs"),
    [
        (1, "10.128.0.0/18", "10.128.32.0/19"),
        (27, "10.134.128.0/18", "10.134.160.0/19"),
        (52, "10.140.192.0/18", "10.140.224.0/19"),
    ],
)
def test_azure_nth_other_region_gets_the_nth_18_and_its_upper_19(
    place: int, vnet: str, jobs: str
) -> None:
    plan = azure_plan(regions=MOST_REGIONS)
    region = OTHER_REGIONS[place - 1]
    ranges = planned_ranges(plan)

    assert str(ranges[f'azurerm_virtual_network.job_region["{region}"]']) == vnet
    assert str(ranges[job_resource("azurerm_subnet", region)]) == jobs
    assert plan.outputs["job_network"]["regions"][region]["vnetCidr"] == vnet


def test_azure_53_regions_fit_inside_network_cidr() -> None:
    plan = azure_plan(regions=MOST_REGIONS)
    block = IPv4Network("10.128.0.0/12")
    ranges = planned_ranges(plan)

    # A VNet per region, and a job subnet per region beside the host and edge.
    assert len(ranges) == 53 + 55
    assert [name for name, range_ in ranges.items() if not range_.subnet_of(block)] == (
        []
    )


def test_azure_53_regions_overlap_nothing() -> None:
    plan = azure_plan(regions=MOST_REGIONS)
    ranges = planned_ranges(plan)
    vnets = {
        vnet["name"]: address
        for address, vnet in plan.resources("azurerm_virtual_network").items()
    }
    subnets = plan.resources("azurerm_subnet")
    separate = {address: ranges[address] for address in vnets.values()}
    separate |= cluster_ranges(plan)

    assert [
        (one, other)
        for group in (separate, {address: ranges[address] for address in subnets})
        for one, other in combinations(group, 2)
        if group[one].overlaps(group[other])
    ] == []
    assert [
        address
        for address, subnet in subnets.items()
        if not ranges[address].subnet_of(ranges[vnets[subnet["virtual_network_name"]]])
    ] == []


@pytest.mark.parametrize(
    ("regions", "added"),
    [
        # Named to sort before every region already there.
        (["uksouth", HOME, "westus3"], "australiaeast"),
        (MOST_REGIONS[:-1], MOST_REGIONS[-1]),
    ],
    ids=["fourth", "53rd"],
)
def test_azure_appending_a_region_moves_no_range(
    regions: list[str], added: str
) -> None:
    before = planned_ranges(azure_plan(regions=regions))
    after = planned_ranges(azure_plan(regions=[*regions, added]))

    assert job_resource("azurerm_subnet", added) in after.keys() - before.keys()
    assert {address: after[address] for address in before} == before


def test_azure_job_vnets_peer_both_ways_with_the_host_vnet() -> None:
    plan = azure_plan()
    names = {
        vnet["name"]: f"{address}.id"
        for address, vnet in plan.resources("azurerm_virtual_network").items()
    }

    peerings = {
        (
            names[peering["virtual_network_name"]],
            peering["remote_virtual_network_id"],
        ): peering.get("allow_virtual_network_access")
        for peering in plan.resources("azurerm_virtual_network_peering").values()
    }

    host = "azurerm_virtual_network.host.id"
    others = [
        f'azurerm_virtual_network.job_region["{region}"].id'
        for region in ("uksouth", "westus3")
    ]
    assert peerings == {
        pair: True for other in others for pair in ((host, other), (other, host))
    }


@pytest.mark.parametrize("edge_node", [True, False], ids=["with-edge", "without-edge"])
def test_azure_peerings_wait_for_every_subnet_association(edge_node: bool) -> None:
    plan = azure_plan(edge_node=edge_node)

    def blocks(kind: str) -> set[str]:
        # Terraform orders whole resource blocks, not their instances.
        return {address.partition("[")[0] for address in plan.resources(kind)}

    peerings = blocks("azurerm_virtual_network_peering")
    security = blocks("azurerm_subnet_network_security_group_association")
    egress = blocks("azurerm_subnet_nat_gateway_association")
    assert peerings
    assert security
    assert egress

    not_waited_for = {
        peering: (security | egress) - plan.waits_for(peering) for peering in peerings
    }

    assert not_waited_for == {peering: set() for peering in peerings}


def test_azure_identities_are_federated_to_their_service_accounts() -> None:
    plan = azure_plan()
    (cluster,) = plan.resources("azurerm_kubernetes_cluster").values()

    assert cluster.get("oidc_issuer_enabled") is True
    assert cluster.get("workload_identity_enabled") is True
    assert {
        credential["subject"]: (
            credential["user_assigned_identity_id"],
            credential["issuer"],
            credential["audience"],
        )
        for credential in plan.resources(
            "azurerm_federated_identity_credential"
        ).values()
    } == {
        f"system:serviceaccount:arena:{account}": (
            f"azurerm_user_assigned_identity.{identity}.id",
            "azurerm_kubernetes_cluster.arena.oidc_issuer_url",
            ["api://AzureADTokenExchange"],
        )
        for account, identity in (
            ("arena-byoc-agent-provisioner", "provisioner"),
            ("arena-byoc-agent", "operator"),
        )
    }


def test_azure_operator_identity_is_kept_with_the_storage() -> None:
    identities = azure_plan().resources("azurerm_user_assigned_identity")

    operator = identities["azurerm_user_assigned_identity.operator"]
    assert operator["resource_group_name"] == f"{CLUSTER}-data"


def test_azure_job_identity_has_no_roles() -> None:
    assert role_grants(azure_plan(), "job") == []


def test_azure_operator_writes_blobs_in_the_data_container_only() -> None:
    assert sorted(role_grants(azure_plan(), "operator")) == [
        ("azurerm_storage_account.arena_data.id", "Storage Blob Delegator"),
        ("azurerm_storage_container.arena_data.id", "Storage Blob Data Contributor"),
    ]


def test_azure_provisioner_has_one_built_in_role_on_the_job_identity() -> None:
    built_in = [
        grant
        for grant in role_grants(azure_plan(), "provisioner")
        if isinstance(grant[1], str)
    ]

    assert built_in == [
        ("azurerm_user_assigned_identity.job.id", "Managed Identity Operator"),
    ]


JOBS_GROUP = "azurerm_resource_group.jobs"
JOBS_ROLE = "azurerm_role_definition.provisioner_jobs"
# The hosted provisioner's actions in its jobs group, without proximity
# placement groups, which the driver does not use.
JOBS_GROUP_ACTIONS = frozenset(
    {
        "Microsoft.Compute/availabilitySets/*",
        "Microsoft.Compute/capacityReservationGroups/*",
        "Microsoft.Compute/disks/*",
        "Microsoft.Compute/virtualMachines/*",
        "Microsoft.Network/applicationSecurityGroups/*",
        "Microsoft.Network/natGateways/*",
        "Microsoft.Network/networkInterfaces/*",
        "Microsoft.Network/publicIPAddresses/*",
    }
)


def test_azure_provisioner_actions_in_the_jobs_group_are_exact() -> None:
    granted = [
        role
        for scope, role in role_grants(azure_plan(), "provisioner")
        if scope == f"{JOBS_GROUP}.id"
    ]

    assert granted == [JOBS_GROUP_ACTIONS]


def test_azure_jobs_role_can_be_assigned_only_in_the_jobs_group() -> None:
    roles = azure_plan().resources("azurerm_role_definition")

    assert JOBS_ROLE in roles
    assert roles[JOBS_ROLE]["scope"] == f"{JOBS_GROUP}.id"
    assert roles[JOBS_ROLE]["assignable_scopes"] == [f"{JOBS_GROUP}.id"]


def test_azure_jobs_role_is_deleted_before_the_jobs_group() -> None:
    plan = azure_plan()

    # Terraform deletes in the reverse of the order it creates in.
    assert JOBS_ROLE in plan.waits_for("azurerm_role_assignment.provisioner_jobs")
    assert JOBS_GROUP in plan.waits_for(JOBS_ROLE)


def test_azure_module_assigns_no_reader_role() -> None:
    roles = [role for _, role in role_grants(azure_plan())]

    assert roles
    assert [role for role in roles if isinstance(role, str) and "Reader" in role] == []


SUBNETS = "Microsoft.Network/virtualNetworks/subnets"
NSGS = "Microsoft.Network/networkSecurityGroups"
SUBNET_USE = frozenset({f"{SUBNETS}/read", f"{SUBNETS}/join/action"})
NSG_RULES = frozenset(
    {
        f"{NSGS}/read",
        f"{NSGS}/securityRules/read",
        f"{NSGS}/securityRules/write",
        f"{NSGS}/securityRules/delete",
    }
)


@pytest.mark.parametrize(
    ("resource", "actions"),
    [
        (job_resource("azurerm_subnet", HOME), SUBNET_USE),
        *(
            (job_resource("azurerm_subnet", region), SUBNET_USE | {f"{SUBNETS}/write"})
            for region in ("uksouth", "westus3")
        ),
        (job_resource("azurerm_network_security_group", HOME), NSG_RULES),
        *(
            (
                job_resource("azurerm_network_security_group", region),
                NSG_RULES | {f"{NSGS}/join/action"},
            )
            for region in ("uksouth", "westus3")
        ),
    ],
)
def test_azure_provisioner_actions_on_each_job_network_resource_are_exact(
    resource: str, actions: frozenset[str]
) -> None:
    granted = [
        role
        for scope, role in role_grants(azure_plan(), "provisioner")
        if scope == f"{resource}.id"
    ]

    assert frozenset().union(*granted) == actions


# VM sizes, regions, quota usage, and the status of its own operations.
SUBSCRIPTION_READS = frozenset(
    {
        "Microsoft.Compute/locations/diskOperations/read",
        "Microsoft.Compute/locations/operations/read",
        "Microsoft.Compute/locations/usages/read",
        "Microsoft.Compute/skus/read",
        "Microsoft.Network/locations/operationResults/read",
        "Microsoft.Network/locations/operations/read",
        "Microsoft.Resources/subscriptions/locations/read",
    }
)


def test_azure_provisioner_reads_only_what_it_needs_from_the_subscription() -> None:
    granted = [
        role
        for scope, role in role_grants(azure_plan(), "provisioner")
        if scope
        in (f"/subscriptions/{SUBSCRIPTION}", "data.azurerm_subscription.current.id")
    ]

    assert granted == [SUBSCRIPTION_READS]


def test_azure_custom_roles_go_only_to_the_provisioner() -> None:
    plan = azure_plan()
    everyone = [role for _, role in role_grants(plan) if isinstance(role, frozenset)]
    held = {
        scope: role
        for scope, role in role_grants(plan, "provisioner")
        if isinstance(role, frozenset)
    }
    provisioner = [
        role
        for _, role in role_grants(plan, "provisioner")
        if isinstance(role, frozenset)
    ]

    assert everyone == provisioner
    assert set(custom_roles(plan).values()) == set(provisioner)
    assert held.keys() - {
        f"/subscriptions/{SUBSCRIPTION}",
        "data.azurerm_subscription.current.id",
    } == {
        f"{JOBS_GROUP}.id",
        *(
            f"{job_resource(kind, region)}.id"
            for kind in ("azurerm_subnet", "azurerm_network_security_group")
            for region in JOB_REGIONS
        ),
    }


def test_azure_wildcard_actions_are_granted_only_in_the_jobs_group() -> None:
    scopes = [
        scope
        for scope, role in role_grants(azure_plan())
        if isinstance(role, frozenset) and any("*" in action for action in role)
    ]

    assert scopes == [f"{JOBS_GROUP}.id"]


def test_azure_cluster_creator_stays_its_admin_when_someone_else_applies() -> None:
    admins = [
        assignment
        for assignment in azure_plan().resources("azurerm_role_assignment").values()
        if assignment.get("role_definition_name")
        == "Azure Kubernetes Service RBAC Cluster Admin"
    ]

    assert len(admins) == 1
    (admin,) = admins
    assert admin["scope"] == "azurerm_kubernetes_cluster.arena.id"
    assert admin["principal_id"] == "data.azurerm_client_config.current.object_id"
    ignored = [
        name
        for lifecycle in admin.sections("lifecycle")
        for name in statements(lifecycle.body.attributes["ignore_changes"].strip("[]"))
    ]
    assert "principal_id" in ignored or ignored == ["all"]


def test_azure_runner_adds_the_cluster_name_to_the_module_input(world: World) -> None:
    spec = ClusterSpec.from_dict(AZURE_SPEC)
    work = TerraformRunner().prepare(spec, "azure", world.state_dir)
    assert json.loads((work / "terraform.tfvars.json").read_text()) == {
        **AZURE_TFVARS,
        "system_single_zone": True,
        "cluster_name": "acme-ab12cd34",
    }
