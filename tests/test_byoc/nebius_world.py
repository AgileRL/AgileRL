# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""A Nebius tenant, its Kubernetes clusters, Terraform and Arena, behind the processes the CLI runs.

Every ``nebius``, ``kubectl``, ``helm`` and ``terraform`` process the CLI starts is
answered here, so a test sees what those would: which groups an account is in, what
the Secret holds, which key a pod signs in with, what a plan changes. Terraform's
answers come from the module files in its work directory. A command this doesn't
know fails the test, naming itself.
"""

from __future__ import annotations

import base64
import copy
import io
import json
import math
import os
import re
import subprocess
import tarfile
import traceback
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import httpx
import yaml
from click.testing import CliRunner, Result
from cryptography.exceptions import UnsupportedAlgorithm
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.serialization import (
    Encoding,
    NoEncryption,
    PrivateFormat,
    load_pem_private_key,
)
from typing_extensions import Self

from agilerl.byoc.provisioning.module_catalog import (
    ModulePin,
    read_module_pin,
    write_module_pin,
)
from agilerl.byoc.provisioning.spec import ClusterSpec
from agilerl.byoc.provisioning.terraform import ClusterOutputs
from agilerl.byoc.provisioning.terraform_modules import (
    __path__ as terraform_modules_path,
)
from agilerl.cli import main

from .terraform_values import Address, Module
from .test_provisioned_cluster_spec import NEBIUS_SPEC

BUNDLED_MODULE = Path(terraform_modules_path[0]) / "nebius"
CLUSTER_ID = "01JF8Z5R2M3N4P5Q6R7S8T9V0W"
TENANT = NEBIUS_SPEC["nebius"]["tenant_id"]
NAME = NEBIUS_SPEC["name"]
PREFIX = NEBIUS_SPEC["nebius"]["name_prefix"]
REGION = NEBIUS_SPEC["nebius"]["region"]

NAMESPACE = "arena"
SECRET = "arena-byoc-provisioner-nebius"
DEPLOYMENT = "arena-byoc-agent-provisioner"
KEY_FILE = "/etc/arena-byoc-nebius/credentials.json"
ACCOUNT = "arena-byoc-provisioner"
SHARED_GROUP = "arena-byoc-provisioners"

# What moving a cluster off tenant admin adds and destroys in Terraform.
ADDED = {
    "nebius_iam_v1_group.nodes[0]",
    "nebius_iam_v1_group_membership.nodes[0]",
    "nebius_iam_v1_access_permit.nodes[0]",
}
DESTROYED = (
    "nebius_iam_v1_group_membership.arena_admin[0]",
    "nebius_iam_v1_auth_public_key.arena[0]",
    "tls_private_key.arena[0]",
)
SYSTEM_NODES = "nebius_mk8s_v1_node_group.arena"
EDGE_NODES = "nebius_mk8s_v1_node_group.edge[0]"

# Terraform resource types that are something in the tenant.
CLOUD_KINDS = {
    "nebius_iam_v2_project": "project",
    "nebius_iam_v1_service_account": "service-account",
    "nebius_iam_v1_group": "group",
    "nebius_iam_v1_group_membership": "group-membership",
    "nebius_iam_v1_access_permit": "access-permit",
    "nebius_iam_v1_auth_public_key": "auth-public-key",
    "nebius_iam_v2_access_key": "access-key",
    "nebius_storage_v1_bucket": "bucket",
}
ROLE_RANK = {"viewer": 1, "editor": 2, "admin": 3}
SHORT_FLAGS = {
    "-n": "--namespace",
    "-o": "--output",
    "-f": "--filename",
    "-l": "--selector",
    "-c": "--container",
    "-p": "--profile",
}
SWITCHES = {
    "--all",
    "--server-side",
    "--force-conflicts",
    "--ignore-not-found",
    "--external",
    "--force",
    "--no-headers",
    "--no-browser",
    "--quiet",
    "--install",
}
# What Arena packs for an operator install: here, only the chart's values.
OPERATOR_VALUES = yaml.safe_dump({"platform": {"url": "http://arena.test"}})
DURATION = re.compile(r"(?:(\d+)m)?(?:(\d+)s)?")
TIMED_OUT = "error: timed out waiting for the condition"
# What Nebius answers for a key that is deleted, deactivated or a few seconds old.
KEY_NOT_ACCEPTED = (
    "rpc error: code = InvalidArgument desc = Public Key not exists, expired or "
    "deactivated: '{key_id}'"
)
# What Nebius answers when the private key doesn't match the listed key.
WRONG_PRIVATE_KEY = "rpc error: code = InvalidArgument desc = Invalid signature"


class Unsupported(AssertionError):
    """The CLI ran a command this world has no answer for."""


class Killed(BaseException):
    """The CLI's process is gone: nothing it had left to do runs."""


@dataclass
class Resource:
    """One thing in the tenant."""

    id: str
    kind: str
    parent: str
    name: str = ""
    spec: dict[str, Any] = field(default_factory=dict)
    status: dict[str, Any] = field(default_factory=dict)
    # On the world's clock; what was there before the CLI ran is settled.
    made_at: float = -math.inf

    def view(self) -> dict[str, Any]:
        """The resource as the Nebius CLI prints it."""
        metadata = {"id": self.id, "parent_id": self.parent, "name": self.name}
        return {"metadata": metadata, "spec": self.spec, "status": self.status}


@dataclass
class Secret:
    """A Kubernetes Secret, its values decoded."""

    data: dict[str, str]
    annotations: dict[str, str] = field(default_factory=dict)
    version: int = 1


@dataclass
class Kubernetes:
    """One cluster: its Secrets, and the provisioner's pod once the operator is installed."""

    secrets: dict[tuple[str, str], Secret] = field(default_factory=dict)
    # What the running pod mounted when it started; None without a provisioner Deployment.
    mounted: dict[str, str] | None = None
    restarting: bool = False
    restarts: int = 0
    # Whether Arena hears from the operator.
    connected: bool = False
    # No pod runs yet: the next one mounts the Secret when it starts.
    starting: bool = False
    # Kubernetes gave up on the last rollout, though its pod may still start.
    rollout_failed: bool = False
    # When the provisioner is available, on the world's clock; math.inf for never.
    available_at: float = -math.inf


@dataclass
class State:
    """Everything a command can change."""

    resources: dict[str, Resource] = field(default_factory=dict)
    # Each cluster's Kubernetes, by the managed cluster's id.
    clusters: dict[str, Kubernetes] = field(default_factory=dict)
    # Terraform state: resource ids by address.
    terraform: dict[str, str] = field(default_factory=dict)


@dataclass
class Fault:
    """What a command matching *pattern* does wrong.

    *error* is the command's stderr, or an exception raised at the terminal.
    It strikes before the command takes effect, or after, once the first *skip*
    matching commands have worked.
    """

    pattern: str
    error: str | type[BaseException]
    after: bool = False
    times: int = 1
    skip: int = 0


def split_flags(args: list[str]) -> tuple[list[str], dict[str, str]]:
    """Return a command's words and its ``--flag value`` options, in long form."""
    words: list[str] = []
    flags: dict[str, str] = {}
    rest = iter(args)
    for arg in rest:
        if not arg.startswith("-") or arg == "-":
            words.append(arg)
            continue
        name, equals, value = arg.partition("=")
        name = SHORT_FLAGS.get(name, name)
        if equals:
            flags[name] = value
        elif name in SWITCHES:
            flags[name] = "true"
        else:
            flags[name] = next(rest)
    return words, flags


@lru_cache
def read_profiles(text: str) -> dict[str, Any]:
    """Read a Nebius CLI config file, once for each text."""
    return yaml.safe_load(text)


def jsonpath(document: Any, path: str) -> str:
    """Return one ``{.a.b}`` jsonpath of *document*, as kubectl prints it."""
    if not re.fullmatch(r"\{\.[^{}|?*]+\}", path):
        msg = f"jsonpath {path}"
        raise Unsupported(msg)
    names = re.findall(r"\['([^']+)'\]|\.((?:\\.|[^.\[\\])+)", path[1:-1])
    for quoted, plain in names:
        name = quoted or re.sub(r"\\(.)", r"\1", plain)
        document = document.get(name) if isinstance(document, dict) else None
        if document is None:
            return ""
    return document if isinstance(document, str) else json.dumps(document)


class World:
    """The tenant and everything the CLI talks to."""

    def __init__(self, root: Path) -> None:
        self.root = root
        # Where the CLI keeps the cluster's Terraform files.
        self.state_dir = root / "out" / "terraform"
        self.state = State()
        self.faults: list[Fault] = []
        # What somebody else does just before the next command matching a pattern.
        self.meanwhile: list[tuple[str, Callable[[], object]]] = []
        # Nebius reads the new pod is refused, whatever its permits say.
        self.refused_reads: tuple[str, ...] = ()
        # A restarted pod keeps the credentials it had.
        self.stale_mount = False
        # Seconds the provisioner takes to start after an operator install that
        # makes or repairs it; math.inf for never.
        self.starts_in = 0.0
        # Seconds before a new key or permit takes effect.
        self.key_delay = 0.0
        self.permit_delay = 0.0
        self.waited = 0.0
        self.live_work = False
        self.live_work_asked = 0
        # What Arena does with the question about live work, when it can't answer it.
        self.live_work_failure: Callable[[], httpx.Response] | None = None
        self.role = "training"
        self.raw_spec = copy.deepcopy(NEBIUS_SPEC)
        # What each plan finds changed outside the module, in order of plans.
        self.drift: list[dict[str, str]] = []
        self.plans: list[dict[str, str]] = []
        self.apply_fails_after: int | None = None
        self.commands: list[str] = []
        self.timeline: list[str] = []
        self.private_keys: dict[str, str] = {}
        self.key_folder_modes: list[int] = []
        self.unsupported: list[str] = []
        self.printed = ""
        # Moments when a node or the running provisioner lost its access.
        self.outages: list[str] = []
        self.watching = False
        self.killed = False
        # When the provisioner was told to restart, on the world's clock.
        self.restarted_at: list[float] = []
        self.numbers = iter(range(1, 100_000))
        self.add("project", TENANT, "default-project-eu-west1", region=REGION)
        self.add("group", TENANT, "admins")

    # The tenant.

    def add(
        self,
        kind: str,
        parent: str,
        name: str = "",
        region: str | None = None,
        **spec: Any,
    ) -> str:
        """Make a resource and return its id."""
        resource_id = f"{kind.replace('-', '')}-{next(self.numbers)}"
        status: dict[str, Any] = {"region": region} if region else {}
        if kind == "auth-public-key":
            status["state"] = "ACTIVE"
        self.state.resources[resource_id] = Resource(
            resource_id, kind, parent, name, spec, status
        )
        if self.commands:
            self.state.resources[resource_id].made_at = self.waited
        return resource_id

    def remove(self, resource_id: str) -> None:
        """Delete a resource with everything under it, and what names it."""
        resources = self.state.resources
        if resources.pop(resource_id, None) is None:
            return
        for other in list(resources.values()):
            if (
                other.parent == resource_id
                or other.spec.get("member_id") == resource_id
                or other.spec.get("resource_id") == resource_id
                or self.key_account(other) == resource_id
            ):
                self.remove(other.id)

    def find(
        self, kind: str, parent: str | None = None, name: str | None = None
    ) -> list[Resource]:
        """Return the resources of a kind, under a parent and with a name when given."""
        return [
            resource
            for resource in self.state.resources.values()
            if resource.kind == kind
            and parent in (None, resource.parent)
            and name in (None, resource.name)
        ]

    def id_of(self, kind: str, parent: str, name: str) -> str:
        """Return the id of the one resource with this name."""
        (found,) = self.find(kind, parent, name)
        return found.id

    @staticmethod
    def key_account(resource: Resource) -> str | None:
        """Return the service account a key belongs to."""
        account = resource.spec.get("account", {}).get("service_account", {})
        return account.get("id")

    def keys(self, account_id: str) -> list[str]:
        """Return the ids of an account's authorized keys."""
        return [
            key.id
            for key in self.find("auth-public-key")
            if self.key_account(key) == account_id
        ]

    def groups_of(self, account_id: str) -> set[str]:
        """Return the names of the groups an account is in."""
        return {
            self.state.resources[membership.parent].name
            for membership in self.find("group-membership")
            if membership.spec["member_id"] == account_id
        }

    def permits(self, group: str) -> set[tuple[str, str]]:
        """Return a tenant group's ``(role, resource id)`` permits."""
        found = self.find("group", TENANT, group)
        return {
            (permit.spec["role"], permit.spec["resource_id"])
            for each in found
            for permit in self.find("access-permit", each.id)
        }

    def may(self, account_id: str, role: str, resource_id: str) -> bool:
        """Whether an account holds *role* or more on a resource or its tenant."""
        for membership in self.find("group-membership"):
            if membership.spec["member_id"] != account_id:
                continue
            if self.state.resources[membership.parent].name == "admins":
                return True
            for permit in self.find("access-permit", membership.parent):
                reaches = permit.spec["resource_id"] in (resource_id, TENANT)
                enough = ROLE_RANK.get(permit.spec["role"], 0) >= ROLE_RANK[role]
                settled = permit.made_at + self.permit_delay <= self.waited
                if reaches and enough and settled:
                    return True
        return False

    def project(self, name: str) -> str:
        """Return a project's id."""
        return self.id_of("project", TENANT, name)

    @property
    def cluster_project(self) -> str:
        """The cluster's project: the customer's own, or the one Terraform made."""
        return self.raw_spec["nebius"]["project_id"] or self.project(NAME)

    @property
    def account(self) -> str:
        """The provisioner's own service account, in the cluster's project."""
        return self.id_of("service-account", self.cluster_project, ACCOUNT)

    def supply_project(self) -> str:
        """Have the customer supply the cluster's project, and return its id."""
        project = self.add("project", TENANT, "customers-own", region=REGION)
        self.raw_spec["nebius"]["project_id"] = project
        return project

    def region_projects(self, name: str = NAME, prefix: str = PREFIX) -> set[str]:
        """Return the ids of a cluster's region projects, under either of its names."""
        return {
            project.id
            for project in self.find("project")
            for owner in (name, prefix)
            if project.name == f"{owner}-{project.status.get('region')}"
        }

    # Who can do what.

    def signs_in_as(self, files: dict[str, str] | None) -> str | None:
        """Return the account the provisioner's mounted files sign in as, or ``None``."""
        if not files or "config.yaml" not in files:
            return None
        profile = read_profiles(files["config.yaml"])["profiles"].get(
            "nebius-default", {}
        )
        if profile.get("service-account-credentials-file-path") != KEY_FILE:
            return None
        try:
            key = json.loads(files["credentials.json"])["subject-credentials"]
        except (KeyError, TypeError, ValueError):
            return None
        if not isinstance(key, dict):
            return None
        kid, private_key = key.get("kid"), key.get("private-key")
        if not isinstance(kid, str) or not isinstance(private_key, str):
            return None
        known = self.accepted_key(kid)
        if (
            known is None
            or self.private_keys.get(kid, "").strip() != private_key.strip()
            or not key.get("iss") == key.get("sub") == self.key_account(known)
        ):
            return None
        return self.key_account(known)

    def accepted_key(self, key_id: str) -> Resource | None:
        """Return the key when Nebius lists it as active and accepts it by now."""
        known = self.state.resources.get(key_id)
        if (
            known is None
            or known.status["state"] != "ACTIVE"
            or known.made_at + self.key_delay > self.waited
        ):
            return None
        return known

    def refusal(self, files: dict[str, str]) -> tuple[int, str, str]:
        """Nebius's answer to a provisioner whose mounted files sign nobody in."""
        try:
            credentials = json.loads(files.get("credentials.json", "{}"))
            subject = credentials.get("subject-credentials", {})
            key_id = subject.get("kid", "")
            private_key = subject.get("private-key", "")
        except (AttributeError, TypeError, ValueError):
            key_id = ""
            private_key = ""
        if not isinstance(private_key, str) or not is_pem_private_key(private_key):
            return 1, "", "Error: failed to parse private key"
        if not isinstance(key_id, str):
            key_id = ""
        error = WRONG_PRIVATE_KEY
        if self.accepted_key(key_id) is None:
            error = KEY_NOT_ACCEPTED.format(key_id=key_id)
        return 7, "", f"Error: {error}\ncommand terminated with exit code 7"

    def works(self, files: dict[str, str] | None) -> bool:
        """Whether a provisioner with these files can place a job in every region project."""
        account = self.signs_in_as(files)
        return (
            account is not None
            and self.may(account, "viewer", TENANT)
            and all(
                self.may(account, "admin", project)
                for project in self.region_projects()
            )
        )

    def nodes_can_pull(self) -> bool:
        """Whether the account the nodes run as can read the cluster's project."""
        project = self.cluster_project
        return self.may(
            self.id_of("service-account", project, "arena"), "viewer", project
        )

    @property
    def kubernetes(self) -> Kubernetes:
        """The Kubernetes of the cluster made first."""
        return next(iter(self.state.clusters.values()))

    @property
    def secret(self) -> dict[str, str] | None:
        """What the provisioner's Secret holds."""
        secret = self.kubernetes.secrets.get((NAMESPACE, SECRET))
        return None if secret is None else secret.data

    @property
    def secret_key(self) -> str:
        """The id of the key in the provisioner's Secret."""
        credentials = json.loads((self.secret or {})["credentials.json"])
        return credentials["subject-credentials"]["kid"]

    def provisioner_works(self) -> bool:
        """Whether the running provisioner works, and would after its next restart."""
        cluster = self.kubernetes
        runs = cluster.available_at <= self.waited
        return runs and self.works(cluster.mounted) and self.works(self.secret)

    # What a cluster looks like before a run.

    def spec(self) -> ClusterSpec:
        """The spec Arena serves, with the cluster's role."""
        return ClusterSpec.from_dict({**self.raw_spec, "role": self.role})

    def module(self, work_dir: Path) -> Module:
        """The module in a Terraform work directory, with its variables."""
        text = "\n".join(path.read_text() for path in sorted(work_dir.glob("*.tf")))
        # provider.tf and backend.tf hold settings, not values.
        text = re.sub(
            r'^provider "nebius" \{.*?^\}', "", text, flags=re.MULTILINE | re.DOTALL
        )
        text = re.sub(r"^terraform \{.*?^\}", "", text, flags=re.MULTILINE | re.DOTALL)
        values = json.loads((work_dir / "terraform.tfvars.json").read_text())
        return Module(text, values)

    @staticmethod
    def planned(module: Module) -> dict[str, Any]:
        """Return every resource the module makes, by address."""
        kinds = {kind for kind, _ in module.resource_bodies}
        return {
            address: section
            for kind in kinds
            for address, section in module.resources(kind).items()
        }

    def resolve(self, value: Any) -> Any:
        """Return a value with the ids Terraform knows in place of their addresses."""
        if not isinstance(value, Address):
            return value
        address, _, attribute = value.rpartition(".")
        if address == "data.nebius_iam_v1_group.admins[0]":
            return self.id_of("group", TENANT, "admins")
        if attribute == "id" and address in self.state.terraform:
            return self.state.terraform[address]
        return f"value of {value}"

    def terraform_make(self, address: str, section: Any) -> None:
        """Create one planned resource, in Terraform state and in the tenant."""
        kind = CLOUD_KINDS.get(address.partition(".")[0])
        values = {
            name: self.resolve(section[name])
            for name in ("name", "parent_id", "member_id", "role", "resource_id")
            if name in section.body.attributes
        }
        if kind is None:
            self.state.terraform[address] = f"{address.partition('.')[0]}-made"
        else:
            spec = {
                name: values[name]
                for name in ("member_id", "role", "resource_id")
                if name in values
            }
            if kind == "access-key":
                account = self.resolve(section["account"]["service_account"]["id"])
                spec["account"] = {"service_account": {"id": account}}
            region = REGION if kind == "project" else None
            self.state.terraform[address] = self.add(
                kind, values["parent_id"], values.get("name", ""), region, **spec
            )
        if address == "nebius_mk8s_v1_cluster.arena":
            self.state.clusters.setdefault(self.state.terraform[address], Kubernetes())

    def terraform_delete(self, address: str) -> None:
        """Destroy one resource, in Terraform state and in the tenant."""
        self.remove(self.state.terraform.pop(address))

    def signing_key(self, account_id: str, parent: str) -> tuple[str, str]:
        """Make an authorized key and return its id and credentials file."""
        key_id = self.add(
            "auth-public-key",
            parent,
            account={"service_account": {"id": account_id}},
        )
        self.private_keys[key_id] = pem_private_key()
        credentials = {
            "type": "JWT",
            "alg": "RS256",
            "private-key": self.private_keys[key_id],
            "kid": key_id,
            "iss": account_id,
            "sub": account_id,
        }
        return key_id, json.dumps({"subject-credentials": credentials}, indent=2)

    def old_cluster(self, pinned: str | None = "1.4.1") -> None:
        """Make the cluster as module 1.4.1 left it, its nodes and provisioner tenant admins.

        Another cluster shares the tenant's provisioners group.

        :param pinned: The release pinned beside its state, or ``None`` on a new machine.
        """
        state_dir = self.state_dir
        self.terraform_module(state_dir)
        module = self.module(state_dir)
        planned = self.planned(module)
        for address in sorted(
            planned.keys() - ADDED - set(DESTROYED),
            key=lambda address: len(module.waits_for(address.partition("[")[0])),
        ):
            self.terraform_make(address, planned[address])
        project = self.cluster_project
        nodes = self.id_of("service-account", project, "arena")
        self.state.terraform[DESTROYED[0]] = self.add(
            "group-membership", self.id_of("group", TENANT, "admins"), member_id=nodes
        )
        key_id, credentials = self.signing_key(nodes, project)
        self.state.terraform[DESTROYED[1]] = key_id
        self.state.terraform[DESTROYED[2]] = "tls-key"
        bucket = self.raw_spec["terraform_state"]["bucket"]
        self.add("bucket", self.project(f"{NAME}-storage"), bucket)
        # The CLI's own part: two region projects, one under the cluster's name
        # from before Arena gave clusters a prefix, and the shared group.
        account = self.add("service-account", project, ACCOUNT)
        group = self.add("group", TENANT, SHARED_GROUP)
        self.add("group-membership", group, member_id=account)
        for owner in (PREFIX, NAME):
            region_project = self.add(
                "project", TENANT, f"{owner}-{REGION}", region=REGION
            )
            self.add_tunnel_agent(region_project)
            self.add("access-permit", group, role="admin", resource_id=region_project)
        other = self.add("project", TENANT, f"byoc-c9z9-{REGION}", region=REGION)
        self.add("access-permit", group, role="admin", resource_id=other)
        other_account = self.add(
            "service-account", self.project("default-project-eu-west1"), ACCOUNT
        )
        self.add("group-membership", group, member_id=other_account)
        kubernetes = self.kubernetes
        files = {
            "credentials.json": credentials,
            "config.yaml": yaml.safe_dump(self.profile(project)),
        }
        kubernetes.secrets[NAMESPACE, SECRET] = Secret(dict(files))
        kubernetes.mounted = dict(files)
        kubernetes.connected = True
        for path in state_dir.glob("*"):
            path.unlink()
        if pinned is not None:
            (state_dir / "main.tf").write_text(f"# {pinned}\n")
            pin = ModulePin(
                "arena-cluster-nebius", pinned, "sha256:x", "nebius.v1", ("main.tf",)
            )
            write_module_pin(state_dir, pin)
        self.watching = True

    @staticmethod
    def profile(project: str) -> dict[str, Any]:
        """The Nebius CLI profile the provisioner's pod reads."""
        return {
            "default": "nebius-default",
            "profiles": {
                "nebius-default": {
                    "endpoint": "api.nebius.cloud",
                    "auth-type": "service account",
                    "parent-id": project,
                    "service-account-credentials-file-path": KEY_FILE,
                }
            },
        }

    def terraform_module(self, state_dir: Path) -> None:
        """Put the bundled module and this cluster's variables in *state_dir*."""
        state_dir.mkdir(parents=True, exist_ok=True)
        for path in BUNDLED_MODULE.glob("*.tf"):
            (state_dir / path.name).write_text(path.read_text())
        spec = self.spec()
        values = {"cluster_name": spec.name, **spec.terraform_values()}
        (state_dir / "terraform.tfvars.json").write_text(json.dumps(values))

    def add_tunnel_agent(self, project: str) -> None:
        """Give a region project the tunnel agent its job VMs run as."""
        group = self.add("group", project, "arena-tunnel-agents")
        account = self.add("service-account", project, "arena-tunnel-agent")
        self.add("group-membership", group, member_id=account)
        self.add(
            "access-permit",
            group,
            role="applicationtunnel.agent",
            resource_id=project,
        )

    def applied_cluster(
        self, name: str = NAME, prefix: str = PREFIX
    ) -> tuple[ClusterSpec, ClusterOutputs]:
        """Make a cluster as a first ``terraform apply`` leaves it.

        :return: Its spec and Terraform outputs, as ``post_apply`` takes them.
        """
        project = self.add("project", TENANT, name, region=REGION)
        storage = self.add("project", TENANT, f"{name}-storage", region=REGION)
        raw = copy.deepcopy(NEBIUS_SPEC)
        raw["name"] = name
        raw["nebius"].update(
            name_prefix=prefix, project_id=project, storage_project_id=storage
        )
        cluster_id = f"mk8scluster-{name}"
        self.state.clusters[cluster_id] = Kubernetes()
        kubeconfig = self.root / f"kubeconfig-{name}"
        kubeconfig.write_text(cluster_id)
        return ClusterSpec.from_dict(raw), ClusterOutputs(
            cluster_name=name,
            context=name,
            kubeconfig_path=kubeconfig,
            storage_access_key_id="k",
            storage_secret_access_key="s",
            worker_node_group_ids={},
            project_id=project,
        )

    # Running the CLI.

    def arena(self, *args: str) -> Result:
        """Run ``arena clusters`` with *args*, keeping its files under ``out``."""
        self.killed = False
        out = ["--output-dir", str(self.root / "out")]
        return CliRunner().invoke(main, ["clusters", *args, *out, "--yes"])

    def create(self, *flags: str) -> Result:
        """Run ``arena clusters create`` on the cluster."""
        return self.arena("create", CLUSTER_ID, *flags)

    def answer(self, request: httpx.Request) -> httpx.Response:
        """Answer one Arena request."""
        path = request.url.path.removeprefix(f"/api/clusters/{CLUSTER_ID}")
        if path == "/operator-upgrade" and request.method == "GET":
            self.live_work_asked += 1
            self.timeline.append("ask Arena about live work")
            if self.live_work_failure is not None:
                return self.live_work_failure()
            return httpx.Response(200, json={"liveWork": self.live_work, "target": {}})
        if path == "/install-package":
            return httpx.Response(200, content=install_package())
        clusters = self.state.clusters.values()
        connected = any(cluster.connected for cluster in clusters)
        installed = any(cluster.mounted is not None for cluster in clusters)
        bodies = {
            "": {
                "id": CLUSTER_ID,
                "name": "acme-gpu",
                "status": "Connected" if connected or installed else "Pending",
                "role": self.role,
                "operator": {"offline": not connected},
            },
            "/provision/install": {
                "install": {
                    "agentHelmValuesYaml": OPERATOR_VALUES,
                    "installSecrets": {},
                }
            },
            "/install": {
                "agentHelmValuesYaml": OPERATOR_VALUES,
                "installSecrets": {},
            },
            "/provision/spec": {
                "provider": "nebius",
                "spec": self.raw_spec,
                "storageInUse": None,
                "storedItems": {"count": 0, "live": 0, "items": []},
            },
            "/disable": {},
            "/provision/destroyed": {},
        }
        if path not in bodies:
            return httpx.Response(404, json={"error": "not_found"})
        return httpx.Response(200, json=bodies[path])

    # Processes.

    def run(
        self, argv: list[str], text: str, env: dict[str, str], cwd: Path
    ) -> tuple[int, str, str]:
        """Run one command, with the faults set for it."""
        if self.killed:
            raise Killed
        tool = Path(argv[0]).name
        args = [str(arg) for arg in argv[1:]]
        line = " ".join([tool, *args])
        for document in yaml.safe_load_all(text) if text else ():
            line += f" <{document['kind']}/{document['metadata']['name']}>"
        self.commands.append(line)
        due = [each for each in self.meanwhile if re.search(each[0], line)]
        for each in due:
            self.meanwhile.remove(each)
            each[1]()
        matching = [
            fault
            for fault in self.faults
            if fault.times and re.search(fault.pattern, line)
        ]
        struck = [fault for fault in matching if not fault.skip]
        for fault in matching:
            if fault.skip:
                fault.skip -= 1
            else:
                fault.times -= 1
        for fault in struck:
            if not fault.after:
                return self.strike(fault, text)
        tools = {
            "nebius": lambda: self.nebius(args),
            "kubectl": lambda: self.kubectl(args, text, env),
            "helm": lambda: self.helm(args, env),
            "terraform": lambda: self.terraform(args, env, cwd),
        }
        try:
            if tool not in tools:
                raise Unsupported(line)
            answer = tools[tool]()
        except Unsupported as exc:
            self.unsupported.append(f"{line} ({exc})")
            raise
        self.look_for_outages(line)
        for fault in struck:
            return self.strike(fault, text)
        return answer

    def strike(self, fault: Fault, text: str) -> tuple[int, str, str]:
        self.killed = fault.error is Killed
        if not isinstance(fault.error, str):
            raise fault.error
        # kubectl can quote the manifest it was given.
        return 1, "", f"{fault.error}\n{text}"

    def look_for_outages(self, line: str) -> None:
        """Note when the nodes or the running provisioner lost their access."""
        if not self.watching or line.startswith("terraform destroy"):
            self.watching = False
            return
        if self.kubernetes.mounted and not self.works(self.kubernetes.mounted):
            self.outages.append(f"the provisioner, after: {line}")
        if not self.nodes_can_pull():
            self.outages.append(f"the nodes, after: {line}")

    def nebius(self, args: list[str]) -> tuple[int, str, str]:
        """The Nebius CLI, signed in as the person running the command."""
        words, flags = split_flags(args)
        words = [word for word in words if word not in ("v1", "v2")]
        if words == ["config", "get", "parent-id"]:
            return 0, f"{TENANT}\n", ""
        if words[:3] == ["mk8s", "cluster", "get-credentials"]:
            Path(flags["--kubeconfig"]).write_text(flags["--id"])
            return 0, "", ""
        if words[:2] == ["quotas", "quota-allowance"]:
            quota = {"spec": {"limit": str(10**15)}, "status": {"usage": "0"}}
            return 0, json.dumps({"metadata": {"id": "quota"}, **quota}), ""
        if words[:3] == ["iam", "auth-public-key", "generate"]:
            return self.generate_key(flags)
        kind, verb = words[1], words[2]
        resource_id = flags.get("--id", words[3] if len(words) > 3 else "")
        if verb == "delete":
            return self.nebius_delete(resource_id)
        if verb in ("get", "get-secret"):
            found = self.state.resources.get(resource_id)
            if found is None:
                return 1, "", "Error: rpc error: code = NotFound desc = not found"
            return 0, json.dumps(found.view()), ""
        if verb == "create":
            return self.nebius_create(kind, flags)
        if verb == "get-by-name":
            named = self.find(kind, flags["--parent-id"], flags["--name"])
            if not named:
                return 1, "", "Error: rpc error: code = NotFound desc = not found"
            return 0, json.dumps(named[0].view()), ""
        listed = self.nebius_list(kind, verb, flags)
        key = "memberships" if kind == "group-membership" else "items"
        # An empty list has no key.
        views = [resource.view() for resource in listed]
        return 0, json.dumps({key: views} if views else {}), ""

    def nebius_list(
        self, kind: str, verb: str, flags: dict[str, str]
    ) -> list[Resource]:
        if verb == "list-by-account":
            account = flags["--account-service-account-id"]
            return [
                resource
                for resource in self.find(kind)
                if self.key_account(resource) == account
            ]
        if verb == "list-member-of":
            return [
                resource
                for resource in self.find(kind)
                if resource.spec["member_id"] == flags["--subject-id"]
            ]
        if verb not in ("list", "list-members"):
            raise Unsupported(verb)
        return self.find(kind, flags["--parent-id"])

    def nebius_create(self, kind: str, flags: dict[str, str]) -> tuple[int, str, str]:
        parent, name = flags["--parent-id"], flags.get("--name", "")
        if kind == "service-account" and parent.startswith("tenant-"):
            return 1, "", f"{parent} can't be parent of serviceaccount"
        if name and self.find(kind, parent, name):
            return 1, "", "Error: rpc error: code = AlreadyExists desc = name is taken"
        spec: dict[str, Any] = {
            field: flags[flag]
            for flag, field in (
                ("--member-id", "member_id"),
                ("--role", "role"),
                ("--resource-id", "resource_id"),
            )
            if flag in flags
        }
        if kind == "access-key":
            owner = flags["--account-service-account-id"]
            spec["account"] = {"service_account": {"id": owner}}
        made = self.add(kind, parent, name, flags.get("--region"), **spec)
        if kind == "access-key":
            pair = {"aws_access_key_id": "state-key", "secret": "state-secret"}
            self.state.resources[made].status.update(pair)
        tenant_group = self.state.resources.get(parent)
        if (kind == "service-account" and name == ACCOUNT) or (
            kind in ("group", "group-membership", "access-permit")
            and TENANT in (parent, tenant_group.parent if tenant_group else None)
        ):
            self.timeline.append("give the provisioner's account its access")
        return 0, json.dumps(self.state.resources[made].view()), ""

    def nebius_delete(self, resource_id: str) -> tuple[int, str, str]:
        found = self.state.resources.get(resource_id)
        if found is None:
            return 1, "", "Error: rpc error: code = NotFound desc = not found"
        if found.kind == "service-account" and self.keys(resource_id):
            return 1, "", "Error: rpc error: code = FailedPrecondition desc = has keys"
        group = self.state.resources.get(found.parent)
        if group is not None and group.name == SHARED_GROUP:
            self.timeline.append("leave the shared group")
        if found.kind == "auth-public-key":
            self.timeline.append("delete a key")
        self.remove(resource_id)
        return 0, "{}", ""

    def generate_key(self, flags: dict[str, str]) -> tuple[int, str, str]:
        if flags.get("--output-format") != "service-account-json":
            return 1, "", "unsupported output format"
        account = self.state.resources[flags["--service-account-id"]]
        _, credentials = self.signing_key(account.id, account.parent)
        output = Path(flags["--output"])
        self.key_folder_modes.append(output.parent.stat().st_mode & 0o777)
        output.write_text(credentials)
        self.timeline.append("make the key")
        return 0, "{}", ""

    def kubectl(
        self, args: list[str], text: str, env: dict[str, str]
    ) -> tuple[int, str, str]:
        """``kubectl`` against the cluster its kubeconfig names."""
        command: list[str] = []
        if "--" in args:
            command = args[args.index("--") + 1 :]
            args = args[: args.index("--")]
        words, flags = split_flags(args)
        cluster = self.reached(flags, env)
        if cluster is None:
            return 1, "", "The connection to the server localhost:8080 was refused"
        if cluster.starting and cluster.available_at <= self.waited:
            self.start_pod(cluster)
        if words == ["version"]:
            return self.show({"serverVersion": {"major": "1", "minor": "33"}}, flags)
        namespace = flags.get("--namespace", "default")
        if words[0] in ("apply", "create", "replace"):
            if "--filename" not in flags:
                raise Unsupported(words[0])
            file = flags["--filename"]
            manifests = text if file == "-" else Path(file).read_text()
            for manifest in yaml.safe_load_all(manifests):
                self.apply(cluster, manifest, "--server-side" in flags)
            return 0, "", ""
        if words[0] == "exec":
            return self.exec(cluster, command)
        verb = " ".join(words[:2]) if words[0] == "rollout" else words[0]
        target = [part for word in words[1:] for part in word.split("/")]
        if words[0] == "rollout":
            target = target[1:]
        kind, name = target[0], target[1] if len(target) > 1 else ""
        if (verb, kind, name) == ("get", "namespace", "kube-system"):
            return self.show({"metadata": {"name": name, "uid": "uid-1"}}, flags)
        if kind in ("deployment", "deployments", "deploy", "deployment.apps"):
            exists = cluster.mounted is not None
            here = (NAMESPACE, DEPLOYMENT) == (namespace, name)
            return self.deployment(cluster, verb, flags, exists and here)
        if kind in ("secret", "secrets") and verb == "get":
            return self.get_secret(cluster, (namespace, name), flags)
        if kind in ("secret", "secrets") and verb == "delete":
            cluster.secrets.pop((namespace, name), None)
            return 0, "", ""
        if kind in ("pod", "pods", "po") and verb == "get":
            pods = self.pods(cluster) if namespace == NAMESPACE else []
            return self.show({"kind": "List", "items": pods}, flags)
        raise Unsupported(verb)

    def reached(self, flags: dict[str, str], env: dict[str, str]) -> Kubernetes | None:
        """Return the cluster a command's kubeconfig names, or ``None``."""
        path = Path(flags.get("--kubeconfig", env.get("KUBECONFIG", "/nonexistent")))
        return self.state.clusters.get(path.read_text() if path.is_file() else "")

    def helm(self, args: list[str], env: dict[str, str]) -> tuple[int, str, str]:
        """Install the operator, which leaves a healthy provisioner's pod running."""
        words, flags = split_flags(args)
        if words[:3] == ["get", "values", "arena-byoc-agent"]:
            return 0, json.dumps(yaml.safe_load(OPERATOR_VALUES)), ""
        if words[:2] != ["upgrade", "arena-byoc-agent"] or "--install" not in flags:
            raise Unsupported(" ".join(words))
        cluster = self.reached(flags, env)
        if cluster is None:
            return 1, "", "Error: Kubernetes cluster unreachable"
        self.install_operator(cluster)
        self.timeline.append("install the operator")
        return 0, "", ""

    def install_operator(self, cluster: Kubernetes) -> None:
        """Connect the operator, and start the provisioner unless it is running."""
        cluster.connected = True
        if cluster.mounted is None or cluster.available_at > self.waited:
            cluster.mounted = cluster.mounted or {}
            cluster.starting = True
            cluster.available_at = self.waited + self.starts_in

    def take_offline(self, provisioner_runs: bool = False) -> None:
        """Take the operator offline, its provisioner's rollout failed unless it runs."""
        cluster = self.kubernetes
        cluster.connected = False
        if not provisioner_runs:
            cluster.starting = cluster.rollout_failed = True
            cluster.available_at = math.inf

    def start_pod(self, cluster: Kubernetes) -> None:
        """Replace the provisioner's pod with one that mounts the Secret as it is."""
        cluster.starting = cluster.restarting = cluster.rollout_failed = False
        cluster.restarts += 1
        files = cluster.secrets.get((NAMESPACE, SECRET))
        if not self.stale_mount:
            cluster.mounted = {} if files is None else dict(files.data)

    def wait_for(self, cluster: Kubernetes, timeout: str) -> bool:
        """Wait until the provisioner is available, or for *timeout*."""
        parts = DURATION.fullmatch(timeout)
        if parts is None:
            msg = f"--timeout={timeout}"
            raise Unsupported(msg)
        minutes, seconds = (int(part or 0) for part in parts.groups())
        limit = self.waited + minutes * 60 + seconds
        self.waited = max(self.waited, min(limit, cluster.available_at))
        if cluster.available_at > self.waited:
            return False
        if cluster.starting:
            self.start_pod(cluster)
        return True

    @staticmethod
    def pods(cluster: Kubernetes) -> list[dict[str, Any]]:
        """The provisioner's pod, as Kubernetes lists it."""
        if cluster.mounted is None:
            return []
        name = f"{DEPLOYMENT}-{cluster.restarts}"
        ready = {"type": "Ready", "status": "True"}
        status = {"phase": "Running", "conditions": [ready]}
        return [{"kind": "Pod", "metadata": {"name": name}, "status": status}]

    def apply(
        self, cluster: Kubernetes, manifest: dict[str, Any], server_side: bool
    ) -> None:
        """Apply one manifest. Only Secrets are kept."""
        if manifest["kind"] != "Secret":
            return
        metadata = manifest["metadata"]
        encoded = manifest.get("data") or {}
        data = {name: base64.b64decode(each).decode() for name, each in encoded.items()}
        data |= manifest.get("stringData") or {}
        key = (metadata.get("namespace", "default"), metadata["name"])
        old = cluster.secrets.get(key)
        if old is not None and old.data == data:
            return
        # A client-side apply keeps a copy of the manifest on the object.
        annotations = {} if server_side else {"last-applied": json.dumps(manifest)}
        version = 1 if old is None else old.version + 1
        cluster.secrets[key] = Secret(data, annotations, version)
        if key == (NAMESPACE, SECRET):
            self.timeline.append("write the Secret")

    def get_secret(
        self, cluster: Kubernetes, key: tuple[str, str], flags: dict[str, str]
    ) -> tuple[int, str, str]:
        secret = cluster.secrets.get(key)
        if secret is None:
            if "--ignore-not-found" in flags:
                return 0, "", ""
            missing = f'secrets "{key[1]}" not found'
            return 1, "", f"Error from server (NotFound): {missing}"
        document = {
            "apiVersion": "v1",
            "kind": "Secret",
            "type": "Opaque",
            "metadata": {
                "name": key[1],
                "namespace": key[0],
                "resourceVersion": str(secret.version),
                "annotations": secret.annotations,
            },
            "data": {
                name: base64.b64encode(value.encode()).decode()
                for name, value in secret.data.items()
            },
        }
        return self.show(document, flags)

    @staticmethod
    def show(document: dict[str, Any], flags: dict[str, str]) -> tuple[int, str, str]:
        """Print a document in the format ``--output`` asks for."""
        output = flags.get("--output", "")
        if output == "json":
            return 0, json.dumps(document), ""
        if output == "yaml":
            return 0, yaml.safe_dump(document), ""
        if output == "name":
            items = document.get("items", [document])
            kinds = [f"{i['kind'].lower()}/{i['metadata']['name']}\n" for i in items]
            return 0, "".join(kinds), ""
        if output.startswith("jsonpath="):
            return 0, jsonpath(document, output.removeprefix("jsonpath=")), ""
        if output == "":
            return 0, f"{document.get('metadata', {}).get('name', '')}\n", ""
        raise Unsupported(output)

    def deployment(
        self, cluster: Kubernetes, verb: str, flags: dict[str, str], exists: bool
    ) -> tuple[int, str, str]:
        """The provisioner's Deployment: read it, restart it or wait for it."""
        if not exists:
            if verb == "get" and "--ignore-not-found" in flags:
                return 0, "", ""
            missing = f'deployments.apps "{DEPLOYMENT}" not found'
            return 1, "", f"Error from server (NotFound): {missing}"
        if verb == "get":
            metadata = {"name": DEPLOYMENT, "namespace": NAMESPACE}
            up = int(cluster.available_at <= self.waited)
            available = {"type": "Available", "status": str(bool(up))}
            status = {
                "readyReplicas": up,
                "availableReplicas": up,
                "replicas": 1,
                "conditions": [available],
            }
            document = {"kind": "Deployment", "metadata": metadata, "status": status}
            return self.show(document, flags)
        if verb == "rollout restart":
            cluster.restarting = True
            cluster.rollout_failed = False
            self.restarted_at.append(self.waited)
            self.timeline.append("restart the provisioner")
            return 0, "", ""
        if verb == "wait":
            if flags.get("--for", "").lower() != "condition=available":
                msg = f"wait --for={flags.get('--for')}"
                raise Unsupported(msg)
            # The old pod keeps the Deployment available through a restart.
            if not self.wait_for(cluster, flags.get("--timeout", "30s")):
                return 1, "", f"{TIMED_OUT} on deployments/{DEPLOYMENT}"
            return 0, "", ""
        if verb != "rollout status":
            raise Unsupported(verb)
        if cluster.rollout_failed and cluster.available_at > self.waited:
            failed = f'deployment "{DEPLOYMENT}" exceeded its progress deadline'
            return 1, "", f"error: {failed}"
        if not self.wait_for(cluster, flags.get("--timeout", "0s")):
            return 1, "", TIMED_OUT
        if cluster.restarting:
            self.start_pod(cluster)
            self.timeline.append("the provisioner restarted")
        return 0, "", ""

    def exec(self, cluster: Kubernetes, command: list[str]) -> tuple[int, str, str]:
        """Run the Nebius CLI in the provisioner's running pod."""
        if cluster.mounted is None or cluster.available_at > self.waited:
            return 1, "", "Error from server (NotFound): pods not found"
        words, flags = split_flags(command[1:])
        words = [word for word in words if word not in ("v1", "v2")]
        if Path(command[0]).name != "nebius":
            raise Unsupported(command[0])
        self.timeline.append("check from the pod")
        if flags.get("--profile", "nebius-default") != "nebius-default":
            return 1, "", "Error: profile not found"
        account = self.signs_in_as(cluster.mounted)
        if account is None:
            return self.refusal(cluster.mounted)
        read = " ".join(words)
        parent = flags.get("--parent-id", "")
        denied = 1, "", "Error: rpc error: code = PermissionDenied desc = denied"
        if read in ("iam whoami", "iam profile get"):
            info = self.state.resources[account].view()
            return 0, json.dumps({"service_account_profile": {"info": info}}), ""
        if any(refused in f"{read} {parent}" for refused in self.refused_reads):
            return denied
        if not self.may(account, "viewer", parent):
            return denied
        if read == "iam project list":
            items = [project.view() for project in self.find("project", parent)]
        elif read in (
            "quotas quota-allowance list",
            "capacity resource-advice list",
            "compute instance list",
        ):
            items = []
        else:
            raise Unsupported(read)
        return 0, json.dumps({"items": items} if items else {}), ""

    def terraform(
        self, args: list[str], env: dict[str, str], cwd: Path
    ) -> tuple[int, str, str]:
        """Terraform on the module in *cwd*."""
        targets = [
            arg.removeprefix("-target=") for arg in args if arg.startswith("-target=")
        ]
        words = [arg for arg in args if not arg.startswith("-")]
        state = self.state.terraform
        verb = " ".join(words[:2]) if words[0] == "state" else words[0]
        if verb == "init":
            # The state bucket's key has no session, so Nebius refuses it with one.
            if env.get("AWS_SESSION_TOKEN") and (cwd / "backend.tf").is_file():
                return 1, "", "Error: Unable to access object storage: Access Denied."
            return 0, "", ""
        if verb == "state list":
            if not state:
                return 1, "", "No state file was found!"
            listed = sorted(state)
            if DESTROYED[0] in state:
                listed = ["data.nebius_iam_v1_group.admins[0]", *listed]
            return 0, "\n".join(listed), ""
        if verb == "state pull":
            return 0, json.dumps({"resources": self.state_file()}), ""
        if verb == "state rm":
            del state[words[2]]
            return 0, "", ""
        if verb == "output":
            return self.terraform_output(words[1:], cwd)
        if verb == "plan":
            (out,) = [arg for arg in args if arg.startswith("-out=")]
            plan = self.terraform_plan(cwd, targets)
            if not targets:
                self.plans.append(plan)
                self.timeline.append("plan")
            saved = {"state": sorted(state.items()), "changes": plan}
            (cwd / out.removeprefix("-out=")).write_text(json.dumps(saved))
            return 0, "", ""
        if verb == "show":
            plan = json.loads((cwd / words[1]).read_text())["changes"]
            return 0, json.dumps({"resource_changes": self.shown(plan)}), ""
        if verb == "apply" and len(words) > 1:
            saved = json.loads((cwd / words[1]).read_text())
            if saved["state"] != [list(item) for item in sorted(state.items())]:
                return 1, "", "Error: Saved plan is stale"
            return self.terraform_apply(cwd, saved["changes"])
        if verb == "apply":
            return self.terraform_apply(cwd, self.terraform_plan(cwd, targets))
        if verb == "destroy":
            for address in targets or list(state):
                self.terraform_delete(address)
            return 0, "", ""
        raise Unsupported(verb)

    def state_file(self) -> list[dict[str, Any]]:
        """Terraform's state, as ``state pull`` prints its resources."""
        found = []
        for address, resource_id in self.state.terraform.items():
            kind, _, name = address.partition(".")
            name, _, index = name.partition("[")
            instance: dict[str, Any] = {"attributes": {"id": resource_id}}
            if index:
                instance["index_key"] = json.loads(index[:-1])
            found.append(
                {"mode": "managed", "type": kind, "name": name, "instances": [instance]}
            )
        return found

    @staticmethod
    def shown(plan: dict[str, str]) -> list[dict[str, Any]]:
        """A plan's changes as ``terraform show -json`` prints them."""
        actions = {
            "created": ["create"],
            "deleted": ["delete"],
            "replaced": ["delete", "create"],
            "updated": ["update"],
        }
        return [
            {"address": address, "change": {"actions": actions[change]}}
            for address, change in plan.items()
        ]

    def terraform_plan(self, cwd: Path, targets: list[str]) -> dict[str, str]:
        """Return what applying the module in *cwd* would change, by address."""
        module = self.module(cwd)
        planned = self.planned(module)
        state = self.state.terraform
        plan = dict.fromkeys(planned.keys() - state.keys(), "created")
        plan |= dict.fromkeys(state.keys() - planned.keys(), "deleted")
        if not targets:
            return plan | (self.drift.pop(0) if self.drift else {})
        blocks = {target.partition("[")[0] for target in targets}
        # A target brings what it depends on, but deletes only itself.
        reached = blocks.union(
            *(
                module.waits_for(block)
                for block in blocks
                if tuple(block.split(".")) in module.resource_bodies
            )
        )
        return {
            address: change
            for address, change in plan.items()
            if address.partition("[")[0] in (blocks if change == "deleted" else reached)
        }

    def terraform_apply(self, cwd: Path, plan: dict[str, str]) -> tuple[int, str, str]:
        """Make a plan's changes, creates first, as far as ``apply_fails_after`` allows."""
        module = self.module(cwd)
        planned = self.planned(module)
        done = 0

        def full() -> bool:
            return self.apply_fails_after is not None and done >= self.apply_fails_after

        created = [address for address, change in plan.items() if change == "created"]
        for address in sorted(
            created,
            key=lambda address: len(module.waits_for(address.partition("[")[0])),
        ):
            self.terraform_make(address, planned[address])
        if ADDED & set(created):
            self.timeline.append("give the nodes their viewer permit")
        for address, change in plan.items():
            if change == "updated":
                self.timeline.append(f"update {address}")
        deleted = [address for address, change in plan.items() if change == "deleted"]
        for address in sorted(deleted):
            if full():
                self.apply_fails_after = None
                return 1, "", "Error: rpc error: code = Unavailable"
            self.terraform_delete(address)
            done += 1
            if address in DESTROYED:
                self.timeline.append("destroy the nodes' tenant admin and its key")
        return 0, "", ""

    def terraform_output(self, names: list[str], cwd: Path) -> tuple[int, str, str]:
        """Print one output, or all of them."""
        module = self.module(cwd)
        values = {name: self.resolve(module.outputs[name]) for name in module.outputs}
        if "service_account_private_key" in values:
            key_id = self.state.terraform[DESTROYED[1]]
            values["service_account_private_key"] = self.private_keys[key_id]
        if names:
            return 0, json.dumps(values[names[0]]), ""
        return (
            0,
            json.dumps({name: {"value": each} for name, each in values.items()}),
            "",
        )

    # Looking back.

    def steps(self) -> list[str]:
        """What happened, in order, with repeats of one step counted once."""
        return [
            step
            for index, step in enumerate(self.timeline)
            if index == 0 or step != self.timeline[index - 1]
        ]

    def cloud(self) -> State:
        """A copy of everything a command can change, to compare with later."""
        return copy.deepcopy(self.state)

    def pin(self) -> ModulePin | None:
        """The module release pinned beside the cluster's Terraform state."""
        return read_module_pin(self.state_dir)

    def private_key_copies(self, result: Result | None, printed: str) -> list[str]:
        """Say where a private key can be read outside the Secret and the pod.

        :param result: The command's result: its output and its error.
        :param printed: What reached the terminal and the log.
        """
        places = {"the terminal or the log": printed + self.printed}
        if result is not None:
            places["the output"] = result.output
            places["the error"] = repr(result.exception)
            if result.exc_info is not None:
                lines = traceback.format_exception(*result.exc_info)
                places["the error"] += "".join(lines)
        for path in self.root.rglob("*"):
            if path.is_file():
                places[str(path)] = path.read_bytes().decode(errors="replace")
        for cluster in self.state.clusters.values():
            for (_, name), secret in cluster.secrets.items():
                places[f"Secret {name}'s annotations"] = str(secret.annotations)
        forms = [form for key in self.private_keys.values() for form in encodings(key)]
        return [
            place
            for place, text in places.items()
            if any(form in text for form in forms)
        ]


def install_package() -> bytes:
    """An operator install package as Arena packs it."""
    buffer = io.BytesIO()
    values = OPERATOR_VALUES.encode()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        info = tarfile.TarInfo("arena-byoc-install/agent-helm-values.yaml")
        info.size = len(values)
        tar.addfile(info, io.BytesIO(values))
    return buffer.getvalue()


def pem_private_key() -> str:
    """Return a fresh EC private key in PKCS#8 PEM format."""
    return (
        ec.generate_private_key(ec.SECP256R1())
        .private_bytes(Encoding.PEM, PrivateFormat.PKCS8, NoEncryption())
        .decode()
    )


def is_pem_private_key(text: str) -> bool:
    """Return whether *text* parses as an unencrypted PEM private key."""
    try:
        load_pem_private_key(text.encode(), password=None)
    except (TypeError, ValueError, UnsupportedAlgorithm):
        return False
    return True


def encodings(key: str) -> list[str]:
    """Return each body line of *key*, and how it shows inside a longer base64 text."""
    lines = [line for line in key.splitlines() if line and not line.startswith("-----")]
    return [
        form
        for line in lines
        for form in (
            line,
            *(
                base64.b64encode(b"\0" * pad + line.encode()).decode()[4:-4]
                for pad in range(3)
            ),
        )
    ]


def process_class(world: World) -> type:
    """Return a ``subprocess.Popen`` whose processes *world* answers."""

    class Process:
        def __init__(self, args: list[str], **options: Any) -> None:
            self.args = args
            self.options = options
            self.returncode: int | None = None
            self.stdin = self.stdout = self.stderr = None

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_: object) -> None:
            return None

        def communicate(
            self, input: str | bytes | None = None, timeout: float | None = None
        ) -> tuple[Any, Any]:
            text = input.decode() if isinstance(input, bytes) else input or ""
            env = self.options.get("env") or dict(os.environ)
            cwd = Path(self.options.get("cwd") or Path.cwd())
            self.returncode, out, err = world.run(self.args, text, env, cwd)
            return self.shown("stdout", out), self.shown("stderr", err)

        def shown(self, stream: str, text: str) -> str | bytes | None:
            """Return a captured stream, or let it reach the terminal."""
            where = self.options.get(stream)
            if where == subprocess.PIPE:
                as_text = self.options.get("text") or self.options.get("encoding")
                return text if as_text else text.encode()
            if where != subprocess.DEVNULL:
                world.printed += text
            return None

        def poll(self) -> int | None:
            return self.returncode

        def wait(self, timeout: float | None = None) -> int | None:
            return self.returncode

        def kill(self) -> None:
            return None

    return Process
