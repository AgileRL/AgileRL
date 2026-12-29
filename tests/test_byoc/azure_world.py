# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""Azure resources visible to the CLI and the Terraform process."""

from __future__ import annotations

import base64
import json
import threading
from pathlib import Path
from typing import Any

from .azure_cli import PRIVATE, SCOPE, SUB, TENANT, Subscription, option

KUBE_UID = "6f1c2d3e-0000-4000-8000-000000000001"
GPU = "Standard_NC24ads_A100_v4"
NAME = "acme-ab12cd34"
HOME = "eastus2"
WEST = "westus2"
STATE = NAME + "-tfstate"
DATA = NAME + "-data"
JOBS = NAME + "-jobs"
ACCOUNT_NAME = "arenaab12cd34tf"
GROUP = SCOPE + "/resourceGroups/"
MAIN = GROUP + NAME + "/providers/"
AKS = MAIN + "Microsoft.ContainerService/managedClusters/" + NAME
ACCOUNT_ID = (
    GROUP + STATE + "/providers/Microsoft.Storage/storageAccounts/" + ACCOUNT_NAME
)
CONTAINER = ACCOUNT_ID + "/blobServices/default/containers/" + STATE
KEY = f"clusters/{NAME}/terraform.tfstate"
TAGS = {"managed-by": "arena", "arena-cluster": NAME}
OWNER = {
    "Arena:Managed-By": "arena-byoc-provisioner",
    "ARENA:provisioner": "byoc-c1a2b",
}
EGRESS = "byoc-c1a2b-egress-westus2"
NET = GROUP + JOBS + "/providers/Microsoft.Network/"
NAT = NET + "natGateways/" + EGRESS
IP = NET + "publicIPAddresses/" + EGRESS
SUBNET = MAIN + "Microsoft.Network/virtualNetworks/arena-ab12cd34-westus2/subnets/jobs"
APP_ID = "cccccccc-cccc-4ccc-8ccc-cccccccccccc"
USER = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"
OTHER = "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb"
BLOB_ROLE = "Storage Blob Data Contributor"
ADMIN = "Azure Kubernetes Service RBAC Cluster Admin"
CLUSTER = "azurerm_kubernetes_cluster.arena"
KEPT = (
    "azurerm_resource_group.data",
    "azurerm_storage_account.arena_data",
    "azurerm_storage_container.arena_data",
    "azurerm_user_assigned_identity.operator",
    "azurerm_role_assignment.operator_data",
    "azurerm_role_assignment.operator_delegator",
)


def group(name: str) -> dict[str, Any]:
    return {"id": GROUP + name, "name": name, "location": HOME, "tags": dict(TAGS)}


def account() -> dict[str, Any]:
    return {
        "id": ACCOUNT_ID,
        "name": ACCOUNT_NAME,
        "resourceGroup": STATE,
        "location": HOME,
        "tags": dict(TAGS),
        "type": "Microsoft.Storage/storageAccounts",
        "sku": {"name": "Standard_LRS"},
        "kind": "StorageV2",
        "allowBlobPublicAccess": False,
        "allowSharedKeyAccess": False,
        "minimumTlsVersion": "TLS1_2",
    }


def job(
    kind: str = "Microsoft.Compute/virtualMachines",
    name: str = "running",
    location: str = WEST,
) -> dict[str, Any]:
    return {
        "name": name,
        "location": location,
        "type": kind,
        "tags": dict(OWNER),
        "resourceGroup": JOBS,
        "id": GROUP + JOBS + "/providers/" + kind + "/" + name,
    }


def outputs(west: bool = True) -> dict[str, Any]:
    nsg = MAIN + "Microsoft.Network/networkSecurityGroups/arena-ab12cd34-jobs-"
    return {
        "cluster_name": NAME,
        "resource_group": NAME,
        "cluster_id": AKS,
        "region": HOME,
        "subscription_id": SUB,
        "context": NAME,
        "storage_bucket": DATA,
        "storage_account": "arenaab12cd34data",
        "filesystem_id": None,
        "storage_class_name": None,
        "job_network": {
            "provisionerClientId": USER,
            "operatorClientId": OTHER,
            "jobIdentityId": MAIN
            + "Microsoft.ManagedIdentity/userAssignedIdentities/arena-ab12cd34-job",
            "resourceGroup": JOBS,
            "subnetId": SUBNET.replace(WEST, "host"),
            "networkSecurityGroupId": nsg + HOME,
            "vnetCidr": "10.143.0.0/16",
            "regions": {
                WEST: {
                    "subnetId": SUBNET,
                    "networkSecurityGroupId": nsg + WEST,
                    "vnetCidr": "10.128.0.0/18",
                    "egress": {"resourceGroup": JOBS},
                }
            }
            if west
            else {},
        },
    }


def tags(args: list[str]) -> dict[str, str]:
    return dict(
        pair.split("=", 1) for pair in args if "=" in pair and not pair.startswith("-")
    )


class AzureWorld(Subscription):
    def __init__(self, programs: Path) -> None:
        super().__init__(programs)
        self.groups = {name: group(name) for name in (JOBS, STATE, DATA)}
        self.accounts = [account()]
        self.containers = [{"id": CONTAINER, "name": STATE, "publicAccess": "None"}]
        self.blobs = [KEY]
        self.data = True
        self.extra: list[dict[str, Any]] = []
        self.user = USER
        self.claims: dict[str, object] | None = None
        self.grants: list[tuple[str, str, str]] = []
        self.jobs: list[dict[str, Any]] = []
        self.reservations: list[dict[str, Any]] = []
        self.subnet: dict[str, Any] = {"id": SUBNET, "natGateway": None}
        self.stuck = False
        self.rebind_ip = False
        self.addresses = [CLUSTER, *KEPT]
        self.subnet_id: str | None = SUBNET
        self.tf: list[list[str]] = []
        self.config: Path | None = None
        self.ready_after = 0
        self.grant_error = "AuthorizationPermissionMismatch"
        self.aks: dict[str, Any] | None = {
            **group(NAME),
            "id": AKS,
            "resourceGroup": NAME,
            "type": "Microsoft.ContainerService/managedClusters",
            "agentPoolProfiles": [
                {"name": "edge", "mode": "User", "availabilityZones": None},
                {"name": "system", "mode": "System", "availabilityZones": ["1"]},
            ],
        }
        self.sku_sizes: list[str | None] = []
        self.skus: dict[str, list[dict[str, Any]]] = {}
        self.usage: dict[str, list[dict[str, Any]]] = {}
        self.queries: list[tuple[str, str]] = []
        self.workers: set[int] = set()
        self.tf_error = ""
        self.changes: list[dict[str, Any]] = []
        self.values = outputs(False)
        self.installs: list[str] = []
        self.applied: list[str] = []
        self.inputs: dict[str, Any] = {}

    def quota(
        self,
        region: str,
        limit: int = 1,
        machine: str = GPU,
        family: str = "NCadsA100v4Family",
    ) -> None:
        self.skus.setdefault(region, []).append(
            {
                "name": machine,
                "family": family,
                "resourceType": "virtualMachines",
                "locations": [region],
            }
        )
        self.usage.setdefault(region, []).append(
            {
                "name": {"value": family.upper(), "localizedValue": "unrelated"},
                "limit": str(limit),
                "currentValue": "0",
            }
        )

    def pair(self) -> None:
        self.jobs = [
            {
                **job("Microsoft.Network/natGateways", EGRESS),
                "subnets": [{"id": SUBNET}],
                "publicIpAddresses": [{"id": IP}],
            },
            {
                **job("Microsoft.Network/publicIPAddresses", EGRESS),
                "natGateway": {"id": NAT},
            },
        ]
        self.subnet["natGateway"] = {"id": NAT}

    def process(
        self,
        argv: list[str],
        stdin: str,
        timeout: float | None,
        options: dict[str, Any],
    ) -> tuple[int, str, str]:
        tool = Path(argv[0]).name
        if tool == "kubectl":
            if argv[1] == "version":
                return (
                    0,
                    json.dumps({"serverVersion": {"major": "1", "minor": "35"}}),
                    "",
                )
            if "kube-system" in argv:
                return 0, KUBE_UID, ""
            assert argv[1] == "apply", argv
            self.applied.append(stdin)
            return 0, "", ""
        if tool == "helm":
            self.installs.append(" ".join(argv))
            return 0, "", ""
        if tool == "terraform":
            assert timeout is None
            self.tf.append(argv[1:])
            return self.terraform(argv[1:], Path(options["cwd"]))
        if tool == "kubelogin":
            assert timeout
            assert timeout <= 60
            assert argv[1] == "convert-kubeconfig"
            assert (option(argv, "-l") or option(argv, "--login")) == "azurecli"
            target = option(argv, "--kubeconfig") or options.get("env", {}).get(
                "KUBECONFIG"
            )
            assert self.config
            assert target
            assert Path(target) == self.config
            assert self.config.stat().st_mode & 0o077 == 0
            self.config.write_text("converted")
            if self.fault == ("kubelogin", "denied"):
                return 1, "", PRIVATE
            return 0, "", ""
        if argv[1:3] == ["storage", "blob"] and self.ready_after:
            self.ready_after -= 1
            return 1, "", self.grant_error
        return self.answer(argv, stdin, timeout)

    def terraform(self, args: list[str], cwd: Path) -> tuple[int, str, str]:
        if args[:2] == ["state", "list"]:
            return 0, "\n".join(self.addresses), ""
        if args[:2] == ["state", "pull"]:
            resources = (
                [
                    {
                        "mode": "managed",
                        "type": "azurerm_subnet",
                        "name": "jobs",
                        "instances": [
                            {"index_key": WEST, "attributes": {"id": self.subnet_id}}
                        ],
                    }
                ]
                if self.subnet_id
                else []
            )
            return 0, json.dumps({"resources": resources}), ""
        if args[0] == "show":
            return 0, json.dumps({"resource_changes": self.changes}), ""
        if args[0] == "output":
            return 0, json.dumps({k: {"value": v} for k, v in self.values.items()}), ""
        if args[0] == "plan":
            self.inputs = json.loads((cwd / "terraform.tfvars.json").read_text())
        if args[0] == "apply":
            self.blobs = [KEY]
        if self.tf_error == args[0]:
            return 1, "", "state locked"
        if args[0] == "destroy":
            targets = [
                a.removeprefix("-target=") for a in args if a.startswith("-target=")
            ]
            self.addresses = [a for a in self.addresses if targets and a not in targets]
            self.data = "azurerm_storage_container.arena_data" in self.addresses
        assert args[0] in ("init", "plan", "apply", "destroy"), args
        return 0, "", ""

    def dispatch(self, operation: str, args: list[str], stdin: str) -> object:
        name = option(args, "--name") or option(args, "-n")
        rg = option(args, "--resource-group") or option(args, "-g")
        if operation.split()[-1] in {
            "create",
            "delete",
            "update",
        } and not operation.startswith("role definition"):
            self.writes.append((operation, args))
        if operation == "account get-access-token":
            assert option(args, "--resource") == "https://management.azure.com/"
            claims = self.claims
            if claims is None:
                claims = {"tid": TENANT.upper(), "oid": self.user.upper()}
            payload = base64.urlsafe_b64encode(json.dumps(claims).encode()).decode()
            return {"accessToken": f"header.{payload.rstrip('=')}.{PRIVATE}"}
        if operation.startswith("vm "):
            region = option(args, "--location") or option(args, "-l")
            assert region
            self.queries.append((operation, region))
            self.workers.add(threading.get_ident())
            if operation == "vm list-skus":
                assert option(args, "--resource-type") == "virtualMachines"
                self.sku_sizes.append(option(args, "--size"))
                return self.skus.get(region, [])
            assert operation == "vm list-usage"
            return self.usage.get(region, [])
        if operation == "role assignment list":
            assert option(args, "--assignee-object-id") == self.user
            assert option(args, "--fill-principal-name") == "false"
            return [
                {"principalId": u, "roleDefinitionName": r, "scope": s}
                for u, r, s in self.grants
                if s == option(args, "--scope") and u == self.user
            ]
        if operation == "role assignment create":
            user = option(args, "--assignee-object-id")
            expected = (
                "User"
                if self.selected["user"]["type"] == "user"
                else "ServicePrincipal"
            )
            assert option(args, "--assignee-principal-type") == expected
            role = option(args, "--role")
            scope = option(args, "--scope")
            assert user
            assert role
            assert scope
            self.grants.append((user, role, scope))
            return {"principalId": user, "scope": scope, "roleDefinitionName": role}
        if operation == "aks show":
            assert name == rg == NAME
            return self.aks
        if operation == "aks list":
            assert rg in (None, NAME)
            return [self.aks] if self.aks else []
        if operation == "aks get-credentials":
            assert name == rg == NAME
            assert "--admin" not in args
            assert option(args, "--format") == "exec"
            path = option(args, "--file") or option(args, "-f")
            assert path
            self.config = Path(path)
            if self.config.exists():
                assert self.config.stat().st_mode & 0o077 == 0
                assert not self.config.read_bytes()
            self.config.touch(mode=0o600)
            self.config.write_text("exec")
            return {}
        if operation.startswith(("group ", "storage ", "resource ")):
            return self.storage(operation, args, name, rg)
        if operation.startswith(("network ", "capacity ")):
            return self.network(operation, args, name, rg)
        return super().dispatch(operation, args, stdin)

    def storage(
        self, op: str, args: list[str], name: str | None, rg: str | None
    ) -> object:
        if op == "group list":
            return list(self.groups.values())
        if op == "group exists":
            return name in self.groups
        if op == "group show":
            return self.groups[name]
        if op == "group create":
            assert name == STATE
            self.groups[name] = {
                **group(name),
                "tags": tags(args),
                "location": option(args, "--location") or option(args, "-l"),
            }
            return self.groups[name]
        if op == "group delete":
            assert name == STATE
            assert "--no-wait" not in args
            del self.groups[name]
            self.accounts.clear()
            self.containers.clear()
            self.blobs.clear()
            return None
        if op == "resource list":
            assert rg in (JOBS, STATE)
            return self.jobs if rg == JOBS else self.accounts + self.extra
        if op == "storage account list":
            data = (
                [
                    {
                        "id": GROUP
                        + DATA
                        + "/providers/Microsoft.Storage/storageAccounts/arenaab12cd34data",
                        "name": "arenaab12cd34data",
                        "resourceGroup": DATA,
                    }
                ]
                if self.data
                else []
            )
            return [a for a in self.accounts + data if rg in (None, a["resourceGroup"])]
        if op == "storage account check-name":
            return {"nameAvailable": not self.accounts}
        if op == "storage account show":
            assert name == ACCOUNT_NAME
            assert rg == STATE
            return self.accounts[0]
        if op == "storage account create":
            assert name == ACCOUNT_NAME
            assert rg == STATE
            self.accounts = [
                {
                    **account(),
                    "tags": tags(args),
                    "location": option(args, "--location") or option(args, "-l"),
                    "sku": {"name": option(args, "--sku")},
                    "kind": option(args, "--kind"),
                    "minimumTlsVersion": option(args, "--min-tls-version"),
                    "allowBlobPublicAccess": option(args, "--allow-blob-public-access")
                    != "false",
                    "allowSharedKeyAccess": option(args, "--allow-shared-key-access")
                    != "false",
                }
            ]
            return self.accounts[0]
        acct = option(args, "--account-name") or option(args, "--storage-account")
        if op == "storage container-rm list":
            assert (acct, rg) in [(ACCOUNT_NAME, STATE), ("arenaab12cd34data", DATA)]
            return (
                self.containers
                if rg == STATE
                else ([{"name": DATA}] if self.data else [])
            )
        if op == "storage container-rm create":
            assert (acct, rg, name) == (ACCOUNT_NAME, STATE, STATE)
            self.containers = [
                {
                    "id": CONTAINER,
                    "name": STATE,
                    "publicAccess": option(args, "--public-access") or "None",
                }
            ]
            # Azure returns JSON null on create and the string "None" on list.
            return {**self.containers[0], "publicAccess": None}
        assert acct == ACCOUNT_NAME
        assert option(args, "--auth-mode") == "login"
        assert option(args, "--container-name") == STATE or option(args, "-c") == STATE
        if op == "storage blob exists":
            return {"exists": name in self.blobs}
        assert op == "storage blob list", args
        return [{"name": key} for key in self.blobs]

    def network(
        self, op: str, args: list[str], name: str | None, rg: str | None
    ) -> object:
        if op == "capacity reservation group list":
            assert rg == JOBS
            return self.reservations
        if op.startswith("network vnet subnet"):
            assert option(args, "--ids") == SUBNET or (
                rg == NAME
                and option(args, "--vnet-name") == "arena-ab12cd34-westus2"
                and name == "jobs"
            )
            if op.endswith("update"):
                if not self.stuck:
                    self.subnet["natGateway"] = None
                    self.jobs[0]["subnets"] = []
            return self.subnet
        target = NAT if "nat gateway" in op else IP
        assert option(args, "--ids") == target or (rg == JOBS and name == EGRESS)
        resource = next(r for r in self.jobs if r["id"].lower() == target.lower())
        if op.endswith("delete"):
            self.jobs.remove(resource)
            for item in self.jobs:
                if (item.get("natGateway") or {}).get(
                    "id", ""
                ).lower() == target.lower():
                    item["natGateway"] = (
                        {"id": NAT + "-other"} if self.rebind_ip else None
                    )
            return None
        assert op.endswith("show")
        return resource
