# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""Explicit Azure subscription setup for trusted cluster installers."""

from __future__ import annotations

import json
import shutil
import time

import click

from agilerl.byoc.provisioning.providers.azure.az import require_az_login, run_az
from agilerl.byoc.provisioning.providers.azure.spec import AzureSpec, azure_id

PROVIDERS = (
    "Microsoft.ContainerService",
    "Microsoft.Network",
    "Microsoft.Compute",
    "Microsoft.Storage",
    "Microsoft.ManagedIdentity",
    "Microsoft.Authorization",
)

MANAGED_RESOURCES = {
    "Resources": ("subscriptions/resourceGroups",),
    "Authorization": ("roleDefinitions", "roleAssignments"),
    "Compute": (),
    "ContainerService": ("managedClusters", "managedClusters/agentPools"),
    "ManagedIdentity": (
        "userAssignedIdentities",
        "userAssignedIdentities/federatedIdentityCredentials",
    ),
    "Storage": (
        "storageAccounts",
        "storageAccounts/blobServices/containers",
        "storageAccounts/fileServices/shares",
    ),
    "Network": (
        "virtualNetworks",
        "virtualNetworks/subnets",
        "virtualNetworks/virtualNetworkPeerings",
        "networkSecurityGroups",
        "networkSecurityGroups/securityRules",
        "natGateways",
        "publicIPAddresses",
    ),
}
# The Terraform provider also asks for storage account keys on every read. It carries
# on when Azure refuses, and the module never uses the keys, so the role leaves
# Microsoft.Storage/storageAccounts/listKeys/action out.
INSTALLER_ACTIONS = {
    "Microsoft.ContainerService/managedClusters/listClusterUserCredential/action",
    "Microsoft.ManagedIdentity/userAssignedIdentities/assign/action",
    "Microsoft.Network/virtualNetworks/peer/action",
    "Microsoft.Network/virtualNetworks/subnets/joinViaServiceEndpoint/action",
    "Microsoft.Network/virtualNetworks/subnets/join/action",
    "Microsoft.Network/networkSecurityGroups/join/action",
    "Microsoft.Network/natGateways/join/action",
    "Microsoft.Network/publicIPAddresses/join/action",
}
for namespace, resources in MANAGED_RESOURCES.items():
    INSTALLER_ACTIONS.add(f"Microsoft.{namespace}/*/read")
    INSTALLER_ACTIONS.update(
        f"Microsoft.{namespace}/{resource}/{verb}"
        for resource in resources
        for verb in ("write", "delete")
    )


def _pending_providers(subscription_id: str, timeout: float = 60) -> dict[str, str]:
    """Check each required provider before changing the subscription."""
    rows = run_az(
        "provider list",
        subscription_id,
        "--query",
        "[].{namespace:namespace,registrationState:registrationState}",
        timeout=timeout,
    )
    invalid = "az provider list returned incomplete or invalid registration data."
    if not isinstance(rows, list):
        raise click.ClickException(invalid)
    states = {}
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("namespace"), str):
            raise click.ClickException(invalid)
        name = row["namespace"]
        if name in PROVIDERS:
            state = row.get("registrationState")
            if state == "Unregistering":
                msg = f"{name} is unregistering. Retry once it finishes."
                raise click.ClickException(msg)
            if name in states or state not in (
                "Registered",
                "Registering",
                "NotRegistered",
                "Unregistered",
            ):
                raise click.ClickException(invalid)
            states[name] = state
    if len(states) != len(PROVIDERS):
        raise click.ClickException(invalid)
    return {name: state for name, state in states.items() if state != "Registered"}


def require_azure_setup(azure: AzureSpec) -> None:
    """Check create prerequisites without changing the subscription."""
    require_az_login(azure.tenant_id, azure.subscription_id)
    if shutil.which("kubelogin") is None:
        msg = "Install kubelogin and add it to PATH before creating an AKS cluster."
        raise click.ClickException(msg)
    pending = _pending_providers(azure.subscription_id)
    if pending:
        msg = (
            f"Azure providers not registered: {', '.join(pending)}. "
            "Ask an administrator to run 'arena clusters bootstrap-azure-provisioner "
            f"--subscription-id {azure.subscription_id} --tenant-id {azure.tenant_id}'."
        )
        raise click.ClickException(msg)


def _register_providers(subscription_id: str) -> None:
    pending = _pending_providers(subscription_id)
    if not pending:
        return
    for name, state in pending.items():
        if state in ("NotRegistered", "Unregistered"):
            run_az("provider register", subscription_id, "--namespace", name)
    deadline = time.monotonic() + 600
    while (remaining := deadline - time.monotonic()) > 0:
        pending = _pending_providers(subscription_id, min(60, remaining))
        if not pending:
            return
        time.sleep(max(0, min(5, deadline - time.monotonic())))
    msg = f"Azure provider registration timed out for {', '.join(pending)}."
    raise click.ClickException(msg)


def _permissions_match(permissions: object) -> bool:
    invalid = "az role definition list returned invalid permissions."
    if not isinstance(permissions, list) or not permissions:
        raise click.ClickException(invalid)
    actions = set()
    other_rights = False
    for block in permissions:
        if not isinstance(block, dict):
            raise click.ClickException(invalid)
        for key in ("actions", "notActions", "dataActions", "notDataActions"):
            rights = block.get(key)
            if not isinstance(rights, list) or not all(
                isinstance(v, str) for v in rights
            ):
                raise click.ClickException(invalid)
            if key == "actions":
                actions.update(rights)
            elif rights:
                other_rights = True
    return not other_rights and actions == INSTALLER_ACTIONS


def role_name(subscription_id: str) -> str:
    """Custom role names must be unique across the tenant."""
    return f"arena-byoc-provision-{subscription_id}"


def _role_change(subscription_id: str) -> dict[str, object] | None:
    """Plan the role write only after confirming ownership and scope."""
    name = role_name(subscription_id)
    scope = f"/subscriptions/{subscription_id}"
    description = f"Arena BYOC provision for {subscription_id}"
    document: dict[str, object] = {
        "Name": name,
        "IsCustom": True,
        "Description": description,
        "AssignableScopes": [scope],
        "Actions": sorted(INSTALLER_ACTIONS),
        "NotActions": [],
        "DataActions": [],
        "NotDataActions": [],
    }
    roles = run_az("role definition list", subscription_id, "--name", name)
    if roles == []:
        return document
    invalid = f"az role definition list did not return a unique Arena role for {scope}."
    if not isinstance(roles, list) or len(roles) != 1 or not isinstance(roles[0], dict):
        raise click.ClickException(invalid)
    role = roles[0]
    role_id = role.get("name")
    if (
        role.get("roleName") != name
        or role.get("roleType") != "CustomRole"
        or role.get("description") != description
        or role.get("assignableScopes") != [scope]
        or not isinstance(role_id, str)
        or role.get("id")
        != f"{scope}/providers/Microsoft.Authorization/roleDefinitions/{role_id}"
    ):
        raise click.ClickException(invalid)
    try:
        document["Id"] = azure_id(role_id)
    except ValueError as exc:
        raise click.ClickException(invalid) from exc
    return None if _permissions_match(role.get("permissions")) else document


def bootstrap_provisioner(subscription_id: str, tenant_id: str) -> None:
    """Register providers and reconcile the subscription's installer role."""
    require_az_login(tenant_id, subscription_id)
    _register_providers(subscription_id)
    change = _role_change(subscription_id)
    if change is not None:
        verb = "update" if "Id" in change else "create"
        run_az(
            f"role definition {verb}",
            subscription_id,
            "--role-definition",
            json.dumps(change),
        )
