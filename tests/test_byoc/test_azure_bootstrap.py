# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""AZ13 account checks and the subscription administrator's explicit bootstrap."""

from __future__ import annotations

from typing import Any

import click
import pytest

from agilerl.byoc.provisioning.providers.azure.az import require_az_login, run_az
from agilerl.byoc.provisioning.providers.azure.provisioner import bootstrap_provisioner

from .azure_cli import (
    NAMESPACES,
    PRIVATE,
    ROLE,
    ROLE_ID,
    SCOPE,
    SUB,
    TENANT,
    Subscription,
)
from .nebius_world import World
from .terraform_values import evaluate
from .test_module_catalog import azure_plan, azure_tf_text

WRITE_DELETE = {
    "Resources": ["subscriptions/resourceGroups"],
    "Authorization": ["roleDefinitions", "roleAssignments"],
    "Compute": [],
    "ContainerService": ["managedClusters", "managedClusters/agentPools"],
    "ManagedIdentity": [
        "userAssignedIdentities",
        "userAssignedIdentities/federatedIdentityCredentials",
    ],
    "Storage": [
        "storageAccounts",
        "storageAccounts/blobServices/containers",
        "storageAccounts/fileServices/shares",
    ],
    "Network": [
        "virtualNetworks",
        "virtualNetworks/subnets",
        "virtualNetworks/virtualNetworkPeerings",
        "networkSecurityGroups",
        "networkSecurityGroups/securityRules",
        "natGateways",
        "publicIPAddresses",
    ],
}
ACTIONS = (
    {f"Microsoft.{ns}/*/read" for ns in WRITE_DELETE}
    | {
        f"Microsoft.{ns}/{path}/{verb}"
        for ns, paths in WRITE_DELETE.items()
        for path in paths
        for verb in ("write", "delete")
    }
    | {
        "Microsoft.ContainerService/managedClusters/listClusterUserCredential/action",
        "Microsoft.ManagedIdentity/userAssignedIdentities/assign/action",
        "Microsoft.Network/virtualNetworks/peer/action",
        "Microsoft.Network/virtualNetworks/subnets/joinViaServiceEndpoint/action",
        "Microsoft.Network/virtualNetworks/subnets/join/action",
        "Microsoft.Network/networkSecurityGroups/join/action",
        "Microsoft.Network/natGateways/join/action",
        "Microsoft.Network/publicIPAddresses/join/action",
    }
)
# Calls azurerm makes on storage account reads whose 403 reply is harmless.
EXPECTED_DENIED = frozenset(
    {
        "Microsoft.Storage/storageAccounts/listKeys/action",
    }
)


def current_role() -> dict[str, Any]:
    return {
        "name": ROLE_ID,
        "id": f"{SCOPE}/providers/Microsoft.Authorization/roleDefinitions/{ROLE_ID}",
        "roleName": ROLE,
        "roleType": "CustomRole",
        "description": f"Arena BYOC provision for {SUB}",
        "assignableScopes": [SCOPE],
        "permissions": [
            {
                "actions": sorted(ACTIONS, reverse=True),
                "notActions": [],
                "dataActions": [],
                "notDataActions": [],
            }
        ],
    }


def check_role(document: dict[str, Any]) -> None:
    assert document.get("rolename", document.get("name")) == ROLE
    assert document["description"] == f"Arena BYOC provision for {SUB}"
    assert document["assignablescopes"] == [SCOPE]
    assert document.get("iscustom", True) is True
    assert document.get("roletype", "CustomRole") == "CustomRole"
    actions = set()
    for block in document.get("permissions", [document]):
        rights = {key.lower(): value for key, value in block.items()}
        actions.update(rights["actions"])
        for field in ("notactions", "dataactions", "notdataactions"):
            assert rights.get(field, []) == []
    assert actions == ACTIONS


def test_login_checks_active_and_explicit_subscription(
    subscription: Subscription,
) -> None:
    require_az_login(TENANT, SUB)
    assert {("account show", None), ("account show", SUB)} <= set(subscription.calls)
    assert not subscription.writes


@pytest.mark.parametrize("context", ["active", "selected"])
@pytest.mark.parametrize(
    ("key", "bad"),
    [
        ("id", TENANT),
        ("tenantId", SUB),
        ("state", "Disabled"),
        ("user", {}),
        ("user", {"name": "unknown", "type": "unknown"}),
    ],
)
def test_bootstrap_requires_both_usable_contexts_before_writes(
    subscription: Subscription, context: str, key: str, bad: object
) -> None:
    getattr(subscription, context)[key] = bad
    subscription.states["Microsoft.Compute"] = "NotRegistered"
    with pytest.raises(click.ClickException, match=SUB) as caught:
        bootstrap_provisioner(SUB, TENANT)
    assert f"az login --tenant {TENANT}" in str(caught.value)
    assert f"az account set --subscription {SUB}" in str(caught.value)
    assert not subscription.writes


def test_bootstrap_needs_az_even_for_an_existing_role(
    subscription: Subscription,
) -> None:
    (subscription.programs / "az").unlink()
    subscription.role = current_role()
    with pytest.raises(click.ClickException, match=r"\baz\b"):
        bootstrap_provisioner(SUB, TENANT)
    assert not subscription.writes


def test_bootstrap_registers_only_missing_namespaces_then_creates_exact_role(
    subscription: Subscription,
) -> None:
    subscription.states.update(dict.fromkeys(NAMESPACES, "NotRegistered"))
    subscription.states["Microsoft.Other"] = "NotRegistered"
    bootstrap_provisioner(SUB, TENANT)
    *registrations, (operation, document) = subscription.writes
    assert sorted(registrations) == sorted(
        ("provider register", ns) for ns in NAMESPACES
    )
    assert operation == "role definition create"
    check_role(document)
    subscription.writes.clear()
    bootstrap_provisioner(SUB, TENANT)
    assert not subscription.writes


def test_bootstrap_waits_for_existing_registration_without_restarting_it(
    subscription: Subscription,
) -> None:
    subscription.states["Microsoft.Network"] = "Registering"
    subscription.states["Microsoft.Storage"] = "NotRegistered"
    bootstrap_provisioner(SUB, TENANT)
    assert subscription.states == dict.fromkeys(NAMESPACES, "Registered")
    assert [op for op, _ in subscription.writes] == [
        "provider register",
        "role definition create",
    ]
    assert subscription.writes[0][1] == "Microsoft.Storage"


def test_identical_role_in_another_order_needs_no_writes(
    subscription: Subscription,
) -> None:
    subscription.role = current_role()
    bootstrap_provisioner(SUB, TENANT)
    subscription.role["permissions"][0]["actions"].reverse()
    bootstrap_provisioner(SUB, TENANT)
    assert not subscription.writes


@pytest.mark.parametrize(
    "field", ["actions", "notActions", "dataActions", "notDataActions"]
)
def test_role_drift_is_corrected_in_place(
    subscription: Subscription, field: str
) -> None:
    subscription.role = current_role()
    subscription.role["permissions"][0][field].append("*")
    bootstrap_provisioner(SUB, TENANT)
    [(operation, document)] = subscription.writes
    assert operation == "role definition update"
    assert (
        ROLE_ID in (document.get("id"), document.get("name"))
        or document.get("id") == subscription.role["id"]
    )
    check_role(document)


@pytest.mark.parametrize(
    "change",
    [
        {"roleType": "BuiltInRole"},
        {"description": "Another administrator's role"},
        {"assignableScopes": [f"/subscriptions/{TENANT}"]},
        {"assignableScopes": [SCOPE, f"/subscriptions/{TENANT}"]},
    ],
)
def test_never_replace_a_foreign_role(subscription: Subscription, change: dict) -> None:
    subscription.role = {**current_role(), **change}
    with pytest.raises(click.ClickException, match=r"(?i)role|scope"):
        bootstrap_provisioner(SUB, TENANT)
    assert not subscription.writes


@pytest.mark.parametrize(
    "operation", ["account show", "provider", "role definition list"]
)
@pytest.mark.parametrize("failure", ["denied", "malformed", "empty", "timeout"])
def test_unreadable_azure_state_is_not_absence(
    subscription: Subscription,
    operation: str,
    failure: str,
) -> None:
    subscription.fault = (operation, failure)
    with pytest.raises(click.ClickException, match=r"\baz\b") as caught:
        bootstrap_provisioner(SUB, TENANT)
    message = str(caught.value)
    assert operation.split()[0] in message.lower()
    assert PRIVATE not in message
    if operation == "account show" and failure == "denied":
        assert f"az login --tenant {TENANT}" in message
        assert f"az account set --subscription {SUB}" in message
    if failure == "timeout":
        assert subscription.killed
    assert not subscription.writes


def test_interrupt_stops_the_child_and_propagates(subscription: Subscription) -> None:
    subscription.fault = ("role definition list", "interrupt")
    with pytest.raises(KeyboardInterrupt):
        bootstrap_provisioner(SUB, TENANT)
    assert subscription.killed
    assert not subscription.writes


@pytest.mark.parametrize(
    "operation",
    ["provider register", "role definition create", "role definition update"],
)
def test_lost_write_reply_stops_until_rerun_reads_the_change(
    subscription: Subscription,
    operation: str,
) -> None:
    if operation == "provider register":
        subscription.states["Microsoft.Network"] = "NotRegistered"
    if operation == "role definition update":
        subscription.role = current_role()
        subscription.role["permissions"][0]["actions"].pop()
    subscription.fault = (operation, "lost")
    with pytest.raises(click.ClickException, match=r"\baz\b") as caught:
        bootstrap_provisioner(SUB, TENANT)
    assert PRIVATE not in str(caught.value)
    assert [op for op, _ in subscription.writes] == [operation]
    assert subscription.killed
    subscription.fault = None
    subscription.calls.clear()
    bootstrap_provisioner(SUB, TENANT)
    assert ("role definition list", SUB) in subscription.calls
    assert [op for op, _ in subscription.writes].count(operation) == 1


def test_registration_wait_is_bounded_and_never_grants_early(
    subscription: Subscription, world: World
) -> None:
    subscription.states["Microsoft.Compute"] = "Registering"
    subscription.stalled = True
    with pytest.raises(
        click.ClickException, match=r"(?i)az.*provider|register|registration"
    ):
        bootstrap_provisioner(SUB, TENANT)
    assert world.waited <= 600
    assert not subscription.writes


def test_terraform_provider_pins_the_login_and_never_registers_implicitly() -> None:
    plan = azure_plan(subscription_id=SUB, tenant_id=TENANT)
    (provider,) = [
        block
        for kind, labels, block in plan.body.blocks
        if kind == "provider" and labels == ("azurerm",)
    ]
    assert evaluate(provider.attributes["subscription_id"], plan.scope) == SUB
    assert evaluate(provider.attributes["tenant_id"], plan.scope) == TENANT
    assert (
        evaluate(provider.attributes["resource_provider_registrations"], plan.scope)
        == "none"
    )


@pytest.mark.parametrize(
    "operation",
    ["provider register", "role definition create", "role definition update"],
)
def test_denied_writes_stop_without_retries_or_leaking_the_reply(
    subscription: Subscription, operation: str, capsys: pytest.CaptureFixture[str]
) -> None:
    if operation == "provider register":
        subscription.states["Microsoft.Network"] = "NotRegistered"
    if operation == "role definition update":
        subscription.role = current_role()
        subscription.role["permissions"][0]["actions"].pop()
    subscription.fault = (operation, "denied")
    with pytest.raises(click.ClickException, match=r"\baz\b") as caught:
        bootstrap_provisioner(SUB, TENANT)
    assert operation.split()[-1] in str(caught.value).lower()
    assert PRIVATE not in str(caught.value) + "".join(capsys.readouterr())
    assert subscription.calls.count((operation, SUB)) == 1
    assert not subscription.writes


def test_bootstrap_does_not_write_a_local_profile(subscription: Subscription) -> None:
    home = subscription.programs.parent
    before = set(home.rglob("*"))
    bootstrap_provisioner(SUB, TENANT)
    assert set(home.rglob("*")) == before


def test_service_principal_login(subscription: Subscription) -> None:
    principal = {
        "name": "44444444-4444-4444-8444-444444444444",
        "type": "servicePrincipal",
    }
    subscription.active["user"] = subscription.selected["user"] = principal
    require_az_login(TENANT, SUB)
    assert not subscription.writes


def test_bootstrap_registers_unregistered_provider(subscription: Subscription) -> None:
    subscription.states["Microsoft.Compute"] = "Unregistered"
    bootstrap_provisioner(SUB, TENANT)
    assert subscription.writes[0] == ("provider register", "Microsoft.Compute")


def test_bootstrap_names_unregistering_provider(subscription: Subscription) -> None:
    subscription.states["Microsoft.Compute"] = "Unregistering"
    with pytest.raises(
        click.ClickException, match=r"Microsoft\.Compute.*[Uu]nregistering"
    ):
        bootstrap_provisioner(SUB, TENANT)
    assert not subscription.writes


def test_register_accepts_whitespace_reply(subscription: Subscription) -> None:
    subscription.fault = ("provider register", "whitespace")
    assert run_az("provider register", SUB, "--namespace", "Microsoft.Compute") is None


def test_the_role_leaves_out_calls_the_provider_can_do_without(
    subscription: Subscription,
) -> None:
    bootstrap_provisioner(SUB, TENANT)
    [(operation, document)] = subscription.writes
    assert operation == "role definition create"
    check_role(document)
    assert EXPECTED_DENIED.isdisjoint(document["actions"])
    assert document["notactions"] == []


def test_module_storage_stays_on_management_plane_without_account_keys() -> None:
    plan = azure_plan(
        subscription_id=SUB,
        tenant_id=TENANT,
        provision_shared_filesystem=True,
    )
    (provider,) = [
        block
        for kind, labels, block in plan.body.blocks
        if kind == "provider" and labels == ("azurerm",)
    ]
    (features,) = [block for kind, _, block in provider.blocks if kind == "features"]
    (storage,) = [block for kind, _, block in features.blocks if kind == "storage"]
    assert evaluate(storage.attributes["data_plane_available"], plan.scope) is False

    for kind in ("azurerm_storage_container", "azurerm_storage_share"):
        resources = plan.resources(kind)
        assert resources
        for resource in resources.values():
            assert "storage_account_id" in resource.body.attributes
            assert "storage_account_name" not in resource.body.attributes

    text = azure_tf_text()
    for attribute in (
        "primary_access_key",
        "secondary_access_key",
        "primary_connection_string",
        "secondary_connection_string",
        "primary_blob_connection_string",
        "secondary_blob_connection_string",
    ):
        assert attribute not in text
