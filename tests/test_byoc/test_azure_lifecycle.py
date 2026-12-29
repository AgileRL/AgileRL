# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""Azure host placement, state, installation and destruction through the provider."""

from __future__ import annotations

import json
import re
import subprocess
from copy import deepcopy
from pathlib import Path

import click
import pytest

from agilerl.byoc.provisioning.module_catalog import (
    ModulePin,
    read_module_pin,
    write_module_pin,
)
from agilerl.byoc.provisioning.providers.azure.provider import AZURE
from agilerl.byoc.provisioning.providers.base import (
    AdoptResources,
    BeforeDestroy,
    CreatedProjectsQuery,
    DestroyDeferred,
    DestroyExclusions,
    EnsureGateway,
    HandOver,
    InstallCni,
)
from agilerl.byoc.provisioning.provisioner import ClusterProvisioner
from agilerl.byoc.provisioning.spec import ClusterSpec
from agilerl.byoc.provisioning.terraform import TerraformRunner

from .azure_cli import PRIVATE, SCOPE, SUB, TENANT
from .azure_world import (
    ACCOUNT_NAME,
    ADMIN,
    AKS,
    APP_ID,
    BLOB_ROLE,
    CLUSTER,
    CONTAINER,
    DATA,
    HOME,
    IP,
    JOBS,
    KEPT,
    KEY,
    NAME,
    NAT,
    OTHER,
    STATE,
    SUBNET,
    USER,
    WEST,
    AzureWorld,
    account,
    group,
    job,
    outputs,
)
from .nebius_world import CLUSTER_ID, World
from .test_module_catalog import catalogue
from .test_provisioned_cluster_spec import AZURE_SPEC


def spec(*regions: str) -> ClusterSpec:
    raw = deepcopy(AZURE_SPEC)
    raw["azure"].update(subscription_id=SUB, tenant_id=TENANT, regions=[HOME, *regions])
    return ClusterSpec.from_dict(raw)


def test_aks_is_the_only_required_resource_and_owns_its_networking(
    subscription: AzureWorld, tmp_path: Path
) -> None:
    assert (AZURE.name, AZURE.display_name, AZURE.terraform_module) == (
        "azure",
        "Azure",
        "azure",
    )
    assert AZURE.provisioned_addresses == (CLUSTER,)
    assert AZURE.cluster_address == CLUSTER
    assert AZURE.edge_module_version == "1.0.0"
    assert AZURE.minimum_module_version == "1.3.0"
    assert AZURE.expected_deletions == frozenset()
    args = (spec(), tmp_path, TerraformRunner())
    assert AZURE.created_projects(CreatedProjectsQuery(spec())) == (False, False)
    assert AZURE.ensure_gateway(EnsureGateway(spec(), tmp_path, {})) is None
    assert AZURE.import_ids(AdoptResources(*args)) == {}
    assert AZURE.cni_behind({"mixed": True}) is False
    AZURE.install_cni(InstallCni(*args))
    AZURE.upgrade_cni(spec(), tmp_path, pytest.fail)
    access = HandOver(*args, lambda: True)
    assert AZURE.has_old_access(access) is False
    assert AZURE.hand_over(access) is False
    assert not subscription.tf
    assert not subscription.writes


def test_backend_uses_only_the_scoped_cli_login(tmp_path: Path) -> None:
    AZURE.write_backend(tmp_path, spec())
    text = (tmp_path / "backend.tf").read_text()
    assert 'backend "azurerm"' in text
    expected = {
        "use_azuread_auth": "true",
        "use_cli": "true",
        "tenant_id": TENANT,
        "subscription_id": SUB,
        "resource_group_name": STATE,
        "storage_account_name": ACCOUNT_NAME,
        "container_name": STATE,
        "key": KEY,
    }
    assert dict(re.findall(r'(\w+)\s*=\s*"?([^"\s}]+)', text)) == expected


def prepare(az: AzureWorld, create: bool = False, require: bool = True) -> Path:
    parsed, path = AZURE.prepare(
        spec(),
        TerraformRunner(),
        az.programs.parent / "tf",
        create_state_bucket=create,
        require_state_bucket=require,
    )
    assert parsed == spec()
    assert (
        json.loads((path / "terraform.tfvars.json").read_text())["cluster_name"] == NAME
    )
    return path


@pytest.mark.parametrize(
    "lost",
    [
        "group create",
        "storage account create",
        "storage container-rm create",
        "role assignment create",
    ],
)
def test_create_resumes_after_a_lost_reply_and_grants_each_installer_once(
    subscription: AzureWorld, lost: str
) -> None:
    az = subscription
    del az.groups[STATE]
    az.accounts.clear()
    az.containers.clear()
    az.blobs.clear()
    az.fault = (lost, "lost")
    with pytest.raises(click.ClickException, match=lost):
        prepare(az, create=True)
    assert az.killed
    assert az.writes[-1][0] == lost
    az.fault = None
    prepare(az, create=True)
    prepare(az, create=True)
    az.user = OTHER
    prepare(az, create=True)
    assert az.groups[STATE] == group(STATE)
    assert az.accounts == [account()]
    assert az.containers == [{"id": CONTAINER, "name": STATE, "publicAccess": "None"}]
    assert az.grants == [(u, BLOB_ROLE, CONTAINER) for u in (USER, OTHER)]
    assert [op for op, _ in az.writes] == [
        "group create",
        "storage account create",
        "storage container-rm create",
        "role assignment create",
        "role assignment create",
    ]


@pytest.mark.parametrize(
    ("part", "key", "value"),
    [
        ("group", "id", "/other"),
        ("group", "location", WEST),
        ("group", "tags", {}),
        ("account", "id", "/other"),
        ("account", "resourceGroup", "foreign"),
        ("account", "location", WEST),
        ("account", "tags", {"managed-by": "arena", "arena-cluster": "other"}),
        ("account", "allowSharedKeyAccess", True),
        ("account", "allowBlobPublicAccess", True),
        ("account", "kind", "Storage"),
        ("account", "minimumTlsVersion", "TLS1_0"),
        ("account", "sku", {"name": "Standard_GRS"}),
        ("container", "publicAccess", "Blob"),
        ("container", "publicAccess", None),
        ("container", "id", "/other"),
    ],
)
def test_refuse_to_adopt_a_collision(
    subscription: AzureWorld, part: str, key: str, value: object
) -> None:
    az = subscription
    {
        "group": az.groups[STATE],
        "account": az.accounts[0],
        "container": az.containers[0],
    }[part][key] = value
    with pytest.raises(click.ClickException, match=r"."):
        prepare(az, create=True)
    assert not az.writes


def test_missing_container_is_never_created_by_a_read(
    subscription: AzureWorld, tmp_path: Path
) -> None:
    subscription.containers.clear()
    with pytest.raises(click.ClickException, match=r"."):
        prepare(subscription)
    assert AZURE.open_state(spec(), TerraformRunner(), tmp_path) is None
    assert not subscription.tf
    assert not subscription.writes
    subscription.calls.clear()
    prepare(subscription, require=False)
    assert not any(
        op.startswith(("storage ", "group ")) for op, _ in subscription.calls
    )


def test_open_state_needs_the_exact_blob_and_never_grants_access(
    subscription: AzureWorld, tmp_path: Path
) -> None:
    subscription.blobs = ["other/" + KEY]
    assert AZURE.remote_state_available(spec()) is False
    assert AZURE.open_state(spec(), TerraformRunner(), tmp_path) is None
    assert not subscription.tf
    subscription.blobs.append(KEY)
    assert AZURE.open_state(spec(), TerraformRunner(), tmp_path) == tmp_path
    assert [args[0] for args in subscription.tf] == ["init"]
    assert (tmp_path / "backend.tf").exists()
    assert not subscription.writes


@pytest.mark.parametrize("fault", ["denied", "malformed", "empty", "timeout"])
@pytest.mark.parametrize("read", ["storage blob", "resource list"])
def test_unknown_is_never_absent(
    subscription: AzureWorld, fault: str, read: str
) -> None:
    subscription.fault = (read, fault)
    check = (
        AZURE.remote_state_available
        if read == "storage blob"
        else AZURE.refuse_while_job_vms
    )
    with pytest.raises(click.ClickException, match=r"az .*" + read.split()[1]) as error:
        check(spec())
    assert PRIVATE not in str(error.value)
    assert not subscription.writes


@pytest.mark.parametrize("delay", [2, 10000])
def test_wait_only_for_propagation_after_a_grant(
    subscription: AzureWorld, world: World, delay: int
) -> None:
    if delay == 2:
        subscription.grant_error = (
            "You do not have the required permissions needed to perform this operation."
        )
    subscription.ready_after = delay
    if delay == 2:
        prepare(subscription, create=True)
        assert subscription.ready_after == 0
    else:
        with pytest.raises(click.ClickException, match=r"(?i)propagat"):
            prepare(subscription, create=True)
        assert 290 <= world.waited <= 300
    assert subscription.grants == [(USER, BLOB_ROLE, CONTAINER)]


def test_never_force_copy_local_state_to_azure(
    subscription: AzureWorld, tmp_path: Path
) -> None:
    local = tmp_path / "terraform.tfstate"
    saved = '{"resources":[{"mode":"managed"}]}'
    local.write_text(saved)
    with pytest.raises(click.ClickException, match=r"(?i)local"):
        AZURE.open_state(spec(), TerraformRunner(), tmp_path)
    assert local.read_text() == saved
    assert not subscription.tf
    assert not subscription.writes


@pytest.mark.parametrize(
    "key",
    [
        "cluster_name",
        "resource_group",
        "region",
        "subscription_id",
        "context",
        "storage_bucket",
        "storage_account",
        "cluster_id",
    ],
)
def test_wrong_cluster_never_gets_credentials(
    subscription: AzureWorld, tmp_path: Path, key: str
) -> None:
    values = outputs()
    values[key] += "-other"
    with pytest.raises(click.ClickException, match=r"."):
        AZURE.cluster_outputs(values, tmp_path, subprocess.run, spec=spec(WEST))
    assert not subscription.config


def test_missing_outputs_name_all_missing_fields_in_order(
    subscription: AzureWorld, tmp_path: Path
) -> None:
    with pytest.raises(
        click.ClickException,
        match=r"cluster_name.*context.*job_network.*region.*resource_group.*storage_bucket.*subscription_id",
    ):
        AZURE.cluster_outputs(
            {"cluster_name": "", "context": " "}, tmp_path, subprocess.run, spec=spec()
        )
    assert not subscription.config


def test_outputs_need_a_spec(subscription: AzureWorld, tmp_path: Path) -> None:
    with pytest.raises(click.ClickException, match=r"(?i)spec"):
        AZURE.cluster_outputs(outputs(), tmp_path, subprocess.run)
    assert not subscription.config


@pytest.mark.parametrize(
    ("path", "bad"),
    [
        ("extra", 1),
        ("resourceGroup", "elsewhere"),
        ("provisionerClientId", " "),
        ("operatorClientId", None),
        ("subnetId", SUBNET.replace(SUB, OTHER)),
        ("networkSecurityGroupId", IP.replace(SUB, OTHER)),
        ("jobIdentityId", AKS.replace(SUB, OTHER)),
        ("vnetCidr", 1),
        ("regions", {}),
        ("regions", None),
        ("regions.eastus2", {}),
        ("regions.extra", {}),
        ("regions.westus2.extra", False),
        ("regions.westus2.subnetId", SUBNET.replace(SUB, OTHER)),
        ("regions.westus2.networkSecurityGroupId", ""),
        ("regions.westus2.vnetCidr", " "),
        ("regions.westus2.egress", {}),
        ("regions.westus2.egress.resourceGroup", "wrong"),
        ("regions.westus2.egress.extra", 1),
    ],
)
def test_bad_network_stops_before_aks(
    subscription: AzureWorld, tmp_path: Path, path: str, bad: object
) -> None:
    values = outputs()
    target = values["job_network"]
    *parts, key = path.split(".")
    for part in parts:
        target = target[part]
    if bad is None:
        del target[key]
    else:
        target[key] = bad
    with pytest.raises(click.ClickException, match=r"."):
        AZURE.cluster_outputs(values, tmp_path, subprocess.run, spec=spec(WEST))
    assert not subscription.config


@pytest.mark.parametrize("west", [False, True])
def test_exec_login_and_idempotent_scoped_admin_grants(
    subscription: AzureWorld, tmp_path: Path, west: bool
) -> None:
    values = outputs(west)
    parsed = spec(WEST) if west else spec()
    if not west:
        del values["job_network"]["regions"]
        for field in (
            "cluster_id",
            "storage_account",
            "filesystem_id",
            "storage_class_name",
        ):
            del values[field]
    else:
        values["storage_class_name"] = "arena-shared"
    old = tmp_path / "kubeconfig"
    old.write_text("old")
    backup = tmp_path / "link"
    backup.hardlink_to(old)
    original = deepcopy(values)
    result = AZURE.cluster_outputs(values, tmp_path, subprocess.run, spec=parsed)
    assert result.kubeconfig_path == old
    assert old.read_text() == "converted"
    assert old.stat().st_mode & 0o777 == 0o600
    assert backup.read_text() == "old"
    assert result.context == result.cluster_name == NAME
    assert result.storage_bucket == DATA
    assert result.storage_class_name == original.get("storage_class_name")
    assert result.storage_access_key_id is result.storage_secret_access_key is None
    assert result.worker_node_group_ids == {}
    assert result.job_network == original["job_network"]
    assert not subscription.writes
    subscription.grants.append((USER, ADMIN, AKS))
    for user in (USER, OTHER, OTHER):
        subscription.user = user
        assert AZURE.post_apply(parsed, result) is result
        AZURE.finish_create(parsed, result)
    assert subscription.grants == [(USER, ADMIN, AKS), (OTHER, ADMIN, AKS)]
    assert [op for op, _ in subscription.writes] == ["role assignment create"]


@pytest.mark.parametrize("op", ["aks get-credentials", "kubelogin"])
def test_failed_login_preserves_old_kubeconfig(
    subscription: AzureWorld, tmp_path: Path, op: str
) -> None:
    old = tmp_path / "kubeconfig"
    old.write_text("old")
    subscription.fault = (op, "denied")
    with pytest.raises(click.ClickException, match=op) as error:
        AZURE.cluster_outputs(outputs(), tmp_path, subprocess.run, spec=spec(WEST))
    assert old.read_text() == "old"
    assert PRIVATE not in str(error.value)
    assert subscription.config is None or not subscription.config.exists()


@pytest.mark.parametrize(
    "kind",
    [
        "Compute/virtualMachines",
        "Compute/capacityReservationGroups",
        "Compute/capacityReservationGroups/capacityReservations",
        "Compute/disks",
        "Network/networkInterfaces",
        "Compute/availabilitySets",
        "Network/applicationSecurityGroups",
    ],
)
def test_jobs_in_any_region_block_both_checks(
    subscription: AzureWorld, tmp_path: Path, kind: str
) -> None:
    rows = (
        subscription.reservations
        if kind.endswith("Groups") and kind.startswith("Compute")
        else subscription.jobs
    )
    rows.extend(
        [
            job("Microsoft." + kind, "zulu", "uksouth"),
            job("Microsoft." + kind, "alpha", HOME),
        ]
    )
    for check in (
        lambda: AZURE.refuse_while_job_vms(spec()),
        lambda: AZURE.before_destroy(
            BeforeDestroy(spec(), tmp_path, TerraformRunner())
        ),
    ):
        with pytest.raises(
            click.ClickException, match=r"the subscription: alpha, zulu"
        ):
            check()
    assert not subscription.writes


def cleanup(tmp_path: Path) -> None:
    AZURE.before_destroy(BeforeDestroy(spec(WEST), tmp_path, TerraformRunner()))


@pytest.mark.parametrize(
    "fault",
    [
        "group",
        "unknown",
        "name",
        "home",
        "owner",
        "manager",
        "ip-owner",
        "location",
        "scope",
        "subnet",
        "missing",
        "attachment",
        "foreign-nat",
        "ip",
        "bound",
        "other-ip",
    ],
)
def test_no_writes_until_both_ends_of_egress_are_owned(
    subscription: AzureWorld, tmp_path: Path, fault: str
) -> None:
    az = subscription
    az.pair()
    nat, ip = az.jobs
    if fault == "group":
        az.groups[JOBS]["tags"] = {}
    elif fault == "unknown":
        az.jobs.append(job("Microsoft.Storage/storageAccounts"))
    elif fault == "name":
        nat["name"] = "unrelated"
    elif fault == "home":
        nat.update(location=HOME, name=nat["name"].replace(WEST, HOME))
    elif fault == "owner":
        nat["tags"]["ARENA:provisioner"] = "byoc-12345"
    elif fault == "manager":
        del nat["tags"]["Arena:Managed-By"]
    elif fault == "ip-owner":
        ip["tags"] = {}
    elif fault == "location":
        ip["location"] = "uksouth"
    elif fault == "scope":
        ip["id"] = IP.replace(SUB, OTHER)
    elif fault == "subnet":
        az.subnet_id = SUBNET.replace(SUB, OTHER)
    elif fault == "missing":
        az.subnet_id = None
    elif fault == "attachment":
        nat["subnets"].append({"id": SUBNET + "-other"})
    elif fault == "foreign-nat":
        az.subnet["natGateway"] = {"id": NAT + "-other"}
    elif fault == "ip":
        nat["publicIpAddresses"] = [{"id": IP + "-other"}]
    elif fault == "bound":
        ip["ipConfiguration"] = {"id": "other"}
    else:
        ip["natGateway"] = {"id": NAT + "-other"}
    with pytest.raises(click.ClickException, match=r"."):
        cleanup(tmp_path)
    assert not az.writes


DETACH = "network vnet subnet update"
DELETE_NAT = "network nat gateway delete"
DELETE_IP = "network public-ip delete"


@pytest.mark.parametrize("lost", [DETACH, DELETE_NAT, DELETE_IP])
def test_partial_egress_removal_resumes_in_order(
    subscription: AzureWorld, tmp_path: Path, lost: str
) -> None:
    az = subscription
    az.pair()
    az.fault = (lost, "lost")
    with pytest.raises(click.ClickException, match=lost):
        cleanup(tmp_path)
    assert az.writes[-1][0] == lost
    assert az.killed
    az.fault = None
    cleanup(tmp_path)
    assert [op for op, _ in az.writes] == [DETACH, DELETE_NAT, DELETE_IP]
    assert not az.jobs
    assert az.subnet["natGateway"] is None


def test_unconfirmed_detach_never_deletes_the_pair(
    subscription: AzureWorld, tmp_path: Path
) -> None:
    subscription.pair()
    subscription.stuck = True
    with pytest.raises(click.ClickException, match=r"."):
        cleanup(tmp_path)
    assert [op for op, _ in subscription.writes] == [DETACH]


def test_keep_only_blob_storage_and_operator_access_by_default(
    subscription: AzureWorld, tmp_path: Path
) -> None:
    assert AZURE.destroy_exclusions(DestroyExclusions(spec(), False)) == KEPT
    assert AZURE.destroy_exclusions(DestroyExclusions(spec(), True)) == ()
    subscription.addresses = list(KEPT)
    AZURE.destroy_deferred(DestroyDeferred(spec(), tmp_path, TerraformRunner(), False))
    AZURE.finish_destroy(spec(), False, False, False, tmp_path)
    assert not subscription.writes


@pytest.mark.parametrize(
    "address", [CLUSTER, KEPT[-1], "module.child.azurerm_storage_account.extra"]
)
def test_managed_state_blocks_final_deletion(
    subscription: AzureWorld, tmp_path: Path, address: str
) -> None:
    subscription.addresses = [address]
    with pytest.raises(click.ClickException, match=r"."):
        AZURE.destroy_deferred(
            DestroyDeferred(spec(), tmp_path, TerraformRunner(), True)
        )
    assert not subscription.writes


@pytest.mark.parametrize(
    "fault", ["data", "group", "account", "resource", "container", "blob", "denied"]
)
def test_never_delete_unverified_state_storage(
    subscription: AzureWorld, tmp_path: Path, fault: str
) -> None:
    az = subscription
    az.data = fault == "data"
    if fault == "group":
        az.groups[STATE]["tags"] = {}
    if fault == "account":
        az.accounts[0]["tags"] = {}
    if fault == "resource":
        az.extra.append(job())
    if fault == "container":
        az.containers.append({"name": "unrelated"})
    if fault == "blob":
        az.blobs.append("another.tfstate")
    if fault == "denied":
        az.fault = ("storage container-rm list", "denied")
    with pytest.raises(click.ClickException, match=r"."):
        AZURE.finish_destroy(spec(), False, False, True, tmp_path)
    assert not az.writes


def test_lost_final_delete_reply_is_safe_to_rerun(
    subscription: AzureWorld, tmp_path: Path
) -> None:
    subscription.data = False
    subscription.fault = ("group delete", "lost")
    with pytest.raises(click.ClickException, match=r"group delete"):
        AZURE.finish_destroy(spec(), False, False, True, tmp_path)
    subscription.fault = None
    AZURE.finish_destroy(spec(), False, False, True, tmp_path)
    assert STATE not in subscription.groups
    assert [op for op, _ in subscription.writes] == ["group delete"]


def test_ip_rebound_after_nat_delete_is_left_alone(
    subscription: AzureWorld, tmp_path: Path
) -> None:
    subscription.pair()
    subscription.rebind_ip = True
    with pytest.raises(click.ClickException, match=r"."):
        cleanup(tmp_path)
    assert [op for op, _ in subscription.writes] == [DETACH, DELETE_NAT]
    assert subscription.jobs[0]["id"] == IP


def test_unattached_nat_without_an_ip_can_be_removed(
    subscription: AzureWorld, tmp_path: Path
) -> None:
    subscription.pair()
    subscription.jobs.pop()
    subscription.jobs[0].update(subnets=[], publicIpAddresses=[])
    subscription.subnet["natGateway"] = None
    cleanup(tmp_path)
    assert [op for op, _ in subscription.writes] == [DELETE_NAT]


def test_no_state_storage_work_when_only_local_state_exists(
    subscription: AzureWorld,
) -> None:
    subscription.groups.pop(STATE)
    subscription.accounts.clear()
    prepare(subscription, create=True, require=False)
    assert not subscription.writes


def test_missing_state_blob_never_hides_an_existing_data_container(
    subscription: AzureWorld,
) -> None:
    subscription.blobs.clear()
    assert AZURE.data_bucket_exists(spec()) is True
    subscription.data = False
    assert AZURE.data_bucket_exists(spec()) is False
    assert not subscription.writes


@pytest.mark.parametrize(
    "name",
    [APP_ID, "systemAssignedIdentity", "userAssignedIdentity", "person@example.org"],
)
def test_installer_gets_scoped_blob_and_aks_grants_once_without_graph(
    subscription: AzureWorld, tmp_path: Path, name: str
) -> None:
    principal = {"name": name, "type": "user" if "@" in name else "servicePrincipal"}
    subscription.active["user"] = subscription.selected["user"] = principal
    subscription.user = OTHER
    for _ in range(2):
        prepare(subscription, create=True)
        result = AZURE.cluster_outputs(
            outputs(False), tmp_path, subprocess.run, spec=spec()
        )
        AZURE.post_apply(spec(), result)
    assert subscription.grants == [(OTHER, BLOB_ROLE, CONTAINER), (OTHER, ADMIN, AKS)]


def test_missing_service_principal_object_id_stops_grants(
    subscription: AzureWorld,
) -> None:
    principal = {"name": APP_ID, "type": "servicePrincipal"}
    subscription.active["user"] = subscription.selected["user"] = principal
    subscription.fault = ("account get-access-token", "empty")
    with pytest.raises(click.ClickException, match="object ID"):
        prepare(subscription, create=True)
    assert not subscription.writes


@pytest.mark.parametrize(
    "claims",
    [
        {"oid": OTHER, "tid": SUB},
        {"tid": TENANT},
        {"oid": OTHER},
        {"oid": PRIVATE, "tid": TENANT},
        {"oid": 4, "tid": TENANT},
    ],
)
def test_bad_installer_claims_never_grant_or_disclose(
    subscription: AzureWorld,
    claims: dict[str, object],
    capsys: pytest.CaptureFixture[str],
) -> None:
    subscription.claims = claims
    with pytest.raises(click.ClickException) as error:
        prepare(subscription, create=True)
    assert PRIVATE not in str(error.value)
    assert PRIVATE not in str(capsys.readouterr())
    assert not subscription.writes


@pytest.mark.parametrize(
    "scope", [NAME, JOBS, DATA, "foreign", "subscription", "other-subscription"]
)
def test_local_role_definition_requires_cluster_scope(
    subscription: AzureWorld, scope: str
) -> None:
    def resource(kind: str, name: str, path: str) -> dict[str, object]:
        return {
            "mode": "managed",
            "type": kind,
            "name": name,
            "instances": [{"attributes": {"id": path}}],
        }

    role = f"{SCOPE}/providers/Microsoft.Authorization/roleDefinitions/{USER}|"
    group = f"{SCOPE}/resourceGroups/"
    candidate = role + group + scope
    if scope == "subscription":
        candidate = role + SCOPE
    if scope == "other-subscription":
        candidate = role.replace(SUB, OTHER) + group + NAME
    resources = [
        resource("azurerm_kubernetes_cluster", "arena", AKS),
        resource("azurerm_role_definition", "provisioner_read", role + SCOPE),
        resource("azurerm_role_definition", "provisioner_jobs", role + group + JOBS),
        resource("azurerm_role_definition", "job_subnet", candidate),
    ]
    local = subscription.programs.parent / "tf" / "terraform.tfstate"
    local.parent.mkdir(exist_ok=True)
    local.write_text(json.dumps({"resources": resources}))
    if scope in (NAME, JOBS, DATA):
        prepare(subscription, require=False)
    else:
        with pytest.raises(click.ClickException, match="Local Terraform"):
            prepare(subscription, require=False)
    assert not subscription.writes


def test_mixed_case_arm_inventory_preserves_ownership(
    subscription: AzureWorld, tmp_path: Path
) -> None:
    az = subscription
    az.pair()
    for row in [*az.groups.values(), *az.accounts, *az.containers, *az.jobs, az.subnet]:
        for key in ("id", "type", "location", "resourceGroup"):
            if key in row:
                row[key] = row[key].upper()
    az.jobs[0]["subnets"][0]["id"] = SUBNET.upper()
    az.jobs[0]["publicIpAddresses"][0]["id"] = IP.upper()
    az.jobs[1]["natGateway"]["id"] = NAT.upper()
    az.subnet["natGateway"] = {"id": NAT.upper()}
    az.subnet_id = SUBNET.upper()
    cleanup(tmp_path)
    assert not az.jobs
    az.data = False
    AZURE.finish_destroy(spec(), False, False, True, tmp_path)
    assert STATE not in az.groups


OLD_AZURE_PIN = ModulePin(
    "arena-cluster-azure", "1.1.2", "sha256:old", "azure.v1", ("main.tf",)
)


def checked_upgrade(directory: Path) -> None:
    state = directory / "terraform"
    state.mkdir()
    (state / "main.tf").write_text("# Pinned Azure module")
    write_module_pin(state, OLD_AZURE_PIN)
    ClusterProvisioner().provision(spec(), state, directory, stop_on_delete=True)


@pytest.mark.parametrize(
    "upgrade", [False, True], ids=["fresh-create", "checked-upgrade"]
)
@pytest.mark.parametrize("zones", [["1"], ["2"], []], ids=["one", "two", "regional"])
def test_existing_system_pool_decides_placement_without_sku_access(
    subscription: AzureWorld, tmp_path: Path, zones: list[str], upgrade: bool
) -> None:
    az = subscription
    assert az.aks
    az.aks["agentPoolProfiles"][1]["availabilityZones"] = zones or None
    az.fault = ("vm list-skus", "denied")
    az.changes = [
        {"address": "terraform_data.system_zone", "change": {"actions": ["create"]}},
        {"address": CLUSTER, "change": {"actions": ["no-op"]}},
    ]
    if upgrade:
        checked_upgrade(tmp_path)
    else:
        ClusterProvisioner().provision(
            spec(), tmp_path / "terraform", tmp_path, create_state_bucket=True
        )
    assert az.inputs.get("system_zone_candidates") == zones
    assert ("vm list-skus", SUB) not in az.calls
    commands = [args[0] for args in az.tf]
    if upgrade:
        assert commands.index("show") < commands.index("apply")
    assert "apply" in commands


def test_omitted_availability_zones_keep_an_owned_system_pool_regional(
    subscription: AzureWorld, tmp_path: Path
) -> None:
    assert subscription.aks
    del subscription.aks["agentPoolProfiles"][1]["availabilityZones"]
    checked_upgrade(tmp_path)
    assert subscription.inputs["system_zone_candidates"] == []
    assert ("vm list-skus", SUB) not in subscription.calls


@pytest.mark.parametrize(
    "problem",
    [
        "owner",
        "id",
        "region",
        "two-pools",
        "no-system",
        "multi-zone",
        "malformed-zones",
    ],
)
def test_uncertain_live_placement_stops_a_checked_upgrade(
    subscription: AzureWorld, tmp_path: Path, problem: str
) -> None:
    az = subscription
    assert az.aks
    pools = az.aks["agentPoolProfiles"]
    if problem == "owner":
        az.aks["tags"]["arena-cluster"] = "another"
    elif problem == "id":
        az.aks["id"] = AKS.replace(SUB, OTHER)
    elif problem == "region":
        az.aks["location"] = WEST
    elif problem == "two-pools":
        pools.append({**pools[1], "name": "extra"})
    elif problem == "no-system":
        pools.pop()
    elif problem == "multi-zone":
        pools[1]["availabilityZones"] = ["1", "2"]
    else:
        pools[1]["availabilityZones"] = "1"
    with pytest.raises(click.ClickException, match=r"."):
        checked_upgrade(tmp_path)
    assert any(op in ("aks show", "aks list") for op, _ in az.calls)
    assert ("vm list-skus", SUB) not in az.calls
    assert not az.writes
    assert not az.tf


def test_checked_upgrade_stops_a_system_pool_rotation_even_on_an_aks_update(
    subscription: AzureWorld, tmp_path: Path
) -> None:
    az = subscription
    az.changes = [
        {
            "address": CLUSTER,
            "type": "azurerm_kubernetes_cluster",
            "change": {
                "actions": ["update"],
                "before": {"default_node_pool": [{"name": "system", "zones": ["1"]}]},
                "after": {"default_node_pool": [{"name": "system", "zones": ["2"]}]},
            },
        }
    ]
    with pytest.raises(
        click.ClickException, match=r"(?i)zone|system|azurerm_kubernetes_cluster"
    ):
        checked_upgrade(tmp_path)
    assert "show" in [cmd[0] for cmd in az.tf]
    assert "apply" not in [cmd[0] for cmd in az.tf]


def test_create_refuses_a_signed_1_2_release_before_writes(
    subscription: AzureWorld, world: World
) -> None:
    world.raw_spec = spec().to_dict()
    subscription.tf_error = "plan"
    result = world.create(
        "--module-version", "1.2.0", *catalogue(world, "1.2.0", "azure")
    )
    assert not subscription.tf, result.output
    assert not subscription.writes
    assert result.exit_code == 1
    assert "1.3.0" in result.output


def test_destroy_keeps_an_old_pin_without_checking_offerings(
    subscription: AzureWorld, world: World
) -> None:
    world.raw_spec = spec().to_dict()
    state = world.root / "out" / "terraform"
    write_module_pin(state, OLD_AZURE_PIN)
    subscription.fault = ("vm list-skus", "denied")
    result = world.arena(
        "destroy", CLUSTER_ID, *catalogue(world, OLD_AZURE_PIN.version, "azure")
    )
    assert result.exit_code == 0, result.output
    assert "destroy" in [cmd[0] for cmd in subscription.tf]
    assert CLUSTER not in subscription.addresses
    saved = read_module_pin(state)
    assert saved is not None
    assert saved.version == OLD_AZURE_PIN.version
    assert ("vm list-skus", SUB) not in subscription.calls


def test_recovery_and_outputs_do_not_need_host_offerings(
    subscription: AzureWorld, tmp_path: Path
) -> None:
    subscription.fault = ("vm list-skus", "denied")
    runner = ClusterProvisioner()
    state = tmp_path / "terraform"
    assert runner.cluster_exists(spec(), state)
    assert runner.write_kubeconfig(spec(), state, tmp_path).read_text() == "converted"
    assert ("vm list-skus", SUB) not in subscription.calls
    assert not subscription.writes
