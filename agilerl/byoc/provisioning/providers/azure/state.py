# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""Private Azure Blob storage for Terraform state."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import click

from agilerl.byoc.provisioning.providers.azure.az import (
    GrantPending,
    az_list,
    ensure_caller_role,
    run_az,
)
from agilerl.byoc.provisioning.providers.azure.resources import (
    arm_matches,
    check_resource,
    cluster_tags,
    group_id,
    named,
    owned_group,
)
from agilerl.byoc.provisioning.spec import ClusterSpec


def storage_account_id(spec: ClusterSpec, group: str, account: str) -> str:
    """The account in the specified cluster resource group."""
    return (
        f"{group_id(spec, group)}/providers/Microsoft.Storage/storageAccounts/{account}"
    )


def data_bucket_exists(spec: ClusterSpec) -> bool:
    """Look for the data container using management access only."""
    azure = spec.azure_cloud()
    group = spec.arena.storage.bucket
    account = azure.storage_account
    rows = az_list("storage account list", azure.subscription_id)
    found = named(rows, account, "storage account list")
    if found is None:
        return False
    if not arm_matches(
        found.get("id"), storage_account_id(spec, group, account)
    ) or not arm_matches(found.get("resourceGroup"), group):
        msg = "az storage account list returned a data account outside the cluster."
        raise click.ClickException(msg)
    containers = az_list(
        "storage container-rm list",
        azure.subscription_id,
        "--resource-group",
        group,
        "--storage-account",
        account,
    )
    return named(containers, group, "storage container-rm list") is not None


@dataclass(frozen=True)
class StateStorage:
    """The dedicated group, account and container for one cluster."""

    spec: ClusterSpec

    @property
    def group(self) -> str:
        """The state group and its sole container have the same name."""
        return self.spec.terraform_state.bucket

    @property
    def account(self) -> str:
        return f"arena{self.spec.name[-8:]}tf"

    @property
    def subscription(self) -> str:
        return self.spec.azure_cloud().subscription_id

    @property
    def account_id(self) -> str:
        return storage_account_id(self.spec, self.group, self.account)

    @property
    def container_id(self) -> str:
        return f"{self.account_id}/blobServices/default/containers/{self.group}"

    @property
    def key(self) -> str:
        return self.spec.terraform_state.object_key(self.spec.name)

    def write_backend(self, work_dir: Path) -> None:
        """Use the selected CLI identity for Blob access and locking."""
        settings = {
            "use_azuread_auth": True,
            "use_cli": True,
            "tenant_id": self.spec.azure_cloud().tenant_id,
            "subscription_id": self.subscription,
            "resource_group_name": self.group,
            "storage_account_name": self.account,
            "container_name": self.group,
            "key": self.key,
        }
        lines = ["terraform {", '  backend "azurerm" {']
        lines.extend(f"    {k} = {json.dumps(v)}" for k, v in settings.items())
        lines.extend(["  }", "}", ""])
        (work_dir / "backend.tf").write_text("\n".join(lines), encoding="utf-8")

    def _account_exists(self, create: bool) -> bool:
        rows = az_list("storage account list", self.subscription)
        account = named(rows, self.account, "storage account list")
        region = self.spec.azure_cloud().region
        tags = cluster_tags(self.spec)
        if account is None:
            if not create:
                return False
            available = run_az(
                "storage account check-name", self.subscription, "--name", self.account
            )
            if (
                not isinstance(available, dict)
                or available.get("nameAvailable") is not True
            ):
                msg = f"Azure storage account name {self.account} is unavailable."
                raise click.ClickException(msg)
            account = run_az(
                "storage account create",
                self.subscription,
                "--resource-group",
                self.group,
                "--name",
                self.account,
                "--location",
                region,
                "--kind",
                "StorageV2",
                "--sku",
                "Standard_LRS",
                "--min-tls-version",
                "TLS1_2",
                "--allow-shared-key-access",
                "false",
                "--allow-blob-public-access",
                "false",
                "--tags",
                *[f"{k}={v}" for k, v in tags.items()],
            )
        check_resource(account, self.account_id, region, tags)
        if (
            not isinstance(account, dict)
            or not arm_matches(account.get("resourceGroup"), self.group)
            or account.get("kind") != "StorageV2"
            or not isinstance(account.get("sku"), dict)
            or account["sku"].get("name") != "Standard_LRS"
            or account.get("minimumTlsVersion") not in ("TLS1_2", "TLS1_3")
            or account.get("allowSharedKeyAccess") is not False
            or account.get("allowBlobPublicAccess") is not False
        ):
            msg = f"Azure storage account {self.account} has unexpected settings."
            raise click.ClickException(msg)
        return True

    def _container_exists(self, create: bool) -> bool:
        args = ("--resource-group", self.group, "--storage-account", self.account)
        rows = az_list("storage container-rm list", self.subscription, *args)
        container = named(rows, self.group, "storage container-rm list")
        if any(row is not container for row in rows):
            msg = f"Unexpected containers in the state account {self.account}."
            raise click.ClickException(msg)
        if container is None:
            if not create:
                return False
            run_az(
                "storage container-rm create",
                self.subscription,
                *args,
                "--name",
                self.group,
            )
            # Create can return null for publicAccess. Verify the stored setting.
            if not self._container_exists(False):
                msg = f"Azure did not create the state container {self.group}."
                raise click.ClickException(msg)
            return True
        if (
            not isinstance(container, dict)
            or not arm_matches(container.get("id"), self.container_id)
            or container.get("name") != self.group
            or container.get("publicAccess") != "None"
        ):
            msg = f"Cannot verify the private state container {self.group}."
            raise click.ClickException(msg)
        return True

    def _blob_args(self) -> tuple[str, ...]:
        return (
            "--account-name",
            self.account,
            "--container-name",
            self.group,
            "--auth-mode",
            "login",
        )

    def _blob_exists(self, timeout: float = 60) -> bool:
        result = run_az(
            "storage blob exists",
            self.subscription,
            *self._blob_args(),
            "--name",
            self.key,
            timeout=timeout,
        )
        if not isinstance(result, dict) or not isinstance(result.get("exists"), bool):
            msg = "az storage blob exists returned an invalid result."
            raise click.ClickException(msg)
        return result["exists"]

    def _container_ready(self, create: bool) -> bool:
        return (
            owned_group(self.spec, self.group, create=create)
            and self._account_exists(create)
            and self._container_exists(create)
        )

    def remote_state_available(self) -> bool:
        """Only the exact cluster state blob counts."""
        return self._container_ready(False) and self._blob_exists()

    def _can_read_blob(self, timeout: float) -> bool:
        try:
            self._blob_exists(timeout)
        except GrantPending:
            return False
        return True

    def ensure_terraform_state(self, create: bool) -> None:
        """Grant each installer access to the state container on create only."""
        if not self._container_ready(create):
            msg = f"Azure state container {self.group} is missing."
            raise click.ClickException(msg)
        if not create:
            return
        ensure_caller_role(
            self.spec.azure_cloud(), self.container_id, "Storage Blob Data Contributor"
        )
        deadline = time.monotonic() + 300
        while (remaining := deadline - time.monotonic()) > 0:
            if self._can_read_blob(min(60, remaining)):
                return
            time.sleep(max(0, min(5, deadline - time.monotonic())))
        msg = "az storage blob access is still unavailable. Wait for role propagation and rerun create."
        raise click.ClickException(msg)

    def delete(self, state_missing: bool) -> bool:
        """Delete the owned state group only when it contains nothing unrelated."""
        if data_bucket_exists(self.spec):
            if state_missing:
                return False
            msg = "The data container still exists. Keeping the Terraform state."
            raise click.ClickException(msg)
        if not owned_group(self.spec, self.group):
            return True
        account = self._account_exists(False)
        resources = az_list(
            "resource list", self.subscription, "--resource-group", self.group
        )
        if len(resources) != int(account) or any(
            not arm_matches(item.get("id"), self.account_id) for item in resources
        ):
            msg = f"Unexpected resources in state group {self.group}."
            raise click.ClickException(msg)
        if account and self._container_exists(False):
            blobs = az_list(
                "storage blob list",
                self.subscription,
                *self._blob_args(),
                "--num-results",
                "*",
            )
            if any(state_missing or blob.get("name") != self.key for blob in blobs):
                msg = f"Unexpected blobs in state container {self.group}."
                raise click.ClickException(msg)
        click.echo(f"Deleting Terraform state resource group {self.group!r}.")
        run_az(
            "group delete",
            self.subscription,
            "--name",
            self.group,
            "--yes",
            timeout=600,
        )
        if owned_group(self.spec, self.group):
            msg = f"az group delete did not remove the state group {self.group}."
            raise click.ClickException(msg)
        return True
