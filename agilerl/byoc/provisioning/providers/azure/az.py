# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""Azure CLI calls scoped to the cluster's subscription."""

from __future__ import annotations

import base64
import json
import subprocess
from collections.abc import Callable
from typing import Any

import click

from agilerl.byoc.provisioning.providers.azure.spec import AzureSpec, azure_id

AzureRun = Callable[..., subprocess.CompletedProcess[str]]


class ClusterNotFound(click.ClickException):
    """The requested AKS cluster or its resource group is absent."""


class GrantPending(click.ClickException):
    """Azure has not allowed the requested Blob operation."""


def _cluster_not_found(stderr: str) -> bool:
    """Ignore CLI warnings but require an unambiguous AKS error code."""
    errors = [
        line.removeprefix("ERROR:").strip()
        for line in map(str.strip, stderr.splitlines())
        if line.startswith(("ERROR:", "("))
    ]
    return len(errors) == 1 and errors[0].startswith(
        ("(ResourceNotFound)", "(ResourceGroupNotFound)")
    )


def run_az(
    operation: str,
    subscription_id: str | None,
    *args: str,
    timeout: float = 60,
    run: AzureRun = subprocess.run,
) -> object:
    """Run one Azure CLI operation without exposing command arguments or replies."""
    command = ["az", *operation.split(), *args, "--output", "json"]
    if subscription_id is not None:
        command.extend(["--subscription", subscription_id])
    try:
        result = run(
            command, check=True, capture_output=True, timeout=timeout, text=True
        )
        if not result.stdout.strip() and (
            operation.endswith(" delete")
            or operation in ("provider register", "aks get-credentials")
        ):
            return None
        return json.loads(result.stdout)
    except subprocess.TimeoutExpired:
        msg = f"az {operation} timed out."
    except (OSError, subprocess.CalledProcessError) as exc:
        msg = f"az {operation} failed. Check Azure CLI installation and permissions."
        if operation == "aks show" and isinstance(exc, subprocess.CalledProcessError):
            if _cluster_not_found(exc.stderr or ""):
                raise ClusterNotFound(msg) from None
        if (
            operation.startswith("storage blob ")
            and isinstance(exc, subprocess.CalledProcessError)
            and (
                "AuthorizationPermissionMismatch" in (exc.stderr or "")
                or "You do not have the required permissions needed to perform this operation."
                in (exc.stderr or "")
            )
        ):
            raise GrantPending(msg) from None
    except ValueError:
        msg = f"az {operation} returned invalid JSON."
    raise click.ClickException(msg)


def require_az_login(tenant_id: str, subscription_id: str) -> tuple[str, str]:
    """Check both contexts and return the scoped identity type and name."""
    advice = (
        f"Run 'az login --tenant {tenant_id}' and "
        f"'az account set --subscription {subscription_id}'."
    )
    for scope in (None, subscription_id):
        try:
            account = run_az("account show", scope)
        except click.ClickException as exc:
            msg = f"{exc.message} {advice}"
            raise click.ClickException(msg) from exc
        user = account.get("user") if isinstance(account, dict) else None
        if (
            not isinstance(account, dict)
            or account.get("id") != subscription_id
            or account.get("tenantId") != tenant_id
            or account.get("state") != "Enabled"
            or not isinstance(user, dict)
            or not isinstance(user.get("name"), str)
            or not user["name"].strip()
            or user.get("type") not in ("user", "servicePrincipal")
        ):
            msg = f"az account show did not find an enabled subscription for a user or service principal. {advice}"
            raise click.ClickException(msg)
    return user["type"], user["name"]


def az_list(
    operation: str, subscription: str, *args: str, timeout: float = 60
) -> list[dict[str, Any]]:
    """Require a complete list of records before making decisions about absence."""
    rows = run_az(operation, subscription, *args, timeout=timeout)
    if not isinstance(rows, list) or any(
        not isinstance(row, dict) or not row for row in rows
    ):
        msg = f"az {operation} returned an invalid list."
        raise click.ClickException(msg)
    return rows


def _installer_oid(reply: object, tenant: str) -> str | None:
    """Read identity metadata from the local CLI, keeping token data out of errors."""
    token = reply.get("accessToken") if isinstance(reply, dict) else None
    if not isinstance(token, str):
        return None
    try:
        header, payload, signature = token.split(".")
        if not header or not signature:
            return None
        claims = json.loads(
            base64.b64decode(
                payload + "=" * (-len(payload) % 4), altchars=b"-_", validate=True
            )
        )
        if not isinstance(claims, dict):
            return None
        tid, oid = claims.get("tid"), claims.get("oid")
        if isinstance(tid, str) and tid.lower() == tenant and isinstance(oid, str):
            return azure_id(oid.lower())
    except ValueError:
        return None
    return None


def _caller(azure: AzureSpec) -> tuple[str, str]:
    """Identify the signed-in installer without querying Microsoft Graph."""
    subscription = azure.subscription_id
    kind, _ = require_az_login(azure.tenant_id, subscription)
    principal = _installer_oid(
        run_az(
            "account get-access-token",
            subscription,
            "--resource",
            "https://management.azure.com/",
        ),
        azure.tenant_id,
    )
    if principal is None:
        msg = "Cannot verify the Azure caller's object ID in the expected tenant."
        raise click.ClickException(msg)
    return principal, "User" if kind == "user" else "ServicePrincipal"


def ensure_caller_role(azure: AzureSpec, scope: str, role: str) -> None:
    """Grant just the named role to the caller at this exact scope."""
    subscription = azure.subscription_id
    principal, principal_type = _caller(azure)
    rows = az_list(
        "role assignment list",
        subscription,
        "--scope",
        scope,
        "--assignee-object-id",
        principal,
        "--fill-principal-name",
        "false",
        "--role",
        role,
    )
    for row in rows:
        if not all(
            isinstance(row.get(k), str)
            for k in ("principalId", "scope", "roleDefinitionName")
        ):
            msg = "az role assignment list returned an invalid assignment."
            raise click.ClickException(msg)
        if (
            row["principalId"].lower() == principal
            and row["scope"].lower() == scope.lower()
            and row["roleDefinitionName"] == role
        ):
            return
    run_az(
        "role assignment create",
        subscription,
        "--scope",
        scope,
        "--assignee-object-id",
        principal,
        "--assignee-principal-type",
        principal_type,
        "--role",
        role,
    )
