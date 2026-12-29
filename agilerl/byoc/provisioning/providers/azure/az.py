# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""Azure CLI calls scoped to the cluster's subscription."""

from __future__ import annotations

import json
import subprocess

import click


def run_az(
    operation: str,
    subscription_id: str | None,
    *args: str,
    timeout: float = 60,
) -> object:
    """Run one Azure CLI operation without exposing command arguments or replies."""
    command = ["az", *operation.split(), *args, "--output", "json"]
    if subscription_id is not None:
        command.extend(["--subscription", subscription_id])
    try:
        result = subprocess.run(
            command, check=True, capture_output=True, timeout=timeout
        )
        if not result.stdout.strip() and operation == "provider register":
            return None
        return json.loads(result.stdout)
    except subprocess.TimeoutExpired:
        msg = f"az {operation} timed out."
    except (OSError, subprocess.CalledProcessError):
        msg = f"az {operation} failed. Check Azure CLI installation and permissions."
    except ValueError:
        msg = f"az {operation} returned invalid JSON."
    raise click.ClickException(msg)


def require_az_login(tenant_id: str, subscription_id: str) -> None:
    """Require the active Azure login and the scoped account to match the cluster."""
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
