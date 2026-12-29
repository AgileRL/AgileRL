# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""Ensure per-region Nebius IAM, and the provisioner's key, for ephemeral GPU jobs."""

from __future__ import annotations

import base64
import json
import re
import subprocess
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import click
from cryptography.exceptions import UnsupportedAlgorithm
from cryptography.hazmat.primitives.serialization import load_pem_private_key

from agilerl.byoc.provisioning.kubectl import (
    AGENT_NAMESPACE,
    KubectlRun,
    apply_manifests,
    credential_error_detail,
    ensure_namespace,
    kubeconfig_env,
    kubectl,
    require_kubectl,
)
from agilerl.byoc.provisioning.providers.base import (
    ProvisionerNotRunningError,
    run_with_region_progress,
)
from agilerl.byoc.provisioning.providers.nebius.spec import (
    NEBIUS_PROFILE_NAME,
    provisioner_profile,
)
from agilerl.byoc.provisioning.providers.nebius.terraform import (
    NebiusRun,
    _delete_nebius_resource,
    _find_membership_id,
    _find_named_resource,
    _nebius_list_items,
    _resource_id,
    _resource_name,
    _run_nebius,
    _run_nebius_json,
    _section_text,
    delete_nebius_project,
    find_tenant_project_id,
    nebius_project_exists,
)
from agilerl.byoc.provisioning.spec import ClusterSpec

# The Secret the provisioner reads its service account key from, as Arena's
# install values name it.
NEBIUS_CREDENTIALS_SECRET = "arena-byoc-provisioner-nebius"
PROVISIONER_DEPLOYMENT = "arena-byoc-agent-provisioner"
PROVISIONER_CONTAINER = "provisioner"
# The old pod gets 300 seconds to stop before the new one starts.
ROLLOUT_TIMEOUT = "10m"
# Nebius doesn't say how fast a new key or permit takes effect.
ACCESS_CHECK_SECONDS = 120.0
ACCESS_CHECK_PAUSE_SECONDS = 5.0
# The provisioner's first check, as its failure names it.
SIGN_IN = "authenticate"
# How Nebius says it doesn't accept a key: it is deleted, deactivated or brand new,
# or the private key is wrong. InvalidArgument, the code of both, covers other errors.
KEY_REFUSED = re.compile(
    r"\bcode = Unauthenticated\b"
    r"|Public Key not exists|\bJwtKeyNotExists\b"
    r"|Invalid signature|\bIncorrectJwt\b"
)
# The gRPC status the Nebius CLI prints when it fails.
NEBIUS_STATUS_CODE = re.compile(r"\bcode = (\w+)")
TUNNEL_GROUP = "arena-tunnel-agents"
TUNNEL_SERVICE_ACCOUNT = "arena-tunnel-agent"
TUNNEL_ROLE = "applicationtunnel.agent"
# Shared by the hosted clusters of a tenant. A customer cluster has its own.
PROVISIONERS_GROUP = "arena-byoc-provisioners"
PROVISIONER_SERVICE_ACCOUNT = "arena-byoc-provisioner"
PROVISIONER_ROLE = "admin"


def region_project_name(name_prefix: str, region: str) -> str:
    """Return the ephemeral IAM project name for one cluster in one region."""
    return f"{name_prefix}-{region}"


def ensure_ephemeral_regions(
    spec: ClusterSpec, run: NebiusRun = subprocess.run
) -> None:
    """Ensure a ``{name_prefix}-{region}`` project for every region this tenant uses.

    A hosted cluster's provisioner also joins the tenant's shared group. A
    customer cluster's gets its access from :func:`ensure_provisioner_identity`.

    :param spec: Cluster spec. No-op unless ``values.placement`` is ephemeral.
    :param run: Subprocess runner for the Nebius CLI.
    """
    if spec.values.placement != "ephemeral":
        return
    name_prefix = spec.name_prefix()
    # Shared by every cluster in the tenant. Not in Terraform state.
    cloud = spec.nebius_cloud()
    projects = _nebius_list_items(
        ["iam", "v2", "project", "list", "--parent-id", cloud.tenant_id],
        run=run,
    )
    regions: list[str] = []
    default_project_ids: list[str] = []
    for project in projects:
        if not _resource_name(project).startswith("default"):
            continue
        region = _project_region(project)
        if not region or region in regions:
            continue
        regions.append(region)
        default_project_ids.append(_resource_id(project))
    if cloud.region and cloud.region not in regions:
        regions.append(cloud.region)
    if not regions:
        msg = (
            f"Tenant {cloud.tenant_id!r} has no default projects and nebius.region "
            "is unset, so no ephemeral regions can be configured."
        )
        raise click.ClickException(msg)
    click.echo(f"Ensuring ephemeral Nebius projects for {', '.join(regions)}.")
    project_ids = []
    for region in regions:
        project_id = _ensure_region_project(name_prefix, cloud.tenant_id, region, run)
        _ensure_tunnel_agent(project_id, run)
        project_ids.append(project_id)
    if spec.values.customer_job_vms:
        return
    provisioner_id = _provisioner_service_account(spec, default_project_ids, run)
    provisioners_group_id = _ensure_named(
        ["iam", "group"],
        PROVISIONERS_GROUP,
        cloud.tenant_id,
        run,
    )
    _ensure_membership(provisioners_group_id, provisioner_id, run)
    for project_id in project_ids:
        _ensure_permit(provisioners_group_id, PROVISIONER_ROLE, project_id, run)


@dataclass(frozen=True)
class ProvisionerAccess:
    """The provisioner's own service account, and what it must reach in Nebius."""

    account_id: str
    project_id: str
    tenant_id: str
    region_project_ids: list[str]


@dataclass(frozen=True)
class MissingAccess:
    """The first thing the provisioner's running pod can't do in Nebius."""

    what: str
    # Nebius itself refused the pod's key, or says it's another account's.
    key_refused: bool = False


@dataclass(frozen=True)
class InstalledProvisioner:
    """The provisioner in the customer's cluster: its Secret, Deployment and pod."""

    env: dict[str, str]
    run: KubectlRun

    def secret(self) -> dict[str, str] | None:
        """The base64 values of its Nebius Secret, or ``None`` when there is none."""
        result = kubectl(
            [
                "get",
                "secret",
                NEBIUS_CREDENTIALS_SECRET,
                "--namespace",
                AGENT_NAMESPACE,
                "--ignore-not-found",
                "--output",
                "json",
            ],
            self.env,
            self.run,
            check=False,
        )
        if result.returncode != 0:
            reason = credential_error_detail(result.stderr)
            msg = f"Could not read Secret {NEBIUS_CREDENTIALS_SECRET}{reason}."
            raise click.ClickException(msg)
        if not result.stdout.strip():
            return None
        return json.loads(result.stdout).get("data", {})

    def write_secret(self, data: dict[str, str]) -> None:
        """Write *data*, base64 values, to its Nebius Secret."""
        metadata = {"name": NEBIUS_CREDENTIALS_SECRET, "namespace": AGENT_NAMESPACE}
        secret = {
            "apiVersion": "v1",
            "kind": "Secret",
            "metadata": metadata,
            "type": "Opaque",
            "data": data,
        }
        apply_manifests([secret], env=self.env, run=self.run, server_side=True)

    def installed(self) -> bool:
        """Whether the operator has made its Deployment."""
        found = self._kubectl(
            "get",
            "deployment",
            PROVISIONER_DEPLOYMENT,
            "--ignore-not-found",
            "--output",
            "name",
        )
        return bool(found.stdout.strip())

    def restart(self) -> None:
        """Restart it, so it reads the Secret again, and wait for the new pod."""
        self._kubectl("rollout", "restart", f"deployment/{PROVISIONER_DEPLOYMENT}")
        self._wait_to_run("rollout", "status")

    def wait_until_available(self) -> None:
        """Wait for its pod. A rollout that failed earlier doesn't count against it."""
        self._wait_to_run("wait", "--for=condition=Available")

    def _wait_to_run(self, *wait: str) -> None:
        """Wait with this ``kubectl`` command until its Deployment runs."""
        deployment = f"deployment/{PROVISIONER_DEPLOYMENT}"
        try:
            self._kubectl(*wait, deployment, f"--timeout={ROLLOUT_TIMEOUT}")
        except click.ClickException as exc:
            msg = f"Cluster provisioner ({deployment}) is not running. {exc.message}"
            raise ProvisionerNotRunningError(msg) from exc

    def missing_access(self, access: ProvisionerAccess) -> MissingAccess | None:
        """The first thing its running pod can't do in Nebius, or ``None``."""
        tenant = ["--parent-id", access.tenant_id]
        reads = [
            (SIGN_IN, ["iam", "whoami"]),
            ("list tenant projects", ["iam", "v2", "project", "list", *tenant]),
            ("read quotas", ["quotas", "quota-allowance", "list", *tenant]),
            ("read capacity", ["capacity", "resource-advice", "list", *tenant]),
        ]
        reads += [
            (
                f"list VMs for project {project_id}",
                ["compute", "instance", "list", "--parent-id", project_id],
            )
            for project_id in access.region_project_ids
        ]
        for what, read in reads:
            nebius = ["nebius", "--profile", NEBIUS_PROFILE_NAME, *read]
            args = [
                "exec",
                f"deployment/{PROVISIONER_DEPLOYMENT}",
                "--namespace",
                AGENT_NAMESPACE,
                "--container",
                PROVISIONER_CONTAINER,
                "--",
                *nebius,
                "--format",
                "json",
            ]
            result = kubectl(args, self.env, self.run, check=False)
            if result.returncode != 0:
                code = NEBIUS_STATUS_CODE.search(result.stderr)
                reason = (
                    f" ({code[1]})" if code else credential_error_detail(result.stderr)
                )
                return MissingAccess(
                    f"{what}{reason}",
                    key_refused=what == SIGN_IN
                    and KEY_REFUSED.search(result.stderr) is not None,
                )
            if what == SIGN_IN and f'"{access.account_id}"' not in result.stdout:
                return MissingAccess(
                    f"{SIGN_IN} as {access.account_id}", key_refused=True
                )
        return None

    def wait_for_access(self, access: ProvisionerAccess) -> MissingAccess | None:
        """Give its running pod ``ACCESS_CHECK_SECONDS`` to do all it needs in Nebius.

        :return: The first thing it still can't do, or ``None``.
        """
        deadline = time.monotonic() + ACCESS_CHECK_SECONDS
        while (missing := self.missing_access(access)) is not None:
            if time.monotonic() >= deadline:
                return missing
            time.sleep(ACCESS_CHECK_PAUSE_SECONDS)
        return None

    def restart_and_check(self, access: ProvisionerAccess, kept: bool = False) -> None:
        """Restart it on its Secret's key.

        :param kept: An earlier run made the key, so only a new one can fix it.
        :raises click.ClickException: When the new pod can't do all it needs.
        """
        click.echo(
            "Restarting the cluster provisioner with its Nebius service account key. "
            "This may take several minutes."
        )
        self.restart()
        missing = self.wait_for_access(access)
        if missing is not None:
            msg = f"The restarted provisioner cannot {missing.what} in Nebius."
            if kept and missing.key_refused:
                msg += (
                    f" Delete Secret {NEBIUS_CREDENTIALS_SECRET} in namespace "
                    f"{AGENT_NAMESPACE} and rerun create to generate a new key."
                )
            raise click.ClickException(msg)

    def _kubectl(self, *args: str) -> subprocess.CompletedProcess[str]:
        """Run ``kubectl`` in its namespace, raising on failure."""
        return kubectl([*args, "--namespace", AGENT_NAMESPACE], self.env, self.run)


def ensure_provisioner_identity(
    spec: ClusterSpec,
    kubeconfig_path: Path,
    old_access_goes_next: bool = False,
    run: NebiusRun = subprocess.run,
) -> bool:
    """Give a customer cluster's provisioner its own Nebius account, permits and key.

    The account lives in the cluster's project and belongs to this cluster
    alone. Its key goes from the Nebius CLI to the Secret the provisioner
    mounts, never to Terraform. Safe to run again.
    :func:`check_provisioner_identity` then proves the running provisioner uses it.

    :param spec: Cluster spec.
    :param kubeconfig_path: The cluster's kubeconfig.
    :param old_access_goes_next: Terraform then removes the provisioner's old
        access, so an installed one must prove the new access first. If it
        can't, its old Secret goes back when that may still work.
    :param run: Subprocess runner for the Nebius CLI and kubectl.
    :return: Whether it made a new key.
    :raises click.ClickException: When any step fails.
    """
    provisioner = _installed_provisioner(kubeconfig_path, run)
    access = _provisioner_access(spec, run)
    refuse_another_clusters_account(spec, access.project_id, run)
    with _naming_leftover_keys(access, provisioner, run):
        group_id = _ensure_named(
            ["iam", "group"], _own_group(spec), access.tenant_id, run
        )
        _ensure_membership(group_id, access.account_id, run)
        for region_project_id in access.region_project_ids:
            _ensure_permit(group_id, PROVISIONER_ROLE, region_project_id, run)
        # Last: the check from the pod sees this permit, not the admin ones.
        _ensure_permit(group_id, "viewer", access.tenant_id, run)
        old = provisioner.secret()
        restart = old_access_goes_next and provisioner.installed()
        new_key = not _is_current(old, access, run)
        if new_key:
            _replace_key(access, provisioner, old, restart, run)
        elif restart:
            _prove_key(access, provisioner, kept=True, run=run)
        _leave_shared_group(access, run)
    return new_key


def check_provisioner_identity(
    spec: ClusterSpec,
    kubeconfig_path: Path,
    new_key: bool,
    run: NebiusRun = subprocess.run,
) -> None:
    """Prove the running provisioner uses its Secret's key, then delete its other keys.

    :param spec: Cluster spec.
    :param kubeconfig_path: The cluster's kubeconfig.
    :param new_key: This run made the Secret's key.
    :param run: Subprocess runner for the Nebius CLI and kubectl.
    :raises click.ClickException: When it isn't running, or can't do all it needs.
    """
    provisioner = _installed_provisioner(kubeconfig_path, run)
    if not provisioner.installed():
        return
    access = _provisioner_access(spec, run)
    with _naming_leftover_keys(access, provisioner, run):
        current = _secret_key_id(provisioner.secret(), access.account_id)
        keys = {_resource_id(key) for key in _account_keys(access.account_id, run)}
        _prove_key(access, provisioner, kept=not new_key, run=run)
        if _secret_key_id(provisioner.secret(), access.account_id) != current:
            msg = (
                "The provisioner's Nebius key was modified by another process during "
                "this run. Rerun create once that operation has completed."
            )
            raise click.ClickException(msg)
        for key_id in sorted(keys - {current}):
            _delete_key(key_id, run)


def _own_group(spec: ClusterSpec) -> str:
    """Return the name of the tenant group only this cluster's provisioner is in."""
    return f"{spec.name}-provisioner"


def _installed_provisioner(
    kubeconfig_path: Path, run: NebiusRun
) -> InstalledProvisioner:
    """The provisioner in the cluster *kubeconfig_path* names."""
    require_kubectl()
    return InstalledProvisioner(kubeconfig_env(kubeconfig_path), run)


def _provisioner_access(spec: ClusterSpec, run: NebiusRun) -> ProvisionerAccess:
    """The provisioner's account, made when missing, and what it must reach."""
    project_id = _cluster_project_id(spec, run)
    return ProvisionerAccess(
        account_id=_ensure_named(
            ["iam", "service-account"], PROVISIONER_SERVICE_ACCOUNT, project_id, run
        ),
        project_id=project_id,
        tenant_id=spec.nebius_cloud().tenant_id,
        region_project_ids=cluster_region_project_ids(spec, run),
    )


def refuse_another_clusters_account(
    spec: ClusterSpec, project_id: str, run: NebiusRun = subprocess.run
) -> None:
    """Stop when the project's provisioner account may be another cluster's.

    It only reads, so ``create`` can ask before it builds anything.

    :param spec: Cluster spec.
    :param project_id: The cluster's project.
    :param run: Subprocess runner for the Nebius CLI.
    :raises click.ClickException: Naming the account, and what to do about it.
    """
    account = _find_named_resource(
        ["iam", "service-account"], PROVISIONER_SERVICE_ACCOUNT, project_id, run=run
    )
    if account is None:
        return
    account_id = _resource_id(account)
    if _may_be_another_clusters(account_id, _own_group_id(spec, run), run):
        group = _own_group(spec)
        msg = (
            f"Service account {PROVISIONER_SERVICE_ACCOUNT} ({account_id}) in "
            f"project {project_id} already has keys but is not a member of group "
            f"{group}, so another cluster may be using it. If only this cluster uses "
            f"this service account, add it to group {group} (creating the group in "
            "your tenant if needed) and rerun create. Otherwise, use a different "
            "project for this cluster."
        )
        raise click.ClickException(msg)


def _may_be_another_clusters(
    account_id: str, group_id: str | None, run: NebiusRun
) -> bool:
    """Whether an account has keys but isn't in this cluster's group, if there is one.

    This CLI joins the group before it makes a key.
    """
    if (
        group_id is not None
        and _find_membership_id(group_id, account_id, run=run) is not None
    ):
        return False
    return bool(_account_keys(account_id, run))


def _own_group_id(spec: ClusterSpec, run: NebiusRun) -> str | None:
    """Return the id of this cluster's own group, or ``None`` when it has none."""
    group = _find_named_resource(
        ["iam", "group"], _own_group(spec), spec.nebius_cloud().tenant_id, run=run
    )
    return None if group is None else _resource_id(group)


def _leave_shared_group(access: ProvisionerAccess, run: NebiusRun) -> None:
    """Take this cluster's permits and account out of the tenant's shared group."""
    shared = _find_named_resource(
        ["iam", "group"], PROVISIONERS_GROUP, access.tenant_id, run=run
    )
    if shared is not None:
        _revoke_project_permits(_resource_id(shared), access.region_project_ids, run)
        _delete_membership(_resource_id(shared), access.account_id, run)


@contextmanager
def _naming_leftover_keys(
    access: ProvisionerAccess, provisioner: InstalledProvisioner, run: NebiusRun
) -> Iterator[None]:
    """On a failure, name the account's active keys that aren't in the Secret."""
    try:
        yield
    except BaseException:
        try:
            leftover = _leftover_keys(access, provisioner, run)
        except click.ClickException:
            # The run's own error says why it stopped.
            leftover = set()
        for key_id in sorted(leftover):
            click.echo(
                f"Nebius key {key_id} is still active but is not stored in the "
                "cluster Secret. It will be deleted on the next successful run.",
                err=True,
            )
        raise


def _leftover_keys(
    access: ProvisionerAccess, provisioner: InstalledProvisioner, run: NebiusRun
) -> set[str]:
    """The ids of the account's active keys that aren't in the Secret."""
    active = _active_keys(access.account_id, run)
    return active - {_secret_key_id(provisioner.secret(), access.account_id)}


def _prove_key(
    access: ProvisionerAccess,
    provisioner: InstalledProvisioner,
    kept: bool,
    run: NebiusRun,
) -> None:
    """Prove the running provisioner uses its Secret's key, restarting it if needed.

    A run killed before its restart leaves the pod on the key it started with.

    :param kept: An earlier run made the key.
    """
    click.echo(
        "Verifying that the cluster provisioner can authenticate with its Nebius key."
    )
    provisioner.wait_until_available()
    if (
        _leftover_keys(access, provisioner, run)
        or provisioner.wait_for_access(access) is not None
    ):
        provisioner.restart_and_check(access, kept=kept)


def _is_current(
    data: Mapping[str, str] | None, access: ProvisionerAccess, run: NebiusRun
) -> bool:
    """Whether a Secret holds an active key of the account and this CLI's profile.

    A running pod keeps its own copy of the profile, so its check can't tell.
    """
    profile = _encoded(provisioner_profile(access.project_id))
    return (
        data is not None
        and data.get("config.yaml") == profile
        and _secret_key_id(data, access.account_id)
        in _active_keys(access.account_id, run)
    )


def _replace_key(
    access: ProvisionerAccess,
    provisioner: InstalledProvisioner,
    old: dict[str, str] | None,
    restart: bool,
    run: NebiusRun,
) -> None:
    """Write a new key to the provisioner's Secret, or put its *old* Secret back.

    :param restart: Restart the provisioner on the new key and check its access.
    """
    ensure_namespace(AGENT_NAMESPACE, env=provisioner.env, run=run)
    credentials = _generate_key(access.account_id, run)
    key_id = json.loads(credentials)["subject-credentials"]["kid"]
    restarted = False
    try:
        provisioner.write_secret(
            {
                "credentials.json": _encoded(credentials),
                "config.yaml": _encoded(provisioner_profile(access.project_id)),
            }
        )
        if restart:
            restarted = True
            provisioner.restart_and_check(access)
    except BaseException:
        _put_old_secret_back(access, provisioner, old, key_id, restarted, run)
        raise


def _put_old_secret_back(
    access: ProvisionerAccess,
    provisioner: InstalledProvisioner,
    old: dict[str, str] | None,
    key_id: str,
    restarted: bool,
    run: NebiusRun,
) -> None:
    """Return the provisioner to its *old* Secret, then delete the new key.

    A new Secret stays, with its key, when the old one can't work. If the
    provisioner may not be running on the old Secret, both keys stay. A failure
    here leaves the run's own error to explain why it stopped; an interrupt
    goes on.
    """
    if old is not None and _may_sign_in(old, run):
        try:
            if provisioner.secret() != old:
                provisioner.write_secret(old)
            if restarted:
                provisioner.restart()
        except click.ClickException as exc:
            _echo_old_key_unconfirmed(exc.message)
            return
        except KeyboardInterrupt:
            _echo_old_key_unconfirmed("interrupted")
            raise
        if restarted:
            click.echo(
                "Restored the provisioner's previous Secret and restarted the "
                "provisioner.",
                err=True,
            )
    try:
        # A failed write may still have landed.
        if _secret_key_id(provisioner.secret(), access.account_id) != key_id:
            _delete_key(key_id, run)
    except click.ClickException as exc:
        click.echo(exc.message, err=True)


def _echo_old_key_unconfirmed(reason: str) -> None:
    """Say the provisioner may not be back on its old key."""
    click.echo(
        "Could not confirm that the provisioner reverted to its previous Nebius "
        f"key ({reason}); both the old and new keys have been retained.",
        err=True,
    )


def _may_sign_in(data: Mapping[str, str], run: NebiusRun) -> bool:
    """Whether a Secret's key may still work: yes when Nebius doesn't answer."""
    key = _secret_key(data)
    if key is None or "config.yaml" not in data:
        return False
    account_id, key_id = key
    try:
        return key_id in _active_keys(account_id, run)
    except click.ClickException:
        return True


def _generate_key(account_id: str, run: NebiusRun) -> str:
    """Make an authorized key and return its credentials file, leaving no copy on disk."""
    # Only this user can open the folder.
    with TemporaryDirectory(prefix="arena-nebius-key-") as folder:
        output = Path(folder) / "credentials.json"
        result = _run_nebius(
            [
                "iam",
                "auth-public-key",
                "generate",
                "--service-account-id",
                account_id,
                "--output-format",
                "service-account-json",
                "--output",
                str(output),
            ],
            run=run,
            check=False,
        )
        if result.returncode != 0:
            msg = (
                "nebius iam auth-public-key generate failed for the provisioner's "
                f"account {account_id}. {result.stderr.strip()}"
            )
            raise click.ClickException(msg)
        return output.read_text(encoding="utf-8")


def _account_keys(account_id: str, run: NebiusRun) -> list[dict[str, object]]:
    """Return a service account's authorized keys, whatever their state."""
    return _nebius_list_items(
        [
            "iam",
            "auth-public-key",
            "list-by-account",
            "--account-service-account-id",
            account_id,
        ],
        run=run,
    )


def _active_keys(account_id: str, run: NebiusRun) -> set[str]:
    """Return the ids of a service account's keys that Nebius lists as active."""
    return {
        _resource_id(key)
        for key in _account_keys(account_id, run)
        if _section_text(key, "status", "state") == "ACTIVE"
    }


def _delete_key(key_id: str, run: NebiusRun) -> None:
    """Delete one authorized key."""
    _delete_nebius_resource(["iam", "auth-public-key", "delete", "--id", key_id], run)


def _secret_key(data: Mapping[str, str]) -> tuple[str, str] | None:
    """Return the account a Secret signs in as and its key's id, or ``None``."""
    try:
        credentials = json.loads(base64.b64decode(data["credentials.json"]))
        key = credentials["subject-credentials"]
        iss, sub, kid, private_key = (
            key["iss"],
            key["sub"],
            key["kid"],
            key["private-key"],
        )
        if not all(
            isinstance(value, str) and value.strip()
            for value in (iss, sub, kid, private_key)
        ):
            return None
        if iss != sub:
            return None
        load_pem_private_key(private_key.encode(), password=None)
    except (KeyError, TypeError, ValueError, UnsupportedAlgorithm):
        # Someone edited it by hand: it signs nobody in.
        return None
    return (sub, kid)


def _secret_key_id(data: Mapping[str, str] | None, account_id: str) -> str | None:
    """Return the id of the key a Secret signs *account_id* in with, or ``None``."""
    key = _secret_key(data or {})
    return key[1] if key is not None and key[0] == account_id else None


def _encoded(text: str) -> str:
    """Return *text* as a Secret's ``data`` holds it."""
    return base64.b64encode(text.encode()).decode()


def delete_provisioner_identity(
    spec: ClusterSpec, project_goes_next: bool, run: NebiusRun = subprocess.run
) -> None:
    """Delete a customer cluster's provisioner account, its keys and its group.

    The group goes last: it marks the account as this cluster's for a run that
    finishes an interrupted one.

    :param spec: Cluster spec.
    :param project_goes_next: Arena made the project and deletes it next, so the
        account in it is this cluster's. In one the customer supplied, an
        account another cluster may be using stays.
    :param run: Subprocess runner for the Nebius CLI.
    """
    cloud = spec.nebius_cloud()
    group_id = _own_group_id(spec, run)
    project_id = cloud.project_id or find_tenant_project_id(
        cloud.tenant_id, spec.name, run=run
    )
    if project_id is not None and nebius_project_exists(project_id, run=run):
        account = _find_named_resource(
            ["iam", "service-account"], PROVISIONER_SERVICE_ACCOUNT, project_id, run=run
        )
        if account is not None:
            account_id = _resource_id(account)
            if not project_goes_next and _may_be_another_clusters(
                account_id, group_id, run
            ):
                click.echo(
                    f"Retained service account {PROVISIONER_SERVICE_ACCOUNT} "
                    f"({account_id}) in project {project_id}: it has keys and is "
                    "not a member of this cluster's group, so another cluster may "
                    "be using it."
                )
            else:
                _delete_provisioner_account(cloud.tenant_id, account_id, run)
    if group_id is not None:
        _delete_group(group_id, run)


def _delete_provisioner_account(
    tenant_id: str, account_id: str, run: NebiusRun
) -> None:
    """Delete a provisioner account and its keys."""
    # A cluster never moved off the tenant's shared group is still in it.
    shared = _find_named_resource(
        ["iam", "group"], PROVISIONERS_GROUP, tenant_id, run=run
    )
    if shared is not None:
        _delete_membership(_resource_id(shared), account_id, run)
    for key in _account_keys(account_id, run):
        _delete_key(_resource_id(key), run)
    _delete_nebius_resource(
        ["iam", "service-account", "delete", "--id", account_id], run
    )


def job_instances(spec: ClusterSpec, run: NebiusRun = subprocess.run) -> list[str]:
    """Return the names of the VMs in this cluster's region projects."""
    project_ids = cluster_region_project_ids(spec, run)
    per_project = run_with_region_progress(
        "Checking for active job VMs",
        project_ids,
        lambda project_id: [
            _resource_name(instance)
            for instance in _nebius_list_items(
                ["compute", "instance", "list", "--parent-id", project_id], run=run
            )
        ],
        unit="region project",
        units="region projects",
    )
    return [name for names in per_project for name in names]


def job_disk_projects(spec: ClusterSpec, run: NebiusRun = subprocess.run) -> list[str]:
    """Find region projects still holding disks after the job VMs have gone."""
    project_ids = cluster_region_project_ids(spec, run)
    has_disks = run_with_region_progress(
        "Checking for remaining job disks",
        project_ids,
        lambda project_id: bool(
            _nebius_list_items(
                ["compute", "disk", "list", "--parent-id", project_id], run=run
            )
        ),
        unit="region project",
        units="region projects",
    )
    return [
        project_id
        for project_id, found in zip(project_ids, has_disks, strict=True)
        if found
    ]


def cluster_region_project_ids(
    spec: ClusterSpec, run: NebiusRun = subprocess.run
) -> list[str]:
    """Return this cluster's region project ids, those of :func:`_owned_prefixes` included."""
    prefixes = _owned_prefixes(spec)
    return [
        _resource_id(project)
        for project in _nebius_list_items(
            [
                "iam",
                "v2",
                "project",
                "list",
                "--parent-id",
                spec.nebius_cloud().tenant_id,
            ],
            run=run,
        )
        if _is_region_project(project, prefixes)
    ]


def _owned_prefixes(spec: ClusterSpec) -> tuple[str, ...]:
    """Return the prefixes of this cluster's region projects.

    :param spec: Cluster spec.
    :return: Its ``nebius.name_prefix``, and its name, which named the
        projects of clusters made before Arena gave them a prefix.
    """
    return (spec.name_prefix(), spec.name)


def delete_ephemeral_regions(
    spec: ClusterSpec, run: NebiusRun = subprocess.run
) -> list[str]:
    """Delete this cluster's region projects, leaving the shared provisioners group while another cluster has one.

    :param spec: Cluster spec.
    :param run: Subprocess runner for the Nebius CLI.
    :return: The region projects Nebius keeps (see :func:`delete_nebius_project`).
    """
    if spec.values.placement != "ephemeral":
        return []
    prefixes = _owned_prefixes(spec)
    cloud = spec.nebius_cloud()
    projects = _nebius_list_items(
        ["iam", "v2", "project", "list", "--parent-id", cloud.tenant_id],
        run=run,
    )
    project_ids = [
        _resource_id(project)
        for project in projects
        if _is_region_project(project, prefixes)
    ]
    group = _find_named_resource(
        ["iam", "group"],
        PROVISIONERS_GROUP,
        cloud.tenant_id,
        run=run,
    )
    if group is not None:
        group_id = _resource_id(group)
        if any(_is_other_region_project(project, prefixes) for project in projects):
            _revoke_project_permits(group_id, project_ids, run)
        else:
            _delete_group(group_id, run)
    notes = run_with_region_progress(
        "Deleting Nebius region projects",
        project_ids,
        lambda project_id: delete_nebius_project(project_id, run=run),
        unit="region project",
        units="region projects",
    )
    kept = [note for note in notes if note is not None]
    if len(project_ids) > len(kept):
        click.echo(f"Deleted {len(project_ids) - len(kept)} Nebius region projects.")
    return kept


def _is_region_project(project: dict[str, object], prefixes: tuple[str, ...]) -> bool:
    """Return whether this project is this cluster's region project under one of *prefixes*."""
    region = _project_region(project)
    return bool(region) and _resource_name(project) in {
        region_project_name(prefix, region) for prefix in prefixes
    }


def _is_other_region_project(
    project: dict[str, object], prefixes: tuple[str, ...]
) -> bool:
    """Return whether this is another cluster's ``{name_prefix}-{region}`` project."""
    if _is_region_project(project, prefixes):
        return False
    region = _project_region(project)
    if not region:
        return False
    name = _resource_name(project)
    suffix = f"-{region}"
    if name.startswith("default") or not name.endswith(suffix):
        return False
    return len(name) > len(suffix)


def _revoke_project_permits(
    group_id: str, project_ids: list[str], run: NebiusRun
) -> None:
    """Remove this cluster's admin permits from the shared provisioners group."""
    targets = set(project_ids)
    for item in _nebius_list_items(
        ["iam", "access-permit", "list", "--parent-id", group_id],
        run=run,
    ):
        permit = item.get("spec")
        if not isinstance(permit, dict) or permit.get("resource_id") not in targets:
            continue
        _delete_nebius_resource(
            ["iam", "access-permit", "delete", "--id", _resource_id(item)],
            run,
        )


def _delete_membership(group_id: str, member_id: str, run: NebiusRun) -> None:
    """Take *member_id* out of *group_id* when it is in it."""
    membership_id = _find_membership_id(group_id, member_id, run=run)
    if membership_id is not None:
        _delete_nebius_resource(
            ["iam", "group-membership", "delete", "--id", membership_id], run
        )


def _delete_group(group_id: str, run: NebiusRun) -> None:
    """Delete a group's memberships and permits, then the group."""
    for item in _nebius_list_items(
        ["iam", "group-membership", "list-members", "--parent-id", group_id],
        run=run,
    ):
        _delete_nebius_resource(
            ["iam", "group-membership", "delete", "--id", _resource_id(item)],
            run,
        )
    for item in _nebius_list_items(
        ["iam", "access-permit", "list", "--parent-id", group_id],
        run=run,
    ):
        _delete_nebius_resource(
            ["iam", "access-permit", "delete", "--id", _resource_id(item)],
            run,
        )
    _delete_nebius_resource(["iam", "group", "delete", "--id", group_id], run)


def _provisioner_service_account(
    spec: ClusterSpec, default_project_ids: list[str], run: NebiusRun
) -> str:
    """Return the provisioner service account, creating it in the cluster project."""
    parents = [_cli_parent_id(run), *default_project_ids]
    seen: set[str] = set()
    for parent_id in parents:
        if not parent_id or parent_id in seen:
            continue
        seen.add(parent_id)
        found = _find_named_resource(
            ["iam", "service-account"],
            PROVISIONER_SERVICE_ACCOUNT,
            parent_id,
            run=run,
        )
        if found is not None:
            return _resource_id(found)
    return _ensure_named(
        ["iam", "service-account"],
        PROVISIONER_SERVICE_ACCOUNT,
        _cluster_project_id(spec, run),
        run,
    )


def _cluster_project_id(spec: ClusterSpec, run: NebiusRun) -> str:
    """Return the managed-Kubernetes project, looked up by cluster name if needed."""
    project_id = spec.nebius_cloud().project_id
    if project_id is not None:
        return project_id
    found = find_tenant_project_id(spec.nebius_cloud().tenant_id, spec.name, run=run)
    if found is None:
        msg = (
            f"Nebius project {spec.name!r} was not found; it is required to create "
            f"service account {PROVISIONER_SERVICE_ACCOUNT!r}."
        )
        raise click.ClickException(msg)
    return found


def _cli_parent_id(run: NebiusRun) -> str | None:
    """Return the Nebius CLI profile's parent project id, or ``None`` when it is a tenant."""
    result = _run_nebius(["config", "get", "parent-id"], run=run, check=True)
    parent_id = result.stdout.strip().strip('"')
    if not parent_id:
        msg = "Nebius CLI has no parent-id. Set it with nebius config set parent-id."
        raise click.ClickException(msg)
    # A tenant can't hold service accounts; the cluster project is searched instead.
    if parent_id.startswith("tenant-"):
        return None
    return parent_id


def _ensure_region_project(
    name_prefix: str, tenant_id: str, region: str, run: NebiusRun
) -> str:
    """Return this cluster's region project id, creating the project if needed."""
    name = region_project_name(name_prefix, region)
    found = _find_named_resource(["iam", "v2", "project"], name, tenant_id, run=run)
    if found is not None:
        return _resource_id(found)
    created = _run_nebius_json(
        [
            "iam",
            "v2",
            "project",
            "create",
            "--parent-id",
            tenant_id,
            "--name",
            name,
            "--region",
            region,
        ],
        run=run,
    )
    return _resource_id(created)


def _ensure_tunnel_agent(project_id: str, run: NebiusRun) -> None:
    """Ensure the tunnel group, service account, membership, and permit."""
    group_id = _ensure_named(["iam", "group"], TUNNEL_GROUP, project_id, run)
    service_account_id = _ensure_named(
        ["iam", "service-account"],
        TUNNEL_SERVICE_ACCOUNT,
        project_id,
        run,
    )
    _ensure_membership(group_id, service_account_id, run)
    _ensure_permit(group_id, TUNNEL_ROLE, project_id, run)


def _ensure_named(
    service_args: list[str], name: str, parent_id: str, run: NebiusRun
) -> str:
    """Return the id of a named IAM resource, creating it under *parent_id*."""
    found = _find_named_resource(service_args, name, parent_id, run=run)
    if found is not None:
        return _resource_id(found)
    created = _run_nebius_json(
        [*service_args, "create", "--parent-id", parent_id, "--name", name],
        run=run,
    )
    return _resource_id(created)


def _ensure_membership(group_id: str, member_id: str, run: NebiusRun) -> None:
    """Add *member_id* to *group_id* when the membership is missing."""
    if _find_membership_id(group_id, member_id, run=run) is not None:
        return
    _run_nebius_json(
        [
            "iam",
            "group-membership",
            "create",
            "--parent-id",
            group_id,
            "--member-id",
            member_id,
        ],
        run=run,
    )


def _ensure_permit(group_id: str, role: str, resource_id: str, run: NebiusRun) -> None:
    """Grant *role* on *resource_id* to *group_id* when that permit is missing."""
    for item in _nebius_list_items(
        ["iam", "access-permit", "list", "--parent-id", group_id],
        run=run,
    ):
        spec = item.get("spec")
        if not isinstance(spec, dict):
            continue
        if spec.get("role") == role and spec.get("resource_id") == resource_id:
            return
    _run_nebius_json(
        [
            "iam",
            "access-permit",
            "create",
            "--parent-id",
            group_id,
            "--role",
            role,
            "--resource-id",
            resource_id,
        ],
        run=run,
    )


def _project_region(project: dict[str, object]) -> str:
    """Return the region stored on a project, or an empty string."""
    for key in ("status", "spec"):
        section = project.get(key)
        if not isinstance(section, dict):
            continue
        region = section.get("region")
        if isinstance(region, str) and region.strip():
            return region.strip()
    return ""
