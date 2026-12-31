# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""Terraform execution for cloud cluster provisioning."""

from __future__ import annotations

import json
import os
import re
import shutil
import signal
import subprocess
import threading
from collections.abc import Callable, Generator
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from importlib.resources import as_file, files
from pathlib import Path
from typing import Any, NoReturn

import click

from agilerl.byoc.provisioning.environment import access_key_environ
from agilerl.byoc.provisioning.module_catalog import (
    RESOURCE_ADDRESSES,
    ModuleCatalog,
    install_pinned_module,
    load_manifest,
)
from agilerl.byoc.provisioning.providers import get_provider
from agilerl.byoc.provisioning.spec import ClusterSpec

MISSING_STATE_MARKER = "no state file was found"
UNSAVED_STATE = "errored.tfstate"
PLAN_FILE = "arena.tfplan"
NEBIUS_NODE_GROUP = "nebius_mk8s_v1_node_group."
NODES_REPLACED = "updated; nodes may be replaced one at a time"
MODULES_PACKAGE = "agilerl.byoc.provisioning.terraform_modules"
# The `module.NAME.` or `module.NAME[KEY].` steps before a child module's resource.
CHILD_MODULE_PREFIX = re.compile(r"^(module\.[^.\[]+(\[[^\]]*\])?\.)+")


@contextmanager
def _defer_sigint(
    message: str = "Interrupt received; waiting for Terraform to stop safely. "
    "Press Ctrl-C again to stop it at once.",
) -> Generator[None, None, None]:
    """Wait for a state-changing Terraform call to exit on Ctrl-C before raising.

    A Python signal handler is not inherited by the child process, so Terraform
    receives the terminal's own SIGINT directly while ``subprocess.run``
    keeps waiting. If SIGINT is sent only to this process, this waits until
    Terraform finishes, then raises ``KeyboardInterrupt``.
    """
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    interrupted = False

    def handle(_signum: int, _frame: object) -> None:
        nonlocal interrupted
        if not interrupted:
            interrupted = True
            with suppress(OSError):
                click.echo(message, err=True)

    previous = signal.signal(signal.SIGINT, handle)
    try:
        yield
    except click.ClickException:
        if interrupted:
            raise KeyboardInterrupt from None
        raise
    finally:
        signal.signal(signal.SIGINT, previous)
    if interrupted:
        raise KeyboardInterrupt


def configured_backend_type(work_dir: Path) -> str | None:
    """Return the backend type Terraform last initialized, if any."""
    path = work_dir / ".terraform" / "terraform.tfstate"
    if not path.is_file():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    backend = payload.get("backend") if isinstance(payload, dict) else None
    if not isinstance(backend, dict):
        return None
    backend_type = backend.get("type")
    if not isinstance(backend_type, str) or not backend_type:
        return None
    return backend_type


def absolute_path(path: Path) -> Path:
    """Return ``path`` as an absolute path."""
    # getcwd() fails when the process directory has been removed. PWD is still set.
    expanded = path.expanduser()
    if not expanded.is_absolute():
        try:
            base = Path.cwd()
        except FileNotFoundError:
            pwd = os.environ.get("PWD")
            if not pwd:
                raise
            base = Path(pwd)
        expanded = base / expanded
    try:
        return expanded.resolve()
    except FileNotFoundError:
        return expanded


def is_missing_state_error(stderr: str | None) -> bool:
    """Return whether ``terraform state list`` failed because state is empty."""
    return MISSING_STATE_MARKER in (stderr or "").lower()


def terraform_address_matches(address: str, resources: tuple[str, ...]) -> bool:
    """Return whether a state address is one of ``resources``, including indexes."""
    return any(
        address == resource or address.startswith(f"{resource}[")
        for resource in resources
    )


def state_address(resource: dict[str, Any], instance: dict[str, Any]) -> str:
    """Return the address of one resource instance in Terraform's state file."""
    address = f"{resource['type']}.{resource['name']}"
    if "index_key" not in instance:
        return address
    return f"{address}[{json.dumps(instance['index_key'])}]"


def local_terraform_state_has_resources(path: Path) -> bool:
    """Return whether a local state file records managed resources."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return False
    if not isinstance(raw, dict):
        return False
    resources = raw.get("resources")
    return isinstance(resources, list) and any(
        isinstance(item, dict) and item.get("mode") == "managed" for item in resources
    )


def _state_locked(reason: str) -> bool:
    return "error acquiring the state lock" in reason.lower()


def _recovery_failure(reason: str) -> NoReturn:
    """Keep Terraform's lock bypass hint out of the recovery instructions."""
    if _state_locked(reason):
        msg = (
            "Terraform could not acquire the state lock. Another run may be using "
            "this cluster. Wait for it to finish and repeat the same Arena command. "
            "If nobody is running one, contact support."
        )
    else:
        msg = (
            f"Arena kept {UNSAVED_STATE}. {reason}\n"
            "If the connection failed, restore it and repeat the same Arena command. "
            "Otherwise, contact support."
        )
    raise click.ClickException(msg)


@dataclass(frozen=True)
class StateInstance:
    """Where Terraform tracks a cloud object and which provider manages it."""

    module: str
    address: str
    scope: tuple[object, ...] | None

    def matches(self, other: StateInstance, allow_move: bool) -> bool:
        """Compare instances with the same resource type and cloud ID."""
        if self.scope is None or other.scope is None:
            return False
        if self.module == other.module and self.address == other.address:
            return True
        return allow_move and all(
            left == right
            for left, right in zip(self.scope, other.scope, strict=True)
            if left not in (None, "") and right not in (None, "")
        )


StateInstances = dict[tuple[str, str], list[StateInstance]]


def _state_instance(
    resource: dict[str, Any], instance: object, source: str
) -> tuple[str, StateInstance]:
    """Keep ambiguous IDs distinct even if the Terraform addresses agree."""
    if (
        not isinstance(instance, dict)
        or not isinstance(instance.get("attributes"), dict)
        or ("index_key" in instance and type(instance["index_key"]) not in (int, str))
    ):
        _recovery_failure(f"Arena could not read a resource instance in {source}.")
    attributes = instance["attributes"]
    cloud_id = attributes.get("id")
    # AWS names can repeat across accounts and regions. Azure subnet
    # associations use the subnet ID even when the target changes.
    scope: tuple[object, ...] | None = (
        resource.get("provider"),
        attributes.get("arn"),
        attributes.get("unique_id"),
        attributes.get("region"),
        attributes.get("project"),
        attributes.get("parent_id"),
        attributes.get("nat_gateway_id"),
        attributes.get("network_security_group_id"),
    )
    if not isinstance(cloud_id, str) or not cloud_id.strip():
        cloud_id = ""
    if instance.get("deposed") or not cloud_id:
        scope = None
    return cloud_id, StateInstance(
        resource.get("module", ""), state_address(resource, instance), scope
    )


def _covers(available: StateInstances, required: StateInstances) -> bool:
    """Allow an address move only for a unique type and ID in both snapshots."""
    for key, instances in required.items():
        remaining = available.get(key, []).copy()
        allow_move = len(instances) == len(remaining) == 1
        for instance in instances:
            for index, candidate in enumerate(remaining):
                if instance.matches(candidate, allow_move=allow_move):
                    remaining.pop(index)
                    break
            else:
                return False
    return True


def _recovery_state(text: str, source: str) -> dict[str, Any]:
    """Read a Terraform snapshot without quoting its contents in an error."""
    try:
        state = json.loads(text)
    except ValueError:
        _recovery_failure(f"{source} is not valid JSON.")

    if (
        not isinstance(state, dict)
        or state.get("version") != 4
        or not isinstance(state.get("resources"), list)
    ):
        _recovery_failure(
            f"Arena could not understand the Terraform state in {source}."
        )
    if type(state.get("serial")) is not int or state["serial"] < 0:
        _recovery_failure(f"Arena could not read the state serial in {source}.")
    return state


def _managed_instances(state: dict[str, Any], source: str) -> StateInstances:
    """Group all managed instances by Terraform type and cloud ID."""
    invalid = f"Arena could not understand the Terraform state in {source}."
    instances: StateInstances = {}
    for resource in state["resources"]:
        if not isinstance(resource, dict):
            _recovery_failure(invalid)
        if resource.get("mode") == "data":
            continue
        if (
            resource.get("mode") != "managed"
            or not isinstance(resource.get("module", ""), str)
            or not isinstance(resource.get("type"), str)
            or not isinstance(resource.get("name"), str)
            or not isinstance(resource.get("instances"), list)
        ):
            _recovery_failure(invalid)
        for instance in resource["instances"]:
            cloud_id, member = _state_instance(resource, instance, source)
            instances.setdefault((resource["type"], cloud_id), []).append(member)
    return instances


def _check_recovery_folder(work_dir: Path, cluster: str) -> None:
    """Check the cluster name before replacing the working files."""
    path = work_dir / UNSAVED_STATE
    inputs = work_dir / "terraform.tfvars.json"
    if not path.is_file() or not inputs.exists():
        return
    try:
        previous = json.loads(inputs.read_text(encoding="utf-8"))["cluster_name"]
    except (OSError, ValueError, KeyError, TypeError):
        previous = None
    if not isinstance(previous, str) or not previous:
        _recovery_failure(f"Arena could not read the cluster name in {inputs}.")
    if previous != cluster:
        msg = (
            f"{path} belongs to cluster {previous}. "
            f"Use a separate output folder for cluster {cluster}."
        )
        raise click.ClickException(msg)


class TerraformApplyError(click.ClickException):
    """``terraform apply`` failed after it may have created resources."""


@dataclass(frozen=True)
class ClusterOutputs:
    """Values required to register and install an Arena cluster."""

    cluster_name: str
    context: str
    kubeconfig_path: Path
    storage_access_key_id: str | None
    storage_secret_access_key: str | None
    worker_node_group_ids: dict[str, str]
    storage_class_name: str | None = None
    storage_endpoint: str | None = None
    storage_bucket: str | None = None
    efs_file_system_id: str | None = None
    vpc_id: str | None = None
    cluster_endpoint: str | None = None
    project_id: str | None = None
    storage_project_id: str | None = None
    gateway_api_parent_refs: object | None = None
    inference_domain: str | None = None
    inference_hostname_template: str | None = None
    inference_tls_secret_name: str | None = None
    catalog_access_key_id: str | None = None
    catalog_secret_access_key: str | None = None
    catalog_group_id: str | None = None
    # The job network of a cluster whose jobs run on per-job VMs, as Arena's
    # install route takes it under the provider's name.
    job_network: dict[str, object] | None = None
    # Whether this run made the key a customer cluster's provisioner signs in with.
    new_provisioner_key: bool = False


def checked_job_network(
    value: object,
    keys: frozenset[str],
    hint: str = "",
    optional: frozenset[str] = frozenset(),
) -> dict[str, object]:
    """Return Terraform's ``job_network`` output, or fail naming the keys it must hold.

    It holds every one of *keys*, and may hold any of *optional*.
    """
    if not isinstance(value, dict) or not keys <= set(value) <= keys | optional:
        msg = f"Terraform output job_network must include {', '.join(sorted(keys))}.{hint}"
        raise click.ClickException(msg)
    return value


def bundled_module_version(module_name: str) -> str:
    """The release of module *module_name* this CLI ships.

    :param module_name: A provider's ``terraform_module``.
    :return: Its version.
    """
    source = files(MODULES_PACKAGE).joinpath(module_name).joinpath("manifest.json")
    with as_file(source) as manifest:
        return load_manifest(Path(manifest)).version


def _aks_zones(values: object) -> list[str]:
    """Require known placement on both sides of an AKS update."""
    match values:
        case {"default_node_pool": [{"zones": None}]}:
            return []
        case {"default_node_pool": [{"zones": [str(zone)]}]}:
            return [zone]
        case {"default_node_pool": [{"zones": []}]}:
            return []
    msg = "Cannot verify the AKS system pool zones in the saved plan."
    raise click.ClickException(msg)


class TerraformRunner:
    """Run Terraform for one provider module."""

    def __init__(
        self,
        terraform: str = "terraform",
        run: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
        extra_env: dict[str, str] | None = None,
        module_version: str | None = None,
        catalog: ModuleCatalog | None = None,
    ) -> None:
        self.terraform = terraform
        self.run = run
        # The state bucket's access key, where the backend reads one from the environment.
        self.extra_env = dict(extra_env or {})
        self.module_version = module_version
        self.catalog = catalog
        self._azure_dirs: set[Path] = set()

    def prepare(
        self,
        spec: ClusterSpec,
        module_name: str,
        state_dir: Path,
    ) -> Path:
        """Copy a packaged module and write the cluster input."""
        if shutil.which(self.terraform) is None:
            msg = "terraform not found on PATH."
            raise click.ClickException(msg)
        source = files(MODULES_PACKAGE).joinpath(module_name)
        work_dir = absolute_path(state_dir)
        _check_recovery_folder(work_dir, spec.name)
        work_dir.mkdir(parents=True, exist_ok=True)
        with as_file(source) as packed:
            module_root = Path(packed)
            if (module_root / "manifest.json").is_file():
                install_pinned_module(
                    module_root,
                    work_dir,
                    requested_version=self.module_version,
                    catalog=self.catalog,
                )
            else:
                shutil.copytree(module_root, work_dir, dirs_exist_ok=True)
        (work_dir / "terraform.tfvars.json").write_text(
            json.dumps(
                {"cluster_name": spec.name, **spec.terraform_values()},
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        self._record_provider(work_dir, spec)
        return work_dir

    def _record_provider(self, work_dir: Path, spec: ClusterSpec) -> None:
        directory = absolute_path(work_dir)
        if spec.provider == "azure":
            self._azure_dirs.add(directory)
        else:
            self._azure_dirs.discard(directory)

    def initialize(self, work_dir: Path, spec: ClusterSpec) -> None:
        """Initialize Terraform providers and the state backend."""
        get_provider(spec.provider).write_backend(work_dir, spec)
        self._record_provider(work_dir, spec)
        args = ["init", "-input=false"]
        local_state = work_dir / "terraform.tfstate"
        if local_state.is_file() and local_terraform_state_has_resources(local_state):
            args.extend(["-migrate-state", "-force-copy"])
        elif local_state.is_file():
            local_state.unlink()
        self._run(work_dir, *args)

    def initialize_without_backend(self, work_dir: Path) -> None:
        """Initialize Terraform with local state only.

        Terraform refuses every later command while an uninitialized backend
        block is on disk, so the backend must not exist yet.
        """
        (work_dir / "backend.tf").unlink(missing_ok=True)
        self._run(work_dir, "init", "-input=false", "-backend=false")

    def adopt_resources(self, work_dir: Path, resources: dict[str, str]) -> None:
        """Import existing resources the module declares that are missing from Terraform state.

        A module older than a resource, such as one pinned with
        ``--module-version``, does not declare it, so it is not imported.
        """
        if not resources:
            return
        declared = {
            f"{kind}.{name}"
            for path in work_dir.glob("*.tf")
            for kind, name in RESOURCE_ADDRESSES.findall(
                path.read_text(encoding="utf-8")
            )
        }
        present = set(self.state_list(work_dir))
        missing = {
            address: resource_id
            for address, resource_id in resources.items()
            if address.split("[", 1)[0] in declared and address not in present
        }
        if missing:
            click.echo("Adopting existing resources into Terraform state.")
        for address, resource_id in missing.items():
            self._run_state_change(
                work_dir, "import", "-input=false", address, resource_id
            )

    def plan(self, work_dir: Path) -> None:
        """Create a Terraform plan without changing infrastructure."""
        self._run(work_dir, "plan", "-input=false", f"-out={PLAN_FILE}")

    def apply(self, work_dir: Path) -> None:
        """Apply the previously generated Terraform plan.

        :raises TerraformApplyError: When the apply fails.
        """
        self._run_state_change(
            work_dir, "apply", "-input=false", PLAN_FILE, error_type=TerraformApplyError
        )

    def planned_deletions(self, work_dir: Path) -> dict[str, str]:
        """The resources the saved plan deletes or replaces, including node rotations.

        A replacement deletes the old object, whether it is created again
        before or after. Nebius applies a node group's update by replacing its
        nodes, unless only its size changes. This doesn't tell the two apart.

        :param work_dir: Terraform working directory holding the plan.
        :return: ``"deleted"``, ``"replaced"`` or :data:`NODES_REPLACED`, by
            resource address.
        """
        result = self._run(work_dir, "show", "-json", PLAN_FILE, capture_output=True)
        try:
            plan = json.loads(result.stdout)
        except json.JSONDecodeError as exc:
            msg = "Terraform returned an invalid JSON plan."
            raise click.ClickException(msg) from exc
        found = {}
        # Terraform leaves the key out of a plan that changes no resource.
        for change in plan.get("resource_changes", []):
            address, actions = change["address"], change["change"]["actions"]
            if "delete" in actions:
                found[address] = "replaced" if "create" in actions else "deleted"
            elif "update" in actions and address.startswith(NEBIUS_NODE_GROUP):
                found[address] = NODES_REPLACED
            elif "update" in actions and address.startswith(
                "azurerm_kubernetes_cluster."
            ):
                update = change["change"]
                if _aks_zones(update.get("before")) != _aks_zones(update.get("after")):
                    found[address] = NODES_REPLACED
        return found

    def apply_targets(self, work_dir: Path, targets: tuple[str, ...]) -> None:
        """Create the given Terraform target resources."""
        self._run_state_change(
            work_dir,
            "apply",
            "-input=false",
            "-auto-approve",
            *(f"-target={target}" for target in targets),
        )

    def destroy(
        self,
        work_dir: Path,
        exclude: tuple[str, ...] = (),
        only: tuple[str, ...] = (),
    ) -> None:
        """Destroy infrastructure recorded in Terraform state.

        ``exclude`` skips those addresses and every data source: a targeted
        data source would take everything that reads it down too, excluded or
        not. ``only`` destroys just those addresses.

        :param work_dir: Terraform working directory.
        :param exclude: Addresses to leave in state.
        :param only: Addresses to destroy. Takes precedence over ``exclude``.
        """
        args = ["destroy", "-input=false", "-auto-approve"]
        if only:
            targets = [
                address
                for address in self.state_list(work_dir)
                if terraform_address_matches(address, only)
            ]
        elif exclude:
            targets = [
                address
                for address in self.state_list(work_dir)
                # Data sources, in the root module or a child one.
                if not CHILD_MODULE_PREFIX.sub("", address).startswith("data.")
                and not terraform_address_matches(address, exclude)
            ]
        else:
            self._run_state_change(work_dir, *args)
            return
        if not targets:
            return
        click.echo(
            "Deleting in stages. Terraform will warn that resource targeting is in effect."
        )
        args.extend(f"-target={address}" for address in targets)
        self._run_state_change(work_dir, *args)
        click.echo("The two targeting warnings above are expected. No action needed.")

    def state_list(self, work_dir: Path) -> tuple[str, ...]:
        """Return resource addresses recorded in the Terraform state.

        A backend whose state object does not exist yet holds no resources.
        """
        result = self._invoke(work_dir, "state", "list", capture_output=True)
        if result.returncode:
            if is_missing_state_error(result.stderr):
                return ()
            self._raise_failure(("state", "list"), result.stderr)
        return tuple(
            line.strip() for line in result.stdout.splitlines() if line.strip()
        )

    def state_rm(self, work_dir: Path, address: str) -> None:
        """Make Terraform forget *address*, leaving whatever it was in the cloud alone."""
        self._run_state_change(work_dir, "state", "rm", address)

    def state_attributes(self, work_dir: Path) -> dict[str, dict[str, Any]]:
        """Return the attributes of each root-module resource in Terraform state, by address.

        A backend whose state object does not exist yet holds none.
        """
        result = self._invoke(work_dir, "state", "pull", capture_output=True)
        if result.returncode:
            if is_missing_state_error(result.stderr):
                return {}
            self._raise_failure(("state", "pull"), result.stderr)
        if not result.stdout.strip():
            return {}
        return {
            state_address(resource, instance): instance["attributes"]
            for resource in json.loads(result.stdout)["resources"]
            if resource["mode"] == "managed" and "module" not in resource
            for instance in resource["instances"]
        }

    def terraform_output(self, work_dir: Path, name: str) -> object:
        """Read one Terraform output. ``terraform output -json NAME`` prints the value JSON."""
        result = self._run(work_dir, "output", "-json", name, capture_output=True)
        try:
            return json.loads(result.stdout)
        except (AttributeError, json.JSONDecodeError) as exc:
            msg = f"Terraform returned invalid JSON for output {name!r}."
            raise click.ClickException(msg) from exc

    def terraform_outputs(self, work_dir: Path) -> dict[str, object]:
        """Read JSON outputs from the Terraform state."""
        result = self._run(work_dir, "output", "-json", capture_output=True)
        try:
            raw = json.loads(result.stdout)
        except (AttributeError, json.JSONDecodeError) as exc:
            msg = "Terraform returned invalid JSON outputs."
            raise click.ClickException(msg) from exc
        return {name: item["value"] for name, item in raw.items()}

    def _run_state_change(
        self,
        work_dir: Path,
        *args: str,
        error_type: type[click.ClickException] = click.ClickException,
    ) -> subprocess.CompletedProcess[str]:
        with _defer_sigint():
            result = self._invoke(work_dir, *args)
            if result.returncode:
                msg = f"terraform {' '.join(args)} failed."
                if (work_dir / UNSAVED_STATE).is_file():
                    msg += (
                        " Repeat the same Arena command in the same folder. "
                        "Arena checks whether it needs to save state first."
                    )
                raise error_type(msg)
            return result

    def _run(
        self,
        work_dir: Path,
        *args: str,
        capture_output: bool = False,
    ) -> subprocess.CompletedProcess[str]:
        result = self._invoke(work_dir, *args, capture_output=capture_output)
        if result.returncode:
            self._raise_failure(args, result.stderr if capture_output else None)
        return result

    def _invoke(
        self,
        work_dir: Path,
        *args: str,
        capture_output: bool = False,
    ) -> subprocess.CompletedProcess[str]:
        if args[0] != "init":
            self._recover_state(work_dir)
        result = self._execute(work_dir, *args, capture_output=capture_output)
        if args[0] == "init" and not result.returncode:
            self._recover_state(work_dir)
        return result

    def _recover_state(self, work_dir: Path) -> None:
        """Save any interrupted run before another operation uses the backend."""
        path = work_dir / UNSAVED_STATE
        if not path.is_file():
            return

        for retry in (False, True):
            payload = self._recovery_input(path)
            with _defer_sigint(
                "Interrupt received. Waiting for state recovery to finish."
            ):
                if payload is None:
                    notice = "The saved state already covers the interrupted run."
                else:
                    push = self._execute(
                        work_dir,
                        "state",
                        "push",
                        "-no-color",
                        "-",
                        capture_output=True,
                        stdin=payload,
                    )
                    if push.returncode:
                        reason = (
                            push.stderr.strip() or "Terraform could not save the state."
                        )
                        if not retry and not _state_locked(reason):
                            continue
                        _recovery_failure(reason)
                    notice = "Arena saved the state of the interrupted run."
                try:
                    path.unlink()
                except OSError as exc:
                    msg = f"Arena could not remove {path}. {exc}"
                    raise click.ClickException(msg) from exc
                click.echo(notice)
                return

    def _recovery_input(self, path: Path) -> str | None:
        """Compare with a fresh snapshot and return the state to push, if needed."""
        pull = self._execute(path.parent, "state", "pull", capture_output=True)
        if pull.returncode and not is_missing_state_error(pull.stderr):
            _recovery_failure(
                pull.stderr.strip() or "Terraform could not read the saved state."
            )
        saved: StateInstances = {}
        serial = 0
        has_snapshot = not pull.returncode and bool(pull.stdout.strip())
        if has_snapshot:
            remote = _recovery_state(pull.stdout, "the saved state")
            serial = remote["serial"]
            saved = _managed_instances(remote, "the saved state")

        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeError):
            _recovery_failure(f"Arena could not read {path}.")
        local = _recovery_state(text, path.name)
        interrupted = _managed_instances(local, path.name)
        if has_snapshot and _covers(saved, interrupted):
            return None
        if not _covers(interrupted, saved):
            msg = (
                f"The saved state and {path} each list resources the other lacks. "
                "Another run may have changed the cluster, or the interrupted run "
                "may have replaced a resource. If you already saved the file with "
                "Terraform's own command and used the cluster since, you can delete "
                "errored.tfstate and repeat the same Arena command. Otherwise, "
                "keep the file and contact support."
            )
            raise click.ClickException(msg)

        # Under the lock, Terraform rejects a different snapshot with an equal
        # or higher serial. Keep the file's lineage to guard the first save.
        local["serial"] = serial + 1
        return json.dumps(local)

    def _execute(
        self,
        work_dir: Path,
        *args: str,
        capture_output: bool,
        stdin: str | None = None,
    ) -> subprocess.CompletedProcess[str]:
        env = access_key_environ(self.extra_env) if self.extra_env else {**os.environ}
        if absolute_path(work_dir) in self._azure_dirs:
            env = {k: v for k, v in env.items() if not k.startswith("ARM_")}
        return self.run(
            [self.terraform, *args],
            cwd=work_dir,
            check=False,
            capture_output=capture_output,
            text=True,
            input=stdin,
            env=env,
        )

    @staticmethod
    def _raise_failure(args: tuple[str, ...], stderr: str | None) -> NoReturn:
        detail = stderr.strip() if stderr else ""
        msg = f"terraform {' '.join(args)} failed.{f' {detail}' if detail else ''}"
        raise click.ClickException(msg)


def worker_node_group_ids(value: object) -> dict[str, str]:
    """Return worker node group ids, or an empty map when there are none."""
    if value is None:
        return {}
    if not isinstance(value, dict):
        msg = "Terraform output worker_node_group_ids must be a string map."
        raise click.ClickException(msg)
    ids: dict[str, str] = {}
    for name, group_id in value.items():
        if not isinstance(name, str) or not name.strip():
            msg = "Terraform output worker_node_group_ids must be a string map."
            raise click.ClickException(msg)
        if not isinstance(group_id, str) or not group_id.strip():
            msg = "Terraform output worker_node_group_ids must be a string map."
            raise click.ClickException(msg)
        ids[name] = group_id
    return ids
