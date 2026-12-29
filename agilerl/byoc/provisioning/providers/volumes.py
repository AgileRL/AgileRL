# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""Release Kubernetes volumes while the cluster can still delete their disks."""

from __future__ import annotations

import json
import subprocess
import time
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import click

from agilerl.byoc.provisioning.kubectl import KubectlRun, kubeconfig_env, kubectl

GCE_PD_CSI_DRIVER = "pd.csi.storage.gke.io"
# A failed command or unreadable inventory must not stop Terraform teardown.
VOLUME_ERRORS = (
    click.ClickException,
    OSError,
    subprocess.SubprocessError,
    ValueError,
    KeyError,
)
# Kubernetes refuses to delete these.
BUILT_IN_NAMESPACES = frozenset(
    {"default", "kube-node-lease", "kube-public", "kube-system"}
)


def release_deadline() -> float:
    """Allow ten minutes for the entire release, including GKE access."""
    return time.monotonic() + 600


@dataclass(frozen=True)
class VolumeCommands:
    """Bound both the Kubernetes request and the local process, including auth plugins."""

    env: dict[str, str]
    run: KubectlRun
    deadline: float

    def execute(self, args: list[str]) -> subprocess.CompletedProcess[str]:
        remaining = self.deadline - time.monotonic()
        if remaining <= 0:
            raise subprocess.TimeoutExpired(args, 0)
        reading = args[0] == "get"
        if reading:
            remaining = min(remaining, 30)
            args = [*args, "-o", "json", "--request-timeout=30s"]
        else:
            # A mounted claim in a built-in namespace can stay protected until teardown.
            if args[:2] == ["delete", "pvc"]:
                remaining = min(remaining, 30)
            # Leave time to identify disks still present after a Kubernetes timeout.
            args = [*args, "--timeout", f"{max(1, int(remaining) - 10)}s"]
        return kubectl(
            args, self.env, partial(self.run, timeout=remaining), check=reading
        )


@dataclass(frozen=True)
class Disk:
    handle: str
    policy: str
    releasing: bool


def cluster_disks(commands: VolumeCommands, driver: str) -> dict[str, Disk]:
    """Identify this driver's disks even when the claims have already disappeared."""
    disks = {}
    for pv in json.loads(commands.execute(["get", "pv"]).stdout)["items"]:
        spec = pv["spec"]
        csi = spec.get("csi") or {}
        if csi.get("driver") == driver:
            handle = csi["volumeHandle"]
        elif driver == GCE_PD_CSI_DRIVER and (legacy := spec.get("gcePersistentDisk")):
            handle = legacy["pdName"]
        else:
            continue
        metadata = pv["metadata"]
        disks[metadata["name"]] = Disk(
            handle,
            spec.get("persistentVolumeReclaimPolicy") or "Retain",
            bool(metadata.get("deletionTimestamp"))
            or (pv.get("status") or {}).get("phase") == "Released",
        )
    return disks


def volume_claims(commands: VolumeCommands) -> dict[str, set[str]]:
    """Group bound volume names by namespace, including namespaces with pending claims."""
    listed = commands.execute(["get", "pvc", "--all-namespaces"])
    claims: dict[str, set[str]] = {}
    for claim in json.loads(listed.stdout)["items"]:
        volumes = claims.setdefault(claim["metadata"]["namespace"], set())
        if name := claim["spec"].get("volumeName"):
            volumes.add(name)
    return claims


def delete_claims(commands: VolumeCommands) -> set[str]:
    """Remove workloads with their claims, preserving Kubernetes' built-in namespaces."""
    claims = volume_claims(commands)
    if not claims:
        return set()
    click.echo(f"Releasing the volumes claimed in {', '.join(sorted(claims))}.")
    released: set[str] = set()
    unconfirmed: set[str] = set()
    built_in = sorted(claims.keys() & BUILT_IN_NAMESPACES)
    for namespace in [*built_in, *sorted(claims.keys() - BUILT_IN_NAMESPACES)]:
        if namespace in BUILT_IN_NAMESPACES:
            args = ["delete", "pvc", "--all", "--namespace", namespace]
        else:
            args = ["delete", "namespace", namespace]
        try:
            result = commands.execute([*args, "--wait=true"])
        except subprocess.TimeoutExpired:
            if time.monotonic() >= commands.deadline:
                raise
            click.echo(f"Timed out releasing claims in {namespace}.", err=True)
        else:
            if result.returncode == 0:
                released.update(claims[namespace])
                continue
        unconfirmed.update(claims[namespace])

    # One mounted claim can hold up a batch whose other claims are already gone.
    if unconfirmed:
        try:
            remaining = volume_claims(commands)
        except VOLUME_ERRORS:
            click.echo("Could not recheck outstanding volume claims.", err=True)
        else:
            released.update(unconfirmed.difference(*remaining.values()))
    return released


def release_volumes(
    kubeconfig_path: Path, driver: str, hint: str, run: KubectlRun, deadline: float
) -> None:
    """Release claims before Terraform destroys the host, warning on any disks left."""
    disks: dict[str, Disk] = {}
    warning = ""
    try:
        commands = VolumeCommands(kubeconfig_env(kubeconfig_path), run, deadline)
        disks = cluster_disks(commands, driver)
        released = delete_claims(commands)
        waiting = [
            f"pv/{name}"
            for name, disk in disks.items()
            if disk.policy == "Delete" and (name in released or disk.releasing)
        ]
        if waiting:
            commands.execute(["wait", "--for=delete", *waiting])
        if disks:
            disks = cluster_disks(commands, driver)
    except subprocess.TimeoutExpired:
        warning = "Volume release timed out"
    except VOLUME_ERRORS:
        warning = "Could not confirm volume release"

    left = [disk.handle for disk in disks.values() if disk.policy == "Delete"]
    if left or warning:
        detail = f": {', '.join(left)}" if left else ""
        click.echo(f"{warning or 'Volumes still present'}{detail}. {hint}", err=True)
    retained = [disk.handle for disk in disks.values() if disk.policy == "Retain"]
    if retained:
        click.echo(
            f"Volumes kept by the Retain policy: {', '.join(retained)}.", err=True
        )
