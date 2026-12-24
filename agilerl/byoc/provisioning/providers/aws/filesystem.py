# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""The host's volumes: the default gp3 StorageClass and its release before destroy, and EFS for the shared file system."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import click

from agilerl.byoc.provisioning.kubectl import (
    KubectlRun,
    apply_manifests,
    kubeconfig_env,
    kubectl,
    require_kubectl,
)

ARENA_SHARED_STORAGE_CLASS = "arena-shared"
# Arena's own name: a StorageClass's provisioner and parameters can't change.
DEFAULT_STORAGE_CLASS = "arena-gp3"
VOLUME_RELEASE_TIMEOUT = "10m"
EBS_CSI_DRIVER = "ebs.csi.aws.com"
# Kubernetes refuses to delete these.
BUILT_IN_NAMESPACES = frozenset(
    {"default", "kube-node-lease", "kube-public", "kube-system"}
)


def ensure_default_storage_class(
    kubeconfig_path: Path, run: KubectlRun = subprocess.run
) -> None:
    """Make ``arena-gp3``, on the EBS CSI driver the module installs, the cluster's default StorageClass."""
    require_kubectl()
    apply_manifests(
        [
            {
                "apiVersion": "storage.k8s.io/v1",
                "kind": "StorageClass",
                "metadata": {
                    "name": DEFAULT_STORAGE_CLASS,
                    "annotations": {
                        "storageclass.kubernetes.io/is-default-class": "true"
                    },
                },
                "provisioner": EBS_CSI_DRIVER,
                "parameters": {"type": "gp3", "encrypted": "true"},
                # The volume is made in the zone of the node that runs its pod.
                "volumeBindingMode": "WaitForFirstConsumer",
                "allowVolumeExpansion": True,
            }
        ],
        env=kubeconfig_env(kubeconfig_path),
        run=run,
    )


def build_efs_storage_class_manifest(file_system_id: str) -> dict[str, Any]:
    """Return a StorageClass that provisions EFS access points on *file_system_id*."""
    return {
        "apiVersion": "storage.k8s.io/v1",
        "kind": "StorageClass",
        "metadata": {"name": ARENA_SHARED_STORAGE_CLASS},
        "provisioner": "efs.csi.aws.com",
        "parameters": {
            "provisioningMode": "efs-ap",
            "fileSystemId": file_system_id,
            "directoryPerms": "700",
        },
    }


def ensure_efs_storage_class(
    kubeconfig_path: Path,
    file_system_id: str,
    run: KubectlRun = subprocess.run,
) -> None:
    """Create the ``arena-shared`` StorageClass for the EFS CSI controller."""
    require_kubectl()
    apply_manifests(
        [build_efs_storage_class_manifest(file_system_id)],
        env=kubeconfig_env(kubeconfig_path),
        run=run,
    )


def release_volumes(kubeconfig_path: Path, run: KubectlRun = subprocess.run) -> None:
    """Delete what claims the cluster's volumes, and wait for the EBS CSI driver to delete them.

    Terraform doesn't track the volumes, so they would outlive the cluster. A
    namespace of its own goes whole; in a built-in one only the claims go. This
    never stops a destroy: it names the volumes it could not release instead.
    """
    require_kubectl()
    env = kubeconfig_env(kubeconfig_path)
    columns = "custom-columns=NAMESPACE:.metadata.namespace,VOLUME:.spec.volumeName"
    listed = kubectl(
        ["get", "pvc", "--all-namespaces", "--no-headers", "-o", columns],
        env,
        run,
        check=False,
    )
    if listed.returncode != 0:
        click.echo(
            "Could not list the cluster's volume claims, so their EBS volumes may "
            "remain after deletion. Check EC2 for leftover volumes.",
            err=True,
        )
        return
    claims = [line.split() for line in listed.stdout.splitlines() if line.strip()]
    if not claims:
        return
    namespaces = {namespace for namespace, _ in claims}
    volumes = [f"pv/{volume}" for _, volume in claims if volume != "<none>"]
    click.echo(f"Releasing the volumes claimed in {', '.join(sorted(namespaces))}.")
    timeout = ["--timeout", VOLUME_RELEASE_TIMEOUT]
    deletes = [
        ["delete", "pvc", "--all", "--namespace", namespace, "--wait=true", *timeout]
        for namespace in sorted(namespaces & BUILT_IN_NAMESPACES)
    ]
    if own := sorted(namespaces - BUILT_IN_NAMESPACES):
        deletes.append(["delete", "namespace", *own, "--wait=true", *timeout])
    # Every delete runs, even after one fails.
    codes = [kubectl(args, env, run, check=False).returncode for args in deletes]
    released = not any(codes)
    if not volumes:
        return
    if released:
        kubectl(["wait", "--for=delete", *volumes, *timeout], env, run, check=False)
    columns = "custom-columns=DRIVER:.spec.csi.driver,VOLUME:.spec.csi.volumeHandle"
    left = kubectl(
        ["get", *volumes, "--ignore-not-found", "--no-headers", "-o", columns],
        env,
        run,
        check=False,
    ).stdout.splitlines()
    ebs = [
        fields[1]
        for fields in map(str.split, left)
        if len(fields) == 2 and fields[0] == EBS_CSI_DRIVER
    ]
    if ebs:
        click.echo(
            "These EBS volumes were not deleted with the cluster; delete them in "
            f"EC2: {', '.join(ebs)}.",
            err=True,
        )
