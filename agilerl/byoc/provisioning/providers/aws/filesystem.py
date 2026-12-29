# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""The host's volumes: the default gp3 StorageClass, and EFS for the shared file system."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

from agilerl.byoc.provisioning.kubectl import (
    KubectlRun,
    apply_manifests,
    kubeconfig_env,
    require_kubectl,
)

ARENA_SHARED_STORAGE_CLASS = "arena-shared"
# Arena's own name: a StorageClass's provisioner and parameters can't change.
DEFAULT_STORAGE_CLASS = "arena-gp3"
EBS_CSI_DRIVER = "ebs.csi.aws.com"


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
