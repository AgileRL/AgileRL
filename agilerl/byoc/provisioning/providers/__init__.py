# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""Registry of cloud providers that can provision an Arena cluster."""

from __future__ import annotations

from agilerl.byoc.provisioning.providers.base import CloudProvider


def get_provider(name: str) -> CloudProvider:
    """Return the cloud provider named *name*.

    :param name: Provider id from the cluster spec, such as ``nebius``.
    :return: The provider implementation.
    """
    if name == "nebius":
        # Cycle: nebius.provider imports terraform, which imports get_provider.
        from agilerl.byoc.provisioning.providers.nebius.provider import NEBIUS

        return NEBIUS
    if name == "aws":
        # Cycle: aws.provider imports terraform, which imports get_provider.
        from agilerl.byoc.provisioning.providers.aws.provider import AWS

        return AWS
    if name == "azure":
        # Cycle: azure.provider imports terraform, which imports get_provider.
        from agilerl.byoc.provisioning.providers.azure.provider import AZURE

        return AZURE
    if name == "gcp":
        # Cycle: gcp.provider imports terraform, which imports get_provider.
        from agilerl.byoc.provisioning.providers.gcp.provider import GCP

        return GCP
    msg = f"Unsupported cluster provider {name!r}."
    raise ValueError(msg)
