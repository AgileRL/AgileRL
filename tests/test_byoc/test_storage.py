# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""The object storage Secret a provisioned cluster's workloads read."""

from __future__ import annotations

from pathlib import Path

import click
import pytest

from agilerl.byoc.provisioning.storage import (
    ensure_storage_secret,
    storage_secret_endpoint_data,
)

from .azure_world import AzureWorld


@pytest.mark.parametrize(
    ("endpoint", "checksums"),
    [
        ("https://storage.googleapis.com", "when_required"),
        ("https://s3.us-east-2.amazonaws.com", None),
        ("https://storage.eu-north1.nebius.cloud", None),
    ],
)
def test_the_storage_secret_turns_off_default_checksums_only_for_gcs(
    endpoint: str, checksums: str | None
) -> None:
    data = storage_secret_endpoint_data(endpoint)

    assert data.get("AWS_REQUEST_CHECKSUM_CALCULATION") == checksums
    assert data.get("AWS_RESPONSE_CHECKSUM_VALIDATION") == checksums


@pytest.mark.parametrize(
    ("access", "secret"), [(None, "secret"), ("id", None), (None, None)]
)
def test_key_based_storage_refuses_missing_keys_before_kubectl(
    subscription: AzureWorld, tmp_path: Path, access: str | None, secret: str | None
) -> None:
    with pytest.raises(click.ClickException, match=r"(?i)key|credential"):
        ensure_storage_secret(
            tmp_path / "config", "storage", access, secret, "https://s3.amazonaws.com"
        )
