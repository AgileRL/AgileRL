# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""The object storage Secret a provisioned cluster's workloads read."""

from __future__ import annotations

import pytest

from agilerl.byoc.provisioning.storage import storage_secret_endpoint_data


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
