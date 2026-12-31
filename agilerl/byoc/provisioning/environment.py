# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""The environment of the cloud tools the CLI runs."""

from __future__ import annotations

import os
from collections.abc import Mapping

# What the AWS CLI and SDKs read the caller's identity from. AWS refuses a key
# signed with another identity's session token.
AWS_IDENTITY_VARIABLES = frozenset(
    {
        "AWS_ACCESS_KEY_ID",
        "AWS_SECRET_ACCESS_KEY",
        "AWS_SESSION_TOKEN",
        "AWS_SECURITY_TOKEN",
        "AWS_CREDENTIAL_EXPIRATION",
        "AWS_PROFILE",
        "AWS_DEFAULT_PROFILE",
    }
)


def access_key_environ(access_key: Mapping[str, str]) -> dict[str, str]:
    """Return this process's environment with *access_key* as its only AWS identity.

    :param access_key: ``AWS_ACCESS_KEY_ID`` and ``AWS_SECRET_ACCESS_KEY``.
    :return: The environment for a subprocess.
    """
    ours = {k: v for k, v in os.environ.items() if k not in AWS_IDENTITY_VARIABLES}
    return {**ours, **access_key}
