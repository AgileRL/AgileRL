# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""This release's version, the header Arena reads it from, and Arena's upgrade signal."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

from agilerl.install_commands import DISTRIBUTION

try:
    __version__ = version(DISTRIBUTION)
except PackageNotFoundError:  # A source checkout that was never installed.
    __version__ = "0+unknown"

# Oldest release Arena's api accepts: agilerl 3.0.0 and 3.1.0 on PyPI are the V1 CLI,
# and 3.2.0 is the first V2 CLI. Equal to MIN_CLIENT in the api's client_version.rs.
MIN_CLIENT = "3.2.0"
CLIENT_VERSION_HEADER = "X-Arena-Client-Version"
UPGRADE_REQUIRED_ERROR = "client_upgrade_required"
