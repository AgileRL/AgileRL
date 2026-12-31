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

# 3.6.0 is the first release that understands aws.arena_single_zone at cluster creation.
# Equal to MIN_CLIENT in platform/crates/api/src/client_version.rs.
MIN_CLIENT = "3.6.0"
CLIENT_VERSION_HEADER = "X-Arena-Client-Version"
UPGRADE_REQUIRED_ERROR = "client_upgrade_required"
