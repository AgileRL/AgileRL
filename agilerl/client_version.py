# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""Client version header Arena reads, and the upgrade signals it sends back."""

from __future__ import annotations

import sys
from functools import cache

import httpx

from agilerl.exceptions import ArenaAPIError
from agilerl.install_commands import DISTRIBUTION, upgrade_hint
from agilerl.models import __version__

CLIENT_VERSION_HEADER = "X-Arena-Client-Version"
CLIENT_UPDATE_HEADER = "X-Arena-Client-Update"
UPGRADE_REQUIRED_ERROR = "client_upgrade_required"


def is_upgrade_required(status_code: int, raw: str) -> bool:
    """Whether a response is Arena refusing this agilerl release.

    :param status_code: HTTP status.
    :param raw: Response body.
    :return: ``True`` for a 426 whose ``error`` is ``client_upgrade_required``.
    """
    if status_code != httpx.codes.UPGRADE_REQUIRED:
        return False
    body = ArenaAPIError._parse_body(raw)
    return body is not None and body.get("error") == UPGRADE_REQUIRED_ERROR


def upgrade_required_message(raw: str) -> str:
    """Arena's message from a 426 body. It already names the pip command.

    :param raw: Response body, ``{"error": ..., "description": ...}``.
    :return: The description, or the body text when it is not an error envelope.
    """
    return ArenaAPIError.from_response_body(raw, status_code=426).detail


def print_update_notice(
    response: httpx.Response, requirement: str = DISTRIBUTION
) -> None:
    """Print one stderr line when Arena names a newer release. Fits an httpx response hook.

    :param response: Arena response.
    :param requirement: What to upgrade, ``agilerl`` with any extras.
    """
    latest = response.headers.get(CLIENT_UPDATE_HEADER, "").strip()
    if latest:
        announce_update(latest, requirement)


@cache
def announce_update(latest: str, requirement: str) -> None:
    """Print the newer-release line. Cached, so it prints once per process.

    :param latest: Newest agilerl release.
    :param requirement: What to upgrade, ``agilerl`` with any extras.
    """
    print(
        f"agilerl {latest} is available (you have {__version__}). "
        f"Run: {upgrade_hint(requirement)}",
        file=sys.stderr,
    )
