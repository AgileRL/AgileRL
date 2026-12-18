# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""Browser sign-in through Keycloak: ``arena login`` makes a CLI key with it, and staff-only commands send its token."""

from __future__ import annotations

import json
import logging
import os
import sys
import time
import webbrowser
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from http import HTTPStatus
from typing import Any
from urllib.parse import urlsplit

from keycloak import KeycloakOpenID
from keycloak.exceptions import KeycloakError

from agilerl.exceptions import (
    ArenaAPIError,
    ArenaAuthError,
    ArenaConfigError,
    ArenaTimeoutError,
)

logger = logging.getLogger(__name__)

KEYCLOAK_URL = "https://arena-auth.agilerl.com"
KEYCLOAK_URL_ENV = "ARENA_KEYCLOAK_URL"
REALM = "arena"
CLIENT_ID = "arena-cli"
# Each Arena with the Keycloak that signs its users in; any other needs --keycloak-url.
KEYCLOAK_URLS = {"https://arena.agilerl.com": KEYCLOAK_URL}


def login_server(url: str) -> str:
    """The Arena ``arena login`` signs in to, refusing plain HTTP beyond this machine.

    :param url: ``--base-url``, else ``ARENA_BASE_URL``, else Arena's.
    :return: The URL without a trailing slash.
    :raises ArenaConfigError: For an ``http://`` server that isn't local, or another scheme.
    """
    parts = urlsplit(url)
    local = parts.scheme == "http" and parts.hostname in {
        "localhost",
        "127.0.0.1",
        "::1",
    }
    if parts.scheme != "https" and not local:
        msg = f"Sign in only over https (or http to this machine), not {url}."
        raise ArenaConfigError(msg)
    return url.rstrip("/")


def keycloak_for(base_url: str, explicit: str | None) -> str:
    """The Keycloak that signs users in to *base_url*.

    :param base_url: The Arena signed in to.
    :param explicit: ``--keycloak-url``, else ``ARENA_KEYCLOAK_URL``.
    :return: Its URL.
    :raises ArenaConfigError: When the server isn't one this CLI knows and none was given.
    """
    if explicit:
        return explicit
    if base_url in KEYCLOAK_URLS:
        return KEYCLOAK_URLS[base_url]
    msg = f"Pass --keycloak-url (or set {KEYCLOAK_URL_ENV}) with the Keycloak that signs in to {base_url}."
    raise ArenaConfigError(msg)


class KeycloakLogin:
    """The OAuth 2.0 device authorization flow against Arena's Keycloak."""

    def __init__(self, keycloak_url: str) -> None:
        """Point at Arena's Keycloak realm.

        :param keycloak_url: Keycloak's URL, from :func:`keycloak_for`.
        """
        self.kc = KeycloakOpenID(
            server_url=keycloak_url, realm_name=REALM, client_id=CLIENT_ID
        )

    def device_login(self, timeout: int) -> dict[str, Any]:
        """Open the browser and wait until the user approves the sign-in.

        :param timeout: Seconds to wait for approval.
        :return: Keycloak's token response.
        :raises ArenaTimeoutError: If approval does not come in time.
        :raises ArenaAuthError: If Keycloak refuses the sign-in.
        """
        try:
            device = self.kc.device(scope="openid profile email")
        except KeycloakError as exc:
            msg = f"Could not start the browser sign-in: {exc}"
            raise ArenaAuthError(msg) from exc
        url = device.get(
            "verification_uri_complete", device.get("verification_uri", "")
        )
        interval = device.get("interval", 5)
        print(f"Approve the sign-in in your browser: {url}", file=sys.stderr)
        # The URL is printed, so with no browser the user approves on any device.
        with suppress(webbrowser.Error):
            webbrowser.open(url)
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            time.sleep(interval)
            try:
                return self.kc.token(
                    grant_type="urn:ietf:params:oauth:grant-type:device_code",
                    device_code=device["device_code"],
                )
            except KeycloakError as exc:
                error = keycloak_error(exc)
                if error == "authorization_pending":
                    continue
                if error == "slow_down":
                    interval += 5
                    continue
                if error == "expired_token":
                    msg = "The sign-in expired before it was approved."
                    raise ArenaTimeoutError(msg) from exc
                msg = f"The sign-in failed: {exc}"
                raise ArenaAuthError(msg) from exc
        msg = f"The sign-in was not approved within {timeout}s."
        raise ArenaTimeoutError(msg)

    def end_session(self, refresh_token: str) -> None:
        """End the browser session once the command is done with it.

        :param refresh_token: The session's refresh token.
        """
        try:
            self.kc.logout(refresh_token)
        except KeycloakError:
            # The command is done; the session expires on its own.
            logger.warning("Could not end the sign-in session; it expires on its own.")


@contextmanager
def browser_sign_in(
    base_url: str, keycloak_url: str | None, timeout: int = 300
) -> Iterator[str]:
    """Sign in to *base_url* through the browser for one command, then end the session.

    :param base_url: The Arena signed in to, from :func:`login_server`.
    :param keycloak_url: ``--keycloak-url``; else ``ARENA_KEYCLOAK_URL``, else the one :func:`keycloak_for` knows.
    :param timeout: Seconds to wait for approval.
    :return: The Keycloak access token, to send as the bearer.
    :raises ArenaAuthError: When Arena refuses the token (401): the Keycloak isn't this Arena's, or the token expired.
    """
    url = keycloak_for(base_url, keycloak_url or os.environ.get(KEYCLOAK_URL_ENV))
    keycloak = KeycloakLogin(url)
    tokens = keycloak.device_login(timeout)
    refused = (
        f"{base_url} refused the sign-in from {url}. If that isn't this server's "
        "Keycloak, pass the --keycloak-url that is; otherwise the sign-in expired, so run the command again."
    )
    try:
        with refused_bearer(refused):
            yield tokens["access_token"]
    finally:
        if tokens.get("refresh_token"):
            keycloak.end_session(tokens["refresh_token"])


@contextmanager
def refused_bearer(message: str) -> Iterator[None]:
    """Turn Arena's 401 for the bearer sent in the block into an :class:`ArenaAuthError`; other refusals pass through.

    :param message: What to tell the user: which bearer was refused and how to fix it.
    :raises ArenaAuthError: When Arena refuses the bearer (401).
    """
    try:
        yield
    except ArenaAPIError as exc:
        if exc.status_code != HTTPStatus.UNAUTHORIZED:
            raise
        raise ArenaAuthError(message) from exc


def keycloak_error(exc: KeycloakError) -> str:
    """The ``error`` field of a Keycloak error response.

    :param exc: Keycloak's error.
    :return: The OAuth error code, or ``""``.
    """
    body = exc.response_body
    if isinstance(body, bytes):
        body = body.decode("utf-8", errors="replace")
    try:
        parsed = json.loads(body) if isinstance(body, str) else None
    except ValueError:
        return ""
    return parsed.get("error", "") if isinstance(parsed, dict) else ""
