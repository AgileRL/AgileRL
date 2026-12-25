# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""The browser sign-in: Keycloak's device flow (RFC 8628), and a sign-in that lasts one command, whose session ends after and whose refused token names --keycloak-url."""

from __future__ import annotations

import json
import re
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs

import pytest

from agilerl import auth
from agilerl.auth import KeycloakLogin, browser_sign_in
from agilerl.exceptions import ArenaAPIError, ArenaAuthError, ArenaPermissionError

DEVICE_GRANT = "urn:ietf:params:oauth:grant-type:device_code"
DEVICE_CODE = "device-123"
TOKENS = {"access_token": "access", "refresh_token": "refresh", "token_type": "Bearer"}


class StandInKeycloak(BaseHTTPRequestHandler):
    """Answers the device endpoint; the token endpoint is pending once, then grants."""

    polls: list[dict[str, list[str]]]

    def do_POST(self) -> None:
        form = parse_qs(self.rfile.read(int(self.headers["Content-Length"])).decode())
        if self.path.endswith("/auth/device"):
            self.reply(
                200,
                {
                    "device_code": DEVICE_CODE,
                    "user_code": "ABCD-EFGH",
                    "verification_uri_complete": "http://127.0.0.1/device",
                    "interval": 0,
                    "expires_in": 600,
                },
            )
            return
        self.polls.append(form)
        if form.get("grant_type") != [DEVICE_GRANT]:
            body = {
                "error": "invalid_request",
                "error_description": "Missing parameter: username",
            }
            self.reply(401, body)
        elif len(self.polls) == 1:
            self.reply(400, {"error": "authorization_pending"})
        else:
            self.reply(200, TOKENS)

    def reply(self, status: int, body: dict[str, object]) -> None:
        raw = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def log_message(self, *args: object) -> None:
        pass


@pytest.fixture
def keycloak() -> Iterator[tuple[str, list[dict[str, list[str]]]]]:
    polls: list[dict[str, list[str]]] = []
    handler = type("Handler", (StandInKeycloak,), {"polls": polls})
    server = HTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
    ).start()
    yield f"http://127.0.0.1:{server.server_address[1]}", polls
    server.shutdown()


def test_device_login_polls_with_the_device_code_grant_until_approved(
    keycloak: tuple[str, list[dict[str, list[str]]]],
) -> None:
    url, polls = keycloak

    tokens = KeycloakLogin(url).device_login(timeout=30)

    assert tokens["access_token"] == "access"
    assert [poll["device_code"] for poll in polls] == [[DEVICE_CODE], [DEVICE_CODE]]


@pytest.fixture
def ended(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Sign-ins approve at once; returns the refresh tokens whose sessions ended."""
    sessions: list[str] = []

    class Login:
        def __init__(self, keycloak_url: str) -> None:
            self.keycloak_url = keycloak_url

        def device_login(self, timeout: int) -> dict[str, str]:
            return {"access_token": "access", "refresh_token": "refresh"}

        def end_session(self, refresh_token: str) -> None:
            sessions.append(refresh_token)

    monkeypatch.setattr(auth, "KeycloakLogin", Login)
    return sessions


def test_the_session_ends_after_the_command(ended: list[str]) -> None:
    with browser_sign_in("https://arena.test", "https://kc.test") as token:
        assert token == "access"
        assert ended == []

    assert ended == ["refresh"]


def test_a_refused_token_names_the_keycloak_to_fix(ended: list[str]) -> None:
    refused = ArenaAPIError("Invalid token.", status_code=401)
    with (
        pytest.raises(
            ArenaAuthError, match=re.escape("rejected the sign-in from https://kc.test")
        ),
        browser_sign_in("https://arena.test", "https://kc.test"),
    ):
        raise refused

    assert ended == ["refresh"]


def test_other_refusals_pass_through(ended: list[str]) -> None:
    forbidden = ArenaPermissionError("Staff only.", status_code=403)
    with (
        pytest.raises(ArenaPermissionError),
        browser_sign_in("https://arena.test", "https://kc.test"),
    ):
        raise forbidden

    assert ended == ["refresh"]
