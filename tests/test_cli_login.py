# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""``arena login --yes`` (docs/design/cli-command-cleanup.md, promise 39).

Arena is the loopback server of ``test_cli_command_cleanup``; the browser
sign-in is faked, since a real one opens a browser.
"""

from __future__ import annotations

import threading
from collections.abc import Iterator

import pytest

from agilerl import auth
from agilerl.config import store_key, stored_key
from tests.test_cli_command_cleanup import CLI_KEY, FakeArena

CLI_KEYS = "users/me/cli-keys"


@pytest.fixture
def arena() -> Iterator[FakeArena]:
    server = FakeArena()
    # A short poll, so shutdown returns at once.
    thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
    )
    thread.start()
    yield server
    server.shutdown()
    server.server_close()


@pytest.fixture
def signed_in_browser(monkeypatch: pytest.MonkeyPatch) -> None:
    """Browser sign-ins approve at once."""

    class Login:
        def __init__(self, keycloak_url: str) -> None:
            self.keycloak_url = keycloak_url

        def device_login(self, timeout: int) -> dict[str, str]:
            return {"access_token": "access", "refresh_token": "refresh"}

        def end_session(self, refresh_token: str) -> None:
            pass

    monkeypatch.setattr(auth, "KeycloakLogin", Login)


def test_login_yes_with_a_stored_key_makes_a_new_one_without_asking(
    arena: FakeArena, signed_in_browser: None
) -> None:
    """Promise 39."""
    store_key({"token": "old-secret", "id": "01JK0000000000000000000009"}, arena.url)
    # A CreatedKeyView.
    arena.routes[("POST", CLI_KEYS)] = {
        "token": "new-secret",
        "id": CLI_KEY,
        "kind": "user_cli",
        "agentId": None,
        "publicId": "ak_laptop",
        "label": "laptop",
        "secretLastFour": "cret",
        "expiresAt": None,
        "lastUsedAt": None,
        "revokedAt": None,
        "rotatedFromId": None,
        "createdAt": "2026-12-14T10:00:00Z",
    }

    result = arena.cli(
        "login",
        "--label",
        "laptop",
        "--yes",
        api_key=None,
        env={"ARENA_KEYCLOAK_URL": "https://kc.test"},
    )

    assert result.exit_code == 0, result.output
    assert stored_key()["id"] == CLI_KEY


def test_login_with_a_stored_key_asks_naming_cli_keys_revoke(arena: FakeArena) -> None:
    """Promise 52: the already-signed-in question says how to revoke the old key."""
    store_key({"token": "old-secret", "id": "01JK0000000000000000000009"}, arena.url)

    result = arena.cli(
        "login", api_key=None, env={"ARENA_KEYCLOAK_URL": "https://kc.test"}
    )

    assert "arena cli-keys revoke" in " ".join(result.output.split())
