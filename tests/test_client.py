# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""Tests for arena.client — _TokenStore and ArenaClient."""

from __future__ import annotations

import json
import logging
import os
import re
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import httpx
import pytest
from pydantic import ValidationError

from agilerl.auth import ArenaOAuth2
from agilerl.client import EXTERNAL_USER_ID_HEADER, ArenaClient, _TokenStore
from agilerl.client_version import (
    CLIENT_UPDATE_HEADER,
    CLIENT_VERSION_HEADER,
    announce_update,
)
from agilerl.exceptions import (
    ArenaAPIError,
    ArenaAuthError,
    ArenaConfigError,
    ArenaFileNotFoundError,
    ArenaInferenceError,
    ArenaTrainingError,
    ArenaValidationError,
)
from agilerl.models import MANIFEST_REGISTRY, __version__
from agilerl.models.manifest import warn_once
from agilerl.models.model_info import (
    STATUS_PREVIEW,
    SUPPORTED_MODEL_INFO,
    ModelInfo,
)
from agilerl.output import StreamRichRenderer
from agilerl.stream import NDJsonStream


def _jwt_with_exp(exp: int) -> str:
    import base64

    def seg(obj: dict) -> str:
        raw = json.dumps(obj, separators=(",", ":")).encode()
        return base64.urlsafe_b64encode(raw).decode().rstrip("=")

    return f"{seg({'alg': 'none'})}.{seg({'exp': exp})}.x"


def _mock_ndjson_stream(result: dict | None = None) -> MagicMock:
    """Create a mock NDJsonStream with a preset collect() result."""
    mock = MagicMock(spec=NDJsonStream)
    mock.collect.return_value = result or {}
    mock.result = result
    mock.__enter__ = MagicMock(return_value=mock)
    mock.__exit__ = MagicMock(return_value=False)
    return mock


def _grpo_manifest(hub_id: str) -> dict:
    """A minimal GRPO manifest fine-tuning ``hub_id``."""
    return {
        "algorithm": {"name": "GRPO", "group_size": 4, "batch_size": 2},
        "environment": {
            "env_type": "rollout",
            "dataset": "openai/gsm8k",
            "reward_file_path": "s3://rewards/reward.py",
            "prompt_template": {"user_0": "{question}"},
        },
        "network": {
            "pretrained_model_name_or_path": hub_id,
            "max_context_length": 1024,
        },
        "training": {"max_steps": 100},
        "replay_buffer": {"kind": "llm"},
    }


class TestTokenStore:
    def test_defaults_are_none(self):
        store = _TokenStore()
        assert store.access_token is None
        assert store.refresh_token is None

    def test_repr_no_tokens(self):
        store = _TokenStore()
        assert repr(store) == "_TokenStore(access=False, refresh=False)"

    def test_repr_with_tokens(self):
        store = _TokenStore(access_token="a", refresh_token="r")
        assert repr(store) == "_TokenStore(access=True, refresh=True)"

    def test_repr_partial(self):
        store = _TokenStore(access_token="a")
        assert repr(store) == "_TokenStore(access=True, refresh=False)"

    def test_clear(self):
        store = _TokenStore(access_token="a", refresh_token="r")
        store.clear()
        assert store.access_token is None
        assert store.refresh_token is None


ARENA_SECRET_ENV = ("ARENA_API_KEY", "ARENA_ORG_KEY", "ARENA_EXTERNAL_USER_ID")


def _env_without_arena_secrets() -> dict[str, str]:
    return {k: v for k, v in os.environ.items() if k not in ARENA_SECRET_ENV}


@pytest.fixture
def api_key_client():
    """ArenaClient with a static API key (no OAuth, no session restore)."""
    with patch("agilerl.auth.KeycloakOpenID"):
        return ArenaClient(api_key="test-key")


@pytest.fixture
def token_client():
    """ArenaClient with OAuth tokens pre-loaded (no API key)."""
    with patch.dict(os.environ, _env_without_arena_secrets(), clear=True):
        with patch("agilerl.auth.KeycloakOpenID"):
            with patch.object(ArenaClient, "_try_restore_session"):
                client = ArenaClient()
    client._tokens.access_token = "tok_access"
    client._tokens.refresh_token = "tok_refresh"
    return client


@pytest.fixture
def unauthenticated_client():
    """ArenaClient with no credentials at all."""
    with patch.dict(os.environ, _env_without_arena_secrets(), clear=True):
        with patch("agilerl.auth.KeycloakOpenID"):
            with patch.object(ArenaClient, "_try_restore_session"):
                client = ArenaClient()
    return client


class TestArenaClientInit:
    @patch("agilerl.auth.KeycloakOpenID")
    def test_with_explicit_api_key(self, mock_keycloak):
        client = ArenaClient(api_key="my-key")
        assert client._api_key == "my-key"
        assert client.is_authenticated

    @patch("agilerl.auth.KeycloakOpenID")
    def test_with_env_var(self, mock_keycloak):
        with patch.dict(os.environ, {"ARENA_API_KEY": "env-key"}):
            client = ArenaClient()
        assert client._api_key == "env-key"

    @patch("agilerl.auth.KeycloakOpenID")
    def test_with_org_key_and_external_user_id(self, mock_keycloak):
        client = ArenaClient(
            org_key="arena_org_secret",
            external_user_id="partner-user-1",
        )
        assert client._org_key == "arena_org_secret"
        assert client._external_user_id == "partner-user-1"
        assert client.is_authenticated

    @patch("agilerl.auth.KeycloakOpenID")
    def test_org_key_from_env(self, mock_keycloak):
        with patch.dict(
            os.environ,
            {
                "ARENA_ORG_KEY": "arena_org_env",
                "ARENA_EXTERNAL_USER_ID": "ext-1",
            },
        ):
            client = ArenaClient()
        assert client._org_key == "arena_org_env"
        assert client._external_user_id == "ext-1"

    @patch("agilerl.auth.KeycloakOpenID")
    def test_org_key_without_external_user_id_raises(self, mock_keycloak):
        with pytest.raises(ArenaAuthError, match="must be set together"):
            ArenaClient(org_key="arena_org_secret")

    @patch("agilerl.auth.KeycloakOpenID")
    def test_external_user_id_without_org_key_raises(self, mock_keycloak):
        with pytest.raises(ArenaAuthError, match="must be set together"):
            ArenaClient(external_user_id="partner-user-1")

    @patch("agilerl.auth.KeycloakOpenID")
    def test_without_key_calls_restore_session(self, mock_keycloak):
        with patch.dict(os.environ, {}, clear=False):
            env = os.environ.copy()
            env.pop("ARENA_API_KEY", None)
            with patch.dict(os.environ, env, clear=True):
                with patch.object(ArenaClient, "_try_restore_session") as mock_restore:
                    ArenaClient()
                mock_restore.assert_called_once()

    @patch("agilerl.auth.KeycloakOpenID")
    def test_http_client_config(self, mock_keycloak):
        client = ArenaClient(api_key="k", request_timeout=60)
        assert client._request_timeout == 60
        assert client._upload_timeout == 300  # default

    @patch("agilerl.auth.KeycloakOpenID")
    def test_base_url_env_override(self, mock_keycloak):
        with patch.dict(os.environ, {"ARENA_BASE_URL": "https://arena.example.com/"}):
            client = ArenaClient(api_key="k")
        assert client._base_url == "https://arena.example.com"


class TestArenaClientConfigure:
    def setup_method(self):
        self._orig_url = ArenaClient.BASE_URL
        self._orig_override = ArenaClient._BASE_URL_OVERRIDE

    def teardown_method(self):
        ArenaClient.BASE_URL = self._orig_url
        ArenaClient._BASE_URL_OVERRIDE = self._orig_override

    @patch("agilerl.auth.ArenaOAuth2.configure")
    @patch("agilerl.auth.KeycloakOpenID")
    def test_configured_base_url_beats_env(self, mock_keycloak, mock_oauth_cfg):
        """``arena --base-url`` must win over an exported ARENA_BASE_URL."""
        ArenaClient.configure(base_url="http://localhost:3011/")
        with patch.dict(
            os.environ, {"ARENA_BASE_URL": "https://arena-dev.example.com"}
        ):
            client = ArenaClient(api_key="k")
        assert client._base_url == "http://localhost:3011"

    @patch("agilerl.auth.ArenaOAuth2.configure")
    def test_overrides_base_url(self, mock_oauth_cfg):
        result = ArenaClient.configure(base_url="http://localhost:3001")
        assert ArenaClient.BASE_URL == "http://localhost:3001"
        assert result is ArenaClient

    @patch("agilerl.auth.ArenaOAuth2.configure")
    def test_delegates_to_oauth_configure(self, mock_oauth_cfg):
        ArenaClient.configure(
            keycloak_url="http://kc:8080",
            realm="test",
            client_id="cli",
        )
        mock_oauth_cfg.assert_called_once_with(
            keycloak_url="http://kc:8080",
            realm="test",
            client_id="cli",
        )

    @patch("agilerl.auth.ArenaOAuth2.configure")
    def test_none_base_url_keeps_original(self, mock_oauth_cfg):
        orig = ArenaClient.BASE_URL
        ArenaClient.configure(base_url=None)
        assert orig == ArenaClient.BASE_URL


DEV_ISSUER = "https://arena-dev-auth.example.com/realms/arena"


def _jwt(claims: dict) -> str:
    import base64

    def seg(obj: dict) -> str:
        raw = json.dumps(obj, separators=(",", ":")).encode()
        return base64.urlsafe_b64encode(raw).decode().rstrip("=")

    return f"{seg({'alg': 'none'})}.{seg(claims)}.x"


class TestArenaClientLogin:
    def test_login_stores_tokens(self, unauthenticated_client):
        client = unauthenticated_client
        tokens = {"access_token": "at", "refresh_token": "rt"}
        client._auth.device_login = MagicMock(return_value=tokens)

        client.login(timeout=60)
        assert client._tokens.access_token == "at"
        assert client._tokens.refresh_token == "rt"
        client._auth.device_login.assert_called_once_with(timeout=60)

    def test_login_signs_in_even_when_saved_login_is_valid(
        self, unauthenticated_client
    ):
        client = unauthenticated_client
        client._tokens.access_token = _jwt_with_exp(int(time.time()) + 3600)
        client._tokens.refresh_token = "rt"
        client._auth.device_login = MagicMock(
            return_value={"access_token": "new_at", "refresh_token": "new_rt"}
        )

        client.login()

        assert client._tokens.access_token == "new_at"
        assert client._tokens.refresh_token == "new_rt"

    def test_login_ends_saved_session_at_its_own_keycloak(
        self, unauthenticated_client, credentials_path
    ):
        # Arrange
        client = unauthenticated_client
        credentials_path.write_text(
            json.dumps(
                {
                    "access_token": "old_at",
                    "refresh_token": "old_rt",
                    "issuer": DEV_ISSUER,
                }
            ),
            encoding="utf-8",
        )
        client._auth.device_login = MagicMock(
            return_value={"access_token": "new_at", "refresh_token": "new_rt"}
        )
        client._auth.end_session = MagicMock()

        # Act
        client.login()

        # Assert
        client._auth.end_session.assert_called_once_with("old_rt", DEV_ISSUER)
        assert client._tokens.refresh_token == "new_rt"

    def test_login_reports_signed_in_user(self, unauthenticated_client, caplog):
        client = unauthenticated_client
        client._auth.device_login = MagicMock(
            return_value={
                "access_token": _jwt({"email": "a@example.com"}),
                "refresh_token": "rt",
            }
        )

        with caplog.at_level(logging.INFO, logger="agilerl.client"):
            client.login()

        assert "Logged in to Arena as a@example.com" in caplog.text

    def test_login_with_api_key_warns_and_signs_in(self, api_key_client, caplog):
        client = api_key_client
        client._auth.device_login = MagicMock(
            return_value={"access_token": "new_at", "refresh_token": "new_rt"}
        )

        with caplog.at_level(logging.WARNING, logger="agilerl.client"):
            client.login()

        assert client._api_key is None
        assert client._tokens.access_token == "new_at"
        assert "An API key is set" in caplog.text

    def test_login_keeps_api_key_when_sign_in_fails(self, api_key_client):
        client = api_key_client
        client._saved_login_issuer = DEV_ISSUER
        client._auth.device_login = MagicMock(side_effect=ArenaAuthError("timed out"))

        with pytest.raises(ArenaAuthError, match="timed out"):
            client.login()

        assert client._api_key == "test-key"
        assert client._saved_login_issuer == DEV_ISSUER
        assert client._tokens.access_token is None

    def test_login_clears_saved_issuer(self, unauthenticated_client):
        client = unauthenticated_client
        client._saved_login_issuer = DEV_ISSUER
        client._auth.device_login = MagicMock(
            return_value={"access_token": "new_at", "refresh_token": "new_rt"}
        )

        client.login()

        assert client._saved_login_issuer is None
        assert client._tokens.access_token == "new_at"

    def test_login_noop_with_org_key(self):
        with patch("agilerl.auth.KeycloakOpenID"):
            client = ArenaClient(
                org_key="arena_org_secret",
                external_user_id="partner-user-1",
            )
        client._auth.device_login = MagicMock()
        client.login()
        client._auth.device_login.assert_not_called()

    @patch("agilerl.client.load_credentials")
    @patch("agilerl.auth.KeycloakOpenID")
    def test_restore_session_proactively_refreshes_expired_jwt(
        self, mock_keycloak, mock_load_credentials
    ):
        past = int(time.time()) - 120
        mock_load_credentials.return_value = {
            "access_token": _jwt_with_exp(past),
            "refresh_token": "stored_rt",
        }
        with patch.object(ArenaOAuth2, "refresh_access_token") as mock_refresh:
            mock_refresh.return_value = {
                "access_token": "refreshed_at",
                "refresh_token": "refreshed_rt",
            }
            env = {k: v for k, v in os.environ.items() if k != "ARENA_API_KEY"}
            with patch.dict(os.environ, env, clear=True):
                client = ArenaClient()
        mock_refresh.assert_called_once_with("stored_rt")
        assert client._tokens.access_token == "refreshed_at"
        assert client._tokens.refresh_token == "refreshed_rt"

    def test_proactively_refresh_updates_tokens(self, token_client):
        client = token_client
        client._tokens.access_token = _jwt_with_exp(int(time.time()) - 120)
        client._auth.refresh_access_token = MagicMock(
            return_value={"access_token": "new_at", "refresh_token": "new_rt"}
        )
        client._proactively_refresh_oauth()
        assert client._tokens.access_token == "new_at"
        assert client._tokens.refresh_token == "new_rt"

    def test_proactively_refresh_skips_valid_token(self, token_client):
        client = token_client
        client._tokens.access_token = _jwt_with_exp(int(time.time()) + 3600)
        client._auth.refresh_access_token = MagicMock()
        client._proactively_refresh_oauth()
        client._auth.refresh_access_token.assert_not_called()

    def test_proactively_refresh_ignores_auth_error(self, token_client):
        client = token_client
        expired = _jwt_with_exp(int(time.time()) - 120)
        client._tokens.access_token = expired
        client._auth.refresh_access_token = MagicMock(side_effect=ArenaAuthError("bad"))
        client._proactively_refresh_oauth()
        assert client._tokens.access_token == expired

    def test_proactively_refresh_skips_when_api_key_set(self):
        with patch("agilerl.auth.KeycloakOpenID"):
            client = ArenaClient(api_key="test-key")
        client._auth.refresh_access_token = MagicMock()
        client._proactively_refresh_oauth()
        client._auth.refresh_access_token.assert_not_called()


class TestArenaClientRestoreSession:
    def _client(self) -> ArenaClient:
        with patch.dict(os.environ, _env_without_arena_secrets(), clear=True):
            with patch("agilerl.auth.KeycloakOpenID"):
                return ArenaClient()

    def test_loads_saved_login_for_this_keycloak(self, credentials_path):
        issuer = ArenaOAuth2().issuer
        credentials_path.write_text(
            json.dumps({"access_token": "at", "refresh_token": "rt", "issuer": issuer}),
            encoding="utf-8",
        )

        client = self._client()

        assert client._tokens.refresh_token == "rt"

    def test_ignores_saved_login_for_other_keycloak(self, credentials_path):
        credentials_path.write_text(
            json.dumps(
                {"access_token": "at", "refresh_token": "rt", "issuer": DEV_ISSUER}
            ),
            encoding="utf-8",
        )

        client = self._client()

        assert client._tokens.access_token is None
        assert client._tokens.refresh_token is None

    def test_request_names_the_other_keycloak(self, credentials_path):
        credentials_path.write_text(
            json.dumps(
                {"access_token": "at", "refresh_token": "rt", "issuer": DEV_ISSUER}
            ),
            encoding="utf-8",
        )
        client = self._client()

        with pytest.raises(
            ArenaAuthError, match=f"saved Arena login is for {re.escape(DEV_ISSUER)}"
        ):
            client._send("GET", "/api/cli/v1/me")

    def test_api_key_leaves_other_keycloak_login_unloaded(self, credentials_path):
        credentials_path.write_text(
            json.dumps(
                {"access_token": "at", "refresh_token": "rt", "issuer": DEV_ISSUER}
            ),
            encoding="utf-8",
        )

        with patch("agilerl.auth.KeycloakOpenID"):
            client = ArenaClient(api_key="test-key")

        assert client._api_key == "test-key"
        assert client._tokens.access_token is None
        assert client._tokens.refresh_token is None
        assert client._saved_login_issuer == DEV_ISSUER

    def test_api_key_loads_login_for_this_keycloak(self, credentials_path):
        issuer = ArenaOAuth2().issuer
        credentials_path.write_text(
            json.dumps({"access_token": "at", "refresh_token": "rt", "issuer": issuer}),
            encoding="utf-8",
        )

        with patch("agilerl.auth.KeycloakOpenID"):
            client = ArenaClient(api_key="test-key")

        assert client._api_key == "test-key"
        assert client._tokens.refresh_token == "rt"
        assert client._saved_login_issuer is None

    def test_rejected_api_key_does_not_send_other_keycloak_token(
        self, credentials_path
    ):
        credentials_path.write_text(
            json.dumps(
                {
                    "access_token": "dev_at",
                    "refresh_token": "dev_rt",
                    "issuer": DEV_ISSUER,
                }
            ),
            encoding="utf-8",
        )
        with patch("agilerl.auth.KeycloakOpenID"):
            client = ArenaClient(api_key="test-key")
        client._auth.refresh_access_token = MagicMock()
        mock_resp = MagicMock()
        mock_resp.status_code = 401
        mock_resp.is_success = False
        mock_resp.text = "Unauthorized"
        client._http.request = MagicMock(return_value=mock_resp)

        with pytest.raises(ArenaAuthError, match="Invalid API key"):
            client._request("GET", "/api/test")

        assert client._http.request.call_count == 1
        client._auth.refresh_access_token.assert_not_called()
        assert client._api_key == "test-key"
        assert client._tokens.refresh_token is None


class TestArenaClientLogout:
    def test_logout_revokes_and_clears(self, token_client):
        client = token_client
        client._auth.revoke = MagicMock()

        client.logout()
        client._auth.revoke.assert_called_once_with("tok_refresh", None)
        assert client._tokens.access_token is None
        assert client._tokens.refresh_token is None

    def test_logout_revokes_saved_login_for_other_keycloak(
        self, unauthenticated_client, credentials_path
    ):
        client = unauthenticated_client
        credentials_path.write_text(
            json.dumps(
                {"access_token": "at", "refresh_token": "rt", "issuer": DEV_ISSUER}
            ),
            encoding="utf-8",
        )
        client._auth.revoke = MagicMock()

        client.logout()

        client._auth.revoke.assert_called_once_with("rt", DEV_ISSUER)

    def test_logout_without_refresh_token(self, unauthenticated_client):
        client = unauthenticated_client
        client._tokens.access_token = "at"
        client._auth.revoke = MagicMock()

        client.logout()
        client._auth.revoke.assert_not_called()
        assert client._tokens.access_token is None

    def test_logout_clears_saved_issuer(self, unauthenticated_client):
        client = unauthenticated_client
        client._saved_login_issuer = DEV_ISSUER
        client._tokens.refresh_token = "rt"
        client._auth.revoke = MagicMock()

        client.logout()

        assert client._saved_login_issuer is None
        assert client._tokens.refresh_token is None

    def test_logout_clears_saved_issuer_without_a_session(self, unauthenticated_client):
        client = unauthenticated_client
        client._saved_login_issuer = DEV_ISSUER

        client.logout()

        assert client._saved_login_issuer is None


class TestIsAuthenticated:
    def test_true_with_api_key(self, api_key_client):
        assert api_key_client.is_authenticated is True

    def test_true_with_access_token(self, token_client):
        assert token_client.is_authenticated is True

    def test_true_with_org_key(self):
        with patch("agilerl.auth.KeycloakOpenID"):
            client = ArenaClient(
                org_key="arena_org_secret",
                external_user_id="partner-user-1",
            )
        assert client.is_authenticated is True

    def test_false_with_nothing(self, unauthenticated_client):
        assert unauthenticated_client.is_authenticated is False


class TestUserMethods:
    def test_get_current_user(self, api_key_client):
        api_key_client._request = MagicMock(return_value={"email": "a@b.com"})
        assert api_key_client.get_current_user() == {"email": "a@b.com"}

    def test_get_user_credits(self, api_key_client):
        api_key_client._request = MagicMock(return_value=100)
        assert api_key_client.get_user_credits() == 100

    def test_get_credit_balance(self, api_key_client):
        api_key_client._request = MagicMock(return_value={"balance": 5})
        assert api_key_client.get_credit_balance() == {"balance": 5}
        api_key_client._request.assert_called_once_with(
            "GET", "/api/credit-usages/balance"
        )

    def test_get_credit_ledger_sends_only_set_filters(self, api_key_client):
        api_key_client._request = MagicMock(return_value=[])
        assert api_key_client.get_credit_ledger(deployment_id=329) == []
        api_key_client._request.assert_called_once_with(
            "GET", "/api/credit-usages/ledger", params={"deployment_id": 329}
        )


class TestSetStreamHandler:
    def test_default_handler_is_none(self, api_key_client):
        assert api_key_client._stream_handler is None

    def test_set_handler(self, api_key_client):
        handler = MagicMock()
        api_key_client.set_stream_handler(handler)
        assert api_key_client._stream_handler is handler

    def test_clear_handler(self, api_key_client):
        api_key_client.set_stream_handler(lambda event: None)
        api_key_client.set_stream_handler(None)
        assert api_key_client._stream_handler is None


class TestAuthHeaders:
    def test_api_key_header(self, api_key_client):
        headers = api_key_client._auth_headers()
        assert headers == {"Authorization": "Bearer test-key"}

    def test_token_header(self, token_client):
        headers = token_client._auth_headers()
        assert headers == {"Authorization": "Bearer tok_access"}

    def test_org_key_headers(self):
        with patch("agilerl.auth.KeycloakOpenID"):
            client = ArenaClient(
                org_key="arena_org_secret",
                external_user_id="partner-user-1",
            )

        headers = client._auth_headers()

        assert headers == {
            "Authorization": "Bearer arena_org_secret",
            EXTERNAL_USER_ID_HEADER: "partner-user-1",
        }

    def test_org_key_headers_on_request(self):
        with patch("agilerl.auth.KeycloakOpenID"):
            client = ArenaClient(
                org_key="arena_org_secret",
                external_user_id="partner-user-1",
            )
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.is_success = True
        mock_resp.headers = {"content-type": "application/json"}
        mock_resp.json.return_value = {"ok": True}
        client._http.request = MagicMock(return_value=mock_resp)

        client._request("GET", "/api/cli/v1/models")

        sent = client._http.request.call_args.kwargs["headers"]
        assert sent["Authorization"] == "Bearer arena_org_secret"
        assert sent[EXTERNAL_USER_ID_HEADER] == "partner-user-1"

    def test_no_auth_raises(self, unauthenticated_client):
        with pytest.raises(ArenaAuthError, match="not been authenticated"):
            unauthenticated_client._auth_headers()


class TestRequest:
    def test_successful_json_response(self, api_key_client):
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.is_success = True
        mock_resp.headers = {"content-type": "application/json"}
        mock_resp.json.return_value = {"result": "ok"}

        api_key_client._http.request = MagicMock(return_value=mock_resp)
        result = api_key_client._request("GET", "/api/test")
        assert result == {"result": "ok"}

    def test_unwraps_cli_envelope(self, api_key_client):
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.is_success = True
        mock_resp.headers = {"content-type": "application/json"}
        mock_resp.json.return_value = {
            "ok": True,
            "data": {"MyEnv": {"v1": {"validated": True}}},
        }

        api_key_client._http.request = MagicMock(return_value=mock_resp)
        result = api_key_client._request("GET", "/api/cli/v1/environments")
        assert result == {"MyEnv": {"v1": {"validated": True}}}

    def test_does_not_unwrap_without_ok_true(self, api_key_client):
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.is_success = True
        mock_resp.headers = {"content-type": "application/json"}
        mock_resp.json.return_value = {"ok": False, "data": "should stay"}

        api_key_client._http.request = MagicMock(return_value=mock_resp)
        result = api_key_client._request("GET", "/api/test")
        assert result == {"ok": False, "data": "should stay"}

    def test_successful_text_response(self, api_key_client):
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.is_success = True
        mock_resp.headers = {"content-type": "text/plain"}
        mock_resp.text = "plain text"

        api_key_client._http.request = MagicMock(return_value=mock_resp)
        result = api_key_client._request("GET", "/api/test")
        assert result == "plain text"

    def test_network_error_raises_api_error(self, api_key_client):
        api_key_client._http.request = MagicMock(
            side_effect=httpx.ConnectError("refused")
        )
        with pytest.raises(ArenaAPIError) as exc_info:
            api_key_client._request("GET", "/api/test")
        assert exc_info.value.status_code == 0
        assert "Network error" in exc_info.value.detail

    def test_401_with_refresh_retries(self, token_client):
        first_resp = MagicMock()
        first_resp.status_code = 401
        first_resp.is_success = False

        second_resp = MagicMock()
        second_resp.status_code = 200
        second_resp.is_success = True
        second_resp.headers = {"content-type": "application/json"}
        second_resp.json.return_value = {"ok": True}

        token_client._http.request = MagicMock(side_effect=[first_resp, second_resp])
        token_client._auth.refresh_access_token = MagicMock(
            return_value={"access_token": "new_at", "refresh_token": "new_rt"}
        )

        result = token_client._request("GET", "/api/test")
        assert result == {"ok": True}
        assert token_client._tokens.access_token == "new_at"
        assert token_client._http.request.call_count == 2

    @pytest.mark.parametrize(
        ("retry_after", "expected_wait"),
        [("2", 2), ("0", 1), ("120", 60)],
    )
    def test_429_retries_after_the_server_delay(
        self, api_key_client, monkeypatch, retry_after: str, expected_wait: int
    ):
        limited = MagicMock()
        limited.status_code = 429
        limited.is_success = False
        limited.headers = {"Retry-After": retry_after}
        limited.text = "Rate limit exceeded"
        ok = MagicMock()
        ok.status_code = 200
        ok.is_success = True
        ok.headers = {"content-type": "application/json"}
        ok.json.return_value = {"ok": True}
        api_key_client._http.request = MagicMock(side_effect=[limited, ok])
        slept: list[int] = []
        monkeypatch.setattr("agilerl.client.time.sleep", slept.append)

        result = api_key_client._request("GET", "/api/test")

        assert result == {"ok": True}
        assert slept == [expected_wait]

    def test_429_raises_when_the_limit_persists(self, api_key_client, monkeypatch):
        limited = MagicMock()
        limited.status_code = 429
        limited.is_success = False
        limited.headers = {}
        limited.text = "Rate limit exceeded"
        api_key_client._http.request = MagicMock(return_value=limited)
        monkeypatch.setattr("agilerl.client.time.sleep", lambda _seconds: None)

        with pytest.raises(ArenaAPIError, match="Rate limit exceeded") as exc_info:
            api_key_client._request("GET", "/api/test")

        assert exc_info.value.status_code == 429
        assert api_key_client._http.request.call_count == 6

    def test_410_classic_rl_gone_reads_as_its_description(self, api_key_client):
        description = (
            "Classic RL is no longer supported in Arena. Use the open-source "
            "AgileRL v2 release: https://github.com/AgileRL/AgileRL/releases/tag/v2.67.0"
        )
        gone = httpx.Response(
            410, json={"error": "classic_rl_gone", "description": description}
        )
        api_key_client._http.request = MagicMock(return_value=gone)

        with pytest.raises(ArenaAPIError) as exc_info:
            api_key_client._request("POST", "/api/cli/v1/experiments/jobs/submit")

        assert exc_info.value.status_code == 410
        assert exc_info.value.detail == description
        assert str(exc_info.value) == f"TrainingError (410): {description}"

    def test_default_timeout_defers_to_client_default(self, api_key_client):
        """timeout=None must not disable timeouts (httpx semantics)."""
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.is_success = True
        mock_resp.headers = {"content-type": "application/json"}
        mock_resp.json.return_value = {}

        api_key_client._http.request = MagicMock(return_value=mock_resp)
        api_key_client._request("GET", "/api/test")
        timeout = api_key_client._http.request.call_args.kwargs["timeout"]
        assert timeout is httpx.USE_CLIENT_DEFAULT

    def test_explicit_timeout_is_forwarded(self, api_key_client):
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.is_success = True

        api_key_client._http.request = MagicMock(return_value=mock_resp)
        api_key_client._send("GET", "/api/test", timeout=77)
        assert api_key_client._http.request.call_args.kwargs["timeout"] == 77

    def test_stream_disables_read_timeout(self, api_key_client):
        """Streaming requests must not bound the idle gap between NDJSON chunks.

        Slow server-side work (installing requirements, building images) goes
        silent without emitting an event; a fixed read timeout aborts it with
        httpx.ReadTimeout. Connect/write/pool stay bounded to the given value.
        """
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.is_success = True

        built_request = MagicMock()
        api_key_client._http.build_request = MagicMock(return_value=built_request)
        api_key_client._http.send = MagicMock(return_value=mock_resp)

        api_key_client._send("POST", "/api/stream", stream=True, timeout=300)

        timeout = api_key_client._http.build_request.call_args.kwargs["timeout"]
        assert isinstance(timeout, httpx.Timeout)
        assert timeout.read is None
        assert timeout.connect == 300
        assert timeout.write == 300

    def test_401_after_retry_raises_auth_error(self, token_client):
        mock_resp = MagicMock()
        mock_resp.status_code = 401
        mock_resp.is_success = False
        mock_resp.text = "Unauthorized"

        token_client._http.request = MagicMock(return_value=mock_resp)
        token_client._auth.refresh_access_token = MagicMock(
            return_value={"access_token": "new_at"}
        )

        with pytest.raises(ArenaAuthError, match="Session expired"):
            token_client._request("GET", "/api/test")

    def test_401_without_refresh_token_raises(self, api_key_client):
        api_key_client._api_key = None
        api_key_client._tokens.access_token = "at"
        api_key_client._tokens.refresh_token = None

        mock_resp = MagicMock()
        mock_resp.status_code = 401
        mock_resp.is_success = False
        mock_resp.text = "Unauthorized"

        api_key_client._http.request = MagicMock(return_value=mock_resp)
        with pytest.raises(ArenaAuthError, match="Session expired"):
            api_key_client._request("GET", "/api/test")

    def test_401_invalid_api_key_raises(self, api_key_client):
        api_key_client._tokens.access_token = None
        api_key_client._tokens.refresh_token = None

        mock_resp = MagicMock()
        mock_resp.status_code = 401
        mock_resp.is_success = False
        mock_resp.text = "Unauthorized"

        api_key_client._http.request = MagicMock(return_value=mock_resp)
        with pytest.raises(ArenaAuthError, match="Invalid API key"):
            api_key_client._request("GET", "/api/test")

    def test_401_invalid_org_key_raises(self):
        with patch("agilerl.auth.KeycloakOpenID"):
            client = ArenaClient(
                org_key="arena_org_secret",
                external_user_id="partner-user-1",
            )
        client._tokens.access_token = "oauth_at"
        client._tokens.refresh_token = "oauth_rt"
        mock_resp = MagicMock()
        mock_resp.status_code = 401
        mock_resp.is_success = False
        mock_resp.text = "Unauthorized"
        client._http.request = MagicMock(return_value=mock_resp)

        with pytest.raises(ArenaAuthError, match="Invalid organisation key"):
            client._request("GET", "/api/test")

        assert client._http.request.call_count == 1

    def test_401_api_key_falls_back_to_oauth_credentials(self, api_key_client):
        api_key_client._tokens.access_token = "oauth_at"
        api_key_client._tokens.refresh_token = "oauth_rt"

        first_resp = MagicMock()
        first_resp.status_code = 401
        first_resp.is_success = False
        first_resp.text = "Unauthorized"

        second_resp = MagicMock()
        second_resp.status_code = 200
        second_resp.is_success = True
        second_resp.headers = {"content-type": "application/json"}
        second_resp.json.return_value = {"ok": True}

        api_key_client._http.request = MagicMock(side_effect=[first_resp, second_resp])
        result = api_key_client._request("GET", "/api/test")

        assert result == {"ok": True}
        assert api_key_client._api_key is None
        assert api_key_client._http.request.call_count == 2

    def test_request_raw_returns_bytes_and_headers(self, api_key_client):
        mock_resp = MagicMock()
        mock_resp.content = b"csv,data"
        mock_resp.headers = {
            "content-type": "text/csv",
            "content-disposition": 'attachment; filename="m.csv"',
        }
        api_key_client._send = MagicMock(return_value=mock_resp)

        payload, content_type, disposition = api_key_client._request_raw(
            "GET", "/api/metrics"
        )
        assert payload == b"csv,data"
        assert content_type == "text/csv"
        assert disposition == 'attachment; filename="m.csv"'

    def test_non_success_raises_api_error(self, api_key_client):
        mock_resp = MagicMock()
        mock_resp.status_code = 500
        mock_resp.is_success = False
        mock_resp.text = "Internal Server Error"

        api_key_client._http.request = MagicMock(return_value=mock_resp)
        with pytest.raises(ArenaAPIError) as exc_info:
            api_key_client._request("GET", "/api/test")
        assert exc_info.value.status_code == 500

    def test_includes_auth_headers(self, api_key_client):
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.is_success = True
        mock_resp.headers = {"content-type": "application/json"}
        mock_resp.json.return_value = {}

        api_key_client._http.request = MagicMock(return_value=mock_resp)
        api_key_client._request("POST", "/api/test", json={"data": 1})

        call_kwargs = api_key_client._http.request.call_args
        headers = call_kwargs.kwargs.get("headers") or call_kwargs[1].get("headers", {})
        assert "Authorization" in headers


class TestEnvironmentListMethods:
    def test_list_environments(self, api_key_client):
        api_key_client._request = MagicMock(
            return_value={"MyEnv": {"v1": {"validated": True}}}
        )
        result = api_key_client.list_environments()
        api_key_client._request.assert_called_once_with(
            "GET",
            "/api/cli/v1/environments",
            params={"name": None, "include_arena": False},
        )
        assert "MyEnv" in result

    def test_environment_exists(self, api_key_client):
        api_key_client._request = MagicMock(return_value={"exists": True})
        assert api_key_client.environment_exists("CartPole-v1", "v1") is True

    def test_list_environment_entrypoints(self, api_key_client):
        payload = {
            "entrypoints": ["main:MyEnv", "alt:AltEnv"],
            "version": "v2",
        }
        api_key_client._request = MagicMock(return_value=payload)
        result = api_key_client.list_environment_entrypoints("MyEnv", version="v2")
        api_key_client._request.assert_called_once_with(
            "GET",
            "/api/cli/v1/environments/entrypoints",
            params={"name": "MyEnv", "version": "v2"},
        )
        assert result == payload

    def test_environment_exists_is_registered_key(self, api_key_client):
        api_key_client._request = MagicMock(return_value={"is_registered": False})
        assert api_key_client.environment_exists("MyEnv", "v1") is False

    def test_environment_exists_non_dict_response(self, api_key_client):
        api_key_client._request = MagicMock(return_value=True)
        with pytest.raises(AttributeError):
            api_key_client.environment_exists("MyEnv", "v1")


class TestValidateEnvironment:
    def test_name_is_required(self, api_key_client):
        # ``name`` is mandatory and is never inferred from ``source``.
        with pytest.raises(TypeError):
            api_key_client.validate_environment()

    def test_no_source_collects_by_default(self, api_key_client):
        mock_stream = _mock_ndjson_stream({"valid": True})
        api_key_client._open_stream = MagicMock(return_value=mock_stream)
        result = api_key_client.validate_environment(name="MyEnv", version="v1")
        api_key_client._open_stream.assert_called_once_with(
            "POST",
            "/api/cli/v1/environments/validate",
            json={"name": "MyEnv", "version": "v1", "do_rollouts": False},
            timeout=api_key_client._upload_timeout,
        )
        mock_stream.collect.assert_called_once()
        assert result == {"valid": True}

    def test_source_file_calls_create_and_validate(self, api_key_client, tmp_path):
        archive = tmp_path / "env.tar.gz"
        archive.write_bytes(b"fake")
        cfg = tmp_path / "env_config.yaml"
        cfg.write_text("key: val")
        reqs = tmp_path / "requirements.txt"
        reqs.write_text("numpy")

        mock_stream = _mock_ndjson_stream({"status": "ok"})
        api_key_client._open_stream = MagicMock(return_value=mock_stream)
        result = api_key_client.validate_environment(
            name="MyEnv",
            version="v1",
            source=archive,
            env_config=cfg,
            requirements=reqs,
        )
        call_args = api_key_client._open_stream.call_args
        assert call_args[0] == ("POST", "/api/cli/v1/environments/create-and-validate")
        assert "files" in call_args[1]
        assert "data" in call_args[1]
        assert call_args[1]["data"]["name"] == "MyEnv"
        mock_stream.collect.assert_called_once()
        assert result == {"status": "ok"}

    def test_source_directory_calls_create_and_validate(self, api_key_client, tmp_path):
        env_dir = tmp_path / "my_env"
        env_dir.mkdir()
        (env_dir / "env.py").write_text("class MyEnv: pass")
        cfg = tmp_path / "env_config.yaml"
        cfg.write_text("key: val")
        reqs = tmp_path / "requirements.txt"
        reqs.write_text("numpy")

        mock_stream = _mock_ndjson_stream({"status": "ok"})
        api_key_client._open_stream = MagicMock(return_value=mock_stream)
        result = api_key_client.validate_environment(
            name="MyEnv",
            version="v1",
            source=env_dir,
            env_config=cfg,
            requirements=reqs,
        )
        call_args = api_key_client._open_stream.call_args
        assert call_args[0] == ("POST", "/api/cli/v1/environments/create-and-validate")
        file_tuple = call_args[1]["files"]["file"]
        assert file_tuple[0] == "my_env.tar.gz"
        # Path sources are streamed from disk (open handle, closed after send)
        assert not isinstance(file_tuple[1], bytes)
        assert file_tuple[1].closed
        mock_stream.collect.assert_called_once()
        assert result == {"status": "ok"}

    def test_source_bytes_calls_create_and_validate(self, api_key_client, tmp_path):
        cfg = tmp_path / "env_config.yaml"
        cfg.write_text("key: val")
        reqs = tmp_path / "requirements.txt"
        reqs.write_text("numpy")

        mock_stream = _mock_ndjson_stream({"status": "ok"})
        api_key_client._open_stream = MagicMock(return_value=mock_stream)
        result = api_key_client.validate_environment(
            name="MyEnv",
            version="v1",
            source=b"raw-archive-bytes",
            env_config=cfg,
            requirements=reqs,
        )
        call_args = api_key_client._open_stream.call_args
        file_tuple = call_args[1]["files"]["file"]
        assert file_tuple[0] == "environment.tar.gz"
        assert file_tuple[1] == b"raw-archive-bytes"
        mock_stream.collect.assert_called_once()
        assert result == {"status": "ok"}

    def test_source_without_config_sends_empty_defaults(self, api_key_client, tmp_path):
        archive = tmp_path / "env.tar.gz"
        archive.write_bytes(b"fake")

        mock_stream = _mock_ndjson_stream({"status": "ok"})
        api_key_client._open_stream = MagicMock(return_value=mock_stream)
        api_key_client.validate_environment(name="MyEnv", source=archive)
        call_args = api_key_client._open_stream.call_args
        files = call_args[1]["files"]
        assert files["env_config"] == ("env_config.yaml", b"", "application/x-yaml")
        assert files["requirements"] == ("requirements.txt", b"", "text/plain")

    def test_source_missing_path_raises(self, api_key_client):
        with pytest.raises(ArenaFileNotFoundError, match="not found"):
            api_key_client.validate_environment(
                name="MyEnv",
                source="/nonexistent/path.tar.gz",
                env_config="/nonexistent/config.yaml",
                requirements="/nonexistent/reqs.txt",
            )

    def test_create_and_validate_missing_env_config(self, api_key_client, tmp_path):
        archive = tmp_path / "env.tar.gz"
        archive.write_bytes(b"fake")
        with pytest.raises(ArenaFileNotFoundError, match="Upload file not found"):
            api_key_client.validate_environment(
                name="MyEnv",
                version="v1",
                source=archive,
                env_config=tmp_path / "missing.yaml",
            )

    def test_create_and_validate_missing_requirements(self, api_key_client, tmp_path):
        archive = tmp_path / "env.tar.gz"
        archive.write_bytes(b"fake")
        with pytest.raises(ArenaFileNotFoundError, match="Upload file not found"):
            api_key_client.validate_environment(
                name="MyEnv",
                version="v1",
                source=archive,
                requirements=tmp_path / "missing.txt",
            )

    def test_directory_autodetects_sidecar_files(self, api_key_client, tmp_path):
        env_dir = tmp_path / "my_env"
        env_dir.mkdir()
        (env_dir / "env.py").write_text("class MyEnv: pass")
        (env_dir / "requirements.txt").write_text("numpy")
        (env_dir / "env_config.yaml").write_text("key: val")

        mock_stream = _mock_ndjson_stream({"status": "ok"})
        api_key_client._open_stream = MagicMock(return_value=mock_stream)
        # Neither requirements nor env_config passed explicitly.
        api_key_client.validate_environment(name="MyEnv", source=env_dir)
        files = api_key_client._open_stream.call_args[1]["files"]
        # Real files were uploaded, not the empty placeholders (which are bytes).
        assert files["requirements"][0] == "requirements.txt"
        assert not isinstance(files["requirements"][1], bytes)
        assert files["env_config"][0] == "env_config.yaml"
        assert files["env_config"][2] == "application/x-yaml"
        assert not isinstance(files["env_config"][1], bytes)

    def test_directory_autodetects_json_env_config(self, api_key_client, tmp_path):
        env_dir = tmp_path / "my_env"
        env_dir.mkdir()
        (env_dir / "env.py").write_text("class MyEnv: pass")
        (env_dir / "env_config.json").write_text("{}")

        mock_stream = _mock_ndjson_stream({"status": "ok"})
        api_key_client._open_stream = MagicMock(return_value=mock_stream)
        api_key_client.validate_environment(name="MyEnv", source=env_dir)
        files = api_key_client._open_stream.call_args[1]["files"]
        assert files["env_config"][0] == "env_config.json"
        assert files["env_config"][2] == "application/json"

    def test_explicit_args_override_directory_sidecars(self, api_key_client, tmp_path):
        env_dir = tmp_path / "my_env"
        env_dir.mkdir()
        (env_dir / "env.py").write_text("x = 1")
        (env_dir / "requirements.txt").write_text("numpy")
        explicit = tmp_path / "explicit-reqs.txt"
        explicit.write_text("torch")

        mock_stream = _mock_ndjson_stream({"status": "ok"})
        api_key_client._open_stream = MagicMock(return_value=mock_stream)
        api_key_client.validate_environment(
            name="MyEnv", source=env_dir, requirements=explicit
        )
        files = api_key_client._open_stream.call_args[1]["files"]
        assert files["requirements"][0] == "explicit-reqs.txt"


class TestDefaultProjectConfig:
    def test_read_config_missing_file(self):
        with patch.object(ArenaClient, "CONFIG_FILE", Path("/nonexistent/config.json")):
            assert ArenaClient._read_config() == {}

    def test_read_config_invalid_json(self, tmp_path):
        config_file = tmp_path / "config.json"
        config_file.write_text("{not json", encoding="utf-8")
        with patch.object(ArenaClient, "CONFIG_FILE", config_file):
            assert ArenaClient._read_config() == {}

    def test_get_default_project(self, api_key_client, tmp_path):
        config_file = tmp_path / "config.json"
        config_file.write_text(
            json.dumps({"default_project": "CoreRL"}), encoding="utf-8"
        )
        with patch.object(ArenaClient, "CONFIG_FILE", config_file):
            assert api_key_client.get_default_project() == "CoreRL"

    def test_set_default_project_persists(self, api_key_client, tmp_path):
        config_file = tmp_path / "config.json"
        with patch.object(ArenaClient, "CONFIG_FILE", config_file):
            with patch.object(ArenaClient, "CONFIG_DIR", tmp_path):
                api_key_client.list_projects = MagicMock(
                    return_value=[
                        {"name": "CoreRL", "type": "Classic RL", "description": ""}
                    ]
                )
                api_key_client.set_default_project("CoreRL")
        assert json.loads(config_file.read_text())["default_project"] == "CoreRL"

    def test_set_default_project_unknown_raises(self, api_key_client):
        api_key_client.list_projects = MagicMock(return_value=[])
        with pytest.raises(ArenaConfigError, match="not found"):
            api_key_client.set_default_project("Missing")


class TestResolveProject:
    def test_explicit_project_returned(self, api_key_client):
        assert api_key_client._resolve_project("explicit") == "explicit"

    def test_falls_back_to_default(self, api_key_client):
        with patch.object(
            api_key_client, "get_default_project", return_value="my-default"
        ):
            assert api_key_client._resolve_project(None) == "my-default"

    def test_list_experiments_raises_config_error_when_no_project(self, api_key_client):
        with patch.object(api_key_client, "get_default_project", return_value=None):
            with pytest.raises(ArenaConfigError, match="No project specified"):
                api_key_client.list_experiments(project=None)


class TestStopExperiment:
    def test_posts_cli_stop_by_name(self, api_key_client):
        api_key_client._request = MagicMock(return_value="Ok")
        with patch.object(api_key_client, "get_default_project", return_value=None):
            api_key_client.stop_experiment("my-exp")
        api_key_client._request.assert_called_once_with(
            "POST",
            "/api/cli/v1/experiments/jobs/stop",
            json={"experiment_name": "my-exp"},
        )

    def test_sends_explicit_project(self, api_key_client):
        api_key_client._request = MagicMock(return_value="Ok")
        api_key_client.stop_experiment("my-exp", project="proj")
        api_key_client._request.assert_called_once_with(
            "POST",
            "/api/cli/v1/experiments/jobs/stop",
            json={"experiment_name": "my-exp", "project": "proj"},
        )

    def test_unique_name_ignores_the_default_project(self, api_key_client):
        api_key_client._request = MagicMock(return_value="Ok")
        with patch.object(
            api_key_client, "get_default_project", return_value="stale-default"
        ):
            api_key_client.stop_experiment("my-exp")
        api_key_client._request.assert_called_once_with(
            "POST",
            "/api/cli/v1/experiments/jobs/stop",
            json={"experiment_name": "my-exp"},
        )


# ---------------------------------------------------------------------------


class TestContextManager:
    def test_enter_returns_self(self, api_key_client):
        assert api_key_client.__enter__() is api_key_client

    def test_exit_closes(self, api_key_client):
        api_key_client._http = MagicMock()
        api_key_client.__exit__(None, None, None)
        api_key_client._http.close.assert_called_once()

    def test_close(self, api_key_client):
        api_key_client._http = MagicMock()
        api_key_client.close()
        api_key_client._http.close.assert_called_once()


class TestRepr:
    def test_authenticated_repr(self, api_key_client):
        r = repr(api_key_client)
        assert "authenticated" in r
        assert "unauthenticated" not in r

    def test_unauthenticated_repr(self, unauthenticated_client):
        r = repr(unauthenticated_client)
        assert "unauthenticated" in r


class TestTryRestoreSession:
    @patch("agilerl.auth.KeycloakOpenID")
    def test_restores_from_credentials(self, mock_keycloak, tmp_path):
        cred_file = tmp_path / "creds.json"
        cred_file.write_text(
            json.dumps({"access_token": "saved_at", "refresh_token": "saved_rt"}),
            encoding="utf-8",
        )

        from agilerl.auth import ArenaOAuth2

        orig = ArenaOAuth2.CREDENTIALS_FILE
        try:
            ArenaOAuth2.CREDENTIALS_FILE = cred_file
            with patch.dict(os.environ, {}, clear=False):
                env = os.environ.copy()
                env.pop("ARENA_API_KEY", None)
                with patch.dict(os.environ, env, clear=True):
                    client = ArenaClient()
            assert client._tokens.access_token == "saved_at"
            assert client._tokens.refresh_token == "saved_rt"
        finally:
            ArenaOAuth2.CREDENTIALS_FILE = orig

    @patch("agilerl.auth.KeycloakOpenID")
    def test_restores_access_token_only(self, mock_keycloak, tmp_path):
        """Credentials file with access_token but no refresh_token."""
        cred_file = tmp_path / "creds.json"
        cred_file.write_text(
            json.dumps({"access_token": "at_only"}),
            encoding="utf-8",
        )

        from agilerl.auth import ArenaOAuth2

        orig = ArenaOAuth2.CREDENTIALS_FILE
        try:
            ArenaOAuth2.CREDENTIALS_FILE = cred_file
            with patch.dict(os.environ, {}, clear=False):
                env = os.environ.copy()
                env.pop("ARENA_API_KEY", None)
                with patch.dict(os.environ, env, clear=True):
                    client = ArenaClient()
            assert client._tokens.access_token == "at_only"
            assert client._tokens.refresh_token is None
        finally:
            ArenaOAuth2.CREDENTIALS_FILE = orig


class TestValidateEnvironmentParams:
    def test_forwards_version_and_entrypoint(self, api_key_client):
        mock_stream = _mock_ndjson_stream()
        api_key_client._open_stream = MagicMock(return_value=mock_stream)
        api_key_client.validate_environment(
            name="MyEnv",
            version="v2",
            entrypoint="my_env:make",
        )
        call_kwargs = api_key_client._open_stream.call_args[1]
        payload = call_kwargs["json"]
        assert payload["version"] == "v2"
        assert payload["entrypoint"] == "my_env:make"

    def test_create_sends_a_single_agent_language_based_env(
        self, api_key_client, tmp_path
    ):
        # Arrange
        archive = tmp_path / "env.tar.gz"
        archive.write_bytes(b"fake")
        mock_stream = _mock_ndjson_stream()
        api_key_client._open_stream = MagicMock(return_value=mock_stream)

        # Act
        api_key_client.validate_environment(name="MyEnv", source=archive)

        # Assert
        data = api_key_client._open_stream.call_args[1]["data"]
        assert data["language_based"] == "true"
        assert data["multi_agent"] == "false"

    def test_create_forwards_entrypoint(self, api_key_client, tmp_path):
        archive = tmp_path / "env.tar.gz"
        archive.write_bytes(b"fake")

        mock_stream = _mock_ndjson_stream()
        api_key_client._open_stream = MagicMock(return_value=mock_stream)
        api_key_client.validate_environment(
            name="MyEnv",
            source=archive,
            entrypoint="my_env:make",
        )
        call_kwargs = api_key_client._open_stream.call_args[1]
        assert call_kwargs["data"]["entrypoint"] == "my_env:make"

    def test_create_forwards_description(self, api_key_client, tmp_path):
        archive = tmp_path / "env.tar.gz"
        archive.write_bytes(b"fake")
        cfg = tmp_path / "env_config.yaml"
        cfg.write_text("key: val")
        reqs = tmp_path / "requirements.txt"
        reqs.write_text("numpy")

        mock_stream = _mock_ndjson_stream()
        api_key_client._open_stream = MagicMock(return_value=mock_stream)
        api_key_client.validate_environment(
            name="MyEnv",
            source=archive,
            env_config=cfg,
            requirements=reqs,
            description="A test environment",
        )
        call_kwargs = api_key_client._open_stream.call_args[1]
        assert call_kwargs["data"]["description"] == "A test environment"

    def test_create_omits_description_when_none(self, api_key_client, tmp_path):
        archive = tmp_path / "env.tar.gz"
        archive.write_bytes(b"fake")
        cfg = tmp_path / "env_config.yaml"
        cfg.write_text("key: val")
        reqs = tmp_path / "requirements.txt"
        reqs.write_text("numpy")

        mock_stream = _mock_ndjson_stream()
        api_key_client._open_stream = MagicMock(return_value=mock_stream)
        api_key_client.validate_environment(
            name="MyEnv",
            source=archive,
            env_config=cfg,
            requirements=reqs,
        )
        call_kwargs = api_key_client._open_stream.call_args[1]
        assert "description" not in call_kwargs["data"]


class TestCliV1EndpointPaths:
    @patch("builtins.input", return_value="y")
    def test_delete_environment_uses_cli_v1_path(self, mock_input, api_key_client):
        api_key_client.list_environments = MagicMock(
            return_value={"MyEnv": {"v1": {"validated": True}}}
        )
        api_key_client._request = MagicMock(return_value={"deleted": True})
        result = api_key_client.delete_environment(name="MyEnv", version="v1")
        assert result == {"deleted": True}
        api_key_client._request.assert_called_once_with(
            "DELETE",
            "/api/cli/v1/environments/delete",
            json={"name": "MyEnv", "version": "v1"},
        )


class TestOpenStream:
    def test_verbose_creates_renderer_with_error_map(self, api_key_client):
        """Verbose client creates a StreamRichRenderer with the correct error_cls."""
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.is_success = True
        api_key_client._http.build_request = MagicMock(return_value=MagicMock())
        api_key_client._http.send = MagicMock(return_value=mock_resp)

        stream = api_key_client._open_stream(
            "POST", "/api/cli/v1/environments/validate"
        )

        assert isinstance(stream, NDJsonStream)
        assert isinstance(stream._renderer, StreamRichRenderer)
        assert stream._renderer._error_cls is ArenaValidationError
        assert stream._handler is not None

    def test_verbose_training_path_uses_training_error(self, api_key_client):
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.is_success = True
        api_key_client._http.build_request = MagicMock(return_value=MagicMock())
        api_key_client._http.send = MagicMock(return_value=mock_resp)

        stream = api_key_client._open_stream(
            "POST", "/api/cli/v1/experiments/jobs/submit"
        )

        assert stream._renderer._error_cls is ArenaTrainingError

    def test_verbose_unmapped_path_uses_generic_error(self, api_key_client):
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.is_success = True
        api_key_client._http.build_request = MagicMock(return_value=MagicMock())
        api_key_client._http.send = MagicMock(return_value=mock_resp)

        stream = api_key_client._open_stream("GET", "/api/some/other/path")

        assert stream._renderer._error_cls is ArenaAPIError

    def test_custom_stream_handler_bypasses_renderer(self, api_key_client):
        """When set_stream_handler is used, _open_stream uses that handler."""
        custom = MagicMock()
        api_key_client.set_stream_handler(custom)

        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.is_success = True
        api_key_client._http.build_request = MagicMock(return_value=MagicMock())
        api_key_client._http.send = MagicMock(return_value=mock_resp)

        stream = api_key_client._open_stream(
            "POST", "/api/cli/v1/environments/validate"
        )

        assert stream._handler is custom
        assert stream._renderer is None

    def test_non_verbose_no_handler_no_renderer(self):
        """verbose=False means no renderer and no handler (unless custom set)."""
        with patch("agilerl.auth.KeycloakOpenID"):
            client = ArenaClient(api_key="test-key", verbose=False)

        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.is_success = True
        client._http.build_request = MagicMock(return_value=MagicMock())
        client._http.send = MagicMock(return_value=mock_resp)

        stream = client._open_stream("POST", "/api/cli/v1/environments/validate")

        assert stream._handler is None
        assert stream._renderer is None


class TestSendStreaming:
    def test_success_returns_raw_response(self, api_key_client):
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.is_success = True
        api_key_client._http.build_request = MagicMock(return_value=MagicMock())
        api_key_client._http.send = MagicMock(return_value=mock_resp)

        resp = api_key_client._send("POST", "/api/test", stream=True)
        assert resp is mock_resp
        mock_resp.read.assert_not_called()

    def test_401_closes_stream_then_retries(self, token_client):
        first_resp = MagicMock()
        first_resp.status_code = 401
        first_resp.is_success = False

        second_resp = MagicMock()
        second_resp.status_code = 200
        second_resp.is_success = True

        request_mock = MagicMock()
        token_client._http.build_request = MagicMock(return_value=request_mock)
        token_client._http.send = MagicMock(side_effect=[first_resp, second_resp])
        token_client._auth.refresh_access_token = MagicMock(
            return_value={"access_token": "new_at", "refresh_token": "new_rt"}
        )

        resp = token_client._send("POST", "/api/test", stream=True)
        first_resp.close.assert_called_once()
        assert resp is second_resp
        assert token_client._tokens.access_token == "new_at"

    def test_401_after_retry_reads_body_raises(self, token_client):
        mock_resp = MagicMock()
        mock_resp.status_code = 401
        mock_resp.is_success = False
        mock_resp.read.return_value = b"Session expired"

        request_mock = MagicMock()
        token_client._http.build_request = MagicMock(return_value=request_mock)
        token_client._http.send = MagicMock(return_value=mock_resp)
        token_client._auth.refresh_access_token = MagicMock(
            return_value={"access_token": "new_at"}
        )

        with pytest.raises(ArenaAuthError, match="Session expired"):
            token_client._send("POST", "/api/test", stream=True)

    def test_non_success_on_validation_path_raises_validation_error(
        self, api_key_client
    ):
        mock_resp = MagicMock()
        mock_resp.status_code = 422
        mock_resp.is_success = False
        mock_resp.read.return_value = b'{"detail": "Bad environment"}'

        api_key_client._http.build_request = MagicMock(return_value=MagicMock())
        api_key_client._http.send = MagicMock(return_value=mock_resp)

        with pytest.raises(ArenaValidationError):
            api_key_client._send(
                "POST",
                "/api/cli/v1/environments/validate",
                stream=True,
            )

    def test_non_success_on_unmapped_path_raises_generic(self, api_key_client):
        mock_resp = MagicMock()
        mock_resp.status_code = 500
        mock_resp.is_success = False
        mock_resp.read.return_value = b'{"message": "Server error"}'

        api_key_client._http.build_request = MagicMock(return_value=MagicMock())
        api_key_client._http.send = MagicMock(return_value=mock_resp)

        with pytest.raises(ArenaAPIError) as exc_info:
            api_key_client._send("POST", "/api/other", stream=True)
        assert exc_info.value.status_code == 500

    def test_network_error_raises_api_error(self, api_key_client):
        api_key_client._http.build_request = MagicMock(return_value=MagicMock())
        api_key_client._http.send = MagicMock(side_effect=httpx.ConnectError("refused"))

        with pytest.raises(ArenaAPIError) as exc_info:
            api_key_client._send("POST", "/api/test", stream=True)
        assert exc_info.value.status_code == 0
        assert "Network error" in exc_info.value.detail


class TestDeleteEnvironmentMultiVersion:
    def test_delete_no_versions_found(self, api_key_client):
        api_key_client.list_environments = MagicMock(return_value={"MyEnv": {}})
        result = api_key_client.delete_environment(name="MyEnv")
        assert result is None

    def test_delete_unknown_version_returns_none(self, api_key_client):
        api_key_client.list_environments = MagicMock(
            return_value={"MyEnv": {"v1": {"validated": True}}}
        )
        result = api_key_client.delete_environment(name="MyEnv", version="v9")
        assert result is None

    @patch("builtins.input", return_value="n")
    def test_delete_aborted_by_user(self, mock_input, api_key_client):
        api_key_client.list_environments = MagicMock(
            return_value={"MyEnv": {"v1": {"validated": True}}}
        )
        api_key_client._request = MagicMock()
        result = api_key_client.delete_environment(name="MyEnv", version="v1")
        assert result is None
        api_key_client._request.assert_not_called()

    @patch("builtins.input", return_value="n")
    def test_delete_all_versions_aborted(self, mock_input, api_key_client):
        api_key_client.list_environments = MagicMock(
            return_value={"MyEnv": {"v1": {}, "v2": {}}}
        )
        api_key_client._request = MagicMock()
        result = api_key_client.delete_environment(name="MyEnv")
        assert result is None
        api_key_client._request.assert_not_called()

    @patch("builtins.input", return_value="y")
    def test_delete_specific_version(self, mock_input, api_key_client):
        api_key_client.list_environments = MagicMock(
            return_value={"MyEnv": {"v1": {"validated": True}}}
        )
        api_key_client._request = MagicMock(return_value={"versions": ["v1"]})
        result = api_key_client.delete_environment(name="MyEnv", version="v1")
        api_key_client._request.assert_called_once_with(
            "DELETE",
            "/api/cli/v1/environments/delete",
            json={"name": "MyEnv", "version": "v1"},
        )
        assert result == {"versions": ["v1"]}


class TestDuplicateEnvironmentVersion:
    def test_calls_request_with_correct_payload(self, api_key_client):
        api_key_client._request = MagicMock(
            return_value={"source_version": "v1", "duplicated": True}
        )
        result = api_key_client.duplicate_environment_version(
            name="MyEnv", new_version="v2", version="v1"
        )
        api_key_client._request.assert_called_once_with(
            "POST",
            "/api/cli/v1/environments/duplicate",
            json={"name": "MyEnv", "new_version_name": "v2", "version": "v1"},
        )
        assert result == {"source_version": "v1", "duplicated": True}

    def test_version_none_uses_latest(self, api_key_client):
        api_key_client._request = MagicMock(return_value={"source_version": "v1"})
        api_key_client.duplicate_environment_version(name="Env", new_version="v3")
        payload = api_key_client._request.call_args[1]["json"]
        assert payload["version"] is None


def _dqn_manifest() -> dict:
    return {
        "algorithm": {"name": "DQN", "lr": 0.001},
        "environment": {"name": "LunarLander-v3", "num_envs": 8},
        "training": {"max_steps": 1000},
    }


def _hpo_manifest() -> dict:
    manifest = _grpo_manifest("Qwen/Qwen3.5-4B")
    manifest["training"] = {"max_steps": 100, "hpo": True}
    manifest["mutation"] = {"probabilities": {"no_mut": 0.5, "rl_hp_mut": 0.5}}
    return manifest


class TestArenaClientSubmitChecks:
    def test_manifest_without_hpo_is_submitted(self, api_key_client):
        manifest = _hpo_manifest()
        manifest["training"]["hpo"] = False
        del manifest["mutation"]
        api_key_client._open_stream = MagicMock(
            return_value=_mock_ndjson_stream({"job_id": 2})
        )

        result = api_key_client.submit_experiment(manifest=manifest, project="proj")

        assert result == {"job_id": 2}

    @pytest.mark.parametrize("method", ["submit_experiment", "quote_experiment"])
    def test_local_rubric_path_without_a_reward_file_is_rejected(
        self, api_key_client, method
    ):
        # Arrange
        manifest = _grpo_manifest("Qwen/Qwen3.5-4B")
        manifest["environment"]["reward_file_path"] = "reward.py"
        api_key_client._open_stream = MagicMock()

        # Act
        with pytest.raises(ArenaValidationError) as raised:
            getattr(api_key_client, method)(manifest=manifest, project="proj")

        # Assert
        assert raised.value.detail == (
            "environment.rubric_file_path names a local file (reward.py); "
            "upload it with the submit."
        )
        assert raised.value.sdk_hint == (
            "Pass reward_file='reward.py', or set rubric_file_path to an s3:// URI."
        )
        assert raised.value.cli_hint == (
            "Add --reward-file reward.py, or set rubric_file_path to an s3:// URI."
        )
        api_key_client._open_stream.assert_not_called()

    def test_hpo_manifest_is_rejected_before_any_request(self, api_key_client):
        api_key_client._open_stream = MagicMock()

        with pytest.raises(
            ArenaValidationError,
            match=r"training\.hpo, mutation: HPO and populations aren't available",
        ):
            api_key_client.submit_experiment(manifest=_hpo_manifest(), project="proj")

        api_key_client._open_stream.assert_not_called()

    def test_each_arena_failure_keeps_its_own_message(self, api_key_client):
        # Arrange
        api_key_client._open_stream = MagicMock()
        manifest = _hpo_manifest()
        manifest["algorithm"]["batch_size"] = 3

        # Act
        with pytest.raises(ArenaValidationError) as raised:
            api_key_client.submit_experiment(manifest=manifest, project="proj")

        # Assert
        message = str(raised.value)
        assert "training.hpo, mutation: HPO and populations aren't available" in message
        assert "algorithm.batch_size: must be a power of 2" in message
        api_key_client._open_stream.assert_not_called()

    def test_arena_chosen_field_is_rejected_before_any_request(self, api_key_client):
        api_key_client._open_stream = MagicMock()
        manifest = _hpo_manifest()
        manifest["training"] = {"max_steps": 100, "rollout_version_stamp": "publish"}
        del manifest["mutation"]

        with pytest.raises(
            ArenaValidationError,
            match=r"training\.rollout_version_stamp: Arena chooses this field",
        ):
            api_key_client.submit_experiment(manifest=manifest, project="proj")

        api_key_client._open_stream.assert_not_called()

    def test_classic_rl_manifest_is_rejected_before_any_request(self, api_key_client):
        api_key_client._open_stream = MagicMock()

        with pytest.raises(
            ArenaValidationError,
            match=r"algorithm\.name: Classic RL is no longer supported in Arena",
        ):
            api_key_client.submit_experiment(manifest=_dqn_manifest(), project="proj")

        api_key_client._open_stream.assert_not_called()

    def test_llm_population_is_rejected_before_any_request(self, api_key_client):
        api_key_client._open_stream = MagicMock()
        manifest = {
            "algorithm": {"name": "GRPO", "group_size": 4, "batch_size": 2},
            "environment": {
                "env_type": "rollout",
                "dataset": "openai/gsm8k",
                "reward_file_path": "reward.py",
                "prompt_template": {"user_0": "{question}"},
            },
            "network": {
                "pretrained_model_name_or_path": "Qwen/Qwen2.5-0.5B-Instruct",
                "max_context_length": 1024,
            },
            "training": {"max_steps": 100, "pop_size": 2},
        }

        with pytest.raises(
            ArenaValidationError,
            match=r"training\.pop_size: HPO and populations aren't available",
        ):
            api_key_client.submit_experiment(manifest=manifest, project="proj")

        api_key_client._open_stream.assert_not_called()


QUOTE = {
    "resource_id": "h100-80-8x",
    "resource_name": "NVIDIA H100 80GB x8",
    "gpu_type": "h100-80",
    "num_gpus": 8,
    "num_nodes": 1,
    "hourly_cost": 25.6,
    "max_steps": 1000,
    "step_seconds": 36.0,
    "estimated_hours": 11.25,
    "estimated_cost": 288.0,
}


def _quote_transport(
    client: ArenaClient, handler: Callable[[httpx.Request], httpx.Response]
) -> None:
    """Send *client*'s requests to *handler* instead of the network."""
    client._http = httpx.Client(
        base_url=client._base_url, transport=httpx.MockTransport(handler)
    )


def _ndjson(*events: dict) -> str:
    return "".join(json.dumps(event) + "\n" for event in events)


def _validated_grpo(mock_validated: MagicMock) -> None:
    mock_validated.return_value.to_payload.return_value = {"algorithm": "GRPO"}
    mock_validated.return_value.training.hpo = False
    mock_validated.return_value.mutation = None
    mock_validated.return_value.algorithm = MANIFEST_REGISTRY.create("SFT")
    mock_validated.return_value.training.pop_size = 1


@patch("agilerl.client.TrainingManifest.get_validated")
class TestArenaClientQuoteExperiment:
    def test_returns_the_quote_the_server_completes_with(
        self, mock_validated, api_key_client
    ):
        # Arrange
        _validated_grpo(mock_validated)
        requests: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            body = _ndjson(
                {
                    "kind": "status",
                    "stage": "submission",
                    "status": "running",
                    "message": "Estimated cost: $25.60 per hour",
                },
                {
                    "kind": "status",
                    "stage": "quote",
                    "status": "completed",
                    "message": "Priced the run",
                    "detail": QUOTE,
                },
            )
            return httpx.Response(200, text=body)

        _quote_transport(api_key_client, handler)

        # Act
        quote = api_key_client.quote_experiment(
            manifest={"algorithm": "GRPO"},
            num_gpus=8,
            gpu_type="h100-80",
            project="proj",
        )

        # Assert
        assert quote == QUOTE
        assert requests[0].url.path == "/api/cli/v1/experiments/jobs/quote"
        assert json.loads(requests[0].content) == {
            "manifest": {"algorithm": "GRPO"},
            "project": "proj",
            "num_gpus": 8,
            "gpu_type": "h100-80",
        }
        assert "idempotency-key" not in requests[0].headers

    def test_server_without_quotes_raises_404(self, mock_validated, api_key_client):
        _validated_grpo(mock_validated)
        _quote_transport(api_key_client, lambda _: httpx.Response(404, text=""))

        with pytest.raises(ArenaAPIError) as raised:
            api_key_client.quote_experiment(
                manifest={"algorithm": "GRPO"}, project="proj"
            )

        assert raised.value.status_code == 404

    def test_a_failed_check_raises_a_training_error(
        self, mock_validated, api_key_client
    ):
        _validated_grpo(mock_validated)
        failed = _ndjson(
            {
                "kind": "status",
                "stage": "submission",
                "status": "failed",
                "message": "No resource class has enough GPU memory for this run.",
            }
        )
        _quote_transport(api_key_client, lambda _: httpx.Response(200, text=failed))

        with pytest.raises(ArenaTrainingError, match="enough GPU memory"):
            api_key_client.quote_experiment(
                manifest={"algorithm": "GRPO"}, project="proj"
            )


class TestArenaClientQuoteResume:
    def test_returns_the_quote_for_the_resume_body(self, api_key_client):
        # Arrange
        requests: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            return httpx.Response(200, json=QUOTE)

        _quote_transport(api_key_client, handler)

        # Act
        quote = api_key_client.quote_resume(
            "exp1", max_steps=1000, checkpoint="best", project="proj"
        )

        # Assert
        assert quote == QUOTE
        assert requests[0].url.path == "/api/cli/v1/experiments/jobs/resume/quote"
        assert json.loads(requests[0].content) == {
            "experiment_name": "exp1",
            "max_steps": 1000,
            "checkpoint": "best",
            "project": "proj",
        }

    def test_server_without_resume_quotes_raises_404(self, api_key_client):
        _quote_transport(
            api_key_client,
            lambda _: httpx.Response(404, json={"error": "not_found"}),
        )

        with pytest.raises(ArenaAPIError) as raised:
            api_key_client.quote_resume("exp1", max_steps=1000)

        assert raised.value.status_code == 404


class TestExperimentMethods:
    def test_list_experiments(self, api_key_client):
        api_key_client._request = MagicMock(return_value=[{"name": "exp1"}])
        result = api_key_client.list_experiments("proj1")
        api_key_client._request.assert_called_once_with(
            "GET", "/api/cli/v1/experiments/list", params={"project": "proj1"}
        )
        assert result == [{"name": "exp1"}]

    @patch("agilerl.client.TrainingManifest.get_validated")
    def test_submit_experiment(self, mock_validated, api_key_client):
        mock_validated.return_value.to_payload.return_value = {"algorithm": "SFT"}
        mock_validated.return_value.training.hpo = False
        mock_validated.return_value.mutation = None
        mock_validated.return_value.algorithm = MANIFEST_REGISTRY.create("SFT")
        mock_validated.return_value.training.pop_size = 1
        mock_stream = _mock_ndjson_stream({"job_id": 1})
        api_key_client._open_stream = MagicMock(return_value=mock_stream)

        result = api_key_client.submit_experiment(
            manifest={"algorithm": "SFT"},
            project="proj",
            experiment_name="exp1",
        )

        assert result == {"job_id": 1}
        mock_validated.assert_called_once()
        call_kwargs = api_key_client._open_stream.call_args[1]
        assert call_kwargs["json"] == {
            "manifest": {"algorithm": "SFT"},
            "project": "proj",
            "experiment_name": "exp1",
        }
        assert "files" not in call_kwargs

    @pytest.mark.parametrize("removed", ["resource_id", "num_nodes"])
    def test_submit_experiment_has_no_resource_class_choice(
        self, api_key_client, removed
    ):
        api_key_client._open_stream = MagicMock()

        with pytest.raises(TypeError, match=removed):
            api_key_client.submit_experiment(
                manifest={"algorithm": "SFT"}, project="proj", **{removed: 2}
            )
        api_key_client._open_stream.assert_not_called()

    @patch("agilerl.client.TrainingManifest.get_validated")
    def test_submit_experiment_omits_unset_optional_fields(
        self, mock_validated, api_key_client
    ):
        # The server rejects explicit nulls; unset optionals must be absent.
        mock_validated.return_value.to_payload.return_value = {"algorithm": "SFT"}
        mock_validated.return_value.training.hpo = False
        mock_validated.return_value.mutation = None
        mock_validated.return_value.algorithm = MANIFEST_REGISTRY.create("SFT")
        mock_validated.return_value.training.pop_size = 1
        api_key_client._open_stream = MagicMock(
            return_value=_mock_ndjson_stream({"job_id": 3})
        )

        api_key_client.submit_experiment(manifest={"algorithm": "SFT"}, project="proj")

        payload = api_key_client._open_stream.call_args[1]["json"]
        assert payload == {"manifest": {"algorithm": "SFT"}, "project": "proj"}
        assert api_key_client._open_stream.call_args[1]["headers"] == {}

    @patch("agilerl.client.TrainingManifest.get_validated")
    def test_submit_experiment_sends_gpu_request(self, mock_validated, api_key_client):
        mock_validated.return_value.to_payload.return_value = {"algorithm": "GRPO"}
        mock_validated.return_value.training.hpo = False
        mock_validated.return_value.mutation = None
        mock_validated.return_value.algorithm = MANIFEST_REGISTRY.create("SFT")
        mock_validated.return_value.training.pop_size = 1
        api_key_client._open_stream = MagicMock(
            return_value=_mock_ndjson_stream({"job_id": 4})
        )

        api_key_client.submit_experiment(
            manifest={"algorithm": "GRPO"},
            num_gpus=8,
            gpu_type="h100-80",
            project="proj",
        )

        payload = api_key_client._open_stream.call_args[1]["json"]
        assert payload == {
            "manifest": {"algorithm": "GRPO"},
            "project": "proj",
            "num_gpus": 8,
            "gpu_type": "h100-80",
        }

    def test_submit_experiment_rejects_zero_gpus(self, api_key_client):
        api_key_client._open_stream = MagicMock()

        with pytest.raises(ArenaValidationError, match="num_gpus must be at least 1"):
            api_key_client.submit_experiment(
                manifest={"algorithm": "GRPO"},
                gpu_type="h100-80",
                num_gpus=0,
                project="proj",
            )

        api_key_client._open_stream.assert_not_called()

    @patch("agilerl.client.TrainingManifest.get_validated")
    def test_submit_experiment_requires_project(self, mock_validated, api_key_client):
        mock_validated.return_value.to_payload.return_value = {"algorithm": "SFT"}
        mock_validated.return_value.training.hpo = False
        mock_validated.return_value.mutation = None
        mock_validated.return_value.algorithm = MANIFEST_REGISTRY.create("SFT")
        mock_validated.return_value.training.pop_size = 1
        api_key_client._open_stream = MagicMock()

        with (
            patch.object(api_key_client, "get_default_project", return_value=None),
            pytest.raises(ArenaConfigError, match="No project specified"),
        ):
            api_key_client.submit_experiment(manifest={"algorithm": "SFT"})

        api_key_client._open_stream.assert_not_called()

    @patch("agilerl.client.TrainingManifest.get_validated")
    def test_submit_experiment_with_reward_file(
        self, mock_validated, api_key_client, tmp_path
    ):
        payload = {
            "algorithm": {"name": "GRPO"},
            "environment": {"name": "ds", "num_envs": 16},
        }
        mock_validated.return_value.to_payload.return_value = payload
        mock_validated.return_value.training.hpo = False
        mock_validated.return_value.mutation = None
        mock_validated.return_value.algorithm = MANIFEST_REGISTRY.create("SFT")
        mock_validated.return_value.training.pop_size = 1
        reward_path = tmp_path / "reward.py"
        reward_path.write_text(
            "def reward(question, answer, completion):\n    return 1.0\n",
        )
        mock_stream = _mock_ndjson_stream({"job_id": 2})
        api_key_client._open_stream = MagicMock(return_value=mock_stream)

        result = api_key_client.submit_experiment(
            manifest={"algorithm": {"name": "GRPO"}},
            project="proj",
            experiment_name="exp-reasoning",
            reward_file=reward_path,
            completion="wrong answer",
        )

        assert result == {"job_id": 2}
        call_kwargs = api_key_client._open_stream.call_args[1]
        assert "json" not in call_kwargs
        files = dict(call_kwargs["files"])
        assert json.loads(files["manifest"][1]) == payload
        assert files["project"] == (None, "proj")
        assert "resource_id" not in files
        assert "num_nodes" not in files
        assert "num_gpus" not in files
        assert "gpu_type" not in files
        assert files["experiment_name"] == (None, "exp-reasoning")
        assert files["completion"] == (None, "wrong answer")
        assert files["reward_file"][0] == "reward.py"

    @patch("agilerl.client.TrainingManifest.get_validated")
    def test_submit_experiment_with_reward_file_sends_gpu_request(
        self, mock_validated, api_key_client
    ):
        mock_validated.return_value.to_payload.return_value = {"algorithm": "GRPO"}
        mock_validated.return_value.training.hpo = False
        mock_validated.return_value.mutation = None
        mock_validated.return_value.algorithm = MANIFEST_REGISTRY.create("SFT")
        mock_validated.return_value.training.pop_size = 1
        api_key_client._open_stream = MagicMock(
            return_value=_mock_ndjson_stream({"job_id": 5})
        )

        api_key_client.submit_experiment(
            manifest={"algorithm": "GRPO"},
            num_gpus=4,
            gpu_type="b200",
            project="proj",
            reward_file=b"def reward(q, a, c):\n    return 1.0\n",
        )

        files = dict(api_key_client._open_stream.call_args[1]["files"])
        assert files["num_gpus"] == (None, "4")
        assert files["gpu_type"] == (None, "b200")
        assert "resource_id" not in files
        assert "num_nodes" not in files

    @patch("agilerl.client.TrainingManifest.get_validated")
    def test_submit_experiment_sends_idempotency_key(
        self, mock_validated, api_key_client
    ):
        mock_validated.return_value.to_payload.return_value = {"algorithm": "SFT"}
        mock_validated.return_value.training.hpo = False
        mock_validated.return_value.mutation = None
        mock_validated.return_value.algorithm = MANIFEST_REGISTRY.create("SFT")
        mock_validated.return_value.training.pop_size = 1
        api_key_client._open_stream = MagicMock(
            return_value=_mock_ndjson_stream({"job_id": 4})
        )

        api_key_client.submit_experiment(
            manifest={"algorithm": "SFT"},
            project="proj",
            idempotency_key=" user-1:run ",
        )

        assert api_key_client._open_stream.call_args[1]["headers"] == {
            "Idempotency-Key": "user-1:run"
        }

    @patch("agilerl.client.TrainingManifest.get_validated")
    def test_submit_experiment_omits_a_blank_idempotency_key(
        self, mock_validated, api_key_client
    ):
        mock_validated.return_value.to_payload.return_value = {"algorithm": "SFT"}
        mock_validated.return_value.training.hpo = False
        mock_validated.return_value.mutation = None
        mock_validated.return_value.algorithm = MANIFEST_REGISTRY.create("SFT")
        mock_validated.return_value.training.pop_size = 1
        api_key_client._open_stream = MagicMock(
            return_value=_mock_ndjson_stream({"job_id": 4})
        )

        api_key_client.submit_experiment(
            manifest={"algorithm": "SFT"},
            project="proj",
            idempotency_key="  ",
        )

        assert api_key_client._open_stream.call_args[1]["headers"] == {}

    def test_submit_experiment_accepts_live_model(self, api_key_client):
        api_key_client._open_stream = MagicMock(
            return_value=_mock_ndjson_stream({"job_id": 3})
        )

        result = api_key_client.submit_experiment(
            manifest=_grpo_manifest("Qwen/Qwen3.5-4B"), project="proj"
        )

        assert result == {"job_id": 3}

    @pytest.mark.parametrize("hub_id", ["Qwen/Qwen3-4B", "Qwen/Qwen2.5-0.5B-Instruct"])
    def test_submit_experiment_rejects_deprecated_model(self, api_key_client, hub_id):
        api_key_client._open_stream = MagicMock()

        with pytest.raises(
            ArenaValidationError,
            match=f"Model {re.escape(hub_id)} is deprecated and can no longer be submitted",
        ):
            api_key_client.submit_experiment(
                manifest=_grpo_manifest(hub_id), project="proj"
            )
        api_key_client._open_stream.assert_not_called()

    def test_submit_experiment_rejects_preview_model(self, api_key_client, monkeypatch):
        api_key_client._open_stream = MagicMock()
        hub_id = "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16"
        live = SUPPORTED_MODEL_INFO[hub_id]
        monkeypatch.setitem(
            SUPPORTED_MODEL_INFO,
            hub_id,
            live.model_copy(update={"status": STATUS_PREVIEW}),
        )

        with pytest.raises(ArenaValidationError, match="is in preview"):
            api_key_client.submit_experiment(
                manifest=_grpo_manifest(hub_id), project="proj"
            )
        api_key_client._open_stream.assert_not_called()

    def test_submit_experiment_refuses_a_hub_id_outside_the_catalog(
        self, api_key_client
    ):
        api_key_client._open_stream = MagicMock()

        with pytest.raises(
            ArenaValidationError,
            match=r"network.pretrained_model_name_or_path: Arena does not support the model 'org/untracked-model'\.$",
        ):
            api_key_client.submit_experiment(
                manifest=_grpo_manifest("org/untracked-model"), project="proj"
            )
        api_key_client._open_stream.assert_not_called()

    def test_submit_experiment_sends_a_registered_model_name(self, api_key_client):
        api_key_client._open_stream = MagicMock(
            return_value=_mock_ndjson_stream({"job_id": 3})
        )

        result = api_key_client.submit_experiment(
            manifest=_grpo_manifest("my-registered-model"), project="proj"
        )

        assert result == {"job_id": 3}

    def test_submit_experiment_reports_an_unknown_model_without_context(
        self, api_key_client
    ):
        api_key_client._open_stream = MagicMock()
        manifest = _grpo_manifest("acme/not-a-model")
        del manifest["network"]["max_context_length"]

        with pytest.raises(
            ArenaValidationError,
            match=r"network.pretrained_model_name_or_path: Arena does not support the model 'acme/not-a-model'\.$",
        ):
            api_key_client.submit_experiment(manifest=manifest, project="proj")
        api_key_client._open_stream.assert_not_called()

    def test_submit_experiment_names_a_nearby_catalog_model(self, api_key_client):
        api_key_client._open_stream = MagicMock()

        with pytest.raises(
            ArenaValidationError,
            match=(
                r"Arena does not support the model 'Qwen/Qwen3\.5-0\.9B'\. "
                r"Did you mean Qwen/Qwen3\.5-0\.8B\?"
            ),
        ):
            api_key_client.submit_experiment(
                manifest=_grpo_manifest("Qwen/Qwen3.5-0.9B"), project="proj"
            )
        api_key_client._open_stream.assert_not_called()

    @pytest.mark.parametrize(
        ("context_length", "message"),
        [
            (None, "Field required"),
            (
                "lots",
                "Input should be a valid integer, unable to parse string as an integer",
            ),
        ],
    )
    def test_submit_experiment_keeps_a_context_error_for_a_registered_model(
        self, api_key_client, context_length, message
    ):
        # Arrange
        api_key_client._open_stream = MagicMock()
        manifest = _grpo_manifest("my-registered-model")
        if context_length is None:
            del manifest["network"]["max_context_length"]
        else:
            manifest["network"]["max_context_length"] = context_length

        # Act
        with pytest.raises(ValidationError, match=message):
            api_key_client.submit_experiment(manifest=manifest, project="proj")

        # Assert
        api_key_client._open_stream.assert_not_called()

    def test_submit_experiment_logs_the_default_context_warning(
        self, api_key_client, caplog
    ):
        # Arrange
        api_key_client._open_stream = MagicMock(
            return_value=_mock_ndjson_stream({"job_id": 3})
        )
        manifest = _grpo_manifest("Qwen/Qwen3.5-0.8B")
        del manifest["network"]["max_context_length"]
        warn_once.cache_clear()

        # Act
        with caplog.at_level(logging.WARNING, logger="agilerl.models.manifest"):
            api_key_client.submit_experiment(manifest=manifest, project="proj")

        # Assert
        assert (
            "network.max_context_length is unset, so Arena used a default context of 2048 tokens"
            in caplog.text
        )

    def test_submit_experiment_rejects_colocated_rollout(self, api_key_client):
        api_key_client._open_stream = MagicMock()
        manifest = _grpo_manifest("Qwen/Qwen3.5-4B")
        manifest["training"]["rollout_mode"] = "colocated"

        with pytest.raises(ArenaValidationError, match="rollout_mode: colocated"):
            api_key_client.submit_experiment(manifest=manifest, project="proj")
        api_key_client._open_stream.assert_not_called()

    def test_submit_experiment_rejects_a_batch_size_that_is_not_a_power_of_2(
        self, api_key_client
    ):
        # Arrange
        api_key_client._open_stream = MagicMock()
        manifest = _grpo_manifest("Qwen/Qwen3.5-0.8B")
        manifest["algorithm"]["batch_size"] = 6

        # Act / Assert
        with pytest.raises(
            ArenaValidationError,
            match=re.escape(
                "algorithm.batch_size: must be a power of 2 between 1 and 1024."
            ),
        ):
            api_key_client.submit_experiment(manifest=manifest, project="proj")
        api_key_client._open_stream.assert_not_called()

    def test_submit_experiment_rejects_a_classic_replay_buffer(self, api_key_client):
        # Arrange
        api_key_client._open_stream = MagicMock()
        manifest = _grpo_manifest("Qwen/Qwen3.5-0.8B")
        manifest["replay_buffer"] = {"kind": "classic"}

        # Act / Assert
        with pytest.raises(
            ValidationError, match=r"replay_buffer\.kind must be 'llm', got 'classic'"
        ):
            api_key_client.submit_experiment(manifest=manifest, project="proj")
        api_key_client._open_stream.assert_not_called()

    def test_submit_experiment_drops_a_lora_module_list(self, api_key_client):
        # Arrange
        api_key_client._open_stream = MagicMock(
            return_value=_mock_ndjson_stream({"job_id": 5})
        )
        manifest = _grpo_manifest("Qwen/Qwen3.5-0.8B")
        manifest["network"]["lora_config"] = {
            "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"]
        }

        # Act
        result = api_key_client.submit_experiment(manifest=manifest, project="proj")

        # Assert
        sent = api_key_client._open_stream.call_args.kwargs["json"]["manifest"]
        assert "target_modules" not in sent["network"]["lora_config"]
        assert result == {"job_id": 5}

    @pytest.mark.parametrize(
        ("hub_id", "context_length"),
        [
            ("Qwen/Qwen3.5-0.8B", 1024),
            ("Qwen/Qwen3.5-0.8B", 262144),
            ("my-registered-model", 512),
        ],
    )
    def test_submit_experiment_accepts_an_arena_context_length(
        self, api_key_client, hub_id, context_length
    ):
        # Arrange
        api_key_client._open_stream = MagicMock(
            return_value=_mock_ndjson_stream({"job_id": 5})
        )
        manifest = _grpo_manifest(hub_id)
        manifest["network"]["max_context_length"] = context_length

        # Act
        result = api_key_client.submit_experiment(manifest=manifest, project="proj")

        # Assert
        assert result == {"job_id": 5}

    @pytest.mark.parametrize(
        ("hub_id", "context_length", "message"),
        [
            (
                "Qwen/Qwen3.5-0.8B",
                512,
                (
                    "network.max_context_length: must be a power of 2 between 1024 "
                    "and 262144. Allowed: 1024, 2048, 4096, 8192, 16384, 32768, "
                    "65536, 131072, 262144"
                ),
            ),
            (
                "Qwen/Qwen3.5-0.8B",
                3000,
                (
                    "network.max_context_length: must be a power of 2 between 1024 "
                    "and 262144. Allowed: 1024,"
                ),
            ),
        ],
    )
    def test_submit_experiment_rejects_a_context_length_arena_does_not_offer(
        self, api_key_client, hub_id, context_length, message
    ):
        # Arrange
        api_key_client._open_stream = MagicMock()
        manifest = _grpo_manifest(hub_id)
        manifest["network"]["max_context_length"] = context_length

        # Act / Assert
        with pytest.raises(ArenaValidationError, match=re.escape(message)):
            api_key_client.submit_experiment(manifest=manifest, project="proj")
        api_key_client._open_stream.assert_not_called()

    @pytest.mark.parametrize("context_length", [32768, 40960])
    def test_submit_experiment_accepts_a_window_that_is_not_a_power_of_2(
        self, api_key_client, monkeypatch, context_length
    ):
        # Arrange
        api_key_client._open_stream = MagicMock(
            return_value=_mock_ndjson_stream({"job_id": 5})
        )
        monkeypatch.setattr(ModelInfo, "max_context_length", 40960)
        manifest = _grpo_manifest("Qwen/Qwen3.5-0.8B")
        manifest["network"]["max_context_length"] = context_length

        # Act
        result = api_key_client.submit_experiment(manifest=manifest, project="proj")

        # Assert
        assert result == {"job_id": 5}

    def test_submit_experiment_rejects_above_a_window_that_is_not_a_power_of_2(
        self, api_key_client, monkeypatch
    ):
        # Arrange
        api_key_client._open_stream = MagicMock()
        monkeypatch.setattr(ModelInfo, "max_context_length", 40960)
        manifest = _grpo_manifest("Qwen/Qwen3.5-0.8B")
        manifest["network"]["max_context_length"] = 65536
        message = (
            "network.max_context_length: must be a power of 2 between 1024 "
            "and 40960, or 40960. Allowed: 1024, 2048, 4096, 8192, 16384, "
            "32768, 40960"
        )

        # Act / Assert
        with pytest.raises(ArenaValidationError, match=re.escape(message)):
            api_key_client.submit_experiment(manifest=manifest, project="proj")
        api_key_client._open_stream.assert_not_called()

    def test_submit_experiment_requires_the_window_when_it_is_below_1024(
        self, api_key_client, monkeypatch
    ):
        # Arrange
        api_key_client._open_stream = MagicMock()
        monkeypatch.setattr(ModelInfo, "max_context_length", 512)
        manifest = _grpo_manifest("Qwen/Qwen3.5-0.8B")
        manifest["network"]["max_context_length"] = 256

        # Act / Assert
        with pytest.raises(
            ArenaValidationError,
            match=re.escape("network.max_context_length: must be 512. Allowed: 512"),
        ):
            api_key_client.submit_experiment(manifest=manifest, project="proj")
        api_key_client._open_stream.assert_not_called()

    def test_submit_experiment_rejects_pinned_cpu_offload(self, api_key_client):
        # Arrange
        api_key_client._open_stream = MagicMock()
        manifest = _grpo_manifest("Qwen/Qwen3.5-4B")
        manifest["algorithm"]["fsdp"] = {"cpu_offload": True}

        # Act / Assert
        with pytest.raises(
            ValueError, match=r"algorithm\.fsdp\.cpu_offload cannot be set"
        ):
            api_key_client.submit_experiment(manifest=manifest, project="proj")
        api_key_client._open_stream.assert_not_called()

    def test_resume_experiment(self, api_key_client):
        api_key_client._request = MagicMock(return_value={"resumed": True})
        result = api_key_client.resume_experiment("exp1", max_steps=1000)
        api_key_client._request.assert_called_once_with(
            "POST",
            "/api/cli/v1/experiments/jobs/resume",
            json={"experiment_name": "exp1", "max_steps": 1000},
        )
        assert result == {"resumed": True}

    def test_resume_experiment_sends_optional_fields(self, api_key_client):
        api_key_client._request = MagicMock(return_value={"resumed": True})
        api_key_client.resume_experiment(
            "exp1",
            max_steps=1000,
            checkpoint="500",
            new_name="exp1-again",
            project="proj",
        )
        api_key_client._request.assert_called_once_with(
            "POST",
            "/api/cli/v1/experiments/jobs/resume",
            json={
                "experiment_name": "exp1",
                "max_steps": 1000,
                "checkpoint": "500",
                "new_name": "exp1-again",
                "project": "proj",
            },
        )

    def test_list_checkpoints_sends_the_project(self, api_key_client):
        api_key_client._request = MagicMock(return_value=[])

        api_key_client.list_checkpoints("exp1", project="proj")

        api_key_client._request.assert_called_once_with(
            "GET",
            "/api/cli/v1/experiments/jobs/checkpoints",
            params={"experiment_name": "exp1", "project": "proj"},
        )

    def test_list_checkpoints(self, api_key_client):
        api_key_client._request = MagicMock(return_value=[{"step": 100}])
        result = api_key_client.list_checkpoints("exp1")
        api_key_client._request.assert_called_once_with(
            "GET",
            "/api/cli/v1/experiments/jobs/checkpoints",
            params={"experiment_name": "exp1"},
        )
        assert result == [{"step": 100}]


def _rubric_rollout_manifest() -> dict:
    """A GSM8K rollout naming ``RUBRIC`` but no rubric file."""
    manifest = _grpo_manifest("Qwen/Qwen3.5-0.8B")
    manifest["environment"] = {
        "env_type": "rollout",
        "dataset": "gsm8k",
        "rubric_name": "RUBRIC",
        "prompt_template": {
            "system_0": "You are a helpful assistant.",
            "user_1": "{question}",
        },
    }
    return manifest


class TestArenaClientSubmitExperimentRewardFile:
    def test_fills_rubric_path_from_reward_file(self, api_key_client, tmp_path):
        # Arrange
        reward_path = tmp_path / "gsm8k_rubric.py"
        reward_path.write_text("RUBRIC = None\n")
        manifest = _rubric_rollout_manifest()
        api_key_client._open_stream = MagicMock(
            return_value=_mock_ndjson_stream({"job_id": 7})
        )

        # Act
        result = api_key_client.submit_experiment(
            manifest=manifest, project="proj", reward_file=reward_path
        )

        # Assert
        assert result == {"job_id": 7}
        files = dict(api_key_client._open_stream.call_args[1]["files"])
        environment = json.loads(files["manifest"][1])["environment"]
        assert environment["rubric_file_path"] == "gsm8k_rubric.py"
        assert environment["rubric_name"] == "RUBRIC"
        assert files["reward_file"][0] == "gsm8k_rubric.py"
        assert "rubric_file_path" not in manifest["environment"]

    def test_fills_placeholder_for_reward_bytes(self, api_key_client):
        api_key_client._open_stream = MagicMock(
            return_value=_mock_ndjson_stream({"job_id": 8})
        )

        api_key_client.submit_experiment(
            manifest=_rubric_rollout_manifest(),
            project="proj",
            reward_file=b"RUBRIC = None\n",
        )

        files = dict(api_key_client._open_stream.call_args[1]["files"])
        environment = json.loads(files["manifest"][1])["environment"]
        assert environment["rubric_file_path"] == "reward.py"
        assert files["reward_file"][0] == "reward.py"

    def test_keeps_manifest_path_for_reward_bytes(self, api_key_client):
        manifest = _rubric_rollout_manifest()
        manifest["environment"]["rubric_file_path"] = "rubrics/gsm8k.py"
        api_key_client._open_stream = MagicMock(
            return_value=_mock_ndjson_stream({"job_id": 9})
        )

        api_key_client.submit_experiment(
            manifest=manifest, project="proj", reward_file=b"RUBRIC = None\n"
        )

        files = dict(api_key_client._open_stream.call_args[1]["files"])
        environment = json.loads(files["manifest"][1])["environment"]
        assert environment["rubric_file_path"] == "rubrics/gsm8k.py"

    def test_accepts_matching_basename(self, api_key_client, tmp_path):
        reward_path = tmp_path / "reward.py"
        reward_path.write_text("RUBRIC = None\n")
        manifest = _rubric_rollout_manifest()
        manifest["environment"]["reward_file_path"] = "./local/reward.py"
        api_key_client._open_stream = MagicMock(
            return_value=_mock_ndjson_stream({"job_id": 10})
        )

        result = api_key_client.submit_experiment(
            manifest=manifest, project="proj", reward_file=reward_path
        )

        assert result == {"job_id": 10}

    def test_rejects_mismatched_basename(self, api_key_client, tmp_path):
        reward_path = tmp_path / "other.py"
        reward_path.write_text("RUBRIC = None\n")
        manifest = _rubric_rollout_manifest()
        manifest["environment"]["rubric_file_path"] = "reward.py"
        api_key_client._open_stream = MagicMock()

        with pytest.raises(
            ArenaValidationError,
            match=r"rubric_file_path names 'reward.py' but the reward file is 'other.py'",
        ):
            api_key_client.submit_experiment(
                manifest=manifest, project="proj", reward_file=reward_path
            )

        api_key_client._open_stream.assert_not_called()

    def test_s3_rubric_path_needs_no_reward_file(self, api_key_client):
        # Arrange
        manifest = _rubric_rollout_manifest()
        manifest["environment"]["rubric_file_path"] = "s3://bucket/reward.py"
        api_key_client._open_stream = MagicMock(
            return_value=_mock_ndjson_stream({"job_id": 11})
        )

        # Act
        result = api_key_client.submit_experiment(manifest=manifest, project="proj")

        # Assert
        assert result == {"job_id": 11}

    @pytest.mark.parametrize(
        ("source", "error"),
        [
            (
                (
                    "def RUBRIC(completion: str, answer: str, question: str) -> float:\n"
                    "    return undefined_name + 1.0\n"
                ),
                r"reward\.py, line 2: NameError: name 'undefined_name' is not defined",
            ),
            (
                (
                    "def RUBRIC(completion: str, answer: str, question: str) -> float:\n"
                    "    return 'high'\n"
                ),
                r"reward\.py, line 1: RUBRIC returned str 'high'; a reward must return a float",
            ),
        ],
    )
    def test_broken_reward_stops_the_quote_before_any_request(
        self, api_key_client, tmp_path, source, error
    ):
        # Arrange
        reward_path = tmp_path / "reward.py"
        reward_path.write_text(source)
        requests: list[httpx.Request] = []
        _quote_transport(api_key_client, requests.append)

        # Act
        with pytest.raises(ArenaValidationError, match=error):
            api_key_client.quote_experiment(
                manifest=_rubric_rollout_manifest(),
                project="proj",
                reward_file=reward_path,
            )

        # Assert
        assert requests == []

    def test_without_reward_file_still_requires_rubric_path(self, api_key_client):
        api_key_client._open_stream = MagicMock()

        with pytest.raises(ValueError, match="rubric_name names a symbol"):
            api_key_client.submit_experiment(
                manifest=_rubric_rollout_manifest(), project="proj"
            )

        api_key_client._open_stream.assert_not_called()

    def test_fills_rubric_path_when_grpo_omits_env_type(self, api_key_client, tmp_path):
        # Arrange
        reward_path = tmp_path / "gsm8k_rubric.py"
        reward_path.write_text("RUBRIC = None\n")
        manifest = _rubric_rollout_manifest()
        del manifest["environment"]["env_type"]
        api_key_client._open_stream = MagicMock(
            return_value=_mock_ndjson_stream({"job_id": 11})
        )

        # Act
        result = api_key_client.submit_experiment(
            manifest=manifest, project="proj", reward_file=reward_path
        )

        # Assert
        assert result == {"job_id": 11}
        files = dict(api_key_client._open_stream.call_args[1]["files"])
        environment = json.loads(files["manifest"][1])["environment"]
        assert environment["rubric_file_path"] == "gsm8k_rubric.py"
        assert "env_type" not in manifest["environment"]

    @pytest.mark.parametrize("env_type", [None, "dataset"])
    def test_does_not_fill_rubric_path_for_sft(
        self, api_key_client, tmp_path, env_type
    ):
        # Arrange
        reward_path = tmp_path / "reward.py"
        reward_path.write_text("RUBRIC = None\n")
        environment = {"dataset": "openai/gsm8k"}
        if env_type is not None:
            environment["env_type"] = env_type
            environment["objective"] = "sft"
        manifest = {
            "algorithm": {"name": "SFT"},
            "environment": environment,
            "network": {
                "pretrained_model_name_or_path": "Qwen/Qwen3.5-0.8B",
                "max_context_length": 1024,
            },
            "training": {"max_steps": 100},
        }
        api_key_client._open_stream = MagicMock(
            return_value=_mock_ndjson_stream({"job_id": 12})
        )

        # Act
        result = api_key_client.submit_experiment(
            manifest=manifest, project="proj", reward_file=reward_path
        )

        # Assert
        assert result == {"job_id": 12}
        files = dict(api_key_client._open_stream.call_args[1]["files"])
        sent = json.loads(files["manifest"][1])["environment"]
        assert "rubric_file_path" not in sent

    def test_unknown_algorithm_without_env_type_is_validation_error(
        self, api_key_client, tmp_path
    ):
        reward_path = tmp_path / "reward.py"
        reward_path.write_text("RUBRIC = None\n")
        manifest = _rubric_rollout_manifest()
        del manifest["environment"]["env_type"]
        manifest["algorithm"]["name"] = "NOPE"
        api_key_client._open_stream = MagicMock()

        with pytest.raises(ValueError, match="not a registered algorithm"):
            api_key_client.submit_experiment(
                manifest=manifest, project="proj", reward_file=reward_path
            )

        api_key_client._open_stream.assert_not_called()

    def test_missing_algorithm_without_env_type_is_validation_error(
        self, api_key_client, tmp_path
    ):
        reward_path = tmp_path / "reward.py"
        reward_path.write_text("RUBRIC = None\n")
        manifest = _rubric_rollout_manifest()
        del manifest["environment"]["env_type"]
        del manifest["algorithm"]
        api_key_client._open_stream = MagicMock()

        with pytest.raises(ValueError, match="algorithm"):
            api_key_client.submit_experiment(
                manifest=manifest, project="proj", reward_file=reward_path
            )

        api_key_client._open_stream.assert_not_called()

    def test_non_mapping_manifest_is_validation_error(self, api_key_client, tmp_path):
        reward_path = tmp_path / "reward.py"
        reward_path.write_text("RUBRIC = None\n")
        manifest_path = tmp_path / "manifest.yaml"
        manifest_path.write_text("- algorithm\n- environment\n")
        api_key_client._open_stream = MagicMock()

        with pytest.raises(
            ArenaValidationError, match="The manifest must be a mapping, not list"
        ):
            api_key_client.submit_experiment(
                manifest=manifest_path, project="proj", reward_file=reward_path
            )

        api_key_client._open_stream.assert_not_called()


class TestPreviewExperimentMetricsCsv:
    def test_basic_call(self, api_key_client):
        api_key_client._request_raw = MagicMock(
            return_value=(b"col1,col2\n1,2\n", "text/csv", None)
        )
        payload, _ct, _disp = api_key_client.preview_experiment_metrics_csv(
            "exp1", preview_rows=10
        )
        call_kwargs = api_key_client._request_raw.call_args[1]
        params = call_kwargs["params"]
        assert ("experiment_name", "exp1") in params
        assert ("preview_rows", 10) in params
        assert payload == b"col1,col2\n1,2\n"

    def test_with_metrics_and_project(self, api_key_client):
        api_key_client._request_raw = MagicMock(
            return_value=(b"data", "text/csv", None)
        )
        api_key_client.preview_experiment_metrics_csv(
            "exp1", preview_rows=5, metrics=["loss", "reward"], project="proj1"
        )
        call_kwargs = api_key_client._request_raw.call_args[1]
        params = call_kwargs["params"]
        assert ("project", "proj1") in params
        # Each metric must be a ("metric", name) query pair, not flattened strings
        assert ("metric", "loss") in params
        assert ("metric", "reward") in params
        assert all(isinstance(p, tuple) and len(p) == 2 for p in params)


class TestListExperimentMetricNames:
    def test_basic_call(self, api_key_client):
        api_key_client._request = MagicMock(
            return_value=[{"display_name": "loss", "category": "training"}]
        )
        with patch.object(api_key_client, "get_default_project", return_value=None):
            result = api_key_client.list_experiment_metric_names("exp1")
        api_key_client._request.assert_called_once_with(
            "GET",
            "/api/cli/v1/experiments/metrics",
            params={"experiment_name": "exp1"},
        )
        assert result == [{"display_name": "loss", "category": "training"}]

    def test_with_project_and_details(self, api_key_client):
        api_key_client._request = MagicMock(
            return_value={"metrics": [{"display_name": "a", "category": "training"}]}
        )
        result = api_key_client.list_experiment_metric_names(
            "exp1", project="proj1", details=True
        )
        call_kwargs = api_key_client._request.call_args[1]
        assert call_kwargs["params"] == {
            "experiment_name": "exp1",
            "project": "proj1",
            "details": True,
        }
        assert result == {"metrics": [{"display_name": "a", "category": "training"}]}


class TestListResources:
    def test_calls_correct_endpoint(self, api_key_client):
        body = {"gpuTypes": [{"gpuType": "l4", "gpusPerNode": [1], "devOnly": False}]}
        api_key_client._request = MagicMock(return_value=body)

        result = api_key_client.list_resources()

        api_key_client._request.assert_called_once_with(
            "GET", "/api/cli/v1/resources/list", params=None
        )
        assert result == body

    def test_sends_the_algorithm(self, api_key_client):
        api_key_client._request = MagicMock(return_value={"gpuTypes": []})

        api_key_client.list_resources(algorithm="SUPERVISED")

        api_key_client._request.assert_called_once_with(
            "GET", "/api/cli/v1/resources/list", params={"algorithm": "SUPERVISED"}
        )


class TestDownloadExperimentMetrics:
    def test_default_output_path(self, api_key_client, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        api_key_client.preview_experiment_metrics_csv = MagicMock(
            return_value=(b"csv-data", "text/csv", None)
        )
        result = api_key_client.download_experiment_metrics("exp1")
        assert result == Path("exp1_metrics.csv")
        assert result.read_bytes() == b"csv-data"
        api_key_client.preview_experiment_metrics_csv.assert_called_once_with(
            "exp1", preview_rows=50_000, metrics=None, project=None
        )

    def test_output_path_as_directory(self, api_key_client, tmp_path):
        api_key_client.preview_experiment_metrics_csv = MagicMock(
            return_value=(b"data", "text/csv", 'attachment; filename="custom.csv"')
        )
        result = api_key_client.download_experiment_metrics(
            "exp1", output_path=tmp_path
        )
        assert result == tmp_path / "custom.csv"
        assert result.read_bytes() == b"data"

    def test_output_path_as_directory_no_disposition(self, api_key_client, tmp_path):
        api_key_client.preview_experiment_metrics_csv = MagicMock(
            return_value=(b"data", "text/csv", None)
        )
        result = api_key_client.download_experiment_metrics(
            "exp1", output_path=tmp_path
        )
        assert result == tmp_path / "exp1_metrics.csv"

    def test_raises_if_file_exists_before_downloading(
        self, api_key_client, tmp_path, monkeypatch
    ):
        monkeypatch.chdir(tmp_path)
        existing = tmp_path / "exp1_metrics.csv"
        existing.write_text("old")
        api_key_client.preview_experiment_metrics_csv = MagicMock(
            return_value=(b"new", "text/csv", None)
        )
        with pytest.raises(FileExistsError, match="a file of that name already exists"):
            api_key_client.download_experiment_metrics("exp1")
        api_key_client.preview_experiment_metrics_csv.assert_not_called()
        assert existing.read_text() == "old"

    def test_error_for_existing_file_names_the_overwrite_flag(
        self, api_key_client, tmp_path
    ):
        target = tmp_path / "metrics.csv"
        target.write_text("old")
        api_key_client.preview_experiment_metrics_csv = MagicMock(
            return_value=(b"new", "text/csv", None)
        )

        with pytest.raises(FileExistsError, match="--overwrite"):
            api_key_client.download_experiment_metrics("exp1", output_path=target)

    def test_overwrite_replaces_existing_file(self, api_key_client, tmp_path):
        target = tmp_path / "metrics.csv"
        target.write_text("old")
        api_key_client.preview_experiment_metrics_csv = MagicMock(
            return_value=(b"new", "text/csv", None)
        )

        result = api_key_client.download_experiment_metrics(
            "exp1", output_path=target, overwrite=True
        )

        assert result == target
        assert target.read_bytes() == b"new"

    def test_overwrite_replaces_resolved_directory_target(
        self, api_key_client, tmp_path
    ):
        (tmp_path / "custom.csv").write_text("old")
        api_key_client.preview_experiment_metrics_csv = MagicMock(
            return_value=(b"new", "text/csv", 'attachment; filename="custom.csv"')
        )

        result = api_key_client.download_experiment_metrics(
            "exp1", output_path=tmp_path, overwrite=True
        )

        assert result == tmp_path / "custom.csv"
        assert result.read_bytes() == b"new"

    def test_overwrite_refuses_a_directory_at_the_resolved_path(
        self, api_key_client, tmp_path
    ):
        (tmp_path / "custom.csv").mkdir()
        api_key_client.preview_experiment_metrics_csv = MagicMock(
            return_value=(b"new", "text/csv", 'attachment; filename="custom.csv"')
        )

        with pytest.raises(FileExistsError, match="a directory of that name"):
            api_key_client.download_experiment_metrics(
                "exp1", output_path=tmp_path, overwrite=True
            )

    def test_creates_parent_directory_if_missing(self, api_key_client, tmp_path):
        api_key_client.preview_experiment_metrics_csv = MagicMock(
            return_value=(b"new", "text/csv", None)
        )
        target = tmp_path / "nested" / "dirs" / "metrics.csv"
        result = api_key_client.download_experiment_metrics("exp1", output_path=target)
        assert result == target
        assert target.read_bytes() == b"new"

    def test_raises_if_parent_is_not_a_directory(self, api_key_client, tmp_path):
        not_a_dir = tmp_path / "blocker"
        not_a_dir.write_text("x")
        api_key_client.preview_experiment_metrics_csv = MagicMock(
            return_value=(b"new", "text/csv", None)
        )
        target = not_a_dir / "metrics.csv"
        with pytest.raises(NotADirectoryError, match="is not a directory"):
            api_key_client.download_experiment_metrics("exp1", output_path=target)
        api_key_client.preview_experiment_metrics_csv.assert_not_called()

    def test_raises_if_resolved_directory_target_exists(self, api_key_client, tmp_path):
        (tmp_path / "custom.csv").write_text("old")
        api_key_client.preview_experiment_metrics_csv = MagicMock(
            return_value=(b"new", "text/csv", 'attachment; filename="custom.csv"')
        )
        with pytest.raises(FileExistsError, match="a file of that name already exists"):
            api_key_client.download_experiment_metrics("exp1", output_path=tmp_path)
        assert (tmp_path / "custom.csv").read_text() == "old"

    def test_metrics_param_forwarded(self, api_key_client, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        api_key_client.preview_experiment_metrics_csv = MagicMock(
            return_value=(b"data", "text/csv", None)
        )
        api_key_client.download_experiment_metrics("exp1", metrics=["loss"])
        api_key_client.preview_experiment_metrics_csv.assert_called_once_with(
            "exp1", preview_rows=50_000, metrics=["loss"], project=None
        )

    def test_project_forwarded(self, api_key_client, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        api_key_client.preview_experiment_metrics_csv = MagicMock(
            return_value=(b"data", "text/csv", None)
        )

        api_key_client.download_experiment_metrics("exp1", project="llm-work")

        api_key_client.preview_experiment_metrics_csv.assert_called_once_with(
            "exp1", preview_rows=50_000, metrics=None, project="llm-work"
        )

    def test_rejects_non_csv_response(self, api_key_client, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        api_key_client.preview_experiment_metrics_csv = MagicMock(
            return_value=(b"<!DOCTYPE html>", "text/html", None)
        )
        with pytest.raises(ArenaAPIError):
            api_key_client.download_experiment_metrics("exp1")


class TestProjectMethods:
    def test_list_projects(self, api_key_client):
        api_key_client._request = MagicMock(
            return_value=[
                {"name": "p1", "type": "Classic RL", "description": "d1"},
            ]
        )
        result = api_key_client.list_projects()
        api_key_client._request.assert_called_once_with("GET", "/api/cli/v1/projects")
        assert result == [
            {"name": "p1", "type": "Classic RL", "description": "d1"},
        ]

    def test_list_projects_empty_response(self, api_key_client):
        api_key_client._request = MagicMock(return_value=[])
        assert api_key_client.list_projects() == []

    def test_create_project(self, api_key_client):
        api_key_client._request = MagicMock(return_value={"id": 1, "name": "p1"})
        result = api_key_client.create_project("p1", "desc")
        api_key_client._request.assert_called_once_with(
            "POST",
            "/api/cli/v1/projects/create",
            json={"name": "p1", "description": "desc", "llm_based": True},
        )
        assert result == {"id": 1, "name": "p1"}

    def test_create_project_llm_based_is_the_default_body(self, api_key_client):
        api_key_client._request = MagicMock(return_value={"id": 1, "name": "p1"})

        api_key_client.create_project("p1", llm_based=True)

        api_key_client._request.assert_called_once_with(
            "POST",
            "/api/cli/v1/projects/create",
            json={"name": "p1", "description": None, "llm_based": True},
        )

    def test_create_project_not_llm_based_raises(self, api_key_client):
        api_key_client._request = MagicMock()

        with pytest.raises(ArenaValidationError, match="LLM projects only"):
            api_key_client.create_project("p1", llm_based=False)

        api_key_client._request.assert_not_called()

    def test_delete_project(self, api_key_client):
        api_key_client._request = MagicMock(return_value=None)
        result = api_key_client.delete_project("p1")
        api_key_client._request.assert_called_once_with(
            "DELETE", "/api/cli/v1/projects/delete", json={"name": "p1"}
        )
        assert result is None


class TestInferenceDeployments:
    def test_deploy_agent(self, api_key_client, caplog):
        api_key_client._request = MagicMock(return_value={"deployed": True})
        with caplog.at_level(logging.INFO, logger="agilerl.client"):
            result = api_key_client.deploy_agent("exp1", checkpoint="step_100")
        api_key_client._request.assert_called_once_with(
            "POST",
            "/api/cli/v1/inference/deploy",
            json={"experiment_name": "exp1", "checkpoint": "step_100"},
        )
        assert result == {"deployed": True}
        assert "submitted for deployment" in caplog.text
        assert "Check its status in Arena" in caplog.text
        assert "step_100" in caplog.text

    def test_deploy_agent_no_checkpoint(self, api_key_client):
        api_key_client._request = MagicMock(return_value={"deployed": True})
        api_key_client.deploy_agent("exp1")
        payload = api_key_client._request.call_args[1]["json"]
        assert payload["checkpoint"] is None

    @pytest.mark.parametrize("scope", ["user", "organization"])
    def test_deploy_agent_sends_memory_scope(self, api_key_client, scope):
        api_key_client._request = MagicMock(return_value={"deployed": True})
        api_key_client.deploy_agent("exp1", memory_scope=scope)
        assert api_key_client._request.call_args[1]["json"]["memoryScope"] == scope

    def test_deploy_agent_omits_memory_scope_to_keep_the_stored_one(
        self, api_key_client
    ):
        api_key_client._request = MagicMock(return_value={"deployed": True})
        api_key_client.deploy_agent("exp1")
        assert "memoryScope" not in api_key_client._request.call_args[1]["json"]

    def test_update_inference_deployment(self, api_key_client):
        api_key_client._request = MagicMock(return_value={"name": "agent-2"})
        result = api_key_client.update_inference_deployment(
            "agent-1",
            new_name="agent-2",
            enabled=False,
            experiment_name="exp1",
        )
        assert result == {"name": "agent-2"}
        api_key_client._request.assert_called_once_with(
            "PATCH",
            "/api/cli/v1/inference/deployments",
            json={
                "name": "agent-1",
                "experimentName": "exp1",
                "new_name": "agent-2",
                "enabled": False,
            },
        )

    def test_update_inference_deployment_sends_description(self, api_key_client):
        api_key_client._request = MagicMock(return_value={"name": "agent-1"})

        result = api_key_client.update_inference_deployment(
            "agent-1", description="serving"
        )

        assert result == {"name": "agent-1"}
        assert api_key_client._request.call_args.kwargs["json"]["description"] == (
            "serving"
        )

    def test_update_inference_deployment_requires_a_name(self, api_key_client):
        api_key_client._request = MagicMock()

        with pytest.raises(ArenaAPIError, match="deployment name is required"):
            api_key_client.update_inference_deployment("  ", new_name="agent-2")

        api_key_client._request.assert_not_called()

    def test_delete_inference_deployment(self, api_key_client):
        api_key_client._request = MagicMock(return_value={"success": True})
        result = api_key_client.delete_inference_deployment(
            "agent-1", project_name="proj"
        )
        assert result == {"success": True}
        api_key_client._request.assert_called_once_with(
            "DELETE",
            "/api/cli/v1/inference/deployments",
            params={"name": "agent-1", "projectName": "proj"},
        )

    def test_delete_inference_deployment_requires_a_name(self, api_key_client):
        api_key_client._request = MagicMock()

        with pytest.raises(ArenaAPIError, match="deployment name is required"):
            api_key_client.delete_inference_deployment("  ")

        api_key_client._request.assert_not_called()

    def test_deploy_agent_sends_gpu_request(self, api_key_client):
        api_key_client._request = MagicMock(return_value={"deployed": True})

        api_key_client.deploy_agent("exp1", num_gpus=4, gpu_type="h100-80")

        api_key_client._request.assert_called_once_with(
            "POST",
            "/api/cli/v1/inference/deploy",
            json={
                "experiment_name": "exp1",
                "checkpoint": None,
                "numGpus": 4,
                "gpuType": "h100-80",
            },
        )

    def test_deploy_agent_omits_unset_gpu_request(self, api_key_client):
        api_key_client._request = MagicMock(return_value={"deployed": True})

        api_key_client.deploy_agent("exp1")

        payload = api_key_client._request.call_args[1]["json"]
        assert "numGpus" not in payload
        assert "gpuType" not in payload

    def test_deploy_agent_rejects_zero_gpus(self, api_key_client):
        api_key_client._request = MagicMock(return_value={"deployed": True})

        with pytest.raises(ArenaValidationError, match="num_gpus must be at least 1"):
            api_key_client.deploy_agent("exp1", num_gpus=0)

        api_key_client._request.assert_not_called()

    def test_deploy_agent_rejects_unknown_memory_scope(self, api_key_client):
        api_key_client._request = MagicMock(return_value={"deployed": True})
        with pytest.raises(ArenaValidationError, match="Unknown memory scope"):
            api_key_client.deploy_agent("exp1", memory_scope="team")
        api_key_client._request.assert_not_called()

    def test_list_inference_deployments(self, api_key_client):
        api_key_client._request = MagicMock(
            return_value=[{"name": "dep1"}, {"name": "dep2"}]
        )
        result = api_key_client.list_inference_deployments(experiment_name="exp1")
        assert result == [{"name": "dep1"}, {"name": "dep2"}]

    def test_list_inference_deployments_non_list_response(self, api_key_client):
        api_key_client._request = MagicMock(return_value="unexpected")
        result = api_key_client.list_inference_deployments()
        assert result == []

    def test_list_inference_deployments_filters_non_dicts(self, api_key_client):
        api_key_client._request = MagicMock(
            return_value=[{"name": "dep1"}, "garbage", 42]
        )
        result = api_key_client.list_inference_deployments()
        assert result == [{"name": "dep1"}]

    def test_fetch_deployment_for_inference_single_match(self, api_key_client):
        api_key_client._request = MagicMock(
            return_value={
                "name": "my-dep",
                "spec": {"url": "http://x"},
                "api_key": "key",
            }
        )
        result = api_key_client._fetch_deployment_for_inference("my-dep")
        assert result == {
            "name": "my-dep",
            "spec": {"url": "http://x"},
            "api_key": "key",
        }
        api_key_client._request.assert_called_once_with(
            "GET",
            "/api/cli/v1/inference/deployments/one",
            params={"name": "my-dep"},
        )

    def test_fetch_deployment_for_inference_no_match_raises(self, api_key_client):
        api_key_client._request = MagicMock(
            side_effect=ArenaAPIError("not found", status_code=404)
        )
        with pytest.raises(ArenaAPIError, match="not found"):
            api_key_client._fetch_deployment_for_inference("missing")

    def test_fetch_deployment_for_inference_multiple_raises(self, api_key_client):
        api_key_client._request = MagicMock(
            side_effect=ArenaAPIError("ambiguous", status_code=400)
        )
        with pytest.raises(ArenaAPIError, match="ambiguous"):
            api_key_client._fetch_deployment_for_inference("d")

    def test_fetch_deployment_for_inference_preserves_existing_hint(
        self, api_key_client
    ):
        original = ArenaAPIError(
            "deployment query failed",
            status_code=400,
            cli_hint="Run 'arena login' first.",
        )
        api_key_client._request = MagicMock(side_effect=original)
        with pytest.raises(ArenaAPIError) as exc_info:
            api_key_client._fetch_deployment_for_inference("dep")
        # An error that already carries a hint propagates unchanged, rather than
        # being replaced with the disambiguation hint.
        assert exc_info.value is original
        assert exc_info.value.cli_hint == "Run 'arena login' first."

    def test_fetch_deployment_for_inference_non_dict_raises(self, api_key_client):
        api_key_client._request = MagicMock(return_value="not a dict")
        with pytest.raises(ArenaAPIError, match="Unexpected deployment detail"):
            api_key_client._fetch_deployment_for_inference("dep")

    def test_fetch_deployment_for_inference_empty_name_raises(self, api_key_client):
        with pytest.raises(ArenaAPIError, match="deployment name is required"):
            api_key_client._fetch_deployment_for_inference("   ")

    def test_deployment_lookup_params(self):
        params = ArenaClient._deployment_lookup_params(
            name=" dep ",
            experiment_name=" exp ",
            project_name=" proj ",
        )
        assert params == {
            "name": "dep",
            "experimentName": "exp",
            "projectName": "proj",
        }


class TestDeploymentUrl:
    def test_happy_path(self):
        row = {"url": "http://inference.example.com"}
        assert ArenaClient._deployment_url(row) == "http://inference.example.com"

    def test_missing_url_raises(self):
        with pytest.raises(ArenaAPIError, match="no inference URL"):
            ArenaClient._deployment_url({})

    def test_empty_url_raises(self):
        with pytest.raises(ArenaAPIError, match="no inference URL"):
            ArenaClient._deployment_url({"url": "  "})

    def test_strips_whitespace(self):
        assert ArenaClient._deployment_url({"url": " http://x "}) == "http://x"


class TestEnsureInferenceBinding:
    @patch("agilerl.client.save_binding")
    @patch("agilerl.client.load_binding")
    def test_returns_cached_when_not_refresh(
        self, mock_load, mock_save, api_key_client
    ):
        mock_load.return_value = "http://cached"
        result = api_key_client._ensure_inference_binding("my-dep")
        assert result == "http://cached"
        mock_save.assert_not_called()

    @patch("agilerl.client.save_binding")
    @patch("agilerl.client.load_binding")
    def test_fetches_and_caches_on_refresh(self, mock_load, mock_save, api_key_client):
        mock_load.return_value = "http://cached"
        api_key_client._fetch_deployment_for_inference = MagicMock(
            return_value={"url": "http://new"}
        )
        result = api_key_client._ensure_inference_binding("my-dep", refresh=True)
        assert result == "http://new"
        mock_save.assert_called_once_with("my-dep", "http://new")

    @patch("agilerl.client.save_binding")
    @patch("agilerl.client.load_binding")
    def test_fetches_when_no_cache(self, mock_load, mock_save, api_key_client):
        mock_load.return_value = None
        api_key_client._fetch_deployment_for_inference = MagicMock(
            return_value={"url": "http://new"}
        )
        result = api_key_client._ensure_inference_binding("dep")
        assert result == "http://new"
        mock_save.assert_called_once_with("dep", "http://new")

    @patch("agilerl.client.save_binding")
    @patch("agilerl.client.load_binding")
    def test_ignores_any_api_key_the_row_still_carries(
        self, mock_load, mock_save, api_key_client
    ):
        mock_load.return_value = None
        api_key_client._fetch_deployment_for_inference = MagicMock(
            return_value={"url": "http://new", "api_key": "legacy-secret"}
        )
        api_key_client._ensure_inference_binding("dep")
        mock_save.assert_called_once_with("dep", "http://new")


class TestOpenInferenceAgent:
    @patch("agilerl.client.Agent")
    def test_returns_agent_instance(self, mock_agent_cls, api_key_client):
        api_key_client._ensure_inference_binding = MagicMock(return_value="http://url")
        mock_agent = MagicMock()
        mock_agent_cls.return_value = mock_agent

        result = api_key_client.open_inference_agent("dep1")

        kwargs = mock_agent_cls.call_args[1]
        assert mock_agent_cls.call_args[0] == ("http://url",)
        assert kwargs["api_key"]() == "test-key"
        assert kwargs["org_key"] is None
        assert kwargs["external_user_id"] is None
        assert kwargs["timeout"] == api_key_client._request_timeout
        assert kwargs["assertion_source"] == api_key_client._mint_deployment_assertion
        assert result is mock_agent

    @patch("agilerl.client.Agent")
    def test_forwards_the_pat_when_the_client_has_one(
        self, mock_agent_cls, api_key_client
    ):
        api_key_client._ensure_inference_binding = MagicMock(return_value="http://url")
        api_key_client._api_key = "arena_pat_abc"
        api_key_client._tokens.access_token = "jwt-123"

        api_key_client.open_inference_agent("dep1")

        assert mock_agent_cls.call_args[1]["api_key"]() == "arena_pat_abc"

    @patch("agilerl.client.Agent")
    def test_falls_back_to_the_oauth_token(self, mock_agent_cls, token_client):
        token_client._ensure_inference_binding = MagicMock(return_value="http://url")

        token_client.open_inference_agent("dep1")

        assert mock_agent_cls.call_args[1]["api_key"]() == "tok_access"

    @patch("agilerl.client.Agent")
    def test_refreshes_an_expiring_oauth_token_when_the_agent_asks(
        self, mock_agent_cls, token_client
    ):
        # Arrange
        token_client._ensure_inference_binding = MagicMock(return_value="http://url")
        token_client._tokens.access_token = _jwt_with_exp(int(time.time()) + 3600)
        token_client.open_inference_agent("dep1")
        credential = mock_agent_cls.call_args[1]["api_key"]
        token_client._tokens.access_token = _jwt_with_exp(int(time.time()) + 30)
        token_client._auth.refresh_access_token = MagicMock(
            return_value={"access_token": "tok_fresh", "refresh_token": "r2"}
        )

        # Act
        sent = credential()

        # Assert
        assert sent == "tok_fresh"

    @patch("agilerl.client.Agent")
    def test_no_credential_passes_none(self, mock_agent_cls, api_key_client):
        api_key_client._ensure_inference_binding = MagicMock(return_value="http://url")
        api_key_client._api_key = None
        api_key_client._tokens.access_token = None

        api_key_client.open_inference_agent("dep1")

        assert mock_agent_cls.call_args[1]["api_key"]() is None

    @patch("agilerl.client.Agent")
    def test_forwards_org_key_and_external_user_id(self, mock_agent_cls):
        with patch("agilerl.auth.KeycloakOpenID"):
            client = ArenaClient(
                org_key="arena_org_secret",
                external_user_id="partner-user-1",
            )
        client._ensure_inference_binding = MagicMock(return_value="http://url")

        client.open_inference_agent("dep1")

        kwargs = mock_agent_cls.call_args[1]
        assert kwargs["api_key"] is None
        assert kwargs["org_key"] == "arena_org_secret"
        assert kwargs["external_user_id"] == "partner-user-1"

    @patch("agilerl.client.Agent")
    def test_custom_timeout(self, mock_agent_cls, api_key_client):
        api_key_client._ensure_inference_binding = MagicMock(return_value="http://url")
        api_key_client.open_inference_agent("dep", timeout=120)
        call_kwargs = mock_agent_cls.call_args[1]
        assert call_kwargs["timeout"] == 120

    @patch("agilerl.client.Agent")
    def test_forwards_refresh_and_filters(self, mock_agent_cls, api_key_client):
        api_key_client._ensure_inference_binding = MagicMock(return_value="http://url")
        api_key_client.open_inference_agent(
            "dep", refresh=True, experiment_name="e", project_name="p"
        )
        api_key_client._ensure_inference_binding.assert_called_once_with(
            "dep", refresh=True, experiment_name="e", project_name="p"
        )


def _capabilities_response(
    *, status_code=200, is_success=True, json_value=None, raise_json=False
):
    """Build a fake httpx response for ``_get_cli_capabilities`` tests."""
    resp = MagicMock()
    resp.status_code = status_code
    resp.is_success = is_success
    resp.text = "error body"
    if raise_json:
        resp.json.side_effect = ValueError("not json")
    else:
        resp.json.return_value = json_value
    return resp


class TestRewindUploadFiles:
    def test_rewinds_seekable_payload(self):
        import io

        buf = io.BytesIO(b"payload")
        buf.seek(7)  # simulate a consumed stream after a failed attempt
        files = {"manifest": ("manifest.json", buf, "application/json")}
        ArenaClient._rewind_upload_files(files)
        assert buf.tell() == 0

    def test_handles_none_and_non_seekable_entries(self):
        # No tuple payload and a non-seekable payload must both be ignored.
        ArenaClient._rewind_upload_files(None)
        ArenaClient._rewind_upload_files({"a": ("name", object(), "text/plain")})

    def test_rewinds_list_multipart_entries(self):
        import io

        buf = io.BytesIO(b"payload")
        buf.seek(7)
        files = [("file", ("train.parquet", buf, "application/vnd.apache.parquet"))]
        ArenaClient._rewind_upload_files(files)
        assert buf.tell() == 0

    def test_skips_non_tuple_multipart_values(self):
        ArenaClient._rewind_upload_files({"a": "not-a-tuple"})
        ArenaClient._rewind_upload_files({"a": ("only-name",)})
        ArenaClient._close_upload_files([("file", "not-a-tuple")])


class TestGetCliCapabilities:
    def test_returns_cached_without_refetch(self, api_key_client):
        api_key_client._cli_capabilities_cache = {"schemaVersion": 1}
        with patch.object(api_key_client._http, "request") as request:
            result = api_key_client._get_cli_capabilities()
        assert result == {"schemaVersion": 1}
        request.assert_not_called()

    def test_returns_none_on_http_error(self, api_key_client):
        api_key_client._cli_capabilities_cache = {"stale": True}
        with patch.object(api_key_client, "_auth_headers", return_value={}):
            with patch.object(
                api_key_client._http,
                "request",
                side_effect=httpx.ConnectError("connection refused"),
            ):
                result = api_key_client._get_cli_capabilities(force_refresh=True)
        assert result is None
        assert api_key_client._cli_capabilities_cache is None

    def test_returns_none_on_404(self, api_key_client):
        resp = _capabilities_response(status_code=404, is_success=False)
        with patch.object(api_key_client, "_auth_headers", return_value={}):
            with patch.object(api_key_client._http, "request", return_value=resp):
                assert api_key_client._get_cli_capabilities(force_refresh=True) is None

    @pytest.mark.parametrize("status_code", [401, 403])
    def test_returns_none_on_unauthorized(self, api_key_client, status_code: int):
        resp = _capabilities_response(status_code=status_code, is_success=False)
        with patch.object(api_key_client, "_auth_headers", return_value={}):
            with patch.object(api_key_client._http, "request", return_value=resp):
                assert api_key_client._get_cli_capabilities(force_refresh=True) is None

    def test_raises_on_other_error_status(self, api_key_client):
        resp = _capabilities_response(status_code=500, is_success=False)
        with patch.object(api_key_client, "_auth_headers", return_value={}):
            with patch.object(api_key_client._http, "request", return_value=resp):
                with pytest.raises(ArenaAPIError):
                    api_key_client._get_cli_capabilities(force_refresh=True)

    def test_returns_none_when_envelope_not_ok(self, api_key_client):
        resp = _capabilities_response(json_value={"ok": False})
        with patch.object(api_key_client, "_auth_headers", return_value={}):
            with patch.object(api_key_client._http, "request", return_value=resp):
                assert api_key_client._get_cli_capabilities(force_refresh=True) is None

    def test_returns_none_when_data_not_dict(self, api_key_client):
        resp = _capabilities_response(json_value={"ok": True, "data": "nope"})
        with patch.object(api_key_client, "_auth_headers", return_value={}):
            with patch.object(api_key_client._http, "request", return_value=resp):
                assert api_key_client._get_cli_capabilities(force_refresh=True) is None

    def test_returns_none_when_auth_headers_fail(self, api_key_client):
        api_key_client._cli_capabilities_cache = {"stale": True}

        with patch.object(
            api_key_client,
            "_auth_headers",
            side_effect=ArenaAuthError("not signed in"),
        ):
            result = api_key_client._get_cli_capabilities(force_refresh=True)

        assert result is None
        assert api_key_client._cli_capabilities_cache is None


class TestValidateManifestInvoke:
    def test_rejects_non_string_path(self, api_key_client):
        with pytest.raises(ArenaValidationError, match="invalid BYOC command"):
            api_key_client._validate_manifest_invoke(
                {"path": 123, "method": "GET", "responseKind": "json"}
            )


class TestPartitionManifestArgs:
    def test_skips_absent_optional_and_defaults_empty_body(self, api_key_client):
        params = [{"in": "body", "name": "x", "required": False, "type": "string"}]
        query, body = api_key_client._partition_manifest_args(
            method="POST", params_list=params, parsed_args={}
        )
        # Optional + absent -> skipped; body still defaults to {} when expected.
        assert query == {}
        assert body == {}

    def test_raises_when_required_value_is_none(self, api_key_client):
        params = [{"in": "body", "name": "x", "required": True, "type": "string"}]
        with pytest.raises(ArenaValidationError, match="Missing required argument"):
            api_key_client._partition_manifest_args(
                method="POST", params_list=params, parsed_args={"x": None}
            )

    def test_skips_optional_none_value(self, api_key_client):
        params = [{"in": "query", "name": "x", "required": False, "type": "string"}]
        query, body = api_key_client._partition_manifest_args(
            method="GET", params_list=params, parsed_args={"x": None}
        )
        assert query == {}
        assert body is None


class TestOpenInferenceAgentAfterARedeploy:
    """A redeploy moves the URL, leaving the cached one answering 404."""

    @staticmethod
    def _binding(client, *urls):
        """Return each url in turn, so refresh=True yields the next one."""
        client._ensure_inference_binding = MagicMock(side_effect=list(urls))

    @patch("agilerl.client.Agent")
    def test_a_404_refetches_the_binding_and_retries(
        self, mock_agent_cls, api_key_client
    ):
        self._binding(api_key_client, "http://stale", "http://fresh")
        agent = MagicMock()
        mock_agent_cls.side_effect = [
            ArenaInferenceError(status_code=404, detail="No details"),
            agent,
        ]

        result = api_key_client.open_inference_agent("dep1")

        assert result is agent
        assert [c.args[0] for c in mock_agent_cls.call_args_list] == [
            "http://stale",
            "http://fresh",
        ]
        assert api_key_client._ensure_inference_binding.call_args_list[1].kwargs[
            "refresh"
        ]

    @patch("agilerl.client.Agent")
    def test_the_refetch_carries_the_disambiguating_names(
        self, mock_agent_cls, api_key_client
    ):
        self._binding(api_key_client, "http://stale", "http://fresh")
        mock_agent_cls.side_effect = [
            ArenaInferenceError(status_code=404, detail=""),
            MagicMock(),
        ]

        api_key_client.open_inference_agent(
            "dep1", experiment_name="exp1", project_name="proj1"
        )

        retry = api_key_client._ensure_inference_binding.call_args_list[1].kwargs
        assert retry["experiment_name"] == "exp1"
        assert retry["project_name"] == "proj1"

    @patch("agilerl.client.Agent")
    def test_an_unchanged_url_raises_rather_than_retrying(
        self, mock_agent_cls, api_key_client
    ):
        self._binding(api_key_client, "http://same", "http://same")
        original = ArenaInferenceError(status_code=404, detail="No details")
        mock_agent_cls.side_effect = original

        with pytest.raises(ArenaInferenceError) as exc_info:
            api_key_client.open_inference_agent("dep1")

        assert exc_info.value is original
        assert mock_agent_cls.call_count == 1

    @patch("agilerl.client.Agent")
    def test_refresh_already_requested_does_not_retry(
        self, mock_agent_cls, api_key_client
    ):
        self._binding(api_key_client, "http://url")
        mock_agent_cls.side_effect = ArenaInferenceError(status_code=404, detail="")

        with pytest.raises(ArenaInferenceError):
            api_key_client.open_inference_agent("dep1", refresh=True)

        assert mock_agent_cls.call_count == 1
        assert api_key_client._ensure_inference_binding.call_count == 1

    @pytest.mark.parametrize("status", [500, 503, 0])
    @patch("agilerl.client.Agent")
    def test_other_failures_are_not_a_moved_deployment(
        self, mock_agent_cls, api_key_client, status
    ):
        """A pod that is down answers on the right URL; refetching would not help."""
        self._binding(api_key_client, "http://url")
        mock_agent_cls.side_effect = ArenaInferenceError(
            status_code=status, detail="no healthy upstream"
        )

        with pytest.raises(ArenaInferenceError):
            api_key_client.open_inference_agent("dep1")

        assert mock_agent_cls.call_count == 1
        assert api_key_client._ensure_inference_binding.call_count == 1

    @patch("agilerl.client.Agent")
    def test_an_auth_error_is_not_retried(self, mock_agent_cls, api_key_client):
        self._binding(api_key_client, "http://url")
        mock_agent_cls.side_effect = ArenaAuthError("nope")

        with pytest.raises(ArenaAuthError):
            api_key_client.open_inference_agent("dep1")

        assert mock_agent_cls.call_count == 1

    @patch("agilerl.client.Agent")
    def test_the_move_is_logged(self, mock_agent_cls, api_key_client, caplog):
        self._binding(api_key_client, "http://stale", "http://fresh")
        mock_agent_cls.side_effect = [
            ArenaInferenceError(status_code=404, detail=""),
            MagicMock(),
        ]

        with caplog.at_level(logging.INFO, logger="agilerl.client"):
            api_key_client.open_inference_agent("dep1")

        assert "moved to http://fresh" in caplog.text

    def test_a_real_agent_recovers_from_the_stale_url(self, api_key_client):
        """End to end through a real Agent: the stale URL 404s, the fresh one serves."""
        seen: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen.append(request.url.host)
            if request.url.host == "stale":
                return httpx.Response(404, text="")
            return httpx.Response(
                200, json={"success": True, "agent": {"algo": "GRPO", "llm": True}}
            )

        real_client = httpx.Client

        def fake_client(**kwargs):
            return real_client(transport=httpx.MockTransport(handler), **kwargs)

        self._binding(api_key_client, "http://stale", "http://fresh")
        with patch("agilerl.inference.agent.httpx.Client", fake_client):
            agent = api_key_client.open_inference_agent("dep1")

        assert seen == ["stale", "fresh"]
        assert agent.metadata is not None
        assert agent.metadata.agent.algo == "GRPO"
        assert repr(agent) == "<Agent endpoint='http://fresh'>"


class TestByocDeploymentAssertion:
    """A deployment on a customer's cluster only sees the assertion Arena mints."""

    def test_generate_sends_an_assertion_minted_by_the_platform(self, api_key_client):
        minted: list[tuple[str, str | None]] = []
        pod_seen: list[tuple[str, str | None, str | None]] = []

        def platform(request: httpx.Request) -> httpx.Response:
            minted.append((request.url.path, request.headers.get("authorization")))
            return httpx.Response(
                200,
                json={
                    "assertion": "arena_dpa_abc",
                    "header": "x-arena-deployment-assertion",
                    "expires_in": 60,
                },
            )

        def pod(request: httpx.Request) -> httpx.Response:
            assertion = request.headers.get("x-arena-deployment-assertion")
            pod_seen.append((request.url.path, assertion, request.method))
            if request.url.path == "/status":
                return httpx.Response(
                    200, json={"deployment_id": "658", "agent": {"llm": True}}
                )
            if assertion != "arena_dpa_abc":
                return httpx.Response(401, json={})
            return httpx.Response(200, text="52")

        _quote_transport(api_key_client, platform)
        api_key_client._ensure_inference_binding = MagicMock(
            return_value="https://dep.on-prem.example"
        )
        real_client = httpx.Client
        with patch(
            "agilerl.inference.agent.httpx.Client",
            lambda **kw: real_client(transport=httpx.MockTransport(pod), **kw),
        ):
            agent = api_key_client.open_inference_agent("dep1")

        assert "".join(agent.generate_stream("What is 12 + 40?")) == "52"
        assert minted == [
            ("/api/deployments/658/inference-assertion", "Bearer test-key")
        ]
        assert pod_seen[-1] == ("/generate_stream", "arena_dpa_abc", "POST")


class TestListModels:
    def test_returns_catalog_rows(self, api_key_client):
        catalog = [
            {
                "model_name": "ibm-granite/granite-3.3-2b-instruct",
                "num_params": 2_000_000_000,
                "max_context_length": 8192,
            }
        ]
        api_key_client._request = MagicMock(return_value=catalog)

        result = api_key_client.list_models()

        api_key_client._request.assert_called_once_with("GET", "/api/cli/v1/models")
        assert result == catalog

    def test_empty_catalog(self, api_key_client):
        api_key_client._request = MagicMock(return_value=[])

        result = api_key_client.list_models()

        assert result == []


class TestGetModelInfo:
    def test_posts_model_name(self, api_key_client):
        info = {
            "modules": ["q_proj", "v_proj"],
            "parameters": 2_000_000_000,
            "lora_info": {"target_modules": ["q_proj", "v_proj"]},
            "num_params": 2_000_000_000,
            "max_context_length": 8192,
        }
        api_key_client._request = MagicMock(return_value=info)

        result = api_key_client.get_model_info("ibm-granite/granite-3.3-2b-instruct")

        api_key_client._request.assert_called_once_with(
            "POST",
            "/api/cli/v1/models/info",
            json={"model_name": "ibm-granite/granite-3.3-2b-instruct"},
        )
        assert result == info


class TestGetDefaultRunSpec:
    def test_algorithm_and_dataset_name(self, api_key_client):
        spec = {"algorithm": {"name": "GRPO"}, "network": {}}
        api_key_client._request = MagicMock(return_value=spec)

        result = api_key_client.get_default_run_spec("GRPO", dataset_name="countdown")

        api_key_client._request.assert_called_once_with(
            "GET",
            "/api/cli/v1/experiments/run-spec/default",
            params={"algorithm": "GRPO", "datasetName": "countdown"},
        )
        assert result == spec

    def test_env_query_params(self, api_key_client):
        api_key_client._request = MagicMock(return_value={"algorithm": {}})

        api_key_client.get_default_run_spec(
            "LLMPPO",
            env_name="ticket-sim",
            env_version="v1",
            env_entrypoint="ticket_sim:TicketEnv",
        )

        api_key_client._request.assert_called_once_with(
            "GET",
            "/api/cli/v1/experiments/run-spec/default",
            params={
                "algorithm": "LLMPPO",
                "gymEnv": "ticket-sim",
                "gymEnvVersion": "v1",
                "gymEnvEntrypoint": "ticket_sim:TicketEnv",
            },
        )

    def test_omits_unset_optional_params(self, api_key_client):
        api_key_client._request = MagicMock(return_value={})

        api_key_client.get_default_run_spec("GRPO")

        api_key_client._request.assert_called_once_with(
            "GET",
            "/api/cli/v1/experiments/run-spec/default",
            params={"algorithm": "GRPO"},
        )

    def test_optional_field_dataset_name_and_pretrained_model(self, api_key_client):
        api_key_client._request = MagicMock(return_value={"name": "GRPO"})

        api_key_client.get_default_run_spec(
            "GRPO",
            dataset_name="countdown",
            field="algorithm",
            pretrained_model_name_or_path="ibm-granite/granite-3.3-2b-instruct",
        )

        api_key_client._request.assert_called_once_with(
            "GET",
            "/api/cli/v1/experiments/run-spec/default",
            params={
                "algorithm": "GRPO",
                "datasetName": "countdown",
                "field": "algorithm",
                "pretrainedModelNameOrPath": "ibm-granite/granite-3.3-2b-instruct",
            },
        )

    @pytest.mark.parametrize("algorithm", ["PPO", "Recurrent PPO", "MATD3"])
    def test_classic_rl_is_refused_before_any_request(self, api_key_client, algorithm):
        api_key_client._request = MagicMock()

        with pytest.raises(
            ArenaValidationError, match="Classic RL is no longer supported in Arena"
        ):
            api_key_client.get_default_run_spec(algorithm, env_name="my-gym-env")

        api_key_client._request.assert_not_called()

    def test_an_unregistered_algorithm_is_left_to_the_server(self, api_key_client):
        api_key_client._request = MagicMock(return_value={})

        api_key_client.get_default_run_spec("Supervised", dataset_name="tabular")

        api_key_client._request.assert_called_once()


class TestArenaClientVersionSignals:
    @pytest.fixture(autouse=True)
    def fresh_process(self) -> None:
        announce_update.cache_clear()

    @staticmethod
    def _client(
        monkeypatch: pytest.MonkeyPatch,
        handler: Callable[[httpx.Request], httpx.Response],
    ) -> ArenaClient:
        real_client = httpx.Client
        monkeypatch.setattr(
            "agilerl.client.httpx.Client",
            lambda **kwargs: real_client(
                transport=httpx.MockTransport(handler), **kwargs
            ),
        )
        with patch("agilerl.auth.KeycloakOpenID"):
            return ArenaClient(api_key="test-key")

    def test_every_request_sends_the_client_version(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Arrange
        seen: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen.append(request)
            return httpx.Response(200, json={"ok": True, "data": []})

        client = self._client(monkeypatch, handler)

        # Act
        client.list_models()

        # Assert
        assert seen[0].headers[CLIENT_VERSION_HEADER] == __version__
        assert seen[0].headers["Authorization"] == "Bearer test-key"

    UPGRADE_DESCRIPTION = (
        "agilerl 0.9.0 is older than 1.0.0, the oldest version this Arena "
        'supports. Update with: pip install -U "agilerl>=1.0.0"'
    )

    def _upgrade_required(self, request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            426,
            json={
                "error": "client_upgrade_required",
                "description": self.UPGRADE_DESCRIPTION,
            },
        )

    def test_upgrade_required_shows_the_server_description_once(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Arrange
        client = self._client(monkeypatch, self._upgrade_required)

        # Act
        with pytest.raises(ArenaAPIError) as raised:
            client.list_models()

        # Assert
        assert raised.value.status_code == 426
        assert raised.value.detail == self.UPGRADE_DESCRIPTION
        assert raised.value.extras == {}
        assert str(raised.value).count("pip install") == 1

    def test_upgrade_required_on_the_capabilities_fetch_raises(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        client = self._client(monkeypatch, self._upgrade_required)

        with pytest.raises(ArenaAPIError) as raised:
            client._get_cli_capabilities(force_refresh=True)

        assert raised.value.status_code == 426
        assert str(raised.value) == f"API error (426): {self.UPGRADE_DESCRIPTION}"

    def test_an_update_header_prints_one_notice(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        # Arrange
        client = self._client(
            monkeypatch,
            lambda request: httpx.Response(
                200,
                json={"ok": True, "data": []},
                headers={CLIENT_UPDATE_HEADER: "9.9.9"},
            ),
        )

        # Act
        client.list_models()
        client.list_models()

        # Assert
        assert capsys.readouterr().err == (
            f"agilerl 9.9.9 is available (you have {__version__}). "
            f"Run: {sys.executable} -m pip install -U agilerl\n"
        )


def _logs_page(
    lines: list[dict[str, Any]],
    *,
    status: str = "Running",
    next_after: int | None = None,
    has_more: bool = False,
    failure_reason: str | None = None,
) -> dict[str, Any]:
    return {
        "experiment_name": "exp1",
        "status": status,
        "failure_reason": failure_reason,
        "last_modified": "2026-11-23T10:00:00+00:00",
        "lines": lines,
        "next_after": next_after,
        "has_more": has_more,
    }


def _log_line(timestamp: int, message: str) -> dict[str, Any]:
    return {"timestamp": timestamp, "severity": "INFO", "message": message}


class TestArenaClientExperimentStatusAndLogs:
    def test_status_sends_the_name_and_project(self, api_key_client):
        api_key_client._request = MagicMock(return_value={"status": "Failed"})

        result = api_key_client.get_experiment_status("exp1", project="proj")

        api_key_client._request.assert_called_once_with(
            "GET",
            "/api/cli/v1/experiments/status",
            params={"experiment_name": "exp1", "project": "proj"},
        )
        assert result == {"status": "Failed"}

    def test_logs_sends_only_the_paging_options_given(self, api_key_client):
        api_key_client._request = MagicMock(return_value=_logs_page([]))
        api_key_client._resolve_project = MagicMock(return_value=None)

        api_key_client.get_experiment_logs("exp1", tail=20, level="warning")

        api_key_client._request.assert_called_once_with(
            "GET",
            "/api/cli/v1/experiments/logs",
            params={"experiment_name": "exp1", "tail": 20, "level": "warning"},
        )

    def test_iter_pages_forward_until_the_server_has_no_more(self, api_key_client):
        api_key_client._resolve_project = MagicMock(return_value=None)
        api_key_client._request = MagicMock(
            side_effect=[
                _logs_page([_log_line(1, "a")], next_after=1, has_more=True),
                _logs_page([_log_line(2, "b")], next_after=2),
            ]
        )

        pages = list(api_key_client.iter_experiment_logs("exp1"))

        assert [line["message"] for page in pages for line in page["lines"]] == [
            "a",
            "b",
        ]
        second_call = api_key_client._request.call_args_list[1]
        assert second_call.kwargs["params"]["after"] == 1

    def test_follow_polls_until_the_run_ends_and_a_poll_is_empty(self, api_key_client):
        api_key_client._resolve_project = MagicMock(return_value=None)
        api_key_client._request = MagicMock(
            side_effect=[
                _logs_page([_log_line(1, "a")], next_after=1),
                _logs_page([], next_after=1),
                _logs_page([_log_line(2, "b")], status="Failed", next_after=2),
                _logs_page(
                    [],
                    status="Failed",
                    next_after=2,
                    failure_reason="Out of GPU memory.",
                ),
            ]
        )

        with patch("agilerl.client.time.sleep") as sleep:
            pages = list(
                api_key_client.iter_experiment_logs("exp1", tail=50, follow=True)
            )

        assert len(pages) == 4
        assert pages[-1]["failure_reason"] == "Out of GPU memory."
        assert sleep.call_count == 3
        first_call = api_key_client._request.call_args_list[0]
        assert first_call.kwargs["params"]["tail"] == 50

    def test_without_follow_a_running_experiment_stops_after_the_last_page(
        self, api_key_client
    ):
        api_key_client._resolve_project = MagicMock(return_value=None)
        api_key_client._request = MagicMock(
            return_value=_logs_page([], next_after=None)
        )

        pages = list(api_key_client.iter_experiment_logs("exp1"))

        assert len(pages) == 1


class TestArenaClientByExperimentName:
    def test_unique_name_sends_no_project(self, api_key_client):
        # Arrange
        api_key_client._request = MagicMock(return_value={"status": "Running"})
        api_key_client.get_default_project = MagicMock(return_value="stale-default")

        # Act
        result = api_key_client.get_experiment_status("exp1")

        # Assert
        assert result == {"status": "Running"}
        api_key_client._request.assert_called_once_with(
            "GET",
            "/api/cli/v1/experiments/status",
            params={"experiment_name": "exp1"},
        )

    def test_ambiguous_name_retries_in_the_default_project(self, api_key_client):
        # Arrange
        ambiguous = ArenaAPIError(
            "ambiguous: 2 experiments named 'exp1'; pass project or projectName",
            status_code=400,
        )
        api_key_client._request = MagicMock(
            side_effect=[ambiguous, {"status": "Running"}]
        )
        api_key_client.get_default_project = MagicMock(return_value="my-default")

        # Act
        result = api_key_client.get_experiment_status("exp1")

        # Assert
        assert result == {"status": "Running"}
        assert api_key_client._request.call_args.kwargs["params"] == {
            "experiment_name": "exp1",
            "project": "my-default",
        }

    def test_ambiguous_name_without_a_default_raises(self, api_key_client):
        api_key_client._request = MagicMock(
            side_effect=ArenaAPIError("ambiguous: 2 experiments", status_code=400)
        )
        api_key_client.get_default_project = MagicMock(return_value=None)

        with pytest.raises(ArenaAPIError, match="ambiguous"):
            api_key_client.get_experiment_status("exp1")

    def test_other_errors_do_not_retry(self, api_key_client):
        api_key_client._request = MagicMock(
            side_effect=ArenaAPIError("Not found", status_code=404)
        )
        api_key_client.get_default_project = MagicMock(return_value="my-default")

        with pytest.raises(ArenaAPIError, match="Not found"):
            api_key_client.get_experiment_status("exp1")

        assert api_key_client._request.call_count == 1
