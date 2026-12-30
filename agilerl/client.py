# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""HTTP client for Arena's API (``/api/...``), authenticated with a CLI key."""

from __future__ import annotations

import os
import time
from collections.abc import Iterator
from contextlib import closing
from email.utils import parsedate_to_datetime
from types import TracebackType
from typing import Any, TypeAlias
from urllib.parse import quote

import click
import httpx
from typing_extensions import Self

from agilerl.client_version import (
    CLIENT_VERSION_HEADER,
    UPGRADE_REQUIRED_ERROR,
    __version__,
)
from agilerl.config import BASE_URL, stored_key
from agilerl.exceptions import (
    ArenaAPIError,
    ArenaAuthError,
    ArenaCheckpointsInUseError,
    ArenaClientUpgradeRequiredError,
    ArenaConflictError,
    ArenaNotFoundError,
    ArenaPermissionError,
    ArenaResumeNotConfirmedError,
    ArenaRouteMissingError,
    ArenaValidationError,
    error_body,
    error_message,
)

API_KEY_ENV = "ARENA_API_KEY"
BASE_URL_ENV = "ARENA_BASE_URL"
# Longer than Arena's own 60 s, so its answer arrives before the client gives up.
DEFAULT_TIMEOUT_SECONDS = 75
DEFAULT_CONNECT_TIMEOUT_SECONDS = 30
MAX_RATE_LIMIT_RETRIES = 5
VALIDATION_STATUSES = frozenset({400, 422})
# A parsed JSON body: whatever shape the route returns.
JsonValue: TypeAlias = Any


def http_timeout(seconds: float | None) -> httpx.Timeout:
    """Turn a timeout setting into httpx's limits; httpx itself reads ``None`` as no limit.

    :param seconds: The limit for connecting and for answering, or ``None`` for the defaults.
    :return: The limits to pass to httpx.
    """
    if seconds is None:
        return httpx.Timeout(
            DEFAULT_TIMEOUT_SECONDS, connect=DEFAULT_CONNECT_TIMEOUT_SECONDS
        )
    return httpx.Timeout(seconds)


def segment(value: str) -> str:
    """One path segment from user input, so ``/``, ``?`` or ``#`` can't change the route.

    :param value: A name or id.
    :return: It, percent-encoded.
    """
    return quote(value, safe="")


def retry_after(header: str | None) -> float:
    """Seconds Arena asks a rate-limited caller to wait, between 0 and a minute.

    :param header: ``Retry-After``: seconds or an HTTP date; one second when absent or unreadable.
    :return: Seconds to sleep.
    """
    # A misbehaving Retry-After must not stall a command for long.
    longest = 60.0
    if header is None:
        return 1.0
    try:
        seconds = float(header)
    except ValueError:
        try:
            seconds = parsedate_to_datetime(header).timestamp() - time.time()
        except (TypeError, ValueError):
            return 1.0
    return min(max(0.0, seconds), longest)


def response_detail(status: int, raw: str, body: dict | None) -> str:
    """Keep the work error and any separate signup credit notice."""
    detail = error_message(body) if body else (raw.strip()[:500] or "No details.")
    notice = body.get("signupCredit") if body and status == 402 else None
    if isinstance(notice, dict) and isinstance(message := notice.get("message"), str):
        return f"{detail} {message}"
    return detail


def response_error(status: int, raw: str) -> ArenaAPIError:
    """The error a failed Arena response stands for.

    :param status: HTTP status, 400 or above.
    :param raw: Response body.
    :return: The matching error.
    """
    body = error_body(raw)
    detail = response_detail(status, raw, body)
    # A route Arena hasn't built yet: no such path, or the path takes other methods.
    # Arena answers an unknown path {"error": "not_found"} and nothing else.
    if status == 405 or (status == 404 and body in (None, {"error": "not_found"})):
        ctx = click.get_current_context(silent=True)
        command = f"'{ctx.command_path}'" if ctx else "this request"
        msg = f"This Arena server does not support {command} yet."
        return ArenaRouteMissingError(msg, status_code=status, body=body)
    if status == 404:
        return ArenaNotFoundError(detail, status_code=status, body=body)
    if status == 401:
        msg = "Your CLI key was refused. Run 'arena login'."
        return ArenaAPIError(msg, status_code=status, body=body)
    if status == 403:
        return ArenaPermissionError(detail, status_code=status, body=body)
    if (
        status == 426
        and body is not None
        and body.get("error") == UPGRADE_REQUIRED_ERROR
    ):
        return ArenaClientUpgradeRequiredError(detail, status_code=status, body=body)
    if status == 409 and body is not None:
        if body.get("error") == "resume_not_confirmed":
            return ArenaResumeNotConfirmedError(detail, status, body)
        if body.get("error") == "checkpoints_in_use":
            return ArenaCheckpointsInUseError(detail, status, body)
    if status == 409:
        return ArenaConflictError(detail, status_code=status, body=body)
    if status in VALIDATION_STATUSES:
        return ArenaValidationError(detail, status_code=status, body=body)
    return ArenaAPIError(detail, status_code=status, body=body)


def auth_header(token: str | None) -> dict[str, str]:
    """The ``Authorization`` header for ``token``.

    :param token: The key to send.
    :return: The header.
    :raises ArenaAuthError: If there is no key to send.
    """
    if not token:
        msg = "Not signed in."
        raise ArenaAuthError(
            msg,
            sdk_hint=f"Pass api_key or set {API_KEY_ENV}.",
            cli_hint="Run 'arena login'.",
        )
    return {"Authorization": f"Bearer {token}"}


class ArenaClient:
    """Calls Arena's API as the signed-in user, in their current organization."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float | None = None,
    ) -> None:
        """Build a client.

        :param api_key: A CLI key; else ``ARENA_API_KEY``, else the stored key.
        :param base_url: Arena's URL; else ``ARENA_BASE_URL``, else the stored
            key's, else Arena's.
        :param timeout: Seconds to wait for a connection, and for an answer; else
            ``DEFAULT_CONNECT_TIMEOUT_SECONDS`` and ``DEFAULT_TIMEOUT_SECONDS``.
        """
        stored = stored_key()
        self.base_url = (
            base_url
            or os.environ.get(BASE_URL_ENV)
            or stored.get("base_url")
            or BASE_URL
        ).rstrip("/")
        # The stored key goes only to the Arena that issued it.
        own_key = (
            stored.get("token") if stored.get("base_url") == self.base_url else None
        )
        self.api_key = api_key or os.environ.get(API_KEY_ENV) or own_key
        self.timeout = DEFAULT_TIMEOUT_SECONDS if timeout is None else timeout
        self.http = httpx.Client(
            base_url=f"{self.base_url}/api",
            timeout=http_timeout(timeout),
            follow_redirects=True,
            headers={CLIENT_VERSION_HEADER: __version__},
        )

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        """Close the connection pool."""
        self.http.close()

    def request(
        self,
        method: str,
        path: str,
        *,
        json: object | None = None,
        params: dict[str, Any] | None = None,
        content: bytes | None = None,
        files: list[tuple[str, tuple[str, bytes]]] | None = None,
        data: dict[str, str] | None = None,
        headers: dict[str, str] | None = None,
        bearer: str | None = None,
        min_timeout: float | None = None,
    ) -> JsonValue:
        """Send a request and return its JSON body.

        :param method: HTTP method.
        :param path: Path under ``/api``, e.g. ``users/me/orgs``.
        :param json: JSON body.
        :param params: Query parameters; ``None`` values are left out.
        :param content: Raw body, for file uploads.
        :param files: Multipart file parts as (field, (filename, bytes)).
        :param data: Multipart form fields sent with ``files``.
        :param headers: Extra headers, sent on every attempt (an ``Idempotency-Key``).
        :param bearer: A Keycloak access token to send instead of the CLI key.
        :param min_timeout: The least time, in seconds, to wait for an answer, even if
            the client's own timeout is shorter.
        :return: The parsed JSON body, the text of a non-JSON one, or ``None``.
        :raises ArenaAuthError: If there is no key to send.
        :raises ArenaAPIError: If Arena refuses the request, can't be reached or
            doesn't answer in time.
        """
        response = self.send(
            method,
            path,
            json=json,
            params=params,
            content=content,
            files=files,
            data=data,
            headers=headers,
            bearer=bearer,
            min_timeout=min_timeout,
        )
        if not response.content:
            return None
        # A few routes return a document, such as the operator's RBAC YAML.
        if "json" not in response.headers.get("content-type", "json"):
            return response.text
        return response.json()

    def events(self, path: str) -> Iterator[str]:
        """Read a server-sent event stream, yielding each event's name, until Arena closes it.

        :param path: The stream's path under ``/api``.
        :return: Each event's name, ``message`` when it has none.
        :raises ArenaAuthError: If there is no key to send.
        :raises ArenaAPIError: If Arena refuses the stream or can't be reached.
        """
        # A stream is quiet between events; only connecting is timed.
        timeout = httpx.Timeout(None, connect=self.http.timeout.connect)
        headers = auth_header(self.api_key)
        try:
            with self.http.stream(
                "GET", path, headers=headers, timeout=timeout
            ) as response:
                if response.is_error:
                    response.read()
                    raise response_error(response.status_code, response.text)
                name = None
                for line in response.iter_lines():
                    if line.startswith("event:"):
                        name = line.removeprefix("event:").strip()
                    elif line.startswith("data:"):
                        name = name or "message"
                    elif not line and name is not None:
                        yield name
                        name = None
        except httpx.HTTPError as exc:
            msg = f"Could not reach Arena at {self.base_url}: {exc}"
            raise ArenaAPIError(msg) from exc

    def _request_timeout(self, min_timeout: float | None) -> httpx.Timeout:
        """Keep the connection limit and allow at least the requested time for the transfer.

        :param min_timeout: The minimum in seconds, or None for the client's limit.
        :return: The limits for this request.
        """
        wait = max(min_timeout or 0, self.timeout)
        return httpx.Timeout(wait, connect=self.http.timeout.connect)

    def send(
        self,
        method: str,
        path: str,
        *,
        json: object | None = None,
        params: dict[str, Any] | None = None,
        content: bytes | None = None,
        files: list[tuple[str, tuple[str, bytes]]] | None = None,
        data: dict[str, str] | None = None,
        headers: dict[str, str] | None = None,
        bearer: str | None = None,
        min_timeout: float | None = None,
    ) -> httpx.Response:
        """Send a request, retrying while rate limited, and return the successful response.

        For a binary body, such as an archive, read the response's ``content``.

        :param method: HTTP method.
        :param path: Path under ``/api``.
        :param json: JSON body.
        :param params: Query parameters; ``None`` values are left out.
        :param content: Raw body.
        :param files: Multipart file parts as (field, (filename, bytes)).
        :param data: Multipart form fields sent with ``files``.
        :param headers: Extra headers, sent on every attempt.
        :param bearer: A token to send instead of the CLI key.
        :param min_timeout: The least time, in seconds, to wait for an answer, even if
            the client's own timeout is shorter.
        :return: The response.
        :raises ArenaAuthError: If there is no key to send.
        :raises ArenaAPIError: If Arena refuses the request, can't be reached or
            doesn't answer in time.
        """
        timeout = self._request_timeout(min_timeout)
        query = {k: v for k, v in (params or {}).items() if v is not None}
        headers = {**(headers or {}), **auth_header(bearer or self.api_key)}
        for attempt in range(MAX_RATE_LIMIT_RETRIES):
            try:
                response = self.http.request(
                    method,
                    path.lstrip("/"),
                    json=json,
                    params=query,
                    content=content,
                    files=files,
                    data=data,
                    headers=headers,
                    timeout=timeout,
                )
            except httpx.ReadTimeout as exc:
                msg = f"Arena at {self.base_url} did not respond within {timeout.read:g}s."
                raise ArenaAPIError(msg) from exc
            except httpx.HTTPError as exc:
                msg = f"Could not reach Arena at {self.base_url}: {exc}"
                raise ArenaAPIError(msg) from exc
            last = attempt == MAX_RATE_LIMIT_RETRIES - 1
            if response.status_code != httpx.codes.TOO_MANY_REQUESTS or last:
                break
            time.sleep(retry_after(response.headers.get("Retry-After")))
        if response.is_error:
            raise response_error(response.status_code, response.text)
        return response


def put_presigned(
    client: ArenaClient, url: str, body: bytes, min_timeout: float
) -> httpx.Response:
    """PUT to a signed URL without cookies, Arena credentials, redirects or URL logging.

    :param client: The client whose connections and timeouts to use.
    :param url: The store's signed URL.
    :param body: The part's bytes.
    :param min_timeout: The minimum transfer time in seconds.
    :return: The store's response, including refusals.
    :raises ArenaAPIError: If the store couldn't be reached.
    """

    def trace(_event: str, info: dict[str, Any]) -> None:
        # httpcore formats these after the callback. Headers and errors can echo the URL.
        info.pop("return_value", None)
        info.pop("exception", None)

    request = client.http.build_request(
        "PUT",
        url,
        content=body,
        timeout=client._request_timeout(min_timeout),
        extensions={"trace": trace},
    )
    request.headers.pop("Cookie", None)
    # Client.send logs the URL. Use its transport directly for this single PUT.
    transport = client.http._transport_for_url(request.url)
    try:
        with closing(transport.handle_request(request)) as response:
            response.read()
            return response
    except httpx.HTTPError as exc:
        reason = type(exc).__name__
    msg = f"Could not reach upload storage: {reason}."
    raise ArenaAPIError(msg)
