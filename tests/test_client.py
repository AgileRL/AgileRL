# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""Arena's error responses become errors a user can act on, and the stored key reaches only its own server."""

from __future__ import annotations

import json
import socket
import threading
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import httpx
import pytest

from agilerl.cli_common import every_row
from agilerl.client import ArenaClient, response_error, retry_after
from agilerl.config import store_key
from agilerl.exceptions import (
    ArenaAPIError,
    ArenaAuthError,
    ArenaConflictError,
    ArenaNotFoundError,
    ArenaPermissionError,
    ArenaRouteMissingError,
    ArenaValidationError,
)
from tests.arena_views import AGENT, CHECKPOINT, RUN

PROXY_ERROR = json.dumps(
    {"error": {"message": "Out of credit.", "type": "insufficient_quota"}}
)
ARENA_ERROR = json.dumps(
    {"error": "bad_request", "description": "dataset is not ready yet."}
)


@pytest.mark.parametrize(
    ("status", "body", "error_type", "message"),
    [
        (404, "", ArenaRouteMissingError, "does not support this request yet"),
        (
            404,
            '{"error": "not_found"}',
            ArenaRouteMissingError,
            "does not support this request yet",
        ),
        (405, "", ArenaRouteMissingError, "does not support this request yet"),
        (404, ARENA_ERROR, ArenaNotFoundError, "dataset is not ready yet."),
        (404, '{"message": "No such run."}', ArenaNotFoundError, "No such run."),
        (422, ARENA_ERROR, ArenaValidationError, "dataset is not ready yet."),
        (409, ARENA_ERROR, ArenaConflictError, "dataset is not ready yet."),
        (403, ARENA_ERROR, ArenaPermissionError, "dataset is not ready yet."),
        (401, ARENA_ERROR, ArenaAPIError, "Run 'arena login'"),
        (502, "Bad gateway", ArenaAPIError, "Bad gateway"),
        (402, PROXY_ERROR, ArenaAPIError, "Out of credit."),
    ],
    ids=[
        "route-missing",
        "route-missing-json",
        "method-missing",
        "not-found",
        "not-found-message",
        "invalid",
        "conflict",
        "forbidden",
        "unauthorized",
        "server-error",
        "managed-proxy",
    ],
)
def test_each_failed_response_maps_to_its_error(
    status: int, body: str, error_type: type[ArenaAPIError], message: str
) -> None:
    error = response_error(status, body)

    assert type(error) is error_type
    assert message in str(error)


def test_a_conflict_shows_arenas_message_alone() -> None:
    busy = json.dumps(
        {"error": "conflict", "description": "Held allocation h1 is busy."}
    )

    error = response_error(409, busy)

    assert str(error) == "Held allocation h1 is busy."
    assert isinstance(error, ArenaValidationError)


def test_a_change_to_a_moving_agent_shows_arenas_words_and_keeps_the_move() -> None:
    """AF4.8c part 0c, P1: the SDK's words and code are the API's."""
    refusal = {
        "error": "agent_moving",
        "description": "This agent is currently moving to another location.",
        "moveId": "01KC000000E0080000000019Q7",
    }

    error = response_error(409, json.dumps(refusal))

    assert type(error) is ArenaConflictError
    assert str(error) == "This agent is currently moving to another location."
    assert error.status_code == 409
    assert error.body == refusal


def test_a_malformed_id_shows_arenas_description() -> None:
    refused = json.dumps(
        {
            "error": "bad_request",
            "description": "Invalid URL: Cannot parse `x` to a ULID",
            "errors": [],
        }
    )

    assert str(response_error(400, refused)) == (
        "Invalid request (400): Invalid URL: Cannot parse `x` to a ULID"
    )


def test_a_refused_request_is_labelled_invalid() -> None:
    assert str(response_error(422, ARENA_ERROR)) == (
        "Invalid request (422): dataset is not ready yet."
    )


def test_a_refusal_lists_each_field_error_under_its_message() -> None:
    errors = [
        {"path": "name", "message": "Use letters and digits."},
        {"path": "", "message": "Pick a different body."},
    ]
    body = json.dumps(
        {
            "error": "invalid_prompt",
            "description": "The prompt has invalid fields; nothing was saved.",
            "errors": errors,
        }
    )

    error = response_error(422, body)

    assert str(error) == (
        "Invalid request (422): The prompt has invalid fields; nothing was saved.\n"
        "  name: Use letters and digits.\n"
        "  Pick a different body."
    )
    assert error.errors == errors


@pytest.mark.parametrize(
    ("header", "seconds"),
    [
        (None, 1.0),
        ("2", 2.0),
        ("1.5", 1.5),
        ("soon", 1.0),
        ("-3", 0.0),
        ("99999", 60.0),
    ],
)
def test_retry_after_reads_seconds_and_stays_within_a_minute(
    header: str | None, seconds: float
) -> None:
    assert retry_after(header) == seconds


class Pages:
    """A list route whose pages are given in order, counting the requests."""

    def __init__(self, pages: list[dict]) -> None:
        self.pages = pages
        self.requests = 0

    def request(self, method: str, path: str, params: dict) -> dict:
        page = self.pages[min(self.requests, len(self.pages) - 1)]
        self.requests += 1
        return page


@pytest.mark.parametrize("cursor", [None, "c1"], ids=["null-cursor", "repeated-cursor"])
def test_paging_stops_when_the_server_gives_no_new_cursor(cursor: str | None) -> None:
    first = {"items": [{"id": "a", "name": "one"}], "hasMore": True, "nextCursor": "c1"}
    stuck = {
        "items": [{"id": "b", "name": "two"}],
        "hasMore": True,
        "nextCursor": cursor,
    }
    pages = Pages([first, stuck])

    rows = every_row(pages, "agents")

    assert "b" in [row["id"] for row in rows]
    assert pages.requests <= 3


class Recorder(BaseHTTPRequestHandler):
    """Records each request's Authorization header; with ``redirect`` set, sends every request there."""

    seen: list[str | None]
    redirect: str | None = None

    def do_GET(self) -> None:
        self.seen.append(self.headers.get("Authorization"))
        if self.redirect:
            self.send_response(307)
            self.send_header("Location", f"{self.redirect}{self.path}")
            self.end_headers()
            return
        body = b"{}"
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args: object) -> None:
        pass


def serve(redirect: str | None = None) -> tuple[HTTPServer, list[str | None]]:
    seen: list[str | None] = []
    handler = type("Handler", (Recorder,), {"seen": seen, "redirect": redirect})
    server = HTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
    ).start()
    return server, seen


@pytest.fixture
def servers() -> Iterator[list[HTTPServer]]:
    started: list[HTTPServer] = []
    yield started
    for server in started:
        server.shutdown()


def url(server: HTTPServer) -> str:
    return f"http://127.0.0.1:{server.server_address[1]}"


def test_the_stored_key_is_not_sent_to_another_server(
    arena_home: Path, servers: list[HTTPServer]
) -> None:
    other, seen = serve()
    servers.append(other)
    store_key({"token": "secret", "id": "k1"}, "https://arena.example")

    with (
        ArenaClient(base_url=url(other)) as client,
        pytest.raises(ArenaAuthError, match="Not signed in"),
    ):
        client.request("GET", "users/me")

    assert seen == []


def test_a_cross_origin_redirect_drops_the_stored_key(
    arena_home: Path, servers: list[HTTPServer]
) -> None:
    target, target_seen = serve()
    origin, origin_seen = serve(redirect=url(target))
    servers.extend([origin, target])
    store_key({"token": "secret", "id": "k1"}, url(origin))

    with ArenaClient(base_url=url(origin)) as client:
        client.request("GET", "users/me")

    assert origin_seen == ["Bearer secret"]
    assert target_seen == [None]


class RateLimitedOnce(BaseHTTPRequestHandler):
    """Answers 429 with ``Retry-After: 0`` once, then 201; records each request's key."""

    keys: list[str | None]

    def do_POST(self) -> None:
        self.keys.append(self.headers.get("Idempotency-Key"))
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        status = 429 if len(self.keys) == 1 else 201
        body = b"{}"
        self.send_response(status)
        self.send_header("Retry-After", "0")
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args: object) -> None:
        pass


def test_request_headers_go_out_again_on_a_rate_limited_retry(
    servers: list[HTTPServer],
) -> None:
    keys: list[str | None] = []
    handler = type("Handler", (RateLimitedOnce,), {"keys": keys})
    server = HTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
    ).start()
    servers.append(server)

    with ArenaClient(api_key="cli-key", base_url=url(server)) as client:
        client.request(
            "POST",
            "agents/a/training-runs",
            json={},
            headers={"Idempotency-Key": "run-1"},
        )

    assert keys == ["run-1", "run-1"]


def use_transport(
    client: ArenaClient, handler: Callable[[httpx.Request], httpx.Response]
) -> None:
    """Attach ``handler`` to ``client`` while keeping the limits it was built with."""
    old = client.http
    client.http = httpx.Client(
        base_url=old.base_url,
        timeout=old.timeout,
        headers=old.headers,
        follow_redirects=old.follow_redirects,
        transport=httpx.MockTransport(handler),
    )
    old.close()


CHECKPOINT_PATH = f"agents/{AGENT}/training-runs/{RUN}/checkpoints/{CHECKPOINT}"


def test_checkpoint_delete_raises_with_the_permission_reason() -> None:
    """AF14.156 P70. Preserve the server's explanation for SDK callers."""
    reason = (
        "Deleting this checkpoint would also delete its model version. "
        "Ask an owner or admin to delete step 50."
    )
    reply = {"error": "forbidden", "description": reason}
    with ArenaClient(api_key="test-key", base_url="https://arena.test") as client:
        use_transport(client, lambda _: httpx.Response(403, json=reply))

        with pytest.raises(ArenaPermissionError, match="owner or admin") as raised:
            client.request("DELETE", CHECKPOINT_PATH)

    assert raised.value.status_code == 403
    assert raised.value.detail == reason


def test_checkpoint_delete_returns_none_on_success() -> None:
    with ArenaClient(api_key="test-key", base_url="https://arena.test") as client:
        use_transport(client, lambda _: httpx.Response(204))

        assert client.request("DELETE", CHECKPOINT_PATH) is None


def capture_limits(client: ArenaClient) -> list[dict[str, float | None]]:
    """Record the timeout limits each request leaves ``client`` with."""
    seen: list[dict[str, float | None]] = []

    def record(request: httpx.Request) -> httpx.Response:
        seen.append(dict(request.extensions["timeout"]))
        if request.url.path.endswith("/events"):
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=b"event: updated\ndata: {}\n\n",
            )
        return httpx.Response(200, json={})

    use_transport(client, record)
    return seen


def test_answers_after_30_s_reach_the_caller() -> None:
    with ArenaClient(api_key="cli-key", base_url="https://arena.test") as client:
        seen = capture_limits(client)
        client.request("GET", "users/me")

    [limits] = seen
    assert limits["read"] == 75
    assert limits["connect"] == 30


def test_own_timeout_applies_to_connect_and_read() -> None:
    with ArenaClient(
        api_key="cli-key", base_url="https://arena.test", timeout=5
    ) as client:
        seen = capture_limits(client)
        client.request("GET", "users/me")
        client.request("GET", "users/me", min_timeout=120)
        client.request("GET", "users/me", min_timeout=2)

    plain, longer, shorter = seen
    assert plain["connect"] == 5
    assert plain["read"] == 5
    assert longer["connect"] == 5
    assert longer["read"] == 120
    assert shorter["connect"] == 5
    assert shorter["read"] == 5


def test_min_timeout_only_lengthens_the_default_wait() -> None:
    with ArenaClient(api_key="cli-key", base_url="https://arena.test") as client:
        seen = capture_limits(client)
        client.request("GET", "users/me", min_timeout=10)
        client.request("GET", "users/me", min_timeout=120)

    shorter, longer = seen
    assert shorter["connect"] == 30
    assert shorter["read"] == 75
    assert longer["connect"] == 30
    assert longer["read"] == 120


class Silent(BaseHTTPRequestHandler):
    """Accepts each GET and holds the connection open until ``release`` is set."""

    release: threading.Event

    def do_GET(self) -> None:
        self.release.wait(timeout=5)

    def log_message(self, format: str, *args: object) -> None:
        pass


def test_silent_arena_says_how_long_it_waited(servers: list[HTTPServer]) -> None:
    release = threading.Event()
    handler = type("Handler", (Silent,), {"release": release})
    server = HTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
    ).start()
    servers.append(server)
    base = url(server)

    try:
        with (
            ArenaClient(api_key="cli-key", base_url=base, timeout=0.2) as client,
            pytest.raises(ArenaAPIError) as exc_info,
        ):
            client.request("GET", "users/me")
    finally:
        release.set()

    assert type(exc_info.value) is ArenaAPIError
    assert str(exc_info.value) == (
        f"API error: Arena at {base} did not respond within 0.2s."
    )
    assert "Could not reach" not in str(exc_info.value)


@pytest.mark.parametrize(
    ("client_timeout", "min_timeout", "expected_seconds"),
    [
        (None, None, "75"),
        (5.0, 120.0, "120"),
    ],
    ids=["default-wait", "longer-min-timeout"],
)
def test_read_timeout_formats_whole_seconds_and_reports_min_timeout(
    client_timeout: float | None,
    min_timeout: float | None,
    expected_seconds: str,
) -> None:
    def fail(request: httpx.Request) -> httpx.Response:
        msg = "timed out"
        raise httpx.ReadTimeout(msg, request=request)

    kwargs = {} if client_timeout is None else {"timeout": client_timeout}
    with ArenaClient(
        api_key="cli-key", base_url="https://arena.test", **kwargs
    ) as client:
        use_transport(client, fail)
        with pytest.raises(ArenaAPIError) as exc_info:
            client.request("GET", "users/me", min_timeout=min_timeout)

    assert type(exc_info.value) is ArenaAPIError
    assert str(exc_info.value) == (
        f"API error: Arena at https://arena.test did not respond within {expected_seconds}s."
    )
    assert "Could not reach" not in str(exc_info.value)


def test_refused_and_connect_timeout_still_say_could_not_reach() -> None:
    closed = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    closed.bind(("127.0.0.1", 0))
    dead_port = closed.getsockname()[1]
    closed.close()
    dead_base = f"http://127.0.0.1:{dead_port}"

    with (
        ArenaClient(api_key="cli-key", base_url=dead_base, timeout=1) as client,
        pytest.raises(ArenaAPIError) as refused_info,
    ):
        client.request("GET", "users/me")

    assert type(refused_info.value) is ArenaAPIError
    assert f"Could not reach Arena at {dead_base}:" in str(refused_info.value)
    assert "did not respond within" not in str(refused_info.value)

    def fail_connect(request: httpx.Request) -> httpx.Response:
        msg = "timed out"
        raise httpx.ConnectTimeout(msg, request=request)

    with ArenaClient(api_key="cli-key", base_url="https://arena.test") as client:
        use_transport(client, fail_connect)
        with pytest.raises(ArenaAPIError) as connect_info:
            client.request("GET", "users/me")

    assert type(connect_info.value) is ArenaAPIError
    assert "Could not reach Arena at https://arena.test: timed out" in str(
        connect_info.value
    )
    assert "did not respond within" not in str(connect_info.value)


@pytest.mark.parametrize(
    ("error_type", "detail"),
    [
        (
            httpx.RemoteProtocolError,
            "Server disconnected without sending a response.",
        ),
        (httpx.WriteTimeout, "The write operation timed out"),
        (httpx.PoolTimeout, "Pool timed out"),
    ],
    ids=["dropped-connection", "write-timeout", "pool-timeout"],
)
def test_other_transport_failures_still_say_could_not_reach(
    error_type: type[httpx.HTTPError], detail: str
) -> None:
    def fail(request: httpx.Request) -> httpx.Response:
        raise error_type(detail, request=request)

    with ArenaClient(api_key="cli-key", base_url="https://arena.test") as client:
        use_transport(client, fail)
        with pytest.raises(ArenaAPIError) as exc_info:
            client.request("GET", "users/me")

    assert type(exc_info.value) is ArenaAPIError
    assert f"Could not reach Arena at https://arena.test: {detail}" in str(
        exc_info.value
    )
    assert "did not respond within" not in str(exc_info.value)


def test_stream_has_no_read_limit() -> None:
    with ArenaClient(api_key="cli-key", base_url="https://arena.test") as client:
        seen = capture_limits(client)
        events = list(client.events("runs/events"))

    assert events == ["updated"]
    [limits] = seen
    assert limits["read"] is None
    assert limits["connect"] == 30


def test_stream_uses_the_callers_timeout_for_connecting_only() -> None:
    with ArenaClient(
        api_key="cli-key", base_url="https://arena.test", timeout=5
    ) as client:
        seen = capture_limits(client)
        events = list(client.events("runs/events"))

    assert events == ["updated"]
    [limits] = seen
    assert limits["read"] is None
    assert limits["connect"] == 5


def test_default_client_timeout_attribute_is_the_number_75() -> None:
    with ArenaClient() as client:
        assert isinstance(client.timeout, (int, float))
        assert client.timeout == 75
    with ArenaClient(
        api_key="cli-key", base_url="https://arena.test", timeout=None
    ) as explicit_none:
        assert isinstance(explicit_none.timeout, (int, float))
        assert explicit_none.timeout == 75
        seen = capture_limits(explicit_none)
        explicit_none.request("GET", "users/me")

    [limits] = seen
    assert limits["read"] == 75
    assert limits["connect"] == 30


def test_client_timeout_attribute_stays_readable() -> None:
    with ArenaClient(
        api_key="cli-key", base_url="https://arena.test", timeout=12
    ) as client:
        assert isinstance(client.timeout, (int, float))
        assert client.timeout == 12
