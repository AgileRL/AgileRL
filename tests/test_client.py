# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""Arena's error responses become errors a user can act on, and the stored key reaches only its own server."""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from agilerl.cli_common import find_in_pages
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

PROXY_ERROR = json.dumps(
    {"error": {"message": "Out of credit.", "type": "insufficient_quota"}}
)
ARENA_ERROR = json.dumps(
    {"error": "bad_request", "description": "dataset is not ready yet."}
)


@pytest.mark.parametrize(
    ("status", "body", "error_type", "message"),
    [
        (404, "", ArenaRouteMissingError, "doesn't support this request yet"),
        (
            404,
            '{"error": "not_found"}',
            ArenaRouteMissingError,
            "doesn't support this request yet",
        ),
        (405, "", ArenaRouteMissingError, "doesn't support this request yet"),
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

    row = find_in_pages(pages, "agents", "two", "items", "name", "agent")

    assert row["id"] == "b"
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
    threading.Thread(target=server.serve_forever, daemon=True).start()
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
        pytest.raises(ArenaAuthError, match="not signed in"),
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
    threading.Thread(target=server.serve_forever, daemon=True).start()
    servers.append(server)

    with ArenaClient(api_key="cli-key", base_url=url(server)) as client:
        client.request(
            "POST",
            "agents/a/training-runs",
            json={},
            headers={"Idempotency-Key": "run-1"},
        )

    assert keys == ["run-1", "run-1"]
