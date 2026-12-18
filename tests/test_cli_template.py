# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""`arena template TYPE` prints a starting manifest for a kind of training (AF6.18 promise 8)."""

from __future__ import annotations

import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from importlib.resources import files

import pytest
from click.testing import CliRunner, Result

from agilerl.cli import main

KINDS = ("supervised", "preference", "reinforcement", "distillation")
SCHEMA = files("agilerl").joinpath("schemas/training.json").read_bytes()


class SchemaServer(BaseHTTPRequestHandler):
    """Answers every GET with the training schema this CLI bundles, as Arena serves it."""

    def do_GET(self) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(SCHEMA)))
        self.end_headers()
        self.wfile.write(SCHEMA)

    def log_message(self, *args: object) -> None:
        pass


@pytest.fixture
def arena_url() -> Iterator[str]:
    server = HTTPServer(("127.0.0.1", 0), SchemaServer)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()


def template(url: str, training_type: str) -> Result:
    """Run ``arena template TRAINING_TYPE`` against the Arena at *url*."""
    env = {"ARENA_API_KEY": "cli-key", "ARENA_BASE_URL": url}
    return CliRunner(env=env).invoke(main, ["template", training_type])


@pytest.mark.parametrize("kind", KINDS)
def test_a_template_for_a_kind_sets_its_training_type(
    arena_url: str, kind: str
) -> None:
    result = template(arena_url, kind)

    assert result.exit_code == 0, result.output
    assert f"training_type: {kind}" in result.output.splitlines()


@pytest.mark.parametrize("training_type", ["grpo", "sft", "opd", "rl"])
def test_a_template_for_anything_else_is_a_usage_error_naming_the_four_kinds(
    arena_url: str, training_type: str
) -> None:
    result = template(arena_url, training_type)

    assert result.exit_code == 2
    for kind in KINDS:
        assert kind in result.output


def test_a_template_for_anything_else_prints_no_manifest(arena_url: str) -> None:
    result = template(arena_url, "grpo")

    assert "training_type:" not in result.output
