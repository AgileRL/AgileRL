# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""`arena template TYPE` prints a starting manifest for a kind of training (AF6.18 promise 8)."""

from __future__ import annotations

import json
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

    schema = SCHEMA

    def do_GET(self) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(self.schema)))
        self.end_headers()
        self.wfile.write(self.schema)

    def log_message(self, *args: object) -> None:
        pass


def serve_schema(handler: type[SchemaServer]) -> Iterator[str]:
    server = HTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
    ).start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()


@pytest.fixture
def arena_url() -> Iterator[str]:
    yield from serve_schema(SchemaServer)


@pytest.fixture
def newer_arena_url() -> Iterator[str]:
    """An Arena whose schema lists a kind this CLI release does not know."""
    schema = json.loads(SCHEMA)
    schema["properties"]["training_type"]["enum"].append("ranking")

    class NewerSchemaServer(SchemaServer):
        pass

    NewerSchemaServer.schema = json.dumps(schema).encode()
    yield from serve_schema(NewerSchemaServer)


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


def test_a_template_prints_for_a_kind_the_cli_does_not_know(
    newer_arena_url: str,
) -> None:
    result = template(newer_arena_url, "ranking")

    assert result.exit_code == 0, result.output
    assert "training_type: ranking" in result.output.splitlines()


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


MUST_SET = {
    "supervised": ["dataset"],
    "preference": ["dataset"],
    "reinforcement": ["dataset", "environment", "rubric"],
    "distillation": ["dataset", "teacher"],
}


def fields_under(output: str, heading: str) -> list[str]:
    """The commented fields between ``heading`` and the next heading."""
    lines = output.splitlines()
    fields = []
    for line in lines[lines.index(heading) + 1 :]:
        if not line.startswith("# ") or ":   # " not in line:
            break
        fields.append(line.removeprefix("# ").split(":", 1)[0])
    return fields


@pytest.mark.parametrize(
    ("kind", "heading", "fields"),
    [
        ("supervised", "# Set:", ["dataset"]),
        ("preference", "# Set:", ["dataset"]),
        ("distillation", "# Set:", ["dataset", "teacher"]),
        ("reinforcement", "# Set one of:", ["dataset", "environment"]),
        ("reinforcement", "# Set:", ["rubric"]),
    ],
)
def test_a_template_lists_what_its_kind_must_set(
    arena_url: str, kind: str, heading: str, fields: list[str]
) -> None:
    result = template(arena_url, kind)

    assert fields_under(result.output, heading) == fields


# The kinds that play no episodes, and what that leaves out.
NO_EPISODES = ("supervised", "preference", "distillation")
EPISODE_FIELDS = ["environment", "harness", "harness_config"]


@pytest.mark.parametrize(
    ("kind", "left_out"),
    [
        ("supervised", [*EPISODE_FIELDS, "rubric", "teacher"]),
        ("preference", [*EPISODE_FIELDS, "rubric", "teacher"]),
        ("reinforcement", ["teacher"]),
        ("distillation", EPISODE_FIELDS),
    ],
)
def test_a_template_leaves_out_what_its_kind_does_not_take(
    arena_url: str, kind: str, left_out: list[str]
) -> None:
    result = template(arena_url, kind)

    listed = [line.split(":", 1)[0] for line in result.output.splitlines()]
    assert [field for field in left_out if f"# {field}" in listed] == []


@pytest.mark.parametrize("kind", NO_EPISODES)
def test_a_template_without_environment_does_not_offer_it_instead_of_the_dataset(
    arena_url: str, kind: str
) -> None:
    result = template(arena_url, kind)

    assert "Set this or environment" not in result.output


@pytest.mark.parametrize("kind", KINDS)
def test_a_template_keeps_the_other_fields_as_optional(
    arena_url: str, kind: str
) -> None:
    result = template(arena_url, kind)

    optional = fields_under(result.output, "# Optional:")
    assert optional[:3] == ["name", "description", "start_model"]
    assert not set(MUST_SET[kind]) & set(optional)
