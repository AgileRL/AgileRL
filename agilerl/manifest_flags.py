# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""CLI options built from the manifest JSON Schema Arena serves, so a new field is a new flag."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path
from typing import Any

import click

from agilerl.config import arena_dir, read_json, write_private_json

SCHEMA_TYPES: dict[str, click.ParamType] = {
    "string": click.STRING,
    "integer": click.INT,
    "number": click.FLOAT,
    "boolean": click.BOOL,
}


@dataclass(frozen=True)
class FieldOption:
    """One top-level manifest field as a CLI option."""

    field: str
    flag: str
    kind: str
    help: str


def field_type(prop: dict[str, Any]) -> tuple[str | None, tuple[Any, ...] | None]:
    """A property's scalar type and allowed values, looking through an optional ``anyOf``.

    :param prop: The property's schema.
    :return: The JSON type (``None`` for objects and arrays) and its enum, if any.
    """
    branches = prop.get("anyOf", [prop])
    concrete = [b for b in branches if b.get("type") != "null"]
    # A name, or in a file an object (dataset): the flag takes the name.
    if {"type": "string"} in concrete and all(
        b == {"type": "string"} or "$ref" in b for b in concrete
    ):
        concrete = [{"type": "string"}]
    if len(concrete) != 1:
        return None, None
    branch = {**prop, **concrete[0]}
    choices = tuple(branch["enum"]) if "enum" in branch else None
    kind = branch.get("type", "string" if choices else None)
    return (kind, choices) if kind in SCHEMA_TYPES else (None, None)


def field_options(schema: dict[str, Any]) -> list[FieldOption]:
    """One option per scalar top-level field of *schema*, named in kebab-case; an enum's values go in its help only.

    :param schema: A manifest's JSON Schema.
    :return: The options, in the schema's field order.
    """
    options = []
    for field, prop in schema.get("properties", {}).items():
        kind, choices = field_type(prop)
        if kind is None:
            continue
        flag = "--" + field.replace("_", "-")
        text = prop.get("description", "")
        if choices:
            known = ", ".join("null" if c is None else str(c) for c in choices)
            text = f"{text} Known values: {known}.".strip()
        options.append(FieldOption(field, flag, kind, text))
    return options


def click_option(option: FieldOption) -> click.Option:
    """The Click option for one field; unset means "not given". Arena checks the value.

    :param option: The field.
    :return: An option whose value is ``None`` unless the user passes it.
    """
    return click.Option(
        [option.flag, option.field],
        type=SCHEMA_TYPES[option.kind],
        default=None,
        help=option.help,
    )


def merge(document: dict[str, Any], flags: dict[str, Any]) -> dict[str, Any]:
    """A manifest from a file's document and flags; a flag that was given wins.

    :param document: The file's manifest, or ``{}``.
    :param flags: Field values from the options; ``None`` means not given.
    :return: The combined manifest.
    """
    return {**document, **{k: v for k, v in flags.items() if v is not None}}


def schema_cache_path(name: str) -> Path:
    """Where the schema Arena last served is kept.

    :param name: ``agent`` or ``training``.
    :return: ``~/.arena/schemas/<name>.json``.
    """
    return arena_dir() / "schemas" / f"{name}.json"


def bundled_schema(name: str) -> dict[str, Any]:
    """The schema shipped with this release.

    :param name: ``agent`` or ``training``.
    :return: The schema.
    """
    path = files("agilerl").joinpath("schemas", f"{name}.json")
    return json.loads(path.read_text(encoding="utf-8"))


def is_schema(document: object) -> bool:
    """Whether *document* is a JSON Schema the flags can be built from.

    :param document: A served or cached schema.
    :return: ``True`` for an object whose ``properties`` is an object.
    """
    return isinstance(document, dict) and isinstance(document.get("properties"), dict)


def read_cache(name: str) -> dict[str, Any]:
    """The schema cache file's object; ``{}`` when it is missing or not JSON.

    :param name: ``training``.
    :return: ``{"sha256": ..., "schema": ...}``, or ``{}``.
    """
    try:
        return read_json(schema_cache_path(name))
    except ValueError:
        # A cache left by a crash or edited by hand; the next served schema replaces it.
        return {}


def cached_schema(name: str) -> dict[str, Any]:
    """The schema Arena last served, else the one shipped with this release.

    :param name: ``training``.
    :return: The schema.
    """
    cached = read_cache(name).get("schema")
    return cached if is_schema(cached) else bundled_schema(name)


def store_schema(name: str, schema: dict[str, Any]) -> None:
    """Keep the schema Arena served, rewriting the cache only when its hash changed.

    :param name: ``training``.
    :param schema: The served schema.
    """
    digest = hashlib.sha256(
        json.dumps(schema, sort_keys=True).encode("utf-8")
    ).hexdigest()
    if read_cache(name).get("sha256") != digest:
        write_private_json(
            schema_cache_path(name), {"sha256": digest, "schema": schema}
        )
