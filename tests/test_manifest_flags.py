# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""Flags come from the training manifest's schema, and given flags override the file."""

from __future__ import annotations

import pytest

from agilerl.manifest_flags import (
    FieldOption,
    bundled_schema,
    cached_schema,
    click_option,
    field_options,
    merge,
    schema_cache_path,
    store_schema,
)

SCHEMA = {
    "properties": {
        "training_type": {
            "enum": ["sft", "grpo"],
            "type": "string",
            "description": "How to train.",
        },
        "start_model": {
            "default": "current",
            "type": "string",
            "description": "Start here.",
        },
        "steps": {
            "anyOf": [{"minimum": 1, "type": "integer"}, {"type": "null"}],
            "description": "Steps.",
        },
        "sampling": {"anyOf": [{"$ref": "#/$defs/SamplingDefaults"}, {"type": "null"}]},
        "packages": {"type": "array", "items": {"type": "string"}},
    }
}


def test_each_scalar_field_becomes_a_kebab_case_option_with_its_type_and_help() -> None:
    assert field_options(SCHEMA) == [
        FieldOption(
            "training_type",
            "--training-type",
            "string",
            "How to train. Known values: sft, grpo.",
        ),
        FieldOption("start_model", "--start-model", "string", "Start here."),
        FieldOption("steps", "--steps", "integer", "Steps."),
    ]


def test_an_enum_field_takes_a_value_the_schema_does_not_list() -> None:
    option = click_option(field_options(SCHEMA)[0])

    assert option.type.convert("dpo", option, None) == "dpo"


def test_the_last_served_schema_replaces_the_bundled_one() -> None:
    served = {"properties": {"training_type": {"type": "string"}}}

    store_schema("training", served)

    assert cached_schema("training") == served


def test_given_flags_override_the_file_and_unset_flags_keep_it() -> None:
    document = {"training_type": "sft", "dataset": "chats", "steps": 100}

    merged = merge(document, {"training_type": None, "steps": 500, "compute": "hosted"})

    assert merged == {
        "training_type": "sft",
        "dataset": "chats",
        "steps": 500,
        "compute": "hosted",
    }


def test_integer_and_null_enum_values_are_listed_in_the_help() -> None:
    schema = {
        "properties": {
            "num_gpus": {"anyOf": [{"enum": [1, 2, 4, None], "type": "integer"}]}
        }
    }

    (option,) = field_options(schema)

    assert option.help == "Known values: 1, 2, 4, null."


@pytest.mark.parametrize(
    "cache_text",
    [
        "{not json",
        '{"sha256": "x", "schema": ["a list"]}',
        '{"sha256": "x", "schema": {}}',
    ],
    ids=["torn", "not-an-object", "no-properties"],
)
def test_a_broken_cache_reads_as_the_bundled_schema(cache_text: str) -> None:
    path = schema_cache_path("training")
    path.parent.mkdir(parents=True)
    path.write_text(cache_text)

    assert cached_schema("training") == bundled_schema("training")


def test_the_bundled_training_schema_lists_exactly_the_four_kinds() -> None:
    """AF6.18 promise 7."""
    training_type = bundled_schema("training")["properties"]["training_type"]

    assert sorted(training_type["enum"]) == [
        "distillation",
        "preference",
        "reinforcement",
        "supervised",
    ]


def test_the_run_names_help_says_the_name_arena_gives_by_default() -> None:
    """AF14.1050 promise 13."""
    name = bundled_schema("training")["properties"]["name"]

    assert name["description"].endswith(
        "Default: <base-model>-<type>-<YYYY-MM-DD-HHMM> UTC "
        "(e.g., qwen3.5-27b-sft-2026-12-09-1124)."
    )


def test_a_served_schema_replaces_a_torn_cache() -> None:
    path = schema_cache_path("training")
    path.parent.mkdir(parents=True)
    path.write_text("{not json")
    served = {"properties": {"steps": {"type": "integer"}}}

    store_schema("training", served)

    assert cached_schema("training") == served
