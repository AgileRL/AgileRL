# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""Frozen dataclass records read from YAML or JSON mappings and written back.

A record class is a ``@dataclass(frozen=True, kw_only=True)`` that subclasses
:class:`Record`. :meth:`Record.from_dict` rejects unknown keys, fills defaults,
checks each value against its annotation, runs the field checks declared with
:func:`checked`, and builds nested records. Checks that need several fields
go in ``__post_init__``, which also runs for direct construction and
:func:`dataclasses.replace`. A subclass that must look at the raw mapping
first overrides :meth:`Record.prepare`.
"""

from __future__ import annotations

import dataclasses
import re
import types
from collections.abc import Callable, Mapping
from functools import cache
from typing import Any, Literal, TypeVar, Union, get_args, get_origin, get_type_hints

from typing_extensions import Self

T = TypeVar("T")

TYPE_NAMES = {
    str: "a string",
    int: "an integer",
    bool: "true or false",
    list: "a list",
    tuple: "a list",
    dict: "a mapping",
}


class Record:
    """Base class for frozen dataclass records."""

    @classmethod
    def from_dict(cls, data: object, path: str = "") -> Self:
        """Build a record from a mapping.

        :param data: The mapping read from YAML or JSON.
        :param path: Dotted location of *data* in the enclosing document, for
            error messages. Empty for a top-level document.
        :return: The validated record.
        :raises ValueError: When a key is unknown or missing, a value has the
            wrong type, or a check fails. The message names the field path.
        """
        if not isinstance(data, Mapping):
            msg = f"{path or 'document'} must be a mapping."
            raise ValueError(msg)
        data = cls.prepare(data)
        fields = {field.name: field for field in input_fields(cls)}
        for key in data:
            if key not in fields:
                msg = f"{join(path, str(key))} is not a valid field."
                raise ValueError(msg)
        hints = type_hints(cls)
        kwargs: dict[str, object] = {}
        for name, field in fields.items():
            field_path = join(path, name)
            if name not in data:
                if (
                    field.default is dataclasses.MISSING
                    and field.default_factory is dataclasses.MISSING
                ):
                    msg = f"{field_path} is required."
                    raise ValueError(msg)
                continue
            value = convert(hints[name], data[name], field_path)
            check = field.metadata.get("check")
            if check is not None and value is not None:
                try:
                    value = check(value)
                except ValueError as exc:
                    msg = f"{field_path}: {exc}"
                    raise ValueError(msg) from exc
            kwargs[name] = value
        try:
            return cls(**kwargs)
        except ValueError as exc:
            if not path:
                raise
            msg = f"{path}: {exc}"
            raise ValueError(msg) from exc

    @classmethod
    def prepare(cls, data: Mapping[str, object]) -> Mapping[str, object]:
        """Return the raw mapping to read fields from, or raise ``ValueError``.

        :param data: The mapping passed to :meth:`from_dict`.
        :return: The mapping, possibly with keys filled or cleaned.
        """
        return data

    def to_dict(self) -> dict[str, object]:
        """Return the record as plain JSON-ready data, leaving out unset values."""
        return {
            field.name: plain(getattr(self, field.name))
            for field in input_fields(type(self))
            if getattr(self, field.name) is not None
        }


def checked(check: Callable[[T], object], **kwargs: object) -> T:
    """Return a dataclass field whose value ``from_dict`` passes through *check*.

    :param check: Returns the cleaned value or raises ``ValueError``. It is not
        called for ``None``.
    :param kwargs: Passed to :func:`dataclasses.field`, such as ``default``.
    """
    return dataclasses.field(metadata={"check": check}, **kwargs)


def required_text(value: str) -> str:
    """Strip a string and require something left."""
    stripped = value.strip()
    if not stripped:
        msg = "must be a non-empty string."
        raise ValueError(msg)
    return stripped


def optional_text(value: str) -> str | None:
    """Strip a string, treating a blank one as unset."""
    return value.strip() or None


def not_empty(value: str) -> str:
    """Require a string with at least one character."""
    if not value:
        msg = "must not be empty."
        raise ValueError(msg)
    return value


def positive(value: int) -> int:
    """Require a number above zero."""
    if value <= 0:
        msg = "must be greater than 0."
        raise ValueError(msg)
    return value


def not_negative(value: int) -> int:
    """Require zero or more."""
    if value < 0:
        msg = "must be greater than or equal to 0."
        raise ValueError(msg)
    return value


def matching(pattern: str) -> Callable[[str], str]:
    """Return a check that requires the whole string to match *pattern*."""
    compiled = re.compile(pattern)

    def check(value: str) -> str:
        if compiled.fullmatch(value) is None:
            msg = f"must match {pattern!r}."
            raise ValueError(msg)
        return value

    return check


def input_fields(cls: type) -> list[dataclasses.Field[Any]]:
    """Return the fields a mapping may set, leaving out internal ones."""
    return [
        field for field in dataclasses.fields(cls) if not field.metadata.get("internal")
    ]


@cache
def type_hints(cls: type) -> dict[str, Any]:
    """Return the resolved field annotations of a record class."""
    return get_type_hints(cls)


def join(path: str, key: str) -> str:
    """Return the dotted path of *key* under *path*."""
    return f"{path}.{key}" if path else key


def convert(hint: object, value: object, path: str) -> object:
    """Check *value* against the annotation *hint*, building nested records.

    :param hint: The resolved field annotation.
    :param value: The raw value from the mapping.
    :param path: Dotted location of *value*, for error messages.
    :return: The value to store on the record.
    """
    if hint is Any:
        return value
    origin = get_origin(hint)
    if origin in (Union, types.UnionType, Literal):
        return convert_choice(hint, value, path)
    if isinstance(hint, type) and issubclass(hint, Record):
        return hint.from_dict(value, path)
    expected = origin or hint
    accepted = (list, tuple) if expected is tuple else expected
    if not isinstance(value, accepted) or (expected is int and isinstance(value, bool)):
        msg = f"{path} must be {TYPE_NAMES[expected]}."
        raise ValueError(msg)
    if expected in (list, tuple, dict):
        return convert_items(expected, get_args(hint), value, path)
    return value


def convert_choice(hint: object, value: object, path: str) -> object:
    """Check *value* against an optional (``X | None``) or ``Literal`` annotation.

    :param hint: The union or ``Literal`` annotation.
    :param value: The raw value.
    :param path: Dotted location of *value*.
    :return: The value to store.
    """
    args = get_args(hint)
    if get_origin(hint) is Literal:
        if value not in args:
            choices = [str(arg) for arg in args]
            listed = ", ".join(choices[:-1]) + " or " + choices[-1]
            msg = f"{path} must be {listed}."
            raise ValueError(msg)
        return value
    if value is None and type(None) in args:
        return None
    (inner,) = [arg for arg in args if arg is not type(None)]
    return convert(inner, value, path)


def convert_items(
    container: type,
    args: tuple[Any, ...],
    value: list[object] | tuple[object, ...] | dict[object, object],
    path: str,
) -> object:
    """Convert each item of a list, tuple or dict against its item annotation.

    :param container: ``list``, ``tuple`` or ``dict``.
    :param args: The container's type arguments.
    :param value: The checked container value.
    :param path: Dotted location of *value*.
    :return: The converted container.
    """
    if container is dict:
        return {
            key: convert(args[1], item, join(path, str(key)))
            for key, item in value.items()
        }
    items = [convert(args[0], item, f"{path}[{i}]") for i, item in enumerate(value)]
    return tuple(items) if container is tuple else items


def plain(value: object) -> object:
    """Return *value* as plain lists, dicts and scalars, dropping unset fields."""
    if isinstance(value, Record):
        return value.to_dict()
    if isinstance(value, list | tuple):
        return [plain(item) for item in value]
    if isinstance(value, dict):
        return {key: plain(item) for key, item in value.items()}
    return value
