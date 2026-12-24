# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""The body and files of a new environment version."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import click

from agilerl.exceptions import ArenaConfigError


def version_body(
    name: str,
    source: str | None,
    packages: tuple[str, ...],
    image: str | None,
    urls: tuple[str, ...],
    **fields: Any,
) -> dict[str, Any]:
    """The JSON body of a new version from exactly one source.

    :param name: The version's name.
    :param source: A directory to upload, for ``--files``.
    :param packages: Pip specs, for ``--package``: the source alone, or what an upload installs.
    :param image: A container image, for ``--image``.
    :param urls: Where the environment runs, for ``--url``.
    :param fields: The other version fields by their body names; ``None`` is left out.
    :return: The body.
    :raises ArenaConfigError: No source, or more than one.
    """
    sources = {
        "upload": source is not None,
        "pip": bool(packages) and source is None,
        "image": image is not None,
        "url": bool(urls),
    }
    chosen = [kind for kind, given in sources.items() if given]
    if len(chosen) != 1:
        msg = "Specify exactly one of --files, --package, --image, or --url."
        raise ArenaConfigError(msg)
    body: dict[str, Any] = {"versionName": name, "sourceKind": chosen[0]}
    if packages:
        body["packages"] = {"pip": list(packages)}
    if image is not None:
        body["image"] = image
    if urls:
        body["url"] = urls[0] if len(urls) == 1 else list(urls)
    body.update({key: value for key, value in fields.items() if value is not None})
    return body


def image_command(command: str, image: str | None) -> list[str]:
    """An image version's ``command`` from ``--command``.

    :param command: ``--command``, a JSON array of strings.
    :param image: ``--image``, which it needs.
    :return: The argv list.
    :raises click.UsageError: Without ``--image``, or for a value that is not a JSON array of strings.
    """
    if image is None:
        msg = "--command sets the container image command and requires --image."
        raise click.UsageError(msg)
    try:
        argv = json.loads(command)
    except json.JSONDecodeError:
        argv = None
    if not isinstance(argv, list) or not all(isinstance(arg, str) for arg in argv):
        msg = f'--command must be a JSON array of strings (e.g., \'["serve", "8000"]\'), got {command!r}.'
        raise click.UsageError(msg)
    return argv


def upload_files(root: Path) -> list[tuple[str, Path]]:
    """The files of an upload version, by their path relative to ``root``.

    :param root: The directory to upload.
    :return: (relative path with ``/``, path) for every file, sorted.
    :raises ArenaConfigError: ``root`` holds no file.
    """
    skipped = {".git", "__pycache__"}
    files = sorted(
        (path.relative_to(root).as_posix(), path)
        for path in root.rglob("*")
        if path.is_file()
        and not path.is_symlink()
        and not skipped & set(path.relative_to(root).parts)
    )
    if not files:
        msg = f"{root} contains no files to upload."
        raise ArenaConfigError(msg)
    return files
