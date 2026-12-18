# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""A new environment version's body comes from exactly one source, and an upload sends every file once."""

from __future__ import annotations

from pathlib import Path

import click
import pytest

from agilerl.env_versions import image_command, upload_files, version_body
from agilerl.exceptions import ArenaConfigError


def test_version_body_from_a_directory_is_an_upload() -> None:
    body = version_body("v1", "env/", (), None, (), entrypoint="env:Env")
    assert body == {
        "versionName": "v1",
        "sourceKind": "upload",
        "entrypoint": "env:Env",
    }


def test_version_body_from_packages_is_pip() -> None:
    body = version_body("v1", None, ("gem==1.0", "numpy"), None, ())
    assert body == {
        "versionName": "v1",
        "sourceKind": "pip",
        "packages": {"pip": ["gem==1.0", "numpy"]},
    }


def test_version_body_from_a_directory_with_packages_installs_them() -> None:
    body = version_body("v1", "env/", ("gem-llm", "numpy"), None, ())
    assert body == {
        "versionName": "v1",
        "sourceKind": "upload",
        "packages": {"pip": ["gem-llm", "numpy"]},
    }


def test_version_body_from_an_image_keeps_its_port() -> None:
    body = version_body("v1", None, (), "ghcr.io/acme/env:1", (), port=8080)
    assert body == {
        "versionName": "v1",
        "sourceKind": "image",
        "image": "ghcr.io/acme/env:1",
        "port": 8080,
    }


def test_version_body_sends_one_url_as_a_string_and_several_as_a_list() -> None:
    one = version_body("v1", None, (), None, ("http://env:1",))
    many = version_body("v1", None, (), None, ("http://env:1", "http://env:2"))
    assert one["sourceKind"] == "url"
    assert one["url"] == "http://env:1"
    assert many["url"] == ["http://env:1", "http://env:2"]


def test_version_body_leaves_unset_fields_out() -> None:
    body = version_body(
        "v1", None, (), None, ("http://env",), maxTurns=None, factory=None
    )
    assert body == {"versionName": "v1", "sourceKind": "url", "url": "http://env"}


def test_version_body_without_a_source_names_the_four_flags() -> None:
    with pytest.raises(ArenaConfigError, match=r"--files.*--package.*--image.*--url"):
        version_body("v1", None, (), None, ())


def test_version_body_with_two_sources_is_refused() -> None:
    with pytest.raises(ArenaConfigError, match="--files"):
        version_body("v1", "env/", (), "ghcr.io/acme/env:1", ())


def test_upload_files_lists_every_file_relative_and_sorted(tmp_path: Path) -> None:
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "env.py").write_text("x = 1\n")
    (tmp_path / "README.md").write_text("env\n")

    files = upload_files(tmp_path)

    assert files == [
        ("README.md", tmp_path / "README.md"),
        ("pkg/env.py", tmp_path / "pkg" / "env.py"),
    ]


def test_upload_files_skips_git_and_pycache(tmp_path: Path) -> None:
    (tmp_path / "env.py").write_text("x = 1\n")
    for skipped in (".git", "__pycache__"):
        (tmp_path / skipped).mkdir()
        (tmp_path / skipped / "junk").write_text("junk\n")

    assert [name for name, _ in upload_files(tmp_path)] == ["env.py"]


def test_upload_files_skips_symlinks(tmp_path: Path) -> None:
    outside = tmp_path / "outside.txt"
    outside.write_text("secret\n")
    root = tmp_path / "env"
    root.mkdir()
    (root / "env.py").write_text("x = 1\n")
    (root / "link.txt").symlink_to(outside)

    assert [name for name, _ in upload_files(root)] == ["env.py"]


def test_upload_files_of_an_empty_directory_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ArenaConfigError, match="no file"):
        upload_files(tmp_path)


def test_image_command_reads_a_json_array_of_strings() -> None:
    """AF13.4 promise 53: ``--command`` with ``--image`` is the version's ``command`` list."""
    assert image_command('["serve", "--port", "8000"]', "ghcr.io/acme/env:1") == [
        "serve",
        "--port",
        "8000",
    ]


def test_image_command_without_an_image_is_refused() -> None:
    """AF13.4 promise 53: ``--command`` with another source (no ``--image``) is a usage error."""
    with pytest.raises(click.UsageError, match=r"--image"):
        image_command('["serve"]', None)


@pytest.mark.parametrize(
    "value", ["serve", '"serve"', '{"argv": ["serve"]}', '["serve", 8000]']
)
def test_image_command_that_is_not_a_json_array_of_strings_is_refused(
    value: str,
) -> None:
    """AF13.4 promise 53: a ``--command`` that is not a JSON array of strings is a usage error."""
    with pytest.raises(click.UsageError, match=r"JSON array of strings"):
        image_command(value, "ghcr.io/acme/env:1")
