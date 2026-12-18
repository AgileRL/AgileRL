# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""Signed Terraform module releases and the modules bundled with the CLI."""

from __future__ import annotations

import base64
import io
import json
import re
import tarfile
from pathlib import Path

import click
import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

from agilerl.byoc.provisioning.module_catalog import (
    ModuleCatalog,
    ModuleFloor,
    ModulePin,
    _extract_module,
    check_module,
    install_pinned_module,
    load_manifest,
    module_digest,
    module_file_names,
    selected_module_version,
)
from agilerl.byoc.provisioning.terraform_modules import (
    __path__ as terraform_modules_path,
)

MODULES = Path(terraform_modules_path[0])


@pytest.fixture
def keypair() -> tuple[Ed25519PrivateKey, bytes]:
    private = Ed25519PrivateKey.generate()
    public = private.public_key().public_bytes(
        Encoding.PEM, PublicFormat.SubjectPublicKeyInfo
    )
    return private, public


def sign(private: Ed25519PrivateKey, payload: bytes) -> bytes:
    return base64.b64encode(private.sign(payload)) + b"\n"


def publish_aws(root: Path, private: Ed25519PrivateKey) -> None:
    """Publish the bundled AWS module as a signed catalog release under ``root``."""
    source = MODULES / "aws"
    manifest = load_manifest(source / "manifest.json")
    release = root / "modules" / "aws" / manifest.version
    release.mkdir(parents=True)
    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode="w:gz") as tar:
        for name in manifest.files:
            tar.add(source / name, arcname=name)
    (release / "module.tar.gz").write_bytes(archive.getvalue())
    manifest_bytes = (source / "manifest.json").read_bytes()
    (release / "manifest.json").write_bytes(manifest_bytes)
    (release / "manifest.json.sig").write_bytes(sign(private, manifest_bytes))
    index = {
        "provider": "aws",
        "releases": [
            {
                "version": manifest.version,
                "orchestration": manifest.orchestration,
                "digest": manifest.digest,
                "yanked": False,
            },
            {
                "version": "9.0.0",
                "orchestration": "aws.v1",
                "digest": manifest.digest,
                "yanked": True,
            },
        ],
    }
    index_bytes = json.dumps(index).encode()
    index_path = root / "modules" / "aws" / "index.json"
    index_path.write_bytes(index_bytes)
    index_path.with_name("index.json.sig").write_bytes(sign(private, index_bytes))


@pytest.mark.parametrize("provider", ["aws", "nebius", "gcp"])
def test_bundled_modules_match_their_manifests(provider: str) -> None:
    directory = MODULES / provider
    manifest = load_manifest(directory / "manifest.json")

    assert manifest.files == module_file_names(directory)
    check_module(directory, manifest)


# What EC2 takes in a security group or rule description.
EC2_DESCRIPTION = re.compile(r"[a-zA-Z0-9. _\-:/()#,@\[\]+=&;{}!$*]{0,255}")


def test_aws_module_descriptions_are_ones_ec2_accepts() -> None:
    directory = MODULES / "aws"
    descriptions = [
        match.group(1)
        for name in module_file_names(directory)
        if name.endswith(".tf") and name not in ("variables.tf", "outputs.tf")
        for match in re.finditer(
            r'^\s*description\s*=\s*"([^"]*)"',
            (directory / name).read_text(),
            re.MULTILINE,
        )
    ]

    assert descriptions
    assert [d for d in descriptions if not EC2_DESCRIPTION.fullmatch(d)] == []


def test_module_digest_treats_crlf_as_lf(tmp_path: Path) -> None:
    (tmp_path / "lf").mkdir()
    (tmp_path / "crlf").mkdir()
    (tmp_path / "lf" / "main.tf").write_bytes(b'resource "x" {}\n')
    (tmp_path / "crlf" / "main.tf").write_bytes(b'resource "x" {}\r\n')

    assert module_digest(tmp_path / "lf", ("main.tf",)) == module_digest(
        tmp_path / "crlf", ("main.tf",)
    )


def test_a_signed_release_is_fetched_and_yanked_ones_are_skipped(
    tmp_path: Path, keypair: tuple[Ed25519PrivateKey, bytes]
) -> None:
    private, public = keypair
    publish_aws(tmp_path / "catalog", private)
    catalog = ModuleCatalog(
        (tmp_path / "catalog").as_uri(), public, cache_dir=tmp_path / "cache"
    )

    bundled = load_manifest(MODULES / "aws" / "manifest.json").version

    latest = catalog.latest("aws")
    fetched = catalog.fetch("aws", bundled)

    assert latest is not None
    assert latest.version == bundled
    check_module(fetched, load_manifest(fetched / "manifest.json"))


def test_a_bad_signature_is_rejected(
    tmp_path: Path, keypair: tuple[Ed25519PrivateKey, bytes]
) -> None:
    private, public = keypair
    publish_aws(tmp_path / "catalog", private)
    signature = tmp_path / "catalog" / "modules" / "aws" / "index.json.sig"
    signature.write_bytes(base64.b64encode(b"x" * 64) + b"\n")
    catalog = ModuleCatalog(
        (tmp_path / "catalog").as_uri(), public, cache_dir=tmp_path / "cache"
    )

    with pytest.raises(click.ClickException, match="signature is invalid"):
        catalog.index("aws")


def test_an_unreachable_catalog_falls_back_to_the_bundled_module(
    tmp_path: Path, keypair: tuple[Ed25519PrivateKey, bytes]
) -> None:
    catalog = ModuleCatalog(
        (tmp_path / "missing").as_uri(), keypair[1], cache_dir=tmp_path / "cache"
    )

    pin = install_pinned_module(
        MODULES / "aws", tmp_path / "terraform", requested_version=None, catalog=catalog
    )

    assert pin.version == load_manifest(MODULES / "aws" / "manifest.json").version
    assert (tmp_path / "terraform" / "main.tf").is_file()


@pytest.mark.parametrize("name", ["../main.tf", "nested/main.tf"])
def test_a_module_archive_cannot_write_outside_its_directory(
    tmp_path: Path, name: str
) -> None:
    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode="w:gz") as tar:
        info = tarfile.TarInfo(name=name)
        info.size = 1
        tar.addfile(info, io.BytesIO(b"x"))

    with pytest.raises(click.ClickException):
        _extract_module(archive.getvalue(), tmp_path / "out", ("main.tf",))

    assert not (tmp_path / "main.tf").exists()


FLOOR = ModuleFloor(minimum="1.3.0", upgrade_to="1.4.0")


@pytest.mark.parametrize(
    ("pinned", "spec", "flag", "chosen", "said"),
    [
        (None, None, None, None, ""),
        ("1.2.0", None, None, "1.4.0", ""),
        ("1.3.1", None, None, "1.3.1", ""),
        ("1.2.0", None, "1.2.1", "1.2.1", ""),
        ("1.2.0", "1.2.0", None, "1.2.0", "It keeps the spec's release."),
        (None, "1.4.0", None, "1.4.0", ""),
    ],
    ids=[
        "no-pin",
        "old-pin-goes-to-the-floor",
        "pin-at-or-past-the-floor",
        "flag-decides",
        "spec-pin-below-the-floor-stays",
        "spec-pin-past-the-floor",
    ],
)
def test_a_pin_below_the_floor_moves_to_it_unless_the_spec_pins_one(
    capsys: pytest.CaptureFixture[str],
    pinned: str | None,
    spec: str | None,
    flag: str | None,
    chosen: str | None,
    said: str,
) -> None:
    pin = (
        None
        if pinned is None
        else ModulePin("arena-cluster-nebius", pinned, "sha256:x", "nebius.v1", ())
    )

    assert selected_module_version(pin, spec, flag, FLOOR) == chosen
    out = capsys.readouterr().out
    assert said in out
    assert said or not out.strip()


def test_a_spec_pin_that_disagrees_with_an_old_pin_still_stops() -> None:
    pin = ModulePin("arena-cluster-nebius", "1.2.0", "sha256:x", "nebius.v1", ())

    with pytest.raises(click.ClickException, match="Pass --module-version"):
        selected_module_version(pin, "1.1.0", None, FLOOR)
