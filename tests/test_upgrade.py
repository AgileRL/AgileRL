# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""Upgrade-and-re-run when Arena refuses this agilerl release."""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
from collections.abc import Callable, Iterator
from pathlib import Path

import click
import pytest

from agilerl import install_commands, upgrade
from agilerl.client import response_error
from agilerl.exceptions import ArenaAPIError, ArenaClientUpgradeRequiredError

# The real detector: conftest replaces install_commands.install_method in every test.
from agilerl.install_commands import install_method as detect_install_method
from agilerl.output import handle_error
from agilerl.upgrade import (
    AUTO_UPGRADE_ENV,
    CLI_MODULE,
    UPGRADE_RETRIED_ENV,
    offer_upgrade,
    upgrade_requirement,
)

DESCRIPTION = (
    "agilerl 0.9.0 is no longer supported; the minimum is 1.0.0. "
    "Run: pip install -U agilerl"
)
SNOWFLAKE_DESCRIPTION = (
    "agilerl 0.9.0 is no longer supported; the minimum is 1.0.0. "
    'Run: pip install -U "agilerl[snowflake]"'
)


class Execed(Exception):
    """Stands in for ``os.execv``, which never returns."""


class TtyInput(io.StringIO):
    def isatty(self) -> bool:
        return True


class Host:
    """Records the install run and the re-exec instead of performing them."""

    def __init__(self, install_exit: int) -> None:
        self.install_exit = install_exit
        self.reexec_exit = 0
        self.install_args: list[str] | None = None
        self.reexec_args: list[str] | None = None
        self.execv_args: tuple[str, list[str]] | None = None

    def run(self, args: list[str], check: bool) -> subprocess.CompletedProcess[str]:
        if CLI_MODULE in args:
            self.reexec_args = args
            return subprocess.CompletedProcess(args, self.reexec_exit)
        self.install_args = args
        return subprocess.CompletedProcess(args, self.install_exit)

    def execv(self, path: str, argv: list[str]) -> None:
        self.execv_args = (path, argv)
        raise Execed


@pytest.fixture
def host(monkeypatch: pytest.MonkeyPatch) -> Iterator[Host]:
    recorded = Host(install_exit=0)
    monkeypatch.setattr(upgrade.subprocess, "run", recorded.run)
    monkeypatch.setattr(upgrade.os, "execv", recorded.execv)
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(upgrade, "installed_extras", list)
    monkeypatch.setattr(sys, "argv", ["arena", "experiments", "list"])
    monkeypatch.delenv(AUTO_UPGRADE_ENV, raising=False)
    monkeypatch.delenv(UPGRADE_RETRIED_ENV, raising=False)
    yield recorded
    # offer_upgrade sets this for the re-run; monkeypatch does not track it.
    os.environ.pop(UPGRADE_RETRIED_ENV, None)


@pytest.fixture
def tty(monkeypatch: pytest.MonkeyPatch) -> Callable[[str], None]:
    def answer(text: str) -> None:
        monkeypatch.setattr(sys, "stdin", TtyInput(text))
        monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
        monkeypatch.setattr(sys.stderr, "isatty", lambda: True)

    return answer


def test_yes_upgrades_and_re_runs_the_command_once(
    host: Host, tty: Callable[[str], None], capsys: pytest.CaptureFixture[str]
) -> None:
    tty("y\n")

    with pytest.raises(Execed):
        offer_upgrade(DESCRIPTION)

    assert host.install_args == [
        sys.executable,
        "-m",
        "pip",
        "install",
        "-U",
        "agilerl",
    ]
    assert host.execv_args == (
        sys.executable,
        [sys.executable, "-m", "agilerl.cli", "experiments", "list"],
    )
    assert upgrade.os.environ[UPGRADE_RETRIED_ENV] == "1"
    assert "Upgrade agilerl now? [Y/n]" in capsys.readouterr().err


def test_no_exits_without_running_pip(host: Host, tty: Callable[[str], None]) -> None:
    tty("n\n")

    with pytest.raises(click.exceptions.Exit) as raised:
        offer_upgrade(DESCRIPTION)

    assert raised.value.exit_code == 1
    assert host.install_args is None
    assert host.execv_args is None


@pytest.mark.parametrize(
    ("method", "command"),
    [
        ("uv tool", ["uv", "tool", "upgrade", "agilerl"]),
        ("uv", ["uv", "pip", "install", "--python", sys.executable, "-U", "agilerl"]),
        ("pip", [sys.executable, "-m", "pip", "install", "-U", "agilerl"]),
    ],
)
def test_a_failed_upgrade_runs_the_installers_command_and_prints_it(
    host: Host,
    tty: Callable[[str], None],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    method: str,
    command: list[str],
) -> None:
    monkeypatch.setattr(install_commands, "install_method", lambda: method)
    host.install_exit = 1
    tty("y\n")

    with pytest.raises(click.exceptions.Exit):
        offer_upgrade(DESCRIPTION)

    assert host.install_args == command
    assert host.execv_args is None
    assert capsys.readouterr().err.endswith(
        f"The upgrade failed. Run: {' '.join(command)}\n"
    )


def test_without_a_tty_nothing_is_asked_or_run(host: Host) -> None:
    offer_upgrade(DESCRIPTION)

    assert host.install_args is None
    assert host.execv_args is None


@pytest.mark.parametrize(
    ("installed", "description", "expected"),
    [
        ([], DESCRIPTION, "agilerl"),
        (["hub"], DESCRIPTION, "agilerl[hub]"),
        (["hub"], SNOWFLAKE_DESCRIPTION, "agilerl[hub,snowflake]"),
    ],
)
def test_the_upgrade_keeps_installed_extras_and_adds_named_ones(
    monkeypatch: pytest.MonkeyPatch,
    installed: list[str],
    description: str,
    expected: str,
) -> None:
    monkeypatch.setattr(upgrade, "installed_extras", lambda: installed)

    assert upgrade_requirement(description) == expected


def test_a_426_from_arena_offers_the_upgrade_at_the_cli_error_boundary(
    host: Host, tty: Callable[[str], None]
) -> None:
    body = json.dumps({"error": "client_upgrade_required", "description": DESCRIPTION})
    error = response_error(426, body)
    tty("y\n")

    with pytest.raises(Execed):
        handle_error(error)

    assert host.install_args[-1] == "agilerl"


def test_another_426_error_is_not_an_upgrade() -> None:
    error = response_error(426, json.dumps({"error": "other", "description": "No."}))

    assert isinstance(error, ArenaAPIError)
    assert not isinstance(error, ArenaClientUpgradeRequiredError)


class InstallerRecord:
    def __init__(self, installer: str | None) -> None:
        self.installer = installer

    def read_text(self, filename: str) -> str | None:
        return self.installer if filename == "INSTALLER" else None


@pytest.fixture
def fresh_install_detection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[Path]:
    monkeypatch.setattr(sys, "prefix", str(tmp_path))
    detect_install_method.cache_clear()
    yield tmp_path
    detect_install_method.cache_clear()


def test_a_uv_tool_environment_is_detected_by_its_receipt(
    fresh_install_detection: Path,
) -> None:
    (fresh_install_detection / "uv-receipt.toml").write_text("[tool]\n")

    assert detect_install_method() == "uv tool"


@pytest.mark.parametrize(
    ("installer", "method"), [("uv", "uv"), ("pip\n", "pip"), (None, "pip")]
)
def test_other_environments_follow_the_installer_record(
    fresh_install_detection: Path,
    monkeypatch: pytest.MonkeyPatch,
    installer: str | None,
    method: str,
) -> None:
    monkeypatch.setattr(
        install_commands.metadata,
        "distribution",
        lambda name: InstallerRecord(installer),
    )

    assert detect_install_method() == method
