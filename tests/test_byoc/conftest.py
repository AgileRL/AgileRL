# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""The simulated Nebius tenant the cluster tests run the CLI against."""

from __future__ import annotations

import subprocess
import tempfile
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import httpx
import pytest

from .azure_world import AzureWorld
from .nebius_world import World, process_class


@pytest.fixture
def world(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> Iterator[World]:
    """A tenant with nothing of Arena's in it, behind every process and request."""
    world = World(tmp_path)
    programs = tmp_path / "bin"
    programs.mkdir()
    for name in ("nebius", "kubectl", "terraform", "helm"):
        (programs / name).touch(mode=0o755)
    for name in ("SA_ID", "AUTHKEY_PRIVATE_PATH", "AUTHKEY_PUBLIC_ID", "KUBECONFIG"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("PATH", str(programs))
    monkeypatch.setenv("NEBIUS_CLI", str(programs / "nebius"))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "state-key")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "state-secret")
    monkeypatch.setenv("ARENA_API_KEY", "cli-key")
    monkeypatch.setenv("ARENA_BASE_URL", "http://arena.test")
    (tmp_path / "tmp").mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "tmp"))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(subprocess, "Popen", process_class(world))
    skip_waits(world, monkeypatch)
    real = httpx.Client
    monkeypatch.setattr(
        httpx,
        "Client",
        lambda **options: real(transport=httpx.MockTransport(world.answer), **options),
    )
    yield world
    assert world.unsupported == [], "commands nebius_world has no answer for"
    printed = "".join(capsys.readouterr()) + caplog.text
    assert world.private_key_copies(None, printed) == []


def skip_waits(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    """Move the clock on a sleep, without sleeping."""
    clocks: dict[str, Callable[[], float]] = {
        "monotonic": time.monotonic,
        "time": time.time,
    }

    def sleep(seconds: float) -> None:
        world.waited += seconds

    monkeypatch.setattr(time, "sleep", sleep)
    for name, clock in clocks.items():
        monkeypatch.setattr(time, name, lambda clock=clock: clock() + world.waited)


@pytest.fixture
def subscription(world: World, monkeypatch: pytest.MonkeyPatch) -> AzureWorld:
    """Use the isolated PATH, HTTP transport and clock from the cluster fixture."""
    programs = world.root / "bin"
    for tool in ("az", "kubelogin"):
        (programs / tool).touch(mode=0o755)
    azure = AzureWorld(programs)

    class Process(process_class(world)):
        def __init__(self, args: list[str], **options: object) -> None:
            if Path(args[0]).name == "az" and not (programs / "az").exists():
                raise FileNotFoundError(args[0])
            super().__init__(args, **options)

        def communicate(
            self, input: str | bytes | None = None, timeout: float | None = None
        ) -> tuple[object, object]:
            text = input.decode() if isinstance(input, bytes) else input or ""
            self.returncode, out, err = azure.process(
                self.args, text, timeout, self.options
            )
            return self.shown("stdout", out), self.shown("stderr", err)

        def kill(self) -> None:
            azure.killed = True
            self.returncode = -9

    monkeypatch.setattr(subprocess, "Popen", Process)
    return azure


@pytest.fixture
def idle_hosts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cluster) -> None:
    """Run the host CLIs against the volume test's cluster."""
    for tool in ("aws", "gcloud", "kubectl"):
        (tmp_path / tool).touch(mode=0o755)
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setattr(subprocess, "Popen", process_class(cluster))
    monkeypatch.setattr(time, "monotonic", lambda: cluster.elapsed)
