# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""What the CLI keeps between commands: the CLI key, the current agent and the welcome, under ``~/.arena``."""

from __future__ import annotations

import json
import os
import stat
import tempfile
from pathlib import Path
from typing import Any

from agilerl.exceptions import ArenaConfigError

BASE_URL = "https://arena.agilerl.com"
AGENT_ENV = "ARENA_AGENT"


def arena_dir() -> Path:
    """The CLI's state directory.

    :return: ``~/.arena``.
    """
    return Path.home() / ".arena"


def read_json(path: Path) -> dict[str, Any]:
    """A JSON object from *path*, or ``{}`` when there is none.

    :param path: File to read.
    :return: Its object.
    """
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else {}


def write_private_json(path: Path, data: dict[str, Any]) -> None:
    """Write *data* readable by the owner only, replacing the file in one step.

    :param path: File to write.
    :param data: Object to store.
    """
    write_private_text(path, json.dumps(data, indent=2))


def write_private_text(path: Path, text: str) -> None:
    """Write *text* readable by the owner only, in a directory only the owner opens, replacing the file in one step.

    :param path: File to write.
    :param text: Its contents.
    """
    for directory in (arena_dir(), path.parent):
        directory.mkdir(mode=stat.S_IRWXU, parents=True, exist_ok=True)
        os.chmod(directory, stat.S_IRWXU)
    # mkstemp makes the file owner-only; os.replace means a crash never leaves half a file.
    fd, temp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.replace(temp, path)
    except BaseException:
        Path(temp).unlink(missing_ok=True)
        raise


def credentials_path() -> Path:
    """The stored CLI key's file.

    :return: ``~/.arena/credentials.json``.
    """
    return arena_dir() / "credentials.json"


def stored_key() -> dict[str, Any]:
    """The stored CLI key: ``token``, ``id``, ``label`` and ``base_url``, or ``{}``.

    A V1 login file at the same path holds no CLI key, so it counts as none.

    :return: The stored key.
    """
    stored = read_json(credentials_path())
    return stored if {"token", "id", "base_url"} <= stored.keys() else {}


def store_key(key: dict[str, Any], base_url: str) -> None:
    """Keep a new CLI key for later commands.

    :param key: Arena's ``CreatedKeyView``.
    :param base_url: The Arena it belongs to.
    """
    stored = {"token": key["token"], "id": key["id"], "label": key.get("label")}
    write_private_json(credentials_path(), {**stored, "base_url": base_url})


def forget_key() -> None:
    """Delete the stored CLI key."""
    credentials_path().unlink(missing_ok=True)


def settings_path() -> Path:
    """The CLI's settings file.

    :return: ``~/.arena/config.json``.
    """
    return arena_dir() / "config.json"


def saved_agent() -> str | None:
    """The agent ``arena agent use`` saved, or ``None``.

    :return: Its id or name.
    """
    return read_json(settings_path()).get("agent")


def saved_agent_name() -> str | None:
    """Return the saved agent name, or ``None`` if unset or invalid.

    :return: Saved agent name.
    """
    name = read_json(settings_path()).get("agentName")
    return name if isinstance(name, str) else None


def save_agent(agent: str | None, name: str | None = None) -> None:
    """Save the current agent, or clear it with ``None``.

    :param agent: Agent ID or name.
    :param name: Optional agent name stored alongside the ID.
    """
    settings = read_json(settings_path())
    if agent is None:
        settings.pop("agent", None)
        settings.pop("agentName", None)
    else:
        settings["agent"] = agent
        if name is None:
            settings.pop("agentName", None)
        else:
            settings["agentName"] = name
    write_private_json(settings_path(), settings)


def current_agent() -> str | None:
    """The agent commands act on without ``--agent``: ``ARENA_AGENT``, then the saved agent.

    :return: Its id or name, or ``None``.
    """
    return os.environ.get(AGENT_ENV) or saved_agent()


def welcomed() -> bool:
    """Whether the welcome screen was shown on this machine.

    :return: ``True`` once it was.
    """
    return bool(read_json(settings_path()).get("welcomed"))


def mark_welcomed() -> None:
    """Record that the welcome screen was shown."""
    settings = read_json(settings_path())
    write_private_json(settings_path(), {**settings, "welcomed": True})


def resolve_agent(flag: str | None, env: str | None, saved: str | None) -> str:
    """The agent a command acts on: ``--agent``, then ``ARENA_AGENT``, then the saved agent.

    :param flag: The ``--agent`` value.
    :param env: ``ARENA_AGENT``.
    :param saved: The agent ``arena agent use`` saved.
    :return: The agent's id or name.
    :raises ArenaConfigError: If none of the three is set.
    """
    agent = flag or env or saved
    if not agent:
        msg = "No agent is selected."
        raise ArenaConfigError(
            msg,
            sdk_hint="Pass an agent id.",
            cli_hint=f"Pass --agent, set {AGENT_ENV}, or run 'arena agent use NAME'.",
        )
    return agent
