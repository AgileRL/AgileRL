# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""What ``arena agent connect`` gives each local coding harness: its env variables, its config files and its warnings."""

from __future__ import annotations

import json
import shlex
from dataclasses import dataclass
from pathlib import Path

import yaml

AGENT_KEY_ENV = "ARENA_AGENT_KEY"
# opencode and pi send a provider named openai to the vendor's defaults.
PROVIDER = "arena"
# The deployment picks the model, so every harness asks for this one.
MODEL = "agent"
OWN_CLUSTER = (
    "The agent's URL is your cluster's edge, reachable only inside your network."
)


@dataclass(frozen=True)
class Harness:
    """A harness connect knows: the command it runs as, how to install it, and the variable that replaces its home."""

    command: str
    install: str
    home_variable: str | None = None


HARNESSES = {
    "claude-code": Harness("claude", "npm install -g @anthropic-ai/claude-code"),
    "codex": Harness("codex", "npm install -g @openai/codex", "CODEX_HOME"),
    "hermes": Harness(
        "hermes", "https://github.com/NousResearch/hermes-agent", "HERMES_HOME"
    ),
    "opencode": Harness("opencode", "npm install -g opencode-ai"),
    "pi": Harness(
        "pi", "npm install -g @mariozechner/pi-coding-agent", "PI_CODING_AGENT_DIR"
    ),
}


@dataclass(frozen=True)
class Setup:
    """One harness's setup: env variables (``None`` stands for the key not given) and files by name."""

    env: dict[str, str | None]
    files: dict[str, str]


def claude_code_env(url: str, key: str | None) -> dict[str, str | None]:
    """Claude Code's env: the agent as its Anthropic endpoint, and :data:`MODEL` for every model it asks for.

    :param url: The agent's URL; the Anthropic SDK adds ``/v1`` itself.
    :param key: The agent key, or ``None`` when it wasn't given.
    :return: The env variables.
    """
    models = (
        "ANTHROPIC_MODEL",
        "ANTHROPIC_SMALL_FAST_MODEL",
        "ANTHROPIC_DEFAULT_OPUS_MODEL",
        "ANTHROPIC_DEFAULT_SONNET_MODEL",
        "ANTHROPIC_DEFAULT_HAIKU_MODEL",
        "CLAUDE_CODE_SUBAGENT_MODEL",
    )
    return {
        "ANTHROPIC_BASE_URL": url,
        "ANTHROPIC_AUTH_TOKEN": key,
        **dict.fromkeys(models, MODEL),
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
        # Marks Claude Code's housekeeping calls (titles, compaction), which datasets leave out.
        "CLAUDE_CODE_GATEWAY_HINT_HEADERS": "1",
        # Cleared so Claude Code doesn't also send the user's own Anthropic key to the agent.
        "ANTHROPIC_API_KEY": "",
    }


def harness_setup(harness: str, url: str, folder: Path, key: str | None) -> Setup:
    """The env variables and files that point *harness* at the agent.

    :param harness: A name in :data:`HARNESSES`.
    :param url: The agent's URL, without ``/v1``.
    :param folder: The harness's directory under ``~/.arena/harnesses``.
    :param key: The agent key, or ``None`` when it wasn't given.
    :return: The setup; the key is in its env only.
    """
    base_url = f"{url}/v1"
    if harness == "claude-code":
        return Setup(claude_code_env(url, key), {})
    if harness == "codex":
        config = (
            f'model = "{MODEL}"\n'
            f'model_provider = "{PROVIDER}"\n'
            'web_search = "disabled"\n'
            f"\n[model_providers.{PROVIDER}]\n"
            f'name = "{PROVIDER}"\n'
            f"base_url = {json.dumps(base_url)}\n"
            f'env_key = "{AGENT_KEY_ENV}"\n'
            'wire_api = "responses"\n'
        )
        return Setup(
            {"CODEX_HOME": str(folder), AGENT_KEY_ENV: key}, {"config.toml": config}
        )
    if harness == "hermes":
        endpoint = {"provider": "custom", "model": MODEL, "base_url": base_url}
        config = {
            "model": {"default": MODEL, "provider": "custom", "base_url": base_url},
            "auxiliary": {"vision": endpoint, "compression": endpoint},
        }
        env = {
            "HERMES_HOME": str(folder),
            "OPENAI_BASE_URL": base_url,
            "OPENAI_API_KEY": key,
        }
        return Setup(env, {"config.yaml": yaml.safe_dump(config, sort_keys=False)})
    if harness == "opencode":
        config = {
            "provider": {
                PROVIDER: {
                    "npm": "@ai-sdk/openai-compatible",
                    "name": PROVIDER,
                    "options": {
                        "baseURL": base_url,
                        "apiKey": f"{{env:{AGENT_KEY_ENV}}}",
                    },
                    "models": {MODEL: {"name": MODEL}},
                }
            },
            "enabled_providers": [PROVIDER],
            "model": f"{PROVIDER}/{MODEL}",
            "small_model": f"{PROVIDER}/{MODEL}",
        }
        env = {"OPENCODE_CONFIG": str(folder / "opencode.json"), AGENT_KEY_ENV: key}
        return Setup(env, {"opencode.json": json.dumps(config, indent=2) + "\n"})
    models_config = {
        "providers": {
            PROVIDER: {
                "baseUrl": base_url,
                "api": "openai-completions",
                "apiKey": AGENT_KEY_ENV,
                "models": [{"id": MODEL}],
            }
        }
    }
    settings = {"defaultProvider": PROVIDER, "defaultModel": MODEL}
    return Setup(
        {"PI_CODING_AGENT_DIR": str(folder), AGENT_KEY_ENV: key},
        {
            "models.json": json.dumps(models_config, indent=2) + "\n",
            "settings.json": json.dumps(settings, indent=2) + "\n",
        },
    )


def env_lines(env: dict[str, str | None], shell: str) -> list[str]:
    """Lines that set *env* in *shell*, each value quoted so it can't break out.

    :param env: From :class:`Setup`; ``None`` reads ``ARENA_AGENT_KEY`` when sourced.
    :param shell: ``sh`` or ``powershell``.
    :return: ``export NAME=VALUE`` or ``$env:NAME = 'VALUE'`` lines.
    """
    lines = []
    for name, value in env.items():
        if shell == "sh":
            quoted = f'"${AGENT_KEY_ENV}"' if value is None else shlex.quote(value)
            lines.append(f"export {name}={quoted}")
        else:
            quoted = (
                f"$env:{AGENT_KEY_ENV}"
                if value is None
                else "'" + value.replace("'", "''") + "'"
            )
            lines.append(f"$env:{name} = {quoted}")
    return lines
