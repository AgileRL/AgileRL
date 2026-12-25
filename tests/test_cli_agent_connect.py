# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""``arena agent keys create`` mints an agent key through the browser sign-in, and ``arena agent connect`` sets a local harness up to call the agent."""

from __future__ import annotations

import json
import os
import re
import shlex
import socket
import stat
import subprocess
import threading
import webbrowser
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs

import pytest
import yaml
from click.testing import CliRunner, Result

from agilerl.cli import main

AGENT = "01M9TH3MBA9N69VT879VNJMX4E"
SLUG = "my-agent"
MANAGED_MODEL = "Qwen/Qwen3.6-35B-A3B"
CLI_KEY = "arena_pat_clikeysecret0000"
AGENT_KEY = "arena_agt_givenkeysecret0001"  # gitleaks:allow (a fake test key)
MINTED = "arena_agt_mintedkeysecret0002"
HARNESSES = ("claude-code", "codex", "hermes", "opencode", "pi")
COMMANDS = {
    "claude-code": "claude",
    "codex": "codex",
    "hermes": "hermes",
    "opencode": "opencode",
    "pi": "pi",
}
INSTALL = {
    "claude-code": "npm install -g @anthropic-ai/claude-code",
    "codex": "npm install -g @openai/codex",
    "hermes": "https://github.com/NousResearch/hermes-agent",
    "opencode": "npm install -g opencode-ai",
    "pi": "npm install -g @mariozechner/pi-coding-agent",
}
HOME_VARIABLES = {
    "codex": "CODEX_HOME",
    "hermes": "HERMES_HOME",
    "pi": "PI_CODING_AGENT_DIR",
}
KEY_HINT = "Export it with: export ARENA_AGENT_KEY=<key printed above>"
DEVICE_URL = "http://127.0.0.1/device?user_code=ABCD-EFGH"
CREATED_KEY = {
    "id": "01M9TH3MBA9N69VT879VNJMX5K",
    "kind": "agent",
    "agentId": AGENT,
    "publicId": "6f1c2a9e-0d7b-4c1e-9a55-3b2f8e7d6c10",
    "label": "cli devbox",
    "secretLastFour": "0002",
    "expiresAt": None,
    "lastUsedAt": None,
    "revokedAt": None,
    "rotatedFromId": None,
    "createdAt": "2026-12-14T10:00:00Z",
    "token": MINTED,
}
POSIX_ONLY = pytest.mark.skipif(
    os.name == "nt", reason="file modes and sh exist on POSIX only"
)


@dataclass
class Arena:
    """What the stand-in Arena answers, and every request it got."""

    url: str = ""
    serving_mode: str = "managed"
    agent_url: str | None = None
    key_status: int = 201
    key_body: dict[str, Any] = field(default_factory=lambda: dict(CREATED_KEY))
    models_status: int = 200
    models_body: dict[str, Any] = field(
        default_factory=lambda: {"object": "list", "data": [{"id": "agent"}]}
    )
    managed_models_status: int = 200
    managed_models: list[dict[str, Any]] = field(default_factory=list)
    requests: list[tuple[str, str, dict[str, str], Any]] = field(default_factory=list)

    def sent(self, method: str, path: str) -> list[tuple[dict[str, str], Any]]:
        """Headers and JSON body of each request to *path*."""
        return [(h, b) for m, p, h, b in self.requests if (m, p) == (method, path)]

    def answer(
        self, method: str, path: str, body: Any
    ) -> tuple[int, dict[str, Any] | list[Any] | None]:
        if (method, path) == ("GET", f"/api/agents/{AGENT}"):
            return 200, {
                "id": AGENT,
                "name": "My Agent",
                "slug": SLUG,
                "url": self.agent_url,
                "currentDeploymentId": "01M9TH3MBA9N69VT879VNJMX6D",
                "deploymentPhase": "Running",
                "deployment": {
                    "id": "01M9TH3MBA9N69VT879VNJMX6D",
                    "servingMode": self.serving_mode,
                    "managedModel": (
                        MANAGED_MODEL if self.serving_mode == "managed" else None
                    ),
                    "phase": "Running",
                },
            }
        if (method, path) == ("GET", "/api/managed-models"):
            return self.managed_models_status, self.managed_models
        if (method, path) == ("GET", "/api/harnesses"):
            return 200, [{"name": name, "description": name} for name in HARNESSES]
        if (method, path) == ("POST", f"/api/agents/{AGENT}/keys"):
            return self.key_status, self.key_body
        if (method, path) == ("GET", "/agent/v1/models"):
            return self.models_status, self.models_body
        return 404, None


class ArenaHandler(BaseHTTPRequestHandler):
    """Records each request and answers it from its :class:`Arena`."""

    arena: Arena

    def handle_any(self, method: str) -> None:
        arena = self.arena
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b""
        body = json.loads(raw) if raw else None
        path = self.path.split("?")[0]
        arena.requests.append((method, path, dict(self.headers), body))
        status, answer = arena.answer(method, path, body)
        payload = b"Not Found" if answer is None else json.dumps(answer).encode()
        self.send_response(status)
        self.send_header(
            "Content-Type", "text/plain" if answer is None else "application/json"
        )
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self) -> None:
        self.handle_any("GET")

    def do_POST(self) -> None:
        self.handle_any("POST")

    def log_message(self, *args: object) -> None:
        pass


@dataclass
class Keycloak:
    """The device flow's outcome, and the sessions it ended."""

    url: str = ""
    outcome: str = "approve"
    interval: int = 0
    devices: int = 0
    ended: list[str] = field(default_factory=list)


class KeycloakHandler(BaseHTTPRequestHandler):
    """Keycloak's device, token and logout endpoints, failing as :class:`Keycloak` says."""

    keycloak: Keycloak

    def do_POST(self) -> None:
        keycloak = self.keycloak
        form = parse_qs(self.rfile.read(int(self.headers["Content-Length"])).decode())
        if self.path.endswith("/auth/device"):
            keycloak.devices += 1
            self.reply(
                200,
                {
                    "device_code": "device-123",
                    "user_code": "ABCD-EFGH",
                    "verification_uri_complete": DEVICE_URL,
                    "interval": keycloak.interval,
                    "expires_in": 600,
                },
            )
        elif self.path.endswith("/logout"):
            keycloak.ended.extend(form.get("refresh_token", []))
            self.send_response(204)
            self.end_headers()
        elif keycloak.outcome == "pending":
            self.reply(400, {"error": "authorization_pending"})
        elif keycloak.outcome == "expired":
            self.reply(400, {"error": "expired_token"})
        else:
            self.reply(
                200,
                {
                    "access_token": "keycloak-access",
                    "refresh_token": "keycloak-refresh",
                    "token_type": "Bearer",
                },
            )

    def reply(self, status: int, body: dict[str, object]) -> None:
        raw = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def log_message(self, *args: object) -> None:
        pass


class NoBrowser(webbrowser.BaseBrowser):
    """Opens nothing; records the URL, or fails as a machine with no display does."""

    def __init__(self, fail: bool) -> None:
        super().__init__("none")
        self.fail = fail
        self.opened: list[str] = []

    def open(self, url: str, new: int = 0, autoraise: bool = True) -> bool:
        self.opened.append(url)
        if self.fail:
            msg = "could not locate runnable browser"
            raise webbrowser.Error(msg)
        return True


def serve(
    handler: type[BaseHTTPRequestHandler], name: str, state: Any
) -> Iterator[str]:
    bound = type("Handler", (handler,), {name: state})
    server = ThreadingHTTPServer(("127.0.0.1", 0), bound)
    # shutdown() waits up to one poll; the default 0.5 s per server breaks the 1 s test budget.
    threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
    ).start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


@pytest.fixture
def arena() -> Iterator[Arena]:
    state = Arena()
    for url in serve(ArenaHandler, "arena", state):
        state.url = url
        state.agent_url = f"{url}/agent"
        yield state


@pytest.fixture
def keycloak() -> Iterator[Keycloak]:
    state = Keycloak()
    for url in serve(KeycloakHandler, "keycloak", state):
        state.url = url
        yield state


@pytest.fixture(autouse=True)
def browser() -> NoBrowser:
    """The browser the device flow opens: none, so no test opens a real one."""
    opened = NoBrowser(fail=False)
    webbrowser.register("arena-test-browser", None, opened, preferred=True)
    return opened


@pytest.fixture
def bin_dir(tmp_path: Path) -> Path:
    """A PATH holding every harness's command."""
    path = tmp_path / "bin"
    path.mkdir()
    for command in COMMANDS.values():
        install(path, command)
    return path


def install(path: Path, command: str) -> None:
    """Put a runnable *command* in *path*, as a harness's installer would."""
    script = path / command
    script.write_text("#!/bin/sh\nexit 0\n")
    script.chmod(0o755)
    (path / f"{command}.cmd").write_text("@exit /b 0\n")


@dataclass
class Cli:
    """Runs ``arena`` as a user whose CLI key, Arena and Keycloak are the stand-ins."""

    arena: Arena
    keycloak: Keycloak
    home: Path
    path: Path

    def __call__(
        self,
        *args: str,
        env: dict[str, str | None] | None = None,
        root: tuple[str, ...] = (),
    ) -> Result:
        base: dict[str, str | None] = {
            "ARENA_API_KEY": CLI_KEY,
            "ARENA_BASE_URL": self.arena.url,
            "ARENA_KEYCLOAK_URL": self.keycloak.url,
            "ARENA_AGENT_KEY": None,
            "ARENA_AGENT": None,
            "HOME": str(self.home),
            "USERPROFILE": str(self.home),
            "PATH": str(self.path),
        }
        return CliRunner().invoke(
            main, [*root, "agent", *args, "--agent", AGENT], env={**base, **(env or {})}
        )


@pytest.fixture
def cli(arena: Arena, keycloak: Keycloak, arena_home: Path, bin_dir: Path) -> Cli:
    return Cli(arena, keycloak, arena_home, bin_dir)


def harness_dir(home: Path, harness: str) -> Path:
    return home / ".arena" / "harnesses" / SLUG / harness


def harnesses_root(home: Path) -> Path:
    return home / ".arena" / "harnesses"


def sh_env(text: str) -> dict[str, str]:
    """The variables an ``env.sh`` of ``export NAME=VALUE`` lines sets."""
    values = {}
    for line in text.splitlines():
        words = shlex.split(line, comments=True)
        if not words:
            continue
        assert words[0] == "export", line
        name, _, value = words[1].partition("=")
        values[name] = value
    return values


PS_LINE = re.compile(r"^\$env:(\w+) = '((?:[^']|'')*)'$")


def ps_env(text: str) -> dict[str, str]:
    """The variables an ``env.ps1`` of ``$env:NAME = '...'`` lines sets; any other line fails."""
    values = {}
    for line in text.splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        match = PS_LINE.match(line)
        assert match, line
        values[match[1]] = match[2].replace("''", "'")
    return values


def same_path(value: str, path: Path) -> bool:
    return Path(value).resolve() == path.resolve()


def files_under(root: Path) -> dict[Path, bytes]:
    return {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}


def connect_write(cli: Cli, harness: str, *extra: str) -> Result:
    result = cli(
        "connect", harness, "--key", AGENT_KEY, "--write", "--shell", "sh", *extra
    )
    assert result.exit_code == 0, result.output
    return result


def extra_lines(result: Result, baseline: Result) -> set[str]:
    """Lines *result* printed that *baseline* did not."""
    return set(result.output.splitlines()) - set(baseline.output.splitlines())


# arena agent keys create: promises 1-4


def test_keys_create_sends_the_browser_sign_in_token_never_the_cli_key(
    cli: Cli, arena: Arena
) -> None:
    result = cli("keys", "create")

    assert result.exit_code == 0, result.output
    [(headers, _)] = arena.sent("POST", f"/api/agents/{AGENT}/keys")
    assert headers["Authorization"] == "Bearer keycloak-access"
    assert CLI_KEY not in json.dumps(headers)


def test_keys_create_sends_the_label_and_expiry_given(cli: Cli, arena: Arena) -> None:
    result = cli("keys", "create", "--label", "laptop", "--expires-in", "30")

    assert result.exit_code == 0, result.output
    [(_, body)] = arena.sent("POST", f"/api/agents/{AGENT}/keys")
    assert body["label"] == "laptop"
    expires = datetime.fromisoformat(body["expiresAt"].replace("Z", "+00:00"))
    # The CLI reads the clock a moment before the test does.
    expected = datetime.now(timezone.utc) + timedelta(days=30)
    assert abs(expires - expected) < timedelta(minutes=5)


def test_keys_create_with_no_options_is_labelled_cli_hostname_with_no_expiry(
    cli: Cli, arena: Arena
) -> None:
    result = cli("keys", "create")

    assert result.exit_code == 0, result.output
    [(_, body)] = arena.sent("POST", f"/api/agents/{AGENT}/keys")
    assert body == {"label": f"cli {socket.gethostname()}"}


def test_keys_create_prints_only_the_token_on_stdout(cli: Cli) -> None:
    result = cli("keys", "create")

    assert result.exit_code == 0, result.output
    assert result.stdout == f"{MINTED}\n"


def test_keys_create_prints_the_keys_label_last_four_and_id_on_stderr(cli: Cli) -> None:
    result = cli("keys", "create")

    assert result.exit_code == 0, result.output
    for shown in ("cli devbox", "0002", CREATED_KEY["id"], KEY_HINT):
        assert shown in result.stderr


def test_keys_create_does_not_repeat_the_token_on_stderr(cli: Cli) -> None:
    result = cli("keys", "create")

    assert result.exit_code == 0, result.output
    assert MINTED not in result.stderr


def test_keys_create_json_prints_the_created_key(cli: Cli) -> None:
    result = cli("keys", "create", root=("--json",))

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == CREATED_KEY


def test_keys_create_writes_the_token_to_no_file(cli: Cli, arena_home: Path) -> None:
    result = cli("keys", "create")

    assert result.exit_code == 0, result.output
    holding = [
        p for p, raw in files_under(arena_home).items() if MINTED.encode() in raw
    ]
    assert holding == []


def test_keys_create_ends_the_browser_session_on_success(
    cli: Cli, keycloak: Keycloak
) -> None:
    result = cli("keys", "create")

    assert result.exit_code == 0, result.output
    assert keycloak.ended == ["keycloak-refresh"]


def test_keys_create_ends_the_browser_session_when_arena_refuses_the_key(
    cli: Cli, arena: Arena, keycloak: Keycloak
) -> None:
    arena.key_status = 403
    arena.key_body = {"error": "forbidden", "description": "The agent is archived."}

    result = cli("keys", "create")

    assert result.exit_code == 1
    assert keycloak.ended == ["keycloak-refresh"]


# arena agent keys create: failure spec


@pytest.mark.slow  # --timeout takes whole seconds, so the shortest wait is 1 s.
def test_a_sign_in_not_approved_in_time_exits_1_and_makes_no_key(
    cli: Cli, arena: Arena, keycloak: Keycloak
) -> None:
    keycloak.outcome = "pending"
    keycloak.interval = 1

    result = cli("keys", "create", "--timeout", "1")

    assert result.exit_code == 1
    assert "The sign-in was not approved within 1s." in result.output
    assert arena.sent("POST", f"/api/agents/{AGENT}/keys") == []


def test_a_sign_in_that_expired_exits_1_and_makes_no_key(
    cli: Cli, arena: Arena, keycloak: Keycloak
) -> None:
    keycloak.outcome = "expired"

    result = cli("keys", "create")

    assert result.exit_code == 1
    assert "The sign-in expired before it was approved." in result.output
    assert arena.sent("POST", f"/api/agents/{AGENT}/keys") == []


def test_keys_create_signs_in_when_no_browser_opens(cli: Cli) -> None:
    webbrowser.register(
        "arena-test-no-display", None, NoBrowser(fail=True), preferred=True
    )
    try:
        result = cli("keys", "create")
    finally:
        webbrowser.register(
            "arena-test-browser", None, NoBrowser(fail=False), preferred=True
        )

    assert result.exit_code == 0, result.output
    assert DEVICE_URL in result.stderr
    assert result.stdout == f"{MINTED}\n"


def test_keys_create_in_another_current_organization_says_to_switch(
    cli: Cli, arena: Arena
) -> None:
    arena.key_status = 404
    arena.key_body = {"error": "not_found", "description": "Agent not found."}

    result = cli("keys", "create")

    assert result.exit_code == 1
    assert "arena org use" in result.output


def test_keys_create_with_a_token_arena_refuses_names_the_keycloak(
    cli: Cli, arena: Arena, keycloak: Keycloak
) -> None:
    arena.key_status = 401
    arena.key_body = {"error": "unauthorized", "description": "Invalid token."}

    result = cli("keys", "create")

    assert result.exit_code == 1
    assert f"rejected the sign-in from {keycloak.url}" in " ".join(
        result.output.split()
    )


def test_keys_create_passes_on_the_routes_refusal(cli: Cli, arena: Arena) -> None:
    arena.key_status = 403
    arena.key_body = {"error": "forbidden", "description": "The agent is archived."}

    result = cli("keys", "create")

    assert result.exit_code == 1
    assert "The agent is archived." in result.output


# arena agent connect: promise 5, what each harness gets (and promise 26, Claude Code's hint headers)


def test_connect_claude_code_sets_the_anthropic_variables_and_writes_no_config(
    cli: Cli, arena: Arena, arena_home: Path
) -> None:
    connect_write(cli, "claude-code")

    folder = harness_dir(arena_home, "claude-code")
    assert sorted(p.name for p in folder.iterdir()) == ["env.sh"]
    models = (
        "ANTHROPIC_MODEL",
        "ANTHROPIC_SMALL_FAST_MODEL",
        "ANTHROPIC_DEFAULT_OPUS_MODEL",
        "ANTHROPIC_DEFAULT_SONNET_MODEL",
        "ANTHROPIC_DEFAULT_HAIKU_MODEL",
        "CLAUDE_CODE_SUBAGENT_MODEL",
    )
    assert sh_env((folder / "env.sh").read_text()) == {
        "ANTHROPIC_BASE_URL": arena.agent_url,
        "ANTHROPIC_AUTH_TOKEN": AGENT_KEY,
        **dict.fromkeys(models, "agent"),
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
        "CLAUDE_CODE_GATEWAY_HINT_HEADERS": "1",
        "ANTHROPIC_API_KEY": "",
    }


def test_connect_codex_points_a_responses_provider_named_arena_at_the_agent(
    cli: Cli, arena: Arena, arena_home: Path
) -> None:
    tomllib = pytest.importorskip("tomllib")  # stdlib from Python 3.11.
    connect_write(cli, "codex")

    folder = harness_dir(arena_home, "codex")
    env = sh_env((folder / "env.sh").read_text())
    assert env.keys() == {"CODEX_HOME", "ARENA_AGENT_KEY"}
    assert same_path(env["CODEX_HOME"], folder)
    assert env["ARENA_AGENT_KEY"] == AGENT_KEY
    config = tomllib.loads((folder / "config.toml").read_text())
    assert (config["model"], config["model_provider"]) == ("agent", "arena")
    assert config["web_search"] == "disabled"
    provider = config["model_providers"]["arena"]
    assert {k: provider[k] for k in ("base_url", "env_key", "wire_api")} == {
        "base_url": f"{arena.agent_url}/v1",
        "env_key": "ARENA_AGENT_KEY",
        "wire_api": "responses",
    }


def test_connect_hermes_points_its_custom_provider_and_auxiliaries_at_the_agent(
    cli: Cli, arena: Arena, arena_home: Path
) -> None:
    connect_write(cli, "hermes")

    folder = harness_dir(arena_home, "hermes")
    env = sh_env((folder / "env.sh").read_text())
    assert env.keys() == {"HERMES_HOME", "OPENAI_BASE_URL", "OPENAI_API_KEY"}
    assert same_path(env["HERMES_HOME"], folder)
    assert env["OPENAI_BASE_URL"] == f"{arena.agent_url}/v1"
    assert env["OPENAI_API_KEY"] == AGENT_KEY
    config = yaml.safe_load((folder / "config.yaml").read_text())
    endpoint = {"provider": "custom", "base_url": f"{arena.agent_url}/v1"}
    model = config["model"]
    assert {k: model[k] for k in ("default", "provider", "base_url")} == {
        "default": "agent",
        **endpoint,
    }
    for auxiliary in ("vision", "compression"):
        task = config["auxiliary"][auxiliary]
        assert {k: task[k] for k in endpoint} == endpoint


def test_connect_opencode_enables_only_an_arena_provider_reading_the_key_from_env(
    cli: Cli, arena: Arena, arena_home: Path
) -> None:
    connect_write(cli, "opencode")

    folder = harness_dir(arena_home, "opencode")
    env = sh_env((folder / "env.sh").read_text())
    assert env.keys() == {"OPENCODE_CONFIG", "ARENA_AGENT_KEY"}
    assert same_path(env["OPENCODE_CONFIG"], folder / "opencode.json")
    assert env["ARENA_AGENT_KEY"] == AGENT_KEY
    config = json.loads((folder / "opencode.json").read_text())
    provider = config["provider"]["arena"]
    assert provider["npm"] == "@ai-sdk/openai-compatible"
    assert provider["options"] == {
        "baseURL": f"{arena.agent_url}/v1",
        "apiKey": "{env:ARENA_AGENT_KEY}",
    }
    assert config["enabled_providers"] == ["arena"]
    assert (config["model"], config["small_model"]) == ("arena/agent", "arena/agent")


def test_connect_pi_defaults_to_an_arena_provider_naming_the_key_variable(
    cli: Cli, arena: Arena, arena_home: Path
) -> None:
    connect_write(cli, "pi")

    folder = harness_dir(arena_home, "pi")
    env = sh_env((folder / "env.sh").read_text())
    assert env.keys() == {"PI_CODING_AGENT_DIR", "ARENA_AGENT_KEY"}
    assert same_path(env["PI_CODING_AGENT_DIR"], folder)
    assert env["ARENA_AGENT_KEY"] == AGENT_KEY
    provider = json.loads((folder / "models.json").read_text())["providers"]["arena"]
    assert {k: provider[k] for k in ("api", "baseUrl", "apiKey")} == {
        "api": "openai-completions",
        "baseUrl": f"{arena.agent_url}/v1",
        "apiKey": "ARENA_AGENT_KEY",
    }
    settings = json.loads((folder / "settings.json").read_text())
    assert (settings["defaultProvider"], settings["defaultModel"]) == ("arena", "agent")


@pytest.mark.parametrize("harness", HARNESSES)
def test_connect_without_write_prints_what_write_would_write_and_writes_nothing(
    cli: Cli, arena_home: Path, harness: str
) -> None:
    printed = cli("connect", harness, "--key", AGENT_KEY, "--shell", "sh")
    assert printed.exit_code == 0, printed.output
    assert not harnesses_root(arena_home).exists()

    connect_write(cli, harness)

    shown = printed.stdout.splitlines()
    for path, raw in files_under(harness_dir(arena_home, harness)).items():
        if path.name == "env.sh":
            for line in raw.decode().splitlines():
                if line.strip() and not line.startswith("#"):
                    assert line in shown
        else:
            assert path.name in printed.stdout
            assert raw.decode().strip() in printed.stdout


# arena agent connect: the agent's context window (docs/design/af14-1050-cli-wording.md promise 12)


def managed_model(hub_id: str, context_tokens: object) -> dict[str, Any]:
    """A ``ManagedModelView``."""
    return {
        "hubId": hub_id,
        "displayName": hub_id,
        "provider": "Qwen",
        "contextTokens": context_tokens,
        "parameters": None,
        "inputUsdPerMtok": "0.17",
        "outputUsdPerMtok": "1.2",
        "tags": [],
    }


def limits(**given: Any) -> dict[str, Any] | None:
    """The limits a harness was given; None when it has none of them."""
    return None if all(limit is None for limit in given.values()) else given


def context_setting(home: Path, harness: str) -> Any:
    """What the harness's files say of the context window, with the limits that go with it; None when they say nothing."""
    folder = harness_dir(home, harness)
    if harness == "claude-code":
        env = sh_env((folder / "env.sh").read_text())
        return limits(
            context=env.get("CLAUDE_CODE_MAX_CONTEXT_TOKENS"),
            output=env.get("CLAUDE_CODE_MAX_OUTPUT_TOKENS"),
        )
    if harness == "codex":
        tomllib = pytest.importorskip("tomllib")  # stdlib from Python 3.11.
        config = tomllib.loads((folder / "config.toml").read_text())
        return config.get("model_context_window")
    if harness == "hermes":
        config = yaml.safe_load((folder / "config.yaml").read_text())
        return config["model"].get("context_length")
    if harness == "opencode":
        config = json.loads((folder / "opencode.json").read_text())
        return config["provider"]["arena"]["models"]["agent"].get("limit")
    [model] = json.loads((folder / "models.json").read_text())["providers"]["arena"][
        "models"
    ]
    settings = json.loads((folder / "settings.json").read_text())
    return limits(
        context=model.get("contextWindow"),
        output=model.get("maxTokens"),
        compaction=settings.get("compaction"),
    )


def pi_limits(context: int, output: int, reserve: int) -> dict[str, Any]:
    """What pi's files say of a context window of ``context`` tokens."""
    return {
        "context": context,
        "output": output,
        "compaction": {"reserveTokens": reserve},
    }


@pytest.mark.parametrize("serving_mode", ["managed", "dedicated", "byoc"])
@pytest.mark.parametrize(
    ("harness", "tokens", "setting"),
    [
        ("claude-code", 65536, {"context": "65536", "output": "8192"}),
        ("claude-code", 262144, {"context": "262144", "output": "32000"}),
        ("codex", 262144, 262144),
        ("codex", 1048576, 272000),
        ("hermes", 262144, 262144),
        ("opencode", 32768, {"context": 32768, "output": 8192}),
        ("opencode", 262144, {"context": 262144, "output": 32000}),
        ("pi", 65536, pi_limits(65536, 8192, 16384)),
        ("pi", 262144, pi_limits(262144, 16384, 65536)),
    ],
)
def test_connect_gives_the_harness_the_agents_context_window(
    cli: Cli,
    arena: Arena,
    arena_home: Path,
    serving_mode: str,
    harness: str,
    tokens: int,
    setting: object,
) -> None:
    arena.serving_mode = serving_mode
    if serving_mode == "managed":
        arena.managed_models = [
            managed_model("Qwen/Qwen3.8-27B", 4096),
            managed_model(MANAGED_MODEL, tokens),
        ]
    else:
        arena.models_body = {
            "object": "list",
            "data": [{"id": "agent", "max_model_len": tokens}],
        }

    connect_write(cli, harness)

    assert context_setting(arena_home, harness) == setting


def test_connect_with_no_key_gives_the_context_window_of_a_managed_model(
    cli: Cli, arena: Arena
) -> None:
    arena.managed_models = [managed_model(MANAGED_MODEL, 262144)]

    result = cli("connect", "claude-code", "--shell", "sh")

    assert result.exit_code == 0, result.output
    assert "export CLAUDE_CODE_MAX_CONTEXT_TOKENS=262144" in result.stdout.splitlines()


@pytest.mark.parametrize(
    ("status", "listed"),
    [(403, MANAGED_MODEL), (200, "Qwen/Qwen3.8-27B")],
    ids=["managed-models fails", "model not listed"],
)
def test_connect_takes_the_agents_own_context_window_when_managed_models_gives_none(
    cli: Cli, arena: Arena, arena_home: Path, status: int, listed: str
) -> None:
    arena.managed_models_status = status
    arena.managed_models = [managed_model(listed, 262144)]
    arena.models_body = {
        "object": "list",
        "data": [{"id": "agent", "max_model_len": 32768}],
    }

    connect_write(cli, "pi")

    assert context_setting(arena_home, "pi") == pi_limits(32768, 4096, 8192)


@pytest.mark.parametrize(
    ("harness", "length"),
    [
        ("claude-code", "32768; touch pwned"),
        ("claude-code", 32768.5),
        ("claude-code", 0),
        ("claude-code", -32768),
        ("claude-code", True),
        ("codex", "32768"),
        ("hermes", "32768"),
        ("opencode", "32768"),
        ("pi", "32768"),
    ],
)
def test_connect_takes_only_a_whole_number_above_zero_as_a_context_window(
    cli: Cli, arena: Arena, arena_home: Path, harness: str, length: object
) -> None:
    arena.serving_mode = "dedicated"
    arena.models_body = {
        "object": "list",
        "data": [{"id": "agent", "max_model_len": length}],
    }

    connect_write(cli, harness)

    assert context_setting(arena_home, harness) is None


@pytest.mark.parametrize(
    "length",
    ["32768; touch pwned", 32768.5, 0, -32768, True],
)
def test_connect_ignores_invalid_managed_context_window(
    cli: Cli, arena: Arena, arena_home: Path, length: object
) -> None:
    arena.serving_mode = "managed"
    arena.managed_models = [managed_model(MANAGED_MODEL, length)]

    connect_write(cli, "claude-code")

    assert context_setting(arena_home, "claude-code") is None


def test_connect_falls_back_to_agent_models_when_managed_context_window_is_invalid(
    cli: Cli, arena: Arena, arena_home: Path
) -> None:
    arena.serving_mode = "managed"
    arena.managed_models = [managed_model(MANAGED_MODEL, "32768; touch pwned")]
    arena.models_body = {
        "object": "list",
        "data": [{"id": "agent", "max_model_len": 32768}],
    }

    connect_write(cli, "pi")

    assert context_setting(arena_home, "pi") == pi_limits(32768, 4096, 8192)


@pytest.mark.parametrize("harness", HARNESSES)
@pytest.mark.parametrize(
    ("serving_mode", "status", "listed"),
    [
        ("managed", 403, MANAGED_MODEL),
        ("managed", 200, "Qwen/Qwen3.8-27B"),
        ("dedicated", 200, MANAGED_MODEL),
    ],
    ids=["managed-models fails", "model not listed", "no max_model_len"],
)
def test_connect_leaves_out_a_context_window_nobody_says(
    cli: Cli,
    arena: Arena,
    arena_home: Path,
    serving_mode: str,
    status: int,
    listed: str,
    harness: str,
) -> None:
    arena.serving_mode = serving_mode
    arena.managed_models_status = status
    arena.managed_models = [managed_model(listed, 262144)]

    connect_write(cli, harness)

    assert context_setting(arena_home, harness) is None


# arena agent connect: the warning when no context window is set (docs/design/af14-1190-cli-leftovers.md promise 1)

NO_WINDOW = "Arena gave no context window"


def no_window_warning(harness: str) -> str:
    return (
        f"Warning: {NO_WINDOW} for {MANAGED_MODEL}, so none is set and {harness} "
        "uses its default. Run connect again to set it."
    )


def agent_models(max_model_len: object) -> dict[str, Any]:
    """The agent's ``/v1/models``."""
    return {"object": "list", "data": [{"id": "agent", "max_model_len": max_model_len}]}


@pytest.mark.parametrize("harness", HARNESSES)
def test_connect_warns_on_stderr_that_the_harness_gets_no_context_window(
    cli: Cli, harness: str
) -> None:
    result = connect_write(cli, harness)

    assert no_window_warning(harness) in result.stderr.splitlines()
    assert NO_WINDOW not in result.stdout


@pytest.mark.parametrize(
    ("status", "listed", "tokens"),
    [
        (403, MANAGED_MODEL, 262144),
        (500, MANAGED_MODEL, 262144),
        (200, "Qwen/Qwen3.8-27B", 262144),
        (200, MANAGED_MODEL, None),
        (200, MANAGED_MODEL, "32768"),
        (200, MANAGED_MODEL, 32768.5),
        (200, MANAGED_MODEL, 0),
        (200, MANAGED_MODEL, -32768),
        (200, MANAGED_MODEL, True),
    ],
    ids=[
        "refused",
        "server error",
        "not listed",
        "null",
        "text",
        "fraction",
        "zero",
        "negative",
        "boolean",
    ],
)
def test_connect_warns_when_managed_models_gives_no_context_window(
    cli: Cli, arena: Arena, status: int, listed: str, tokens: object
) -> None:
    arena.managed_models_status = status
    arena.managed_models = [managed_model(listed, tokens)]

    result = connect_write(cli, "pi")

    assert no_window_warning("pi") in result.stderr.splitlines()


@pytest.mark.parametrize("length", [None, "32768", 32768.5, 0, -32768, True])
def test_connect_warns_when_the_agents_context_window_is_not_a_whole_number_above_zero(
    cli: Cli, arena: Arena, length: object
) -> None:
    arena.models_body = agent_models(length)

    result = connect_write(cli, "pi")

    assert no_window_warning("pi") in result.stderr.splitlines()


def test_connect_with_no_key_warns_when_it_sets_no_context_window(cli: Cli) -> None:
    result = cli("connect", "claude-code", "--shell", "sh")

    assert result.exit_code == 0, result.output
    assert no_window_warning("claude-code") in result.stderr.splitlines()


@pytest.mark.parametrize(
    ("tokens", "length"),
    [(262144, None), (None, 32768)],
    ids=["from managed-models", "from the agent"],
)
def test_connect_does_not_warn_when_it_sets_a_context_window(
    cli: Cli, arena: Arena, tokens: int | None, length: int | None
) -> None:
    arena.managed_models = [managed_model(MANAGED_MODEL, tokens)]
    arena.models_body = agent_models(length)

    result = connect_write(cli, "pi")

    assert NO_WINDOW not in result.output


@pytest.mark.parametrize("serving_mode", ["dedicated", "byoc"])
def test_connect_does_not_warn_of_a_context_window_off_a_managed_model(
    cli: Cli, arena: Arena, serving_mode: str
) -> None:
    arena.serving_mode = serving_mode

    result = connect_write(cli, "pi")

    assert NO_WINDOW not in result.output


# arena agent connect: promise 6, the key stays in the env file


@pytest.mark.parametrize("harness", HARNESSES)
def test_connect_write_puts_the_key_in_the_env_file_only(
    cli: Cli, arena_home: Path, harness: str
) -> None:
    connect_write(cli, harness)

    files = files_under(harness_dir(arena_home, harness))
    holding = sorted(p.name for p, raw in files.items() if AGENT_KEY.encode() in raw)
    assert holding == ["env.sh"]


@pytest.mark.parametrize("harness", HARNESSES)
def test_connect_prints_the_key_only_in_env_lines(cli: Cli, harness: str) -> None:
    result = cli("connect", harness, "--key", AGENT_KEY, "--shell", "sh")

    assert result.exit_code == 0, result.output
    holding = [line for line in result.output.splitlines() if AGENT_KEY in line]
    assert holding
    assert all(line.startswith("export ") for line in holding), holding


# arena agent connect: promise 7, where --write writes


@POSIX_ONLY
def test_connect_write_makes_the_directory_0700_and_its_files_0600(
    cli: Cli, arena_home: Path
) -> None:
    connect_write(cli, "pi")

    folder = harness_dir(arena_home, "pi")
    assert stat.S_IMODE(folder.stat().st_mode) == 0o700
    modes = {p.name: stat.S_IMODE(p.stat().st_mode) for p in folder.iterdir()}
    assert modes == dict.fromkeys(("env.sh", "models.json", "settings.json"), 0o600)


def test_connect_write_changes_nothing_outside_the_harness_directory(
    cli: Cli, arena_home: Path
) -> None:
    connect_write(cli, "pi")
    other = harness_dir(arena_home, "codex")
    other.mkdir(parents=True)
    (other / "config.toml").write_text("kept\n")
    (arena_home / ".arena" / "notes.txt").write_text("kept\n")
    folder = harness_dir(arena_home, "opencode")
    before = {
        p: raw for p, raw in files_under(arena_home).items() if folder not in p.parents
    }

    connect_write(cli, "opencode")

    after = {
        p: raw for p, raw in files_under(arena_home).items() if folder not in p.parents
    }
    assert after == before
    assert (folder / "env.sh").exists()


def test_connect_write_again_replaces_the_harness_files(
    cli: Cli, arena_home: Path
) -> None:
    connect_write(cli, "opencode")
    second = "arena_agt_secondkeysecret0003"

    result = cli("connect", "opencode", "--key", second, "--write", "--shell", "sh")

    assert result.exit_code == 0, result.output
    files = files_under(harness_dir(arena_home, "opencode"))
    assert not any(AGENT_KEY.encode() in raw for raw in files.values())
    env = sh_env(files[harness_dir(arena_home, "opencode") / "env.sh"].decode())
    assert env["ARENA_AGENT_KEY"] == second


# arena agent connect: promise 8, the env file's shell


def test_connect_shell_powershell_writes_env_ps1_with_env_assignments(
    cli: Cli, arena: Arena, arena_home: Path
) -> None:
    result = cli(
        "connect", "pi", "--key", AGENT_KEY, "--write", "--shell", "powershell"
    )

    assert result.exit_code == 0, result.output
    folder = harness_dir(arena_home, "pi")
    assert not (folder / "env.sh").exists()
    env = ps_env((folder / "env.ps1").read_text())
    assert env.keys() == {"PI_CODING_AGENT_DIR", "ARENA_AGENT_KEY"}
    assert env["ARENA_AGENT_KEY"] == AGENT_KEY


def test_connect_shell_sh_writes_env_sh_with_exports(
    cli: Cli, arena_home: Path
) -> None:
    connect_write(cli, "pi")

    folder = harness_dir(arena_home, "pi")
    assert not (folder / "env.ps1").exists()
    assert sh_env((folder / "env.sh").read_text())["ARENA_AGENT_KEY"] == AGENT_KEY


@POSIX_ONLY
def test_sourcing_env_sh_keeps_a_hostile_key_inside_its_value(
    cli: Cli, arena_home: Path, tmp_path: Path
) -> None:
    hostile = "arena_agt_a'b\"c$(touch subshell)`touch backtick`;touch semicolon\\"
    result = cli("connect", "pi", "--key", hostile, "--write", "--shell", "sh")
    assert result.exit_code == 0, result.output
    work = tmp_path / "work"
    work.mkdir()

    sourced = subprocess.run(
        [
            "/bin/sh",
            "-c",
            '. "$1" && printf %s "$ARENA_AGENT_KEY"',
            "sh",
            str(harness_dir(arena_home, "pi") / "env.sh"),
        ],
        cwd=work,
        capture_output=True,
        text=True,
        check=True,
        env={"PATH": "/usr/bin:/bin"},
    )

    assert sourced.stdout == hostile
    assert list(work.iterdir()) == []


def test_env_ps1_keeps_a_hostile_key_inside_one_quoted_value(
    cli: Cli, arena_home: Path
) -> None:
    hostile = "arena_agt_a'b\"c$(Remove-Item x)`n;'; Write-Host owned"
    result = cli("connect", "pi", "--key", hostile, "--write", "--shell", "powershell")

    assert result.exit_code == 0, result.output
    env = ps_env((harness_dir(arena_home, "pi") / "env.ps1").read_text())
    assert env["ARENA_AGENT_KEY"] == hostile


# arena agent connect: promise 9 and its failure-spec rows


def test_connect_with_a_refused_key_exits_1_says_why_and_writes_nothing(
    cli: Cli, arena: Arena, arena_home: Path
) -> None:
    arena.models_status = 401
    arena.models_body = {
        "error": {"message": "Invalid API key.", "type": "invalid_api_key"}
    }

    result = cli("connect", "opencode", "--key", AGENT_KEY, "--write")

    assert result.exit_code == 1
    assert (
        "Agent key rejected: the key is revoked, expired, or does not belong to this agent."
        in " ".join(result.output.split())
    )
    assert "--new-key" in result.output
    assert not harnesses_root(arena_home).exists()


def test_connect_checks_the_key_against_the_agents_models_route(
    cli: Cli, arena: Arena
) -> None:
    result = cli("connect", "opencode", "--key", AGENT_KEY)

    assert result.exit_code == 0, result.output
    [(headers, _)] = arena.sent("GET", "/agent/v1/models")
    assert headers["Authorization"] == f"Bearer {AGENT_KEY}"


def test_connect_with_another_agents_key_exits_1_and_writes_nothing(
    cli: Cli, arena: Arena, arena_home: Path
) -> None:
    arena.models_status = 403
    arena.models_body = {
        "error": {"message": "Not this agent's key.", "type": "forbidden"}
    }

    result = cli("connect", "opencode", "--key", AGENT_KEY, "--write")

    assert result.exit_code == 1
    assert "another agent" in result.output
    assert AGENT_KEY not in result.output
    assert not harnesses_root(arena_home).exists()


@pytest.mark.parametrize("status", [409, 503])
def test_connect_to_an_agent_not_serving_exits_1_with_the_routes_message(
    cli: Cli, arena: Arena, arena_home: Path, status: int
) -> None:
    arena.models_status = status
    arena.models_body = {
        "error": {"message": "The agent is not serving.", "type": "not_serving"}
    }

    result = cli("connect", "opencode", "--key", AGENT_KEY, "--write")

    assert result.exit_code == 1
    assert "The agent is not serving." in result.output
    assert AGENT_KEY not in result.output
    assert not harnesses_root(arena_home).exists()


def test_connect_to_an_unknown_harness_fails_listing_the_harnesses(
    cli: Cli, arena: Arena, arena_home: Path
) -> None:
    result = cli("connect", "aider", "--key", AGENT_KEY, "--write")

    assert result.exit_code == 2
    for name in HARNESSES:
        assert name in result.output
    assert arena.sent("GET", "/agent/v1/models") == []
    assert not harnesses_root(arena_home).exists()


def test_connect_refuses_a_key_that_is_not_an_agent_key_before_any_call(
    cli: Cli, arena: Arena, arena_home: Path
) -> None:
    accepted = cli("connect", "opencode", "--key", AGENT_KEY)
    assert accepted.exit_code == 0, accepted.output
    arena.requests.clear()

    result = cli("connect", "opencode", "--key", CLI_KEY, "--write")

    assert result.exit_code == 2
    assert arena.sent("GET", "/agent/v1/models") == []
    assert not harnesses_root(arena_home).exists()


def test_connect_to_an_unreachable_agent_exits_1_naming_its_url(
    cli: Cli, arena: Arena, arena_home: Path
) -> None:
    closed = socket.socket()
    closed.bind(("127.0.0.1", 0))
    arena.agent_url = f"http://127.0.0.1:{closed.getsockname()[1]}"
    closed.close()

    result = cli("connect", "opencode", "--key", AGENT_KEY, "--write")

    assert result.exit_code == 1
    assert f"Could not reach the agent at {arena.agent_url}" in " ".join(
        result.output.split()
    )
    assert not harnesses_root(arena_home).exists()


# arena agent connect: key sources


def test_connect_takes_the_key_from_arena_agent_key(cli: Cli, arena_home: Path) -> None:
    result = cli(
        "connect", "pi", "--write", "--shell", "sh", env={"ARENA_AGENT_KEY": AGENT_KEY}
    )

    assert result.exit_code == 0, result.output
    env = sh_env((harness_dir(arena_home, "pi") / "env.sh").read_text())
    assert env["ARENA_AGENT_KEY"] == AGENT_KEY


def test_connect_with_no_key_prints_the_variable_to_set(cli: Cli) -> None:
    result = cli("connect", "pi", "--shell", "sh")

    assert result.exit_code == 0, result.output
    assert "$ARENA_AGENT_KEY" in result.stdout


def test_connect_with_no_key_makes_no_models_call(cli: Cli, arena: Arena) -> None:
    result = cli("connect", "pi", "--shell", "sh")

    assert result.exit_code == 0, result.output
    assert arena.sent("GET", "/agent/v1/models") == []


def test_connect_with_no_key_says_the_key_is_unchecked(cli: Cli) -> None:
    checked = cli("connect", "pi", "--key", AGENT_KEY, "--shell", "sh")

    result = cli("connect", "pi", "--shell", "sh")

    assert result.exit_code == 0, result.output
    assert "key validation was skipped" in " ".join(result.output.split())
    assert "key validation was skipped" not in " ".join(checked.output.split())


# arena agent connect: promise 10, a harness that isn't installed


@pytest.mark.parametrize("harness", HARNESSES)
def test_connect_prints_everything_and_names_the_install_command_when_the_harness_is_not_installed(
    cli: Cli, bin_dir: Path, harness: str
) -> None:
    installed = cli("connect", harness, "--key", AGENT_KEY, "--shell", "sh")
    for script in bin_dir.glob(f"{COMMANDS[harness]}*"):
        script.unlink()

    missing = cli("connect", harness, "--key", AGENT_KEY, "--shell", "sh")

    assert missing.exit_code == 0, missing.output
    assert set(installed.stdout.splitlines()) <= set(missing.stdout.splitlines())
    warning = extra_lines(missing, installed)
    assert any(INSTALL[harness] in line for line in warning), warning


def test_connect_write_still_writes_when_the_harness_is_not_installed(
    cli: Cli, arena_home: Path, bin_dir: Path
) -> None:
    installed = connect_write(cli, "pi")
    for script in bin_dir.glob("pi*"):
        script.unlink()

    missing = connect_write(cli, "pi")

    assert (harness_dir(arena_home, "pi") / "models.json").exists()
    warning = extra_lines(missing, installed)
    assert any(INSTALL["pi"] in line for line in warning), warning


# arena agent connect: promise 11, fit warnings


@pytest.mark.parametrize("harness", HARNESSES)
def test_connect_gives_no_fit_warning_on_managed_serving(
    cli: Cli, arena: Arena, harness: str
) -> None:
    # A known window, so a managed model gets no warning that it has none.
    arena.models_body = agent_models(262144)
    arena.serving_mode = "dedicated"
    hosted_gpu = cli("connect", harness, "--key", AGENT_KEY, "--shell", "sh")
    arena.serving_mode = "managed"

    managed = cli("connect", harness, "--key", AGENT_KEY, "--shell", "sh")

    assert managed.exit_code == 0, managed.output
    assert not extra_lines(managed, hosted_gpu)


@pytest.mark.parametrize("harness", HARNESSES)
def test_connect_warns_for_every_harness_on_the_customers_own_cluster(
    cli: Cli, arena: Arena, harness: str
) -> None:
    arena.serving_mode = "dedicated"
    hosted_gpu = cli("connect", harness, "--key", AGENT_KEY, "--shell", "sh")
    arena.serving_mode = "byoc"

    own_cluster = cli("connect", harness, "--key", AGENT_KEY, "--shell", "sh")

    assert own_cluster.exit_code == 0, own_cluster.output
    assert extra_lines(own_cluster, hosted_gpu)


# arena agent connect: promise 24, tools whose home is replaced


@pytest.mark.parametrize("harness", sorted(HOME_VARIABLES))
def test_connect_says_the_home_variable_hides_the_users_own_settings(
    cli: Cli, harness: str
) -> None:
    result = cli("connect", harness, "--key", AGENT_KEY, "--shell", "sh")

    assert result.exit_code == 0, result.output
    said = [
        line
        for line in result.output.splitlines()
        if HOME_VARIABLES[harness] in line and not line.startswith("export ")
    ]
    assert any("settings" in line for line in said), said


# arena agent connect: promise 25, the line to source


def source_lines(result: Result, verb: str) -> list[str]:
    return [line for line in result.output.splitlines() if line.startswith(f"{verb} ")]


def spellings(path: Path, home: Path) -> set[str]:
    """The env file's path, absolute or from ``~``."""
    return {str(path), f"~/{path.relative_to(home).as_posix()}"}


def test_connect_write_sh_prints_one_source_line(cli: Cli, arena_home: Path) -> None:
    result = connect_write(cli, "opencode")

    env_file = harness_dir(arena_home, "opencode") / "env.sh"
    [line] = source_lines(result, "source")
    assert line.removeprefix("source ") in spellings(env_file, arena_home)
    assert source_lines(result, ".") == []


def test_connect_write_powershell_prints_one_dot_source_line(
    cli: Cli, arena_home: Path
) -> None:
    result = cli(
        "connect", "opencode", "--key", AGENT_KEY, "--write", "--shell", "powershell"
    )

    assert result.exit_code == 0, result.output
    env_file = harness_dir(arena_home, "opencode") / "env.ps1"
    [line] = source_lines(result, ".")
    assert line.removeprefix(". ") in spellings(env_file, arena_home)
    assert source_lines(result, "source") == []


# arena agent connect: promise 12, --new-key


def test_connect_new_key_makes_one_key_labelled_harness_hostname_and_uses_it(
    cli: Cli, arena: Arena, arena_home: Path
) -> None:
    result = cli("connect", "opencode", "--new-key", "--write", "--shell", "sh")

    assert result.exit_code == 0, result.output
    [(_, body)] = arena.sent("POST", f"/api/agents/{AGENT}/keys")
    assert body["label"] == f"opencode {socket.gethostname()}"
    env = sh_env((harness_dir(arena_home, "opencode") / "env.sh").read_text())
    assert env["ARENA_AGENT_KEY"] == MINTED
    [(headers, _)] = arena.sent("GET", "/agent/v1/models")
    assert headers["Authorization"] == f"Bearer {MINTED}"


def test_connect_new_key_with_key_is_a_usage_error(
    cli: Cli, arena: Arena, keycloak: Keycloak
) -> None:
    accepted = cli("connect", "opencode", "--key", AGENT_KEY)
    assert accepted.exit_code == 0, accepted.output

    result = cli("connect", "opencode", "--new-key", "--key", AGENT_KEY)

    assert result.exit_code == 2
    assert "--new-key" in result.output
    assert keycloak.devices == 0
    assert arena.sent("POST", f"/api/agents/{AGENT}/keys") == []


@pytest.mark.slow  # --timeout takes whole seconds, so the shortest wait is 1 s.
def test_connect_new_key_not_approved_within_timeout_exits_1_and_writes_nothing(
    cli: Cli, arena: Arena, arena_home: Path, keycloak: Keycloak
) -> None:
    keycloak.outcome = "pending"
    keycloak.interval = 1

    result = cli("connect", "opencode", "--new-key", "--write", "--timeout", "1")

    assert result.exit_code == 1
    assert "The sign-in was not approved within 1s." in result.output
    assert arena.sent("POST", f"/api/agents/{AGENT}/keys") == []
    assert not harnesses_root(arena_home).exists()


def test_connect_new_key_writes_nothing_when_the_sign_in_fails(
    cli: Cli, arena_home: Path, keycloak: Keycloak
) -> None:
    keycloak.outcome = "expired"

    result = cli("connect", "opencode", "--new-key", "--write")

    assert result.exit_code == 1
    assert "The sign-in expired before it was approved." in result.output
    assert not harnesses_root(arena_home).exists()


@pytest.fixture
def read_only_harnesses(arena_home: Path) -> Iterator[Path]:
    root = harnesses_root(arena_home)
    root.mkdir(parents=True)
    root.chmod(0o500)
    yield root
    root.chmod(0o700)


@POSIX_ONLY
def test_connect_new_key_into_an_unwritable_home_exits_1_naming_it_and_keeps_the_key(
    cli: Cli, read_only_harnesses: Path
) -> None:
    if os.geteuid() == 0:
        pytest.skip("root writes through any mode")

    result = cli("connect", "opencode", "--new-key", "--write", "--shell", "sh")

    assert result.exit_code == 1
    assert str(read_only_harnesses) in " ".join(result.output.split())
    assert MINTED in result.output


# Section 5: endpoint and chat


def test_endpoint_prints_the_snippet_with_the_url_on_one_line(
    cli: Cli, arena: Arena
) -> None:
    arena.agent_url = f"{arena.url}/{'long-agent-host-' * 6}"

    result = cli("endpoint")

    assert result.exit_code == 0, result.output
    snippet = f'client = OpenAI(base_url="{arena.agent_url}/v1", api_key="<agent key>")'
    assert snippet in result.stdout.splitlines()


def test_chat_key_help_points_to_keys_create() -> None:
    result = CliRunner().invoke(main, ["agent", "chat", "--help"])

    assert result.exit_code == 0, result.output
    assert "arena agent keys create" in " ".join(result.output.split())
