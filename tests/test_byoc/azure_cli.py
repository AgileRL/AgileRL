# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""A subscription as seen through Azure CLI commands."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

SUB = "a1111111-1111-4111-8111-11111111111a"
TENANT = "b2222222-2222-4222-8222-22222222222b"
SCOPE = f"/subscriptions/{SUB}"
ROLE = f"arena-byoc-provision-{SUB}"
ROLE_ID = "33333333-3333-4333-8333-333333333333"
NAMESPACES = (
    "Microsoft.ContainerService",
    "Microsoft.Network",
    "Microsoft.Compute",
    "Microsoft.Storage",
    "Microsoft.ManagedIdentity",
    "Microsoft.Authorization",
)
ACCOUNT = {
    "id": SUB,
    "tenantId": TENANT,
    "state": "Enabled",
    "user": {"name": "installer@example.org", "type": "user"},
}
PRIVATE = "private-reply-123"


def option(args: list[str], flag: str) -> str | None:
    for index, arg in enumerate(args):
        if arg == flag:
            return args[index + 1]
        if arg.startswith(flag + "="):
            return arg.split("=", 1)[1]
    return None


def role_document(args: list[str], stdin: str) -> dict[str, Any]:
    value = option(args, "--role-definition")
    assert value
    if value in ("@-", "-", "/dev/stdin", "@/dev/stdin"):
        value = stdin
    elif not value.lstrip().startswith("{"):
        value = Path(value.removeprefix("@")).read_text()
    return {key.lower(): data for key, data in json.loads(value).items()}


class Subscription:
    """Registration completes on the second read or a successful blocking wait."""

    def __init__(self, programs: Path) -> None:
        self.programs = programs
        self.active = dict(ACCOUNT)
        self.selected = dict(ACCOUNT)
        self.states = dict.fromkeys(NAMESPACES, "Registered")
        self.pending: set[str] = set()
        self.stalled = False
        self.role: dict[str, Any] | None = None
        self.calls: list[tuple[str, str | None]] = []
        self.writes: list[tuple[str, Any]] = []
        self.fault: tuple[str, str] | None = None
        self.killed = False

    def answer(
        self, argv: list[str], stdin: str, timeout: float | None
    ) -> tuple[int, str, str]:
        assert Path(argv[0]).name == "az", argv
        args = argv[1:]
        operation = " ".join(args[:3] if args[0] == "role" else args[:2])
        sub = option(args, "--subscription")
        self.calls.append((operation, sub))
        if operation != "account show" or sub is not None:
            assert sub == SUB, argv
        wait = "--wait" in args or operation == "provider wait"
        assert timeout is not None
        assert 0 < timeout <= (600 if wait else 60)
        if self.fault and operation.startswith(self.fault[0]):
            failure = self.fault[1]
            if failure == "interrupt":
                raise KeyboardInterrupt
            if failure == "timeout":
                raise subprocess.TimeoutExpired(argv, timeout, stderr=PRIVATE)
            if failure == "denied":
                return 1, "", "Denied " + PRIVATE
            if failure == "malformed":
                return 0, "{" + PRIVATE, ""
            if failure == "empty":
                return 0, "{}", ""
        reply = self.dispatch(operation, args, stdin)
        if self.fault == (operation, "lost"):
            raise subprocess.TimeoutExpired(argv, timeout, stderr=PRIVATE)
        if self.fault == (operation, "whitespace"):
            return 0, " \n", ""
        return 0, json.dumps(reply) if reply is not None else "", ""

    def dispatch(self, operation: str, args: list[str], stdin: str) -> object:
        if operation == "account show":
            return self.selected if option(args, "--subscription") else self.active
        if operation.startswith("provider "):
            return self.provider(operation, args)
        if operation == "role definition list":
            assert all(self.states[ns] == "Registered" for ns in NAMESPACES)
            assert option(args, "--name") == ROLE
            return [self.role] if self.role else []
        if operation in ("role definition create", "role definition update"):
            assert all(self.states[ns] == "Registered" for ns in NAMESPACES)
            document = role_document(args, stdin)
            self.writes.append((operation, document))
            self.role = {
                "name": ROLE_ID,
                "roleName": document.get("rolename", document.get("name")),
                "id": f"{SCOPE}/providers/Microsoft.Authorization/roleDefinitions/{ROLE_ID}",
                "roleType": "CustomRole",
                "description": document["description"],
                "assignableScopes": document["assignablescopes"],
                "permissions": document.get(
                    "permissions",
                    [
                        {
                            key: document.get(key.lower(), [])
                            for key in (
                                "actions",
                                "notActions",
                                "dataActions",
                                "notDataActions",
                            )
                        }
                    ],
                ),
            }
            return self.role
        raise AssertionError(args)

    def provider(self, operation: str, args: list[str]) -> object:
        if operation == "provider list":
            return [self.status(ns) for ns in self.states]
        ns = option(args, "--namespace") or option(args, "-n")
        assert ns in self.states
        if operation == "provider register":
            self.writes.append((operation, ns))
            self.states[ns] = "Registered" if "--wait" in args else "Registering"
            return None
        if operation == "provider wait" and self.stalled:
            raise subprocess.TimeoutExpired(args, 600)
        if operation == "provider wait":
            self.states[ns] = "Registered"
            return None
        assert operation == "provider show"
        return self.status(ns)

    def status(self, ns: str) -> dict[str, str]:
        if self.states[ns] == "Registering":
            assert len(self.calls) < 5000, "unbounded provider polling"
            if ns in self.pending and not self.stalled:
                self.states[ns] = "Registered"
            self.pending.add(ns)
        return {"namespace": ns, "registrationState": self.states[ns]}
