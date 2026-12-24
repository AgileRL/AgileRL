# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""Errors the Arena client raises, one class per thing a caller can do about it."""

from __future__ import annotations

import json
import re
from typing import Any, ClassVar

# Keys an Arena error body may carry its message under, most specific first.
MESSAGE_KEYS = ("description", "message", "detail", "error")


def field_error_line(error: dict[str, str]) -> str:
    """One of Arena's field errors as ``path: message``, or the message when it names no field.

    :param error: A ``{"path", "message"}`` item of Arena's ``errors``.
    :return: Its line.
    """
    line = f"{error['path']}: {error['message']}" if error["path"] else error["message"]
    return without_reduced(line)


def without_reduced(text: str) -> str:
    """Strip the internal ``reduced.`` prefix from manifest field paths in *text*.

    :param text: Error text from Arena.
    :return: Text with unquoted ``reduced.`` field prefixes removed.
    """
    # Preserve user names inside quotes (e.g. "my reduced.v2"); ignore apostrophes in words.
    quoted = r"""("[^"]*"|`[^`]*`|(?<!\w)'[^']*'(?!\w))"""
    quoted_or_reduced = quoted + r"|(?<![^\s(,;:])reduced\.(?=\w)"
    return re.sub(quoted_or_reduced, lambda found: found[1] or "", text)


def field_errors(body: dict[str, Any] | None) -> list[dict[str, str]]:
    """The field errors in an error body, leaving out what only a gateway's body holds.

    :param body: The body, when there is one.
    :return: Its ``{"path", "message"}`` items.
    """
    errors = body.get("errors") if body else None
    if not isinstance(errors, list):
        return []
    return [
        error
        for error in errors
        if isinstance(error, dict)
        and isinstance(error.get("path"), str)
        and isinstance(error.get("message"), str)
    ]


class ArenaError(Exception):
    """Base class for every Arena client error."""

    _cli_mode: ClassVar[bool] = False

    @classmethod
    def enable_cli_mode(cls) -> None:
        """Word hints for the command line rather than for Python callers."""
        cls._cli_mode = True


class HintedError(ArenaError):
    """An error with a message and a hint, worded for Python or for the CLI."""

    def __init__(self, message: str, *, sdk_hint: str = "", cli_hint: str = "") -> None:
        """Build the error.

        :param message: What went wrong.
        :param sdk_hint: What a Python caller should do.
        :param cli_hint: What a CLI user should do.
        """
        self.message = message
        self.sdk_hint = sdk_hint
        self.cli_hint = cli_hint
        super().__init__(str(self))

    def __str__(self) -> str:
        hint = self.cli_hint if self._cli_mode and self.cli_hint else self.sdk_hint
        return f"{self.message} {hint}" if hint else self.message


class ArenaConfigError(HintedError):
    """Required local configuration, such as the current agent, is missing."""


class ArenaAuthError(HintedError):
    """Signing in failed, or there are no credentials."""


class ArenaTimeoutError(ArenaAuthError):
    """The browser sign-in was not approved in time."""


class ArenaAPIError(ArenaError):
    """Arena returned an error, or could not be reached (status 0)."""

    # Shown before Arena's message; ``None`` shows the message alone.
    _label: ClassVar[str | None] = "API error"

    def __init__(
        self,
        detail: str,
        status_code: int = 0,
        body: dict[str, Any] | None = None,
    ) -> None:
        """Build the error.

        :param detail: Arena's message.
        :param status_code: HTTP status, 0 when Arena could not be reached.
        :param body: Arena's JSON error body, when it sent one.
        """
        self.detail = detail
        self.status_code = status_code
        self.body = body
        self.errors = field_errors(body)
        said = without_reduced(detail)
        others = [
            line for error in self.errors if (line := field_error_line(error)) != said
        ]
        if self._label is not None:
            prefix = f"{self._label} ({status_code})" if status_code else self._label
            said = f"{prefix}: {said}"
        super().__init__("\n".join([said, *(f"  {line}" for line in others)]))


class ArenaValidationError(ArenaAPIError):
    """Arena refused the request's content (400, 409 or 422)."""

    _label = "Invalid request"


class ArenaConflictError(ArenaValidationError):
    """The request clashes with what Arena holds now (409), such as a busy allocation.

    Arena's message says what clashes, so it is shown alone.
    """

    _label = None


class ArenaResumeNotConfirmedError(ArenaConflictError):
    """Resuming deletes later checkpoints, and the request didn't confirm them."""

    def __init__(self, detail: str, status_code: int, body: dict[str, Any]) -> None:
        """Build the error from Arena's ``resume_not_confirmed`` body.

        :param detail: Arena's message.
        :param status_code: HTTP status.
        :param body: Arena's JSON error body.
        """
        super().__init__(detail, status_code=status_code, body=body)
        self.from_checkpoint = body.get("fromCheckpoint")
        self.deleted_checkpoints = body.get("deletedCheckpoints", [])
        self.deleted_steps = body.get("deletedSteps", [])
        self.estimate_usd = body.get("estimateUsd")


class ArenaCheckpointsInUseError(ArenaConflictError):
    """A later checkpoint is a model version, deployed, an eval candidate or exported."""

    def __init__(self, detail: str, status_code: int, body: dict[str, Any]) -> None:
        """Build the error from Arena's ``checkpoints_in_use`` body.

        :param detail: Arena's message.
        :param status_code: HTTP status.
        :param body: Arena's JSON error body.
        """
        super().__init__(detail, status_code=status_code, body=body)
        self.in_use = body.get("inUse", [])


class ArenaNotFoundError(ArenaAPIError):
    """Arena has no such resource, or the caller can't see it."""

    _label = "Not found"


class ArenaPermissionError(ArenaAPIError):
    """The caller's role doesn't allow this."""

    _label = "Not allowed"


class ArenaClientUpgradeRequiredError(ArenaAPIError):
    """Arena refuses this agilerl release as below its minimum (426)."""

    _label = "Upgrade required"


class ArenaRouteMissingError(ArenaAPIError):
    """The Arena server has no route for this request yet."""

    _label = "Not available"


def error_body(raw: str) -> dict[str, Any] | None:
    """Arena's JSON error body, or ``None`` when the body is not one.

    :param raw: Response body.
    :return: The parsed body when it is a JSON object naming a message.
    """
    try:
        body = json.loads(raw)
    except ValueError:
        return None
    # The managed /v1 routes answer as OpenAI does: {"error": {"message", "type"}}.
    if isinstance(body, dict) and isinstance(body.get("error"), dict):
        error = body["error"]
        body = {**body, "description": error.get("message") or error.get("type")}
    if isinstance(body, dict) and any(
        isinstance(body.get(k), str) for k in MESSAGE_KEYS
    ):
        return body
    return None


def error_message(body: dict[str, Any]) -> str:
    """The most specific message in an Arena error body.

    :param body: A body :func:`error_body` accepted.
    :return: Its message.
    """
    return next(body[k] for k in MESSAGE_KEYS if isinstance(body.get(k), str))
