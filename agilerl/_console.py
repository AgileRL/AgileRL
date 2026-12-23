# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""Rich consoles and logging setup for the CLI.

Loaded lazily from ``agilerl.__init__``, so ``import agilerl`` does not pull
in rich or install a log handler as a side effect.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from rich.console import Console, ConsoleRenderable
from rich.logging import RichHandler
from rich.text import Text

if TYPE_CHECKING:
    from rich.traceback import Traceback

# Never wrapped here: a terminal wraps by itself, and a piped message stays one line.
console = Console(soft_wrap=True)
error_console = Console(stderr=True, soft_wrap=True)


class LineHandler(RichHandler):
    """A log handler whose records don't wrap: the grid ``RichHandler`` draws always does."""

    def render(
        self,
        record: logging.LogRecord,
        traceback: Traceback | None,
        message_renderable: ConsoleRenderable,
    ) -> ConsoleRenderable:
        """Draw a record as its level, then its message.

        :param record: The log record.
        :param traceback: Always ``None``: Rich's tracebacks are off.
        :param message_renderable: Its message, a ``Text``.
        :return: The text to print.
        """
        return Text.assemble(self.get_level_text(record), " ", message_renderable)


_logger = logging.getLogger("agilerl")
if not _logger.handlers:
    _logger.setLevel(logging.INFO)
    # Log messages carry server text, so markup is opt-in per record with
    # ``extra={"markup": True}``.
    _logger.addHandler(LineHandler(markup=False, console=error_console))
    _logger.propagate = False

logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
