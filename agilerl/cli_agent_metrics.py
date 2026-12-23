# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""How ``arena agent metrics`` prints an agent's metrics: time to first token is its latency, as in the web app."""

from __future__ import annotations

from typing import Any

import click

from agilerl.cli_agent_views import BUCKET_COLUMNS, metrics_lines
from agilerl.output import emit_lines, emit_rows, json_output_enabled


def emit_metrics(view: dict[str, Any]) -> None:
    """Print the metrics route's reply: under ``--json`` as it came, otherwise the window's totals and spend, then each bucket with a request.

    :param view: An ``AgentMetricsView``.
    """
    emit_lines(view, lambda: metrics_lines(view))
    busy = [bucket for bucket in view["buckets"] if bucket["requests"]]
    if busy and not json_output_enabled():
        click.echo()
        emit_rows(busy, busy, BUCKET_COLUMNS)
