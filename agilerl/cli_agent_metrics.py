# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""How ``arena agent metrics`` prints an agent's metrics: time to first token is its latency, as in the web app."""

from __future__ import annotations

from typing import Any

from agilerl.output import emit_result, json_output_enabled

# A bucket's or the window's figures, in the order the tables show them.
BUCKET_FIELDS = (
    "requests",
    "errors",
    "p50TtftMs",
    "p95TtftMs",
    "inputTokens",
    "outputTokens",
    "responseTokens",
)
TTFT_FIELDS = ("p50TtftMs", "p95TtftMs")


def bucket_shown(bucket: dict[str, Any]) -> dict[str, Any]:
    """``bucket``'s figures as the tables show them, with a dash for a time to first token nothing measured.

    :param bucket: A ``MetricsBucketView``.
    :return: Its ``BUCKET_FIELDS``.
    """
    return {
        field: "—" if field in TTFT_FIELDS and bucket[field] is None else bucket[field]
        for field in BUCKET_FIELDS
    }


def emit_metrics(view: dict[str, Any]) -> None:
    """Print the metrics route's reply: under ``--json`` as it came, otherwise the window's totals and spend, then each bucket.

    :param view: An ``AgentMetricsView``.
    """
    if json_output_enabled():
        emit_result(view)
        return
    emit_result(
        {
            "from": view["from"],
            "to": view["to"],
            **bucket_shown(view["totals"]),
            "spendTodayUsd": view["spend"]["todayUsd"],
            "spendThisMonthUsd": view["spend"]["thisMonthUsd"],
            "deployments": view["deployments"],
        }
    )
    emit_result(
        [
            {"start": bucket["start"], **bucket_shown(bucket)}
            for bucket in view["buckets"]
        ],
        columns=["start", *BUCKET_FIELDS],
    )
