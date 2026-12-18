# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""How the CLI prints eval results and compared versions: time to first token in place of latency, as in the web app."""

from __future__ import annotations

from agilerl.output import emit_result, json_output_enabled

LATENCY_FIELDS = frozenset({"latencyP50Ms", "latencyP95Ms"})
TTFT_FIELDS = frozenset({"ttftP50Ms", "ttftP95Ms"})


def ttft_shown(value: object) -> object:
    """``value`` with every latency left out, and a dash for each time to first token nothing measured.

    :param value: A route's reply, or any part of it.
    :return: The same shape without the latency fields.
    """
    if isinstance(value, list):
        return [ttft_shown(item) for item in value]
    if isinstance(value, dict):
        return {
            key: "—" if key in TTFT_FIELDS and item is None else ttft_shown(item)
            for key, item in value.items()
            if key not in LATENCY_FIELDS
        }
    return value


def emit_eval_view(view: object) -> None:
    """Print a route's reply holding eval results: under ``--json`` as it came, otherwise with time to first token for latency.

    :param view: The reply.
    """
    emit_result(view if json_output_enabled() else ttft_shown(view))
