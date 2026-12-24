# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0
"""Links from the CLI to the web app."""

from agilerl.client import ArenaClient
from agilerl.output import json_output_enabled, print_text


def open_url(client: ArenaClient, *what: str) -> str:
    """The web app address that opens *what*; the app forwards it to the page.

    The words here and in the app's ``openHref.ts`` are permanent: installed CLIs keep printing them.

    :param client: The client, whose server the link goes to.
    :param what: An agent's id, then a kind and its id, if any; or ``compute``.
    :return: The address.
    """
    return "/".join([client.base_url, "open", *what])


def print_open(client: ArenaClient, *what: str) -> None:
    """Print the line that links to *what*; nothing under ``--json``.

    :param client: The client, whose server the link goes to.
    :param what: As :func:`open_url` takes it.
    """
    if not json_output_enabled():
        print_text(f"Open: {open_url(client, *what)}")
