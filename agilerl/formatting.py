# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""How the CLI writes values for people: money, times, sizes and yes/no."""

from __future__ import annotations

from datetime import date, datetime, timezone
from decimal import Decimal

CENT = 0.01


def money(amount: float) -> str:
    """Dollars and cents: ``$1,234.50``, or ``<$0.01`` for less than a cent.

    :param amount: US dollars.
    :return: Its text.
    """
    if 0 < amount < CENT:
        return "<$0.01"
    return f"{'-' if amount < 0 else ''}${abs(amount):,.2f}"


def hourly(price: float | None) -> str:
    """A price per hour under a ``$/h`` heading.

    :param price: US dollars per hour, or ``None`` when Arena charges none by class.
    :return: ``3.60``, or empty.
    """
    return "" if price is None else f"{price:,.2f}"


def per_mtok(price: str | None) -> str:
    """A price per million tokens under a ``$/M`` heading: at least two decimals, every digit kept.

    :param price: US dollars as Arena sends them, or ``None`` when the model has none.
    :return: ``0.60`` or ``0.075``, or empty.
    """
    if price is None:
        return ""
    amount = Decimal(price).normalize()
    decimals = max(2, len(f"{amount:f}".partition(".")[2]))
    return f"{amount:,.{decimals}f}"


def parse_time(time: str) -> datetime:
    """An RFC 3339 time as a ``datetime``.

    :param time: The time.
    :return: The same time, with its offset.
    """
    # Python 3.10's fromisoformat doesn't read a trailing Z.
    return datetime.fromisoformat(time.replace("Z", "+00:00"))


def moment(time: str | None) -> str:
    """A time to the minute, in UTC.

    :param time: An RFC 3339 time.
    :return: ``2026-12-22 09:25``, or empty.
    """
    if time is None:
        return ""
    return parse_time(time).astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M")


def one_decimal(number: float) -> str:
    """*number* with one decimal, or none when it is zero.

    :param number: The number.
    :return: ``4.5`` or ``8``.
    """
    return f"{number:.1f}".removesuffix(".0")


def context_length(tokens: int | None) -> str:
    """A context length, such as ``262K`` or ``1M``.

    :param tokens: The tokens, or ``None`` when unknown.
    :return: Its text, or empty.
    """
    if tokens is None:
        return ""
    if tokens >= 1_000_000:
        return f"{one_decimal(tokens / 1_000_000)}M"
    return f"{tokens / 1_000:.0f}K"


def model_size(parameters: dict | None) -> str:
    """A model's size in billions of parameters, such as ``4.5B`` or ``27B``.

    :param parameters: Arena's ``ModelParameters``, or ``None`` when unknown.
    :return: Its text, or empty.
    """
    if parameters is None:
        return ""
    billions = parameters["total"] / 1_000_000_000
    return f"{billions:.0f}B" if billions >= 10 else f"{one_decimal(billions)}B"


def yes(value: bool | None) -> str:
    """``yes``, or empty.

    :param value: The value.
    :return: Its text.
    """
    return "yes" if value else ""


def day_range(first: date, last: date) -> str:
    """The days from *first* to *last*, both included.

    :param first: The first day.
    :param last: The last day.
    :return: ``22 Dec 2026``, ``1-22 Dec 2026`` or ``28 Nov 2026 - 3 Dec 2026``.
    """
    end = f"{last.day} {last:%b %Y}"
    if first == last:
        return end
    if (first.year, first.month) == (last.year, last.month):
        return f"{first.day}-{end}"
    return f"{first.day} {first:%b %Y} - {end}"
