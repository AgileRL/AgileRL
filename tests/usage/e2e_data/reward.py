# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""The e2e suite's rubric: 1.0 when the reply contains the row's answer."""


def reward_fn(completion: str, answer: str, question: str) -> float:
    """Score one completion.

    :param completion: The model's turn.
    :param answer: The row's answer.
    :param question: The row's question.
    :return: 1.0 when ``answer`` appears in ``completion``, else 0.0.
    """
    return 1.0 if answer.strip() in completion else 0.0
