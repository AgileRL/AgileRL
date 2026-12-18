# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""`arena clusters upgrade` stops when there is nothing to do, or when a cluster admin must apply RBAC first."""

from __future__ import annotations

import pytest

from agilerl.byoc.operator import upgrade_step

PENDING = {"upgradeAvailable": True, "needsClusterAdmin": False, "rbacDiff": []}


def test_an_operator_on_its_target_release_is_current() -> None:
    view = {**PENDING, "upgradeAvailable": False, "needsClusterAdmin": True}
    assert upgrade_step(view, rbac_applied=False) == "current"


def test_an_upgrade_that_needs_a_cluster_admin_stops_for_rbac() -> None:
    view = {**PENDING, "needsClusterAdmin": True}
    assert upgrade_step(view, rbac_applied=False) == "rbac"


@pytest.mark.parametrize(
    ("needs_cluster_admin", "rbac_applied"), [(False, False), (True, True)]
)
def test_an_upgrade_goes_ahead_once_rbac_is_not_in_the_way(
    needs_cluster_admin: bool, rbac_applied: bool
) -> None:
    view = {**PENDING, "needsClusterAdmin": needs_cluster_admin}
    assert upgrade_step(view, rbac_applied=rbac_applied) == "upgrade"
