# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""``arena clusters upgrade`` moves an AWS cluster's Cilium to the pinned
release: Helm restarts no agent, then the agents are replaced one node at a
time and each node is checked, as on create. A run that stopped on a node
goes on from there when run again.
"""

from __future__ import annotations

import json
import subprocess
from collections.abc import Callable
from pathlib import Path

import click
import pytest

from agilerl.byoc.provisioning.providers.aws.cilium import (
    CILIUM_CHART_VERSION,
    upgrade_cilium,
)

from .test_aws_cilium_agents import NEW, OLD, FakeCluster, endpoint


class FakeHelmCluster(FakeCluster):
    """A FakeCluster whose Cilium Helm release is at *chart*.

    Its DaemonSets stay at revision OLD until ``helm upgrade`` runs. ``steps``
    records the questions asked, the Helm upgrade, the operator wait and each
    pod deleted, in order.
    """

    def __init__(
        self,
        pods: dict[str, tuple[str, str]],
        chart: str | None,
        status: str = "deployed",
        after: dict[str, list[dict]] | None = None,
    ) -> None:
        super().__init__(pods, after=after)
        self.chart = chart
        self.status = status
        self.steps: list[str] = []

    def __call__(
        self, argv: list[str], **kwargs: object
    ) -> subprocess.CompletedProcess:
        if argv[:2] == ["helm", "list"] and "--all" in argv:
            # Helm 4's list has no --all.
            return subprocess.CompletedProcess(argv, 1, "", "unknown flag: --all")
        if argv[:2] == ["helm", "list"]:
            releases = []
            if self.chart is not None:
                releases = [{"chart": f"cilium-{self.chart}", "status": self.status}]
            return self.reply(argv, json.dumps(releases))
        if argv[:3] == ["helm", "upgrade", "--install"]:
            self.chart = argv[argv.index("--version") + 1]
            self.status = "deployed"
            self.steps.append(f"helm upgrade {self.chart}")
            return self.reply(argv, "")
        if argv[1:3] == ["rollout", "status"]:
            self.steps.append("operator rolled out")
            return self.reply(argv, "")
        return super().__call__(argv, **kwargs)

    def revisions(self) -> list[dict]:
        upgraded = self.chart == CILIUM_CHART_VERSION and self.status == "deployed"
        return [
            revision
            for revision in super().revisions()
            if upgraded or revision["revision"] == 1
        ]

    def delete(self, name: str) -> None:
        super().delete(name)
        self.steps.append(f"delete {name}")

    def ask(self, question: str) -> None:
        self.steps.append(question)


def upgrade(
    cluster: FakeHelmCluster, confirm: Callable[[str], None] | None = None
) -> None:
    upgrade_cilium(
        Path("kubeconfig"),
        api_server_host="api.example",
        routed_cidr="10.0.0.0/16",
        confirm=confirm or cluster.ask,
        run=cluster,
        sleep=lambda _: None,
    )


def test_a_cluster_on_1_20_2_is_upgraded_then_restarted_one_node_at_a_time() -> None:
    cluster = FakeHelmCluster({"node-a": (OLD, OLD), "node-b": (OLD, OLD)}, "1.20.2")

    upgrade(cluster)

    question, *rest = cluster.steps
    assert "from 1.20.2 to 1.20.5" in question
    assert rest == [
        "helm upgrade 1.20.5",
        "operator rolled out",
        "delete cilium-node-a",
        "delete cilium-envoy-node-a",
        "delete cilium-node-b",
        "delete cilium-envoy-node-b",
    ]


def test_a_node_that_loses_its_policy_stops_the_upgrade_before_the_next_node() -> None:
    lost = [endpoint(1, "10.0.1.5", "none")]
    cluster = FakeHelmCluster(
        {"node-a": (OLD, OLD), "node-b": (OLD, OLD)}, "1.20.2", after={"node-a": lost}
    )

    with pytest.raises(click.ClickException, match="rerun this command"):
        upgrade(cluster)

    assert cluster.deleted == ["cilium-node-a"]


def test_running_it_again_asks_then_restarts_only_the_nodes_left() -> None:
    cluster = FakeHelmCluster(
        {"node-a": (NEW, NEW), "node-b": (OLD, OLD)}, CILIUM_CHART_VERSION
    )

    upgrade(cluster)

    question, *rest = cluster.steps
    assert "outdated agents on 1 nodes" in question
    assert rest == ["delete cilium-node-b", "delete cilium-envoy-node-b"]


@pytest.mark.parametrize(
    ("chart", "revision"), [(CILIUM_CHART_VERSION, NEW), ("1.20.6", OLD)]
)
def test_a_cluster_at_or_past_the_pinned_release_is_left_alone(
    chart: str, revision: str
) -> None:
    cluster = FakeHelmCluster({"node-a": (revision, revision)}, chart)

    upgrade(cluster)

    assert cluster.steps == []


def test_a_failed_release_at_the_pinned_version_is_upgraded_again() -> None:
    cluster = FakeHelmCluster({"node-a": (OLD, OLD)}, CILIUM_CHART_VERSION, "failed")

    upgrade(cluster)

    assert "helm upgrade 1.20.5" in cluster.steps


# An upgrade, and a run that resumes the restarts of a stopped one.
@pytest.mark.parametrize("chart", ["1.20.2", CILIUM_CHART_VERSION])
def test_saying_no_changes_nothing(chart: str) -> None:
    cluster = FakeHelmCluster({"node-a": (OLD, OLD)}, chart)

    def refuse(_: str) -> None:
        raise click.Abort

    with pytest.raises(click.Abort):
        upgrade(cluster, refuse)

    assert cluster.chart == chart
    assert cluster.deleted == []


def test_a_cluster_without_a_cilium_release_is_refused() -> None:
    cluster = FakeHelmCluster({"node-a": (OLD, OLD)}, None)

    with pytest.raises(click.ClickException, match="release cilium was not found"):
        upgrade(cluster)

    assert cluster.steps == []
