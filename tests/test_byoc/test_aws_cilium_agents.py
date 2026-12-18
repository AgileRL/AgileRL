# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""After a Cilium upgrade, an AWS cluster's agents are replaced one node at a
time, and a node whose endpoints come back without their policy stops the run
before any other node restarts (cilium/cilium#49019).
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import click
import pytest

from agilerl.byoc.provisioning.providers.aws.cilium_agents import (
    replace_outdated_agents,
)

OLD = "old"
NEW = "new"


def endpoint(endpoint_id: int, address: str, policy: str) -> dict:
    return {
        "id": endpoint_id,
        "status": {
            "state": "ready",
            "networking": {"addressing": [{"ipv4": address}]},
            "policy": {"realized": {"policy-enabled": policy}},
        },
    }


ENFORCED = [endpoint(1, "10.0.1.5", "both"), endpoint(2, "10.0.1.6", "ingress")]


class FakeCluster:
    """kubectl against a cluster whose agent and envoy DaemonSets are at revision NEW.

    ``pods`` maps a node to its agent and envoy revisions. A deleted pod is
    replaced at NEW, Ready. ``after`` maps a node to the endpoints its new
    agent lists; ``stale`` to the policy rows behind its newest revision;
    ``recompute_heals`` lists the nodes whose problems a DebugLB flip clears;
    ``crashing`` the nodes whose old agent is not Ready and fails every exec.
    """

    def __init__(
        self,
        pods: dict[str, tuple[str, str]],
        after: dict[str, list[dict]] | None = None,
        stale: dict[str, list[str]] | None = None,
        recompute_heals: set[str] | None = None,
        crashing: set[str] | None = None,
    ) -> None:
        self.pods = {
            f"{kind}-{node}": (kind, node, revision)
            for node, revisions in pods.items()
            for kind, revision in zip(
                ("cilium", "cilium-envoy"), revisions, strict=True
            )
        }
        self.after = after or {}
        self.stale = stale or {}
        self.recompute_heals = recompute_heals or set()
        self.crashing = crashing or set()
        self.recomputed: set[str] = set()
        self.deleted: list[str] = []

    def __call__(self, argv: list[str], **_: object) -> subprocess.CompletedProcess:
        assert argv[0] == "kubectl", argv
        args = argv[1:]
        if args[:2] == ["get", "controllerrevisions"]:
            return self.reply(argv, json.dumps({"items": self.revisions()}))
        if args[:2] == ["get", "pods"]:
            return self.reply(argv, json.dumps({"items": self.listed(args)}))
        if args[:2] == ["delete", "pod"]:
            self.delete(args[2])
            return self.reply(argv, "")
        if args[0] == "exec":
            if self.is_crashing(args[1]):
                return subprocess.CompletedProcess(
                    argv, 1, stdout="", stderr="no agent"
                )
            return self.reply(argv, self.exec(args[1], args[args.index("--") + 1 :]))
        raise AssertionError(argv)

    @staticmethod
    def reply(argv: list[str], stdout: str) -> subprocess.CompletedProcess:
        return subprocess.CompletedProcess(argv, 0, stdout=stdout, stderr="")

    @staticmethod
    def revisions() -> list[dict]:
        return [
            {
                "metadata": {
                    "labels": {"controller-revision-hash": revision},
                    "ownerReferences": [{"kind": "DaemonSet", "name": daemonset}],
                },
                "revision": number,
            }
            for daemonset in ("cilium", "cilium-envoy")
            for number, revision in ((1, OLD), (2, NEW))
        ]

    def listed(self, args: list[str]) -> list[dict]:
        kind = args[args.index("-l") + 1].removeprefix("k8s-app=")
        node = None
        if "--field-selector" in args:
            node = args[args.index("--field-selector") + 1].removeprefix(
                "spec.nodeName="
            )
        return [
            {
                "metadata": {
                    "name": name,
                    "labels": {"controller-revision-hash": revision},
                },
                "spec": {"nodeName": pod_node},
                "status": {
                    "conditions": [
                        {
                            "type": "Ready",
                            "status": "False" if self.is_crashing(name) else "True",
                        }
                    ]
                },
            }
            for name, (pod_kind, pod_node, revision) in self.pods.items()
            if pod_kind == kind and node in (None, pod_node)
        ]

    def is_crashing(self, name: str) -> bool:
        kind, node, revision = self.pods[name]
        return kind == "cilium" and revision == OLD and node in self.crashing

    def delete(self, name: str) -> None:
        kind, node, _ = self.pods.pop(name)
        self.deleted.append(name)
        self.pods[f"{name}-replaced"] = (kind, node, NEW)

    def exec(self, name: str, command: list[str]) -> str:
        kind, node, revision = self.pods[name]
        assert kind == "cilium"
        healed = node in self.recomputed and node in self.recompute_heals
        if command[:3] == ["cilium-dbg", "endpoint", "list"]:
            endpoints = ENFORCED
            if revision == NEW and not healed:
                endpoints = self.after.get(node, ENFORCED)
            return json.dumps(endpoints)
        if command[:2] == ["cilium-dbg", "version"]:
            return json.dumps({"Daemon": {"Version": "1.20.5"}})
        if command[:2] == ["cilium-dbg", "shell"]:
            rows = [f"{identity} 81" for identity in self.stale.get(node, [])]
            if healed:
                rows = []
            return "\n".join(["Identity CurrentAtRevision", "host 83", *rows])
        if command == ["cilium-dbg", "config"]:
            return "DebugLB                           : Disabled\n"
        if command[:2] == ["cilium-dbg", "config"]:
            self.recomputed.add(node)
            return ""
        raise AssertionError(command)


def replace(cluster: FakeCluster) -> None:
    replace_outdated_agents(Path("kubeconfig"), run=cluster, sleep=lambda _: None)


def test_an_up_to_date_cluster_restarts_nothing() -> None:
    cluster = FakeCluster({"node-a": (NEW, NEW), "node-b": (NEW, NEW)})
    replace(cluster)
    assert cluster.deleted == []


def test_out_of_date_nodes_are_restarted_one_at_a_time_agent_then_envoy() -> None:
    cluster = FakeCluster(
        {"node-a": (OLD, OLD), "node-b": (OLD, OLD), "node-c": (NEW, NEW)}
    )
    replace(cluster)
    assert cluster.deleted == [
        "cilium-node-a",
        "cilium-envoy-node-a",
        "cilium-node-b",
        "cilium-envoy-node-b",
    ]


def test_a_node_with_only_an_old_envoy_keeps_its_agent() -> None:
    cluster = FakeCluster({"node-a": (NEW, OLD)})
    replace(cluster)
    assert cluster.deleted == ["cilium-envoy-node-a"]


def test_an_endpoint_that_loses_its_policy_stops_the_run_before_the_next_node() -> None:
    lost = [endpoint(1, "10.0.1.5", "none"), endpoint(2, "10.0.1.6", "ingress")]
    cluster = FakeCluster(
        {"node-a": (OLD, OLD), "node-b": (OLD, OLD)}, after={"node-a": lost}
    )
    with pytest.raises(click.ClickException, match=r"endpoint 1 \(10\.0\.1\.5\)"):
        replace(cluster)
    assert cluster.deleted == ["cilium-node-a"]


def test_stale_policy_rows_stop_the_run() -> None:
    cluster = FakeCluster({"node-a": (OLD, OLD)}, stale={"node-a": ["355856"]})
    with pytest.raises(click.ClickException, match="identity 355856"):
        replace(cluster)


def test_a_node_a_recompute_heals_lets_the_run_go_on() -> None:
    lost = [endpoint(1, "10.0.1.5", "none")]
    cluster = FakeCluster(
        {"node-a": (OLD, OLD), "node-b": (OLD, OLD)},
        after={"node-a": lost},
        stale={"node-a": ["355856"]},
        recompute_heals={"node-a"},
    )
    replace(cluster)
    assert cluster.recomputed == {"node-a"}
    assert "cilium-node-b" in cluster.deleted


def test_an_endpoint_with_no_policy_before_the_restart_is_not_reported() -> None:
    unselected = [endpoint(3, "10.0.1.7", "none")]
    cluster = FakeCluster({"node-a": (OLD, OLD)}, after={"node-a": unselected})
    replace(cluster)
    assert cluster.deleted == ["cilium-node-a", "cilium-envoy-node-a"]


def test_an_agent_that_is_not_ready_is_still_replaced() -> None:
    cluster = FakeCluster({"node-a": (OLD, OLD)}, crashing={"node-a"})
    replace(cluster)
    assert cluster.deleted == ["cilium-node-a", "cilium-envoy-node-a"]
