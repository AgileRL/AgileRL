# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""Turning on Cilium's Gateway API restarts Cilium.

A DaemonSet that rolls its own pods (the managed Cilium on Nebius) has its
pods replaced one node at a time, each node checked as on AWS, and a run that
stops on a node finishes on the next run. An OnDelete DaemonSet (Arena's
Cilium on AWS) is only marked out of date, for the provider to replace node by
node.
"""

from __future__ import annotations

import json
import subprocess

import click
import pytest

from agilerl.byoc.provisioning.gateway_api import enable_cilium_gateway_api

RESTART_LABEL = "arena.agilerl.dev/cilium-restart"


def endpoint(endpoint_id: int, address: str, policy: str) -> dict:
    return {
        "id": endpoint_id,
        "status": {
            "state": "ready",
            "networking": {"addressing": [{"ipv4": address}]},
            "policy": {"realized": {"policy-enabled": policy}},
        },
    }


ENFORCED = [endpoint(1, "10.0.1.5", "both")]
LOST = [endpoint(1, "10.0.1.5", "none")]


class FakeCilium:
    """kubectl against a Cilium with the Gateway API off on *nodes*.

    Both DaemonSets use *strategy*. A deleted pod comes back Ready without
    labels. A new agent on a node in ``lost`` lists its endpoint with no
    policy, and a recompute does not help. *version* is the agents' Cilium;
    one before 1.20 has no policy-computations table. ``events`` records each
    change to the cluster in order.
    """

    def __init__(
        self,
        strategy: str,
        nodes: list[str],
        version: str = "1.20.3",
        lost: set[str] | None = None,
    ) -> None:
        self.strategy = strategy
        self.version = version
        self.lost = lost or set()
        self.config = {"enable-gateway-api": "false", "enable-envoy-config": "false"}
        self.pods = {
            f"{kind}-{node}": {"kind": kind, "node": node, "labels": {}, "new": False}
            for node in nodes
            for kind in ("cilium", "cilium-envoy")
        }
        self.events: list[str] = []

    def __call__(self, argv: list[str], **_: object) -> subprocess.CompletedProcess:
        assert argv[0] == "kubectl", argv
        args = argv[1:]
        stdout = ""
        if args[:3] == ["get", "configmap", "cilium-config"]:
            key = args[-1].removeprefix("jsonpath={.data.").removesuffix("}")
            stdout = self.config[key]
        elif args[:2] == ["patch", "configmap"]:
            self.config.update(json.loads(args[args.index("-p") + 1])["data"])
            self.events.append("patch cilium-config")
        elif args[:2] == ["get", "crd"]:
            pass
        elif args[0] == "get" and args[1].startswith("daemonset/"):
            stdout = self.strategy
        elif args[:2] == ["label", "pods"]:
            kind = args[args.index("-l") + 1].removeprefix("k8s-app=")
            key, value = args[4].split("=")
            for pod in self.pods.values():
                if pod["kind"] == kind:
                    pod["labels"][key] = value
            self.events.append(f"label {kind}")
        elif args[:2] == ["rollout", "restart"]:
            self.events.append(f"restart {args[2]}")
        elif args[:2] == ["rollout", "status"]:
            assert args[2] == "deployment/cilium-operator", argv
            self.events.append(f"wait {args[2]}")
        elif args[:2] == ["get", "pods"]:
            stdout = json.dumps({"items": self.listed(args)})
        elif args[:2] == ["delete", "pod"]:
            pod = self.pods.pop(args[2])
            self.pods[f"{args[2]}-replaced"] = {**pod, "labels": {}, "new": True}
            self.events.append(f"delete {args[2]}")
        elif args[0] == "exec":
            stdout = self.exec(args[1], args[args.index("--") + 1 :])
        else:
            raise AssertionError(argv)
        return subprocess.CompletedProcess(argv, 0, stdout=stdout, stderr="")

    def listed(self, args: list[str]) -> list[dict]:
        kind, *labels = args[args.index("-l") + 1].split(",")
        kind = kind.removeprefix("k8s-app=")
        node = None
        if "--field-selector" in args:
            node = args[args.index("--field-selector") + 1].removeprefix(
                "spec.nodeName="
            )
        return [
            {
                "metadata": {
                    "name": name,
                    "labels": {"controller-revision-hash": "1", **pod["labels"]},
                },
                "spec": {"nodeName": pod["node"]},
                "status": {"conditions": [{"type": "Ready", "status": "True"}]},
            }
            for name, pod in self.pods.items()
            if pod["kind"] == kind
            and node in (None, pod["node"])
            and all(label in pod["labels"] for label in labels)
        ]

    def exec(self, name: str, command: list[str]) -> str:
        pod = self.pods[name]
        assert pod["kind"] == "cilium"
        if command[:3] == ["cilium-dbg", "endpoint", "list"]:
            lost = pod["new"] and pod["node"] in self.lost
            return json.dumps(LOST if lost else ENFORCED)
        if command[:2] == ["cilium-dbg", "version"]:
            return json.dumps({"Daemon": {"Version": self.version}})
        if command[:2] == ["cilium-dbg", "shell"]:
            assert self.version.startswith("1.20."), "no policy-computations table"
            return "Identity CurrentAtRevision\nhost 83\n"
        if command[:2] == ["cilium-dbg", "config"]:
            return "DebugLB                           : Disabled\n"
        raise AssertionError(command)


def enable(cluster: FakeCilium) -> None:
    enable_cilium_gateway_api(env={}, run=cluster, sleep=lambda _: None)


def test_managed_cilium_restarts_one_node_at_a_time_after_the_config() -> None:
    cluster = FakeCilium("RollingUpdate", ["node-a", "node-b"])
    enable(cluster)
    assert cluster.events == [
        "patch cilium-config",
        "label cilium",
        "label cilium-envoy",
        "restart deployment/cilium-operator",
        "wait deployment/cilium-operator",
        "delete cilium-node-a",
        "delete cilium-envoy-node-a",
        "delete cilium-node-b",
        "delete cilium-envoy-node-b",
    ]


def test_a_node_that_loses_policy_stops_the_run_and_the_next_run_finishes() -> None:
    cluster = FakeCilium("RollingUpdate", ["node-a", "node-b"], lost={"node-a"})
    with pytest.raises(click.ClickException, match=r"endpoint 1 \(10\.0\.1\.5\)"):
        enable(cluster)
    assert cluster.events[-1] == "delete cilium-node-a"

    cluster.events.clear()
    enable(cluster)
    assert cluster.events == [
        "delete cilium-envoy-node-a",
        "delete cilium-node-b",
        "delete cilium-envoy-node-b",
    ]


def test_cilium_before_1_20_is_checked_without_policy_rows() -> None:
    cluster = FakeCilium("RollingUpdate", ["node-a"], version="1.16.5")
    enable(cluster)
    assert "delete cilium-envoy-node-a" in cluster.events


def test_an_enabled_gateway_with_every_agent_restarted_restarts_nothing() -> None:
    cluster = FakeCilium("RollingUpdate", ["node-a"])
    enable(cluster)
    cluster.events.clear()
    enable(cluster)
    assert cluster.events == []


def test_ondelete_daemonsets_are_left_to_the_provider() -> None:
    cluster = FakeCilium("OnDelete", ["node-a"])
    enable(cluster)
    assert cluster.events == [
        "patch cilium-config",
        "restart daemonset/cilium",
        "restart daemonset/cilium-envoy",
        "restart deployment/cilium-operator",
        "wait deployment/cilium-operator",
    ]
