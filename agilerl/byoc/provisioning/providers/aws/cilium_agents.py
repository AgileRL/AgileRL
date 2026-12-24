# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""Restart Cilium agents one node at a time and check each node.

On AWS the agent and cilium-envoy DaemonSets use the OnDelete update strategy,
so a Helm upgrade restarts no agent and ``replace_outdated_agents`` replaces
the pods older than their DaemonSet. The Gateway API step uses
``restart_nodes`` for the managed Cilium on Nebius, whose DaemonSets roll
their own pods.

For each node, this deletes the agent pod, waits for the new agent to restore
the node's endpoints, and checks the node twice: no endpoint that enforced
policy before the restart enforces none after it, and, from Cilium 1.20, no
row of the agent's policy-computations table is behind the table's newest
revision. A node that is not clean gets every identity's policy recomputed and
is checked again. Then the node's envoy pod is replaced. A node still not
clean stops the run and leaves the remaining nodes as they were.

Cilium 1.20.2 to 1.20.4 can restore endpoints with no policy
(cilium/cilium#49019). 1.20.5 fixes that, but a failed restore is still
retried at whatever policy revision the agent holds, so every restart is
checked.
"""

from __future__ import annotations

import json
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple

import click

from agilerl.byoc.provisioning.kubectl import KubectlRun, kubeconfig_env, kubectl

Sleep = Callable[[float], None]

NAMESPACE = "kube-system"
AGENT_DAEMONSET = "cilium"
AGENT_SELECTOR = "k8s-app=cilium"
AGENT_CONTAINER = "cilium-agent"
ENVOY_DAEMONSET = "cilium-envoy"
ENVOY_SELECTOR = "k8s-app=cilium-envoy"
REVISION_LABEL = "controller-revision-hash"
ENDPOINTS_COMMAND = ["cilium-dbg", "endpoint", "list", "-o", "json"]
COMPUTATIONS_COMMAND = [
    "cilium-dbg",
    "shell",
    "--",
    "db/show",
    "--columns=Identity,CurrentAtRevision",
    "policy-computations",
]
VERSION_COMMAND = ["cilium-dbg", "version", "-o", "json"]
# The first Cilium release with the policy-computations table.
POLICY_COMPUTATIONS_SINCE = (1, 20)
SETTLING_STATES = {
    "restoring",
    "regenerating",
    "waiting-to-regenerate",
    "waiting-for-identity",
}
POLL_SECONDS = 5.0
# A new agent pod gets 10 minutes to turn Ready, then 5 to restore endpoints.
READY_POLLS = 120
RESTORE_POLLS = 60
# The two checks of a node are this far apart, so endpoints still being
# regenerated are not reported.
VERIFY_SECONDS = 20.0
# Each config change makes the agent recompute every identity's policy.
RECOMPUTE_SECONDS = 10.0


@dataclass(frozen=True)
class Pod:
    name: str
    node: str
    revision: str
    ready: bool


class Problem(NamedTuple):
    key: tuple[str, str]
    message: str


def replace_outdated_agents(
    kubeconfig_path: Path,
    run: KubectlRun = subprocess.run,
    sleep: Sleep = time.sleep,
) -> None:
    """Replace every out-of-date agent and envoy pod, one node at a time.

    :param kubeconfig_path: The cluster's kubeconfig.
    :param run: Runs kubectl.
    :param sleep: Waits between polls.
    :raises click.ClickException: When a node is not clean after its agent
        restarts and a recompute, or a pod does not come back.
    """
    env = kubeconfig_env(kubeconfig_path)
    agents, envoys = outdated_agents_and_envoys(env, run)
    restart_nodes(agents, envoys, env, run, sleep)


def restart_nodes(
    agents: dict[str, Pod],
    envoys: dict[str, Pod],
    env: dict[str, str],
    run: KubectlRun,
    sleep: Sleep,
) -> None:
    """Replace *agents* and *envoys*, one node at a time, agent then envoy.

    :param agents: Agent pods to replace, by node.
    :param envoys: Envoy pods to replace, by node.
    :param env: The environment kubectl runs in.
    :param run: Runs kubectl.
    :param sleep: Waits between polls.
    :raises click.ClickException: When a node is not clean after its agent
        restarts and a recompute, or a pod does not come back.
    """
    nodes = sorted(agents.keys() | envoys.keys())
    if nodes:
        click.echo(f"Restarting Cilium on {len(nodes)} nodes, one node at a time.")
    for node in nodes:
        if node in agents:
            restart_agent(agents[node], env, run, sleep)
        if node in envoys:
            replace_pod(envoys[node], ENVOY_SELECTOR, env, run, sleep)
        click.echo(f"  {node}: Cilium restarted and verified.")


def outdated_agents_and_envoys(
    env: dict[str, str], run: KubectlRun
) -> tuple[dict[str, Pod], dict[str, Pod]]:
    """The out-of-date agent pods and envoy pods, each by node."""
    revisions = current_revisions(env, run)
    return (
        outdated_pods(AGENT_SELECTOR, revisions[AGENT_DAEMONSET], env, run),
        outdated_pods(ENVOY_SELECTOR, revisions[ENVOY_DAEMONSET], env, run),
    )


def current_revisions(env: dict[str, str], run: KubectlRun) -> dict[str, str]:
    """The revision hash of each kube-system DaemonSet's current pod template.

    :param env: The environment kubectl runs in.
    :param run: Runs kubectl.
    :return: DaemonSet name to the hash its up-to-date pods carry in
        ``controller-revision-hash``.
    """
    newest: dict[str, dict[str, Any]] = {}
    for revision in kubectl_json(["get", "controllerrevisions"], env, run)["items"]:
        for owner in revision["metadata"].get("ownerReferences", []):
            if owner["kind"] != "DaemonSet":
                continue
            seen = newest.get(owner["name"])
            if seen is None or revision["revision"] > seen["revision"]:
                newest[owner["name"]] = revision
    return {
        name: revision["metadata"]["labels"][REVISION_LABEL]
        for name, revision in newest.items()
    }


def outdated_pods(
    selector: str, revision: str, env: dict[str, str], run: KubectlRun
) -> dict[str, Pod]:
    """The pods matching *selector* not at *revision*, by node."""
    return {
        pod.node: pod
        for pod in daemon_pods(selector, None, env, run)
        if pod.revision != revision
    }


def daemon_pods(
    selector: str, node: str | None, env: dict[str, str], run: KubectlRun
) -> list[Pod]:
    """The pods matching *selector*, on *node* when given.

    :param selector: A label selector.
    :param node: A node name, or ``None`` for every node.
    :param env: The environment kubectl runs in.
    :param run: Runs kubectl.
    :return: The scheduled pods.
    """
    args = ["get", "pods", "-l", selector]
    if node is not None:
        args += ["--field-selector", f"spec.nodeName={node}"]
    return [
        Pod(
            name=pod["metadata"]["name"],
            node=pod["spec"]["nodeName"],
            revision=pod["metadata"]["labels"][REVISION_LABEL],
            ready=is_ready(pod),
        )
        for pod in kubectl_json(args, env, run)["items"]
        if pod["spec"].get("nodeName")
    ]


def restart_agent(
    agent: Pod, env: dict[str, str], run: KubectlRun, sleep: Sleep
) -> None:
    """Replace *agent* and check its node, recomputing policy once if needed.

    An agent that is not Ready may not answer, so its endpoints' policy before
    the restart is unknown and only stale policy rows are checked.

    :raises click.ClickException: When the node is still not clean.
    """
    enforced = set()
    if agent.ready:
        enforced = enforced_endpoints(endpoint_list(agent, env, run))
    new = replace_pod(agent, AGENT_SELECTOR, env, run, sleep)
    wait_for_restore(new, env, run, sleep)
    check_rows = has_policy_computations(new, env, run)
    problems = node_problems(new, enforced, check_rows, env, run, sleep)
    if problems:
        click.echo(
            f"  {agent.node}: recomputing policies for all identities on {new.name}."
        )
        recompute_all(new, env, run, sleep)
        wait_for_restore(new, env, run, sleep)
        problems = node_problems(new, enforced, check_rows, env, run, sleep)
    if problems:
        details = "\n".join(f"  {problem.message}" for problem in problems)
        msg = (
            f"Cilium agent {new.name} on node {agent.node} restarted with policy "
            f"errors:\n{details}\n"
            "Remaining nodes are still running the previous agents. Delete the pods "
            "for the endpoints listed above so Cilium reapplies their policies, then "
            "rerun this command to restart the remaining nodes."
        )
        raise click.ClickException(msg)


def replace_pod(
    pod: Pod, selector: str, env: dict[str, str], run: KubectlRun, sleep: Sleep
) -> Pod:
    """Delete *pod* and wait for its DaemonSet's Ready replacement on the same node.

    :raises click.ClickException: When no replacement is Ready in time.
    """
    kubectl(
        ["delete", "pod", pod.name, "--namespace", NAMESPACE, "--wait=false"],
        env=env,
        run=run,
    )
    for _ in range(READY_POLLS):
        sleep(POLL_SECONDS)
        for candidate in daemon_pods(selector, pod.node, env, run):
            if candidate.name != pod.name and candidate.ready:
                return candidate
    msg = (
        f"Timed out waiting for a Ready replacement for Cilium pod {pod.name} "
        f"on node {pod.node}."
    )
    raise click.ClickException(msg)


def is_ready(pod: dict[str, Any]) -> bool:
    conditions = pod.get("status", {}).get("conditions", [])
    return any(c["type"] == "Ready" and c["status"] == "True" for c in conditions)


def wait_for_restore(
    agent: Pod, env: dict[str, str], run: KubectlRun, sleep: Sleep
) -> None:
    """Wait until no endpoint on *agent* is still restoring or regenerating.

    :raises click.ClickException: When endpoints are still settling at the deadline.
    """
    for _ in range(RESTORE_POLLS):
        settling = [
            endpoint["id"]
            for endpoint in endpoint_list(agent, env, run)
            if endpoint["status"]["state"] in SETTLING_STATES
        ]
        if not settling:
            return
        sleep(POLL_SECONDS)
    msg = f"Cilium agent {agent.name}: endpoints {settling} are still restoring."
    raise click.ClickException(msg)


def has_policy_computations(agent: Pod, env: dict[str, str], run: KubectlRun) -> bool:
    """Whether *agent* runs a Cilium with the policy-computations table."""
    version = json.loads(agent_exec(agent, VERSION_COMMAND, env, run))["Daemon"]
    major, minor = (int(part) for part in version["Version"].split(".")[:2])
    return (major, minor) >= POLICY_COMPUTATIONS_SINCE


def node_problems(
    agent: Pod,
    enforced: set[str],
    check_rows: bool,
    env: dict[str, str],
    run: KubectlRun,
    sleep: Sleep,
) -> list[Problem]:
    """Problems *agent* shows in two checks ``VERIFY_SECONDS`` apart.

    :param enforced: Addresses of the endpoints that enforced policy before the restart.
    :param check_rows: Whether to check the policy-computations table too.
    :return: The problems seen in both checks, as the second saw them.
    """
    first = {
        problem.key for problem in agent_problems(agent, enforced, check_rows, env, run)
    }
    sleep(VERIFY_SECONDS)
    return [
        problem
        for problem in agent_problems(agent, enforced, check_rows, env, run)
        if problem.key in first
    ]


def agent_problems(
    agent: Pod,
    enforced: set[str],
    check_rows: bool,
    env: dict[str, str],
    run: KubectlRun,
) -> list[Problem]:
    """Endpoints that lost their policy and, when *check_rows*, stale policy rows."""
    problems = [
        Problem(
            ("unenforced", address),
            f"endpoint {endpoint['id']} ({address}) is not enforcing policy (policy was enforced before restart)",
        )
        for endpoint in endpoint_list(agent, env, run)
        if (address := endpoint_address(endpoint)) in enforced
        and policy_enabled(endpoint) == "none"
    ]
    if not check_rows:
        return problems
    table = agent_exec(agent, COMPUTATIONS_COMMAND, env, run)
    current = {
        identity: int(revision)
        for identity, revision in (
            line.split() for line in table.splitlines()[1:] if line.strip()
        )
    }
    newest = max(current.values(), default=0)
    problems += [
        Problem(
            ("stale", identity),
            f"identity {identity} is at policy revision {revision} (latest is {newest})",
        )
        for identity, revision in current.items()
        if revision < newest
    ]
    return problems


def recompute_all(
    agent: Pod, env: dict[str, str], run: KubectlRun, sleep: Sleep
) -> None:
    """Flip the agent's DebugLB option and back.

    Each config change recomputes every identity's policy and regenerates
    every endpoint. DebugLB has no datapath define, so no BPF program changes.
    """
    config = agent_exec(agent, ["cilium-dbg", "config"], env, run)
    # Lines read "DebugLB                           : Disabled".
    enabled = any(
        line.split() == ["DebugLB", ":", "Enabled"] for line in config.splitlines()
    )
    for value in ("Disabled", "Enabled") if enabled else ("Enabled", "Disabled"):
        agent_exec(agent, ["cilium-dbg", "config", f"DebugLB={value}"], env, run)
        sleep(RECOMPUTE_SECONDS)


def enforced_endpoints(endpoints: list[dict[str, Any]]) -> set[str]:
    """Addresses of the endpoints whose realized policy is not ``none``."""
    return {
        address
        for endpoint in endpoints
        if (address := endpoint_address(endpoint))
        and policy_enabled(endpoint) != "none"
    }


def endpoint_address(endpoint: dict[str, Any]) -> str:
    """The endpoint's IPv4 address, or an empty string for one without (the host)."""
    addressing = endpoint["status"]["networking"]["addressing"]
    return addressing[0].get("ipv4", "") if addressing else ""


def policy_enabled(endpoint: dict[str, Any]) -> str:
    return endpoint["status"]["policy"]["realized"]["policy-enabled"]


def endpoint_list(
    agent: Pod, env: dict[str, str], run: KubectlRun
) -> list[dict[str, Any]]:
    return json.loads(agent_exec(agent, ENDPOINTS_COMMAND, env, run))


def agent_exec(
    agent: Pod, command: list[str], env: dict[str, str], run: KubectlRun
) -> str:
    args = [
        "exec",
        agent.name,
        "--namespace",
        NAMESPACE,
        "-c",
        AGENT_CONTAINER,
        "--",
        *command,
    ]
    return kubectl(args, env=env, run=run).stdout


def kubectl_json(
    args: list[str], env: dict[str, str], run: KubectlRun
) -> dict[str, Any]:
    result = kubectl([*args, "--namespace", NAMESPACE, "-o", "json"], env=env, run=run)
    return json.loads(result.stdout)
