# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""``arena agent`` commands that name one dataset, run, model version or key take its name or its id."""

from __future__ import annotations

import json

import httpx
import pytest
from click.testing import CliRunner, Result

from agilerl import cli_common
from agilerl.cli import main
from agilerl.cli_datasets import COPY_TIMEOUT_SECONDS
from agilerl.client import ArenaClient
from tests.arena_views import ANY_WRITE, RUN_DETAIL

AGENT = "01JA0000000000000000000001"
OTHER_AGENT = "01JA0000000000000000000002"
DATASET = "01JD0000000000000000000001"
RUN = "01JR0000000000000000000001"
CHECKPOINT = "01JC0000000000000000000001"
VERSION = "01JV0000000000000000000001"
KEY = "01JK0000000000000000000001"
ROOT = f"/api/agents/{AGENT}"


def page(*rows: dict) -> dict:
    """One last page of a paged list route."""
    return {"items": list(rows), "nextCursor": None, "hasMore": False}


DEPLOYMENT = "01JP0000000000000000000009"


class FakeArena:
    """Answers the agent's list routes with ``lists`` and records every other request."""

    def __init__(self, lists: dict[str, object] | None = None) -> None:
        self.lists = lists or {
            f"{ROOT}/datasets": [{"id": DATASET, "name": "faq"}],
            f"{ROOT}/training-runs": page({"id": RUN, "name": "sft-1"}),
            f"{ROOT}/model-versions": page({"id": VERSION, "label": "best"}),
            f"{ROOT}/keys": [
                {"id": KEY, "label": "prod", "revokedAt": None, "expiresAt": None}
            ],
        }
        self.listed: list[str] = []
        self.sent: list[tuple[str, str, object]] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if request.method == "GET" and path in self.lists:
            self.listed.append(path)
            return httpx.Response(200, json=self.lists[path])
        body = json.loads(request.content) if request.content else None
        self.sent.append((request.method, path, body))
        if request.method == "DELETE":
            return httpx.Response(204)
        if path.endswith("/metrics"):
            return httpx.Response(200, json=[])
        reply = {
            **ANY_WRITE,
            "id": DEPLOYMENT,
            "revision": 3,
            "phase": "Pending",
            "compute": "hosted",
            "rows": [],
            "logs": "step 1",
            "truncated": False,
            "file": "train.parquet",
            "run": {"id": RUN, "name": "sft-1"},
            "attempt": 2,
            "fromCheckpoint": {"id": CHECKPOINT, "step": 2},
        }
        return httpx.Response(200, json=reply)


def run(
    fake: FakeArena,
    monkeypatch: pytest.MonkeyPatch,
    *args: str,
    json_output: bool = False,
) -> Result:
    """Run ``agent ARGS --agent AGENT`` against ``fake``."""

    def client(**_: object) -> ArenaClient:
        built = ArenaClient(api_key="cli-key", base_url="https://arena.test")
        built.http = httpx.Client(
            base_url="https://arena.test/api", transport=httpx.MockTransport(fake)
        )
        return built

    monkeypatch.setattr(cli_common, "ArenaClient", client)
    options = ["--json"] if json_output else []
    return CliRunner().invoke(main, [*options, "agent", *args, "--agent", AGENT])


@pytest.mark.parametrize(
    ("args", "method", "path", "body"),
    [
        (("datasets", "show", "faq"), "GET", f"datasets/{DATASET}", None),
        (
            ("datasets", "archive", "faq", "--yes"),
            "DELETE",
            f"datasets/{DATASET}",
            None,
        ),
        (
            ("datasets", "update", "faq", "--name", "faq-2"),
            "PATCH",
            f"datasets/{DATASET}",
            {"name": "faq-2"},
        ),
        (
            ("datasets", "skipped", "faq"),
            "GET",
            f"datasets/{DATASET}/skipped-rows",
            None,
        ),
        (
            ("datasets", "copy", "faq", "--to", OTHER_AGENT),
            "POST",
            f"datasets/{DATASET}/copy",
            {"toAgentId": OTHER_AGENT},
        ),
        (
            (
                "datasets",
                "copy",
                "faq",
                "--to",
                OTHER_AGENT,
                "--from",
                "2026-12-01T09:00",
                "--until",
                "2026-12-02",
            ),
            "POST",
            f"datasets/{DATASET}/copy",
            {
                "toAgentId": OTHER_AGENT,
                "window": {
                    "from": "2026-12-01T09:00:00Z",
                    "to": "2026-12-02T00:00:00Z",
                },
            },
        ),
        (("runs", "show", "sft-1"), "GET", f"training-runs/{RUN}", None),
        (("runs", "logs", "sft-1"), "GET", f"training-runs/{RUN}/logs", None),
        (("runs", "metrics", "sft-1"), "GET", f"training-runs/{RUN}/metrics", None),
        (("runs", "stop", "sft-1"), "POST", f"training-runs/{RUN}/stop", None),
        (
            ("runs", "rename", "sft-1", "sft-2"),
            "PATCH",
            f"training-runs/{RUN}",
            {"name": "sft-2"},
        ),
        (
            ("runs", "resume", "sft-1", "--checkpoint", CHECKPOINT, "--yes"),
            "POST",
            f"training-runs/{RUN}/resume",
            {"checkpointId": CHECKPOINT},
        ),
        (
            ("deploy", "--version", "best", "--yes"),
            "POST",
            "deployments",
            {"modelVersionId": VERSION},
        ),
        (
            ("deploy", "--base-model", "Qwen/Qwen3.6-35B-A3B", "--yes"),
            "POST",
            "deployments",
            {"baseModel": "Qwen/Qwen3.6-35B-A3B"},
        ),
        (("model-versions", "show", "best"), "GET", f"model-versions/{VERSION}", None),
        (
            ("model-versions", "label", "best", "keeper"),
            "PATCH",
            f"model-versions/{VERSION}",
            {"label": "keeper"},
        ),
        (("keys", "revoke", "prod", "--yes"), "DELETE", f"keys/{KEY}", None),
    ],
)
def test_a_name_reaches_the_route_of_the_item_it_names(
    monkeypatch: pytest.MonkeyPatch,
    args: tuple[str, ...],
    method: str,
    path: str,
    body: object,
) -> None:
    fake = FakeArena()

    result = run(fake, monkeypatch, *args)

    assert result.exit_code == 0, result.output
    assert fake.sent == [(method, f"{ROOT}/{path}", body)]


def test_a_dataset_name_reaches_its_preview(monkeypatch: pytest.MonkeyPatch) -> None:
    """On its own: ``preview`` also reads the dataset (docs/design/af14-1050-cli-wording.md promise 17)."""
    fake = FakeArena()

    result = run(fake, monkeypatch, "datasets", "preview", "faq")

    assert result.exit_code == 0, result.output
    assert ("GET", f"{ROOT}/datasets/{DATASET}/preview", None) in fake.sent


@pytest.mark.parametrize(
    "args",
    [
        ("datasets", "show", DATASET),
        ("runs", "show", RUN),
        ("deploy", "--version", VERSION, "--yes"),
        ("model-versions", "show", VERSION),
        ("keys", "revoke", KEY, "--yes"),
    ],
)
def test_an_id_is_sent_as_given_without_a_lookup(
    monkeypatch: pytest.MonkeyPatch, args: tuple[str, ...]
) -> None:
    fake = FakeArena()

    result = run(fake, monkeypatch, *args)

    assert result.exit_code == 0, result.output
    assert fake.listed == []
    assert len(fake.sent) == 1


@pytest.mark.parametrize(
    ("args", "error"),
    [
        (
            ("datasets", "archive", "missing", "--yes"),
            "No dataset found with ID or name 'missing'",
        ),
        (("runs", "show", "missing"), "No run found with ID or name 'missing'"),
        (
            ("deploy", "--version", "missing", "--yes"),
            "No model version found with ID or name 'missing'",
        ),
        (("keys", "revoke", "missing", "--yes"), "No key found with ID or name"),
    ],
)
def test_an_unknown_name_is_refused_before_any_change(
    monkeypatch: pytest.MonkeyPatch, args: tuple[str, ...], error: str
) -> None:
    fake = FakeArena()

    result = run(fake, monkeypatch, *args)

    assert result.exit_code != 0
    assert error in result.output
    assert fake.sent == []


def test_a_run_name_two_runs_share_is_refused_with_their_ids(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    other = "01JR0000000000000000000002"
    runs = page({"id": RUN, "name": "sft"}, {"id": other, "name": "sft"})
    fake = FakeArena({f"{ROOT}/training-runs": runs})

    result = run(fake, monkeypatch, "runs", "stop", "sft")

    assert result.exit_code != 0
    assert "Multiple runs match 'sft'" in result.output
    assert RUN in result.output
    assert other in result.output
    assert fake.sent == []


def test_deploy_serves_the_model_version_its_label_names(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = FakeArena()

    result = run(fake, monkeypatch, "deploy", "--version", "best", "--yes")

    assert result.exit_code == 0, result.output
    assert fake.sent[-1] == ("POST", f"{ROOT}/deployments", {"modelVersionId": VERSION})


def test_revoking_by_label_skips_revoked_and_expired_keys_of_that_label(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    keys = [
        {
            "id": "01JK0000000000000000000002",
            "label": "prod",
            "revokedAt": "2026-12-01T00:00:00Z",
            "expiresAt": None,
        },
        {
            "id": "01JK0000000000000000000003",
            "label": "prod",
            "revokedAt": None,
            "expiresAt": "2020-01-01T00:00:00.123456+00:00",
        },
        {
            "id": KEY,
            "label": "prod",
            "revokedAt": None,
            "expiresAt": "2999-01-01T00:00:00Z",
        },
    ]
    fake = FakeArena({f"{ROOT}/keys": keys})

    result = run(fake, monkeypatch, "keys", "revoke", "prod", "--yes")

    assert result.exit_code == 0, result.output
    assert fake.sent == [("DELETE", f"{ROOT}/keys/{KEY}", None)]


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (("deploy", "--yes"), "Specify --version or --base-model."),
        (
            (
                "deploy",
                "--version",
                "best",
                "--base-model",
                "Qwen/Qwen3.6-35B-A3B",
                "--yes",
            ),
            "Specify --version or --base-model, not both.",
        ),
    ],
)
def test_a_deploy_names_a_version_or_a_catalog_model(
    monkeypatch: pytest.MonkeyPatch, args: tuple[str, ...], message: str
) -> None:
    fake = FakeArena()

    result = run(fake, monkeypatch, *args)

    assert result.exit_code == 2, result.output
    assert message in result.output
    assert fake.sent == []


class TimedArena(FakeArena):
    """A ``FakeArena`` that records how long each POST waits to read its answer."""

    def __init__(self) -> None:
        super().__init__()
        self.read_timeouts: list[float] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            self.read_timeouts.append(request.extensions["timeout"]["read"])
        return super().__call__(request)


def test_a_copy_waits_out_the_seal_arena_makes_first(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = TimedArena()

    result = run(fake, monkeypatch, "datasets", "copy", "faq", "--to", OTHER_AGENT)

    assert result.exit_code == 0, result.output
    assert fake.read_timeouts == [COPY_TIMEOUT_SECONDS]


@pytest.mark.parametrize("json_output", [False, True], ids=["text", "json"])
def test_runs_show_prints_a_runs_warnings_on_stderr(
    monkeypatch: pytest.MonkeyPatch, json_output: bool
) -> None:
    """AF14.790: a run whose answers were mostly cut off says so."""
    warning = "95% of this run's latest answers were cut off at the token limit."
    shown = {**RUN_DETAIL, "warnings": [warning]}
    fake = FakeArena({f"{ROOT}/training-runs/{RUN}": shown})

    result = run(fake, monkeypatch, "runs", "show", RUN, json_output=json_output)

    assert result.exit_code == 0, result.output
    assert (f"Warning: {warning}" in result.stderr) is not json_output
    assert warning not in result.stdout or json_output
    if json_output:
        assert json.loads(result.stdout) == shown
