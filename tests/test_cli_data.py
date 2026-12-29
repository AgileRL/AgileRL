# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""The ``--judge-*`` flags of ``agent rubrics create`` become one JudgeChoice, or are refused, and ``agent datasets upload`` sends a large file in parts and survives a lost answer."""

from __future__ import annotations

import json
import logging
import threading
import time
import traceback
from collections.abc import Callable
from contextlib import suppress
from email.parser import BytesParser
from email.policy import HTTP
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import click
import httpx
import pytest
from click.testing import CliRunner, Result

from agilerl import cli_common, cli_datasets
from agilerl.cli import main
from agilerl.cli_data import judge_choice
from agilerl.client import MAX_RATE_LIMIT_RETRIES, ArenaClient, put_presigned
from agilerl.exceptions import ArenaAPIError
from agilerl.sdk import Arena
from tests.arena_views import DATASET_VIEW, ENV_VERSION_VIEW, ENVIRONMENT_VIEW
from tests.test_client import use_transport

NO_LIMITS = {"max_concurrency": None, "max_output_tokens": None}


def test_no_judge_flags_means_no_judge() -> None:
    assert judge_choice(None, None, None, None, NO_LIMITS) is None


def test_a_model_alone_is_a_managed_judge_with_only_the_limits_given() -> None:
    limits = {**NO_LIMITS, "max_output_tokens": 512}

    assert judge_choice("Qwen/Qwen3.5-9B", None, None, None, limits) == {
        "kind": "managed",
        "model": "Qwen/Qwen3.5-9B",
        "max_output_tokens": 512,
    }


def test_a_provider_and_key_secret_make_an_own_key_judge() -> None:
    assert judge_choice("gpt-5-mini", "openai", None, "OPENAI_API_KEY", NO_LIMITS) == {
        "kind": "own_key",
        "provider": "openai",
        "model": "gpt-5-mini",
        "base_url": None,
        "api_key_secret": "OPENAI_API_KEY",
    }


def test_a_bedrock_provider_and_region_make_an_own_key_judge_with_no_key() -> None:
    assert judge_choice(
        "openai.gpt-oss-120b-1:0", "bedrock", None, None, NO_LIMITS, "us-east-1"
    ) == {
        "kind": "own_key",
        "provider": "bedrock",
        "model": "openai.gpt-oss-120b-1:0",
        "region": "us-east-1",
    }


def test_a_vertex_provider_and_location_make_an_own_key_judge_with_no_key() -> None:
    assert judge_choice(
        "openai/gpt-oss-120b-maas", "vertex", None, None, NO_LIMITS, "global"
    ) == {
        "kind": "own_key",
        "provider": "vertex",
        "model": "openai/gpt-oss-120b-maas",
        "region": "global",
    }


@pytest.mark.parametrize(
    ("args", "error"),
    [
        ((None, "openai", None, "KEY", NO_LIMITS), "require --judge-model"),
        ((None, None, None, None, NO_LIMITS, "us-east-1"), "require --judge-model"),
        (("m", None, None, None, NO_LIMITS, "us-east-1"), "require --judge-provider"),
        (("m", "bedrock", None, None, NO_LIMITS), "requires --judge-region"),
        (
            ("m", "bedrock", None, "KEY", NO_LIMITS, "us-east-1"),
            "requires --judge-region",
        ),
        (("m", "vertex", None, None, NO_LIMITS), "requires --judge-region"),
        (
            ("m", "openai", None, "KEY", NO_LIMITS, "us-east-1"),
            "only valid for bedrock or vertex judges",
        ),
        (
            (None, None, None, None, {**NO_LIMITS, "max_output_tokens": 512}),
            "require --judge-model",
        ),
        (("m", None, None, "KEY", NO_LIMITS), "require --judge-provider"),
        (("m", None, "https://x.test", None, NO_LIMITS), "require --judge-provider"),
        (("m", "openai", None, None, NO_LIMITS), "requires --judge-key-secret"),
    ],
)
def test_refuses_flags_that_cannot_describe_one_judge(
    args: tuple[object, ...], error: str
) -> None:
    with pytest.raises(click.UsageError, match=error):
        judge_choice(*args)


AGENT = "01JA0000000000000000000001"
DATASET = "01JD0000000000000000000001"
DATASET_PATH = f"/api/agents/{AGENT}/datasets/{DATASET}"
FILE = b"0123456789"
SIGNATURE = "TOPSECRET-SIGNATURE-98765"

# One answer of the fake Arena: a status and a body (JSON, text, or none), an
# error to raise instead, or None for the route's usual answer.
Answer = tuple[int, object] | BaseException | None

EMPTY = (200, {**DATASET_VIEW, "fileName": None})
HOLDS_FILE = (200, {**DATASET_VIEW, "fileName": "big.csv"})
HOLDS_ANOTHER_FILE = (200, {**DATASET_VIEW, "fileName": "other.csv"})
DROPPED = httpx.ConnectError("connection reset")
TIMED_OUT = httpx.ReadTimeout("timed out")
# An earlier failure whose text holds a credential, which no later error may be chained to.
LOST_QUOTING_A_SIGNED_URL = httpx.ReadTimeout(
    f"no answer from https://store.test/x?sig={SIGNATURE}"
)
BAD_JSON = (200, "{not-json")
# Answers to a file PUT or a completion that aren't the dataset.
NOT_THE_DATASET = {
    "bad-json": BAD_JSON,
    "empty": (200, ""),
    "null": (200, "null"),
    "string": (200, '"stored"'),
    "html": (200, "<html>Welcome</html>"),
}
GATEWAY_502 = (502, "<html>502 Bad Gateway</html>")
GATEWAY_504 = (504, "<html>504 Gateway Time-out</html>")
# Arena's own code is a string; a proxy that answers as OpenAI does nests an object.
NESTED_ERROR_502 = (
    502,
    {"error": {"message": "upstream reset", "type": "server_error"}},
)
# What a gateway may put in `errors`, which Arena fills with {"path", "message"} objects.
MALFORMED_ERRORS = {
    "null": None,
    "string": "upstream reset",
    "strings": ["upstream reset"],
    "wrong-shape": [{"field": "name"}],
}
CUT_OFF_408 = (408, {"error": "request_timeout", "description": "Took too long."})
RATE_LIMITED = (429, {"error": "rate_limited", "description": "Slow down."})
ANSWERED_503 = (503, {"error": "unavailable", "description": "Storage is offline."})
CONFLICT_REASON = "Another request is writing this dataset."
CONFLICT = (409, {"error": "conflict", "description": CONFLICT_REASON})
EXPIRED_403 = (403, "<Error><Code>AccessDenied</Code></Error>")
EXPIRED_400 = (400, "<Error><Code>ExpiredToken</Code></Error>")


class FakeArena:
    """Answers the routes a dataset upload uses, as Arena does, and records each request.

    The file goes in parts of ``sizes`` bytes. The start gives URLs for the first
    ``urls_at_start`` and ``part-urls`` gives the ones asked for. ``answers`` holds
    a step's answers by its name in :meth:`steps`: one per request, the last again
    after that.
    """

    def __init__(
        self,
        delivery: str,
        failing_part: int | None = None,
        answers: dict[str, list[Answer]] | None = None,
        sizes: tuple[int, ...] = (4, 4, 2),
        urls_at_start: int = 2,
    ) -> None:
        self.delivery = delivery
        self.failing_part = failing_part
        self.answers = answers or {}
        self.sizes = sizes
        self.urls_at_start = urls_at_start
        self.requests: list[httpx.Request] = []

    def part_url(self, number: int, renewal: int = 0) -> str:
        if self.delivery == "api":
            return f"{DATASET_PATH}/uploads/parts/{number}?uploadId=u1&fileName=big.csv"
        return (
            f"https://store.test/big.csv?partNumber={number}"
            f"&renewal={renewal}&signature={SIGNATURE}"
        )

    def upload(self) -> dict[str, object]:
        parts = [
            {"partNumber": number, "size": size, "url": self.part_url(number)}
            for number, size in enumerate(self.sizes, start=1)
        ]
        for part in parts[self.urls_at_start :]:
            del part["url"]
        return {
            "uploadId": "u1",
            "fileName": "big.csv",
            "partSize": self.sizes[0],
            "partDelivery": self.delivery,
            "parts": parts,
            "expiresAt": None,
        }

    def renewed(self, request: httpx.Request) -> dict[str, object]:
        renewal = self.steps().count("part-urls")
        parts = [
            {
                "partNumber": number,
                "size": self.sizes[number - 1],
                "url": self.part_url(number, renewal),
            }
            for number in json.loads(request.content)["partNumbers"]
        ]
        return {"parts": parts, "expiresAt": None}

    def __call__(self, request: httpx.Request) -> httpx.Response:
        # As httpx's own transport does, before it sends anything.
        if request.url.scheme not in ("http", "https"):
            msg = f"Request URL has an unsupported protocol '{request.url.scheme}://'."
            raise httpx.UnsupportedProtocol(msg)
        self.requests.append(request)
        step = self.step(request)
        scripted = self.answers.get(step)
        if scripted:
            answer = scripted[min(self.steps().count(step), len(scripted)) - 1]
            if isinstance(answer, BaseException):
                raise answer
            if answer is not None:
                status, body = answer
                if not isinstance(body, str):
                    return httpx.Response(status, json=body)
                kind = "text/html" if body.startswith("<") else "application/json"
                return httpx.Response(status, text=body, headers={"Content-Type": kind})
        if step.startswith("part "):
            return self.put_part(int(step.removeprefix("part ")))
        usual = {
            "create": (201, {**DATASET_VIEW, "fileName": None}),
            "file": HOLDS_FILE,
            "read": EMPTY,
            "start": (201, self.upload()),
            "complete": HOLDS_FILE,
            "abort": (204, None),
            "delete": (202, {"id": DATASET}),
        }
        status, body = (
            (200, self.renewed(request))
            if step == "part-urls"
            else usual.get(step, (404, None))
        )
        return httpx.Response(status, json=body)

    def put_part(self, number: int) -> httpx.Response:
        if number == self.failing_part:
            return httpx.Response(500)
        return httpx.Response(200, headers={"ETag": f'"etag-{number}"'})

    def step(self, request: httpx.Request) -> str:
        """What *request* does: ``create``, ``file``, ``read``, ``start``, ``part N``, ``part-urls``, ``complete``, ``abort`` or ``delete``; for no route of Arena's, its method and path."""
        if request.url.host == "store.test":
            return f"part {request.url.params['partNumber']}"
        if request.url.path.startswith(f"{DATASET_PATH}/uploads/parts/"):
            return f"part {request.url.path.rsplit('/', 1)[1]}"
        return {
            ("POST", f"/api/agents/{AGENT}/datasets"): "create",
            ("PUT", f"{DATASET_PATH}/file"): "file",
            ("GET", DATASET_PATH): "read",
            ("POST", f"{DATASET_PATH}/uploads"): "start",
            ("POST", f"{DATASET_PATH}/uploads/part-urls"): "part-urls",
            ("POST", f"{DATASET_PATH}/uploads/complete"): "complete",
            ("POST", f"{DATASET_PATH}/uploads/abort"): "abort",
            ("DELETE", DATASET_PATH): "delete",
        }.get(
            (request.method, request.url.path), f"{request.method} {request.url.path}"
        )

    def steps(self) -> list[str]:
        return [self.step(request) for request in self.requests]

    def of(self, step: str) -> list[httpx.Request]:
        """The requests that did *step*."""
        return [request for request in self.requests if self.step(request) == step]

    def sent(self) -> list[tuple[str, str]]:
        return [(r.method, f"{r.url.host}{r.url.path}") for r in self.requests]


@pytest.fixture(autouse=True)
def waits(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """The seconds each wait asked for; none of them is slept."""
    waited: list[float] = []
    monkeypatch.setattr(time, "sleep", waited.append)
    return waited


def client_for(fake: Callable[[httpx.Request], httpx.Response]) -> ArenaClient:
    """A client whose every request goes to ``fake``; like Arena's own, it follows redirects."""
    client = ArenaClient(api_key="cli-key", base_url="https://arena.test")
    client.http = httpx.Client(
        base_url="https://arena.test/api",
        transport=httpx.MockTransport(fake),
        follow_redirects=True,
    )
    return client


def write_file(tmp_path: Path, content: bytes = FILE) -> Path:
    path = tmp_path / "big.csv"
    path.write_bytes(content)
    return path


def upload(
    fake: Callable[[httpx.Request], httpx.Response],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    size_limit: int = 8,
    content: bytes = FILE,
) -> Result:
    """Run ``agent datasets upload`` of a file holding ``content`` against ``fake``, with a ``size_limit``-byte single-request limit."""
    monkeypatch.setattr(cli_common, "ArenaClient", lambda **_: client_for(fake))
    monkeypatch.setattr(cli_datasets, "SINGLE_UPLOAD_LIMIT_BYTES", size_limit)
    path = write_file(tmp_path, content)
    args = ["agent", "datasets", "upload", str(path), "--name", "big", "--kind", "sft"]
    return CliRunner().invoke(main, [*args, "--agent", AGENT])


def upload_small(
    fake: FakeArena, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Result:
    """Run ``agent datasets upload`` of a file that goes in one request."""
    return upload(fake, tmp_path, monkeypatch, size_limit=len(FILE))


def printed(result: Result) -> str:
    """What the command printed, its line breaks undone."""
    return " ".join(result.output.split())


def all_text_of(error: BaseException) -> str:
    """Everything that could be logged of *error*: its traceback, and each error behind it, hidden or not."""
    texts = traceback.format_exception(error)
    behind = [error]
    seen: list[BaseException] = []
    while behind:
        current = behind.pop()
        seen.append(current)
        texts += [str(current), repr(current)]
        # Two errors can each be behind the other.
        behind += [
            e
            for e in (current.__cause__, current.__context__)
            if e and not any(e is known for known in seen)
        ]
    return "\n".join(texts)


def test_a_file_over_the_limit_goes_in_parts_straight_to_the_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeArena("presigned")

    result = upload(fake, tmp_path, monkeypatch)

    assert result.exit_code == 0, result.output
    store_puts = [r for r in fake.requests if r.url.host == "store.test"]
    assert [r.content for r in store_puts] == [b"0123", b"4567", b"89"]
    assert all("Authorization" not in r.headers for r in store_puts)
    [renew_request] = [r for r in fake.requests if r.url.path.endswith("part-urls")]
    renew = json.loads(renew_request.content)
    assert renew["partNumbers"] == [3]
    assert renew["size"] == len(FILE)
    complete = json.loads(fake.requests[-1].content)
    assert complete == {
        "fileName": "big.csv",
        "uploadId": "u1",
        "parts": [{"partNumber": n, "etag": f'"etag-{n}"'} for n in (1, 2, 3)],
    }
    assert fake.requests[-1].url.path == f"{DATASET_PATH}/uploads/complete"
    assert "Sent part 3 of 3" in result.output


def test_parts_for_an_org_bucket_go_to_the_api_with_the_cli_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeArena("api")

    result = upload(fake, tmp_path, monkeypatch)

    assert result.exit_code == 0, result.output
    part_puts = [r for r in fake.requests if r.method == "PUT"]
    assert [r.url.path for r in part_puts] == [
        f"{DATASET_PATH}/uploads/parts/{n}" for n in (1, 2, 3)
    ]
    assert all(r.url.host == "arena.test" for r in part_puts)
    assert all(r.url.params["uploadId"] == "u1" for r in part_puts)
    assert all(r.headers["Authorization"] == "Bearer cli-key" for r in part_puts)


def test_a_failed_part_aborts_the_upload_and_deletes_the_dataset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeArena("presigned", failing_part=2)

    result = upload(fake, tmp_path, monkeypatch)

    assert result.exit_code == 1
    assert fake.sent()[-2:] == [
        ("POST", f"arena.test{DATASET_PATH}/uploads/abort"),
        ("DELETE", f"arena.test{DATASET_PATH}"),
    ]
    assert ("POST", f"arena.test{DATASET_PATH}/uploads/complete") not in fake.sent()
    assert json.loads(fake.requests[-2].content) == {
        "fileName": "big.csv",
        "uploadId": "u1",
    }
    assert "Upload storage rejected a part (HTTP 500)." in result.output
    assert "No dataset was created." in result.output


def test_a_file_within_the_limit_goes_in_one_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeArena("presigned")

    def single(request: httpx.Request) -> httpx.Response:
        if request.url.path == f"{DATASET_PATH}/file":
            fake.requests.append(request)
            return httpx.Response(200, json={**DATASET_VIEW, "fileName": "big.csv"})
        return fake(request)

    result = upload(single, tmp_path, monkeypatch, size_limit=len(FILE))

    assert result.exit_code == 0, result.output
    assert fake.sent() == [
        ("POST", f"arena.test/api/agents/{AGENT}/datasets"),
        ("PUT", f"arena.test{DATASET_PATH}/file"),
    ]
    assert fake.requests[-1].content == FILE


def test_a_refused_create_prints_the_apis_reason_and_sends_no_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    reason = (
        "This agent redacts PII, and redaction of traces datasets doesn't run "
        "on your organization's own cluster yet."
    )
    requests: list[httpx.Request] = []

    def refusing(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        body = {"error": "traces_redaction_unavailable", "description": reason}
        return httpx.Response(409, json=body)

    result = upload(refusing, tmp_path, monkeypatch)

    assert result.exit_code == 1
    assert [(r.method, r.url.path) for r in requests] == [
        ("POST", f"/api/agents/{AGENT}/datasets")
    ]
    assert reason in " ".join(result.output.split())


OTHER_AGENT = "01JA0000000000000000000002"
ENV = "01JE0000000000000000000001"


class FakeLinks:
    """Answers the routes sharing a dataset or environment uses, and records each request."""

    def __init__(
        self,
        owner: str = "01JA0000000000000000000009",
        agents: tuple[int, list[dict]] = (200, []),
    ) -> None:
        """:param agents: The agent list's status and rows."""
        self.agents = agents
        self.requests: list[httpx.Request] = []
        self.item = {
            "ownerAgentId": owner,
            "sharedWith": [{"agentId": OTHER_AGENT, "name": "faq"}],
        }

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        answers = {
            ("GET", DATASET_PATH): (200, self.item),
            ("GET", f"/api/agents/{AGENT}/environments/{ENV}"): (200, self.item),
            ("GET", f"/api/agents/{AGENT}/datasets"): (
                200,
                [{"id": DATASET, "name": "faq"}],
            ),
            ("GET", f"/api/agents/{AGENT}/environments"): (
                200,
                {"items": [{"id": ENV, "name": "tickets"}], "nextCursor": None},
            ),
            ("POST", f"{DATASET_PATH}/share"): (201, DATASET_VIEW),
            ("POST", f"/api/agents/{AGENT}/environments/{ENV}/share"): (
                201,
                ENVIRONMENT_VIEW,
            ),
        }
        if request.method == "DELETE":
            return httpx.Response(204)
        status, rows = self.agents
        answers[("GET", "/api/agents")] = (
            status,
            {"items": rows, "nextCursor": None, "hasMore": False, "total": len(rows)},
        )
        status, body = answers[(request.method, request.url.path)]
        return httpx.Response(status, json=body)

    def sent(self) -> list[tuple[str, str, object]]:
        return [
            (r.method, r.url.path, json.loads(r.content) if r.content else None)
            for r in self.requests
            if r.method != "GET"
        ]


def run_links(fake: FakeLinks, monkeypatch: pytest.MonkeyPatch, *args: str) -> Result:
    """Run ``agent ARGS --agent AGENT`` against ``fake``."""

    def client(**_: object) -> ArenaClient:
        built = ArenaClient(api_key="cli-key", base_url="https://arena.test")
        built.http = httpx.Client(
            base_url="https://arena.test/api", transport=httpx.MockTransport(fake)
        )
        return built

    monkeypatch.setattr(cli_common, "ArenaClient", client)
    return CliRunner().invoke(main, ["agent", *args, "--agent", AGENT])


@pytest.mark.parametrize(
    ("args", "path"),
    [
        (("datasets", "share", "faq"), DATASET_PATH),
        (
            ("environments", "share", "tickets"),
            f"/api/agents/{AGENT}/environments/{ENV}",
        ),
    ],
)
def test_share_links_the_named_item_to_the_other_agent_under_its_new_name(
    monkeypatch: pytest.MonkeyPatch, args: tuple[str, ...], path: str
) -> None:
    fake = FakeLinks()

    result = run_links(
        fake, monkeypatch, *args, "--to", OTHER_AGENT, "--as", "shared-faq"
    )

    assert result.exit_code == 0, result.output
    assert fake.sent() == [
        ("POST", f"{path}/share", {"toAgentId": OTHER_AGENT, "name": "shared-faq"})
    ]


@pytest.mark.parametrize(
    ("args", "linked", "item"),
    [
        (("datasets", "unshare", "faq", "--yes"), AGENT, f"datasets/{DATASET}"),
        (
            ("datasets", "unshare", "faq", "--from", OTHER_AGENT, "--yes"),
            OTHER_AGENT,
            f"datasets/{DATASET}",
        ),
        (("environments", "unshare", "tickets", "--yes"), AGENT, f"environments/{ENV}"),
        (
            ("environments", "unshare", "tickets", "--from", OTHER_AGENT, "--yes"),
            OTHER_AGENT,
            f"environments/{ENV}",
        ),
    ],
)
def test_unshare_removes_this_or_the_named_agents_link(
    monkeypatch: pytest.MonkeyPatch, args: tuple[str, ...], linked: str, item: str
) -> None:
    fake = FakeLinks()

    result = run_links(fake, monkeypatch, *args)

    assert result.exit_code == 0, result.output
    assert fake.sent() == [("DELETE", f"/api/agents/{linked}/{item}/link", None)]


@pytest.mark.parametrize(
    "args", [("datasets", "unshare", "faq"), ("environments", "unshare", "tickets")]
)
def test_unshare_on_the_owner_names_from_and_the_agents_it_is_shared_with(
    monkeypatch: pytest.MonkeyPatch, args: tuple[str, ...]
) -> None:
    fake = FakeLinks(
        owner=AGENT, agents=(200, [{"id": OTHER_AGENT, "name": "support-bot"}])
    )

    result = run_links(fake, monkeypatch, *args, "--yes")

    assert result.exit_code == 2, result.output
    assert "Pass --from AGENT" in result.output
    assert "support-bot" in result.output
    assert OTHER_AGENT not in result.output
    assert fake.sent() == []


@pytest.mark.parametrize(
    "agents", [(200, []), (403, [])], ids=["not listed", "list refused"]
)
@pytest.mark.parametrize(
    "args", [("datasets", "unshare", "faq"), ("environments", "unshare", "tickets")]
)
def test_unshare_on_the_owner_shows_the_id_of_an_agent_with_no_name_to_read(
    monkeypatch: pytest.MonkeyPatch,
    args: tuple[str, ...],
    agents: tuple[int, list[dict]],
) -> None:
    fake = FakeLinks(owner=AGENT, agents=agents)

    result = run_links(fake, monkeypatch, *args, "--yes")

    assert result.exit_code == 2, result.output
    assert OTHER_AGENT in result.output
    assert fake.sent() == []


def test_share_refuses_a_dataset_name_the_agent_does_not_have(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = FakeLinks()

    result = run_links(
        fake, monkeypatch, "datasets", "share", "missing", "--to", OTHER_AGENT
    )

    assert result.exit_code != 0
    assert "No dataset found with ID or name 'missing'" in result.output
    assert fake.sent() == []


def test_an_environments_versions_say_why_training_refuses_one_as_the_api_does(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    environment = "01JE0000000000000000000001"
    refusal = "This version is still being checked, so runs can't use it yet. Try again once its check has passed."
    versions = [
        {
            **ENV_VERSION_VIEW,
            "id": "01JV2",
            "versionName": "v2",
            "checkState": "checking",
            "trainingRefusal": refusal,
        },
        {
            **ENV_VERSION_VIEW,
            "id": "01JV1",
            "versionName": "v1",
            "checkState": "passed",
            "trainingRefusal": None,
        },
    ]

    def fake(request: httpx.Request) -> httpx.Response:
        if request.url.path == f"/api/agents/{AGENT}/environments":
            items = [{"id": environment, "name": "maze"}]
            return httpx.Response(200, json={"items": items, "hasMore": False})
        one = f"/api/agents/{AGENT}/environments/{environment}"
        if request.url.path == one:
            view = {**ENVIRONMENT_VIEW, "id": environment, "name": "maze"}
            return httpx.Response(200, json=view)
        assert request.url.path == f"{one}/versions"
        return httpx.Response(200, json={"items": versions, "hasMore": False})

    def client(**_: object) -> ArenaClient:
        built = ArenaClient(api_key="cli-key", base_url="https://arena.test")
        built.http = httpx.Client(
            base_url="https://arena.test/api", transport=httpx.MockTransport(fake)
        )
        return built

    monkeypatch.setattr(cli_common, "ArenaClient", client)
    args = ["agent", "environments", "versions", "list", "maze", "--agent", AGENT]

    result = CliRunner().invoke(main, args)

    assert result.exit_code == 0, result.output
    lines = result.output.splitlines()
    assert any("v2" in line and refusal in line for line in lines), result.output
    v1 = next(line for line in lines if "v1" in line.split("\t"))
    assert "passed" in v1.lower()
    assert "Try again" not in v1


def test_creating_an_environment_version_has_no_mcp_tool_option(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sent: list[httpx.Request] = []

    def fake(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(500)

    def client(**_: object) -> ArenaClient:
        built = ArenaClient(api_key="cli-key", base_url="https://arena.test")
        built.http = httpx.Client(
            base_url="https://arena.test/api", transport=httpx.MockTransport(fake)
        )
        return built

    monkeypatch.setattr(cli_common, "ArenaClient", client)
    args = [
        "agent",
        "environments",
        "versions",
        "add",
        "maze",
        "v1",
        "--url",
        "https://env.example.com",
        "--max-turns",
        "5",
        "--mcp-tool",
        "play",
        "--agent",
        AGENT,
    ]

    result = CliRunner().invoke(main, args)

    assert result.exit_code == 2, result.output
    assert "No such option '--mcp-tool'" in result.output
    assert sent == []


def test_versions_add_files_uploads_the_directory(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """cli-terminology §4: ``environments versions add --files DIR`` (was ``versions create --source``) uploads DIR's files."""
    (tmp_path / "maze_env.py").write_text("x = 1\n")
    sent: list[httpx.Request] = []

    def fake(request: httpx.Request) -> httpx.Response:
        if request.url.path == f"/api/agents/{AGENT}/environments":
            items = [{"id": ENVIRONMENT, "name": "maze"}]
            return httpx.Response(200, json={"items": items, "hasMore": False})
        sent.append(request)
        return httpx.Response(
            201, json={**ENV_VERSION_VIEW, "id": VERSION, "versionName": "v2"}
        )

    def client(**_: object) -> ArenaClient:
        built = ArenaClient(api_key="cli-key", base_url="https://arena.test")
        built.http = httpx.Client(
            base_url="https://arena.test/api", transport=httpx.MockTransport(fake)
        )
        return built

    monkeypatch.setattr(cli_common, "ArenaClient", client)
    args = ["agent", "environments", "versions", "add", "maze", "v2"]

    result = CliRunner().invoke(
        main, [*args, "--files", str(tmp_path), "--agent", AGENT]
    )

    assert result.exit_code == 0, result.output
    assert any(
        request.method == "POST"
        and request.url.path.startswith(
            f"/api/agents/{AGENT}/environments/{ENVIRONMENT}/versions"
        )
        and b"maze_env.py" in request.content
        for request in sent
    ), [(r.method, r.url.path) for r in sent]


ENVIRONMENT = "01JE0000000000000000000001"
VERSION = "01JV0000000000000000000001"
VERSION_PATH = f"/api/agents/{AGENT}/environments/{ENVIRONMENT}/versions/{VERSION}"


def rebuild(
    monkeypatch: pytest.MonkeyPatch, answer: httpx.Response, *flags: str
) -> tuple[Result, list[httpx.Request]]:
    """Run ``versions rebuild-image maze v1`` against an Arena that answers the rebuild with *answer*."""
    sent: list[httpx.Request] = []

    def fake(request: httpx.Request) -> httpx.Response:
        if request.url.path == f"/api/agents/{AGENT}/environments":
            items = [{"id": ENVIRONMENT, "name": "maze"}]
            return httpx.Response(200, json={"items": items, "hasMore": False})
        if (
            request.url.path
            == f"/api/agents/{AGENT}/environments/{ENVIRONMENT}/versions"
        ):
            items = [{"id": VERSION, "versionName": "v1"}]
            return httpx.Response(200, json={"items": items, "hasMore": False})
        sent.append(request)
        return answer

    def client(**_: object) -> ArenaClient:
        built = ArenaClient(api_key="cli-key", base_url="https://arena.test")
        built.http = httpx.Client(
            base_url="https://arena.test/api", transport=httpx.MockTransport(fake)
        )
        return built

    monkeypatch.setattr(cli_common, "ArenaClient", client)
    args = ["agent", "environments", "versions", "rebuild-image", "maze", "v1"]
    # Promise 42: rebuild-image asks first; --yes answers.
    result = CliRunner().invoke(main, [*args, *flags, "--yes", "--agent", AGENT])
    return result, sent


def test_rebuild_image_posts_the_versions_sandbox_image_and_names_the_version(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    view = {
        **ENV_VERSION_VIEW,
        "id": VERSION,
        "environmentId": ENVIRONMENT,
        "sandboxImages": [{"compute": "acme-gpu", "state": "building"}],
    }

    result, sent = rebuild(monkeypatch, httpx.Response(202, json=view))

    assert result.exit_code == 0, result.output
    assert [(r.method, r.url.path, dict(r.url.params)) for r in sent] == [
        ("POST", f"{VERSION_PATH}/sandbox-image", {})
    ]
    assert result.stdout == (
        "Rebuilding the sandbox image for version v1.\n"
        f"Open: https://arena.test/open/{AGENT}/environment/{ENVIRONMENT}\n"
    )


def test_rebuild_image_compute_names_the_one_compute_to_build(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    view = {**ENV_VERSION_VIEW, "id": VERSION}

    result, sent = rebuild(
        monkeypatch, httpx.Response(202, json=view), "--compute", "acme-gpu"
    )

    assert result.exit_code == 0, result.output
    assert [(r.method, r.url.path, dict(r.url.params)) for r in sent] == [
        ("POST", f"{VERSION_PATH}/sandbox-image", {"compute": "acme-gpu"})
    ]


@pytest.mark.parametrize(
    ("status", "message"),
    [
        (400, "Only pip and upload versions get a sandbox image."),
        (409, "Nothing is left to build."),
        (503, "This install builds no sandbox images."),
    ],
)
def test_rebuild_image_prints_arenas_refusal(
    monkeypatch: pytest.MonkeyPatch, status: int, message: str
) -> None:
    answer = httpx.Response(status, json={"error": "refused", "description": message})

    result, _ = rebuild(monkeypatch, answer)

    assert result.exit_code != 0
    assert message in " ".join(result.output.split())


ENV_CONFIG = "eval_tasks:\n  - {question_id: 2}\ntask_split:\n  kind: benchmark\n"
VERSIONS_PATH = f"/api/agents/{AGENT}/environments/{ENVIRONMENT}/versions"


def create_version(
    monkeypatch: pytest.MonkeyPatch, *flags: str
) -> tuple[Result, list[httpx.Request]]:
    """Run ``versions create maze v1 FLAGS`` against an Arena that has env ``maze`` and creates any version."""
    sent: list[httpx.Request] = []

    def fake(request: httpx.Request) -> httpx.Response:
        if request.url.path == f"/api/agents/{AGENT}/environments":
            items = [{"id": ENVIRONMENT, "name": "maze"}]
            return httpx.Response(200, json={"items": items, "hasMore": False})
        sent.append(request)
        return httpx.Response(201, json={**ENV_VERSION_VIEW, "id": VERSION})

    def client(**_: object) -> ArenaClient:
        built = ArenaClient(api_key="cli-key", base_url="https://arena.test")
        built.http = httpx.Client(
            base_url="https://arena.test/api", transport=httpx.MockTransport(fake)
        )
        return built

    monkeypatch.setattr(cli_common, "ArenaClient", client)
    args = ["agent", "environments", "versions", "add", "maze", "v1"]
    result = CliRunner().invoke(main, [*args, *flags, "--agent", AGENT])
    return result, sent


def multipart_fields(request: httpx.Request) -> dict[str, bytes]:
    """Each part of a multipart *request*'s body by its form name."""
    head = f"Content-Type: {request.headers['content-type']}\r\n\r\n".encode()
    message = BytesParser(policy=HTTP).parsebytes(head + request.content)
    return {
        part.get_param("name", header="content-disposition"): part.get_payload(
            decode=True
        )
        for part in message.iter_parts()
    }


def source_flags(tmp_path: Path) -> list[str]:
    """Flags for an upload version from a one-file source directory."""
    source = tmp_path / "env"
    source.mkdir()
    (source / "env.py").write_text("class Env:\n    pass\n", encoding="utf-8")
    return ["--files", str(source), "--entrypoint", "env:Env", "--max-turns", "5"]


IMAGE_FLAGS = ["--image", "ghcr.io/acme/env:1", "--port", "8000", "--max-turns", "5"]


def write_env_config(tmp_path: Path) -> str:
    path = tmp_path / "env_config.yaml"
    path.write_text(ENV_CONFIG, encoding="utf-8")
    return str(path)


def test_env_config_with_source_is_sent_as_the_uploads_env_config_part(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = write_env_config(tmp_path)

    result, sent = create_version(
        monkeypatch, *source_flags(tmp_path), "--env-config", config
    )

    assert result.exit_code == 0, result.output
    [upload_request] = [r for r in sent if r.url.path == f"{VERSIONS_PATH}/upload"]
    assert multipart_fields(upload_request)["envConfig"].decode() == ENV_CONFIG


def test_env_config_with_an_image_is_sent_as_the_json_env_config_string(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = write_env_config(tmp_path)

    result, sent = create_version(monkeypatch, *IMAGE_FLAGS, "--env-config", config)

    assert result.exit_code == 0, result.output
    [create_request] = [r for r in sent if r.url.path == VERSIONS_PATH]
    assert json.loads(create_request.content)["envConfig"] == ENV_CONFIG


def test_no_env_config_flag_sends_no_env_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    image_result, image_sent = create_version(monkeypatch, *IMAGE_FLAGS)
    source_result, source_sent = create_version(monkeypatch, *source_flags(tmp_path))

    assert image_result.exit_code == 0, image_result.output
    assert source_result.exit_code == 0, source_result.output
    [create_request] = [r for r in image_sent if r.url.path == VERSIONS_PATH]
    assert "envConfig" not in json.loads(create_request.content)
    [upload_request] = [
        r for r in source_sent if r.url.path == f"{VERSIONS_PATH}/upload"
    ]
    assert "envConfig" not in multipart_fields(upload_request)


def test_env_config_path_that_does_not_exist_is_a_usage_error_with_no_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    missing = str(tmp_path / "missing.yaml")

    result, sent = create_version(monkeypatch, *IMAGE_FLAGS, "--env-config", missing)

    assert result.exit_code == 2, result.output
    assert "No such option" not in result.output
    assert sent == []


# Uploads that lose an answer: the promises of docs/design/upload-recovery.md.

KEPT = (
    f"the file may still be stored on Arena. Dataset {DATASET} was kept. "
    "Check it with 'arena agent datasets show'; if it still has no file after "
    "5 minutes, delete it and upload again."
)


@pytest.mark.parametrize(
    "faults",
    [
        [DROPPED],
        [TIMED_OUT],
        [CUT_OFF_408],
        # The client asks this many times inside one send.
        [RATE_LIMITED] * MAX_RATE_LIMIT_RETRIES,
        [GATEWAY_502],
        [GATEWAY_504],
        [NESTED_ERROR_502],
        *([answer] for answer in NOT_THE_DATASET.values()),
    ],
    ids=[
        "dropped",
        "timeout",
        "408",
        "429",
        "502",
        "504",
        "502-nested-error",
        *NOT_THE_DATASET,
    ],
)
def test_an_uncertain_put_with_no_file_is_sent_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, faults: list[Answer]
) -> None:
    fake = FakeArena("presigned", answers={"file": [*faults, None]})

    result = upload_small(fake, tmp_path, monkeypatch)

    assert fake.steps() == ["create", *["file"] * len(faults), "read", "file"]
    assert [r.content for r in fake.of("file")] == [FILE] * (len(faults) + 1)
    assert f"name: {DATASET_VIEW['name']}" in result.stdout.splitlines()
    assert result.exit_code == 0, result.output


def test_three_uncertain_sends_keep_the_dataset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, waits: list[float]
) -> None:
    fake = FakeArena("presigned", answers={"file": [TIMED_OUT]})

    result = upload_small(fake, tmp_path, monkeypatch)

    assert result.exit_code == 1
    assert fake.steps() == ["create", *["file", "read"] * 3]
    assert waits == [0.25, 0.5]
    assert f"The file upload timed out; {KEPT}" in printed(result)
    assert "No dataset was created" not in result.output


@pytest.mark.parametrize(
    ("put_failure", "read", "expect_exit"),
    [
        (GATEWAY_502, HOLDS_FILE, 0),
        (GATEWAY_502, ANSWERED_503, 1),
        (TIMED_OUT, ANSWERED_503, 1),
    ],
    ids=[
        "502-resolved-by-get",
        "502-unresolved-get-503",
        "timeout-unresolved-get-503",
    ],
)
def test_cli_single_put_uncertain_response_reads_get_and_protects_unresolved_dataset(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    put_failure: Answer,
    read: Answer,
    expect_exit: int,
) -> None:
    fake = FakeArena("presigned", answers={"file": [put_failure], "read": [read]})

    result = upload_small(fake, tmp_path, monkeypatch)

    assert result.exit_code == expect_exit, result.output
    assert fake.steps().count("file") == 1
    assert "read" in fake.steps()
    assert "delete" not in fake.steps()
    assert "No dataset was created" not in result.output


@pytest.mark.parametrize(
    "unreadable",
    [
        (503, {"error": "unavailable", "description": f"No {SIGNATURE} today."}),
        httpx.ReadTimeout(f"no answer from https://store.test/x?sig={SIGNATURE}"),
        BAD_JSON,
    ],
    ids=["get-503", "get-timeout", "get-bad-json"],
)
def test_uncertain_single_put_unresolved_get_does_not_retry_put_delete_or_leak_url(
    tmp_path: Path, waits: list[float], unreadable: Answer
) -> None:
    lost = httpx.ReadTimeout(f"no answer from https://store.test/x?sig={SIGNATURE}")
    fake = FakeArena("presigned", answers={"file": [lost], "read": [unreadable]})
    arena = Arena(client_for(fake))

    with pytest.raises(ArenaAPIError, match=DATASET) as raised:
        arena.datasets.upload(AGENT, write_file(tmp_path), name="big", kind="sft")

    assert fake.steps() == ["create", "file", "read", "read", "read"]
    assert waits == [0.25, 0.5]
    assert isinstance(raised.value, cli_datasets.UploadUnresolvedError)
    assert SIGNATURE not in all_text_of(raised.value)
    assert "cli-key" not in all_text_of(raised.value)


# One in one request, and one in parts.
BY_SEND = pytest.mark.parametrize(
    ("step", "size_limit"),
    [("file", len(FILE)), ("complete", 8)],
    ids=["small-file", "completion"],
)


@BY_SEND
@pytest.mark.parametrize(
    "errors", MALFORMED_ERRORS.values(), ids=MALFORMED_ERRORS.keys()
)
def test_a_502_with_malformed_errors_is_read_and_sent_again(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    step: str,
    size_limit: int,
    errors: object,
) -> None:
    gateway = (502, {"message": "Bad gateway", "errors": errors})
    fake = FakeArena("presigned", answers={step: [gateway, None]})

    result = upload(fake, tmp_path, monkeypatch, size_limit=size_limit)

    assert fake.steps()[-3:] == [step, "read", step]
    assert result.exit_code == 0, result.output


@BY_SEND
def test_a_dataset_that_holds_another_file_is_not_a_success(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, step: str, size_limit: int
) -> None:
    fake = FakeArena(
        "presigned", answers={step: [TIMED_OUT], "read": [HOLDS_ANOTHER_FILE]}
    )

    result = upload(fake, tmp_path, monkeypatch, size_limit=size_limit)

    assert result.exit_code == 1, result.output
    assert f"Dataset {DATASET} was kept" in printed(result)


@BY_SEND
def test_another_file_doesnt_end_the_wait_after_a_409(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, step: str, size_limit: int
) -> None:
    fake = FakeArena(
        "presigned",
        answers={step: [TIMED_OUT, CONFLICT], "read": [EMPTY, HOLDS_ANOTHER_FILE]},
    )

    result = upload(fake, tmp_path, monkeypatch, size_limit=size_limit)

    assert result.exit_code == 1, result.output
    # One read before the 409, then 12 waited ones, with or without one straight after the 409.
    assert fake.steps().count("read") in (13, 14)
    assert f"Dataset {DATASET} was kept" in printed(result)


# The limit on these reads is 12, so a file that shows up on the last one still counts.
@pytest.mark.parametrize("appears_on", [3, 12])
def test_a_409_after_an_uncertain_send_waits_for_the_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, waits: list[float], appears_on: int
) -> None:
    after_the_409 = [EMPTY] * (appears_on - 1) + [HOLDS_FILE]
    fake = FakeArena(
        "presigned",
        answers={"file": [TIMED_OUT, CONFLICT], "read": [EMPTY, *after_the_409]},
    )

    result = upload_small(fake, tmp_path, monkeypatch)

    assert fake.steps() == ["create", "file", "read", "file", *["read"] * appears_on]
    assert waits.count(5) >= appears_on - 1
    assert result.exit_code == 0, result.output


def test_a_409_after_an_uncertain_send_keeps_the_dataset_when_no_file_appears(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, waits: list[float]
) -> None:
    fake = FakeArena("presigned", answers={"file": [TIMED_OUT, CONFLICT]})

    result = upload_small(fake, tmp_path, monkeypatch)

    assert result.exit_code == 1
    assert fake.steps()[:4] == ["create", "file", "read", "file"]
    # 12 waited reads, with or without one straight after the 409.
    assert set(fake.steps()[4:]) == {"read"}
    assert len(fake.steps()[4:]) in (12, 13)
    assert waits.count(5) in (11, 12)
    assert CONFLICT_REASON in printed(result)
    assert f"Dataset {DATASET} was kept" in printed(result)


@pytest.mark.parametrize("status", [400, 404, 413, 422])
def test_a_resend_that_is_refused_with_no_file_is_not_stored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, status: int
) -> None:
    refusal = (status, {"error": "refused", "description": "Row 12 isn't valid."})
    fake = FakeArena("presigned", answers={"file": [TIMED_OUT, refusal]})

    result = upload_small(fake, tmp_path, monkeypatch)

    assert result.exit_code == 1
    assert fake.steps() == ["create", "file", "read", "file", "read", "delete"]
    assert "Row 12 isn't valid." in printed(result)
    assert "No dataset was created." in printed(result)


@pytest.mark.parametrize(
    ("resend", "second_read"),
    [
        ((401, {"error": "unauthorized", "description": "No."}), EMPTY),
        ((403, {"error": "forbidden", "description": "No."}), EMPTY),
        (ANSWERED_503, EMPTY),
        ((400, {"error": "bad_request", "description": "No."}), ANSWERED_503),
    ],
    ids=["401", "403", "answered-503", "400-but-unreadable"],
)
def test_a_resend_that_fails_otherwise_stays_unresolved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, resend: Answer, second_read: Answer
) -> None:
    fake = FakeArena(
        "presigned",
        answers={"file": [TIMED_OUT, resend], "read": [EMPTY, second_read]},
    )

    result = upload_small(fake, tmp_path, monkeypatch)

    assert result.exit_code == 1
    assert fake.steps()[:4] == ["create", "file", "read", "file"]
    assert fake.steps().count("file") == 2
    assert "delete" not in fake.steps()
    assert f"Dataset {DATASET} was kept" in printed(result)


@pytest.mark.parametrize(
    ("delivery", "fault"),
    [
        ("presigned", DROPPED),
        ("presigned", TIMED_OUT),
        ("presigned", (408, "<Error><Code>RequestTimeout</Code></Error>")),
        ("presigned", (429, "<Error><Code>SlowDown</Code></Error>")),
        ("presigned", (503, "<Error><Code>SlowDown</Code></Error>")),
        ("api", DROPPED),
        ("api", CUT_OFF_408),
        ("api", GATEWAY_502),
        ("api", ANSWERED_503),
    ],
    ids=[
        "presigned-dropped",
        "presigned-timeout",
        "presigned-408",
        "presigned-429",
        "presigned-503",
        "relayed-dropped",
        "relayed-408",
        "relayed-502",
        "relayed-answered-503",
    ],
)
def test_an_uncertain_part_is_sent_again_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, delivery: str, fault: Answer
) -> None:
    fake = FakeArena(
        delivery, answers={"part 2": [fault, fault, None]}, urls_at_start=3
    )

    result = upload(fake, tmp_path, monkeypatch)

    assert fake.steps() == [
        "create",
        "start",
        "part 1",
        "part 2",
        "part 2",
        "part 2",
        "part 3",
        "complete",
    ]
    assert [r.content for r in fake.of("part 2")] == [b"4567"] * 3
    assert len({str(r.url) for r in fake.of("part 2")}) == 1
    assert result.exit_code == 0, result.output


@pytest.mark.parametrize("delivery", ["presigned", "api"])
def test_a_part_that_fails_three_times_ends_the_upload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, delivery: str
) -> None:
    fake = FakeArena(delivery, answers={"part 2": [DROPPED]})

    result = upload(fake, tmp_path, monkeypatch)

    assert result.exit_code == 1
    assert fake.steps() == [
        "create",
        "start",
        "part 1",
        "part 2",
        "part 2",
        "part 2",
        "abort",
        "delete",
    ]


def test_lost_part_urls_answers_are_asked_for_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeArena("presigned", answers={"part-urls": [DROPPED, GATEWAY_502, None]})

    result = upload(fake, tmp_path, monkeypatch)

    assert fake.steps() == [
        "create",
        "start",
        "part 1",
        "part 2",
        *["part-urls"] * 3,
        "part 3",
        "complete",
    ]
    assert result.exit_code == 0, result.output


def test_three_lost_part_urls_answers_fail_the_part(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeArena("presigned", answers={"part-urls": [DROPPED]})

    result = upload(fake, tmp_path, monkeypatch)

    assert result.exit_code == 1
    assert fake.steps()[-5:] == [*["part-urls"] * 3, "abort", "delete"]


@pytest.mark.parametrize("expired", [EXPIRED_403, EXPIRED_400], ids=["403", "400"])
def test_an_expired_part_url_is_renewed_and_used(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, expired: Answer
) -> None:
    # Two failures after the renewal, so the part only gets through if the refusal wasn't one of its 3 sends.
    fake = FakeArena("presigned", answers={"part 2": [expired, DROPPED, DROPPED, None]})

    result = upload(fake, tmp_path, monkeypatch)

    assert fake.steps() == [
        "create",
        "start",
        "part 1",
        "part 2",
        "part-urls",
        "part 2",
        "part 2",
        "part 2",
        "part 3",
        "complete",
    ]
    renewals = [r.url.params["renewal"] for r in fake.of("part 2")]
    assert renewals == ["0", "1", "1", "1"]
    assert result.exit_code == 0, result.output


@pytest.mark.parametrize(
    ("delivery", "refusal"),
    [
        ("presigned", (400, "<Error><Code>InvalidDigest</Code></Error>")),
        ("api", (403, {"error": "forbidden", "description": "No."})),
        ("api", EXPIRED_400),
    ],
    ids=["presigned-other-400", "relayed-403", "relayed-expired-token"],
)
def test_a_refused_part_that_did_not_expire_gets_no_new_url(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, delivery: str, refusal: Answer
) -> None:
    fake = FakeArena(delivery, answers={"part 2": [refusal]})

    result = upload(fake, tmp_path, monkeypatch)

    assert result.exit_code == 1
    assert fake.steps() == ["create", "start", "part 1", "part 2", "abort", "delete"]


def test_a_url_refused_straight_after_its_renewal_fails_the_part(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeArena("presigned", answers={"part 2": [EXPIRED_403]})

    result = upload(fake, tmp_path, monkeypatch)

    assert result.exit_code == 1
    assert fake.steps() == [
        "create",
        "start",
        "part 1",
        "part 2",
        "part-urls",
        "part 2",
        "abort",
        "delete",
    ]


def test_a_url_that_expires_after_an_uncertain_send_is_renewed_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeArena(
        "presigned", answers={"part 2": [EXPIRED_403, DROPPED, EXPIRED_403, None]}
    )

    result = upload(fake, tmp_path, monkeypatch)

    assert fake.steps() == [
        "create",
        "start",
        "part 1",
        "part 2",
        "part-urls",
        "part 2",
        "part 2",
        "part-urls",
        "part 2",
        "part 3",
        "complete",
    ]
    renewals = [r.url.params["renewal"] for r in fake.of("part 2")]
    assert renewals == ["0", "1", "1", "2"]
    assert result.exit_code == 0, result.output


def test_renewing_again_doesnt_lift_the_limit_of_three_sends(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeArena("presigned", answers={"part 2": [EXPIRED_403, DROPPED] * 5})

    result = upload(fake, tmp_path, monkeypatch)

    assert result.exit_code == 1
    assert fake.steps() == [
        "create",
        "start",
        "part 1",
        *["part 2", "part-urls", "part 2"] * 3,
        "abort",
        "delete",
    ]


def test_a_renewal_is_once_per_expiry_and_covers_the_next_parts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeArena(
        "presigned",
        answers={"part 2": [EXPIRED_403, None], "part 4": [EXPIRED_403, None]},
        sizes=(4, 4, 1, 1),
        urls_at_start=4,
    )

    result = upload(fake, tmp_path, monkeypatch)

    asked = [json.loads(r.content)["partNumbers"] for r in fake.of("part-urls")]
    assert asked == [[2, 3, 4], [4]]
    used = [
        (fake.step(r), r.url.params["renewal"])
        for r in fake.requests
        if r.url.host == "store.test"
    ]
    assert used == [
        ("part 1", "0"),
        ("part 2", "0"),
        ("part 2", "1"),
        ("part 3", "1"),
        ("part 4", "1"),
        ("part 4", "2"),
    ]
    assert result.exit_code == 0, result.output


def test_a_renewal_asks_for_at_most_64_parts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeArena(
        "presigned",
        answers={"part 2": [EXPIRED_403, None], "part 66": [EXPIRED_403, None]},
        sizes=(1,) * 70,
        urls_at_start=70,
    )

    result = upload(fake, tmp_path, monkeypatch, content=b"x" * 70)

    asked = [json.loads(r.content)["partNumbers"] for r in fake.of("part-urls")]
    assert asked == [list(range(2, 66)), list(range(66, 71))]
    assert result.exit_code == 0, result.output


@pytest.mark.parametrize(
    "faults",
    [
        [TIMED_OUT],
        [CUT_OFF_408],
        [RATE_LIMITED] * MAX_RATE_LIMIT_RETRIES,
        [GATEWAY_502],
        [ANSWERED_503],
        *([answer] for answer in NOT_THE_DATASET.values()),
    ],
    ids=["timeout", "408", "429", "502", "answered-503", *NOT_THE_DATASET],
)
def test_an_uncertain_completion_with_no_file_is_sent_again_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, faults: list[Answer]
) -> None:
    fake = FakeArena("presigned", answers={"complete": [*faults, None]})

    result = upload(fake, tmp_path, monkeypatch)

    after_the_parts = fake.steps()[fake.steps().index("part 3") + 1 :]
    assert after_the_parts == [*["complete"] * len(faults), "read", "complete"]
    assert len({r.content for r in fake.of("complete")}) == 1
    assert result.exit_code == 0, result.output


def test_an_uncertain_completion_whose_file_arrived_is_a_success(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeArena(
        "presigned", answers={"complete": [TIMED_OUT], "read": [HOLDS_FILE]}
    )

    result = upload(fake, tmp_path, monkeypatch)

    assert fake.steps()[-3:] == ["part 3", "complete", "read"]
    assert result.exit_code == 0, result.output


@pytest.mark.parametrize(
    "unreadable",
    [ANSWERED_503, TIMED_OUT, BAD_JSON],
    ids=["get-503", "get-timeout", "get-bad-json"],
)
def test_an_uncertain_completion_is_not_sent_again_when_the_dataset_cant_be_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, unreadable: Answer
) -> None:
    fake = FakeArena(
        "presigned", answers={"complete": [TIMED_OUT], "read": [unreadable]}
    )

    result = upload(fake, tmp_path, monkeypatch)

    after_the_parts = fake.steps()[fake.steps().index("part 3") + 1 :]
    assert after_the_parts == ["complete", "read", "read", "read"]
    assert result.exit_code == 1
    assert f"Dataset {DATASET} was kept" in printed(result)


@pytest.mark.parametrize(
    ("answers", "completions"),
    [
        ([TIMED_OUT, CONFLICT], 2),
        ([TIMED_OUT, BAD_JSON], 3),
        ([TIMED_OUT, httpx.RemoteProtocolError("interrupted")], 3),
        ([ANSWERED_503, CONFLICT], 2),
        ([BAD_JSON], 3),
    ],
    ids=[
        "lost-then-409",
        "lost-then-malformed-json",
        "lost-then-interrupted",
        "503-then-409",
        "malformed-json",
    ],
)
def test_cli_lost_multipart_complete_never_deletes_aborts_or_replays_uploads(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    answers: list[Answer],
    completions: int,
) -> None:
    fake = FakeArena("presigned", answers={"complete": answers})

    result = upload(fake, tmp_path, monkeypatch)

    assert result.exit_code == 1
    steps = fake.steps()
    assert steps.count("complete") == completions
    assert len({r.content for r in fake.of("complete")}) == 1
    assert "delete" not in steps
    assert "abort" not in steps
    assert [steps.count(s) for s in ("start", "part 1", "part 2", "part 3")] == [1] * 4
    assert f"Dataset {DATASET} was kept" in printed(result)


@pytest.mark.parametrize("status", [400, 403, 409])
def test_a_refused_first_completion_aborts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, status: int
) -> None:
    refusal = (status, {"error": "refused", "description": "Part 2 is too small."})
    fake = FakeArena("presigned", answers={"complete": [refusal]})

    result = upload(fake, tmp_path, monkeypatch)

    assert result.exit_code == 1
    assert fake.steps().count("complete") == 1
    assert fake.steps()[-2:] == ["abort", "delete"]
    assert "Part 2 is too small." in printed(result)


def test_a_409_to_the_first_completion_is_settled_by_a_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeArena("presigned", answers={"complete": [CONFLICT]})

    upload(fake, tmp_path, monkeypatch)

    assert fake.steps()[-4:] == ["complete", "read", "abort", "delete"]


@pytest.mark.parametrize("status", [400, 404])
def test_a_repeated_completion_of_a_gone_upload_is_not_stored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, status: int
) -> None:
    gone = (status, {"error": "upload_gone", "description": "Upload u1 is gone."})
    fake = FakeArena("presigned", answers={"complete": [TIMED_OUT, gone]})

    result = upload(fake, tmp_path, monkeypatch)

    assert result.exit_code == 1
    after_the_parts = fake.steps()[fake.steps().index("part 3") + 1 :]
    assert after_the_parts[:4] == ["complete", "read", "complete", "read"]
    assert after_the_parts[-1] == "delete"
    assert "was kept" not in printed(result)


@pytest.mark.parametrize("status", [403, 413, 422])
def test_a_repeated_completion_refused_otherwise_keeps_the_dataset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, status: int
) -> None:
    refusal = (status, {"error": "refused", "description": "No."})
    fake = FakeArena("presigned", answers={"complete": [TIMED_OUT, refusal]})

    result = upload(fake, tmp_path, monkeypatch)

    assert result.exit_code == 1
    assert fake.steps().count("complete") == 2
    assert "abort" not in fake.steps()
    assert "delete" not in fake.steps()
    assert f"Dataset {DATASET} was kept" in printed(result)


def test_a_409_to_a_repeated_completion_waits_for_the_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeArena(
        "presigned",
        answers={
            "complete": [TIMED_OUT, CONFLICT],
            "read": [EMPTY, EMPTY, EMPTY, HOLDS_FILE],
        },
    )

    result = upload(fake, tmp_path, monkeypatch)

    assert fake.steps()[-6:] == ["complete", "read", "complete", *["read"] * 3]
    assert result.exit_code == 0, result.output


@pytest.mark.parametrize(
    ("step", "size_limit", "kept"),
    [("part 2", 8, False), ("file", len(FILE), True), ("complete", 8, True)],
    ids=["part", "small-file", "completion"],
)
def test_ctrl_c_keeps_a_dataset_only_when_its_file_may_be_stored(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    step: str,
    size_limit: int,
    kept: bool,
) -> None:
    fake = FakeArena("presigned", answers={step: [KeyboardInterrupt()]})

    result = upload(fake, tmp_path, monkeypatch, size_limit=size_limit)

    assert result.exit_code == 1
    assert fake.steps().count(step) == 1
    assert ("abort" in fake.steps(), "delete" in fake.steps()) == (not kept, not kept)
    assert (f"Dataset {DATASET} was kept" in printed(result)) == kept
    assert (
        "was interrupted; the file may still be stored on Arena" in printed(result)
    ) == kept


# `interrupted_wait` is the wait Ctrl-C comes in, the first being 1; at 0 it comes in a request.
@BY_SEND
@pytest.mark.parametrize(
    ("sends", "reads", "interrupted_wait"),
    [
        ([TIMED_OUT], [KeyboardInterrupt()], 0),
        ([TIMED_OUT], [EMPTY], 1),
        ([CONFLICT], [KeyboardInterrupt()], 0),
        ([TIMED_OUT, CONFLICT], [EMPTY, KeyboardInterrupt()], 0),
        ([TIMED_OUT, CONFLICT], [EMPTY], 2),
    ],
    ids=[
        "read",
        "wait-to-send-again",
        "read-after-first-409",
        "read-after-409",
        "wait-after-409",
    ],
)
def test_ctrl_c_while_settling_a_send_keeps_the_dataset(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    step: str,
    size_limit: int,
    sends: list[Answer],
    reads: list[Answer],
    interrupted_wait: int,
) -> None:
    waited: list[float] = []

    def wait(seconds: float) -> None:
        waited.append(seconds)
        if len(waited) == interrupted_wait:
            raise KeyboardInterrupt

    monkeypatch.setattr(time, "sleep", wait)
    fake = FakeArena("presigned", answers={step: sends, "read": reads})

    result = upload(fake, tmp_path, monkeypatch, size_limit=size_limit)

    assert result.exit_code == 1
    assert "abort" not in fake.steps()
    assert "delete" not in fake.steps()
    assert fake.steps().count(step) == len(sends)
    assert f"Dataset {DATASET} was kept" in printed(result)
    assert "was interrupted; the file may still be stored on Arena" in printed(result)


# Makes what stops the program: Ctrl-C, or `sys.exit` in a signal handler.
STOPS = pytest.mark.parametrize(
    "make_stop",
    [KeyboardInterrupt, lambda: SystemExit(3)],
    ids=["ctrl-c", "system-exit"],
)


# `stopped_wait` is the wait the stop comes in, the first being 1; at 0 it comes in the last request given.
@BY_SEND
@STOPS
@pytest.mark.parametrize(
    ("sends", "reads", "stopped_in", "stopped_wait"),
    [
        ([], [], "send", 0),
        ([LOST_QUOTING_A_SIGNED_URL], [], "read", 0),
        ([LOST_QUOTING_A_SIGNED_URL], [EMPTY], "wait", 1),
        ([LOST_QUOTING_A_SIGNED_URL, CONFLICT], [EMPTY], "wait", 2),
    ],
    ids=["send", "read", "wait-to-send-again", "wait-after-409"],
)
def test_a_stopped_sdk_upload_ends_as_the_stop_and_keeps_a_dataset_that_may_hold_its_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    step: str,
    size_limit: int,
    make_stop: Callable[[], BaseException],
    sends: list[Answer],
    reads: list[Answer],
    stopped_in: str,
    stopped_wait: int,
) -> None:
    stop = make_stop()
    waited: list[float] = []

    def wait(seconds: float) -> None:
        waited.append(seconds)
        if len(waited) == stopped_wait:
            raise stop

    monkeypatch.setattr(time, "sleep", wait)
    monkeypatch.setattr(cli_datasets, "SINGLE_UPLOAD_LIMIT_BYTES", size_limit)
    answers = {step: [*sends], "read": [*reads]}
    if stopped_in != "wait":
        answers[step if stopped_in == "send" else "read"].append(stop)
    fake = FakeArena("presigned", answers=answers)
    arena = Arena(client_for(fake))
    path = write_file(tmp_path)

    with pytest.raises((type(stop), ArenaAPIError)) as raised:
        arena.datasets.upload(AGENT, path, name="big", kind="sft")

    assert "abort" not in fake.steps()
    assert "delete" not in fake.steps()
    assert fake.steps().count(step) == len(answers[step])
    assert raised.value is stop
    kept = raised.value.__cause__
    assert isinstance(kept, cli_datasets.UploadUnresolvedError)
    assert kept.dataset_id == DATASET
    assert SIGNATURE not in all_text_of(raised.value)


@STOPS
@pytest.mark.parametrize("delivery", ["presigned", "api"])
def test_an_sdk_upload_stopped_in_a_part_ends_as_the_stop_and_deletes_the_dataset(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    make_stop: Callable[[], BaseException],
    delivery: str,
) -> None:
    monkeypatch.setattr(cli_datasets, "SINGLE_UPLOAD_LIMIT_BYTES", 8)
    stop = make_stop()
    fake = FakeArena(delivery, answers={"part 2": [stop]})
    arena = Arena(client_for(fake))
    path = write_file(tmp_path)

    with pytest.raises(type(stop)) as raised:
        arena.datasets.upload(AGENT, path, name="big", kind="sft")

    assert raised.value is stop
    # The dataset wasn't kept, so nothing says it was.
    assert raised.value.__cause__ is None
    assert fake.steps()[-3:] == ["part 2", "abort", "delete"]


@STOPS
@pytest.mark.parametrize("cleaning", ["abort", "delete"])
def test_a_second_ctrl_c_while_a_stopped_part_is_cleaned_up_still_stops_the_program(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    make_stop: Callable[[], BaseException],
    cleaning: str,
) -> None:
    monkeypatch.setattr(cli_datasets, "SINGLE_UPLOAD_LIMIT_BYTES", 8)
    first, second = make_stop(), KeyboardInterrupt()
    fake = FakeArena("presigned", answers={"part 2": [first], cleaning: [second]})
    arena = Arena(client_for(fake))
    path = write_file(tmp_path)

    with pytest.raises((KeyboardInterrupt, SystemExit)) as raised:
        arena.datasets.upload(AGENT, path, name="big", kind="sft")

    assert cleaning in fake.steps()
    assert raised.value in (first, second)


def test_a_dataset_whose_delete_fails_is_not_called_deleted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    refusal = (400, {"error": "refused", "description": "Row 12 isn't valid."})
    fake = FakeArena("presigned", answers={"file": [refusal], "delete": [ANSWERED_503]})

    result = upload_small(fake, tmp_path, monkeypatch)

    assert result.exit_code == 1
    assert "Row 12 isn't valid." in printed(result)
    assert "No dataset was created" not in printed(result)


@pytest.mark.parametrize(
    "failure",
    [
        httpx.ConnectError(f"can't reach https://store.test/x?sig={SIGNATURE}"),
        (400, f"<Error><Resource>/x?sig={SIGNATURE}</Resource></Error>"),
    ],
    ids=["dropped", "refused"],
)
def test_no_error_from_the_store_holds_a_signed_url(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: Answer
) -> None:
    monkeypatch.setattr(cli_datasets, "SINGLE_UPLOAD_LIMIT_BYTES", 8)
    fake = FakeArena("presigned", answers={"part 1": [failure]})
    path = write_file(tmp_path)

    with pytest.raises(Exception, match=r"\S") as raised:
        cli_datasets.upload_dataset_file(
            client_for(fake), f"agents/{AGENT}/datasets/{DATASET}", path
        )

    assert fake.steps()[-1] == "abort"
    assert SIGNATURE not in all_text_of(raised.value)


@BY_SEND
def test_an_unresolved_error_gives_the_datasets_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, step: str, size_limit: int
) -> None:
    monkeypatch.setattr(cli_datasets, "SINGLE_UPLOAD_LIMIT_BYTES", size_limit)
    fake = FakeArena("presigned", answers={step: [TIMED_OUT]})
    arena = Arena(client_for(fake))
    path = write_file(tmp_path)

    with pytest.raises(cli_datasets.UploadUnresolvedError) as raised:
        arena.datasets.upload(AGENT, path, name="big", kind="sft")

    assert raised.value.dataset_id == DATASET


@BY_SEND
@pytest.mark.parametrize(
    ("sends_before", "reads_before", "broken"),
    [
        ([], [], "send"),
        ([LOST_QUOTING_A_SIGNED_URL], [], "read"),
        ([LOST_QUOTING_A_SIGNED_URL, CONFLICT], [EMPTY], "read"),
    ],
    ids=["send", "read", "read-after-409"],
)
def test_an_unknown_error_once_the_file_was_sent_keeps_the_dataset(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    step: str,
    size_limit: int,
    sends_before: list[Answer],
    reads_before: list[Answer],
    broken: str,
) -> None:
    monkeypatch.setattr(cli_datasets, "SINGLE_UPLOAD_LIMIT_BYTES", size_limit)
    error = RuntimeError("the transport broke")
    answers = {step: [*sends_before], "read": [*reads_before]}
    answers[step if broken == "send" else "read"].append(error)
    fake = FakeArena("presigned", answers=answers)
    arena = Arena(client_for(fake))
    path = write_file(tmp_path)

    with pytest.raises(cli_datasets.UploadUnresolvedError) as raised:
        arena.datasets.upload(AGENT, path, name="big", kind="sft")

    assert raised.value.dataset_id == DATASET
    assert raised.value.__cause__ is error
    assert "abort" not in fake.steps()
    assert "delete" not in fake.steps()
    assert SIGNATURE not in all_text_of(raised.value)


@pytest.mark.parametrize("delivery", ["presigned", "api"])
def test_an_unknown_error_while_a_part_is_sent_aborts_and_deletes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, delivery: str
) -> None:
    monkeypatch.setattr(cli_datasets, "SINGLE_UPLOAD_LIMIT_BYTES", 8)
    error = RuntimeError("the transport broke")
    fake = FakeArena(delivery, answers={"part 2": [LOST_QUOTING_A_SIGNED_URL, error]})
    arena = Arena(client_for(fake))
    path = write_file(tmp_path)

    with pytest.raises(RuntimeError) as raised:
        arena.datasets.upload(AGENT, path, name="big", kind="sft")

    assert raised.value is error
    assert fake.steps()[2:] == ["part 1", "part 2", "part 2", "abort", "delete"]
    assert SIGNATURE not in all_text_of(raised.value)


def fake_with_part_url(delivery: str, url: str) -> FakeArena:
    """A fake Arena that starts each upload with one part, to PUT at ``url``."""
    fake = FakeArena(delivery)
    parts = [{"partNumber": 1, "size": len(FILE), "url": url}]
    fake.answers["start"] = [(201, {**fake.upload(), "parts": parts})]
    return fake


@pytest.mark.parametrize("delivery", ["presigned", "api"])
@pytest.mark.parametrize(
    "url",
    [
        f"https://store.test:{SIGNATURE}/big.csv",
        f"https://{SIGNATURE}\N{SNOWMAN}/big.csv",
        f"https://store.test/big.csv?signature={SIGNATURE}\n",
        f"ftp://store.test/big.csv?signature={SIGNATURE}",
    ],
    ids=["port", "host", "control-character", "scheme"],
)
def test_a_part_url_httpx_refuses_ends_the_upload_at_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    waits: list[float],
    delivery: str,
    url: str,
) -> None:
    monkeypatch.setattr(cli_datasets, "SINGLE_UPLOAD_LIMIT_BYTES", 8)
    fake = fake_with_part_url(delivery, url)
    arena = Arena(client_for(fake))
    path = write_file(tmp_path)

    with pytest.raises(ArenaAPIError) as raised:
        arena.datasets.upload(AGENT, path, name="big", kind="sft")

    assert fake.steps() == ["create", "start", "abort", "delete"]
    # httpx refuses the URL before it sends anything, so a second attempt would show only as a wait.
    assert waits == []
    assert SIGNATURE not in all_text_of(raised.value)
    assert "store.test" not in all_text_of(raised.value)


# httpx accepts these URLs. Looking up a bad label fails with a UnicodeEncodeError that holds the host,
# and a URL without a host is taken as a path on the client's own base URL, which is Arena.
@pytest.mark.parametrize(
    "host",
    [".store.test", f"{'a' * 64}.store.test", ""],
    ids=["empty-label", "long-label", "no-host"],
)
def test_a_store_host_that_cant_be_looked_up_ends_the_upload_at_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, waits: list[float], host: str
) -> None:
    monkeypatch.setattr(cli_datasets, "SINGLE_UPLOAD_LIMIT_BYTES", 8)
    fake = fake_with_part_url("presigned", f"https://{host}/big.csv?s={SIGNATURE}")
    tried: list[str] = []

    def look_up(request: httpx.Request) -> httpx.Response:
        if request.url.host == host:
            tried.append(host)
            # What a socket does first with a host, without the network.
            host.encode("idna")
        return fake(request)

    arena = Arena(client_for(look_up))
    path = write_file(tmp_path)

    with pytest.raises(ArenaAPIError) as raised:
        arena.datasets.upload(AGENT, path, name="big", kind="sft")

    # None when the client checks the host before it sends.
    assert len(tried) <= 1
    assert fake.steps() == ["create", "start", "abort", "delete"]
    assert waits == []
    assert SIGNATURE not in all_text_of(raised.value)
    assert "store.test" not in all_text_of(raised.value)


@pytest.mark.parametrize(
    "url",
    ["x?s=1", "https://elsewhere.test/x?s=1", "//elsewhere.test/x?s=1"],
    ids=["no-leading-slash", "another-host", "another-host-without-scheme"],
)
def test_a_relayed_part_url_takes_no_credentials_to_another_host(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, url: str
) -> None:
    monkeypatch.setattr(cli_datasets, "SINGLE_UPLOAD_LIMIT_BYTES", 8)
    fake = fake_with_part_url("api", url)
    client = client_for(fake)
    client.http.cookies.set("session", "arena-session")
    path = write_file(tmp_path)

    # Whether the part is refused isn't this test's concern.
    with suppress(ArenaAPIError):
        Arena(client).datasets.upload(AGENT, path, name="big", kind="sft")

    credentials = {"Authorization", "Cookie"}
    carried = [
        (r.url.host, {name for name in credentials if name in r.headers})
        for r in fake.requests
    ]
    # The client does send both, so their absence elsewhere means something.
    assert carried[0] == ("arena.test", credentials)
    assert [
        (host, sent) for host, sent in carried if host != "arena.test" and sent
    ] == []


def test_the_sdk_keeps_a_dataset_whose_completion_is_unresolved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli_datasets, "SINGLE_UPLOAD_LIMIT_BYTES", 8)
    fake = FakeArena("presigned", answers={"complete": [TIMED_OUT]})
    arena = Arena(client_for(fake))
    path = write_file(tmp_path)

    with pytest.raises(ArenaAPIError, match=DATASET) as raised:
        arena.datasets.upload(AGENT, path, name="big", kind="sft")

    assert fake.steps().count("complete") == 3
    assert "abort" not in fake.steps()
    assert "delete" not in fake.steps()
    assert isinstance(raised.value, cli_datasets.UploadUnresolvedError)


@pytest.mark.parametrize(
    ("steps", "size_limit"),
    [(["file"], len(FILE)), (["part 1", "part 2", "part 3", "complete"], 8)],
    ids=["small-file", "relayed-parts-and-completion"],
)
def test_slow_answers_are_waited_for(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, steps: list[str], size_limit: int
) -> None:
    fake = FakeArena("api")

    result = upload(fake, tmp_path, monkeypatch, size_limit=size_limit)

    waited = {
        step: request.extensions["timeout"]["read"]
        for step in steps
        for request in fake.of(step)
    }
    assert list(waited) == steps
    assert all(seconds >= 75 for seconds in waited.values()), waited
    assert result.exit_code == 0, result.output


# AF14.440 P5 and AF14.970: a live dataset's rows and preview say how many
# conversations were left out, and why, in words whose noun agrees with the count.

LIVE_PREVIEW = {"file": "live", "rows": [], "split": []}
LIVE_ROWS = {"rows": [], "total": 0, "scanned": 0, "nextCursor": None}
LIVE_PAGES = pytest.mark.parametrize(
    ("route", "page"),
    [("preview", LIVE_PREVIEW), ("rows", LIVE_ROWS)],
    ids=["preview", "rows"],
)


def run_live(
    monkeypatch: pytest.MonkeyPatch, route: str, body: dict, *flags: str
) -> Result:
    """Run ``agent datasets ROUTE traffic`` against an Arena whose dataset ``traffic`` answers ``route`` with ``body``."""

    def fake(request: httpx.Request) -> httpx.Response:
        if request.url.path == f"/api/agents/{AGENT}/datasets":
            return httpx.Response(200, json=[{"id": DATASET, "name": "traffic"}])
        if request.url.path == DATASET_PATH:
            return httpx.Response(200, json={**DATASET_VIEW, "name": "traffic"})
        assert request.url.path == f"{DATASET_PATH}/{route}"
        return httpx.Response(200, json=body)

    def client(**_: object) -> ArenaClient:
        built = ArenaClient(api_key="cli-key", base_url="https://arena.test")
        built.http = httpx.Client(
            base_url="https://arena.test/api", transport=httpx.MockTransport(fake)
        )
        return built

    monkeypatch.setattr(cli_common, "ArenaClient", client)
    return CliRunner().invoke(
        main, [*flags, "agent", "datasets", route, "traffic", "--agent", AGENT]
    )


def left_out_lines(
    monkeypatch: pytest.MonkeyPatch, route: str, page: dict, left_out: dict[str, int]
) -> list[str]:
    """The stderr lines of a live ``route`` whose page left out ``left_out``, once stdout has no such line."""
    result = run_live(monkeypatch, route, {**page, "skippedByReason": left_out})
    assert result.exit_code == 0, result.output
    assert "Omitted:" not in result.stdout
    return [line.strip() for line in result.stderr.splitlines()]


@LIVE_PAGES
def test_one_left_out_conversation_and_one_side_call_are_singular(
    monkeypatch: pytest.MonkeyPatch, route: str, page: dict
) -> None:
    lines = left_out_lines(monkeypatch, route, page, {"no_content": 1, "side_call": 1})

    assert "Omitted: 1 conversation with no usable reply" in lines
    assert "Omitted: 1 side call generated internally by the agent harness" in lines
    output = "\n".join(lines)
    assert "1 conversations" not in output
    assert "1 side calls" not in output


@LIVE_PAGES
def test_many_left_out_conversations_and_side_calls_are_plural(
    monkeypatch: pytest.MonkeyPatch, route: str, page: dict
) -> None:
    lines = left_out_lines(monkeypatch, route, page, {"no_content": 11, "side_call": 7})

    assert "Omitted: 11 conversations with no usable reply" in lines
    assert "Omitted: 7 side calls generated internally by the agent harness" in lines


@LIVE_PAGES
def test_each_known_left_out_reason_reads_as_a_phrase(
    monkeypatch: pytest.MonkeyPatch, route: str, page: dict
) -> None:
    lines = left_out_lines(
        monkeypatch,
        route,
        page,
        {"error_or_cancelled": 1, "invalid": 2, "with_images": 1},
    )

    assert "Omitted: 1 conversation that ended in an error or cancellation" in lines
    assert (
        "Omitted: 2 conversations that could not be parsed as a conversation" in lines
    )
    assert "Omitted: 1 conversation containing images" in lines


@LIVE_PAGES
@pytest.mark.parametrize(
    ("count", "line"),
    [
        (1, "Omitted: 1 conversation (new_reason)"),
        (1234, "Omitted: 1,234 conversations (new_reason)"),
    ],
    ids=["singular", "plural"],
)
def test_an_unknown_left_out_reason_keeps_its_code(
    monkeypatch: pytest.MonkeyPatch, route: str, page: dict, count: int, line: str
) -> None:
    lines = left_out_lines(monkeypatch, route, page, {"new_reason": count})

    assert line in lines


@pytest.mark.parametrize("redirect", [True, False], ids=["redirect", "disconnect"])
def test_sdk_detailed_http_logging_never_records_a_signed_link(
    caplog: pytest.LogCaptureFixture, redirect: bool
) -> None:
    sent: list[str] = []

    class Store(BaseHTTPRequestHandler):
        def do_PUT(self) -> None:
            self.rfile.read(int(self.headers["Content-Length"]))
            sent.append(self.path)
            if redirect:
                self.send_response_only(307)
                self.send_header("Location", self.path)
                self.end_headers()

    with HTTPServer(("127.0.0.1", 0), Store) as server:
        url = f"http://127.0.0.1:{server.server_port}/part?X-Amz-Signature={SIGNATURE}"
        thread = threading.Thread(target=server.serve_forever, args=(0.01,))
        thread.start()
        try:
            caplog.set_level(logging.DEBUG, logger="httpcore")
            caplog.set_level(logging.DEBUG, logger="httpx")
            with ArenaClient(
                api_key="test-key", base_url="https://arena.test"
            ) as client:
                if redirect:
                    assert put_presigned(client, url, FILE, 5).status_code == 307
                else:
                    with pytest.raises(
                        ArenaAPIError, match="Could not reach upload storage"
                    ):
                        put_presigned(client, url, FILE, 5)
        finally:
            server.shutdown()
            thread.join()

    assert sent == [f"/part?X-Amz-Signature={SIGNATURE}"]
    assert any(record.name.startswith("httpcore.") for record in caplog.records)
    for record in caplog.records:
        assert SIGNATURE not in f"{record.getMessage()} {vars(record)!r}"


@pytest.mark.parametrize("renew", [False, True], ids=["first-url", "renewed-url"])
def test_sdk_detailed_http_logging_omits_first_and_renewed_part_urls(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    renew: bool,
) -> None:
    monkeypatch.setattr(cli_datasets, "SINGLE_UPLOAD_LIMIT_BYTES", 8)
    fake = FakeArena(
        "presigned", answers={"part 1": [EXPIRED_403, None]} if renew else None
    )
    with client_for(fake) as client:
        for logger in ("httpx", "httpcore", "urllib3"):
            caplog.set_level(logging.DEBUG, logger=logger)
        Arena(client).datasets.upload(
            AGENT, write_file(tmp_path), name="big", kind="sft"
        )

    sent = fake.of("part 1")
    assert len(sent) == (2 if renew else 1)
    assert all(SIGNATURE in str(request.url) for request in sent)
    for record in caplog.records:
        text = f"{record.getMessage()} {vars(record)!r}"
        assert SIGNATURE not in text
        assert "https://store.test/big.csv?" not in text


@pytest.mark.parametrize("entry", ["cli", "sdk"])
@pytest.mark.parametrize("delivery", ["presigned", "api"])
@pytest.mark.parametrize("seconds", [30, 120])
def test_part_limits_allow_75_seconds_without_shortening_a_longer_wait(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    entry: str,
    delivery: str,
    seconds: int,
) -> None:
    size = 64 * 1024 * 1024
    fake = FakeArena(delivery, sizes=(size,))
    file = tmp_path / "big.csv"
    with file.open("wb") as handle:
        handle.truncate(size)
    with ArenaClient(
        api_key="cli-key", base_url="https://arena.test", timeout=seconds
    ) as client:
        use_transport(client, fake)
        if entry == "cli":
            monkeypatch.setattr(cli_common, "ArenaClient", lambda **_: client)
            args = ["agent", "datasets", "upload", str(file), "--name", "big"]
            result = CliRunner().invoke(
                main, [*args, "--kind", "sft", "--agent", AGENT]
            )
            assert result.exit_code == 0, result.output
        else:
            Arena(client).datasets.upload(AGENT, file, name="big", kind="sft")

    assert fake.steps() == ["create", "start", "part 1", "complete"]
    [part] = fake.of("part 1")
    assert len(part.content) == size
    limits = part.extensions["timeout"]
    assert limits["write"] == max(75, seconds)
    assert limits["read"] == max(75, seconds)
    for step in ("create", "start"):
        [request] = fake.of(step)
        assert request.extensions["timeout"]["write"] == seconds
        assert request.extensions["timeout"]["read"] == seconds
