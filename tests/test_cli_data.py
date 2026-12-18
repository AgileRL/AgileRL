# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""The ``--judge-*`` flags of ``agent rubrics create`` become one JudgeChoice, or are refused, and ``agent datasets upload`` sends a large file in parts."""

from __future__ import annotations

import json
from collections.abc import Callable
from email.parser import BytesParser
from email.policy import HTTP
from pathlib import Path

import click
import httpx
import pytest
from click.testing import CliRunner, Result

from agilerl import cli_common, cli_datasets
from agilerl.cli import main
from agilerl.cli_data import judge_choice
from agilerl.client import ArenaClient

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
        ((None, "openai", None, "KEY", NO_LIMITS), "need --judge-model"),
        ((None, None, None, None, NO_LIMITS, "us-east-1"), "need --judge-model"),
        (("m", None, None, None, NO_LIMITS, "us-east-1"), "need --judge-provider"),
        (("m", "bedrock", None, None, NO_LIMITS), "needs --judge-region"),
        (("m", "bedrock", None, "KEY", NO_LIMITS, "us-east-1"), "needs --judge-region"),
        (("m", "vertex", None, None, NO_LIMITS), "needs --judge-region"),
        (
            ("m", "openai", None, "KEY", NO_LIMITS, "us-east-1"),
            "for a bedrock or vertex judge only",
        ),
        (
            (None, None, None, None, {**NO_LIMITS, "max_output_tokens": 512}),
            "need --judge-model",
        ),
        (("m", None, None, "KEY", NO_LIMITS), "need --judge-provider"),
        (("m", None, "https://x.test", None, NO_LIMITS), "need --judge-provider"),
        (("m", "openai", None, None, NO_LIMITS), "needs --judge-key-secret"),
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


class FakeArena:
    """Answers the routes a dataset upload uses, as Arena does, and records each request.

    The file goes in parts of 4 bytes; the start gives URLs for the first two
    and ``part-urls`` the third's.
    """

    def __init__(self, delivery: str, failing_part: int | None = None) -> None:
        self.delivery = delivery
        self.failing_part = failing_part
        self.requests: list[httpx.Request] = []

    def part_url(self, number: int) -> str:
        if self.delivery == "api":
            return f"{DATASET_PATH}/uploads/parts/{number}?uploadId=u1&fileName=big.csv"
        return f"https://store.test/big.csv?partNumber={number}&signature=s"

    def upload(self) -> dict[str, object]:
        sizes = [4, 4, 2]
        parts = [
            {"partNumber": number, "size": size, "url": self.part_url(number)}
            for number, size in enumerate(sizes, start=1)
        ]
        del parts[2]["url"]
        return {
            "uploadId": "u1",
            "fileName": "big.csv",
            "partSize": 4,
            "partDelivery": self.delivery,
            "parts": parts,
            "expiresAt": None,
        }

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if request.method == "PUT":
            return self.put_part(request)
        answers = {
            ("POST", f"/api/agents/{AGENT}/datasets"): (201, {"id": DATASET}),
            ("POST", f"{DATASET_PATH}/uploads"): (201, self.upload()),
            ("POST", f"{DATASET_PATH}/uploads/part-urls"): (
                200,
                {"parts": [{"partNumber": 3, "size": 2, "url": self.part_url(3)}]},
            ),
            ("POST", f"{DATASET_PATH}/uploads/complete"): (
                200,
                {"id": DATASET, "fileName": "big.csv"},
            ),
            ("POST", f"{DATASET_PATH}/uploads/abort"): (204, None),
            ("DELETE", DATASET_PATH): (202, {"id": DATASET}),
        }
        status, body = answers[(request.method, request.url.path)]
        return httpx.Response(status, json=body)

    def put_part(self, request: httpx.Request) -> httpx.Response:
        if self.delivery == "api":
            number = int(request.url.path.rsplit("/", 1)[1])
        else:
            number = int(request.url.params["partNumber"])
        if number == self.failing_part:
            return httpx.Response(500)
        return httpx.Response(200, headers={"ETag": f'"etag-{number}"'})

    def sent(self) -> list[tuple[str, str]]:
        return [(r.method, f"{r.url.host}{r.url.path}") for r in self.requests]


def upload(
    fake: Callable[[httpx.Request], httpx.Response],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    size_limit: int = 8,
) -> Result:
    """Run ``agent datasets upload`` of a 10-byte file against ``fake``, with a ``size_limit``-byte single-request limit."""

    def client(**_: object) -> ArenaClient:
        built = ArenaClient(api_key="cli-key", base_url="https://arena.test")
        built.http = httpx.Client(
            base_url="https://arena.test/api", transport=httpx.MockTransport(fake)
        )
        return built

    monkeypatch.setattr(cli_common, "ArenaClient", client)
    monkeypatch.setattr(cli_datasets, "SINGLE_UPLOAD_LIMIT_BYTES", size_limit)
    path = tmp_path / "big.csv"
    path.write_bytes(FILE)
    args = ["agent", "datasets", "upload", str(path), "--name", "big", "--kind", "sft"]
    return CliRunner().invoke(main, [*args, "--agent", AGENT])


class TestDatasetUpload:
    def test_a_file_over_the_limit_goes_in_parts_straight_to_the_store(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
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
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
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
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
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
        assert "The store refused a part: HTTP 500." in result.output
        assert f"Deleted dataset {DATASET}" in result.output

    def test_a_file_within_the_limit_goes_in_one_request(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake = FakeArena("presigned")

        def single(request: httpx.Request) -> httpx.Response:
            if request.url.path == f"{DATASET_PATH}/file":
                fake.requests.append(request)
                return httpx.Response(200, json={"id": DATASET, "fileName": "big.csv"})
            return fake(request)

        result = upload(single, tmp_path, monkeypatch, size_limit=len(FILE))

        assert result.exit_code == 0, result.output
        assert fake.sent() == [
            ("POST", f"arena.test/api/agents/{AGENT}/datasets"),
            ("PUT", f"arena.test{DATASET_PATH}/file"),
        ]
        assert fake.requests[-1].content == FILE

    def test_a_refused_create_prints_the_apis_reason_and_sends_no_file(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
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

    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        answers = {
            ("GET", f"/api/agents/{AGENT}/datasets"): (
                200,
                [{"id": DATASET, "name": "faq"}],
            ),
            ("GET", f"/api/agents/{AGENT}/environments"): (
                200,
                {"items": [{"id": ENV, "name": "tickets"}], "nextCursor": None},
            ),
            ("POST", f"{DATASET_PATH}/share"): (201, {"id": DATASET}),
            ("POST", f"/api/agents/{AGENT}/environments/{ENV}/share"): (
                201,
                {"id": ENV},
            ),
        }
        if request.method == "DELETE":
            return httpx.Response(204)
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


def test_share_refuses_a_dataset_name_the_agent_does_not_have(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = FakeLinks()

    result = run_links(
        fake, monkeypatch, "datasets", "share", "missing", "--to", OTHER_AGENT
    )

    assert result.exit_code != 0
    assert "No dataset is named or numbered 'missing'" in result.output
    assert fake.sent() == []


def test_an_environments_versions_say_why_training_refuses_one_as_the_api_does(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    environment = "01JE0000000000000000000001"
    refusal = "This version is still being checked, so runs can't use it yet. Try again once its check has passed."
    versions = [
        {
            "id": "01JV2",
            "versionName": "v2",
            "checkState": "checking",
            "trainingRefusal": refusal,
        },
        {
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
        assert (
            request.url.path
            == f"/api/agents/{AGENT}/environments/{environment}/versions"
        )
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
    assert any("trainingRefusal" in line for line in lines), result.output
    assert any("v2" in line and refusal in line for line in lines), result.output
    v1 = next(line for line in lines if " v1 " in line)
    assert "passed" in v1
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
            201, json={"id": VERSION, "versionName": "v2", "phase": "Pending"}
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


def test_rebuild_image_posts_the_versions_sandbox_image_and_prints_its_view(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    view = {
        "id": VERSION,
        "versionName": "v1",
        "sandboxImages": [{"compute": "acme-gpu", "state": "building"}],
    }

    result, sent = rebuild(monkeypatch, httpx.Response(202, json=view))

    assert result.exit_code == 0, result.output
    assert [(r.method, r.url.path, dict(r.url.params)) for r in sent] == [
        ("POST", f"{VERSION_PATH}/sandbox-image", {})
    ]
    assert "building" in result.output


def test_rebuild_image_compute_names_the_one_compute_to_build(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    view = {"id": VERSION, "versionName": "v1", "sandboxImages": []}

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
        return httpx.Response(201, json={"id": VERSION, "versionName": "v1"})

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
