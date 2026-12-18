# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""The AWS Terraform state user keeps one access key, however many folders run
``arena clusters create`` or ``destroy`` for the cluster.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from agilerl.byoc.provisioning.providers.aws import terraform as aws_terraform
from agilerl.byoc.provisioning.providers.aws.terraform import (
    ensure_terraform_state_credentials,
)
from agilerl.byoc.provisioning.spec import ClusterSpec

from .test_provisioned_cluster_spec import AWS_SPEC

SPEC = ClusterSpec.from_dict(AWS_SPEC)
USER = f"{SPEC.name}-tfstate"


@dataclass
class FakeIam:
    """IAM as the AWS CLI shows it, holding at most two keys per user as AWS does."""

    keys: dict[str, list[str]] = field(default_factory=dict)
    minted: int = 0

    def __call__(self, argv: list[str], **_: object) -> subprocess.CompletedProcess:
        args = argv[1:]
        options = dict(zip(args[2::2], args[3::2], strict=False))
        user = options.get("--user-name", "")
        command = args[:2]
        if command == ["sts", "get-caller-identity"]:
            return self._ok({})
        if command == ["iam", "get-user"]:
            if user in self.keys:
                return self._ok({"User": {"UserName": user}})
            return self._fail("An error occurred (NoSuchEntity)")
        if command == ["iam", "create-user"]:
            self.keys[user] = []
            return self._ok({"User": {"UserName": user}})
        if command == ["iam", "put-user-policy"]:
            return self._ok({})
        if command == ["iam", "list-access-keys"]:
            return self._ok(
                {
                    "AccessKeyMetadata": [
                        # Listed newest first, so order comes from CreateDate.
                        {
                            "AccessKeyId": key,
                            "CreateDate": f"2026-12-08T00:00:{key[4:]:0>2}Z",
                        }
                        for key in reversed(self.keys[user])
                    ]
                }
            )
        if command == ["iam", "delete-access-key"]:
            self.keys[user].remove(options["--access-key-id"])
            return self._ok({})
        if command == ["iam", "create-access-key"]:
            if len(self.keys[user]) >= 2:
                return self._fail(
                    "LimitExceeded: Cannot exceed quota for AccessKeysPerUser: 2"
                )
            self.minted += 1
            key_id = f"AKIA{self.minted}"
            self.keys[user].append(key_id)
            return self._ok(
                {"AccessKey": {"AccessKeyId": key_id, "SecretAccessKey": "secret"}}
            )
        msg = f"unexpected aws call: {args}"
        raise AssertionError(msg)

    @staticmethod
    def _ok(payload: object) -> subprocess.CompletedProcess:
        return subprocess.CompletedProcess([], 0, stdout=json.dumps(payload), stderr="")

    @staticmethod
    def _fail(stderr: str) -> subprocess.CompletedProcess:
        return subprocess.CompletedProcess([], 254, stdout="", stderr=stderr)


@pytest.fixture(autouse=True)
def aws_cli(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(aws_terraform, "resolve_aws_executable", lambda: "aws")


def test_runs_from_new_folders_keep_the_newest_key_and_never_hit_the_limit(
    tmp_path: Path,
) -> None:
    iam = FakeIam()

    for folder in ("first", "second", "third", "fourth"):
        ensure_terraform_state_credentials(
            SPEC, tmp_path / folder / "terraform", run=iam
        )

    assert iam.keys[USER] == ["AKIA3", "AKIA4"]


def test_a_folder_keeps_its_saved_key_while_iam_has_it(tmp_path: Path) -> None:
    iam = FakeIam()
    state_dir = tmp_path / "terraform"
    saved = ensure_terraform_state_credentials(SPEC, state_dir, run=iam)

    again = ensure_terraform_state_credentials(SPEC, state_dir, run=iam)

    assert again == saved
    assert iam.minted == 1


def test_a_folder_whose_key_was_deleted_gets_a_new_one(tmp_path: Path) -> None:
    iam = FakeIam()
    first = tmp_path / "first" / "terraform"
    ensure_terraform_state_credentials(SPEC, first, run=iam)
    for folder in ("second", "third"):
        ensure_terraform_state_credentials(
            SPEC, tmp_path / folder / "terraform", run=iam
        )

    renewed = ensure_terraform_state_credentials(SPEC, first, run=iam)

    assert iam.keys[USER] == ["AKIA3", renewed.access_key_id]
