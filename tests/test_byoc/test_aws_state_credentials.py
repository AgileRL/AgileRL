# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""The AWS Terraform state user keeps one access key, however many folders run
``arena clusters create`` or ``destroy`` for the cluster, and a new key is used
only once AWS accepts it steadily in the cluster's region.
"""

from __future__ import annotations

import json
import subprocess
import time
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path

import click
import pytest

from agilerl.byoc.provisioning.providers.aws import terraform as aws_terraform
from agilerl.byoc.provisioning.providers.aws.terraform import (
    ensure_terraform_state_credentials,
    provision_tfstate_user,
)
from agilerl.byoc.provisioning.spec import ClusterSpec

from .test_provisioned_cluster_spec import AWS_SPEC

SPEC = ClusterSpec.from_dict(AWS_SPEC)
USER = f"{SPEC.name}-tfstate"
REFUSED = (
    "An error occurred (InvalidClientTokenId) when calling the GetCallerIdentity "
    "operation: The security token included in the request is invalid."
)


@dataclass(frozen=True)
class KeyCheck:
    """One ``aws sts get-caller-identity``: whose key, in which region, and when."""

    key: str | None
    region: str | None
    at: float


@dataclass
class FakeIam:
    """IAM as the AWS CLI shows it, holding at most two keys per user as AWS does."""

    keys: dict[str, list[str]] = field(default_factory=dict)
    minted: int = 0
    # The key checks AWS refuses, counted from 1.
    refused: set[int] = field(default_factory=set)
    checks: list[KeyCheck] = field(default_factory=list)
    now: float = 0

    def wait(self, seconds: float) -> None:
        """Stand in for ``time.sleep``: only the fake's clock moves."""
        self.now += seconds

    def __call__(
        self, argv: list[str], env: dict[str, str] | None = None, **_: object
    ) -> subprocess.CompletedProcess:
        args = argv[1:]
        options = dict(zip(args[2::2], args[3::2], strict=False))
        user = options.get("--user-name", "")
        command = args[:2]
        if command == ["sts", "get-caller-identity"]:
            key = (env or {}).get("AWS_ACCESS_KEY_ID")
            self.checks.append(KeyCheck(key, options.get("--region"), self.now))
            if len(self.checks) in self.refused:
                return self._fail(REFUSED)
            return self._ok({"Arn": f"arn:aws:iam::123456789012:user/{USER}"})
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
    monkeypatch.setattr(time, "sleep", lambda _seconds: None)


@pytest.fixture
def iam(monkeypatch: pytest.MonkeyPatch, aws_cli: None) -> FakeIam:
    """IAM with no users, on a clock that the code's own waits move."""
    fake = FakeIam()
    monkeypatch.setattr(time, "sleep", fake.wait)
    return fake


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


def test_a_new_key_is_checked_in_the_clusters_region(iam: FakeIam) -> None:
    credentials = provision_tfstate_user(SPEC, run=iam)

    assert {(check.key, check.region) for check in iam.checks} == {
        (credentials.access_key_id, "eu-west-2")
    }


@pytest.mark.parametrize(
    ("refused", "checks"),
    [
        (set(), 5),
        ({1, 2, 3}, 8),
        ({5}, 10),
        ({2, 4}, 9),
        (set(range(1, 41)), 45),
    ],
    ids=[
        "never refused",
        "refused at first",
        "refused after four in a row",
        "refused now and then",
        "accepted by the last five checks",
    ],
)
def test_a_new_key_is_used_once_aws_accepts_it_five_times_in_a_row(
    iam: FakeIam, refused: set[int], checks: int
) -> None:
    iam.refused = refused

    provision_tfstate_user(SPEC, run=iam)

    assert len(iam.checks) == checks


def test_the_checks_of_a_new_key_are_two_seconds_apart(iam: FakeIam) -> None:
    iam.refused = {2}

    provision_tfstate_user(SPEC, run=iam)

    times = [check.at for check in iam.checks]
    gaps = [later - earlier for earlier, later in pairwise(times)]
    assert gaps == [2] * 6


@pytest.mark.parametrize(
    "refused",
    [
        set(range(1, 46)),
        set(range(5, 46, 5)),
        {*range(5, 41, 5), 41},
    ],
    ids=[
        "never accepted",
        "never five in a row",
        "four in a row when the checks run out",
    ],
)
def test_a_new_key_aws_does_not_accept_in_45_checks_stops_with_awss_words(
    iam: FakeIam, refused: set[int]
) -> None:
    iam.refused = refused

    with pytest.raises(click.ClickException) as stopped:
        provision_tfstate_user(SPEC, run=iam)

    assert stopped.value.message == (
        f"New Terraform state access key was not accepted by AWS. {REFUSED}"
    )
    assert len(iam.checks) == 45


def test_a_saved_key_is_used_without_a_check(iam: FakeIam, tmp_path: Path) -> None:
    ensure_terraform_state_credentials(SPEC, tmp_path / "terraform", run=iam)
    iam.checks.clear()

    ensure_terraform_state_credentials(SPEC, tmp_path / "terraform", run=iam)

    assert iam.checks == []
