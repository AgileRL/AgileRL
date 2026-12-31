# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""The AWS Terraform state user keeps one access key, however many folders run
``arena clusters create`` or ``destroy`` for the cluster, and a new key is used
only once AWS accepts it steadily in the cluster's region, whatever AWS sign-in the
shell holds. Nebius state opens with a key in the same variables. The provisioner's
key, in the ``byoc`` profile, has no old session token beside it either.
"""

from __future__ import annotations

import configparser
import json
import os
import subprocess
import time
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path

import click
import pytest

from agilerl.byoc.provisioning.environment import access_key_environ
from agilerl.byoc.provisioning.providers.aws import terraform as aws_terraform
from agilerl.byoc.provisioning.providers.aws.provisioner import bootstrap_provisioner
from agilerl.byoc.provisioning.providers.aws.terraform import (
    ensure_terraform_state_credentials,
    provision_tfstate_user,
)
from agilerl.byoc.provisioning.spec import ClusterSpec

from .nebius_world import World
from .test_provisioned_cluster_spec import AWS_SPEC

SPEC = ClusterSpec.from_dict(AWS_SPEC)
USER = f"{SPEC.name}-tfstate"
REFUSED = (
    "An error occurred (InvalidClientTokenId) when calling the GetCallerIdentity "
    "operation: The security token included in the request is invalid."
)
# What the AWS CLI reads a temporary sign-in's session from: its token, by the name of
# today and an older one, and when it ends. This one has ended.
CALLER_SESSION = {
    "AWS_SESSION_TOKEN": "caller-token",
    "AWS_SECURITY_TOKEN": "caller-token",
    "AWS_CREDENTIAL_EXPIRATION": "2020-01-01T00:00:00Z",
}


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
            signed = os.environ if env is None else env
            key = signed.get("AWS_ACCESS_KEY_ID")
            self.checks.append(KeyCheck(key, options.get("--region"), self.now))
            # A user's own key has no session, so AWS refuses it with one.
            if len(self.checks) in self.refused or any(
                signed.get(name) for name in CALLER_SESSION
            ):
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
                            "Status": "Active",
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
                {
                    "AccessKey": {
                        "AccessKeyId": key_id,
                        "SecretAccessKey": f"hidden-{key_id}",
                    }
                }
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
    for name in CALLER_SESSION:
        monkeypatch.delenv(name, raising=False)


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


@pytest.mark.parametrize("variable", CALLER_SESSION)
def test_a_new_key_is_accepted_while_the_shell_holds_temporary_credentials(
    iam: FakeIam, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, variable: str
) -> None:
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "ASIACALLER")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "caller-secret")
    monkeypatch.setenv(variable, CALLER_SESSION[variable])

    credentials = ensure_terraform_state_credentials(
        SPEC, tmp_path / "terraform", run=iam
    )

    assert iam.keys[USER] == [credentials.access_key_id]


def test_a_saved_key_is_used_without_a_check(iam: FakeIam, tmp_path: Path) -> None:
    ensure_terraform_state_credentials(SPEC, tmp_path / "terraform", run=iam)
    iam.checks.clear()

    ensure_terraform_state_credentials(SPEC, tmp_path / "terraform", run=iam)

    assert iam.checks == []


def test_a_nebius_cluster_is_created_while_the_shell_holds_an_aws_session_token(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AWS_SESSION_TOKEN", CALLER_SESSION["AWS_SESSION_TOKEN"])

    result = world.create()

    assert result.exit_code == 0, result.output


ACCOUNT = "123456789012"
PROVISIONER = "byoc-provisioner"
OTHER_PROFILE = {
    "aws_access_key_id": "ASIAOTHER",
    "aws_secret_access_key": "other-secret",
    "aws_session_token": "other-token",
}


class FakeAccount(FakeIam):
    """IAM, with the caller's profiles in a credentials file of its own."""

    def __init__(self, path: Path, byoc: dict[str, str]) -> None:
        super().__init__()
        self.path = path
        self.commands: list[str] = []
        file = self.profiles()
        file.read_dict({"other": OTHER_PROFILE, "byoc": byoc})
        self.save(file)

    def profiles(self) -> configparser.RawConfigParser:
        file = configparser.RawConfigParser()
        file.read(self.path)
        return file

    def save(self, file: configparser.RawConfigParser) -> None:
        with self.path.open("w") as stream:
            file.write(stream)

    def __call__(
        self, argv: list[str], **options: object
    ) -> subprocess.CompletedProcess:
        args = argv[1:]
        self.commands.append(" ".join(argv))
        file = self.profiles()
        if args[:2] == ["configure", "--profile"]:
            answers = str(options["input"]).splitlines()
            names = ("aws_access_key_id", "aws_secret_access_key", "region", "output")
            profile = args[2]
            for name, answer in zip(names, answers, strict=True):
                if answer:
                    file.set(profile, name, answer)
            self.save(file)
            return self._ok({})
        if args[0] == "configure":
            _, verb, name, *value, _, profile = args
            if verb == "get":
                saved = file.get(profile, name, fallback="")
                return subprocess.CompletedProcess(argv, not saved, f"{saved}\n", "")
            file.set(profile, name, value[0])
            self.save(file)
            return self._ok({})
        if args[:2] == ["sts", "get-caller-identity"] and "--profile" in args:
            profile = file[args[-1]]
            signs = profile["aws_access_key_id"] in self.keys[PROVISIONER]
            tokens = ("aws_session_token", "aws_security_token")
            if signs and not any(profile.get(token) for token in tokens):
                return self._ok({})
            return self._fail(REFUSED)
        if args[:2] == ["sts", "get-caller-identity"]:
            arn = f"arn:aws:iam::{ACCOUNT}:user/admin"
            return self._ok({"Account": ACCOUNT, "Arn": arn})
        answer = super().__call__(argv, **options)
        if args[1] in ("get-user", "create-user") and answer.returncode == 0:
            return self._ok(
                {"User": {"Arn": f"arn:aws:iam::{ACCOUNT}:user/{PROVISIONER}"}}
            )
        return answer


@pytest.fixture
def admin(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_DEFAULT_PROFILE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AWS_PROFILE", "admin")


@pytest.mark.parametrize("kept", [False, True], ids=["new key", "key kept"])
@pytest.mark.usefixtures("admin")
def test_the_provisioner_profile_signs_in_after_holding_temporary_credentials(
    tmp_path: Path, kept: bool
) -> None:
    aws = FakeAccount(
        tmp_path / "credentials",
        {
            "aws_access_key_id": "AKIAKEPT" if kept else "ASIAOLD",
            "aws_secret_access_key": "old-secret",
            "aws_session_token": "old-token",
        },
    )
    aws.keys[PROVISIONER] = ["AKIAKEPT"] if kept else []

    bootstrap_provisioner(ACCOUNT, "eu-west-2", run=aws)

    signed_in = aws(["aws", "sts", "get-caller-identity", "--profile", "byoc"])
    assert signed_in.returncode == 0
    assert dict(aws.profiles()["other"]) == OTHER_PROFILE


@pytest.mark.usefixtures("admin")
def test_a_token_aws_configure_cannot_remove_stops_bootstrap_before_a_key_is_made(
    tmp_path: Path,
) -> None:
    aws = FakeAccount(
        tmp_path / "credentials",
        {"aws_access_key_id": "ASIAOLD", "aws_security_token": "old-token"},
    )

    with pytest.raises(
        click.ClickException, match=r"aws_security_token line under \[byoc\]"
    ):
        bootstrap_provisioner(ACCOUNT, "eu-west-2", run=aws)

    assert aws.minted == 0


@pytest.mark.usefixtures("admin")
def test_bootstrap_stops_when_aws_refuses_the_profile_it_keeps(tmp_path: Path) -> None:
    """A profile in the AWS config file keeps a session token that ``aws configure set``
    empties only in the credentials file.
    """
    aws = FakeAccount(tmp_path / "credentials", {"aws_access_key_id": "AKIAKEPT"})
    aws.keys[PROVISIONER] = ["AKIAKEPT"]

    def refusing(argv: list[str], **options: object) -> subprocess.CompletedProcess:
        if argv[1] == "sts" and "--profile" in argv:
            return subprocess.CompletedProcess(argv, 254, "", REFUSED)
        return aws(argv, **options)

    with pytest.raises(click.ClickException) as stopped:
        bootstrap_provisioner(ACCOUNT, "eu-west-2", run=refusing)

    assert "InvalidClientTokenId" in stopped.value.message
    assert "under [profile byoc] in ~/.aws/config" in stopped.value.message


@pytest.mark.usefixtures("admin")
def test_the_provisioners_new_secret_is_in_its_profile_and_no_command_line(
    tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    aws = FakeAccount(tmp_path / "credentials", {"output": "yaml"})

    bootstrap_provisioner(ACCOUNT, "eu-west-2", run=aws)

    saved = dict(aws.profiles()["byoc"])
    secret = saved.pop("aws_secret_access_key")
    assert saved == {
        "aws_access_key_id": aws.keys[PROVISIONER][0],
        "region": "eu-west-2",
        "output": "yaml",
    }
    # Other users of the machine can read a running command's arguments.
    assert not [command for command in aws.commands if secret in command]
    assert secret not in "".join(capfd.readouterr())


def test_a_command_given_a_key_keeps_the_callers_settings_but_no_other_identity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = {"AWS_CONFIG_FILE": "/caller/config", "AWS_REGION": "eu-west-2"}
    identity = {
        **CALLER_SESSION,
        "AWS_ACCESS_KEY_ID": "ASIACALLER",
        "AWS_SECRET_ACCESS_KEY": "caller-secret",
        "AWS_PROFILE": "caller",
        "AWS_DEFAULT_PROFILE": "caller",
    }
    for name in [name for name in os.environ if name.startswith("AWS_")]:
        monkeypatch.delenv(name)
    for name, value in {**settings, **identity}.items():
        monkeypatch.setenv(name, value)
    key = {"AWS_ACCESS_KEY_ID": "AKIAOURS", "AWS_SECRET_ACCESS_KEY": "our-secret"}

    environ = access_key_environ(key)

    aws = {name: value for name, value in environ.items() if name.startswith("AWS_")}
    assert aws == {**settings, **key}
    assert environ["PATH"] == os.environ["PATH"]
