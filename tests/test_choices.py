# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""Destructive commands confirm or demand ``--yes``, a target is never a silently picked cluster, and a name or id finds one row."""

from __future__ import annotations

from datetime import datetime, timezone

import click
import pytest

from agilerl.choices import (
    find_row,
    is_ulid,
    manifest_create,
    manifest_settings,
    must_confirm,
    name_description_patch,
    pick_target,
    rename_body,
    settings_patch,
    target_choices,
    trace_window,
    usage_period,
)
from agilerl.exceptions import ArenaConfigError

HOSTED = {
    "id": "hosted",
    "name": "hosted",
    "kind": "hosted",
    "workloads": ["training", "deploy"],
    "availability": {"status": "online", "reason": None},
}
TRAIN_CLUSTER = {
    "id": "c-1",
    "name": "lab-a100",
    "kind": "cluster",
    "workloads": ["training"],
    "availability": {"status": "online", "reason": None},
}
DEPLOY_CLUSTER = {
    "id": "c-2",
    "name": "edge-serve",
    "kind": "cluster",
    "workloads": ["deploy"],
    "availability": {"status": "online", "reason": None},
}
BOTH_CLUSTER = {
    "id": "c-3",
    "name": "big-h100",
    "kind": "cluster",
    "workloads": ["training", "deploy"],
    "availability": {"status": "online", "reason": None},
}


def test_yes_skips_confirmation() -> None:
    assert must_confirm(yes=True, interactive=False, question="Go?") is False


def test_interactive_without_yes_confirms() -> None:
    assert must_confirm(yes=False, interactive=True, question="Go?") is True


def test_no_terminal_and_no_yes_raises_naming_yes() -> None:
    with pytest.raises(ArenaConfigError, match="--yes"):
        must_confirm(yes=False, interactive=False, question="Go?")


@pytest.mark.parametrize("status", ["degraded", "draining", "unsupported", "offline"])
def test_target_choices_leave_out_targets_that_are_not_online(status: str) -> None:
    cluster = {**TRAIN_CLUSTER, "availability": {"status": status, "reason": "x"}}

    assert target_choices([HOSTED, cluster], "training") == ["hosted"]


def test_target_choices_keeps_targets_for_the_workload_with_hosted_first() -> None:
    targets = [TRAIN_CLUSTER, DEPLOY_CLUSTER, HOSTED, BOTH_CLUSTER]
    assert target_choices(targets, "training") == ["hosted", "lab-a100", "big-h100"]


def test_pick_target_returns_the_flag_unchecked() -> None:
    assert (
        pick_target("no-such-cluster", [HOSTED], "training", interactive=False)
        == "no-such-cluster"
    )


def test_pick_target_uses_hosted_when_it_is_the_only_choice() -> None:
    targets = [DEPLOY_CLUSTER, HOSTED]
    assert pick_target(None, targets, "training", interactive=False) == "hosted"


def test_pick_target_leaves_a_cluster_choice_to_the_caller_with_a_terminal() -> None:
    targets = [HOSTED, TRAIN_CLUSTER]
    assert pick_target(None, targets, "training", interactive=True) is None


def test_pick_target_with_a_cluster_and_no_terminal_raises_naming_compute_and_choices() -> (
    None
):
    targets = [HOSTED, TRAIN_CLUSTER]
    with pytest.raises(ArenaConfigError, match="--compute") as excinfo:
        pick_target(None, targets, "training", interactive=False)
    assert "hosted" in str(excinfo.value)
    assert "lab-a100" in str(excinfo.value)


def test_pick_target_raises_when_nothing_runs_the_workload() -> None:
    with pytest.raises(ArenaConfigError, match="deploy"):
        pick_target(None, [TRAIN_CLUSTER], "deploy", interactive=True)


ENV_SUPPORT = {"id": "01JENV0000000000000000000A", "name": "support-sim"}
ENV_SHOP = {"id": "01JENV0000000000000000000B", "name": "shop"}


def test_find_row_matches_an_id() -> None:
    assert (
        find_row(ENV_SHOP["id"], [ENV_SUPPORT, ENV_SHOP], "name", "environment")
        == ENV_SHOP
    )


def test_find_row_matches_a_unique_name() -> None:
    assert find_row("shop", [ENV_SUPPORT, ENV_SHOP], "name", "environment") == ENV_SHOP


def test_find_row_prefers_an_id_over_a_name() -> None:
    named_like_an_id = {"id": "01JENV0000000000000000000C", "name": ENV_SHOP["id"]}
    rows = [named_like_an_id, ENV_SHOP]
    assert find_row(ENV_SHOP["id"], rows, "name", "environment") == ENV_SHOP


def test_find_row_without_a_match_names_the_noun_and_ref() -> None:
    with pytest.raises(ArenaConfigError, match=r"environment.*missing"):
        find_row("missing", [ENV_SUPPORT, ENV_SHOP], "name", "environment")


def test_find_row_with_two_name_matches_lists_their_ids() -> None:
    twin = {"id": "01JENV0000000000000000000D", "name": "shop"}
    with pytest.raises(ArenaConfigError) as raised:
        find_row("shop", [ENV_SHOP, twin], "name", "environment")
    assert ENV_SHOP["id"] in str(raised.value)
    assert twin["id"] in str(raised.value)


def test_find_row_reads_the_given_name_key() -> None:
    v1 = {"id": "01JVER0000000000000000000A", "versionName": "v1"}
    v2 = {"id": "01JVER0000000000000000000B", "versionName": "v2"}
    assert find_row("v2", [v1, v2], "versionName", "version") == v2


def test_an_agent_ref_is_sent_as_is_only_when_it_is_a_ulid() -> None:
    assert is_ulid("01JDQ8ZK5V2XG3M4N6P7R8S9TW")
    assert not is_ulid("support-bot")


def test_usage_defaults_to_this_month_in_utc() -> None:
    now = datetime(2026, 12, 31, 23, 59, tzinfo=timezone.utc)

    assert usage_period(None, None, now) == {
        "from": "2026-12-01T00:00:00Z",
        "to": "2027-01-01T00:00:00Z",
    }


def test_usage_takes_the_given_dates_as_utc() -> None:
    now = datetime(2026, 12, 4, tzinfo=timezone.utc)

    period = usage_period(
        datetime(2026, 11, 1, tzinfo=timezone.utc),
        datetime(2026, 11, 15, tzinfo=timezone.utc),
        now,
    )

    assert period == {"from": "2026-11-01T00:00:00Z", "to": "2026-11-15T00:00:00Z"}


def test_a_time_range_is_sent_as_utc_rfc3339() -> None:
    window = trace_window(
        datetime(2026, 12, 1, 9, tzinfo=timezone.utc),
        datetime(2026, 12, 8, 17, tzinfo=timezone.utc),
    )

    assert window == {"from": "2026-12-01T09:00:00Z", "to": "2026-12-08T17:00:00Z"}


def test_no_time_range_sends_no_window() -> None:
    assert trace_window(None, None) is None


@pytest.mark.parametrize(
    ("start", "end"),
    [
        (datetime(2026, 12, 1, tzinfo=timezone.utc), None),
        (None, datetime(2026, 12, 8, tzinfo=timezone.utc)),
    ],
)
def test_one_end_of_a_time_range_is_refused(
    start: datetime | None, end: datetime | None
) -> None:
    with pytest.raises(
        click.UsageError, match="both the start and end of the time range"
    ):
        trace_window(start, end)


def test_settings_sends_the_spend_cap_and_rate_limit_given() -> None:
    assert settings_patch(500.0, False, 60, False, None) == {
        "spendCapUsdMonth": 500.0,
        "rateLimitRpm": 60,
    }


def test_settings_no_spend_cap_and_no_rate_limit_send_null() -> None:
    assert settings_patch(None, True, None, True, None) == {
        "spendCapUsdMonth": None,
        "rateLimitRpm": None,
    }


def test_settings_pii_redaction_flags_send_true_or_false() -> None:
    assert settings_patch(None, False, None, False, True) == {"piiRedaction": True}
    assert settings_patch(None, False, None, False, False) == {"piiRedaction": False}


def test_settings_leaves_out_a_flag_not_given() -> None:
    assert settings_patch(None, False, 60, False, None) == {"rateLimitRpm": 60}


def test_settings_with_no_flag_returns_none() -> None:
    assert settings_patch(None, False, None, False, None) is None


def test_settings_refuses_spend_cap_with_no_spend_cap() -> None:
    with pytest.raises(click.UsageError, match=r"--spend-cap.*--no-spend-cap"):
        settings_patch(500.0, True, None, False, None)


def test_settings_refuses_rate_limit_with_no_rate_limit() -> None:
    with pytest.raises(click.UsageError, match=r"--rate-limit.*--no-rate-limit"):
        settings_patch(None, False, 60, True, None)


def test_manifest_maps_limits_and_traces_to_settings() -> None:
    manifest = {
        "limits": {"spend_cap_usd_month": 250.0, "rate_limit_rpm": 30},
        "traces": {"pii_redaction": True},
    }

    assert manifest_settings(manifest, "settings") == {
        "spendCapUsdMonth": 250.0,
        "rateLimitRpm": 30,
        "piiRedaction": True,
    }


def test_manifest_null_limit_is_sent_as_null() -> None:
    manifest = {"limits": {"spend_cap_usd_month": None}}

    assert manifest_settings(manifest, "settings") == {"spendCapUsdMonth": None}


def test_manifest_name_points_to_rename() -> None:
    manifest = {"name": "support-bot", "limits": {"rate_limit_rpm": 30}}

    with pytest.raises(click.UsageError, match="arena agent rename"):
        manifest_settings(manifest, "settings")


def test_manifest_slug_points_to_rename() -> None:
    manifest = {"slug": "support-bot", "limits": {"rate_limit_rpm": 30}}

    with pytest.raises(click.UsageError, match="arena agent rename"):
        manifest_settings(manifest, "settings")


def test_manifest_model_points_to_deploy_or_rollback_only() -> None:
    manifest = {"model": {"base": "qwen"}, "limits": {"rate_limit_rpm": 30}}

    with pytest.raises(click.UsageError, match=r"deploy.*rollback") as excinfo:
        manifest_settings(manifest, "settings")
    assert "promote" not in str(excinfo.value)


def test_manifest_other_field_is_named_as_unchangeable() -> None:
    manifest = {"serving": {"replicas": 2}, "limits": {"rate_limit_rpm": 30}}

    with pytest.raises(click.UsageError, match="serving"):
        manifest_settings(manifest, "settings")


def test_settings_pii_entity_types_flags_and_mutual_exclusion() -> None:
    assert settings_patch(
        None, False, None, False, None, pii_entity_types=("EMAIL,PHONE", "PERSON")
    ) == {"piiEntityTypes": ["EMAIL", "PHONE", "PERSON"]}
    assert settings_patch(
        None, False, None, False, None, all_pii_entity_types=True
    ) == {"piiEntityTypes": None}
    with pytest.raises(
        click.UsageError, match=r"--pii-entity-type.*--all-pii-entity-types"
    ):
        settings_patch(
            None,
            False,
            None,
            False,
            None,
            pii_entity_types=("EMAIL",),
            all_pii_entity_types=True,
        )
    with pytest.raises(click.UsageError, match="--pii-entity-type"):
        settings_patch(None, False, None, False, None, pii_entity_types=(" , ",))


def test_manifest_maps_pii_entity_types_to_settings() -> None:
    manifest = {
        "traces": {"pii_redaction": True, "pii_entity_types": ["EMAIL", "PHONE"]}
    }

    assert manifest_settings(manifest, "settings") == {
        "piiRedaction": True,
        "piiEntityTypes": ["EMAIL", "PHONE"],
    }


def test_manifest_unknown_trace_field_is_named_as_unchangeable() -> None:
    manifest = {"traces": {"pii_redaction": True, "retention_policy": "7d"}}

    with pytest.raises(click.UsageError, match="retention_policy"):
        manifest_settings(manifest, "settings")


def test_manifest_without_any_setting_is_refused() -> None:
    with pytest.raises(click.UsageError):
        manifest_settings({}, "settings")


def test_rename_sends_the_name_alone_without_slug() -> None:
    assert rename_body("Support bot", None) == {"name": "Support bot"}


def test_rename_sends_the_slug_when_given() -> None:
    assert rename_body("Support bot", "support-bot") == {
        "name": "Support bot",
        "slug": "support-bot",
    }


def test_name_description_patch_sends_name_and_description() -> None:
    assert name_description_patch("week-49", "Support traffic") == {
        "name": "week-49",
        "description": "Support traffic",
    }


def test_name_description_patch_leaves_out_a_flag_not_given() -> None:
    assert name_description_patch(None, "Support traffic") == {
        "description": "Support traffic"
    }


def test_name_description_patch_sends_a_blank_description_to_clear_it() -> None:
    assert name_description_patch(None, "") == {"description": ""}


def test_name_description_patch_without_any_flag_names_the_flags() -> None:
    with pytest.raises(click.UsageError, match=r"--name.*--description"):
        name_description_patch(None, None)


def test_manifest_block_that_is_not_a_mapping_is_named() -> None:
    with pytest.raises(click.UsageError, match="limits"):
        manifest_settings({"limits": 500}, "settings")


def test_manifest_settings_messages_name_the_command() -> None:
    manifest = {"traces": {"pii_redaction": True, "retention_policy": "7d"}}

    with pytest.raises(click.UsageError, match="settings"):
        manifest_settings(manifest, "settings")


def test_manifest_create_maps_name_slug_description_and_model_base() -> None:
    manifest = {
        "name": "support-agent",
        "slug": "support",
        "description": "Answers tickets",
        "model": {"base": "Qwen/Qwen3.5-9B"},
    }

    assert manifest_create(manifest) == (
        {
            "name": "support-agent",
            "slug": "support",
            "description": "Answers tickets",
            "baseModel": "Qwen/Qwen3.5-9B",
            "deploymentType": "none",
        },
        None,
    )


def test_manifest_create_leaves_out_fields_not_given() -> None:
    manifest = {"name": "support-agent", "model": {"base": "Qwen/Qwen3.5-9B"}}

    assert manifest_create(manifest) == (
        {
            "name": "support-agent",
            "baseModel": "Qwen/Qwen3.5-9B",
            "deploymentType": "none",
        },
        None,
    )


def test_manifest_create_takes_top_level_managed_model() -> None:
    manifest = {"name": "support-agent", "managedModel": "Qwen/Qwen3.5-9B"}

    assert manifest_create(manifest) == (
        {
            "name": "support-agent",
            "managedModel": "Qwen/Qwen3.5-9B",
            "deploymentType": "none",
        },
        None,
    )


def test_manifest_create_with_no_model_sends_none_for_arenas_default() -> None:
    body, _ = manifest_create({"name": "Helper", "serving": {"mode": "managed"}})

    assert body == {"name": "Helper", "deploymentType": "managed"}


def test_manifest_create_with_no_model_or_serving_lets_arena_decide_how_it_serves() -> (
    None
):
    body, _ = manifest_create({"name": "Helper"})

    assert body == {"name": "Helper"}


def test_manifest_create_serving_left_out_sends_deployment_type_none() -> None:
    manifest = {"model": {"base": "Qwen/Qwen3.5-9B"}}

    body, _ = manifest_create(manifest)

    assert body["deploymentType"] == "none"


def test_manifest_create_serving_managed_sends_deployment_type_managed() -> None:
    manifest = {"model": {"base": "Qwen/Qwen3.5-9B"}, "serving": {"mode": "managed"}}

    assert manifest_create(manifest) == (
        {"baseModel": "Qwen/Qwen3.5-9B", "deploymentType": "managed"},
        None,
    )


def test_manifest_create_serving_managed_on_hosted_sends_deployment_type_managed() -> (
    None
):
    manifest = {
        "model": {"base": "Qwen/Qwen3.5-9B"},
        "serving": {"mode": "managed", "compute": "hosted"},
    }

    assert manifest_create(manifest) == (
        {"baseModel": "Qwen/Qwen3.5-9B", "deploymentType": "managed"},
        None,
    )


def test_manifest_create_maps_limits_and_traces_to_settings_body() -> None:
    manifest = {
        "name": "support-agent",
        "model": {"base": "Qwen/Qwen3.5-9B"},
        "limits": {"spend_cap_usd_month": 500, "rate_limit_rpm": 600},
        "traces": {"pii_redaction": True},
    }

    assert manifest_create(manifest) == (
        {
            "name": "support-agent",
            "baseModel": "Qwen/Qwen3.5-9B",
            "deploymentType": "none",
        },
        {"spendCapUsdMonth": 500, "rateLimitRpm": 600, "piiRedaction": True},
    )


def test_manifest_create_unknown_settings_field_is_named() -> None:
    manifest = {
        "name": "support-agent",
        "model": {"base": "Qwen/Qwen3.5-9B"},
        "traces": {"pii_redaction": True, "retention_policy": "7d"},
    }

    with pytest.raises(click.UsageError, match="retention_policy"):
        manifest_create(manifest)


def test_manifest_create_settings_messages_say_create_not_update() -> None:
    manifest = {
        "name": "support-agent",
        "model": {"base": "Qwen/Qwen3.5-9B"},
        "traces": {"pii_redaction": True, "retention_policy": "7d"},
    }

    with pytest.raises(click.UsageError, match=r"(?s)^(?!.*update)(?=.*create)"):
        manifest_create(manifest)


def test_manifest_create_settings_block_that_is_not_a_mapping_is_named() -> None:
    manifest = {
        "name": "support-agent",
        "model": {"base": "Qwen/Qwen3.5-9B"},
        "traces": True,
    }

    with pytest.raises(click.UsageError, match="traces"):
        manifest_create(manifest)


def test_manifest_create_refuses_both_model_base_and_managed_model() -> None:
    manifest = {
        "name": "support-agent",
        "model": {"base": "Qwen/Qwen3.5-9B"},
        "managedModel": "Qwen/Qwen3.5-9B",
    }

    with pytest.raises(click.UsageError, match="managedModel"):
        manifest_create(manifest)


def test_manifest_create_context_length_points_to_deploy_max_context_length() -> None:
    manifest = {
        "name": "support-agent",
        "model": {"base": "Qwen/Qwen3.5-9B", "context_length": 8192},
    }

    with pytest.raises(click.UsageError, match="--max-context-length"):
        manifest_create(manifest)


def test_manifest_create_prompt_points_to_prompts_create() -> None:
    manifest = {
        "name": "support-agent",
        "model": {"base": "Qwen/Qwen3.5-9B", "prompt": "You are helpful."},
    }

    with pytest.raises(click.UsageError, match="arena agent prompts create"):
        manifest_create(manifest)


def test_manifest_create_harness_points_to_train_harness() -> None:
    """AF13.4q D1: a run names its harness; the agent has no default for runs."""
    manifest = {
        "name": "support-agent",
        "model": {"base": "Qwen/Qwen3.5-9B", "harness": "react"},
    }

    with pytest.raises(
        click.UsageError,
        match=r"specify per training run with 'arena agent train --harness NAME'",
    ):
        manifest_create(manifest)


def test_manifest_create_harness_config_points_to_train_harness_config() -> None:
    """AF13.4q D1."""
    manifest = {
        "name": "support-agent",
        "model": {"base": "Qwen/Qwen3.5-9B", "harness_config": {"steps": 4}},
    }

    with pytest.raises(
        click.UsageError,
        match=r"(?s)(?=.*harness_config)(?=.*arena agent train --harness-config NAME\[:vN\])",
    ):
        manifest_create(manifest)


def test_manifest_create_unknown_model_field_is_named() -> None:
    manifest = {
        "name": "support-agent",
        "model": {"base": "Qwen/Qwen3.5-9B", "temperature": 0.7},
    }

    with pytest.raises(click.UsageError, match="temperature"):
        manifest_create(manifest)


def test_manifest_create_serving_dedicated_sends_deployment_type_dedicated() -> None:
    manifest = {
        "model": {"base": "Qwen/Qwen3.5-9B"},
        "serving": {"mode": "dedicated", "resource_class": "a100-80gb"},
    }

    assert manifest_create(manifest) == (
        {
            "baseModel": "Qwen/Qwen3.5-9B",
            "deploymentType": "dedicated",
            "resourceClassName": "a100-80gb",
        },
        None,
    )


def test_manifest_create_serving_by_gpu_type_sends_the_type() -> None:
    manifest = {
        "model": {"base": "Qwen/Qwen3.5-9B"},
        "serving": {"mode": "dedicated", "gpu_type": "l4"},
    }

    assert manifest_create(manifest) == (
        {
            "baseModel": "Qwen/Qwen3.5-9B",
            "deploymentType": "dedicated",
            "gpuType": "l4",
        },
        None,
    )


def test_manifest_create_serving_on_a_cluster_sends_deployment_type_byoc() -> None:
    manifest = {
        "model": {"base": "Qwen/Qwen3.5-9B"},
        "serving": {"compute": "gpu-cluster-1"},
    }

    body, _ = manifest_create(manifest)

    assert body == {"baseModel": "Qwen/Qwen3.5-9B", "deploymentType": "byoc"}


def test_manifest_create_cluster_llm_sends_deployment_type_byoc_and_cluster_llm() -> (
    None
):
    manifest = {
        "name": "support-bot",
        "model": {"base": "openai/gpt-oss-120b"},
        "serving": {"compute": "my-cluster", "cluster_llm": True},
    }

    body, _ = manifest_create(manifest)

    assert body == {
        "name": "support-bot",
        "baseModel": "openai/gpt-oss-120b",
        "deploymentType": "byoc",
        "clusterLlm": True,
    }


@pytest.mark.parametrize(
    ("serving", "sent"),
    [
        (
            {"compute": "gpu-cluster-1", "gpu_type": "l4"},
            {"deploymentType": "byoc", "gpuType": "l4"},
        ),
        ({"mode": "managed"}, {"deploymentType": "managed"}),
    ],
    ids=["cluster", "managed"],
)
def test_manifest_create_cluster_llm_false_is_the_same_as_leaving_it_out(
    serving: dict[str, str], sent: dict[str, str]
) -> None:
    manifest = {
        "model": {"base": "Qwen/Qwen3.5-9B"},
        "serving": {**serving, "cluster_llm": False},
    }

    body, _ = manifest_create(manifest)

    assert body == {"baseModel": "Qwen/Qwen3.5-9B", **sent}


@pytest.mark.parametrize(
    "serving",
    [
        {"mode": "managed", "compute": "gpu-cluster-1"},
        {"mode": "managed", "resource_class": "a100-80gb"},
        {"compute": "hosted"},
        {"mode": "spot"},
    ],
    ids=[
        "managed-on-cluster",
        "managed-with-class",
        "hosted-without-mode",
        "unknown-mode",
    ],
)
def test_manifest_create_serving_create_cannot_start_is_refused(
    serving: dict[str, str],
) -> None:
    manifest = {"model": {"base": "Qwen/Qwen3.5-9B"}, "serving": serving}

    with pytest.raises(click.UsageError, match="serving"):
        manifest_create(manifest)


def test_manifest_create_model_version_replaces_model_base() -> None:
    manifest = {"name": "support-b", "serving": {"mode": "dedicated"}}

    body, _ = manifest_create(manifest, "01JA0000000000000000000002")

    assert body == {
        "name": "support-b",
        "modelVersionId": "01JA0000000000000000000002",
        "deploymentType": "dedicated",
    }


def test_manifest_create_model_version_without_serving_leaves_the_deployment_type_to_arena() -> (
    None
):
    body, _ = manifest_create({"name": "support-b"}, "01JA0000000000000000000002")

    assert body == {"name": "support-b", "modelVersionId": "01JA0000000000000000000002"}


def test_manifest_create_serving_with_a_null_compute_is_hosted() -> None:
    manifest = {
        "model": {"base": "Qwen/Qwen3.5-9B"},
        "serving": {"mode": "dedicated", "compute": None},
    }

    body, _ = manifest_create(manifest)

    assert body["deploymentType"] == "dedicated"


def test_manifest_create_refuses_model_base_with_model_version() -> None:
    manifest = {"name": "support-b", "model": {"base": "Qwen/Qwen3.5-9B"}}

    with pytest.raises(click.UsageError, match="--version"):
        manifest_create(manifest, "01JA0000000000000000000002")


def test_manifest_create_serving_that_is_not_a_mapping_is_named() -> None:
    manifest = {
        "name": "support-agent",
        "model": {"base": "Qwen/Qwen3.5-9B"},
        "serving": "managed",
    }

    with pytest.raises(click.UsageError, match=r"(?s)(?=.*serving)(?=.*mapping)"):
        manifest_create(manifest)


def test_manifest_create_unknown_serving_field_is_named() -> None:
    manifest = {
        "name": "support-agent",
        "model": {"base": "Qwen/Qwen3.5-9B"},
        "serving": {"mode": "managed", "replicas": 2},
    }

    with pytest.raises(click.UsageError, match="replicas"):
        manifest_create(manifest)


def test_manifest_create_unknown_serving_field_lists_cluster_llm_among_the_fields() -> (
    None
):
    manifest = {
        "model": {"base": "Qwen/Qwen3.5-9B"},
        "serving": {"mode": "managed", "replicas": 2},
    }

    with pytest.raises(click.UsageError, match=r"serving accepts .*\bcluster_llm\b"):
        manifest_create(manifest)


def test_manifest_create_model_that_is_not_a_mapping_is_named() -> None:
    manifest = {"name": "support-agent", "model": "Qwen/Qwen3.5-9B"}

    with pytest.raises(click.UsageError, match=r"(?s)(?=.*model)(?=.*mapping)"):
        manifest_create(manifest)


def test_manifest_create_unknown_top_level_field_is_named() -> None:
    manifest = {
        "name": "support-agent",
        "model": {"base": "Qwen/Qwen3.5-9B"},
        "owner": "ops",
    }

    with pytest.raises(click.UsageError, match="owner"):
        manifest_create(manifest)


def test_settings_harness_sends_the_harness_named() -> None:
    """AF13.4 promise 55a: ``--harness NAME`` sends ``{"harness": NAME}``."""
    assert settings_patch(None, False, None, False, None, harness="codex") == {
        "harness": "codex"
    }


def test_settings_no_harness_sends_null() -> None:
    """AF13.4 promise 55a: ``--no-harness`` sends ``{"harness": null}``."""
    assert settings_patch(None, False, None, False, None, no_harness=True) == {
        "harness": None
    }


def test_settings_refuses_harness_with_no_harness() -> None:
    """AF13.4 promise 55a: ``--harness`` with ``--no-harness`` is a usage error."""
    with pytest.raises(click.UsageError, match=r"--harness or --no-harness"):
        settings_patch(None, False, None, False, None, harness="codex", no_harness=True)


def test_settings_session_idle_minutes_sends_the_minutes() -> None:
    assert settings_patch(None, False, None, False, None, session_idle_minutes=5) == {
        "sessionIdleMinutes": 5
    }


def test_settings_default_session_idle_sends_null() -> None:
    assert settings_patch(
        None, False, None, False, None, default_session_idle=True
    ) == {"sessionIdleMinutes": None}


def test_settings_refuses_session_idle_minutes_with_default_session_idle() -> None:
    with pytest.raises(click.UsageError, match="--default-session-idle"):
        settings_patch(
            None,
            False,
            None,
            False,
            None,
            session_idle_minutes=5,
            default_session_idle=True,
        )


def test_manifest_maps_traces_session_idle_minutes_to_session_idle_minutes() -> None:
    manifest = {"traces": {"session_idle_minutes": 5}}

    assert manifest_settings(manifest, "settings") == {"sessionIdleMinutes": 5}


def test_manifest_maps_traces_record_to_record_traces() -> None:
    """AF14.444: an agent manifest's ``traces.record`` is the agent's ``recordTraces``."""
    manifest = {"traces": {"record": False}}

    assert manifest_settings(manifest, "settings") == {"recordTraces": False}
