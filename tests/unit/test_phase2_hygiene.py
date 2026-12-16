"""Unit and adversarial tests for non-destructive S2 Wave 1 / Wave 2 hygiene policies."""

from __future__ import annotations

import pytest

from triage.collect import (
    DEFAULT_QUARANTINED_REPOS,
    DEFAULT_REPO_EXCLUDED_RAW_LABELS,
    SCENARIO_T2_ROSTER,
    SCENARIO_T2_S1_REPOS,
    SCENARIO_T2_S2_REPOS,
    TRAIN_ONLY_REPOS,
    S2HygienePolicy,
    apply_repo_label_policy,
    detect_automated_tracker_issue,
    get_quarantine_reason,
    map_labels_strict,
    measure_title_prefix_shortcut,
    normalize_issue_form_title_prefix,
)
from triage.config import load_all_configs

pytestmark = pytest.mark.unit


def test_form_prefix_normalization_strips_vllm_and_eslint_templates_non_destructively() -> None:
    cases = [
        (
            "[Bug]: Segfault in NCCL cuMemCreate during init",
            "Segfault in NCCL cuMemCreate during init",
            ("bracket_bug",),
        ),
        (
            "[Feature]: Support routed_experts export",
            "Support routed_experts export",
            ("bracket_feature",),
        ),
        (
            "[Doc]: Update outdated note on LMCache",
            "Update outdated note on LMCache",
            ("bracket_doc",),
        ),
        (
            "[Usage]: How to run local model in docker",
            "How to run local model in docker",
            ("bracket_usage_question",),
        ),
        (
            "[Usage]: [Question] Inconsistent inference results despite temperature=0",
            "Inconsistent inference results despite temperature=0",
            ("bracket_usage_question", "bracket_usage_question"),
        ),
        (
            "Bug: [no-unused-vars] fails for JSX Identifiers",
            "[no-unused-vars] fails for JSX Identifiers",
            ("colon_bug",),
        ),
        (
            "Docs: Write Migrating to v10 doc page",
            "Write Migrating to v10 doc page",
            ("colon_doc",),
        ),
        (
            "Change Request: Add additional RuleTester option",
            "Add additional RuleTester option",
            ("colon_feature_form",),
        ),
        (
            "Rule Change: sort-keys should support localeCompare",
            "sort-keys should support localeCompare",
            ("colon_feature_form",),
        ),
        (
            "New Rule: no-explicit-coercion",
            "no-explicit-coercion",
            ("colon_feature_form",),
        ),
        (
            "ENH: Support Arrow extension arrays in merge",
            "Support Arrow extension arrays in merge",
            ("colon_enh_code",),
        ),
        (
            "QST: How to vectorize grouped rolling mean",
            "How to vectorize grouped rolling mean",
            ("colon_question",),
        ),
    ]

    for raw, expected_norm, expected_rules in cases:
        res = normalize_issue_form_title_prefix(raw)
        assert res.raw_title == raw  # Strictly non-destructive
        assert res.normalized_title == expected_norm
        assert res.matched_rules == expected_rules
        assert res.was_modified is True
        assert res.left_empty_after_strip is False


def test_form_prefix_normalization_preserves_ordinary_prose_and_flags_blank_templates() -> None:
    untouched = [
        "Bug in parser when handling nested quotes",
        "Documentation should clarify default timeout",
        "Feature flag behavior during rollout",
        "Question about memory consumption in worker pool",
        "Change request handling inside middleware",
        "Ridge fails with float32 dtypes on macOS",
    ]
    for raw in untouched:
        res = normalize_issue_form_title_prefix(raw)
        assert res.raw_title == raw
        assert res.normalized_title == raw
        assert res.was_modified is False
        assert res.matched_rules == ()

    for blank in ("[Docs]:", "feat: ", "[Bug]:   "):
        res = normalize_issue_form_title_prefix(blank)
        assert res.raw_title == blank
        assert res.normalized_title == ""
        assert res.was_modified is True
        assert res.left_empty_after_strip is True


def test_shortcut_reduction_metric_collapses_form_prefix_nmi_to_zero() -> None:
    pairs = [
        ("[Bug]: Crash on startup", "bug"),
        ("[Bug]: Memory leak in cache", "bug"),
        ("[Bug]: Timeout on retry", "bug"),
        ("[Feature]: Add JSON export", "feature"),
        ("[Feature]: Support custom TLS", "feature"),
        ("[Doc]: Clarify CLI flags", "documentation"),
        ("[Doc]: Broken installation link", "documentation"),
        ("[Usage]: How to configure workers?", "question"),
        ("[Usage]: How to pass env vars?", "question"),
    ]
    stats = measure_title_prefix_shortcut(pairs)
    assert stats["issue_count"] == 9
    assert stats["before"]["prefix_coverage_rate"] == 1.0
    assert stats["before"]["nmi"] == 1.0
    assert stats["before"]["prefix_lookup_accuracy"] == 1.0
    assert stats["before"]["shortcut_lift"] > 0.6

    assert stats["after"]["prefix_coverage_rate"] == 0.0
    assert stats["after"]["nmi"] == 0.0
    assert stats["after"]["shortcut_lift"] == 0.0
    assert stats["delta"]["nmi_reduction"] == 1.0


def test_automated_ci_and_release_tracker_detection_is_surgical() -> None:
    automated_titles = [
        ("CI test linux://python/ray/tests:test_actor_failures is flaky", "ci_test_status_tracker"),
        (
            "CI test darwin://python/ray/tests:test_object_manager is consistently_failing",
            "ci_test_status_tracker",
        ),
        ("Release test llm_serve_correctness failed", "release_test_status_tracker"),
        (
            "Release test dataset_shuffle_push_based_sort_1tb.aws faling",
            "release_test_status_tracker",
        ),
        (
            "[CI] `linux://python/ray/train:test_torch_lightning_train` is failing/flaky on main.",
            "bazel_ci_target_tracker",
        ),
        (
            "[CI] `osx://python/ray/tests:test_gcs_fault_tolerance` is failing/flaky on master.",
            "bazel_ci_target_tracker",
        ),
        (
            "[release-test] `single_node_oom.aws_1712366943` failed",
            "bracket_release_test_tracker",
        ),
        ("[Flaking Test] Simple CustomResourceDefinition", "bracket_flaky_or_ci_failure_tracker"),
        (
            "[CI Failure]: shellcheck hook fails with find syntax error",
            "bracket_flaky_or_ci_failure_tracker",
        ),
    ]
    for title, expected_rule in automated_titles:
        res = detect_automated_tracker_issue(title)
        assert res.is_automated_tracker is True
        assert expected_rule in res.matched_rules

    human_titles = [
        "[CI] Add L4 machine type into machine pool for llm/batch tests",
        "[CI] Test target determination using LLM",
        "[RLlib] Update release test to use newer machine type",
        "[bug][serve.llm] AssertionError: failed to get hash of compiled graph",
        "Test failure: urlencoded parser returns wrong array for duplicate keys",
        "CI build fails on Windows when spaces exist in PATH",
    ]
    for title in human_titles:
        res = detect_automated_tracker_issue(title)
        assert res.is_automated_tracker is False, f"False positive on human issue: {title}"
        assert res.matched_rules == ()


def test_quarto_support_label_policy_leaves_global_label_map_unchanged() -> None:
    label_map = load_all_configs().label_map
    assert "quarto-dev/quarto-cli" in DEFAULT_REPO_EXCLUDED_RAW_LABELS
    assert "support" in DEFAULT_REPO_EXCLUDED_RAW_LABELS["quarto-dev/quarto-cli"]

    # Global Scenario 4 taxonomy MUST still map `support` -> `question` unchanged
    assert map_labels_strict(["support"], label_map) == ("question", ["question"])

    # Repo-scoped policy excludes `support` ONLY on quarto-dev/quarto-cli
    q_res = apply_repo_label_policy("quarto-dev/quarto-cli", ["support"])
    assert q_res.excluded_labels_hit == ("support",)
    assert q_res.filtered_labels == ()
    assert map_labels_strict(list(q_res.filtered_labels), label_map) == (None, [])

    # Co-occurring bug+support simplifies cleanly to bug without dropping the issue
    q_conflict = apply_repo_label_policy("QUARTO-DEV/QUARTO-CLI", ["bug", "Support"])
    assert q_conflict.excluded_labels_hit == ("Support",)
    assert q_conflict.filtered_labels == ("bug",)
    assert map_labels_strict(list(q_conflict.filtered_labels), label_map) == ("bug", ["bug"])

    # Other repos keep `support` unaffected by Quarto's policy
    other = apply_repo_label_policy("jekyll/jekyll", ["support"])
    assert other.excluded_labels_hit == ()
    assert other.filtered_labels == ("support",)


def test_stage_a_quarantines_rosters_and_policy_audit_serialization() -> None:
    assert "Lightning-AI/pytorch-lightning" in DEFAULT_QUARANTINED_REPOS
    assert "cli/cli" in DEFAULT_QUARANTINED_REPOS
    pl_reason = get_quarantine_reason("lightning-ai/pytorch-lightning")
    assert pl_reason is not None and "76%" in pl_reason and "47%" in pl_reason
    cli_reason = get_quarantine_reason("CLI/CLI")
    assert cli_reason is not None and "suspected-spam" in cli_reason
    assert get_quarantine_reason("astral-sh/uv") is None

    # Locked Stage A Scenario T2 roster invariants
    assert len(SCENARIO_T2_S1_REPOS) == 13
    assert len(SCENARIO_T2_S2_REPOS) == 24
    assert len(SCENARIO_T2_ROSTER) == 37
    assert SCENARIO_T2_S1_REPOS.isdisjoint(SCENARIO_T2_S2_REPOS)
    assert "cli/cli" not in SCENARIO_T2_ROSTER
    assert "Lightning-AI/pytorch-lightning" not in SCENARIO_T2_ROSTER
    expected_train_only = frozenset({"remix-run/react-router", "prometheus/prometheus"})
    assert expected_train_only == TRAIN_ONLY_REPOS
    assert TRAIN_ONLY_REPOS.issubset(SCENARIO_T2_S2_REPOS)

    # Repo-scoped exclusions keep post-triage question drift out without altering label_map.yaml
    for slug in (
        "quarto-dev/quarto-cli",
        "eslint/eslint",
        "ray-project/ray",
        "argoproj/argo-cd",
        "pytest-dev/pytest",
    ):
        assert slug in DEFAULT_REPO_EXCLUDED_RAW_LABELS

    policy = S2HygienePolicy()
    serialized = policy.to_audit_dict()
    assert serialized["normalize_form_prefixes"] is True
    assert serialized["exclude_automated_trackers"] is True
    assert serialized["repo_excluded_raw_labels"]["quarto-dev/quarto-cli"] == [
        "question",
        "support",
    ]
    assert serialized["repo_excluded_raw_labels"]["eslint/eslint"] == ["question"]
    assert "Lightning-AI/pytorch-lightning" in serialized["quarantined_repos"]
    assert "cli/cli" in serialized["quarantined_repos"]
    assert len(serialized["form_prefix_rules"]) >= 9
    assert len(serialized["tracker_rules"]) >= 5
