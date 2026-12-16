"""Unit and adversarial tests for approved CF5 priority mapping & repo-scoped isolation."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from triage.clean.priority_labels import PriorityLabelMapper, map_priority_labels_strict
from triage.config import PriorityMapConfig, load_all_configs

pytestmark = pytest.mark.unit


def test_priority_map_yaml_cf5_config_loads_and_excludes_rejected_aliases() -> None:
    """Approved CF5 `data/priority_map.yaml` loads cleanly with baseline `security` removed."""
    cfg = load_all_configs().priority_map
    all_global = {a.strip().lower() for vals in cfg.mapping.values() for a in vals}

    # Removed baseline & explicitly rejected aliases must NOT appear anywhere globally
    forbidden = {
        "security",
        "type-security",
        "type:security",
        "moderate",
        "release-blocker",
        "priority/release-blocker",
        "priority/backlog",
        "priority/p4",
    }
    assert all_global.isdisjoint(forbidden)

    # Repo-scoped aliases must NOT appear globally
    assert "p-critical" not in all_global
    assert "p-high" not in all_global
    assert "p-medium" not in all_global
    assert "p-low" not in all_global
    assert "critical" not in all_global
    assert "priority/p0" not in all_global

    # Guardrails preserved untouched
    assert cfg.guardrails.security_with_trace_min_level == "P1"
    assert cfg.guardrails.uncorroborated_keyword_max_level == "P1"


@pytest.mark.adversarial
def test_repo_scoped_priority_aliases_never_leak_across_repositories() -> None:
    """Adversarial isolation: repo-scoped aliases MUST NOT match outside their designated repo."""
    mapper = PriorityLabelMapper()

    # 1. `priority/p0` applies ONLY to `moby/moby`, NEVER to `pingcap/tidb` (93.2% feature epics)
    moby_res = mapper.map_labels("moby/moby", ["kind/bug", "priority/P0"])
    assert moby_res.canonical_priority == "P0"
    assert moby_res.matched_repo_scoped_aliases == ("priority/p0",)

    tidb_res = mapper.map_labels("pingcap/tidb", ["type/feature-request", "priority/P0"])
    assert tidb_res.canonical_priority is None
    assert tidb_res.matched_repo_scoped_aliases == ()

    k8s_res = mapper.map_labels("kubernetes/kubernetes", ["priority/p0"])
    assert k8s_res.canonical_priority is None

    # 2. Rust `P-*` namespace applies ONLY to `rust-lang/rust`
    for raw_lbl, exp_lvl in [
        ("P-critical", "P0"),
        ("P-high", "P1"),
        ("P-medium", "P2"),
        ("P-low", "P3"),
    ]:
        ok = mapper.map_labels("rust-lang/rust", [raw_lbl])
        assert ok.canonical_priority == exp_lvl
        assert ok.matched_repo_scoped_aliases == (raw_lbl.lower(),)
        leaked = mapper.map_labels("python/cpython", [raw_lbl])
        assert leaked.canonical_priority is None

    # 3. Bare `Critical` applies ONLY to `golang/go`
    go_res = mapper.map_labels("golang/go", ["Critical", "BugReport"])
    assert go_res.canonical_priority == "P0"
    assert go_res.matched_repo_scoped_aliases == ("critical",)

    other_crit = mapper.map_labels("scikit-learn/scikit-learn", ["Critical"])
    assert other_crit.canonical_priority is None


def test_removed_security_and_rejected_aliases_return_none_everywhere() -> None:
    """Baseline `security` and all 7 rejected aliases produce None across all repos."""
    mapper = PriorityLabelMapper()
    rejected = [
        "security",
        "Security",
        "type-security",
        "type:security",
        "Moderate",
        "release-blocker",
        "priority/release-blocker",
        "priority/backlog",
        "priority/P4",
    ]
    for repo in (
        "golang/go",
        "python/cpython",
        "pingcap/tidb",
        "kubernetes/kubernetes",
        "moby/moby",
    ):
        res = mapper.map_labels(repo, rejected)
        assert res.canonical_priority is None
        assert res.has_conflict is False


def test_priority_conflict_precedence_and_schema_validation() -> None:
    """Multi-level conflicts resolve deterministically `P0 > P1 > P2 > P3` and bad schemas fail."""
    res = map_priority_labels_strict(
        "pingcap/tidb",
        ["severity/critical", "priority/P2", "severity/minor"],
    )
    assert res.canonical_priority == "P0"
    assert res.matched_levels == ("P0", "P2", "P3")
    assert res.has_conflict is True

    # Invalid repo key or global/scoped duplicate must raise ValidationError
    with pytest.raises(ValidationError):
        PriorityMapConfig(
            levels=["P0", "P1", "P2", "P3"],
            mapping={"P0": ["p0"], "P1": ["p1"], "P2": ["p2"], "P3": ["p3"]},
            repo_scoped_mapping={"invalid_repo_slug": {"P0": ["critical"]}},
            guardrails={
                "security_with_trace_min_level": "P1",
                "uncorroborated_keyword_max_level": "P1",
            },
        )

    with pytest.raises(ValidationError):
        PriorityMapConfig(
            levels=["P0", "P1", "P2", "P3"],
            mapping={"P0": ["p0"], "P1": ["p1"], "P2": ["p2"], "P3": ["p3"]},
            repo_scoped_mapping={"golang/go": {"P0": ["p0"]}},
            guardrails={
                "security_with_trace_min_level": "P1",
                "uncorroborated_keyword_max_level": "P1",
            },
        )
