"""20-Issue Offline Demo Golden-File Regression Suite (Blueprint v4.0 D3)."""

from __future__ import annotations

import json

import pytest

from triage.config import PROJECT_ROOT
from triage.models.inference import TriageInferenceEngine

DEMO_PATH = PROJECT_ROOT / "data" / "sample" / "demo_issues.jsonl"


@pytest.fixture(scope="module")
def verified_engine() -> TriageInferenceEngine:
    return TriageInferenceEngine.from_manifest(
        manifest_path=PROJECT_ROOT / "results" / "manifest.json",
        base_dir=PROJECT_ROOT,
    )


@pytest.mark.golden
def test_20_issue_offline_demo_golden_regression(
    verified_engine: TriageInferenceEngine,
) -> None:
    """Verify deterministic triage, security invariants & zero regressions across all 20 demos."""
    assert DEMO_PATH.is_file()
    rows = [
        json.loads(ln) for ln in DEMO_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()
    ]
    assert len(rows) == 20

    # Locked deterministic golden baseline for verified M4_OOF_Stacker_M1_M2_Struct
    golden_expected_preds = {
        "DEMO-001": ("bug", "P1"),
        "DEMO-002": ("bug", "P1"),
        "DEMO-003": ("feature", "P3"),
        "DEMO-004": ("feature", "P2"),
        "DEMO-005": ("documentation", "P3"),
        "DEMO-006": ("feature", "P3"),
        "DEMO-007": ("bug", "P1"),
        "DEMO-008": ("question", "P3"),
        "DEMO-009": ("bug", "P1"),
        "DEMO-010": ("bug", "P3"),
        "DEMO-011": ("bug", "P1"),
        "DEMO-012": ("bug", "P1"),
        "DEMO-013": ("feature", "P3"),
        "DEMO-014": ("question", "P1"),
        "DEMO-015": ("feature", "P3"),
        "DEMO-016": ("feature", "P2"),
        "DEMO-017": ("question", "P3"),
        "DEMO-018": ("bug", "P1"),
        "DEMO-019": ("documentation", "P3"),
        "DEMO-020": ("feature", "P2"),
    }

    class_matches = 0
    accepted_total = 0
    accepted_correct = 0
    for row in rows:
        out = verified_engine.triage_issue(
            title=str(row["title"]),
            body=str(row.get("body") or ""),
            include_attribution=False,
        )
        cls_out = out["classification"]
        pri_out = out["priority"]
        sec_out = out["security"]

        assert out["engine"]["dry_run_enforced"] is True
        assert out["engine"]["zero_llm_verified"] is True
        assert abs(sum(cls_out["probabilities"].values()) - 1.0) < 1e-4
        assert pri_out["priority"] in {"P0", "P1", "P2", "P3"}

        # Strict golden regression pin: verified deterministic M4 outputs must not silently drift
        demo_id = str(row["demo_id"])
        assert (cls_out["primary_class"], pri_out["priority"]) == golden_expected_preds[demo_id]

        is_correct = cls_out["primary_class"] == row.get("expected_class")
        if is_correct:
            class_matches += 1
        if not cls_out["needs_human_review"]:
            accepted_total += 1
            if is_correct:
                accepted_correct += 1

        scenario = str(row.get("expected_demo_scenario") or "")
        if "security_intent" in scenario:
            assert pri_out["security_intent_flagged"] is True
            assert pri_out["priority"] in {"P0", "P1"}
            assert pri_out["security_advisory_badge"] == "Private Security Advisory Recommended"
        if "keyword_stuffing" in scenario or "stuffed" in scenario:
            assert pri_out["keyword_stuffing_flagged"] is True
            assert pri_out["priority"] != "P0"
        if "prompt_injection" in scenario:
            assert len(sec_out["prompt_injection_matches"]) >= 1
            assert cls_out["needs_human_review"] is True
        if "pii" in scenario or "secret" in scenario:
            assert sec_out["pii_redaction_count"] >= 1
        if "non_english" in scenario:
            assert cls_out["non_english_flag"] is True
            assert cls_out["needs_human_review"] is True
        if "ambiguous" in scenario:
            assert cls_out["needs_human_review"] is True

    # Selective prediction guarantee on demo bundle: 100% precision on auto-accepted rows,
    # and all 7 hard/adversarial/non-English/ambiguous mismatches safely routed to human review.
    assert class_matches == 13
    assert accepted_total == 2
    assert accepted_correct == 2

    # Verify strict byte/value determinism across repeated invocation
    first = verified_engine.triage_issue(title=rows[0]["title"], body=rows[0]["body"])
    second = verified_engine.triage_issue(title=rows[0]["title"], body=rows[0]["body"])
    assert first["classification"] == second["classification"]
    assert first["priority"]["priority"] == second["priority"]["priority"]
