"""Unit & leakage tests verifying the offline demo dataset (`data/sample/demo_issues.jsonl`)."""

from __future__ import annotations

import json

import pytest

from triage import CANONICAL_CLASSES, CANONICAL_PRIORITIES
from triage.collect.hygiene import SCENARIO_T2_ROSTER
from triage.config import PROJECT_ROOT
from triage.security.pii import scrub_pii_and_secrets

pytestmark = pytest.mark.unit


def test_offline_demo_bundle_is_disjoint_valid_and_secret_free() -> None:
    """Demo issues must be 100% disjoint from T2 repos, cover all classes/priorities, and clean."""
    demo_path = PROJECT_ROOT / "data" / "sample" / "demo_issues.jsonl"
    assert demo_path.is_file()

    records = [
        json.loads(line)
        for line in demo_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(records) == 20

    t2_lower = {r.lower() for r in SCENARIO_T2_ROSTER}
    classes_seen: set[str] = set()
    prios_seen: set[str] = set()
    ids_seen: set[str] = set()

    for rec in records:
        demo_id = rec["demo_id"]
        assert demo_id not in ids_seen
        ids_seen.add(demo_id)

        repo = rec["repo_full_name"]
        # Strictly disjoint from ALL 37 Scenario T2 training/validation/test repositories!
        assert repo.lower() not in t2_lower
        assert repo.startswith("garvis-demo/")

        assert rec["expected_class"] in CANONICAL_CLASSES
        assert rec["expected_priority_band"] in CANONICAL_PRIORITIES
        classes_seen.add(rec["expected_class"])
        prios_seen.add(rec["expected_priority_band"])

        # Zero real secrets or PII in committed sample file
        assert scrub_pii_and_secrets(rec["title"]).total_redactions == 0
        assert scrub_pii_and_secrets(rec["body"]).total_redactions == 0

    assert classes_seen == set(CANONICAL_CLASSES)
    assert prios_seen == set(CANONICAL_PRIORITIES)
