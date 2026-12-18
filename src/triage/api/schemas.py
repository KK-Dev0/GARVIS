"""Strict Pydantic v2 API request and response schemas for GARVIS (Phase 4)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class StrictRequest(BaseModel):
    """Reject unknown request fields cleanly (HTTP 422)."""

    model_config = ConfigDict(extra="forbid")


class TriageIssueRequest(StrictRequest):
    """Single-issue triage submission payload."""

    repo_full_name: str = Field(default="garvis-demo/sandbox", min_length=3, max_length=205)
    title: str = Field(min_length=1, max_length=25000)
    body: str = Field(default="", max_length=250000)
    issue_number: int | None = Field(default=None, ge=1)
    source_type: Literal[
        "sample_demo",
        "github_import",
        "batch_upload",
        "webhook",
        "sandbox_adversarial",
        "api_triage",
    ] = "api_triage"
    persist: bool = True
    include_attribution: bool = False


class BatchTriageRequest(StrictRequest):
    """Batch JSON triage submission bounded to 500 issues (Blueprint §12.3)."""

    issues: list[TriageIssueRequest] = Field(min_length=1, max_length=500)


class FeedbackRequest(StrictRequest):
    """Human maintainer review, acceptance, or manual override request."""

    issue_id: int = Field(ge=1)
    action: Literal[
        "accept",
        "override_class",
        "override_priority",
        "override_both",
        "mark_security",
    ]
    new_class: Literal["bug", "feature", "documentation", "question"] | None = None
    new_priority: Literal["P0", "P1", "P2", "P3"] | None = None
    reviewer_note: str = Field(default="", max_length=2000)


class GitHubImportRequest(StrictRequest):
    """SSRF-validated read-only public GitHub repository import request."""

    repo_full_name: str = Field(min_length=3, max_length=205)
    limit: int = Field(default=20, ge=1, le=100)


class SandboxRequest(StrictRequest):
    """One-click deterministic adversarial sandbox probe selector."""

    scenario: Literal[
        "keyword_stuffed_p0",
        "bidi_prompt_injection",
        "xss_markdown_attack",
        "secret_leak_issue",
        "ambiguous_two_word",
        "non_english_zh",
    ]


class ExplainRequest(StrictRequest):
    """On-demand phrase attribution mode selector."""

    mode: Literal["auto", "linear", "onnx_occlusion"] = "auto"


class ProblemDetail(BaseModel):
    """RFC 7807 application/problem+json error envelope."""

    type: str
    title: str
    status: int
    detail: str
    instance: str | None = None
    errors: list[dict[str, Any]] | None = None
