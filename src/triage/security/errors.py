"""Typed security exception hierarchy mapped to RFC 7807 Problem+JSON status codes."""

from __future__ import annotations


class SecurityError(Exception):
    """Base exception for all GARVIS security control violations."""

    status_code: int = 400
    problem_type: str = "urn:garvis:error:security"
    title: str = "Security policy violation"

    def __init__(self, detail: str) -> None:
        super().__init__(detail)
        self.detail = detail

    def to_problem_dict(self) -> dict[str, object]:
        """Serialize into an RFC 7807 Problem+JSON payload."""
        return {
            "type": self.problem_type,
            "title": self.title,
            "status": self.status_code,
            "detail": self.detail,
        }


class PayloadTooLargeError(SecurityError):
    """Raised when title (>300 chars) or body (>20,000 chars) exceeds C1 limits."""

    status_code = 413
    problem_type = "urn:garvis:error:payload-too-large"
    title = "Payload exceeds configured character limit"


class InvalidInputError(SecurityError):
    """Raised when untrusted input fails structural or type validation."""

    status_code = 422
    problem_type = "urn:garvis:error:invalid-input"
    title = "Invalid untrusted input"


class WebhookSignatureError(SecurityError):
    """Raised when X-Hub-Signature-256 verification fails or secret is unconfigured."""

    status_code = 401
    problem_type = "urn:garvis:error:webhook-signature-invalid"
    title = "Invalid or missing GitHub webhook signature"


class WebhookDeliveryHeaderError(SecurityError):
    """Raised when X-GitHub-Delivery UUID header is missing or malformed."""

    status_code = 400
    problem_type = "urn:garvis:error:webhook-delivery-invalid"
    title = "Invalid or missing X-GitHub-Delivery header"


class WebhookReplayError(SecurityError):
    """Raised when a previously seen X-GitHub-Delivery UUID is replayed (C2)."""

    status_code = 409
    problem_type = "urn:garvis:error:webhook-replay"
    title = "Duplicate webhook delivery rejected"


class SSRFViolationError(SecurityError):
    """Raised when repository identifier or outbound URL violates C4 SSRF allowlist."""

    status_code = 422
    problem_type = "urn:garvis:error:ssrf-violation"
    title = "Disallowed repository identifier or outbound URL"


class DryRunViolationError(SecurityError):
    """Raised when any GitHub write operation or non-dry-run action is attempted (C7)."""

    status_code = 403
    problem_type = "urn:garvis:error:dry-run-violation"
    title = "GitHub write operations are disabled in dry-run mode"


class UnsafeArtifactFormatError(SecurityError):
    """Raised when attempting to register or load forbidden pickle/joblib/unsafe files (C5)."""

    status_code = 500
    problem_type = "urn:garvis:error:unsafe-artifact-format"
    title = "Forbidden model artifact format"


class ManifestIntegrityError(SecurityError):
    """Raised when SHA-256 manifest verification fails (triggers M1 fallback in Phase 3+)."""

    status_code = 500
    problem_type = "urn:garvis:error:manifest-integrity"
    title = "Artifact SHA-256 manifest verification failed"
