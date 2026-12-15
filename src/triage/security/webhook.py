"""C2 GitHub Webhook HMAC-SHA256 Verification & Persistent Replay Protection."""

from __future__ import annotations

import hashlib
import hmac
import re
import uuid

from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from triage.db.models import WebhookDelivery
from triage.security.errors import (
    WebhookDeliveryHeaderError,
    WebhookReplayError,
    WebhookSignatureError,
)

_SIGNATURE_RE = re.compile(r"^sha256=([0-9a-f]{64})$")


def compute_github_signature(secret: str, raw_body: bytes) -> str:
    """Compute canonical GitHub `X-Hub-Signature-256` header value."""
    if not secret:
        raise WebhookSignatureError("Webhook secret is not configured.")
    digest = hmac.new(secret.encode("utf-8"), raw_body, hashlib.sha256).hexdigest()
    return f"sha256={digest}"


def verify_github_signature(
    secret: str,
    raw_body: bytes,
    signature_header: str | None,
) -> None:
    """Verify `X-Hub-Signature-256` in constant time via `hmac.compare_digest`."""
    if not secret:
        raise WebhookSignatureError("Webhook verification failed: server secret is not configured.")
    if not signature_header:
        raise WebhookSignatureError("Missing X-Hub-Signature-256 header.")

    normalized_sig = signature_header.strip().lower()
    if not _SIGNATURE_RE.fullmatch(normalized_sig):
        raise WebhookSignatureError("Malformed X-Hub-Signature-256 header format.")

    expected = compute_github_signature(secret, raw_body)
    if not hmac.compare_digest(normalized_sig, expected):
        raise WebhookSignatureError("Webhook HMAC-SHA256 signature mismatch.")


def validate_delivery_id(delivery_header: str | None) -> str:
    """Validate and canonicalize `X-GitHub-Delivery` UUID header."""
    if not delivery_header or not delivery_header.strip():
        raise WebhookDeliveryHeaderError("Missing X-GitHub-Delivery header.")
    try:
        parsed = uuid.UUID(delivery_header.strip())
    except ValueError as exc:
        raise WebhookDeliveryHeaderError(
            "Malformed X-GitHub-Delivery header: must be a valid UUID."
        ) from exc
    return str(parsed)


def verify_and_record_webhook(
    session: Session,
    *,
    secret: str,
    raw_body: bytes,
    signature_header: str | None,
    delivery_header: str | None,
    event_type: str,
    repo_full_name: str | None = None,
) -> WebhookDelivery:
    """Verify HMAC-SHA256 signature, validate UUID delivery ID, and atomically guard replays."""
    # Fail closed on signature and delivery header BEFORE any DB write.
    verify_github_signature(secret, raw_body, signature_header)
    delivery_id = validate_delivery_id(delivery_header)

    payload_sha256 = hashlib.sha256(raw_body).hexdigest()
    record = WebhookDelivery(
        delivery_id=delivery_id,
        event_type=event_type[:64] if event_type else "unknown",
        repo_full_name=repo_full_name[:205] if repo_full_name else None,
        payload_sha256=payload_sha256,
    )

    try:
        session.add(record)
        session.commit()
    except IntegrityError as exc:
        session.rollback()
        raise WebhookReplayError(
            f"Webhook delivery '{delivery_id}' was already processed."
        ) from exc

    session.refresh(record)
    return record
