"""GARVIS FastAPI Application Factory & Complete Blueprint v4 Backend (Phase 4 + 5 UI hook).

Enforces:
- Strict C1-C8 security middleware & RFC 7807 `application/problem+json` error responses.
- SQLAlchemy 2.0 SQLite WAL persistence with append-only `AuditOverride` triggers.
- C5 SHA-256 verified ONNX/safetensors inference engine with automatic visible M1 TF-IDF fallback.
- C2 HMAC-SHA256 webhook verification (`401`) & persistent UUID replay protection (`409`).
- C4 SSRF-hardened read-only GitHub repository import (`follow_redirects=False`).
- C7 fail-closed dry-run invariant (zero GitHub write endpoints or mutations).
- Sliding-window per-client rate limiting (`429 Too Many Requests`).
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, File, Header, Query, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles
from sqlalchemy.orm import Session, sessionmaker
from starlette.exceptions import HTTPException as StarletteHTTPException

from triage import APP_FULL_NAME, APP_NAME, APP_TAGLINE, __version__
from triage.api.rate_limit import SlidingWindowRateLimiter
from triage.api.schemas import (
    BatchTriageRequest,
    ExplainRequest,
    FeedbackRequest,
    GitHubImportRequest,
    SandboxRequest,
    TriageIssueRequest,
)
from triage.api.service import (
    apply_human_feedback,
    compute_runtime_metrics,
    export_queue_csv,
    import_public_github_repo,
    list_audit_history,
    list_repositories_summary,
    load_evaluation_vault_data,
    load_offline_demo_bundle,
    parse_batch_upload_bytes,
    query_ranked_queue,
    run_sandbox_scenario,
    serialize_issue_detail,
    triage_and_persist_issue,
)
from triage.config import PROJECT_ROOT, AppSettings, get_settings
from triage.db.engine import (
    create_session_factory,
    create_sqlite_engine,
    init_db,
    verify_sqlite_pragmas,
)
from triage.db.repository import get_issue_detail
from triage.models.inference import FALLBACK_BANNER, TriageInferenceEngine
from triage.models.serialization import DEFAULT_MANIFEST_PATH
from triage.security.dry_run import assert_dry_run_enabled
from triage.security.errors import InvalidInputError, SecurityError
from triage.security.headers import SecurityHeadersMiddleware
from triage.security.manifest import verify_manifest
from triage.security.pii import SafeLogFilter
from triage.security.webhook import verify_and_record_webhook

logger = logging.getLogger("garvis.api")
if not any(isinstance(f, SafeLogFilter) for f in logger.filters):
    logger.addFilter(SafeLogFilter())


def _problem_response(
    *,
    status_code: int,
    problem_type: str,
    title: str,
    detail: str,
    instance: str | None = None,
    headers: dict[str, str] | None = None,
    errors: list[dict[str, Any]] | None = None,
) -> JSONResponse:
    body: dict[str, Any] = {
        "type": problem_type,
        "title": title,
        "status": status_code,
        "detail": detail,
    }
    if instance:
        body["instance"] = instance
    if errors is not None:
        body["errors"] = errors
    return JSONResponse(
        status_code=status_code,
        content=body,
        media_type="application/problem+json",
        headers=headers,
    )


def create_app(
    *,
    settings: AppSettings | None = None,
    db_path: Path | str | None = None,
    inference_engine: TriageInferenceEngine | None = None,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    rate_limit_requests: int = 180,
    rate_limit_window_seconds: float = 60.0,
    github_transport: Any = None,
) -> FastAPI:
    """Create a hardened, testable GARVIS FastAPI instance."""
    cfg = settings or get_settings()
    # Non-negotiable C7 safety check at startup: fail closed if dry-run was disabled
    assert_dry_run_enabled(cfg)

    resolved_db = db_path if db_path is not None else cfg.resolve_path(cfg.triage_db_path)
    sa_engine = create_sqlite_engine(resolved_db)
    init_db(sa_engine)
    session_factory: sessionmaker[Session] = create_session_factory(sa_engine)

    triage_engine = inference_engine or TriageInferenceEngine.from_manifest(
        manifest_path=manifest_path,
        base_dir=PROJECT_ROOT,
    )
    limiter = SlidingWindowRateLimiter(
        max_requests=rate_limit_requests,
        window_seconds=rate_limit_window_seconds,
    )

    app = FastAPI(
        title=f"{APP_NAME} — {APP_FULL_NAME}",
        description=f"{APP_TAGLINE}. Deterministic CPU GitHub issue auto-triage (DRY-RUN).",
        version=__version__,
        docs_url="/api/docs",
        redoc_url="/api/redoc",
    )

    app.state.settings = cfg
    app.state.sa_engine = sa_engine
    app.state.session_factory = session_factory
    app.state.triage_engine = triage_engine
    app.state.manifest_path = manifest_path
    app.state.rate_limiter = limiter
    app.state.github_transport = github_transport

    app.add_middleware(SecurityHeadersMiddleware)

    static_dir = PROJECT_ROOT / "static"
    if static_dir.is_dir():
        app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

    # ------------------------------------------------------------------
    # Global RFC 7807 Problem+JSON Exception Handlers
    # ------------------------------------------------------------------
    @app.exception_handler(SecurityError)
    async def _handle_security_error(request: Request, exc: SecurityError) -> JSONResponse:
        return _problem_response(
            status_code=exc.status_code,
            problem_type=exc.problem_type,
            title=exc.title,
            detail=exc.detail,
            instance=str(request.url.path),
        )

    @app.exception_handler(RequestValidationError)
    async def _handle_validation_error(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        safe_errors = [
            {"loc": list(err.get("loc", ())), "msg": str(err.get("msg", ""))}
            for err in exc.errors()
        ]
        return _problem_response(
            status_code=422,
            problem_type="urn:garvis:error:validation-failed",
            title="Request validation failed",
            detail="One or more request parameters failed strict schema validation.",
            instance=str(request.url.path),
            errors=safe_errors,
        )

    @app.exception_handler(StarletteHTTPException)
    async def _handle_http_exception(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        return _problem_response(
            status_code=exc.status_code,
            problem_type=f"urn:garvis:error:http-{exc.status_code}",
            title=f"HTTP {exc.status_code}",
            detail=str(exc.detail),
            instance=str(request.url.path),
        )

    # ------------------------------------------------------------------
    # Dependencies: DB Session & Rate Limiter
    # ------------------------------------------------------------------
    def get_db() -> Iterator[Session]:
        session = app.state.session_factory()
        try:
            yield session
        finally:
            session.close()

    def enforce_rate_limit(request: Request) -> None:
        client_host = request.client.host if request.client else "unknown"
        allowed, _remaining, retry_after = app.state.rate_limiter.check(client_host)
        if not allowed:
            raise StarletteHTTPException(
                status_code=429,
                detail=f"Rate limit exceeded. Retry after {retry_after:.1f}s.",
            )

    # ------------------------------------------------------------------
    # Health, Metrics & Manifest Transparency Endpoints
    # ------------------------------------------------------------------
    @app.get("/health", tags=["System"])
    @app.get("/api/v1/health", tags=["System"])
    def health() -> dict[str, Any]:
        pragmas = verify_sqlite_pragmas(app.state.sa_engine)
        eng: TriageInferenceEngine = app.state.triage_engine
        manifest_ok = False
        manifest_count = 0
        try:
            verified = verify_manifest(app.state.manifest_path, base_dir=PROJECT_ROOT)
            manifest_ok = True
            manifest_count = len(verified)
        except Exception:
            manifest_ok = False

        return {
            "status": "ok",
            "product": APP_NAME,
            "full_name": APP_FULL_NAME,
            "tagline": APP_TAGLINE,
            "version": __version__,
            "dry_run_enforced": True,
            "zero_llm_verified": True,
            "engine": {
                "active_model": eng.active_model_name,
                "fallback_active": eng.fallback_active,
                "status_banner": FALLBACK_BANNER if eng.fallback_active else "Primary Model Active",
                "fallback_reason": eng.fallback_reason,
            },
            "manifest": {
                "verified": manifest_ok,
                "artifact_count": manifest_count,
            },
            "database": pragmas,
        }

    @app.get("/metrics", tags=["System"])
    @app.get("/api/v1/metrics", tags=["System"])
    def metrics(db: Session = Depends(get_db)) -> dict[str, Any]:  # noqa: B008
        return compute_runtime_metrics(db, app.state.triage_engine)

    @app.get("/api/v1/evaluation", tags=["Evaluation"])
    def evaluation_vault() -> dict[str, Any]:
        return load_evaluation_vault_data()

    # ------------------------------------------------------------------
    # Repository, Queue, Issue Inspector & Export Endpoints
    # ------------------------------------------------------------------
    @app.get("/api/v1/repositories", tags=["Repositories"])
    def get_repositories(db: Session = Depends(get_db)) -> dict[str, Any]:  # noqa: B008
        repos = list_repositories_summary(db)
        return {"count": len(repos), "repositories": repos}

    @app.get("/api/v1/queue", tags=["Queue"])
    def get_queue(
        repo: str | None = Query(default=None),
        status_filter: str = Query(default="all"),
        primary_class: str | None = Query(default=None),
        q: str | None = Query(default=None, max_length=200),
        limit: int = Query(default=100, ge=1, le=500),
        offset: int = Query(default=0, ge=0),
        db: Session = Depends(get_db),  # noqa: B008
    ) -> dict[str, Any]:
        return query_ranked_queue(
            db,
            repo_full_name=repo,
            status_filter=status_filter,
            primary_class=primary_class,
            search_query=q,
            limit=limit,
            offset=offset,
        )

    @app.get("/api/v1/queue/export", tags=["Queue"])
    def export_queue(
        format: str = Query(default="csv", pattern="^(csv|json)$"),
        repo: str | None = Query(default=None),
        status_filter: str = Query(default="all"),
        primary_class: str | None = Query(default=None),
        db: Session = Depends(get_db),  # noqa: B008
    ) -> Response:
        data = query_ranked_queue(
            db,
            repo_full_name=repo,
            status_filter=status_filter,
            primary_class=primary_class,
            limit=500,
            offset=0,
        )
        if format == "json":
            return JSONResponse(
                content=data,
                headers={"Content-Disposition": 'attachment; filename="garvis_triage_queue.json"'},
            )
        csv_text = export_queue_csv(data["items"])
        return PlainTextResponse(
            content=csv_text,
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="garvis_triage_queue.csv"'},
        )

    @app.get("/api/v1/issues/{issue_id}", tags=["Issues"])
    def get_issue(
        issue_id: int,
        db: Session = Depends(get_db),  # noqa: B008
    ) -> dict[str, Any]:
        rec = get_issue_detail(db, issue_id)
        if rec is None:
            raise StarletteHTTPException(status_code=404, detail=f"Issue {issue_id} not found.")
        return serialize_issue_detail(rec)

    @app.post("/api/v1/issues/{issue_id}/explain", tags=["Issues"])
    def explain_issue(
        issue_id: int,
        req: ExplainRequest | None = None,
        _: None = Depends(enforce_rate_limit),  # noqa: B008
        db: Session = Depends(get_db),  # noqa: B008
    ) -> dict[str, Any]:
        rec = get_issue_detail(db, issue_id)
        if rec is None:
            raise StarletteHTTPException(status_code=404, detail=f"Issue {issue_id} not found.")
        mode = req.mode if req is not None else "auto"
        eng: TriageInferenceEngine = app.state.triage_engine
        text = f"{rec.title_sanitized}\n\n{rec.body_sanitized}"
        if (
            mode == "onnx_occlusion"
            and not eng.fallback_active
            and eng.embedder is not None
            and eng.m2_model is not None
        ):
            cal = eng.primary_calibrator or eng.m1_calibrator
            return eng.m2_model.explain_occlusion(
                text,
                eng.embedder,
                max_variants=16,
                top_k=5,
                temperature=cal.temperature,
            )
        return {
            "method": "tfidf_linear",
            "phrases": eng.m1_fallback.explain_influential_phrases(text, top_k=5),
        }

    # ------------------------------------------------------------------
    # Triage, Batch, Feedback, Audit, Import & Sandbox Endpoints
    # ------------------------------------------------------------------
    @app.post("/triage", tags=["Inference"])
    @app.post("/api/v1/triage", tags=["Inference"])
    def triage_single(
        req: TriageIssueRequest,
        _: None = Depends(enforce_rate_limit),  # noqa: B008
        db: Session = Depends(get_db),  # noqa: B008
    ) -> dict[str, Any]:
        return triage_and_persist_issue(
            db,
            app.state.triage_engine,
            repo_full_name=req.repo_full_name,
            title=req.title,
            body=req.body,
            source_type=req.source_type,
            issue_number=req.issue_number,
            persist=req.persist,
            include_attribution=req.include_attribution,
        )

    @app.post("/batch", tags=["Inference"])
    @app.post("/api/v1/batch", tags=["Inference"])
    def triage_batch_json(
        req: BatchTriageRequest,
        _: None = Depends(enforce_rate_limit),  # noqa: B008
        db: Session = Depends(get_db),  # noqa: B008
    ) -> dict[str, Any]:
        results = []
        for item in req.issues:
            results.append(
                triage_and_persist_issue(
                    db,
                    app.state.triage_engine,
                    repo_full_name=item.repo_full_name,
                    title=item.title,
                    body=item.body,
                    source_type="batch_upload",
                    issue_number=item.issue_number,
                    persist=item.persist,
                )
            )
        return {"processed": len(results), "dry_run_enforced": True, "results": results}

    @app.post("/api/v1/batch/upload", tags=["Inference"])
    async def triage_batch_upload(
        file: UploadFile = File(...),  # noqa: B008
        _: None = Depends(enforce_rate_limit),  # noqa: B008
        db: Session = Depends(get_db),  # noqa: B008
    ) -> dict[str, Any]:
        raw_bytes = await file.read()
        rows = parse_batch_upload_bytes(file.filename or "upload.jsonl", raw_bytes)
        processed = 0
        errors = 0
        for row in rows:
            try:
                triage_and_persist_issue(
                    db,
                    app.state.triage_engine,
                    repo_full_name=row["repo_full_name"],
                    title=row["title"],
                    body=row["body"],
                    source_type="batch_upload",
                    issue_number=row["issue_number"],
                    persist=True,
                )
                processed += 1
            except SecurityError:
                errors += 1
        return {
            "filename": file.filename,
            "processed": processed,
            "rejected_security_bounds": errors,
            "dry_run_enforced": True,
        }

    @app.post("/feedback", tags=["Review"])
    @app.post("/api/v1/feedback", tags=["Review"])
    def submit_feedback(
        req: FeedbackRequest,
        _: None = Depends(enforce_rate_limit),  # noqa: B008
        db: Session = Depends(get_db),  # noqa: B008
    ) -> dict[str, Any]:
        return apply_human_feedback(
            db,
            issue_id=req.issue_id,
            action=req.action,
            new_class=req.new_class,
            new_priority=req.new_priority,
            reviewer_note=req.reviewer_note,
        )

    @app.get("/api/v1/audit", tags=["Review"])
    def get_audit_log(
        limit: int = Query(default=100, ge=1, le=500),
        offset: int = Query(default=0, ge=0),
        db: Session = Depends(get_db),  # noqa: B008
    ) -> dict[str, Any]:
        return list_audit_history(db, limit=limit, offset=offset)

    @app.post("/import", tags=["Ingest"])
    @app.post("/api/v1/import/github", tags=["Ingest"])
    def import_github(
        req: GitHubImportRequest,
        _: None = Depends(enforce_rate_limit),  # noqa: B008
        db: Session = Depends(get_db),  # noqa: B008
    ) -> dict[str, Any]:
        return import_public_github_repo(
            db,
            app.state.triage_engine,
            app.state.settings,
            repo_full_name=req.repo_full_name,
            limit=req.limit,
            transport=app.state.github_transport,
        )

    @app.post("/api/v1/import/demo", tags=["Ingest"])
    def import_demo_bundle(
        _: None = Depends(enforce_rate_limit),  # noqa: B008
        db: Session = Depends(get_db),  # noqa: B008
    ) -> dict[str, Any]:
        return load_offline_demo_bundle(db, app.state.triage_engine)

    @app.post("/api/v1/sandbox/run", tags=["Sandbox"])
    def sandbox_run(
        req: SandboxRequest,
        _: None = Depends(enforce_rate_limit),  # noqa: B008
        db: Session = Depends(get_db),  # noqa: B008
    ) -> dict[str, Any]:
        return run_sandbox_scenario(db, app.state.triage_engine, scenario=req.scenario)

    # ------------------------------------------------------------------
    # C2 GitHub Webhook Endpoint (HMAC-SHA256 + Persistent SQLite Replay Guard)
    # ------------------------------------------------------------------
    @app.post("/webhooks/github", tags=["Webhooks"])
    @app.post("/api/v1/webhooks/github", tags=["Webhooks"])
    async def github_webhook(
        request: Request,
        x_hub_signature_256: str | None = Header(default=None),
        x_github_delivery: str | None = Header(default=None),
        x_github_event: str = Header(default="unknown"),
        db: Session = Depends(get_db),  # noqa: B008
    ) -> dict[str, Any]:
        raw_body = await request.body()
        if len(raw_body) > 1024 * 1024:
            raise InvalidInputError("Webhook payload exceeds 1 MB bound.")

        try:
            payload = json.loads(raw_body.decode("utf-8")) if raw_body else {}
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise InvalidInputError("Webhook body must be valid UTF-8 JSON.") from exc

        repo_name = (
            str(payload.get("repository", {}).get("full_name") or "")
            if isinstance(payload, dict)
            else None
        )

        # Fail closed on signature (401), delivery UUID (400), and replay (409) BEFORE triage
        delivery = verify_and_record_webhook(
            db,
            secret=app.state.settings.github_webhook_secret,
            raw_body=raw_body,
            signature_header=x_hub_signature_256,
            delivery_header=x_github_delivery,
            event_type=x_github_event,
            repo_full_name=repo_name or None,
        )

        if x_github_event == "ping":
            return {
                "status": "pong",
                "delivery_id": delivery.delivery_id,
                "dry_run_enforced": True,
            }

        if x_github_event != "issues" or not isinstance(payload, dict):
            return {
                "status": "ignored_event",
                "event": x_github_event,
                "delivery_id": delivery.delivery_id,
                "dry_run_enforced": True,
            }

        action = str(payload.get("action") or "")
        issue_obj = payload.get("issue")
        if action not in {"opened", "edited", "reopened"} or not isinstance(issue_obj, dict):
            return {
                "status": "ignored_action",
                "action": action,
                "delivery_id": delivery.delivery_id,
                "dry_run_enforced": True,
            }
        if "pull_request" in issue_obj:
            return {
                "status": "ignored_pull_request",
                "delivery_id": delivery.delivery_id,
                "dry_run_enforced": True,
            }

        created_dt = None
        if issue_obj.get("created_at"):
            created_dt = datetime.fromisoformat(str(issue_obj["created_at"]).replace("Z", "+00:00"))
        issue_num = int(issue_obj["number"]) if issue_obj.get("number") is not None else None
        out = triage_and_persist_issue(
            db,
            app.state.triage_engine,
            repo_full_name=repo_name or "garvis-demo/webhook",
            title=str(issue_obj.get("title") or ""),
            body=str(issue_obj.get("body") or ""),
            source_type="webhook",
            issue_number=issue_num,
            external_id=f"webhook:{delivery.delivery_id}",
            created_at_github=created_dt,
            persist=True,
        )
        return {
            "status": "triaged",
            "delivery_id": delivery.delivery_id,
            "dry_run_enforced": True,
            "issue": out["issue"],
        }

    # Register Phase 5 server-rendered Atelier Tactical Console routes when available
    try:
        from triage.api.ui_routes import register_ui_routes

        register_ui_routes(app, get_db=get_db, enforce_rate_limit=enforce_rate_limit)
    except ImportError:
        pass

    return app
