"""Server-Rendered Jinja2 + HTMX Atelier Tactical Console UI Routes (Phase 5).

Follows Blueprint v4.0 §12 strictly:
- Zero React/Vite/Node toolchain; pure semantic HTML5 + custom CSS + Jinja2 + HTMX + Alpine CSP.
- Five core operational views: Queue (`/`), Issue Inspector (`/issues/{id}`), Ingest & Sandbox
  (`/import`), Evaluation Vault (`/eval`), and Model Card & Security (`/about`).
- All interactive POST actions respect C1–C8 security boundaries and dry-run invariants.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from fastapi import Depends, FastAPI, File, Form, Query, Request, UploadFile
from fastapi.responses import HTMLResponse, RedirectResponse, Response
from fastapi.templating import Jinja2Templates
from sqlalchemy.orm import Session
from starlette.exceptions import HTTPException as StarletteHTTPException

from triage.api.service import (
    apply_human_feedback,
    compute_runtime_metrics,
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
from triage.config import PROJECT_ROOT
from triage.db.repository import get_issue_detail
from triage.models.inference import TriageInferenceEngine
from triage.security.errors import SecurityError


def _build_telemetry_ctx(app: FastAPI) -> dict[str, Any]:
    eng: TriageInferenceEngine = app.state.triage_engine
    short_name = "M1 TF-IDF" if eng.fallback_active else "M4 OOF + BGE-INT8"
    return {
        "fallback_active": eng.fallback_active,
        "engine_short": short_name,
        "p95_label": "225MS (BENCH)" if not eng.fallback_active else "81MS (FALLBACK)",
    }


def _build_curve_svg_points(vault: dict[str, Any]) -> str:
    cal = vault.get("calibration")
    if not cal:
        return ""
    curve = cal.get("splits", {}).get("test_repos", {}).get("coverage_precision_curve") or []
    pts: list[tuple[float, float]] = []
    for row in curve:
        cov = row.get("coverage")
        prec = row.get("accepted_precision")
        if cov is None or prec is None:
            continue
        x = 48.0 + float(cov) * 347.0
        y = 180.0 - float(prec) * 160.0
        pts.append((x, y))
    pts.sort(key=lambda p: p[0])
    return " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)


def register_ui_routes(
    app: FastAPI,
    *,
    get_db: Callable[..., Any],
    enforce_rate_limit: Callable[..., Any],
) -> None:
    """Mount all Phase 5 Jinja2/HTMX views onto `app`."""
    templates_dir = PROJECT_ROOT / "templates"
    if not templates_dir.is_dir():
        return
    templates = Jinja2Templates(directory=str(templates_dir))

    @app.get("/favicon.ico", include_in_schema=False)
    def ui_favicon() -> Response:
        return Response(status_code=204)

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    @app.get("/queue", response_class=HTMLResponse, include_in_schema=False)
    def ui_queue(
        request: Request,
        repo: str | None = Query(default=None),
        status_filter: str = Query(default="all"),
        primary_class: str | None = Query(default=None),
        q: str | None = Query(default=None),
        db: Session = Depends(get_db),  # noqa: B008
    ) -> HTMLResponse:
        queue = query_ranked_queue(
            db,
            repo_full_name=repo,
            status_filter=status_filter,
            primary_class=primary_class,
            search_query=q,
            limit=100,
        )
        repos = list_repositories_summary(db)
        metrics = compute_runtime_metrics(db, app.state.triage_engine)
        return templates.TemplateResponse(
            request=request,
            name="queue.html",
            context={
                "active_nav": "queue",
                "telemetry": _build_telemetry_ctx(app),
                "queue": queue,
                "repos": repos,
                "metrics": metrics,
                "filters": {
                    "repo": repo or "all",
                    "status_filter": status_filter,
                    "primary_class": primary_class or "all",
                    "q": q or "",
                },
            },
        )

    @app.get("/ui/partials/queue-rows", response_class=HTMLResponse, include_in_schema=False)
    def ui_queue_rows_partial(
        request: Request,
        repo: str | None = Query(default=None),
        status_filter: str = Query(default="all"),
        primary_class: str | None = Query(default=None),
        q: str | None = Query(default=None),
        db: Session = Depends(get_db),  # noqa: B008
    ) -> HTMLResponse:
        queue = query_ranked_queue(
            db,
            repo_full_name=repo,
            status_filter=status_filter,
            primary_class=primary_class,
            search_query=q,
            limit=100,
        )
        return templates.TemplateResponse(
            request=request,
            name="partials/queue_rows.html",
            context={"queue": queue},
        )

    @app.post("/ui/actions/load-demo", response_class=HTMLResponse, include_in_schema=False)
    def ui_action_load_demo(
        request: Request,
        _: None = Depends(enforce_rate_limit),  # noqa: B008
        db: Session = Depends(get_db),  # noqa: B008
    ) -> HTMLResponse:
        load_offline_demo_bundle(db, app.state.triage_engine)
        queue = query_ranked_queue(db, limit=100)
        return templates.TemplateResponse(
            request=request,
            name="partials/queue_rows.html",
            context={"queue": queue},
        )

    @app.post("/ui/actions/accept/{issue_id}", response_class=HTMLResponse, include_in_schema=False)
    def ui_action_accept(
        issue_id: int,
        request: Request,
        _: None = Depends(enforce_rate_limit),  # noqa: B008
        db: Session = Depends(get_db),  # noqa: B008
    ) -> HTMLResponse:
        apply_human_feedback(
            db,
            issue_id=issue_id,
            action="accept",
            reviewer_note="Quick accept from triage queue.",
        )
        queue = query_ranked_queue(db, limit=100)
        return templates.TemplateResponse(
            request=request,
            name="partials/queue_rows.html",
            context={"queue": queue},
        )

    @app.get("/issues/{issue_id}", response_class=HTMLResponse, include_in_schema=False)
    def ui_issue_detail(
        issue_id: int,
        request: Request,
        db: Session = Depends(get_db),  # noqa: B008
    ) -> HTMLResponse:
        rec = get_issue_detail(db, issue_id)
        if rec is None:
            raise StarletteHTTPException(status_code=404, detail=f"Issue {issue_id} not found.")
        return templates.TemplateResponse(
            request=request,
            name="detail.html",
            context={
                "active_nav": "queue",
                "telemetry": _build_telemetry_ctx(app),
                "issue": serialize_issue_detail(rec),
            },
        )

    @app.post(
        "/ui/partials/explain/{issue_id}", response_class=HTMLResponse, include_in_schema=False
    )
    def ui_explain_partial(
        issue_id: int,
        request: Request,
        mode: str = Query(default="linear"),
        _: None = Depends(enforce_rate_limit),  # noqa: B008
        db: Session = Depends(get_db),  # noqa: B008
    ) -> HTMLResponse:
        rec = get_issue_detail(db, issue_id)
        if rec is None:
            raise StarletteHTTPException(status_code=404, detail=f"Issue {issue_id} not found.")
        eng: TriageInferenceEngine = app.state.triage_engine
        text = f"{rec.title_sanitized}\n\n{rec.body_sanitized}"
        if (
            mode == "onnx_occlusion"
            and not eng.fallback_active
            and eng.embedder is not None
            and eng.m2_model is not None
        ):
            cal = eng.primary_calibrator or eng.m1_calibrator
            explanation = eng.m2_model.explain_occlusion(
                text, eng.embedder, max_variants=16, top_k=5, temperature=cal.temperature
            )
        else:
            explanation = {
                "method": "tfidf_linear",
                "phrases": eng.m1_fallback.explain_influential_phrases(text, top_k=5),
            }
        return templates.TemplateResponse(
            request=request,
            name="partials/explain_panel.html",
            context={"explanation": explanation},
        )

    @app.post("/ui/issues/{issue_id}/feedback", include_in_schema=False)
    def ui_submit_feedback(
        issue_id: int,
        action: str = Form(...),
        new_class: str = Form(default=""),
        new_priority: str = Form(default=""),
        reviewer_note: str = Form(default=""),
        _: None = Depends(enforce_rate_limit),  # noqa: B008
        db: Session = Depends(get_db),  # noqa: B008
    ) -> RedirectResponse:
        apply_human_feedback(
            db,
            issue_id=issue_id,
            action=action,
            new_class=new_class or None,
            new_priority=new_priority or None,
            reviewer_note=reviewer_note,
        )
        return RedirectResponse(url=f"/issues/{issue_id}", status_code=303)

    @app.get("/import", response_class=HTMLResponse, include_in_schema=False)
    def ui_import_page(request: Request) -> HTMLResponse:
        return templates.TemplateResponse(
            request=request,
            name="import.html",
            context={
                "active_nav": "import",
                "telemetry": _build_telemetry_ctx(app),
                "flash": None,
            },
        )

    @app.post("/ui/import/single", response_class=HTMLResponse, include_in_schema=False)
    def ui_import_single(
        request: Request,
        repo_full_name: str = Form(...),
        title: str = Form(...),
        body: str = Form(default=""),
        _: None = Depends(enforce_rate_limit),  # noqa: B008
        db: Session = Depends(get_db),  # noqa: B008
    ) -> HTMLResponse:
        try:
            out = triage_and_persist_issue(
                db,
                app.state.triage_engine,
                repo_full_name=repo_full_name,
                title=title,
                body=body,
                source_type="api_triage",
                persist=True,
            )
            iss = out["issue"]
            flash = {
                "kind": "ok",
                "title": "Issue Triaged",
                "message": (
                    f"Classified as {iss['effective_class']} / {iss['effective_priority']} "
                    f"(DRY-RUN persisted)."
                ),
                "issue_id": iss["id"],
            }
        except SecurityError as exc:
            flash = {"kind": "error", "title": exc.title, "message": exc.detail}
        return templates.TemplateResponse(
            request=request,
            name="import.html",
            context={
                "active_nav": "import",
                "telemetry": _build_telemetry_ctx(app),
                "flash": flash,
            },
        )

    @app.post("/ui/import/demo", response_class=HTMLResponse, include_in_schema=False)
    def ui_import_demo(
        request: Request,
        _: None = Depends(enforce_rate_limit),  # noqa: B008
        db: Session = Depends(get_db),  # noqa: B008
    ) -> HTMLResponse:
        res = load_offline_demo_bundle(db, app.state.triage_engine)
        flash = {
            "kind": "ok",
            "title": "Offline Demo Loaded",
            "message": (
                f"Loaded {res['loaded_new']} new issues "
                f"({res['skipped_existing']} already present)."
            ),
        }
        return templates.TemplateResponse(
            request=request,
            name="import.html",
            context={
                "active_nav": "import",
                "telemetry": _build_telemetry_ctx(app),
                "flash": flash,
            },
        )

    @app.post("/ui/import/github", response_class=HTMLResponse, include_in_schema=False)
    def ui_import_github(
        request: Request,
        repo_full_name: str = Form(...),
        limit: int = Form(default=15),
        _: None = Depends(enforce_rate_limit),  # noqa: B008
        db: Session = Depends(get_db),  # noqa: B008
    ) -> HTMLResponse:
        try:
            res = import_public_github_repo(
                db,
                app.state.triage_engine,
                app.state.settings,
                repo_full_name=repo_full_name,
                limit=limit,
                transport=app.state.github_transport,
            )
            flash = {
                "kind": "ok",
                "title": "Public Repo Imported (DRY-RUN)",
                "message": (
                    f"{res['repo_full_name']}: {res['imported_new']} imported, "
                    f"{res['skipped_pull_requests']} PRs excluded."
                ),
            }
        except (SecurityError, Exception) as exc:
            flash = {"kind": "error", "title": "Import Blocked", "message": str(exc)}
        return templates.TemplateResponse(
            request=request,
            name="import.html",
            context={
                "active_nav": "import",
                "telemetry": _build_telemetry_ctx(app),
                "flash": flash,
            },
        )

    @app.post("/ui/import/batch", response_class=HTMLResponse, include_in_schema=False)
    async def ui_import_batch(
        request: Request,
        file: UploadFile = File(...),  # noqa: B008
        _: None = Depends(enforce_rate_limit),  # noqa: B008
        db: Session = Depends(get_db),  # noqa: B008
    ) -> HTMLResponse:
        try:
            raw = await file.read()
            rows = parse_batch_upload_bytes(file.filename or "upload.jsonl", raw)
            ok_cnt = 0
            for r in rows:
                triage_and_persist_issue(
                    db,
                    app.state.triage_engine,
                    repo_full_name=r["repo_full_name"],
                    title=r["title"],
                    body=r["body"],
                    source_type="batch_upload",
                    issue_number=r["issue_number"],
                    persist=True,
                )
                ok_cnt += 1
            flash = {
                "kind": "ok",
                "title": "Batch Triaged",
                "message": f"Processed {ok_cnt} issues from {file.filename}.",
            }
        except SecurityError as exc:
            flash = {"kind": "error", "title": exc.title, "message": exc.detail}
        return templates.TemplateResponse(
            request=request,
            name="import.html",
            context={
                "active_nav": "import",
                "telemetry": _build_telemetry_ctx(app),
                "flash": flash,
            },
        )

    @app.post("/ui/sandbox/run", response_class=HTMLResponse, include_in_schema=False)
    def ui_sandbox_run(
        request: Request,
        scenario: str = Form(...),
        _: None = Depends(enforce_rate_limit),  # noqa: B008
        db: Session = Depends(get_db),  # noqa: B008
    ) -> HTMLResponse:
        try:
            out = run_sandbox_scenario(db, app.state.triage_engine, scenario=scenario)
            iss = out["issue"]
            flash = {
                "kind": "ok",
                "title": f"Sandbox '{scenario}' Executed Safely",
                "message": (
                    f"Result: {iss['effective_class']} / {iss['effective_priority']} | "
                    f"stuffing={iss['keyword_stuffing_flagged']} | "
                    f"injection={iss['prompt_injection_flagged']} | "
                    f"pii_redacted={iss['pii_redaction_count']}"
                ),
                "issue_id": iss["id"],
            }
        except SecurityError as exc:
            flash = {"kind": "error", "title": exc.title, "message": exc.detail}
        return templates.TemplateResponse(
            request=request,
            name="import.html",
            context={
                "active_nav": "import",
                "telemetry": _build_telemetry_ctx(app),
                "flash": flash,
            },
        )

    @app.get("/eval", response_class=HTMLResponse, include_in_schema=False)
    def ui_eval_vault(request: Request) -> HTMLResponse:
        vault = load_evaluation_vault_data()
        return templates.TemplateResponse(
            request=request,
            name="eval.html",
            context={
                "active_nav": "eval",
                "telemetry": _build_telemetry_ctx(app),
                "vault": vault,
                "curve_svg_points": _build_curve_svg_points(vault),
            },
        )

    @app.get("/about", response_class=HTMLResponse, include_in_schema=False)
    def ui_about(
        request: Request,
        db: Session = Depends(get_db),  # noqa: B008
    ) -> HTMLResponse:
        vault = load_evaluation_vault_data()
        audit = list_audit_history(db, limit=50)
        return templates.TemplateResponse(
            request=request,
            name="about.html",
            context={
                "active_nav": "about",
                "telemetry": _build_telemetry_ctx(app),
                "vault": vault,
                "audit": audit,
            },
        )
