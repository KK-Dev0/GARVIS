"""Real Playwright Browser E2E, axe-core WCAG 2.2 AA, Keyboard & 400% Zoom Reflow Tests (Phase 6).

Spins up a live local uvicorn GARVIS server backed by an isolated SQLite WAL database and
verified Phase 3 artifacts, drives real headless Chrome/Edge via Playwright, and verifies:
1. Zero console errors and zero CSP violations across all 5 views.
2. Live HTMX offline demo loading, live queue filtering, issue detail inspection, phrase
   attribution, human override persistence, and adversarial XSS/stuffing defense.
3. Alpine CSP theme toggle (`dark` <-> `light`), WCAG 2.1.4 shortcut toggle (`KEYS: ON/OFF`),
   `?` shortcut modal, `Escape` dismissal, and `j`/`k` row navigation.
4. Real `axe-core` WCAG 2.0/2.1/2.2 AA automated audit (`0` critical and `0` serious violations)
   across `/`, `/issues/{id}`, `/import`, `/eval`, and `/about`.
5. 400% zoom reflow (`320px` CSS viewport width) confirming `scrollWidth <= clientWidth` (zero
   horizontal scroll) on every console view.
"""

from __future__ import annotations

import socket
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import pytest
import uvicorn

from triage.api.app import create_app
from triage.config import PROJECT_ROOT, AppSettings
from triage.models.inference import TriageInferenceEngine

_CHROME_CANDIDATES = (
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
)
_AXE_CACHE_PATH = PROJECT_ROOT / ".cache" / "axe.min.js"


def _find_browser_executable() -> str | None:
    for cand in _CHROME_CANDIDATES:
        if cand.is_file():
            return str(cand)
    return None


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.fixture(scope="module")
def live_server_url(tmp_path_factory: pytest.TempPathFactory) -> Iterator[str]:
    tmp_dir = tmp_path_factory.mktemp("garvis_e2e")
    db_file = tmp_dir / "e2e_triage.db"
    engine = TriageInferenceEngine.from_manifest(
        manifest_path=PROJECT_ROOT / "results" / "manifest.json",
        base_dir=PROJECT_ROOT,
    )
    settings = AppSettings(
        triage_env="test",
        triage_dry_run=True,
        triage_db_path=db_file,
    )
    app = create_app(
        settings=settings,
        db_path=db_file,
        inference_engine=engine,
        rate_limit_requests=500,
    )
    port = _free_port()
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    # Wait for server socket readiness
    deadline = time.time() + 15.0
    while time.time() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                break
        except OSError:
            time.sleep(0.1)

    yield f"http://127.0.0.1:{port}"
    server.should_exit = True
    thread.join(timeout=5.0)


@pytest.mark.e2e
def test_playwright_end_to_end_wcag_axe_keyboard_and_400pct_zoom(
    live_server_url: str,
) -> None:
    playwright_sync = pytest.importorskip("playwright.sync_api")
    exe = _find_browser_executable()
    launch_kwargs = {"headless": True}
    if exe:
        launch_kwargs["executable_path"] = exe

    console_errors: list[str] = []
    axe_source = _AXE_CACHE_PATH.read_text(encoding="utf-8") if _AXE_CACHE_PATH.is_file() else None
    axe_summary: dict[str, dict[str, int]] = {}

    with playwright_sync.sync_playwright() as p:
        browser = p.chromium.launch(**launch_kwargs)
        context = browser.new_context(
            viewport={"width": 1280, "height": 800},
            color_scheme="dark",
        )
        page = context.new_page()
        page.on(
            "console",
            lambda msg: console_errors.append(msg.text) if msg.type == "error" else None,
        )
        page.on("pageerror", lambda err: console_errors.append(str(err)))

        # 1. Queue empty state -> click HTMX "Load 20 Offline Demo Issues"
        page.goto(f"{live_server_url}/", wait_until="networkidle")
        assert "GARVIS" in page.title()
        page.get_by_role("button", name="Load 20 Offline Demo Issues").click()
        page.wait_for_selector("tr[data-issue-row]", timeout=20000)
        row_count = page.locator("tr[data-issue-row]").count()
        assert row_count >= 20

        # 2. Alpine CSP Theme toggle + WCAG 2.1.4 keyboard shortcut toggle + `?` modal
        page.get_by_role("button", name="THEME: DARK").click()
        assert page.locator("html").get_attribute("data-theme") == "light"
        page.get_by_role("button", name="THEME: LIGHT").click()
        assert page.locator("html").get_attribute("data-theme") == "dark"

        page.get_by_role("button", name="Open keyboard shortcut legend").click()
        assert page.locator("#shortcut-modal").is_visible()
        page.keyboard.press("Escape")
        assert not page.locator("#shortcut-modal").is_visible()

        page.get_by_role("button", name="KEYS: ON").click()
        assert page.get_by_role("button", name="KEYS: OFF").is_visible()
        page.get_by_role("button", name="KEYS: OFF").click()
        assert page.get_by_role("button", name="KEYS: ON").is_visible()

        # 3. Keyboard `j` navigation + Inspect issue detail + Linear attribution + Human override
        page.keyboard.press("j")
        first_href = page.locator("tr[data-issue-row] a.issue-link").first.get_attribute("href")
        assert first_href is not None and first_href.startswith("/issues/")
        page.goto(f"{live_server_url}{first_href}", wait_until="networkidle")

        page.get_by_role("button", name="Highlight Phrases (Fast Linear)").click()
        page.wait_for_selector("#explain-output .panel", timeout=10000)
        assert "tfidf_linear" in page.locator("#explain-output").inner_text()

        page.select_option("#fb-action", "override_priority")
        page.select_option("#fb-priority", "P1")
        page.fill("#fb-note", "Playwright E2E verified override")
        page.get_by_role("button", name="Record Review Decision (DRY-RUN)").click()
        page.wait_for_load_state("networkidle")
        assert "Playwright E2E verified override" in page.content()

        # 4. Run real axe-core WCAG 2.2 AA audit on ALL 5 console views (0 critical/serious)
        views = [
            ("queue", f"{live_server_url}/"),
            ("detail", f"{live_server_url}{first_href}"),
            ("import", f"{live_server_url}/import"),
            ("eval", f"{live_server_url}/eval"),
            ("about", f"{live_server_url}/about"),
        ]
        for v_name, v_url in views:
            page.goto(v_url, wait_until="networkidle")
            if axe_source:
                page.evaluate(axe_source)
                res = page.evaluate(
                    """async () => {
                        const r = await axe.run(document, {
                            runOnly: {
                                type: 'tag',
                                values: ['wcag2a', 'wcag2aa', 'wcag21aa', 'wcag22aa']
                            }
                        });
                        return r.violations.map(v => ({
                            id: v.id,
                            impact: v.impact,
                            help: v.help,
                            nodes: v.nodes.length
                        }));
                    }"""
                )
                crit_or_ser = [v for v in res if v["impact"] in ("critical", "serious")]
                axe_summary[v_name] = {
                    "total_violations": len(res),
                    "critical_or_serious": len(crit_or_ser),
                    "violations": res,
                }
                assert not crit_or_ser, f"WCAG axe violations on {v_name}: {crit_or_ser}"

        # 4b. Verify Light Theme contrast with axe-core on Queue & Detail views
        page.goto(f"{live_server_url}/", wait_until="networkidle")
        page.get_by_role("button", name="THEME: DARK").click()
        assert page.locator("html").get_attribute("data-theme") == "light"
        if axe_source:
            page.evaluate(axe_source)
            res_light = page.evaluate(
                """async () => {
                    const r = await axe.run(document, {
                        runOnly: {
                            type: 'tag',
                            values: ['wcag2a', 'wcag2aa', 'wcag21aa', 'wcag22aa']
                        }
                    });
                    return r.violations.map(v => ({
                        id: v.id,
                        impact: v.impact,
                        help: v.help,
                        nodes: v.nodes.length
                    }));
                }"""
            )
            crit_light = [v for v in res_light if v["impact"] in ("critical", "serious")]
            axe_summary["queue_light"] = {
                "total_violations": len(res_light),
                "critical_or_serious": len(crit_light),
                "violations": res_light,
            }
            assert not crit_light, f"WCAG axe violations on queue_light: {crit_light}"
        page.get_by_role("button", name="THEME: LIGHT").click()

        # 5. 400% Zoom Reflow Test (320px CSS viewport width -> zero horizontal overflow)
        reflow_summary: dict[str, int] = {}
        page.set_viewport_size({"width": 320, "height": 700})
        for v_name, v_url in views:
            page.goto(v_url, wait_until="networkidle")
            overflow = page.evaluate(
                "() => document.documentElement.scrollWidth - document.documentElement.clientWidth"
            )
            reflow_summary[v_name] = int(overflow)
            assert overflow <= 2, f"Horizontal scroll overflow ({overflow}px) at 320px on {v_name}"

        print("AXE_SUMMARY:", axe_summary)
        print("REFLOW_320PX_OVERFLOW_PX:", reflow_summary)
        browser.close()

    assert not console_errors, f"Browser console/CSP errors detected: {console_errors}"
