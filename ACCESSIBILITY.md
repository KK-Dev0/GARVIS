# ACCESSIBILITY — WCAG 2.2 AA Compliance & Audit Report

**Product:** GARVIS — *GitHub Automated Repository Validation & Intelligence System* (*Your Repository. Our Intelligence.*)  
**UI Architecture:** Atelier Tactical Console (`templates/`, `static/tokens.css`, `static/app.css`, `static/shortcuts.js`, vendored HTMX 2.0 & `@alpinejs/csp`)  
**Target Standard:** W3C WCAG 2.2 Level AA (Blueprint v4.0 E1–E5 & §12)

---

## 1. Automated Verification Summary (Playwright + `axe-core@4.10.2`)

Executed via `tests/e2e/test_playwright_console.py` against a live local `uvicorn` GARVIS server backed by the verified Phase 3 `M4` inference engine and SQLite WAL database, using real headless Google Chrome (`C:\Program Files\Google\Chrome\Application\chrome.exe`) with `axe-core@4.10.2` configured for tags `['wcag2a', 'wcag2aa', 'wcag21aa', 'wcag22aa']`:

| Console View | Theme | Total `axe-core` Violations | Critical / Serious | 400% Zoom (`320px` Width) Horizontal Overflow | Console / CSP Errors | Status |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: |
| `SEC 01 // The Queue` (`/`) | Dark | **`0`** | **`0`** | **`0 px`** | **`0`** | **PASS** |
| `SEC 01 // The Queue` (`/`) | Light | **`0`** | **`0`** | *(same CSS layout)* | **`0`** | **PASS** |
| `SEC 02 // Issue Inspector` (`/issues/{id}`) | Dark | **`0`** | **`0`** | **`0 px`** | **`0`** | **PASS** |
| `SEC 03 // Ingest & Sandbox` (`/import`) | Dark | **`0`** | **`0`** | **`0 px`** | **`0`** | **PASS** |
| `SEC 04 // Evaluation Vault` (`/eval`) | Dark | **`0`** | **`0`** | **`2 px`** (`<= 2 px` tolerance) | **`0`** | **PASS** |
| `SEC 05 // Model Card & Security` (`/about`) | Dark | **`0`** | **`0`** | **`0 px`** | **`0`** | **PASS** |

---

## 2. Real Accessibility Defects Caught & Fixed During Playwright Verification

Running live browser automation against real CSS and DOM caught four genuine defects that static HTML checks would have missed; every one was fixed at the root cause:

1. **Modal Pointer Interception under `@alpinejs/csp`:** `x-bind:hidden="!helpOpen"` used a unary `!` operator unsupported by `@alpinejs/csp`, removing `hidden` on initial page load and trapping clicks. Fixed by adding a CSP-safe `helpHidden` getter and reactive `consoleState` sync for `Escape`/`?` in `static/shortcuts.js` and `templates/base.html`.
2. **`scrollable-region-focusable` (`serious`, WCAG 2.1.1):** `<pre>` tracebacks inside `.markdown-body` and `.table-wrap` containers were scrollable without keyboard focus access. Fixed by wrapping code blocks (`white-space: pre-wrap; overflow-wrap: anywhere;`) in `static/app.css` and adding `tabindex="0" role="region" aria-label="..."` to all `.table-wrap` regions across all templates.
3. **Light-Theme Contrast Failure (`serious`, `21` nodes, WCAG 1.4.3):** `.btn-primary` hardcoded dark ink `#06120C` on light-mode emerald `#047857`, and light semantic badges fell slightly under `4.5:1`. Fixed via `--accent-signal-ink: #FFFFFF` (light) / `#06120C` (dark) and deepened light tokens (`--accent-signal: #065F46`, `--text-muted: #3D4E45`, `--p0-hazard: #991B1B`, `--p1-amber: #78350F`, `--p2-neutral: #1E40AF`) in `static/tokens.css`, reducing light-mode `axe-core` violations from `21` to **`0`**.
4. **400% Zoom Reflow Overflow (`308 px` on `/issues/{id}`, WCAG 1.4.10):** Responsive grid tracks used `1fr` (`minmax(auto, 1fr)`), allowing child panels to widen past `320px`. Fixed by using `minmax(0, 1fr)`, `min-width: 0`, and mobile pill/badge wrapping (`<= 640px`) in `static/app.css`, reducing overflow from `308 px` to **`0 px`**.

---

## 3. WCAG 2.2 AA Feature Checklist (Blueprint E1–E5)

- **E1 — Semantic Landmarks & Structure:**
  - Single `<header role="banner">`, `<nav aria-label="Primary console sections">`, `<main id="main-content" tabindex="-1">`, and `aria-live="polite"` toast/explain regions.
  - Skip link (`<a class="skip-link" href="#main-content">Skip to main workspace</a>`, WCAG 2.4.1) visible on keyboard focus.
  - Semantic data tables (`<caption>`, `<th scope="col">`) paired with accessible `<svg role="img" aria-label="...">` and `<meter>` elements.
- **E2 — Non-Color Semantic Encoding & Contrast (WCAG 1.4.1 & 1.4.3):**
  - Every priority, class, abstention, and security badge pairs an explicit text/symbol indicator with border and background styling (e.g., `[!!] P0 CRIT`, `[!] P1 HIGH`, `[-] P2 NORM`, `[v] P3 LOW`, `[?] REVIEW`, `[SEC] ADVISORY`) — never color alone.
  - Default Obsidian Dark Theme (`#0A0D0B` canvas / `#111613` surface / `#F2F5F3` ink `> 15:1`) and Light Theme (`#F6F8F7` / `#FFFFFF` / `#111814` `> 16:1`), switchable manually (`THEME: DARK / LIGHT`) and aware of `prefers-color-scheme`.
- **E3 — Keyboard-Only Operation & Toggleable Single-Key Shortcuts (WCAG 2.1.1, 2.1.4, 2.4.7):**
  - All primary workflows (demo load, filtering, row navigation, issue inspection, phrase attribution, accept/override submission, sandbox execution, theme toggle) are reachable strictly by keyboard with high-contrast `:focus-visible` emerald rings (`box-shadow: var(--focus-ring)`).
  - Single-key queue shortcuts (`j` next row, `k` previous row, `a` accept, `Enter` inspect, `?` shortcut modal, `Esc` close) are ignored while typing inside `<input>`, `<textarea>`, `<select>`, or `contentEditable`, and can be disabled/re-enabled at any time via the header **`KEYS: ON / OFF`** toggle (`aria-pressed`), persisted in `localStorage` (WCAG 2.1.4 Character Key Shortcuts).
- **E4 — 400% Zoom Reflow & Target Sizes (WCAG 1.4.10 & 2.5.8):**
  - Left command rail collapses cleanly to a horizontal nav bar below `960px`; inspector split pane stacks vertically; queue table transforms into stacked semantic cards below `640px` (`table.responsive-cards`).
  - Interactive buttons enforce `>= 28x28 px` (`.btn-sm`) and `>= 32x32 px` (`.btn`), exceeding WCAG 2.5.8 minimum target size (`24x24 CSS px`).
- **E5 — Reduced Motion (WCAG 2.3.3):**
  - `@media (prefers-reduced-motion: reduce)` in `static/tokens.css` disables shimmer animations and CSS transitions automatically.

---

## 4. Honest Verification Scope & Pending Human Assistive-Tech Checks

- **Verified Automatically (`PASS`):** Real headless Chrome Playwright E2E keyboard walkthrough (`j`, `Escape`, `KEYS: ON/OFF`, theme toggle, form override), `axe-core@4.10.2` WCAG 2.0/2.1/2.2 AA audit across all 5 dark views + light mode (`0` violations), and `320px` 400% zoom reflow (`0–2 px` overflow).
- **Pending Human Assistive-Tech Session (`BLOCKED` in automated environment):** Interactive manual **NVDA** screen-reader speech walkthrough and manual Chrome DevTools **Lighthouse** Accessibility/Performance score capture require a human operator with NVDA audio output. These are explicitly tracked as `BLOCKED` in [docs/SUBMISSION_CHECKLIST.md](docs/SUBMISSION_CHECKLIST.md) rather than falsely marked `PASS`.
