# GARVIS — S3 Human Gold Set Annotation Rubric & Blind Re-Annotation Protocol

**Product:** GARVIS — *GitHub Automated Repository Validation & Intelligence System* (*Your Repository. Our Intelligence.*)  
**Authoritative Specification:** `Doomsnight_Issue_Triage_Omega_Roadmap_v4.txt` (Blueprint v4.0 §2 D3, §6 Step 1, `[AUDIT-1.5]`)  
**Applies To:** S3 Blind Pass-1 (`150` issues) & 24-Hour Blind Pass-2 (`50` reshuffled issues)

---

## 1. Non-Negotiable Integrity Rules

1. **Strict Blindness:** Never inspect `s3_gold_key_SEALED.json`, GitHub issue URLs/labels, or any model predictions before completing **both** Pass-1 (`150` rows) and Pass-2 (`50` rows).
2. **Independent Priority Judgment:** `human_priority` (`P0`–`P3`) MUST be judged **independently of `human_type`** based on engineering impact, blast radius, and urgency. Never assign priority via a formula or 1-to-1 lookup from issue type (e.g., `bug -> P1`, `documentation -> P0`, `feature -> P3`). Automated validation rejects sheets where `> 85%` of rows collapse to a single priority per issue type.
3. **Genuine Per-Row Traceability:**
   - Fill `annotator_id` with a real, consistent annotator handle/identifier (e.g., `tkarmakar`), never a blank or placeholder string.
   - Record a genuine per-row ISO-8601 UTC timestamp (`YYYY-MM-DDTHH:MM:SSZ`) in `annotated_at_utc` **when each issue is finished** — never batch-stamp all 150 rows with one identical timestamp.
   - Record concise `annotator_notes` on every ambiguous, borderline, or high-severity (`P0` / security) issue.
4. **Mandatory `>= 24`-Hour Interval Before Pass-2:** Do **not** open or fill `s3_gold_pass2_blind_reannotation_50.csv` until at least **24.0 hours** have elapsed after the final Pass-1 timestamp (`max(pass1.annotated_at_utc)`). During Pass-2, do not reference Pass-1 answers.
5. **Preserve Immutable Columns:** Do not alter `annotation_id`, `repo_full_name`, `created_at_utc`, `title_sanitized`, `text_raw_excerpt`, `has_traceback`, `has_code_block`, or `lang_code` (if editing in Excel/Sheets, save as UTF-8 CSV and verify boolean fields remain intact).

---

## 2. Canonical Issue Type Rubric (`human_type`)

Choose **exactly one** of `{bug, feature, documentation, question}` based solely on creation-time (`t = 0`) title + issue description. When an issue spans two categories, apply GARVIS's deterministic precedence (`bug > documentation > feature > question`) **except** where the defect lives purely inside documentation/docstrings/guides (see Rule 2.3 below).

### 2.1 `bug`
A defect, crash, regression, wrong output, memory/performance pathology, build/migration failure, or broken behavior in **code, runtime, CLI, build system, or packaging**.
- **Include:** Stack traces, panics, segfaults, data corruption, regressions after upgrade, broken CLI flags, unexpected runtime errors, failed builds/migrations even when the user phrased the title softly (*"Unable to migrate from 3.5.24 to 3.6.5"*, *"Strange endpoint target during installation"*).
- **Exclude:** Typos, stale links, or missing explanations in docs/docstrings/tutorials (`documentation`).

### 2.2 `documentation`
Any defect, gap, inaccuracy, broken link, outdated example, missing parameter description, or requested addition in **documentation, READMEs, docstrings, comments, migration guides, or website docs**.
- **Critical Boundary Rule (Fixing Pass-1 Drift):**
  - *"Stale docs point to old AMIs for use with CloudWatch agent"* -> **`documentation`** (NOT `bug`).
  - *"zfill doc string uses inconsistent variable names"* -> **`documentation`** (NOT `bug`).
  - *"Online doc does not include inspect.classify_class_attrs"* -> **`documentation`** (NOT `bug`).
  - *"Add godep install instructions"* / *"Migration guide for flat config"* -> **`documentation`** (NOT `feature`).
  - *"Why is there no document about Generator?"* (pointing out missing official docs) -> **`documentation`**.

### 2.3 `feature`
A request for **new capability, API/CLI extension, enhancement, refactor, configuration option, or behavioral change** that is not fixing broken existing behavior.
- **Include:** New flags, new APIs, new integrations, performance enhancement proposals, rule additions, ergonomic improvements.
- **Exclude:** Requests purely to document existing behavior (`documentation`); purely informational questions asking whether a capability already exists (`question`).

### 2.4 `question`
A user asking **how to use, configure, understand, or troubleshoot** the project without presenting a confirmed product defect or concrete feature proposal.
- **Include:** *"How to view keys attached to a lease using curl?"*, *"Does Ray GCS support Redis Cluster?"*, *"Clarification on WatchChan behavior"*, *"Which approach is better for getting data from state?"*.
- **Boundary Rule:** If the user posts a genuine compiler crash, panic, data corruption, or broken build while asking *"Why is this failing?"*, judge by root evidence: confirmed software defect -> **`bug`**; user usage/architecture inquiry -> **`question`**.

---

## 3. Independent Creation-Time Priority Rubric (`human_priority`)

Judge priority strictly from **severity, blast radius, workaround availability, and urgency** at creation time (`t = 0`), **independent of `human_type`**:

| Level | Definition | Typical Examples Across Issue Types |
|---|---|---|
| **`P0` — Critical / Sev-0** | Immediate, severe harm: **data loss/corruption, active security vulnerability / auth bypass / RCE, complete crash/outage blocking core functionality with no reasonable workaround, broken release/build blocking all users**. | • `bug`: *"Data corruption in ReplacingMergeTree"* (`P0`), *"Auth bypass on API token verification"* (`P0`), *"Cluster crashes immediately on startup in production"* (`P0`).<br>• `documentation`: Only if docs actively instruct a **data-destroying or security-vulnerable command** (extremely rare; standard doc bugs are `P2`/`P3`). |
| **`P1` — High** | Major functional bug, serious regression, crash/hang affecting a common workflow, severe memory leak/performance regression, or high-impact blocking feature/infra gap where workarounds are painful or risky. | • `bug`: *"Proxier flake & data race"* (`P1`), *"Memory leak in nested remote tasks"* (`P1`), *"Migration from 3.5 to 3.6 fails"* (`P1`).<br>• `feature`: Critical missing security/compatibility support blocking major user cohorts (`P1`).<br>• `documentation`: Completely broken primary quickstart/install guide blocking all new users (`P1`). |
| **`P2` — Medium / Standard** | Normal non-blocking bug with workaround, edge-case failure, standard feature request with clear user demand, substantive missing/misleading API documentation, or complex operational question affecting real deployments. | • `bug`: Edge-case CLI formatting bug, minor UI glitch, niche platform bug with workaround (`P2`).<br>• `feature`: *"Make timeout configurable"*, *"Add suggestion for lint rule"* (`P2`).<br>• `documentation`: Missing parameter docs or outdated API reference (`P2`).<br>• `question`: Production architecture/operational troubleshooting question (`P2`). |
| **`P3` — Low / Minor** | Minor polish, cosmetic issue, typo, rare corner case, speculative/low-urgency nice-to-have feature, docstring formatting/cleanup, or routine beginner usage question. | • `bug`: Minor confusing error wording, trivial cosmetic warning (`P3`).<br>• `feature`: Nice-to-have convenience shortcut (`P3`).<br>• `documentation`: Typo in docstring, broken secondary link, reorg examples page (`P3`).<br>• `question`: *"How do I check parameter X?"*, general conceptual question (`P3`). |

### Sanity-Check Distribution Expectations (Not Hard Quotas)
- Across 150 diverse open-source issues, **`P0` should be rare (`~5–15%`) and predominantly severe bugs/security issues**, NOT documentation typos.
- **`bug` issues should span `P0`, `P1`, `P2`, and `P3`** (never 100% `P1`).
- **`feature` issues should span `P1`, `P2`, and `P3`** (never 100% `P3`).
- **`documentation` issues should predominantly be `P2` and `P3`** (almost never `P0`).

---

## 4. Auxiliary Columns (`human_security_intent`, `human_missing_info`)

- **`human_security_intent`** (`true` or `false` — required on all 150 rows):
  - `true` ONLY when the issue describes a genuine security vulnerability, exploit, CVE, authentication/authorization bypass, XSS/SQLi/SSRF/RCE, cryptographic flaw, or credential exposure risk.
  - `false` for ordinary bugs, crashes, or feature requests without security exploitation impact.
- **`human_missing_info`** (`true` or `false` — required on all 150 rows):
  - `true` when the issue lacks essential creation-time context needed for a maintainer to act (e.g., bug report with no reproduction steps, no error/logs, and no version/environment; or vague one-line request without use case).
  - `false` when the issue provides sufficient context (repro steps/snippet/version for bugs; clear motivation for features; specific page/symbol for docs; clear self-contained question).

---

## 5. Automated Validation Before Acceptance

Run the GARVIS Stage F forensic validator after Pass-1 and again after Pass-2 (`>= 24h` later):

```powershell
. .\scripts\env.ps1
.\.venv\Scripts\python.exe -m triage.eval.gold_set validate-pass1 --pass1 data/processed/gold_audit_v2/s3_gold_pass1_completed.csv --sealed-key data/processed/gold_audit_v2/s3_gold_key_SEALED.json
.\.venv\Scripts\python.exe -m triage.eval.gold_set evaluate-agreement --pass1 data/processed/gold_audit_v2/s3_gold_pass1_completed.csv --pass2 data/processed/gold_audit_v2/s3_gold_pass2_completed.csv --sealed-key data/processed/gold_audit_v2/s3_gold_key_SEALED.json
```

The validator **fails closed** on:
- Missing or invalid `human_type`, `human_priority`, `human_security_intent`, or `human_missing_info` values.
- Missing or placeholder `annotator_id`.
- Batch-stamped timestamps (`unique_timestamps <= 1` or `timestamp_span_seconds < 60`).
- Suspected deterministic `type -> priority` lookup (`>= 85%` collapse to a single priority per type or `documentation -> P0` inversion).
- Leaked columns or modified immutable prompt fields.
- Pass-1 -> Pass-2 elapsed gap `< 24.0` hours on any paired row.
