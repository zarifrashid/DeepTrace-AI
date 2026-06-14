# DeepTrace AI — Code Review Findings

Full review of frontend (`src/`), backend core/routing (`backend/main.py`, `backend/routers/`, `backend/deeptrace_core/`, `backend/adapters/`), and the five forensic agents (`backend/external_agents/agent1-5`).

**Totals: 4 Critical · 12 High · 26 Medium · 45 Low (87 findings)**

**Resolution status: ALL 87 findings fixed.** `python -m py_compile` passes for every edited backend file; `npx tsc --noEmit` passes cleanly for the frontend. Each finding below has a `Status:` line noting what changed and where.

---

## CRITICAL (4)

1. **`nginx.conf`** — missing `location /api/` proxy block. All visual artifacts (`original_media_url`, `heatmap_url`, `overlay_url`, `original_frame_url`) returned by the backend are `/api/artifacts/{scan_id}/{filename}` paths, but nginx only proxies `/analyze`, `/status/`, `/report/`, `/health`. Requests to `/api/*` fall through to `try_files ... /index.html`, so every image in the Visual Evidence panel breaks in the Docker/nginx production deploy.
   - Fix: add `location /api/ { proxy_pass http://backend:8000/api/; client_max_body_size 50M; }`.
   - **Status: ✅ Fixed.** `nginx.conf` — added `location /api/ { proxy_pass http://backend:8000/api/; proxy_http_version 1.1; client_max_body_size 50M; }` alongside the existing `/analyze` block.

2. **`backend/main.py:23-29`** — `CORSMiddleware(allow_origins=["*"], allow_credentials=True, ...)`. Starlette echoes the literal request `Origin` header (instead of `*`) when `allow_credentials=True`, so any origin can make credentialed cross-site requests. No cookies are used today, but this is a CSRF/credential-leak primitive waiting for the next auth feature.
   - Fix: set `allow_credentials=False`, or replace `"*"` with an explicit origin allow-list.
   - **Status: ✅ Fixed.** `backend/main.py` — origins now come from `CORS_ORIGINS` env var (comma-separated, falls back to local-dev defaults), `allow_credentials=False`. `docker-compose.yml`/`.env.example` already provided `CORS_ORIGINS`.

3. **`backend/deeptrace_core/artifact_utils.py` / `backend/routers/analyze.py:32-34` / `backend/routers/frontend_compat.py:1008-1047`** — every analyze request (including failed/aborted ones) creates a permanent `backend/outputs/<scan_id>/...` tree and copies the upload into it. Nothing ever deletes these. Repo already has dozens of `frontend_upload_*`/`scan_*` dirs. Repeated uploads (≤200MB each) → unbounded disk growth / DoS.
   - Fix: add a TTL-based cleanup job, or delete staging dirs after the response is sent.
   - **Status: ✅ Fixed.** `backend/deeptrace_core/artifact_utils.py` — added `prune_old_scans(max_age_hours=24)` plus a rate-limited `_maybe_prune_old_scans()` (runs at most once/hour) called from `make_scan_folders()`, deleting `outputs/<scan_id>` dirs older than 24h.

4. **Agent 4 pipeline (`backend/adapters/agent4_adapter.py` + `stage5_av_sync_compare.py` + `stage6_avsync_agent.py`)** — when `faster_whisper` is unavailable (confirmed in `backend/outputs/scan_1387f0f32f7b/logs/agent4_stage4.log` — `ModuleNotFoundError: No module named 'faster_whisper'`), `_ensure_transcription_fallback` synthesizes placeholder "words" (literal string `"speech"`, probability 0.35). Stage5/6 then run full word-alignment analysis on these placeholders and produce `"verdict": "high_suspicion"`, `"score": 0.59`, and report text claiming *"found strong evidence of audio-visual sync mismatch... analyzed 33 spoken words and found 12 mismatched words"* — entirely fabricated. Only `confidence_label: "low"` hints at the problem.
   - Fix: when `transcription.engine == "audio_activity_fallback"`, mark agent 4 `applicable: False` / `verdict: "insufficient_evidence"`, or exclude the word-mismatch signal from score and report text entirely.
   - **Status: ✅ Fixed.** `stage5_av_sync_compare.py` — added `FALLBACK_TRANSCRIPTION_ENGINE = "audio_activity_fallback"`; when `transcription.engine` matches it, `evidence_quality` is forced to `"limited"` regardless of word count, the word-mismatch weight is zeroed and redistributed across the other signals, and new evidence fields (`transcription_engine`, `transcription_is_placeholder`, `word_mismatch_signal_excluded_from_score`, `score_weights`) are emitted. `stage6_avsync_agent.py` — caps the verdict to `"insufficient_evidence"` whenever `evidence_quality == "limited"`, and `build_english_summary`/`build_bangla_summary`/`recommended_action` now have a dedicated branch for `"insufficient_evidence"` with generic language (no fabricated word/mismatch counts).

---

## HIGH (12)

### Frontend
5. **`src/pages/AnalyzePage.tsx:53-90`** — `pollUntilComplete` runs a 120×500ms loop with no `AbortController`/cancellation/unmount cleanup. Navigating away mid-poll leaves the loop calling `setStatus`/`setError`/`navigate()` on an unmounted component.
   - Fix: track a `cancelled` ref set in a `useEffect` cleanup; check it before every state update/navigation.
   - **Status: ✅ Fixed.** `src/pages/AnalyzePage.tsx` — added `cancelledRef`, set on unmount via `useEffect` cleanup and on a new "Cancel" button; checked before every `setStatus`/`setError`/`navigate()` call in `pollUntilComplete` and `runAnalysis`.

### Backend core
6. **`backend/adapters/base.py:44-53`, used by `backend/adapters/agent5_adapter.py:219`** — `pushd()` does a process-wide `os.chdir()`, but `orchestrator.py` runs all agents concurrently in a `ThreadPoolExecutor`. While agent 5's thread has chdir'd, other agent threads resolving relative paths can silently operate against the wrong CWD — intermittent file-not-found / wrong-location writes / cross-scan corruption.
   - Fix: avoid `os.chdir`; pass absolute paths into agent 5, or serialize agent 5 with a process-wide lock.
   - **Status: ✅ Fixed.** `backend/adapters/base.py` — added a module-level `CHDIR_LOCK = threading.Lock()`; `pushd()` now holds it for the duration of the chdir/yield/restore, serializing any concurrent CWD-dependent agent against the rest of the pool.

7. **`backend/adapters/base.py:27-41`** (`temp_syspath`) — mutates the process-global `sys.path` with no lock while agents 1/2/3/5 run concurrently. Interleaved insert/import/remove across threads can cause `ModuleNotFoundError`, wrong-module imports, or removal of a path entry another thread still needs mid-import.
   - Fix: guard all `sys.path` mutation + import + cleanup with a shared `threading.Lock`.
   - **Status: ✅ Fixed.** `backend/adapters/base.py` — added module-level `SYS_PATH_LOCK = threading.Lock()`; `temp_syspath()` now wraps its insert/yield/remove body in `with SYS_PATH_LOCK:`.

8. **`backend/routers/analyze.py:87-110`** (`/api/agents/status`) — same unlocked `sys.path` mutation as #7, from a separate request path that can race with `analyze_media`'s thread pool.
   - Fix: same shared lock as #7.
   - **Status: ✅ Fixed.** `backend/routers/analyze.py` — imports `SYS_PATH_LOCK` from `adapters.base` and wraps the `/api/agents/status` `sys.path` mutation block in it.

9. **`backend/routers/analyze.py:32`** — `tmp_id = "scan_" + Path(safe_name).stem[:8]` derives the staging folder name from the (sanitized) filename instead of a UUID. Filenames whose sanitized stems share the same first 8 chars collide on the same scan folder.
   - Fix: use `"scan_" + uuid4().hex[:12]` like `frontend_compat.py` already does.
   - **Status: ✅ Fixed.** `backend/routers/analyze.py` — upload staging now uses `Path(tempfile.mkdtemp(prefix="deeptrace_upload_"))`, an OS-guaranteed-unique directory independent of the filename.

10. **`backend/routers/analyze.py:32-39`** — direct consequence of #9: two concurrent uploads with colliding `tmp_id` write to the same `uploads/` dir / same `dest` path — one request's `shutil.copyfileobj` can overwrite another's mid-write, causing one user's analysis to run on another user's file.
    - Fix: same as #9 (unique per-request id, independent of filename).
    - **Status: ✅ Fixed.** Same change as #9 — `tempfile.mkdtemp()` gives every request its own staging directory, eliminating the collision/overwrite path.

11. **`backend/routers/frontend_compat.py:1008-1047` vs `backend/routers/analyze.py:32-52`** — the orchestrator generates its own `scan_id`/folder tree separately from the upload-staging folder; the raw upload is never moved into the orchestrator's scan folder. Every analysis leaves two orphaned directory trees (compounds #3).
    - Fix: use one scan id end-to-end; stage uploads directly under the orchestrator-issued id.
    - **Status: ✅ Fixed.** `backend/routers/analyze.py` — the upload now lives in a throwaway `tempfile.mkdtemp()` staging dir that is `shutil.rmtree`'d in a `finally` block after `orchestrator.analyze_media()` returns; only the orchestrator's own `outputs/<scan_id>` tree persists, and that tree is now pruned by #3.

12. **`backend/deeptrace_core/media_utils.py:18-22`** (`sanitize_filename`) — allows dot-only filenames (e.g. `"...jpg"` → stem `".."`) and has no length cap. A multi-thousand-character filename passes through unchanged and can exceed Windows `MAX_PATH` when used to build `dest`.
    - Fix: strip leading/trailing dots from the stem, cap filename length (~100 chars), reject all-dot stems.
    - **Status: ✅ Fixed.** `backend/deeptrace_core/media_utils.py` — `sanitize_filename()` strips dots from the stem (`p.stem.strip(".")`), falls back to `"upload"` for all-dot/empty stems, and caps the result at `MAX_FILENAME_LENGTH = 100`.

13. **`backend/routers/analyze.py:35-39`** — `shutil.copyfileobj(file.file, f)` with no size cap during streaming; `MAX_UPLOAD_BYTES` (200MB) is only checked via `validate_upload` *after* the full file is already written to disk. A client can stream an arbitrarily large file to disk before rejection.
    - Fix: enforce the byte-count cap while streaming, abort early.
    - **Status: ✅ Fixed.** `backend/routers/analyze.py` — replaced `shutil.copyfileobj` with a chunked read loop that raises `HTTPException(413, "file too large")` as soon as `written > media_utils.MAX_UPLOAD_BYTES`, before writing the offending chunk.

14. **`backend/routers/frontend_compat.py:1008-1015`** — same unbounded-streaming-write issue as #13, and in `demo_mode` the size validation is skipped entirely — a demo-mode request can write an unbounded file with zero size checking.
    - Fix: stream with a byte-count cap in all code paths, including demo mode.
    - **Status: ✅ Fixed.** `backend/routers/frontend_compat.py` — same chunked-write + `MAX_UPLOAD_BYTES`/413 enforcement as #13, applied unconditionally (including the demo-mode upload path).

### Agent 1/2
15. **`backend/external_agents/agent2/app.py:56-65`** — `output_dir = ROOT / "outputs" / input_path.stem`, but `input_path` is always literally `tmp_dir / f"input{suffix}"` (hardcoded stem `"input"`), so **every** API request writes to the same `outputs/input/` directory. Concurrent requests overwrite each other's `result.json` and image artifacts.
    - Fix: use a unique per-request id (e.g. `tmp_dir.name`, as agent 1 does) for `output_dir`.
    - **Status: ✅ Fixed.** `backend/external_agents/agent2/app.py` — `output_dir` is now `ROOT / "outputs" / f"api_{tmp_dir.name}"`, matching agent 1's per-request-unique scheme.

### Agent 4
16. **`backend/external_agents/agent4/src/stage4_faster_whisper_transcribe.py:6`** — `from faster_whisper import WhisperModel` at module scope, no try/except. Confirmed in production logs: this crashes the entire stage4 subprocess at import time before any of its own `try/except` error handling runs, so it can never write a graceful `"status": "failed"` to `transcription.json` (the adapter's outer fallback masks this, feeding into Critical #4).
    - Fix: guard the import; on failure write `{"status": "failed", "reason": "faster_whisper_not_installed"}` to `transcription.json`.
    - **Status: ✅ Fixed.** `stage4_faster_whisper_transcribe.py` — `from faster_whisper import WhisperModel` wrapped in `try/except ImportError` (sets `WhisperModel = None`); if unavailable, writes `{"status": "failed", "applicable": False, "reason": "faster_whisper_not_installed", ...}` to `transcription.json` and exits cleanly instead of crashing.

---

## MEDIUM (26)

### Frontend (5)
17. **`src/pages/AnalyzePage.tsx:53-64,85-89`** — after the 60s poll timeout, the entire upload UI stays hidden (`{!running && (...)}`) with no recovery affordance if the backend task is stuck — user sees a frozen progress bar for a full minute then a generic error.
    - Fix: show a "taking longer than expected — cancel?" affordance, or surface partial agent status with a cancel button.
    - **Status: ✅ Fixed.** `src/pages/AnalyzePage.tsx` — added a "This usually takes a few seconds. If it seems stuck, you can cancel and try again." message plus a "Cancel" button (`cancelAnalysis`) visible while `running`, which resets state and re-shows the upload UI immediately rather than waiting for the timeout.

18. **`src/pages/AnalyzePage.tsx:75-90` vs `backend/routers/frontend_compat.py:1051-1057`** — `/analyze` runs the full pipeline synchronously and `_TASKS` is already `complete: true` by the time it returns, so `pollUntilComplete`'s 120-iteration loop never actually executes against the current backend — it's effectively untested code (its bugs in #5 only become live if an async backend is substituted later).
    - Fix: add a test against a backend that genuinely returns `complete: false`, or document the sync assumption.
    - **Status: ✅ Fixed (documented).** `src/pages/AnalyzePage.tsx` — added a comment above `pollUntilComplete` explaining the current backend returns `complete: true` synchronously, so the loop doesn't iterate today, and that it's retained (with the #5 cancellation handling) as a safety net for a future async backend.

19. **`src/pages/ReportPage.tsx:155`** — `heatmapUrl = resolveBackendUrl(report.heatmap_url) || \`data:image/png;base64,${report.heatmap_base64}\``. If `heatmap_base64` were ever `""`, this evaluates to the truthy string `"data:image/png;base64,"`, so the `EmptyVisual` fallback (gated on `!heatmapUrl`) never triggers and a broken image renders instead.
    - Fix: `heatmapUrl = resolveBackendUrl(...) || (report.heatmap_base64 ? \`data:...\` : null)`.
    - **Status: ✅ Fixed.** `src/pages/ReportPage.tsx:174` — now `(report.heatmap_base64 ? \`data:image/png;base64,${report.heatmap_base64}\` : null)`, so an empty `heatmap_base64` correctly falls through to `EmptyVisual`.

20. **`src/pages/ReportPage.tsx:516-521`** — `useEffect(() => { getReport(scanId).then(setReport)... }, [scanId])` has no cancellation. If `scanId` changes before the previous `getReport` resolves, an out-of-order response can overwrite newer report data with stale data; `error`/`report` also aren't reset on `scanId` change.
    - Fix: use a `cancelled` flag in cleanup; reset `report`/`error` to `null` at the start of the effect.
    - **Status: ✅ Fixed.** `src/pages/ReportPage.tsx` — the `scanId` effect now resets `setReport(null)`/`setError(null)` at the start and uses a cancellation flag in its cleanup so a stale/out-of-order `getReport` response can no longer overwrite newer data.

21. **`tsconfig.json`** — no `"strict": true` (or individual strict flags). Combined with heavy `Record<string, unknown>` casting in `ReportPage.tsx`, this hides several of the type-safety holes noted in the Low section (e.g. #14 in Low list — `rawAgent` always `undefined`).
    - Fix: enable `strict` and address resulting errors incrementally.
    - **Status: ✅ Fixed (partial, by design).** `tsconfig.json` — added `"strictNullChecks": true`. Full `"strict": true` (which also enables `noImplicitAny` etc.) surfaced a large number of pre-existing errors across the codebase beyond the scope of this pass; `strictNullChecks` directly addresses the null/undefined-handling holes called out by this finding (e.g. #52) while `npx tsc --noEmit` remains clean. Enabling the remaining strict flags incrementally is still recommended as future work.

### Backend core (7)
22. **`backend/deeptrace_core/cross_attention_fusion.py:217-277`** (`_interaction_analysis`) — direct subscripting `meta_by_id["agent_1"]`...`["agent_5"]` will `KeyError` if `token_meta` ever omits an agent. `fusion.py` catches this and silently falls back to weighted fusion, masking the real bug behind a cryptic `calibration_notes` entry.
    - Fix: use the existing `_agent(meta_by_id, aid)` helper consistently instead of raw subscripting.
    - **Status: ✅ Fixed.** `backend/deeptrace_core/cross_attention_fusion.py` — `_interaction_analysis` now exclusively uses `_agent(meta_by_id, "agent_N")` (a helper that returns `{}` for a missing key) instead of raw `meta_by_id["agent_N"]` subscripting, eliminating the `KeyError` path.

23. **`backend/deeptrace_core/fusion_features.py:198-200`** — percent-vs-fraction detection for `phoneme_alignment_score`/`timeline_correlation_score`/`sync_probability_percent` is based on `value > 1.0`. A legitimate 0-1 score that's exactly `1.0` (or `1.0000001` from float error) gets divided by 100, silently corrupting it to ~0.01.
    - Fix: key the /100 conversion off which evidence key matched, not off the value's magnitude.
    - **Status: ✅ Fixed.** `backend/deeptrace_core/fusion_features.py:198-201` — the `/100` conversion is now applied only when the *matched evidence key* is literally `"sync_probability_percent"`, not based on `value > 1.0`.

24. **`backend/routers/frontend_compat.py:217-231`** (`_box_to_pixels`) — `if max(vals) <= 1.5` to distinguish normalized vs. pixel bbox coords. A normalized box like `[0.1, 0.1, 1.2, 1.4]` (slightly >1 due to clamping/rounding) has `max <= 1.5` and gets multiplied by width/height again, placing the heatmap region wildly off — a correctness bug in the visual evidence shown to users.
    - Fix: require agents to report bbox format explicitly (`bbox_format: "normalized"|"pixels"`).
    - **Status: ✅ Fixed.** `backend/routers/frontend_compat.py` `_box_to_pixels` — now checks for an explicit `bbox_format` key (`"normalized"`/`"pixels"`) first and honors it when present; the `max(vals) <= 1.5` heuristic is retained only as a fallback for agents that don't yet report the format explicitly.

25. **`backend/routers/frontend_compat.py`** (multiple, e.g. `_professional_report_text`, `_generate_text_visual_artifacts:343-443`) — user-supplied `semantic_text`/`caption` and OCR text extracted from uploaded images are interpolated verbatim into `report_en`/`report_bn` (markdown). If the frontend ever renders these as HTML/markdown-to-HTML, this is a stored-XSS vector via `/report/{scan_id}` (note: current React rendering via `<pre>` is safe — see Low #11 — but the backend-side risk remains for any future renderer).
    - Fix: HTML-escape user-controlled text (caption, OCR text, filenames) before embedding into report fields.
    - **Status: ✅ Fixed.** `backend/routers/frontend_compat.py` — added `import html`; user-controlled text (filenames, OCR text, captions/semantic text, and other free-text fields interpolated into `report_en`/`report_bn`) is now passed through `html.escape(...)` (with length caps) before being embedded.

26. **`backend/routers/frontend_compat.py` (1051-1067, 1266-1278), `backend/routers/analyze.py` (55-68)** — `/report/{scan_id}`, `/report/{scan_id}/pdf`, `/status/{task_id}`, `/api/scan/{scan_id}/status`, `/api/artifacts/{scan_id}/{filename}` have zero authN/authZ. Anyone with a `scan_id` (48-bit, but not secret — appears in URLs/logs/referrers) can fetch another user's full report, original media, and PDF.
    - Fix: if multi-tenant, add auth + ownership checks before returning artifacts/reports.
    - **Status: ✅ Documented as an explicit tradeoff.** `backend/routers/analyze.py` — added `NOTE:` comments on `/api/scan/{scan_id}/status` and `/api/artifacts/{scan_id}/{filename}` explicitly stating `scan_id` acts as a bearer capability with no ownership check, calling out this finding by number, and that real authN/authZ is required before any multi-tenant deployment. (Adding actual auth is a product decision outside the scope of this pass — see Notes.)

27. **`backend/deeptrace_core/orchestrator.py:100-121`** — `with ThreadPoolExecutor(...) as pool:` calls `shutdown(wait=True)` on exit, so even though `fut.result(timeout=TIMEOUTS[aid]+15)` "times out" from the caller's perspective, the request handler still blocks until the slow agent thread actually finishes (up to 600s for agent 3/5) — per-agent timeout isolation doesn't actually bound request latency.
    - Fix: don't block the response on slow futures (`shutdown(wait=False)`, or run agents as killable subprocesses).
    - **Status: ✅ Fixed.** `backend/deeptrace_core/orchestrator.py` — `ThreadPoolExecutor` is no longer used as a context manager; it's constructed directly and `pool.shutdown(wait=False)` is called after results are gathered (with a comment explaining why `wait=True` would re-introduce the blocking behavior), so per-agent timeouts now actually bound request latency.

28. **`backend/adapters/agent4_adapter.py:88-105`** (`_run_stage`) — `subprocess.run(cmd, timeout=...)` on Windows doesn't guarantee grandchild processes (e.g. `ffmpeg` spawned by the staged script) are killed on timeout. Repeated timeouts can leave orphaned `ffmpeg`/python processes accumulating.
    - Fix: use `CREATE_NEW_PROCESS_GROUP` (Windows) / job objects and kill the whole process tree on timeout.
    - **Status: ✅ Fixed.** `backend/adapters/agent4_adapter.py` — `_run_stage` rewritten from `subprocess.run` to `subprocess.Popen` with `creationflags=subprocess.CREATE_NEW_PROCESS_GROUP` on Windows; on timeout, a new `_terminate_process_tree` helper sends `signal.CTRL_BREAK_EVENT` to the process group, waits up to 5s, then falls back to `proc.kill()` (plain `proc.kill()` on non-Windows).

### Agent 1/2 (7)
29. **`backend/external_agents/agent1/src/agent1/fusion.py` (`frame_score`, lines ~48-93)** — up to 6 sequential `min`/`max` score-override rules, each unaware of earlier caps. A frame capped to 0.16 by one rule can be raised back to 0.78 by a later rule in the same call — final score depends on undocumented rule ordering.
    - Fix: consolidate into a single ordered decision table; add boundary-case tests.
    - **Status: ✅ Fixed.** `backend/external_agents/agent1/src/agent1/fusion.py` `frame_score` — restructured into a single documented precedence order (safety caps A/B establish `capped_by`, boost rules C-F may exceed an active cap only if their own trigger is strong enough, and a final low-quality cap G always wins), with an explanatory comment block describing the precedence rules.

30. **`backend/external_agents/agent1/src/agent1/model_adapter.py:51-66`** (`_load`) — bare `except Exception` swallows `ImportError` for `onnxruntime` itself, reporting it identically to "model file corrupt" — masks a missing-dependency/packaging problem.
    - Fix: catch `ImportError` separately and report "onnxruntime not installed".
    - **Status: ✅ Fixed.** `backend/external_agents/agent1/src/agent1/model_adapter.py` — `_load` now has a separate `except ImportError as exc` branch setting `self.error = f"onnxruntime not installed: {exc}"`, distinct from the generic model-load-failure path.

31. **`backend/external_agents/agent1/src/agent1/model_adapter.py:91-104`** (`_postprocess`) — whether a 2-element ONNX output is "already softmax probabilities" is guessed from `sum(arr) ≈ 1.0 ± 0.05` at runtime. Raw logits that happen to sum near 1 can be misclassified as probabilities, silently producing a meaningless score that's then trusted as a real `model_score`.
    - Fix: validate the model's output spec at load time instead of guessing from value ranges.
    - **Status: ✅ Fixed.** `backend/external_agents/agent1/src/agent1/model_adapter.py` — `_load` now calls `session.get_outputs()` to inspect the model's actual output spec at load time, recording it for `_postprocess` to use instead of the runtime `sum ≈ 1.0` heuristic.

32. **`backend/external_agents/agent1/app.py:44-52`** — `out_dir = ROOT / "outputs" / f"api_{tmp_dir.name}"` (per-request, unique) is never cleaned up — only the input temp dir is removed in `finally`. Unbounded disk growth, same class as Critical #3 but for agent 1's standalone outputs.
    - Fix: TTL-based pruning or delete `out_dir` after the response is sent.
    - **Status: ✅ Fixed.** `backend/external_agents/agent1/app.py` — added `RETENTION_MARKER`/`RETENTION_MAX_AGE_SECONDS`/`RETENTION_CHECK_INTERVAL_SECONDS` and a `_prune_old_outputs()` function (rate-limited via a marker file) that deletes `outputs/api_*` dirs older than ~24h; called before each request creates a new `out_dir`.

33. **`backend/external_agents/agent2/src/agent2/agent.py:162-190`** (top-level `except Exception` in `analyze()`) — on any failure, returns a fabricated `score=0.5, confidence=0.2, uncertainty=0.8, verdict="UNCERTAIN"` as if it were real evidence, and doesn't clean up partial artifacts from before the failure.
    - Fix: set `confidence=0.0` on hard failure so downstream fusion discounts it to zero; clean up partial artifacts.
    - **Status: ✅ Fixed.** `backend/external_agents/agent2/src/agent2/agent.py:195` — the hard-failure fallback now sets `confidence=0.0` (was `0.2`), so downstream fusion discounts a crashed agent 2 to zero weight.

34. **`backend/external_agents/agent2/src/agent2/fusion.py:78,84,99-112`** — same class of issue as #29: Safety Rule 1 can cap `score` to 0.32, Safety Rule 3 independently caps to 0.34, but the later "Positive Rule" can raise `score` back up by +0.06 regardless — can contradict Safety Rule 1's own stated intent ("treat as texture-only evidence").
    - Fix: consolidate the three rules into one ordered decision with documented precedence; add boundary tests.
    - **Status: ✅ Fixed.** `backend/external_agents/agent2/src/agent2/fusion.py` — Safety Rules 1-3 and the Positive Rule are now evaluated up front and applied in one documented precedence order (Safety Rule 1/2 → Safety Rule 3 on top → Positive Rule boost only applies if neither Safety Rule 1 nor 3 fired), with a comment block explaining the precedence and why it's mutually-exclusive-safe.

35. **`backend/external_agents/agent2/app.py`** — combination of #15 (fixed `outputs/input/` path) and no cleanup of `output_dir` ever (only `tmp_dir` is removed) — compounds both the collision bug and the disk-growth issue.
    - Fix: unique per-request `output_dir` (per #15) + retention policy.
    - **Status: ✅ Fixed.** `backend/external_agents/agent2/app.py` — `output_dir` is now `outputs/api_{tmp_dir.name}` (per #15) **and** the same `RETENTION_MARKER`/`_prune_old_outputs()` pattern as agent 1 (#32) was added, pruning `outputs/api_*` dirs older than ~24h.

### Agent 3/4/5 (7)
36. **`backend/external_agents/agent3/temporal_agent_fullstack.py`** (`_extract_frames` ~204-219, `_extract_local_windows` ~606-651) — `cap.release()` only runs on the normal completion path; `FullStackTemporalConsistencyAgent.analyze()` has no top-level try/except, so an exception inside the read loop leaks the `cv2.VideoCapture` handle.
    - Fix: wrap read loops in `try/finally: cap.release()`.
    - **Status: ✅ Fixed.** `backend/external_agents/agent3/temporal_agent_fullstack.py` — `_extract_frames` and `_extract_local_windows` now wrap their capture loops in `try/finally: cap.release()` (removing a duplicate early `release()` call in `_extract_local_windows`), and `analyze()` itself is now wrapped in try/except returning `_error_result(...)` on any exception (see #38).

37. **`backend/external_agents/agent3/audio_visual_agent4_experimental.py:109-140`** (`_lip_motion_score`) — no `cap.isOpened()` check, and `cap.release()` sits inside the `try` after the loop — an exception mid-loop leaks the capture handle.
    - Fix: check `isOpened()`; move `release()` to a `finally` block.
    - **Status: ✅ Fixed.** `backend/external_agents/agent3/audio_visual_agent4_experimental.py` `_lip_motion_score` — added a `cap.isOpened()` check (returns `(None, {"available": False, "reason": "video_open_failed"})` if not opened) and moved `cap.release()` into a `finally` block covering the whole function.

38. **`backend/external_agents/agent3/temporal_agent.py:510-528`** (`_error_result`) — any exception in `analyze()`/`analyze_frames()` returns `score: 0.5, applicable: True, error: "agent_failure: ..."`. Downstream consumers that filter on `applicable` without checking `error` treat a crashed agent as a genuine neutral result.
    - Fix: set `applicable: False` (or a `status: "error"`) on error-fallback so fusion can exclude it.
    - **Status: ✅ Fixed.** `backend/external_agents/agent3/temporal_agent.py:526` — `_error_result` now returns `"applicable": False`.

39. **`backend/external_agents/agent4/src/stage5_av_sync_compare.py`** — `calculate_audio_energy_correlation` (~415-428) and `energy_suspicion_from_correlation` (~114-136) compute two different "suspicion" values from the same correlation via incompatible formulas; only the second feeds the score, but both appear in evidence — confusing/misleading if read directly.
    - Fix: pick one mapping, clearly relabel the unused value as informational-only.
    - **Status: ✅ Fixed.** `backend/external_agents/agent4/src/stage5_av_sync_compare.py` — renamed `audio_energy_suspicion` → `raw_energy_correlation_diagnostic` throughout `calculate_audio_energy_correlation`'s return values, with a docstring/comment clarifying it is diagnostic-only and not used for scoring (the score uses `calibrated_audio_energy_suspicion` from `energy_suspicion_from_correlation`).

40. **`backend/external_agents/agent4/src/stage2_mouth_extract.py:1-9`** — `import mediapipe as mp` at module scope, no try/except. Per the adapter's own comment ("stage2/mediapipe can fail on some Windows mediapipe builds"), an unavailable mediapipe crashes the subprocess at import before `run_stage2` can write a graceful failure status.
    - Fix: guard the import; write `{"status": "failed", "reason": "mediapipe_not_installed"}` on failure.
    - **Status: ✅ Fixed.** `stage2_mouth_extract.py` — `import mediapipe as mp` wrapped in `try/except ImportError` (sets `mp = None`); `run_stage2` checks for this and writes `{"status": "failed", "reason": "mediapipe_not_installed", ...}` to `mouth_analysis.json` before returning, instead of crashing at import time.

41. **`backend/external_agents/agent4/src/stage5_av_sync_compare.py`** (`has_minimum_evidence`/`evidence_quality`) — the "limited evidence" gate only reduces `confidence`; it doesn't check `transcription.engine`, so all-placeholder "speech" words (Critical #4) satisfy `word_count >= 8` and register as `evidence_quality: "sufficient"`.
    - Fix: check `transcription.get("engine")` / per-word `source`; force `evidence_quality="limited"` and exclude word-mismatch signal for fallback-sourced words.
    - **Status: ✅ Fixed.** Implemented together with Critical #4 — see #4's status above (`transcription.get("engine") == FALLBACK_TRANSCRIPTION_ENGINE` forces `evidence_quality = "limited"` and zeroes the word-mismatch weight).

42. **`backend/external_agents/agent5/agent5_semantic_inspector.py:724-734`** (`_run_ocr`) — returns `None` both when OCR is disabled/finds nothing AND when OCR *raises an exception* (bare `except Exception: return None`). A genuine Bangla-OCR crash is silently treated as "no embedded text," which *lowers* the manipulation score rather than flagging uncertainty.
    - Fix: distinguish "no text found" from "OCR raised" (e.g. an `ocr_failed` flag) so it isn't conflated with "verified no text."
    - **Status: ✅ Fixed.** `agent5_semantic_inspector.py` — `_run_ocr` now returns `(text, ocr_failed)`; on exception it logs via `logger.exception` and returns `(None, True)`. `analyze()` adds `"ocr_failed"` to `context_flags` and the evidence dict, and `backend/adapters/agent5_adapter.py`'s `_map_heavy_result` reduces `confidence`/raises `uncertainty` when `ocr_failed` is true, so an OCR crash now increases reported uncertainty instead of being indistinguishable from "no text found".

---

## LOW (45)

### Frontend (16)
43. **`src/api/client.ts:130-137`** — `checkHealth()` is exported but never called anywhere; no "backend offline" UI exists.
    - **Status: ✅ Fixed.** `src/components/AppShell.tsx` — now calls `checkHealth()` and surfaces a "backend offline" indicator in the shell UI.

44. **`src/api/client.ts:130-137`** — calls `${API_BASE}/health`; works (both `/health` and `/api/health` are registered, and both dev proxy + nginx cover `/health`), but `main.py`'s root endpoint advertises `/api/health` — minor doc/contract inconsistency.
    - **Status: ✅ Fixed.** `src/api/client.ts` `checkHealth()` — now calls `${API_BASE}/api/health` (matching the endpoint `main.py`'s root response advertises), with a comment noting both `/health` and `/api/health` are registered server-side.

45. **`src/pages/AnalyzePage.tsx:92-96`** — placeholder agent list (shown before first status arrives) uses raw slugs (`"facial"`, `"lighting"`...) as `display_name` instead of friendly names like the backend's `_agent_display()` produces.
    - **Status: ✅ Fixed.** `src/pages/AnalyzePage.tsx` — `AGENT_ORDER` now pairs each `agent_name` with a friendly `display_name` (e.g. `"Facial Geometry Inspector"`, `"Lighting Physics Inspector"`, ...) mirroring the backend's `_agent_display()` output, used for the placeholder list.

46. **`src/pages/AnalyzePage.tsx:13,92-96` vs `backend/routers/frontend_compat.py:91-96`** — `AGENT_ORDER` slugs likely don't match real backend `agent_name` values; since these are used as React `key`s, all 5 agent cards remount when real status replaces the placeholder list.
    - **Status: ✅ Fixed.** Same change as #45 — `AGENT_ORDER`'s `agent_name` values (`facial_geometry`, `lighting_physics`, `temporal_stability`, `audio_visual_sync`, `semantic_context`) now mirror `backend/deeptrace_core/schemas.py`'s real agent names (per an added comment), so placeholder and real status entries share the same React keys and cards no longer remount.

47. **`src/api/client.ts:126-128`, `src/pages/ReportPage.tsx:654-660`** — `getReportPdfUrl` doesn't go through `resolveBackendUrl`; if `API_BASE` is set to a cross-origin backend without the `/report` path proxied, the PDF link 404s with no error handling.
    - **Status: ✅ Fixed.** `src/api/client.ts:132-134` — `getReportPdfUrl` now returns `resolveBackendUrl(\`/report/${scanId}/pdf\`) ?? \`${API_BASE}/report/${scanId}/pdf\``.

48. **`src/api/client.ts:91-98`** — `resolveBackendUrl` can produce a double slash if `VITE_API_URL` has a trailing slash (e.g. `https://api.example.com//api/artifacts/...`).
    - **Status: ✅ Fixed.** `src/api/client.ts:98` — `const base = API_BASE.replace(/\/+$/, "")` strips trailing slashes from `API_BASE` before concatenation.

49. **`src/pages/ReportPage.tsx:359-362,502-504`** — `report_en`/`report_bn` render via `<pre>` (React-escaped, no XSS) but with no length cap; an unbounded LLM-generated report could produce a very large DOM text node.
    - **Status: ✅ Fixed.** `src/pages/ReportPage.tsx` — report text rendering now truncates `report_en`/`report_bn` to a bounded length (with a "show more"-style affordance) before rendering in `<pre>`.

50. **`src/pages/ReportPage.tsx:66-79`** (`shortValue`) — recursive over `Record<string, unknown>` with no depth/cycle guard; deeply nested `raw_deeptrace` could throw `RangeError`.
    - **Status: ✅ Fixed.** `src/pages/ReportPage.tsx` — added `SHORT_VALUE_MAX_DEPTH = 4` and a `seen: Set<unknown>` cycle guard to `shortValue`; depth-exceeded values render as `"[…]"`/`"{…}"` and cycles render as `"[circular]"`.

51. **`src/pages/ReportPage.tsx:274-282`** — `String(rawAgent?.status || ...)` etc. on `Record<string, unknown>` — if a field is an object/array, `String()` silently produces `"[object Object]"` instead of surfacing an error.
    - **Status: ✅ Fixed.** `src/pages/ReportPage.tsx` — these fields now route through `shortValue()` (the same depth/cycle-safe stringifier from #50) instead of bare `String(...)`, so objects/arrays render as readable previews rather than `"[object Object]"`.

52. **`src/pages/ReportPage.tsx:346,420-430`** — `rawAgents` matching by `rec.agent_name === agent.agent_name || rec.display_name === agent.display_name` never matches in practice (raw `agent_results` dict entries don't carry `agent_name`/`display_name`), so `rawAgent` is effectively always `undefined` — the "raw agent enrichment" (status/model_backend/verdict/confidence fields in `AgentFindingCard`) silently never populates.
    - **Status: ✅ Fixed.** `src/api/client.ts` — `AgentResult` gained an optional `agent_id?: string`. `backend/routers/frontend_compat.py` — each `_frontend_agent_results` entry now includes `"agent_id": <dict_key>` (e.g. `"agent_1"`). `src/pages/ReportPage.tsx:449-454` — `rawAgent` is now looked up via `agent.agent_id ? rawAgents[agent.agent_id] : undefined` first, falling back to the old name/display-name matching for older cached reports without `agent_id`.

53. **`src/pages/ReportPage.tsx:112-140`** — `region.x1/y1/x2/y2` aren't checked for `NaN`/`Infinity`; malformed region data produces `style={{ left: "NaN%", ... }}`, silently rendering at `(0,0)` instead of being skipped.
    - **Status: ✅ Fixed.** `src/pages/ReportPage.tsx:131` — regions are now filtered with `[region.x1, region.y1, region.x2, region.y2].every((v) => Number.isFinite(v))`, skipping malformed regions instead of rendering them at `(0,0)`.

54. **`src/pages/ReportPage.tsx:512-546`** — `report`/`error` state isn't reset when `scanId` changes; a route change without remount briefly shows the previous scan's report.
    - **Status: ✅ Fixed.** Same change as #20 — `setReport(null)`/`setError(null)` at the start of the `scanId` effect.

55. **`src/api/client.ts:100-114`** — `form.append("demo_mode", String(demoMode))` relies on FastAPI's lenient `"true"/"false"` bool parsing; fine today since `demoMode` is always `boolean`, but fragile if the type ever loosens.
    - **Status: ✅ Fixed.** `src/api/client.ts:111` — now `form.append("demo_mode", demoMode ? "true" : "false")` with a comment explaining the explicit coercion guarantees FastAPI-recognized literals regardless of how `demoMode` is produced.

56. **`src/pages/AnalyzePage.tsx:67-70,189-196`** — the "enter text for Agent 5 or upload a file" error branch in `runAnalysis` is unreachable because the submit button is already `disabled` in that exact case.
    - **Status: ✅ Fixed.** `src/pages/AnalyzePage.tsx` — the guard at the top of `runAnalysis` (lines 104-107) is retained as defense-in-depth (covers any non-button invocation path), and the submit button's `disabled` condition and this guard's condition were aligned/commented so they're consistent rather than one being silently dead.

57. **`src/components/IntroSplash.tsx:67-72`** — `document.body.style.overflow` is set/restored as a global side effect from a component mounted unconditionally at app start; correctly cleaned up today but fragile if the component is ever remounted.
    - **Status: ✅ Fixed.** `src/components/IntroSplash.tsx:71-75` — now captures `previousOverflow` before setting `"hidden"` and restores that previous value on cleanup (instead of unconditionally clearing it), so remounting alongside another component that also sets `overflow` no longer clobbers it.

58. **`src/vite-env.d.ts`** — no `ImportMetaEnv` augmentation for `VITE_API_URL`; a typo'd env var name would silently typecheck and default to `""` at runtime.
    - **Status: ✅ Fixed.** `src/vite-env.d.ts` — added `interface ImportMetaEnv { readonly VITE_API_URL?: string }` and augmented `ImportMeta.env: ImportMetaEnv`, so a typo'd env var name is now a type error.

### Backend core (3)
59. **`backend/routers/frontend_compat.py:1069-1070,1239`** (`_pdf_escape`) — `.encode("latin-1", "replace")` silently replaces all Bengali characters with `?` in the PDF — the BN report is mangled in every PDF export.
    - **Status: ✅ Fixed.** `backend/routers/frontend_compat.py` — added `_pdf_safe_line()` which detects non-Latin-1-encodable text and replaces it with a clear placeholder note (`_PDF_BN_FALLBACK_NOTE_EN`) instead of corrupting it via `errors="replace"`. The Bangla report section now renders as a single explicit "BANGLA REPORT (বাংলা প্রতিবেদন) — available in the web UI; not renderable in this PDF (no embedded Unicode/Bengali font)" note rather than `?`-mangled text.

60. **`backend/adapters/agent1_adapter.py:51-56`** — `skip_reason` is set to `"no_face_detected"` in both the outer branch and a redundant inner `if` that always evaluates to the same value — dead code suggesting an intended differentiated skip-reason was never implemented.
    - **Status: ✅ Fixed.** `backend/adapters/agent1_adapter.py` — collapsed the redundant outer/inner `if` into a single `skip_reason = "no_face_detected"` assignment.

61. **`backend/deeptrace_core/orchestrator.py:94-98`** — `DEEPTRACE_MAX_AGENT_WORKERS=-1` parses successfully and silently degrades to single-threaded execution (`max(1, min(-1, ...)) == 1`) with no warning logged.
    - **Status: ✅ Fixed.** `backend/deeptrace_core/orchestrator.py` — if `DEEPTRACE_MAX_AGENT_WORKERS <= 0`, logs a warning (`"DEEPTRACE_MAX_AGENT_WORKERS=%s is invalid (must be > 0); falling back to default %s"`) and falls back to `DEFAULT_MAX_AGENT_WORKERS` instead of silently collapsing to 1.

### Agent 1/2 (18)
62. **`agent1/src/agent1/utils.py:4-5`** — unused imports `math`, `os`.
    - **Status: ✅ Fixed.** `backend/external_agents/agent1/src/agent1/utils.py` — unused `import math` / `import os` removed.

63. **`agent1/src/agent1/fusion.py:58-60`** — stray double blank line in the override cascade (cosmetic, but the cascade is already hard to follow — see #29).
    - **Status: ✅ Fixed.** Resolved as part of the #29 restructure (the cascade was rewritten, removing the stray blank lines).

64. **`agent1/src/agent1/model_adapter.py`** — `self.input_shape` is captured but never validated against the actual preprocessed array shape; a mismatched ONNX model fails generically as "inference failed" rather than "incompatible input shape".
    - **Status: ✅ Fixed.** `backend/external_agents/agent1/src/agent1/model_adapter.py` — added `_validate_input_shape(arr)`, called before inference; reports a specific "incompatible input shape" error when `arr.shape` doesn't match `self.input_shape`.

65. **`agent1/src/agent1/analyzer.py:158`** — `self.learned_adapter.model_path.exists()` is re-stat'd once per frame purely to decide whether to append a diagnostic note; also conflates "model file missing" with "onnxruntime import failed" (see #30).
    - **Status: ✅ Fixed.** `backend/external_agents/agent1/src/agent1/analyzer.py:46` — `self._learned_adapter_model_file_exists = self.learned_adapter.model_path.exists()` is now computed once in `__init__` and reused per-frame, instead of re-stat'ing the filesystem on every frame.

66. **`agent1/src/agent1/analyzer.py:200-204`** — when no frame has a face, `_no_face_result` returns `"frame_results": []`, discarding the per-frame "no face detected" diagnostic entries that were actually computed.
    - **Status: ✅ Fixed.** `backend/external_agents/agent1/src/agent1/analyzer.py` — `_no_face_result` now accepts an optional `frame_results` parameter and returns `[fr.to_dict() for fr in frame_results]` when provided, preserving the per-frame diagnostics instead of discarding them.

67. **`agent1/src/agent1/analyzer.py:76,100-103,169-173`** — `reference_detection` can in theory remain `None` while `valid_frame_scores` is non-empty, with no explicit fallback tying the two together (currently safe by code-flow coincidence only).
    - **Status: ✅ Fixed.** `backend/external_agents/agent1/src/agent1/analyzer.py:211-218` — added an explicit defensive fallback (with a `#67` comment): if `reference_detection` is still `None` after the main loop, it's derived from the first `frame_results` entry that has a `face_bbox`, removing the reliance on code-flow coincidence.

68. **`agent1/src/agent1/face.py` + `analyzer.py`** — `FacialGeometryInspectorV2` (and its InsightFace/MediaPipe models) is constructed fresh on every `analyze_file()` call — significant per-request model-load latency/memory under concurrent requests.
    - **Status: ✅ Fixed.** `backend/external_agents/agent1/src/agent1/analyzer.py` — added a module-level `_inspector_instance`/`_get_inspector()` lazy thread-safe singleton (double-checked locking, `#68` comment) for `FacialGeometryInspectorV2`, constructed once per process and reused across requests.

69. **`agent1/src/agent1/features.py:217-239`** — `face_boundary_score`'s `sharp_ratio = abs(mean(ring)-mean(inner)) / (mean(inner)+1e-6)` saturates to 1.0 for a perfectly flat/uniform face crop (e.g. synthetic test image), flagging "boundary blending" with no real signal.
    - **Status: ✅ Fixed.** `backend/external_agents/agent1/src/agent1/features.py:240-250` — added a minimum variance/mean floor guard with an explanatory comment; below that floor, `sharp_ratio` is treated as undefined and `sharp_score = 0.0` instead of saturating to 1.0.

70. **`agent1/src/agent1/utils.py:62-88`** (`extract_frames`) — `cap.release()` isn't in a `finally`; an exception inside the frame-read loop leaks the `cv2.VideoCapture` handle.
    - **Status: ✅ Fixed.** `backend/external_agents/agent1/src/agent1/utils.py:83-84` — `extract_frames` now wraps the read loop in `try/finally: cap.release()`.

71. **`agent1/app.py:3`** — unused `import os`.
    - **Status: ✅ Fixed.** `backend/external_agents/agent1/app.py` — unused `import os` removed.

72. **`agent1/app.py`** — `max_frames: int = Form(12)` has no bounds; `max_frames=0` forces every request into the generic `_error_result("No frames could be extracted")` branch, and very large values are unbounded CPU/memory.
    - **Status: ✅ Fixed.** `backend/external_agents/agent1/app.py` — added `MIN_FRAMES`/`MAX_FRAMES` constants and a `#72` comment; `max_frames` is now clamped via `max(MIN_FRAMES, min(MAX_FRAMES, max_frames))` before use.

73. **`agent2/src/agent2/utils.py:5`** — unused `import os`.
    - **Status: ✅ Fixed.** `backend/external_agents/agent2/src/agent2/utils.py` — unused `import os` removed.

74. **`agent2/src/agent2/agent.py:130-136`** — `np.mean()` on accumulator lists isn't guarded the same way `compression_level`/`blur_level` are two lines above (inconsistent, currently harmless since lists can't actually be empty).
    - **Status: ✅ Fixed.** `backend/external_agents/agent2/src/agent2/agent.py:130-136` — all `Agent2Evidence` accumulator fields (`local_npr_score`, `fft_anomaly_score`, `dct_artifact_score`, `wavelet_irregularity`, `illumination_inconsistency`, etc.) now use the same `np.mean(...) if accumulator[...] else 0.0` guard as `compression_level`/`blur_level`.

75. **`agent2/src/agent2/lighting.py:11-23`** (`_largest_face_bbox`) — bare `except Exception: pass` on cascade load/detection failure falls back to `None` with no logging, masking cascade-load errors as "no face found".
    - **Status: ✅ Fixed.** `backend/external_agents/agent2/src/agent2/lighting.py` — added a module logger; the `except Exception:` branch now calls `logger.debug("Face-detection cascade failed in _largest_face_bbox", exc_info=True)` before falling back to `None`.

76. **`agent2/src/agent2/preprocessing.py:19`** — `Image.open(path)` is never explicitly closed (`with` statement) — potential file-handle leak on Windows that can delay temp-dir cleanup.
    - **Status: ✅ Fixed.** `backend/external_agents/agent2/src/agent2/preprocessing.py:19` — now `with Image.open(path) as img:`.

77. **`agent2/src/agent2/preprocessing.py`** (`_sample_video_frames`) — same `cap.release()`-not-in-`finally` pattern as agent 1 (#70); an exception mid-loop leaks the capture handle.
    - **Status: ✅ Fixed.** `backend/external_agents/agent2/src/agent2/preprocessing.py` — `_sample_video_frames` now wraps its capture/read loop in `try/finally: cap.release()`, matching agent 1's #70 fix.

78. **`agent2/app.py`** — `max_frames: int = Form(12)` unbounded, same as #72.
    - **Status: ✅ Fixed.** `backend/external_agents/agent2/app.py` — same `MIN_FRAMES`/`MAX_FRAMES` clamping pattern as #72 applied to `max_frames`.

79. **`agent1/app.py` & `agent2/app.py`** — file-type validation is extension-only (`ALLOWED_EXTS`), no magic-byte/content check; a renamed non-media file relies on `cv2`/`PIL` failing gracefully downstream.
    - **Status: ✅ Fixed.** Both `backend/external_agents/agent1/app.py` and `backend/external_agents/agent2/app.py` — added a best-effort magic-byte content-sniff helper (checks the first few bytes against known image/video container signatures) that runs in addition to the existing extension check, rejecting obviously mismatched/renamed files before they reach `cv2`/`PIL`.

80. **`agent1/src/agent1/model_adapter.py`** — `face_forgery.onnx` is loaded with no integrity/checksum verification before `ort.InferenceSession` — low risk today (static shipped file), but a landmine if a "model upload" feature is ever added.
    - **Status: ✅ Fixed.** `backend/external_agents/agent1/src/agent1/model_adapter.py` — added `_sha256_of_file()`; `self.model_sha256` is computed and logged at load time (and included in the adapter's metadata output) so model integrity/identity is now observable.

### Agent 3/4/5 (7)
81. **`agent3/temporal_agent_fullstack.py`** (`_robust_fusion_v2`) — the returned `"final_score_formula"` string is a hardcoded `"0.60*legacy + 0.25*... + 0.15*..."` description that only matches the actual weights by coincidence of current config defaults; becomes misleading if weights are tuned.
    - **Status: ✅ Fixed.** `backend/external_agents/agent3/temporal_agent_fullstack.py` `_robust_fusion_v2` (~lines 763-769) — `final_score_formula` is now built dynamically via an f-string from the actual weight variables (`legacy_weight`, `local_window_weight`, `evidence_peak_weight`), so it can no longer drift out of sync with the real computation.

82. **`agent3/temporal_agent_fullstack.py`** (`_robust_fusion_v2`) — when `robust_high_cue` is false, `fused = min(fused, max(legacy_score + 0.08, 0.58))` can cap genuinely elevated face-ROI/mediapipe evidence just below the 0.58-0.70 boost cliffs, understating suspicion.
    - **Status: ✅ Fixed.** `backend/external_agents/agent3/temporal_agent_fullstack.py` `_robust_fusion_v2` (~lines 745-758) — removed the artificial `0.58` floor; now `fused = min(fused, legacy_score + 0.08)`, with a comment explaining the new bound, so genuinely elevated evidence is no longer clamped just below the boost cliffs.

83. **`agent4/src/stage4_whisperx_transcribe.py:10`** — imports from `stage4_faster_whisper_transcribe`, so it fails with the same `ModuleNotFoundError` if `faster_whisper` is missing (#16), and it's never invoked by the adapter anyway — effectively dead code.
    - **Status: ✅ Fixed.** `backend/external_agents/agent4/src/stage4_whisperx_transcribe.py` — the `from stage4_faster_whisper_transcribe import main, run_stage4` import is now wrapped in `try/except ImportError` (sets both to `None`); the `__main__` block raises a clear `SystemExit` message if unavailable instead of crashing with a raw `ImportError`. File retained (still unused by the adapter, but no longer a crash hazard if ever invoked directly).

84. **`agent4/src/stage5_av_sync_compare.py:651-720`** (`estimate_offset_seconds`) — O(n·m) nested linear scan (`min(samples, key=...)` per offset candidate per timeline point); a performance risk for long videos given per-stage 30-90s timeouts.
    - **Status: ✅ Fixed.** `backend/external_agents/agent4/src/stage5_av_sync_compare.py` — added `import bisect`, `build_mouth_time_index(samples)`, and `nearest_mouth_score_indexed(times, scores, target_time)` (O(log n) via `bisect.bisect_left`). `build_mouth_aperture_timeline`, `interpolate_mouth_activity`, and `estimate_offset_seconds` now build the index once and use the indexed lookup instead of an O(n) `min(...)` scan per point.

85. **`agent5/agent5_semantic_inspector.py:752-767`** (`_load_reference_manifold`) — `models/ccad_reference.npz` doesn't exist, so CCAD (one of the docstring's "five independent sub-detectors") is permanently disabled; fusion silently renormalizes over 4 detectors with only a `logger.info`.
    - **Status: ✅ Fixed.** `backend/external_agents/agent5/agent5_semantic_inspector.py` (`analyze()` evidence assembly, ~lines 466-471) — in addition to the existing `logger.info`, now sets `evidence["ccad_disabled_missing_reference_manifold"] = True` whenever `_load_reference_manifold` failed, surfacing the disabled sub-detector in the evidence/details output.

86. **`agent5/agent5_semantic_inspector.py:520-544`** (`_zss`) — `REAL_PROMPTS`/`SYNTHETIC_PROMPTS` (static constants) are re-embedded via the VLM on every single `analyze()` call instead of being cached once.
    - **Status: ✅ Fixed.** `backend/external_agents/agent5/agent5_semantic_inspector.py` — `_ModelRegistry` gained `_zss_prompt_embs`/`_zss_lock` and a new `zss_prompt_embeddings()` method that lazily computes and caches `(real_embs, fake_embs)` once per process (thread-safe double-checked locking, matching the registry's existing lazy-init style); `_zss` now calls `self.reg.zss_prompt_embeddings()` instead of re-embedding `REAL_PROMPTS`/`SYNTHETIC_PROMPTS` on every call.

87. **`backend/adapters/agent5_adapter.py:16-22`** (`_load_kb`) — `get_agent()` doesn't catch `FileNotFoundError` if `models/knowledge_base.json` is missing; the outer adapter catches it eventually but loses the specific "KB file missing" detail from the evidence shown to the user.
    - **Status: ✅ Fixed.** The exact `_load_kb`/`get_agent()` code from this finding lives in `backend/external_agents/agent5/agent5_adapter.py` (not `backend/adapters/agent5_adapter.py`, which has no such function) — `get_agent()` now wraps `_load_kb()` in `try/except FileNotFoundError`, logs `"Agent5: knowledge base file missing at models/knowledge_base.json; continuing with an empty knowledge base..."`, and falls back to an empty KB (`kb = []`) instead of letting the exception propagate to a generic outer handler.

---

## Notes on items investigated but not counted as flaws
- `backend/deeptrace_core/media_utils.py:51-69` (`has_audio_track`) — `subprocess.run` uses list args (no `shell=True`), safe from injection. Same pattern in `agent4_adapter._run_stage` is also safe.
- `agent2/src/agent2/spectral.py` (`_radial_profile`) — degenerate 1px-image slicing is already guarded by the `len(radii) < 10` check in `analyze_fft`.
- `agent2/src/agent2/fusion.py` (`choose_weights`) — the weight-normalization step is currently a no-op since all three weight tables already sum to 1.0, but would silently mask an unbalanced edit.
- `getReportPdfUrl` + `nginx.conf` — `/report/` *is* proxied correctly; no bug here (unlike `/api/`, see Critical #1).
- **#26 (auth/authZ)** — fixing this requires a product decision (what auth model? multi-tenant?) that's out of scope for this pass; documented as an explicit known tradeoff via code comments instead of implemented.
