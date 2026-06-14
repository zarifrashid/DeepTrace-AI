"""
DeepTrace orchestrator — the conductor.

Generates a scan, detects media, runs applicable agents in parallel with
per-agent timeouts, injects NOT_APPLICABLE results for logically-skipped
agents, validates every result, fuses the usable ones, and produces the
bilingual report. One failing agent never breaks the request.
"""
from __future__ import annotations

import logging
import os
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from pathlib import Path
from typing import Any, Dict, List

from adapters import ADAPTERS
from adapters.base import TIMEOUTS
from . import media_utils, schemas, status_store
from .artifact_utils import make_scan_folders
from .explainer import generate_forensic_report
from .fusion import fuse_agent_results

logger = logging.getLogger(__name__)

DEFAULT_MAX_AGENT_WORKERS = 5


def _gen_scan_id() -> str:
    return "scan_" + uuid.uuid4().hex[:12]


def _plan(media_type: str, has_audio: bool) -> Dict[str, str]:
    """Return {agent_id: 'run' | reason-for-not-applicable}."""
    plan = {"agent_1": "run", "agent_2": "run", "agent_5": "run"}
    if media_type == "video":
        plan["agent_3"] = "run"
        plan["agent_4"] = "run" if has_audio else "no_audio_track"
    else:  # image
        plan["agent_3"] = "run"  # single-frame sharpness/fallback mode
        plan["agent_4"] = "image_input"
    return plan


def _run_one(agent_id: str, kwargs: Dict[str, Any]) -> Dict[str, Any]:
    fn = ADAPTERS[agent_id]
    return fn(**kwargs)


def analyze_media(input_path: str, caption: str = "", ocr_text: str = "",
                  demo_mode: bool = False) -> Dict[str, Any]:
    start = time.time()
    scan_id = _gen_scan_id()
    status_store.init_scan(scan_id)
    folders = make_scan_folders(scan_id)

    # --- media inspection ---
    try:
        media_type, _ext = media_utils.validate_upload(input_path)
    except media_utils.UnsupportedMediaError as exc:
        status_store.finish_scan(scan_id, "failed")
        return {"scan_id": scan_id, "error": f"unsupported_or_invalid_media: {exc}",
                "verdict": "NOT_APPLICABLE", "agent_results": {}}

    has_audio = media_utils.has_audio_track(input_path) if media_type == "video" else False
    if not ocr_text:
        ocr_text = media_utils.extract_ocr_text(input_path)

    plan = _plan(media_type, has_audio)

    agent_results: Dict[str, Dict[str, Any]] = {}

    # NOT_APPLICABLE agents (no execution).
    for agent_id, decision in plan.items():
        if decision != "run":
            agent_results[agent_id] = schemas.not_applicable_result(agent_id, decision)
            status_store.set_agent(scan_id, agent_id, "not_applicable", 0)

    run_ids = [aid for aid, d in plan.items() if d == "run"]
    for aid in run_ids:
        status_store.set_agent(scan_id, aid, "running", 10)

    common = {
        "file_path": str(input_path),
        "media_type": media_type,
        "scan_id": scan_id,
        "caption": caption,
        "ocr_text": ocr_text,
        "demo_mode": demo_mode,
        "has_audio": has_audio,
        "log_dir": str(folders["logs"]),
    }

    # Parallel execution with per-agent timeout isolation.
    # Keep agents independent; default is true 5-agent parallelism.
    # Set DEEPTRACE_MAX_AGENT_WORKERS=1 only on very low-memory machines.
    try:
        max_workers = int(os.environ.get("DEEPTRACE_MAX_AGENT_WORKERS", str(DEFAULT_MAX_AGENT_WORKERS)))
    except ValueError:
        max_workers = DEFAULT_MAX_AGENT_WORKERS
    if max_workers <= 0:
        logger.warning(
            "DEEPTRACE_MAX_AGENT_WORKERS=%s is invalid (must be > 0); falling back to default %s",
            os.environ.get("DEEPTRACE_MAX_AGENT_WORKERS"), DEFAULT_MAX_AGENT_WORKERS,
        )
        max_workers = DEFAULT_MAX_AGENT_WORKERS
    max_workers = max(1, min(max_workers, len(run_ids) or 1))

    # Don't use ThreadPoolExecutor as a context manager: its __exit__ calls
    # shutdown(wait=True), which would block this request until every
    # submitted future finishes -- even ones we've already given up on via
    # fut.result(timeout=...) below. Instead, gather/timeout each future
    # individually, then shut down without waiting for stragglers so the
    # response isn't held hostage by a genuinely-hung agent thread.
    pool = ThreadPoolExecutor(max_workers=max_workers)
    try:
        futures = {}
        for aid in run_ids:
            kwargs = dict(common)
            kwargs["output_dir"] = str(folders["agents"] / aid)
            Path(kwargs["output_dir"]).mkdir(parents=True, exist_ok=True)
            futures[aid] = pool.submit(_run_one, aid, kwargs)

        for aid, fut in futures.items():
            try:
                result = fut.result(timeout=TIMEOUTS[aid] + 15)
            except FutureTimeout:
                result = schemas.failed_result(aid, f"timeout after {TIMEOUTS[aid]}s")
            except Exception as exc:
                result = schemas.failed_result(aid, f"adapter_crash: {exc}")
            # final safety validation + repair
            problems = schemas.validate(result)
            if problems:
                result = schemas.normalize(aid, result)
            agent_results[aid] = result
            status_store.set_agent(scan_id, aid, result.get("status", "failed"),
                                   100 if result.get("status") == "completed" else 0)
    finally:
        pool.shutdown(wait=False)

    ordered = [agent_results[aid] for aid in schemas.ALL_AGENT_IDS]

    # --- fusion + report ---
    fusion = fuse_agent_results(ordered, media_type, has_audio, demo_mode=demo_mode)
    report = generate_forensic_report(fusion, ordered)

    # collect top-level artifacts + timeline
    artifacts: Dict[str, str] = {}
    timeline: List[Dict[str, Any]] = []
    warnings: List[str] = []
    for r in ordered:
        for k, v in (r.get("artifacts") or {}).items():
            artifacts[f"{r['agent_id']}_{k}"] = v
        timeline.extend(r.get("timeline") or [])
        warnings.extend(r.get("warnings") or [])

    status_store.finish_scan(scan_id, "completed")

    response = {
        "scan_id": scan_id,
        "media_type": media_type,
        "has_audio": has_audio,
        "demo_mode": demo_mode,
        "verdict": fusion["verdict"],
        "confidence": fusion["confidence"],
        "uncertainty": fusion["uncertainty"],
        "fusion_score": fusion["fusion_score"],
        "raw_score": fusion["raw_score"],
        "weights_used": fusion["weights_used"],
        "attention_weights": fusion.get("attention_weights", fusion.get("weights_used", {})),
        "fusion_backend": fusion.get("fusion_backend", "weighted_fallback"),
        "cross_modal_interactions": fusion.get("cross_modal_interactions", []),
        "primary_signals": fusion.get("primary_signals", []),
        "debug": fusion.get("debug", {}),
        "agent_agreement": fusion["agent_agreement"],
        "high_risk_agents": fusion["high_risk_agents"],
        "missing_modalities": fusion["missing_modalities"],
        "recommendation": fusion["recommendation"],
        "agent_scores": {AID_NAME(r): r.get("score") for r in ordered},
        "agent_results": {r["agent_id"]: r for r in ordered},
        "report_en": report["report_en"],
        "report_bn": report["report_bn"],
        "report_markdown": report.get("report_markdown"),
        "report_source": report.get("report_source"),
        "explanation_backend": report.get("explanation_backend"),
        "llm_metadata": report.get("llm_metadata"),
        "report_quality_checks": report.get("report_quality_checks"),
        "timeline": timeline,
        "artifacts": artifacts,
        "processing_time": round(time.time() - start, 3),
        "warnings": warnings,
    }
    return response


def AID_NAME(r: Dict[str, Any]) -> str:
    return schemas.AGENT_REGISTRY[r["agent_id"]]["agent_name"]


def demo_result() -> Dict[str, Any]:
    """Clearly-labeled deterministic sample case for the frontend fallback."""
    agents = []
    sample = {
        "agent_1": (0.18, "AUTHENTIC", 0.72, 0.20, "real"),
        "agent_2": (0.27, "AUTHENTIC", 0.61, 0.30, "real"),
        "agent_3": (0.81, "MANIPULATED", 0.66, 0.28, "real"),
        "agent_4": (0.74, "MANIPULATED", 0.58, 0.34, "real"),
        "agent_5": (0.22, "AUTHENTIC", 0.55, 0.40, "real"),
    }
    for aid, (sc, vd, cf, un, mb) in sample.items():
        r = schemas.blank_result(aid)
        r.update({"score": sc, "verdict": vd, "confidence": cf, "uncertainty": un,
                  "model_backend": mb, "status": "completed", "applicable": True,
                  "usable_for_fusion": True,
                  "evidence": {"note": "DEMO sample evidence — not a real analysis."}})
        agents.append(r)
    fusion = fuse_agent_results(agents, "video", True, demo_mode=True)
    report = generate_forensic_report(fusion, agents)
    return {
        "scan_id": "demo_sample",
        "media_type": "video", "has_audio": True, "demo_mode": True,
        "verdict": fusion["verdict"], "confidence": fusion["confidence"],
        "uncertainty": fusion["uncertainty"], "fusion_score": fusion["fusion_score"],
        "raw_score": fusion["raw_score"], "weights_used": fusion["weights_used"],
        "attention_weights": fusion.get("attention_weights", fusion.get("weights_used", {})),
        "fusion_backend": fusion.get("fusion_backend", "weighted_fallback"),
        "cross_modal_interactions": fusion.get("cross_modal_interactions", []),
        "agent_results": {r["agent_id"]: r for r in agents},
        "report_en": report["report_en"], "report_bn": report["report_bn"],
        "report_markdown": report.get("report_markdown"),
        "report_source": report.get("report_source"),
        "explanation_backend": report.get("explanation_backend"),
        "llm_metadata": report.get("llm_metadata"),
        "report_quality_checks": report.get("report_quality_checks"),
        "demo_note": "Demo fallback used because heavy model/runtime was unavailable.",
    }
