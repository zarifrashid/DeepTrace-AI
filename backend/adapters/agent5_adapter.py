"""
Agent 5 adapter — Semantic Context Inspector (Zarif).

Stable integration wrapper for the DeepTrace backend.

Important product behavior:
- A normal user is not required to provide a caption.
- If caption/OCR/source context is empty, Agent 5 returns immediately with a
  clean no-context result instead of loading multi-GB semantic models.
- Heavy SigLIP/SBERT/NLI inference is opt-in via DEEPTRACE_AGENT5_ENABLE_HEAVY=1.
- If heavy inference fails, the adapter falls back to a lightweight deterministic
  semantic/OCR consistency check and never times out the whole pipeline.
"""
from __future__ import annotations

import os
import re
import time
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Set

from deeptrace_core import schemas
from .base import AGENT_DIRS, temp_syspath, pushd

AGENT_ID = "agent_5"
_DIR = AGENT_DIRS[AGENT_ID]

_TRUE = {"1", "true", "yes", "y", "on"}
_HEAVY_ENABLED = os.environ.get("DEEPTRACE_AGENT5_ENABLE_HEAVY", "0").strip().lower() in _TRUE
_RUN_WITHOUT_CONTEXT = os.environ.get("DEEPTRACE_AGENT5_RUN_WITHOUT_CONTEXT", "0").strip().lower() in _TRUE

_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "in", "on", "of", "to", "for", "and", "or", "with", "at",
    "this", "that", "these", "those", "video", "image", "photo", "picture", "person", "people", "man", "woman",
    "একটি", "এই", "সে", "যে", "ও", "এবং", "এর", "জন্য", "ভিডিও", "ছবি", "মানুষ",
}


def _clean_text(value: Any) -> str:
    return str(value or "").strip()


def _tokens(text: str) -> Set[str]:
    toks = re.findall(r"[\w\u0980-\u09FF]+", text.lower(), flags=re.UNICODE)
    return {t for t in toks if len(t) >= 2 and t not in _STOPWORDS}


def _numbers(text: str) -> Set[str]:
    return set(re.findall(r"\d+(?:[.,]\d+)?", text))


def _clamp01(x: Any, default: float = 0.0) -> float:
    try:
        v = float(x)
    except Exception:
        return default
    if v != v:
        return default
    return max(0.0, min(1.0, v))


def _context_result(reason: str, processing_time: float) -> Dict[str, Any]:
    """Fast no-context result. Visible in report, excluded from fusion as not applicable."""
    r = schemas.not_applicable_result(AGENT_ID, reason)
    r.update({
        "score": 0.5,
        "confidence": 0.0,
        "uncertainty": 1.0,
        "model_backend": "unavailable",
        "evidence": {
            "clip_similarity": None,
            "sbert_match": None,
            "synthetic_signature_score": None,
            "context_flags": [reason],
            "ocr_text": None,
            "explanations": [
                "Agent 5 needs a caption, OCR text, claim text, or source context to evaluate semantic mismatch.",
                "No semantic claim was provided, so heavy semantic models were intentionally not loaded.",
            ],
            "heavy_model_loaded": False,
            "skip_is_expected_product_behavior": True,
        },
        "warnings": ["agent5_no_caption_or_ocr_context_fast_skip"],
        "processing_time": processing_time,
    })
    return r


def _lightweight_semantic_result(caption: str, ocr_text: str, media_type: str, start: float,
                                 reason: str = "lightweight_semantic_fallback") -> Dict[str, Any]:
    cap = _clean_text(caption)
    ocr = _clean_text(ocr_text)
    cap_toks = _tokens(cap)
    ocr_toks = _tokens(ocr)
    shared = cap_toks & ocr_toks
    union = cap_toks | ocr_toks
    overlap = (len(shared) / len(union)) if union else None

    cap_nums = _numbers(cap)
    ocr_nums = _numbers(ocr)
    number_conflict = bool(cap_nums and ocr_nums and cap_nums.isdisjoint(ocr_nums))

    flags = []
    explanations = []
    score = 0.5
    confidence = 0.15

    if cap and ocr:
        if number_conflict:
            flags.append("ocr_caption_number_conflict")
            score = 0.66
            confidence = 0.42
            explanations.append("Caption and visible OCR text contain conflicting numbers/dates, which is a semantic warning.")
        elif overlap is not None and overlap < 0.10 and len(cap_toks) >= 3 and len(ocr_toks) >= 3:
            flags.append("caption_ocr_low_overlap")
            score = 0.58
            confidence = 0.34
            explanations.append("Caption and OCR text have very low token overlap; possible context mismatch, but evidence is weak without the full semantic model.")
        else:
            flags.append("caption_ocr_consistent_or_insufficient_conflict")
            score = 0.32
            confidence = 0.34
            explanations.append("Caption and OCR text do not show an obvious lightweight contradiction.")
    elif ocr:
        flags.append("ocr_text_present_caption_missing")
        score = 0.5
        confidence = 0.18
        explanations.append("OCR text exists but no external caption/claim was provided; semantic contradiction cannot be fully evaluated.")
    elif cap:
        flags.append("caption_present_heavy_model_disabled")
        score = 0.5
        confidence = 0.18
        explanations.append("Caption exists, but heavy image-text semantic model is disabled; returning neutral low-confidence semantic token.")
    else:
        return _context_result("no_caption_or_ocr_context", time.time() - start)

    sub_scores = {
        "cic": None,
        "zss": None,
        "mpr": None,
        "ccad": None,
        "ccn": round(score, 4) if cap and ocr else None,
    }
    evidence = {
        "clip_similarity": None,
        "semantic_similarity": overlap,
        "sbert_match": None,
        "synthetic_signature_score": None,
        "context_flags": flags,
        "sub_scores": sub_scores,
        "ccad_mahalanobis": None,
        "ocr_text": ocr or None,
        "caption_text_present": bool(cap),
        "caption_ocr_token_overlap": round(overlap, 4) if overlap is not None else None,
        "ocr_contradiction": number_conflict or (overlap is not None and overlap < 0.10 and bool(cap and ocr)),
        "kb_match": False,
        "nli": None,
        "provenance": {"matched": False, "reason": "heavy_retrieval_disabled"},
        "explanations": explanations,
        "fusion_weights_used": {"lightweight_semantic": 1.0},
        "heavy_model_loaded": False,
        "fallback_reason": reason,
        "processing_time": round(time.time() - start, 3),
    }
    candidate = {
        "agent_id": AGENT_ID,
        "score": score,
        "verdict": "UNCERTAIN",
        "confidence": confidence,
        "uncertainty": 1.0 - confidence,
        "applicable": True,
        "usable_for_fusion": True,
        "status": "completed",
        "model_backend": "fallback",
        "evidence": evidence,
        "artifacts": {},
        "timeline": [],
        "warnings": ["agent5_lightweight_semantic_fallback_used"],
        "processing_time": time.time() - start,
        "error": None,
    }
    return schemas.normalize(AGENT_ID, candidate)


def _map_heavy_result(raw: Dict[str, Any], caption: str, ocr_text: str, start: float) -> Dict[str, Any]:
    evidence = raw.get("evidence", {}) or {}
    score = _clamp01(raw.get("score"), 0.5)
    confidence = raw.get("confidence")
    uncertainty = raw.get("uncertainty")
    if confidence is None:
        confidence = max(score, 1.0 - score)
    if uncertainty is None:
        uncertainty = 1.0 - abs(score - 0.5) * 2.0
    warnings = []
    if not caption and not (ocr_text or evidence.get("ocr_text")):
        warnings.append("no_caption_or_ocr_context (semantic confidence reduced)")
        confidence = float(confidence) * 0.7
        uncertainty = min(float(uncertainty) + 0.15, 1.0)
    if evidence.get("ocr_failed"):
        # OCR raised an exception (e.g. Bangla-OCR crash) rather than legitimately
        # finding no embedded text. Flag increased uncertainty so this is not
        # silently treated as "verified no text" downstream.
        warnings.append("ocr_failed (on-image text could not be verified; semantic confidence reduced)")
        confidence = float(confidence) * 0.7
        uncertainty = min(float(uncertainty) + 0.15, 1.0)
    evidence.setdefault("heavy_model_loaded", True)
    candidate = {
        "agent_id": AGENT_ID,
        "score": score,
        "verdict": raw.get("verdict"),
        "confidence": confidence,
        "uncertainty": uncertainty,
        "applicable": bool(raw.get("applicable", True)),
        "model_backend": "real" if not raw.get("error") else "unavailable",
        "status": "completed" if not raw.get("error") else "failed",
        "evidence": evidence,
        "artifacts": {},
        "warnings": warnings,
        "processing_time": raw.get("processing_time", time.time() - start),
        "error": raw.get("error"),
    }
    return schemas.normalize(AGENT_ID, candidate)


def _run_heavy_agent(file_path: str, media_type: str, caption: str, ocr_text: str) -> Dict[str, Any]:
    with temp_syspath(_DIR), pushd(_DIR):
        import agent5_adapter as a5  # type: ignore
        if media_type == "video":
            return a5.analyze_video_file(str(Path(file_path).resolve()), caption=caption or None, ocr_text=ocr_text or "")
        return a5.analyze_image_file(str(Path(file_path).resolve()), caption=caption or None, ocr_text=ocr_text or None)


def run(file_path: str, media_type: str, output_dir: str, scan_id: str,
        caption: str = "", ocr_text: str = "", demo_mode: bool = False,
        **_: Any) -> Dict[str, Any]:
    start = time.time()
    caption = _clean_text(caption)
    ocr_text = _clean_text(ocr_text)

    # Normal product path: no user claim/caption/OCR means no semantic context to verify.
    # Do not load 6GB+ models for this case.
    if not caption and not ocr_text and not _RUN_WITHOUT_CONTEXT:
        return _context_result("no_caption_or_ocr_context", time.time() - start)

    if _HEAVY_ENABLED:
        try:
            raw = _run_heavy_agent(file_path, media_type, caption, ocr_text)
            if isinstance(raw, dict):
                return _map_heavy_result(raw, caption, ocr_text, start)
        except Exception as exc:
            # Fall through to deterministic fallback; never poison the whole scan.
            return _lightweight_semantic_result(
                caption, ocr_text, media_type, start,
                reason=f"heavy_agent5_failed:{type(exc).__name__}",
            )

    return _lightweight_semantic_result(caption, ocr_text, media_type, start)
