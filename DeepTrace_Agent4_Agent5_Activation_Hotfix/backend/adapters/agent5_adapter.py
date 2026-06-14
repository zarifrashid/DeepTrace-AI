"""
Agent 5 adapter — Semantic Context Inspector (Zarif).

Agent 5 ships its own adapter (`agent5_adapter.py`) but it loads its knowledge
base from a CWD-relative path and imports CLIP/SigLIP/SBERT/EasyOCR lazily.
We fix path resolution by running it from the agent's own directory, pass
caption/OCR through, and re-normalize.

Reliability patch:
If heavy semantic models are unavailable, the adapter now returns a completed,
low-confidence FALLBACK semantic token instead of silently becoming
NOT_APPLICABLE. This keeps the fifth forensic token visible to Cross-Attention.
The fallback is conservative: it does not claim fake/real from missing models;
it only uses caption/OCR text if supplied and otherwise emits a neutral score.
"""
from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any, Dict, Iterable, Set

from deeptrace_core import schemas
from .base import AGENT_DIRS, temp_syspath, pushd

AGENT_ID = "agent_5"
_DIR = AGENT_DIRS[AGENT_ID]


def _tokens(text: str) -> Set[str]:
    words = re.findall(r"[\w\u0980-\u09FF]+", (text or "").lower(), flags=re.UNICODE)
    stop = {
        "the", "a", "an", "and", "or", "of", "to", "in", "on", "at", "with", "for", "from",
        "this", "that", "is", "are", "was", "were", "এক", "এই", "ও", "এবং", "এর", "তে", "কে",
    }
    return {w for w in words if len(w) > 1 and w not in stop}


def _jaccard(a: Iterable[str], b: Iterable[str]) -> float:
    aa, bb = set(a), set(b)
    if not aa or not bb:
        return 0.0
    return len(aa & bb) / max(1, len(aa | bb))


def _raw_indicates_model_unavailable(raw: Dict[str, Any]) -> bool:
    ev = raw.get("evidence", {}) if isinstance(raw, dict) else {}
    flags = ev.get("context_flags", []) if isinstance(ev, dict) else []
    explanations = ev.get("explanations", []) if isinstance(ev, dict) else []
    text = " ".join(str(x) for x in list(flags or []) + list(explanations or []))
    text += " " + str(raw.get("error") or "")
    return any(
        key in text
        for key in (
            "ModuleNotFoundError",
            "No module named",
            "image_embed_error",
            "transformers",
            "open_clip",
            "sentence_transformers",
            "easyocr",
            "torch",
        )
    )


def _limited_semantic_fallback(
    start: float,
    media_type: str,
    caption: str = "",
    ocr_text: str = "",
    reason: str = "semantic_models_unavailable",
    raw: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """
    Conservative fallback token for Agent 5.

    It keeps Agent 5 in the fusion token set but avoids pretending that CLIP,
    SigLIP, SBERT, OCR, or KB retrieval succeeded. If no caption/OCR context is
    available, it is intentionally neutral and very uncertain.
    """
    caption = caption or ""
    ocr_text = ocr_text or ""
    cap_tokens = _tokens(caption)
    ocr_tokens = _tokens(ocr_text)
    overlap = _jaccard(cap_tokens, ocr_tokens) if caption and ocr_text else None

    score = 0.5
    confidence = 0.12
    uncertainty = 0.90
    context_flags = ["semantic_limited_fallback", reason]
    explanations = [
        "Agent 5 was executed, but heavy semantic embedding/OCR models were unavailable.",
        "The fallback is neutral and low-confidence so it does not falsely dominate the final verdict.",
    ]

    if caption or ocr_text:
        confidence = 0.25
        uncertainty = 0.75
        context_flags.append("text_context_present")
        explanations.append("Caption/OCR text was present, but multimodal embedding checks could not run.")

    if caption and ocr_text:
        # Text-vs-text fallback only. This is weaker than visual semantic matching.
        if overlap is not None and overlap < 0.08 and len(cap_tokens) >= 3 and len(ocr_tokens) >= 3:
            score = 0.56
            confidence = 0.35
            uncertainty = 0.68
            context_flags.append("caption_ocr_low_overlap_warning")
            explanations.append("Caption text and OCR text had low lexical overlap; treated as a weak context warning only.")
        elif overlap is not None and overlap > 0.25:
            score = 0.44
            confidence = 0.32
            uncertainty = 0.70
            context_flags.append("caption_ocr_overlap_supports_context")
            explanations.append("Caption text and OCR text shared some lexical overlap; weakly supports context consistency.")

    native_evidence = (raw or {}).get("evidence", {}) if isinstance(raw, dict) else {}
    native_flags = native_evidence.get("context_flags", []) if isinstance(native_evidence, dict) else []
    native_explanations = native_evidence.get("explanations", []) if isinstance(native_evidence, dict) else []

    evidence = {
        "clip_similarity": None,
        "semantic_similarity": None,
        "sbert_match": None,
        "synthetic_signature_score": None,
        "caption_mismatch": False,
        "ocr_contradiction": False,
        "kb_match": False,
        "context_flags": context_flags + [str(x) for x in (native_flags or [])],
        "sub_scores": {
            "cic": None,
            "zss": None,
            "mpr": None,
            "ccad": None,
            "ccn": None,
            "text_overlap_fallback": round(overlap, 4) if overlap is not None else None,
        },
        "ocr_text": ocr_text or None,
        "caption_present": bool(caption),
        "ocr_text_present": bool(ocr_text),
        "explanations": explanations + [str(x) for x in (native_explanations or [])],
        "fallback_reason": reason,
        "method": "agent5_limited_text_context_fallback_no_claim",
        "processing_time": round(time.time() - start, 3),
    }

    warnings = [
        f"agent5_limited_fallback: {reason}",
        "real Agent 5 semantic embedding evidence unavailable; neutral/low-confidence fallback token used",
    ]
    if not caption and not ocr_text:
        warnings.append("no_caption_or_ocr_context (semantic evidence neutral)")

    candidate = {
        "agent_id": AGENT_ID,
        "score": score,
        "verdict": "UNCERTAIN",
        "confidence": confidence,
        "uncertainty": uncertainty,
        "applicable": True,
        "usable_for_fusion": True,
        "model_backend": "fallback",
        "status": "completed",
        "evidence": evidence,
        "artifacts": {},
        "warnings": warnings,
        "processing_time": time.time() - start,
        "error": None,
    }
    return schemas.normalize(AGENT_ID, candidate)


def run(file_path: str, media_type: str, output_dir: str, scan_id: str,
        caption: str = "", ocr_text: str = "", demo_mode: bool = False,
        **_: Any) -> Dict[str, Any]:
    start = time.time()
    caption_arg = caption or None
    try:
        # pushd so agent5_adapter's relative "models/knowledge_base.json" resolves.
        with temp_syspath(_DIR), pushd(_DIR):
            import agent5_adapter as a5  # type: ignore
            if media_type == "video":
                raw = a5.analyze_video_file(str(Path(file_path).resolve()),
                                            caption=caption_arg, ocr_text=ocr_text or "")
            else:
                raw = a5.analyze_image_file(str(Path(file_path).resolve()),
                                            caption=caption_arg, ocr_text=ocr_text)
    except Exception as exc:
        # Missing heavy semantic deps should not remove the modality from fusion.
        return _limited_semantic_fallback(
            start,
            media_type,
            caption=caption or "",
            ocr_text=ocr_text or "",
            reason=f"agent5_import_or_run_error:{type(exc).__name__}",
            raw={"error": str(exc)},
        )

    if not isinstance(raw, dict):
        return _limited_semantic_fallback(
            start,
            media_type,
            caption=caption or "",
            ocr_text=ocr_text or "",
            reason="agent5_returned_non_dict",
            raw={},
        )

    # Native Agent 5 may return applicable=False when the first image embedding
    # dependency is missing. Convert that runtime failure into a neutral fallback
    # token; keep true logical inapplicability only when there is no media frame.
    if not bool(raw.get("applicable", True)) and _raw_indicates_model_unavailable(raw):
        return _limited_semantic_fallback(
            start,
            media_type,
            caption=caption or "",
            ocr_text=ocr_text or "",
            reason="semantic_model_dependency_unavailable",
            raw=raw,
        )

    evidence = raw.get("evidence", {}) or {}
    score = raw.get("score", 0.0)
    confidence = raw.get("confidence")
    uncertainty = raw.get("uncertainty")
    if confidence is None:
        confidence = max(float(score), 1.0 - float(score))
    if uncertainty is None:
        uncertainty = 1.0 - abs(float(score) - 0.5) * 2.0

    warnings = []
    if not caption and not (ocr_text or evidence.get("ocr_text")):
        warnings.append("no_caption_or_ocr_context (semantic confidence reduced)")
        confidence = float(confidence) * 0.7
        uncertainty = min(float(uncertainty) + 0.15, 1.0)

    model_backend = "real" if not raw.get("error") else "unavailable"

    candidate = {
        "agent_id": AGENT_ID,
        "score": score,
        "verdict": raw.get("verdict"),
        "confidence": confidence,
        "uncertainty": uncertainty,
        "applicable": bool(raw.get("applicable", True)),
        "model_backend": model_backend,
        "status": "completed" if not raw.get("error") else "failed",
        "evidence": evidence,
        "artifacts": {},
        "warnings": warnings,
        "processing_time": raw.get("processing_time", time.time() - start),
        "error": raw.get("error"),
    }
    return schemas.normalize(AGENT_ID, candidate)
