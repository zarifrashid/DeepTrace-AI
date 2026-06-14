import json
import logging
import cv2
from pathlib import Path
from PIL import Image

from agent5_semantic_inspector import (
    Agent5Config,
    SemanticContextInspector,
    KBEntry,
)

logger = logging.getLogger("deeptrace.agent5")

_AGENT = None


def _load_kb(kb_path="models/knowledge_base.json"):
    path = Path(kb_path)
    if not path.exists():
        raise FileNotFoundError(f"Knowledge base not found: {kb_path}")

    with open(path, "r", encoding="utf-8") as f:
        return [KBEntry(**r) for r in json.load(f)]


def get_agent(enable_ocr=True):
    """
    Load Agent 5 once and reuse it.
    This avoids slow model reloads for every scan.
    """
    global _AGENT

    if _AGENT is None:
        try:
            kb = _load_kb()
        except FileNotFoundError as e:
            # Don't let a missing KB file propagate to a generic outer handler,
            # which would lose this specific detail. Fall back to an empty
            # knowledge base (MPR sub-detector will simply be skipped) and log
            # exactly which path was missing.
            logger.warning(
                "Agent5: knowledge base file missing at %s; continuing with an "
                "empty knowledge base (MPR provenance retrieval will be skipped). (%s)",
                "models/knowledge_base.json", e,
            )
            kb = []

        cfg = Agent5Config(
            enable_ocr=enable_ocr,
            ocr_languages=("bn", "en"),
        )

        _AGENT = SemanticContextInspector(cfg, knowledge_base=kb)

    return _AGENT


def extract_video_frames(video_path, max_frames=8):
    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total_frames <= 0:
        total_frames = max_frames

    frame_indices = [
        int(i * total_frames / max_frames)
        for i in range(max_frames)
    ]

    frames = []

    for idx in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()

        if not ok:
            continue

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(frame_rgb).convert("RGB")
        frames.append(pil_img)

    cap.release()

    if not frames:
        raise RuntimeError("No frames could be extracted from video.")

    return frames


def score_to_verdict(score):
    if score >= 0.70:
        return "SUSPICIOUS"
    if score >= 0.40:
        return "UNCERTAIN"
    return "LOW_RISK"


def analyze_image_file(image_path, caption=None, ocr_text=None):
    agent = get_agent(enable_ocr=True)

    image = Image.open(image_path).convert("RGB")

    result = agent.analyze(
        image=image,
        caption=caption,
        ocr_text=ocr_text,
    )

    return normalize_output(result, media_type="image")


def analyze_video_file(video_path, caption=None, ocr_text=""):
    agent = get_agent(enable_ocr=True)

    frames = extract_video_frames(video_path, max_frames=8)

    result = agent.analyze(
        frames=frames,
        caption=caption,
        ocr_text=ocr_text,
    )

    normalized = normalize_output(result, media_type="video")
    normalized["frames_analyzed"] = len(frames)

    return normalized


def normalize_output(result, media_type):
    score = float(result.get("score", 0.0))
    evidence = result.get("evidence", {})

    return {
        "agent_name": "semantic_context",
        "version": "1.0.0",
        "media_type": media_type,
        "score": score,
        "verdict": score_to_verdict(score),
        "confidence": round(max(score, 1.0 - score), 4),
        "uncertainty": round(1.0 - abs(score - 0.5) * 2.0, 4),
        "applicable": result.get("applicable", False),
        "evidence": evidence,
    }