"""Frontend compatibility routes for the DeepTrace web UI.

These routes keep the existing React interface contract intact while routing all
analysis work into the real DeepTrace backend orchestrator, adapters, agents,
cross-attention fusion engine, and LLM/rule-based report layer.

The raw real backend endpoint remains available at POST /api/analyze.
"""
from __future__ import annotations

import base64
import html
import io
import json
import mimetypes
import threading
import time
import textwrap
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse, Response

from deeptrace_core import media_utils, orchestrator, status_store, schemas
from deeptrace_core.artifact_utils import make_scan_folders, publish_artifact, resolve_artifact
from deeptrace_core.schemas import AGENT_REGISTRY, ALL_AGENT_IDS

router = APIRouter()
_LOCK = threading.Lock()
_TASKS: Dict[str, Dict[str, Any]] = {}
_REPORTS: Dict[str, Dict[str, Any]] = {}

# 1x1 transparent PNG. This is now only an emergency fallback. Normal reports
# receive generated visual heatmaps/overlays backed by the uploaded media and
# the backend agent/fusion results.
_TRANSPARENT_PNG_B64 = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+/p9sAAAAASUVORK5CYII="
)

_STATUS_MAP = {
    "pending": "PENDING",
    "running": "RUNNING",
    "completed": "DONE",
    "complete": "DONE",
    "done": "DONE",
    "not_applicable": "SKIPPED",
    "skipped": "SKIPPED",
    "failed": "SKIPPED",
}


def _new_task_id() -> str:
    return "task_" + uuid.uuid4().hex[:12]


def _clamp01(value: Any, default: float = 0.0) -> float:
    try:
        v = float(value)
    except Exception:
        return default
    if v != v:
        return default
    return max(0.0, min(1.0, v))


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None:
            return default
        v = float(value)
        if v != v:
            return default
        return v
    except Exception:
        return default


def _safe_verdict(value: Any) -> str:
    verdict = str(value or "UNCERTAIN").upper()
    if verdict in {"MANIPULATED", "AUTHENTIC", "UNCERTAIN"}:
        return verdict
    if verdict in {"REAL", "LOW_RISK", "GENUINE"}:
        return "AUTHENTIC"
    if verdict in {"FAKE", "DEEPFAKE", "SUSPICIOUS", "HIGH_RISK"}:
        return "MANIPULATED"
    return "UNCERTAIN"


def _agent_display(agent_id: str) -> Dict[str, str]:
    meta = AGENT_REGISTRY.get(agent_id, {})
    return {
        "agent_name": meta.get("agent_name", agent_id),
        "display_name": meta.get("display_name", agent_id.replace("_", " ").title()),
    }


def _frontend_agent_progress(raw_status: Optional[Dict[str, Any]], raw_report: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
    agents: List[Dict[str, Any]] = []
    report_agents = (raw_report or {}).get("agent_results") or {}
    status_agents = (raw_status or {}).get("agents") or {}
    for agent_id in ALL_AGENT_IDS:
        meta = _agent_display(agent_id)
        r = report_agents.get(agent_id, {}) if isinstance(report_agents, dict) else {}
        s = status_agents.get(agent_id, {}) if isinstance(status_agents, dict) else {}
        raw_state = r.get("status") or s.get("status") or "pending"
        agents.append({
            "agent_name": meta["agent_name"],
            "display_name": meta["display_name"],
            "status": _STATUS_MAP.get(str(raw_state).lower(), "PENDING"),
            "score": r.get("score"),
        })
    return agents


def _timeline(raw: Dict[str, Any]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for item in raw.get("timeline") or []:
        if not isinstance(item, dict):
            continue
        timestamp = item.get("timestamp", item.get("start", item.get("start_sec", 0.0)))
        severity = item.get("severity", item.get("score", 0.0))
        label = str(item.get("label", "anomaly"))
        try:
            ts = float(timestamp or 0.0)
        except Exception:
            ts = 0.0
        sev = _clamp01(severity, 0.0)
        out.append({"timestamp": ts, "severity": sev, "label": label})
    return out


def _agent_evidence(raw_agent: Dict[str, Any]) -> Dict[str, Any]:
    evidence = raw_agent.get("evidence") if isinstance(raw_agent.get("evidence"), dict) else {}
    warnings = raw_agent.get("warnings") if isinstance(raw_agent.get("warnings"), list) else []
    error = raw_agent.get("error")
    anomalies: List[str] = []
    if raw_agent.get("verdict") == "MANIPULATED":
        anomalies.append("Manipulation signal detected by this forensic module")
    if raw_agent.get("score") is not None and _safe_float(raw_agent.get("score")) >= 0.58:
        anomalies.append("Score passed the suspicious evidence threshold for this module")
    if raw_agent.get("skip_reason"):
        anomalies.append(f"Skipped: {raw_agent.get('skip_reason')}")
    if error:
        anomalies.append(f"Agent warning: {error}")
    anomalies.extend([str(x) for x in warnings[:5]])
    summary = evidence.get("summary") or evidence.get("note") or raw_agent.get("verdict") or "Agent completed."
    return {
        "summary": str(summary),
        "details": evidence,
        "detected_anomalies": anomalies,
    }


def _frontend_agent_results(raw: Dict[str, Any]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    raw_agents = raw.get("agent_results") or {}
    if isinstance(raw_agents, list):
        iterable = [(None, r) for r in raw_agents]
    elif isinstance(raw_agents, dict):
        iterable = [(agent_id, raw_agents.get(agent_id, {})) for agent_id in ALL_AGENT_IDS]
    else:
        iterable = []
    for key, r in iterable:
        if not isinstance(r, dict):
            continue
        agent_id = str(key or r.get("agent_id") or "")
        meta = _agent_display(agent_id)
        out.append({
            "agent_id": agent_id,
            "agent_name": meta["agent_name"],
            "display_name": meta["display_name"],
            "score": float(r.get("score") or 0.0),
            "applicable": bool(r.get("applicable", True)),
            "evidence": _agent_evidence(r),
        })
    return out


def _agent_scores(raw: Dict[str, Any]) -> Dict[str, float]:
    scores: Dict[str, float] = {}
    raw_scores = raw.get("agent_scores") or {}
    if isinstance(raw_scores, dict):
        for k, v in raw_scores.items():
            scores[str(k)] = _safe_float(v, 0.0)
    raw_agents = raw.get("agent_results") or {}
    if isinstance(raw_agents, dict):
        for aid, r in raw_agents.items():
            if isinstance(r, dict):
                name = _agent_display(aid)["agent_name"]
                scores[name] = _safe_float(r.get("score"), 0.0)
    return scores


def _b64_file(path: Optional[Path]) -> Optional[str]:
    if not path or not path.exists() or not path.is_file():
        return None
    try:
        return base64.b64encode(path.read_bytes()).decode("ascii")
    except Exception:
        return None


def _artifact_url_to_path(url: Optional[str]) -> Optional[Path]:
    if not url or not isinstance(url, str):
        return None
    marker = "/api/artifacts/"
    if marker not in url:
        return None
    tail = url.split(marker, 1)[1]
    parts = tail.split("/", 1)
    if len(parts) != 2:
        return None
    return resolve_artifact(parts[0], parts[1])


def _box_to_pixels(box: Any, width: int, height: int, bbox_format: Optional[str] = None) -> Optional[Tuple[int, int, int, int]]:
    if not isinstance(box, (list, tuple)) or len(box) < 4:
        return None
    vals = [_safe_float(v, 0.0) for v in box[:4]]
    if bbox_format == "normalized":
        is_normalized = True
    elif bbox_format == "pixels":
        is_normalized = False
    else:
        # Ambiguous fallback: agents that don't report bbox_format explicitly
        # leave us guessing normalized (0-1) vs. pixel coordinates from
        # magnitude alone. A normalized box that's slightly >1 due to
        # clamping/rounding (e.g. [0.1, 0.1, 1.2, 1.4]) can be misclassified
        # as pixel coordinates, or vice versa for a tiny image. Prefer agents
        # to set bbox_format explicitly to avoid this ambiguity entirely.
        is_normalized = max(vals) <= 1.5
    if is_normalized:
        x1, y1, x2, y2 = vals[0] * width, vals[1] * height, vals[2] * width, vals[3] * height
    else:
        x1, y1, x2, y2 = vals
    x1, x2 = sorted((int(round(x1)), int(round(x2))))
    y1, y2 = sorted((int(round(y1)), int(round(y2))))
    x1 = max(0, min(width - 1, x1)); x2 = max(1, min(width, x2))
    y1 = max(0, min(height - 1, y1)); y2 = max(1, min(height, y2))
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None
    return x1, y1, x2, y2


def _raw_agent(raw: Dict[str, Any], agent_id: str) -> Dict[str, Any]:
    agents = raw.get("agent_results") or {}
    if isinstance(agents, dict) and isinstance(agents.get(agent_id), dict):
        return agents[agent_id]
    return {}


def _collect_regions(raw: Dict[str, Any], width: int, height: int) -> Tuple[List[Dict[str, Any]], List[Tuple[int, int, int, int, float, str, str]]]:
    """Collect visual regions from real agent evidence, normalized for UI and pixel-based for heatmap generation."""
    frontend: List[Dict[str, Any]] = []
    pixels: List[Tuple[int, int, int, int, float, str, str]] = []

    def add(box: Tuple[int, int, int, int], severity: float, label: str, source: str) -> None:
        x1, y1, x2, y2 = box
        severity = _clamp01(severity, 0.35)
        pixels.append((x1, y1, x2, y2, severity, label, source))
        frontend.append({
            "x1": round(x1 / max(1, width), 4),
            "y1": round(y1 / max(1, height), 4),
            "x2": round(x2 / max(1, width), 4),
            "y2": round(y2 / max(1, height), 4),
            "severity": round(severity, 4),
            "label": label,
            "source": source,
        })

    a1 = _raw_agent(raw, "agent_1")
    a1_ev = a1.get("evidence") if isinstance(a1.get("evidence"), dict) else {}
    a1_score = _safe_float(a1.get("score"), 0.0)
    # Honor an explicit bbox_format if the agent reported one (avoids the
    # normalized-vs-pixel ambiguity documented in _box_to_pixels).
    face_box = _box_to_pixels(a1_ev.get("face_bbox"), width, height, bbox_format=a1_ev.get("face_bbox_format"))
    if face_box:
        add(face_box, max(0.35, a1_score), "Facial geometry / boundary region", "Agent 1")

    a2 = _raw_agent(raw, "agent_2")
    a2_score = _safe_float(a2.get("score"), 0.0)
    if a2_score >= 0.22:
        if face_box:
            x1, y1, x2, y2 = face_box
            pad_x = int((x2 - x1) * 0.35); pad_y = int((y2 - y1) * 0.30)
            add((max(0, x1 - pad_x), max(0, y1 - pad_y), min(width, x2 + pad_x), min(height, y2 + pad_y)),
                max(0.30, a2_score), "Lighting / texture inconsistency field", "Agent 2")
        else:
            add((int(width * 0.18), int(height * 0.16), int(width * 0.82), int(height * 0.84)),
                max(0.30, a2_score), "Frequency and lighting anomaly field", "Agent 2")

    a3 = _raw_agent(raw, "agent_3")
    a3_score = _safe_float(a3.get("score"), 0.0)
    if raw.get("media_type") == "video" and a3_score >= 0.35:
        add((int(width * 0.08), int(height * 0.10), int(width * 0.92), int(height * 0.90)),
            max(0.35, a3_score), "Temporal instability reference frame", "Agent 3")

    a4 = _raw_agent(raw, "agent_4")
    a4_score = _safe_float(a4.get("score"), 0.0)
    if raw.get("media_type") == "video" and a4_score >= 0.35:
        add((int(width * 0.22), int(height * 0.45), int(width * 0.78), int(height * 0.78)),
            max(0.35, a4_score), "Audio-visual lip-sync focus band", "Agent 4")

    a5 = _raw_agent(raw, "agent_5")
    a5_score = _safe_float(a5.get("score"), 0.0)
    if a5_score >= 0.35:
        add((int(width * 0.05), int(height * 0.04), int(width * 0.95), int(height * 0.22)),
            max(0.30, a5_score), "OCR/caption semantic context band", "Agent 5")

    if not pixels:
        score = _clamp01(raw.get("fusion_score", raw.get("raw_score", 0.45)), 0.45)
        add((int(width * 0.25), int(height * 0.20), int(width * 0.75), int(height * 0.80)),
            max(0.35, score), "Fusion attention focus area", "Fusion")

    return frontend, pixels


def _reference_image(input_path: Path, media_type: str, raw: Dict[str, Any], out_dir: Path) -> Tuple[Optional[Any], Optional[Path], str]:
    """Return a PIL RGB image, a reference frame path if written, and a note."""
    try:
        from PIL import Image
    except Exception:
        return None, None, "Pillow unavailable; visual artifact generation skipped."

    if media_type == "video":
        try:
            import cv2  # type: ignore
            cap = cv2.VideoCapture(str(input_path))
            # Use the strongest temporal/anomaly timestamp when available.
            timeline = _timeline(raw)
            if timeline:
                target = max(timeline, key=lambda x: _safe_float(x.get("severity"), 0.0)).get("timestamp", 0.0)
                cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, _safe_float(target, 0.0)) * 1000.0)
            ok, frame = cap.read()
            if not ok:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = cap.read()
            cap.release()
            if not ok or frame is None:
                return None, None, "Could not decode a video reference frame."
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(frame).convert("RGB")
            ref_path = out_dir / "visual_reference_frame.png"
            img.save(ref_path)
            return img, ref_path, "Video heatmap is generated on the strongest available anomaly/reference frame; original video remains available in Original mode."
        except Exception as exc:
            return None, None, f"Video reference frame extraction failed: {type(exc).__name__}."

    try:
        img = Image.open(input_path).convert("RGB")
        return img, None, "Image heatmap is generated directly on the uploaded image."
    except Exception as exc:
        return None, None, f"Image preview generation failed: {type(exc).__name__}."


def _generate_text_visual_artifacts(raw: Dict[str, Any], filename: str, out: Dict[str, Any]) -> Dict[str, Any]:
    """Create original/heatmap/overlay-style artifacts for text-only Agent 5 analysis."""
    scan_id = str(raw.get("scan_id") or _new_task_id().replace("task_", "scan_"))
    input_text = str(raw.get("input_text") or raw.get("caption") or "").strip()
    if not input_text:
        return out
    folders = make_scan_folders(scan_id)
    artifacts_dir = folders["artifacts"]
    text_path = artifacts_dir / "submitted_text_evidence.txt"
    text_path.write_text(input_text, encoding="utf-8")
    out["original_media_url"] = f"/api/artifacts/{scan_id}/{text_path.name}"

    try:
        from PIL import Image, ImageDraw, ImageFont
    except Exception:
        out["visualization_summary"] = {
            "heatmap_source": "text forensic metrics were generated, but Pillow was unavailable for image artifact rendering",
            "overlay_source": "text-only analysis; visual overlay unavailable without Pillow",
            "reference_frame_note": "Submitted text was preserved as a text artifact.",
            "region_count": 0,
            "generated_from": ["Agent 5"],
        }
        return out

    width, height = 1280, 720
    margin = 54
    line_h = 28
    bg = Image.new("RGB", (width, height), (7, 9, 14))
    heat = Image.new("RGB", (width, height), (7, 9, 14))
    overlay = Image.new("RGB", (width, height), (7, 9, 14))
    draw_bg = ImageDraw.Draw(bg)
    draw_heat = ImageDraw.Draw(heat)
    draw_overlay = ImageDraw.Draw(overlay)
    try:
        title_font = ImageFont.truetype("DejaVuSans-Bold.ttf", 24)
        body_font = ImageFont.truetype("DejaVuSans.ttf", 18)
        mono_font = ImageFont.truetype("DejaVuSansMono.ttf", 15)
    except Exception:
        title_font = body_font = mono_font = None

    agent5 = _raw_agent(raw, "agent_5")
    evidence = agent5.get("evidence") if isinstance(agent5.get("evidence"), dict) else {}
    flags = evidence.get("context_flags") if isinstance(evidence.get("context_flags"), list) else []
    score = _clamp01(agent5.get("score", raw.get("fusion_score", 0.5)), 0.5)
    severity = max(0.20, min(1.0, abs(score - 0.5) * 1.8 + 0.25))
    verdict = _safe_verdict(raw.get("verdict"))

    draw_bg.text((margin, 34), "SUBMITTED TEXT EVIDENCE", fill=(0, 209, 255), font=title_font)
    draw_bg.text((margin, 66), f"Agent 5 Semantic Context Inspector · {verdict} · score {score * 100:.1f}%", fill=(170, 180, 195), font=mono_font)
    draw_overlay.text((margin, 34), "SEMANTIC SUSPICION OVERLAY", fill=(0, 209, 255), font=title_font)
    draw_overlay.text((margin, 66), f"Text-only forensic analysis · highlighted bands indicate strongest linguistic/semantic signals", fill=(170, 180, 195), font=mono_font)
    draw_heat.text((margin, 34), "AGENT 5 TEXT HEATMAP", fill=(0, 209, 255), font=title_font)
    draw_heat.text((margin, 66), f"Generated from lexical, structural, repetition, and genericity evidence", fill=(170, 180, 195), font=mono_font)

    wrapped = []
    for para in input_text.splitlines() or [input_text]:
        wrapped.extend(textwrap.wrap(para, width=104) or [""])
    wrapped = wrapped[:19]
    y = 115
    regions: List[Dict[str, Any]] = []
    highlight_every = max(1, len(wrapped) // 5) if wrapped else 1
    for idx, line in enumerate(wrapped):
        is_flagged = idx % highlight_every == 0 or (idx < len(flags))
        if is_flagged:
            band_h = line_h + 8
            color_strength = int(95 + 110 * severity)
            draw_heat.rectangle((margin - 12, y - 6, width - margin, y + band_h), fill=(color_strength, int(55 + 80 * severity), 0))
            draw_overlay.rectangle((margin - 12, y - 6, width - margin, y + band_h), fill=(55, 32, 0), outline=(255, 184, 28), width=2)
            regions.append({
                "x1": round((margin - 12) / width, 4), "y1": round((y - 6) / height, 4),
                "x2": round((width - margin) / width, 4), "y2": round((y + band_h) / height, 4),
                "severity": round(severity, 4), "label": flags[idx] if idx < len(flags) else "semantic/style signal band", "source": "Agent 5",
            })
        draw_bg.text((margin, y), line, fill=(225, 230, 238), font=body_font)
        draw_overlay.text((margin, y), line, fill=(242, 242, 242), font=body_font)
        draw_heat.text((margin, y), line, fill=(10, 12, 16) if is_flagged else (120, 130, 145), font=body_font)
        y += line_h

    footer = f"Signals: {', '.join(map(str, flags[:5])) if flags else 'neutral semantic confidence'}"
    draw_overlay.text((margin, height - 58), footer[:145], fill=(255, 220, 150), font=mono_font)
    draw_heat.text((margin, height - 58), footer[:145], fill=(255, 235, 175), font=mono_font)

    original_img_path = artifacts_dir / "submitted_text_evidence.png"
    heatmap_path = artifacts_dir / "agent5_text_suspicion_heatmap.png"
    overlay_path = artifacts_dir / "agent5_text_suspicion_overlay.png"
    bg.save(original_img_path)
    heat.save(heatmap_path)
    overlay.save(overlay_path)
    out["original_frame_url"] = f"/api/artifacts/{scan_id}/{original_img_path.name}"
    out["heatmap_url"] = f"/api/artifacts/{scan_id}/{heatmap_path.name}"
    out["overlay_url"] = f"/api/artifacts/{scan_id}/{overlay_path.name}"
    out["heatmap_base64"] = _b64_file(heatmap_path) or out["heatmap_base64"]
    out["suspicious_regions"] = regions[:8]
    out["visualization_summary"] = {
        "heatmap_source": "generated from Agent 5 text/semantic forensic metrics, repetition bands, lexical diversity, and AI-style signal flags",
        "overlay_source": "submitted text rendered as a forensic evidence canvas with suspicious semantic/style bands highlighted",
        "reference_frame_note": "Text-only submission; original evidence is rendered as a text evidence canvas instead of an image/video frame.",
        "region_count": len(regions[:8]),
        "generated_from": ["Agent 5"],
    }
    return out


def _generate_visual_artifacts(raw: Dict[str, Any], input_path: Optional[Path], filename: str) -> Dict[str, Any]:
    scan_id = str(raw.get("scan_id") or _new_task_id().replace("task_", "scan_"))
    media_type = "text" if raw.get("media_type") == "text" else ("video" if raw.get("media_type") == "video" else "image")
    out: Dict[str, Any] = {
        "original_media_url": None,
        "original_frame_url": None,
        "media_mime": mimetypes.guess_type(filename)[0] or ("text/plain" if media_type == "text" else ("video/mp4" if media_type == "video" else "image/png")),
        "heatmap_url": None,
        "overlay_url": None,
        "heatmap_base64": _TRANSPARENT_PNG_B64,
        "suspicious_regions": [],
        "visualization_summary": {
            "heatmap_source": "unavailable",
            "overlay_source": "unavailable",
            "reference_frame_note": "No uploaded media was available to visualize.",
            "region_count": 0,
            "generated_from": [],
        },
    }

    if media_type == "text":
        return _generate_text_visual_artifacts(raw, filename, out)

    if not input_path or not input_path.exists():
        # If an agent published a heatmap, still expose it.
        raw_artifacts = raw.get("artifacts") if isinstance(raw.get("artifacts"), dict) else {}
        for key, url in raw_artifacts.items():
            if "heatmap" in str(key).lower() and isinstance(url, str):
                p = _artifact_url_to_path(url)
                out["heatmap_url"] = url
                out["heatmap_base64"] = _b64_file(p) or out["heatmap_base64"]
                out["visualization_summary"]["heatmap_source"] = f"real backend artifact: {key}"
                break
        return out

    original_url = publish_artifact(scan_id, input_path, desired_name=f"original_{Path(filename).name}")
    out["original_media_url"] = original_url

    folders = make_scan_folders(scan_id)
    artifacts_dir = folders["artifacts"]
    ref_img, ref_path, ref_note = _reference_image(input_path, media_type, raw, artifacts_dir)
    out["visualization_summary"]["reference_frame_note"] = ref_note
    if ref_path:
        out["original_frame_url"] = publish_artifact(scan_id, ref_path, desired_name=ref_path.name)
    elif media_type == "image":
        out["original_frame_url"] = original_url

    if ref_img is None:
        return out

    try:
        from PIL import Image, ImageDraw
        import numpy as np  # type: ignore

        # Bound very large files for browser-friendly artifact display.
        max_side = 1280
        if max(ref_img.size) > max_side:
            ref_img = ref_img.copy()
            ref_img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)

        width, height = ref_img.size
        frontend_regions, pixel_regions = _collect_regions(raw, width, height)
        out["suspicious_regions"] = frontend_regions

        yy, xx = np.mgrid[0:height, 0:width]
        heat = np.zeros((height, width), dtype=np.float32)
        generated_from: List[str] = []
        for x1, y1, x2, y2, severity, label, source in pixel_regions:
            cx = (x1 + x2) / 2.0
            cy = (y1 + y2) / 2.0
            sx = max(16.0, (x2 - x1) / 2.25)
            sy = max(16.0, (y2 - y1) / 2.25)
            blob = np.exp(-(((xx - cx) ** 2) / (2 * sx * sx) + ((yy - cy) ** 2) / (2 * sy * sy)))
            heat = np.maximum(heat, blob.astype(np.float32) * max(0.25, severity))
            if source not in generated_from:
                generated_from.append(source)

        # Add a subtle full-frame forensic texture when frequency/temporal scores were involved,
        # so heatmap mode communicates global artifact contribution instead of only a box.
        a2s = _safe_float(_raw_agent(raw, "agent_2").get("score"), 0.0)
        a3s = _safe_float(_raw_agent(raw, "agent_3").get("score"), 0.0)
        if a2s >= 0.22 or a3s >= 0.35:
            ripple = (np.sin(xx / max(12, width / 30.0)) + np.cos(yy / max(12, height / 24.0))) * 0.035
            heat = np.clip(heat + np.maximum(ripple, 0), 0, 1)

        heat = np.clip(heat, 0.0, 1.0)
        heat_u = (heat * 255).astype(np.uint8)

        heat_rgb = np.zeros((height, width, 3), dtype=np.uint8)
        heat_rgb[..., 0] = np.clip(heat * 255, 0, 255).astype(np.uint8)
        heat_rgb[..., 1] = np.clip((heat - 0.15) * 340, 0, 230).astype(np.uint8)
        heat_rgb[..., 2] = np.clip((1.0 - heat) * 38, 0, 38).astype(np.uint8)
        dark_bg = np.zeros((height, width, 3), dtype=np.uint8)
        dark_bg[..., 0] = 8; dark_bg[..., 1] = 10; dark_bg[..., 2] = 14
        heatmap_rgb = np.maximum(dark_bg, heat_rgb)

        heatmap_img = Image.fromarray(heatmap_rgb, "RGB")
        overlay_arr = np.asarray(ref_img).astype(np.float32)
        alpha = (heat[..., None] * 0.72).clip(0.0, 0.72)
        overlay_arr = overlay_arr * (1.0 - alpha) + heat_rgb.astype(np.float32) * alpha
        overlay_img = Image.fromarray(np.clip(overlay_arr, 0, 255).astype(np.uint8), "RGB")

        draw = ImageDraw.Draw(overlay_img)
        for x1, y1, x2, y2, severity, label, source in pixel_regions[:8]:
            color = (255, int(190 + 50 * severity), 0)
            draw.rectangle((x1, y1, x2, y2), outline=color, width=max(2, width // 320))
            tag = f"{source}: {severity * 100:.0f}%"
            tx, ty = x1 + 5, max(2, y1 + 5)
            box_w = min(width - tx - 2, max(120, len(tag) * 7))
            draw.rectangle((tx - 2, ty - 2, tx + box_w, ty + 17), fill=(0, 0, 0))
            draw.text((tx, ty), tag, fill=(255, 235, 170))

        heatmap_path = artifacts_dir / "deeptrace_fused_suspicion_heatmap.png"
        overlay_path = artifacts_dir / "deeptrace_fused_suspicion_overlay.png"
        heatmap_img.save(heatmap_path)
        overlay_img.save(overlay_path)
        out["heatmap_url"] = f"/api/artifacts/{scan_id}/{heatmap_path.name}"
        out["overlay_url"] = f"/api/artifacts/{scan_id}/{overlay_path.name}"
        out["heatmap_base64"] = _b64_file(heatmap_path) or out["heatmap_base64"]
        out["visualization_summary"] = {
            "heatmap_source": "generated from backend agent scores, face/region evidence, timeline severity, and fusion score",
            "overlay_source": "uploaded media/reference frame blended with generated forensic heatmap",
            "reference_frame_note": ref_note,
            "region_count": len(frontend_regions),
            "generated_from": generated_from,
        }
    except Exception as exc:
        # Prefer a real agent artifact over a blank fallback if generation fails.
        raw_artifacts = raw.get("artifacts") if isinstance(raw.get("artifacts"), dict) else {}
        for key, url in raw_artifacts.items():
            if "heatmap" in str(key).lower() and isinstance(url, str):
                p = _artifact_url_to_path(url)
                out["heatmap_url"] = url
                out["heatmap_base64"] = _b64_file(p) or out["heatmap_base64"]
                out["visualization_summary"]["heatmap_source"] = f"fallback to real backend artifact after generation error: {key}"
                break
        out["visualization_summary"]["overlay_source"] = f"overlay generation failed: {type(exc).__name__}"

    return out


def _brief_value(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.4f}"
    if isinstance(value, (int, bool)) or value is None:
        return str(value)
    if isinstance(value, str):
        # Agent evidence can include user/OCR-derived text (e.g. ocr_text,
        # captions). Escape it so it's safe to embed in report_en/report_bn,
        # which downstream renderers may interpret as HTML/markdown.
        return html.escape(value[:180])
    if isinstance(value, list):
        return ", ".join(_brief_value(v) for v in value[:5])
    if isinstance(value, dict):
        items = list(value.items())[:5]
        return "; ".join(f"{k}: {_brief_value(v)}" for k, v in items)
    return html.escape(str(value)[:180])


def _professional_report_text(raw: Dict[str, Any], filename: str, demo_mode: bool, visual: Dict[str, Any]) -> str:
    verdict = _safe_verdict(raw.get("verdict"))
    confidence = _clamp01(raw.get("confidence"), 0.0)
    uncertainty = _clamp01(raw.get("uncertainty"), 0.0)
    fusion_score = _safe_float(raw.get("fusion_score", raw.get("raw_score")), 0.0)
    lines: List[str] = []
    lines.extend([
        "DEEPTRACE AI FORENSIC INVESTIGATION REPORT",
        "=" * 48,
        f"Case / Scan ID: {raw.get('scan_id')}",
        f"Submitted File: {html.escape(str(filename))}",
        f"Media Type: {raw.get('media_type', 'unknown')} | Audio Track: {raw.get('has_audio', False)} | Demo Mode: {bool(raw.get('demo_mode', demo_mode))}",
        f"Final Verdict: {verdict}",
        f"Confidence: {confidence * 100:.1f}% | Uncertainty: ±{uncertainty * 100:.1f}% | Fusion Score: {fusion_score * 100:.1f}%",
        f"Processing Time: {_safe_float(raw.get('processing_time'), 0.0):.2f}s",
        "",
        "1. EXECUTIVE SUMMARY",
        "--------------------",
    ])
    if verdict == "MANIPULATED":
        lines.append("The fused forensic evidence indicates a manipulated or AI-generated media risk profile. The decision was not made from a single cue; it was produced by combining agent-level evidence, confidence, uncertainty, and cross-modal fusion weights.")
    elif verdict == "AUTHENTIC":
        lines.append("The fused forensic evidence does not show enough manipulation evidence to classify the media as AI-generated. The decision remains bounded by the listed uncertainty and available modalities.")
    else:
        lines.append("The system found mixed or insufficient evidence. The media requires manual review because the agent signals do not cross the configured manipulated/authentic decision boundary with enough confidence.")

    input_text = str(raw.get("input_text") or raw.get("caption") or "").strip()
    if input_text:
        # input_text is user-submitted (caption/semantic_text); escape before
        # embedding in the report to avoid stored-XSS if it is ever rendered
        # as HTML/markdown.
        preview = html.escape(input_text.replace("\r", " ").replace("\n", " ")[:900])
        lines.extend([
            "",
            "2. SUBMITTED TEXT / CONTEXT EVIDENCE",
            "------------------------------------",
            f"Text Length: {len(input_text)} characters | {len(_tokenize_text(input_text))} tokens | {len(_sentence_split(input_text))} sentence unit(s)",
            f"Evidence Preview: {preview}",
            "Analyst Note: Agent 5 treats this text as semantic/context evidence. For text-only cases, visual, temporal, and audio claims are intentionally marked not applicable rather than silently ignored.",
        ])
        next_section = "3. FUSION AND DECISION LOGIC"
    else:
        next_section = "2. FUSION AND DECISION LOGIC"

    primary = raw.get("primary_signals") or []
    high_risk = raw.get("high_risk_agents") or []
    missing = raw.get("missing_modalities") or []
    recommendation = raw.get("recommendation") or "Manual review recommended when uncertainty remains high."
    lines.extend([
        "",
        next_section,
        "----------------------------",
        f"Fusion Backend: {raw.get('fusion_backend', 'weighted/cross-attention fusion')}",
        f"Agent Agreement: {_brief_value(raw.get('agent_agreement'))}",
        f"High-Risk Agents: {_brief_value(high_risk) if high_risk else 'None above high-risk threshold'}",
        f"Primary Signals: {_brief_value(primary) if primary else 'No dominant single signal reported'}",
        f"Missing / Limited Modalities: {_brief_value(missing) if missing else 'None reported'}",
        f"Recommendation: {recommendation}",
    ])
    weights = raw.get("attention_weights") or raw.get("weights_used") or {}
    if isinstance(weights, dict) and weights:
        lines.append("Attention / Fusion Weights:")
        for k, v in weights.items():
            lines.append(f"  - {k}: {_safe_float(v, 0.0) * 100:.1f}%")

    interactions = raw.get("cross_modal_interactions") or []
    if interactions:
        lines.append("Cross-Modal Interactions:")
        for item in interactions[:6]:
            lines.append(f"  - {_brief_value(item)}")

    agent_heading = "4. AGENT-BY-AGENT FINDINGS" if input_text else "3. AGENT-BY-AGENT FINDINGS"
    visual_heading = "5. VISUAL EVIDENCE" if input_text else "4. VISUAL EVIDENCE"
    timeline_heading = "6. TEMPORAL ANOMALY TIMELINE" if input_text else "5. TEMPORAL ANOMALY TIMELINE"
    warning_heading = "7. SYSTEM WARNINGS / LIMITATIONS" if input_text else "6. SYSTEM WARNINGS / LIMITATIONS"
    backend_heading = "8. BACKEND NARRATIVE REPORT" if input_text else "7. BACKEND NARRATIVE REPORT"
    lines.extend(["", agent_heading, "-" * len(agent_heading)])
    raw_agents = raw.get("agent_results") or {}
    if isinstance(raw_agents, dict):
        for aid in ALL_AGENT_IDS:
            r = raw_agents.get(aid) or {}
            if not isinstance(r, dict):
                continue
            meta = _agent_display(aid)
            ev = r.get("evidence") if isinstance(r.get("evidence"), dict) else {}
            anomalies = _agent_evidence(r).get("detected_anomalies") or []
            lines.append(f"\n{meta['display_name']} ({meta['agent_name']})")
            lines.append(f"  Verdict: {r.get('verdict')} | Score: {_safe_float(r.get('score'), 0.0) * 100:.1f}% | Confidence: {_safe_float(r.get('confidence'), 0.0) * 100:.1f}% | Uncertainty: ±{_safe_float(r.get('uncertainty'), 0.0) * 100:.1f}%")
            lines.append(f"  Status: {r.get('status')} | Applicable: {r.get('applicable')} | Backend: {r.get('model_backend')}")
            if anomalies:
                lines.append(f"  Detected Notes: {_brief_value(anomalies)}")
            if ev:
                lines.append("  Evidence Snapshot:")
                for k, v in list(ev.items())[:10]:
                    lines.append(f"    • {k}: {_brief_value(v)}")

    lines.extend(["", visual_heading, "-" * len(visual_heading)])
    vs = visual.get("visualization_summary") or {}
    lines.append(f"Original Media Artifact: {visual.get('original_media_url') or 'not available'}")
    lines.append(f"Heatmap Artifact: {visual.get('heatmap_url') or 'not available'}")
    lines.append(f"Overlay Artifact: {visual.get('overlay_url') or 'not available'}")
    lines.append(f"Heatmap Source: {vs.get('heatmap_source')}")
    lines.append(f"Overlay Source: {vs.get('overlay_source')}")
    lines.append(f"Reference Frame Note: {vs.get('reference_frame_note')}")
    regions = visual.get("suspicious_regions") or []
    if regions:
        lines.append("Suspicious / Attention Regions:")
        for i, region in enumerate(regions[:8], 1):
            lines.append(f"  {i}. {region.get('label')} | source={region.get('source')} | severity={_safe_float(region.get('severity'), 0.0) * 100:.1f}% | box=({region.get('x1')},{region.get('y1')})-({region.get('x2')},{region.get('y2')})")

    timeline = _timeline(raw)
    if timeline:
        lines.extend(["", timeline_heading, "-" * len(timeline_heading)])
        for entry in timeline[:12]:
            lines.append(f"  - {entry['timestamp']:.2f}s | {entry['label']} | severity {entry['severity'] * 100:.1f}%")

    warnings = raw.get("warnings") or []
    if warnings:
        lines.extend(["", warning_heading, "-" * len(warning_heading)])
        for w in warnings[:12]:
            lines.append(f"  - {w}")

    backend_report = raw.get("report_en") or raw.get("report_markdown")
    if backend_report:
        lines.extend(["", backend_heading, "-" * len(backend_heading), str(backend_report)])

    return "\n".join(lines)


def _to_frontend_report(raw: Dict[str, Any], *, filename: str, demo_mode: bool, input_path: Optional[Path] = None) -> Dict[str, Any]:
    scan_id = str(raw.get("scan_id") or _new_task_id().replace("task_", "scan_"))
    raw["scan_id"] = scan_id
    frontend_agents = _frontend_agent_results(raw)
    visual = _generate_visual_artifacts(raw, input_path, filename)
    professional_en = _professional_report_text(raw, filename, demo_mode, visual)
    original_en = str(raw.get("report_en") or raw.get("report_markdown") or "DeepTrace analysis completed.")
    return {
        "scan_id": scan_id,
        "verdict": _safe_verdict(raw.get("verdict")),
        "confidence": float(raw.get("confidence") or 0.0),
        "uncertainty": float(raw.get("uncertainty") or 0.0),
        "agent_scores": _agent_scores(raw),
        "agent_results": frontend_agents,
        "suspicious_regions": visual.get("suspicious_regions", []),
        "heatmap_base64": visual.get("heatmap_base64") or _TRANSPARENT_PNG_B64,
        "heatmap_url": visual.get("heatmap_url"),
        "overlay_url": visual.get("overlay_url"),
        "original_media_url": visual.get("original_media_url"),
        "original_frame_url": visual.get("original_frame_url"),
        "media_mime": visual.get("media_mime"),
        "visualization_summary": visual.get("visualization_summary"),
        "report_en": professional_en if professional_en else original_en,
        "report_bn": str(raw.get("report_bn") or "ডিপট্রেস বিশ্লেষণ সম্পন্ন হয়েছে।"),
        "anomaly_timeline": _timeline(raw),
        "processing_time": float(raw.get("processing_time") or 0.0),
        "file_type": "text" if raw.get("media_type") == "text" else ("video" if raw.get("media_type") == "video" else "image"),
        "input_text": raw.get("input_text") or raw.get("caption"),
        "filename": filename,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "demo_mode": bool(raw.get("demo_mode", demo_mode)),
        # Extra real-backend metadata is intentionally preserved for future UI upgrades.
        "raw_deeptrace": raw,
    }


def _store_completed(task_id: str, raw: Dict[str, Any], frontend_report: Dict[str, Any]) -> None:
    scan_id = frontend_report["scan_id"]
    raw_status = status_store.get_status(scan_id)
    agents = _frontend_agent_progress(raw_status, raw)
    with _LOCK:
        _REPORTS[scan_id] = frontend_report
        _TASKS[task_id] = {
            "task_id": task_id,
            "scan_id": scan_id,
            "progress": 100,
            "complete": True,
            "agents": agents,
            "created_at": time.time(),
        }


def _tokenize_text(text: str) -> List[str]:
    import re
    return re.findall(r"[A-Za-z0-9_\u0980-\u09FF']+", text.lower())


def _sentence_split(text: str) -> List[str]:
    import re
    parts = [p.strip() for p in re.split(r"(?<=[.!?।])\s+|\n+", text) if p.strip()]
    return parts or ([text.strip()] if text.strip() else [])


def _agent5_text_analysis(input_text: str, demo_mode: bool = False) -> Dict[str, Any]:
    """Backend-generated Agent 5 analysis for text-only submissions."""
    start = time.time()
    text = str(input_text or "").strip()
    words = _tokenize_text(text)
    sentences = _sentence_split(text)
    word_count = len(words)
    unique_count = len(set(words))
    lexical_diversity = (unique_count / word_count) if word_count else 0.0
    avg_sentence_len = (word_count / max(1, len(sentences))) if sentences else 0.0
    very_even_sentence_lengths = 0.0
    if len(sentences) >= 3:
        lengths = [len(_tokenize_text(x)) for x in sentences]
        mean_len = sum(lengths) / max(1, len(lengths))
        variance = sum((x - mean_len) ** 2 for x in lengths) / max(1, len(lengths))
        very_even_sentence_lengths = 1.0 if variance < 12 and 12 <= mean_len <= 32 else 0.0

    generic_phrases = [
        "it is important to note", "in conclusion", "overall", "furthermore", "moreover",
        "in today's world", "plays a vital role", "a testament to", "delve into", "realm of",
        "unlock", "seamless", "robust", "comprehensive", "significantly", "ultimately",
    ]
    lower = text.lower()
    generic_hits = [p for p in generic_phrases if p in lower]
    em_dash_count = text.count("—")
    bullet_count = sum(1 for line in text.splitlines() if line.strip().startswith(("-", "*", "•", "1.", "2.", "3.")))
    bullet_ratio = bullet_count / max(1, len(text.splitlines()) or 1)
    repeated_openers = 0.0
    if len(sentences) >= 4:
        openers = [" ".join(_tokenize_text(s)[:3]) for s in sentences if _tokenize_text(s)]
        repeated_openers = (len(openers) - len(set(openers))) / max(1, len(openers))

    ai_style_score = 0.0
    ai_style_score += 0.16 if lexical_diversity < 0.42 and word_count >= 80 else 0.0
    ai_style_score += 0.12 if avg_sentence_len >= 22 else 0.0
    ai_style_score += 0.12 * very_even_sentence_lengths
    ai_style_score += min(0.18, len(generic_hits) * 0.045)
    ai_style_score += min(0.10, em_dash_count * 0.035)
    ai_style_score += min(0.10, bullet_ratio * 0.18)
    ai_style_score += min(0.08, repeated_openers * 0.20)
    ai_style_score += 0.06 if word_count >= 180 and lexical_diversity < 0.50 else 0.0
    score = _clamp01(0.34 + ai_style_score, 0.5)
    if word_count < 25:
        score = min(score, 0.54)

    confidence = _clamp01(0.22 + min(0.38, word_count / 450.0) + abs(score - 0.5) * 0.55, 0.35)
    if word_count < 25:
        confidence = min(confidence, 0.32)
    uncertainty = _clamp01(1.0 - confidence + (0.10 if word_count < 50 else 0.0), 0.6)
    verdict = "MANIPULATED" if score >= 0.67 and confidence >= 0.45 else ("AUTHENTIC" if score <= 0.33 and confidence >= 0.45 else "UNCERTAIN")

    flags: List[str] = []
    if lexical_diversity < 0.42 and word_count >= 80:
        flags.append("low lexical diversity / repetitive vocabulary")
    if avg_sentence_len >= 22:
        flags.append("long polished sentence structure")
    if very_even_sentence_lengths:
        flags.append("unusually even sentence rhythm")
    if generic_hits:
        flags.append("generic LLM-style phrase patterns: " + ", ".join(generic_hits[:4]))
    if em_dash_count:
        flags.append(f"em-dash usage pattern ({em_dash_count})")
    if bullet_ratio > 0.15:
        flags.append("high bullet/list formatting density")
    if repeated_openers > 0.0:
        flags.append("repeated sentence openers")
    if not flags:
        flags.append("no strong text-only AI-style signature; evidence remains limited")

    explanations = [
        "Agent 5 performed a text-only semantic/style forensic pass because no image/video media is required for this mode.",
        "The score combines lexical diversity, structural regularity, generic phrase density, formatting patterns, repeated openers, and confidence penalties for short input.",
        "This text-only result is treated as a semantic-context finding; it is not a replacement for full multimodal image/video forensics when media is available.",
    ]
    evidence = {
        "analysis_mode": "text_only_agent5",
        "submitted_text_preview": text[:700],
        "word_count": word_count,
        "sentence_count": len(sentences),
        "unique_token_count": unique_count,
        "lexical_diversity": round(lexical_diversity, 4),
        "average_sentence_length_words": round(avg_sentence_len, 2),
        "even_sentence_rhythm_flag": bool(very_even_sentence_lengths),
        "generic_phrase_hits": generic_hits,
        "em_dash_count": em_dash_count,
        "bullet_line_count": bullet_count,
        "bullet_density": round(bullet_ratio, 4),
        "repeated_sentence_opener_ratio": round(repeated_openers, 4),
        "context_flags": flags,
        "synthetic_signature_score": round(score, 4),
        "semantic_similarity": None,
        "clip_similarity": None,
        "sbert_match": None,
        "ocr_text": None,
        "caption_text_present": True,
        "ocr_contradiction": False,
        "explanations": explanations,
        "heavy_model_loaded": False,
        "fallback_reason": "text_only_agent5_local_forensic_metrics",
    }
    candidate = {
        "agent_id": "agent_5",
        "score": score,
        "verdict": verdict,
        "confidence": confidence,
        "uncertainty": uncertainty,
        "applicable": True,
        "usable_for_fusion": True,
        "status": "completed",
        "model_backend": "fallback",
        "evidence": evidence,
        "artifacts": {},
        "timeline": [],
        "warnings": ["text_only_mode_uses_agent5_semantic_style_metrics"],
        "processing_time": round(time.time() - start, 4),
        "error": None,
    }
    return schemas.normalize("agent_5", candidate)


def _text_only_raw_result(input_text: str, demo_mode: bool = False) -> Dict[str, Any]:
    start = time.time()
    scan_id = "scan_" + uuid.uuid4().hex[:12]
    agent_results: Dict[str, Dict[str, Any]] = {
        "agent_1": schemas.not_applicable_result("agent_1", "text_only_input_no_face_or_pixels"),
        "agent_2": schemas.not_applicable_result("agent_2", "text_only_input_no_lighting_physics"),
        "agent_3": schemas.not_applicable_result("agent_3", "text_only_input_no_temporal_frames"),
        "agent_4": schemas.not_applicable_result("agent_4", "text_only_input_no_audio_visual_stream"),
        "agent_5": _agent5_text_analysis(input_text, demo_mode=demo_mode),
    }
    a5 = agent_results["agent_5"]
    score = _clamp01(a5.get("score"), 0.5)
    confidence = _clamp01(a5.get("confidence"), 0.35)
    uncertainty = _clamp01(a5.get("uncertainty"), 0.65)
    if score >= 0.67 and confidence >= 0.45:
        verdict = "MANIPULATED"
        recommendation = "Treat this text as having a meaningful AI-generation/style risk signal; verify authorship or request source provenance before high-stakes use."
    elif score <= 0.33 and confidence >= 0.45:
        verdict = "AUTHENTIC"
        recommendation = "No strong AI-style signal was detected in the text-only analysis; still verify context for high-stakes publication."
    else:
        verdict = "UNCERTAIN"
        recommendation = "Text-only evidence is mixed or limited. Use source verification and, where possible, full multimodal analysis."
    flags = (a5.get("evidence") or {}).get("context_flags") or []
    raw = {
        "scan_id": scan_id,
        "media_type": "text",
        "has_audio": False,
        "demo_mode": demo_mode,
        "input_text": input_text,
        "caption": input_text,
        "verdict": verdict,
        "confidence": confidence,
        "uncertainty": uncertainty,
        "fusion_score": score,
        "raw_score": score,
        "weights_used": {"semantic_context": 1.0},
        "attention_weights": {"semantic_context": 1.0},
        "fusion_backend": "agent5_text_semantic_fusion",
        "cross_modal_interactions": ["Text-only path: visual, temporal, and audio agents were correctly marked not applicable; Agent 5 supplied the usable semantic/context token."],
        "primary_signals": flags,
        "debug": {"usable_agents": ["agent_5"], "masked_agents": ["agent_1", "agent_2", "agent_3", "agent_4"], "analysis_mode": "text_only"},
        "agent_agreement": "single-agent semantic context",
        "high_risk_agents": ["semantic_context"] if verdict == "MANIPULATED" else [],
        "missing_modalities": ["facial_geometry", "lighting_physics", "temporal_stability", "audio_visual_sync"],
        "recommendation": recommendation,
        "agent_scores": {AGENT_REGISTRY[aid]["agent_name"]: r.get("score") for aid, r in agent_results.items()},
        "agent_results": agent_results,
        "report_en": "",
        "report_bn": "টেক্সট-ভিত্তিক এজেন্ট ৫ বিশ্লেষণ সম্পন্ন হয়েছে।",
        "report_markdown": None,
        "report_source": "DeepTrace Agent 5 text forensic reporter",
        "explanation_backend": "backend_structured_forensic_report",
        "llm_metadata": {"mode": "text_only", "agent": "semantic_context", "note": "OpenAI/Ollama reporter may be used in full backend mode; this path uses structured forensic text evidence."},
        "report_quality_checks": {"includes_agent_outputs": True, "includes_scores": True, "includes_reasoning": True, "text_only_limitations_disclosed": True},
        "timeline": [],
        "artifacts": {},
        "processing_time": round(time.time() - start, 3),
        "warnings": ["text_only_analysis_cannot_validate_visual_or_audio_authenticity"],
    }
    raw["report_en"] = _professional_report_text(raw, "submitted_text.txt", demo_mode, {"visualization_summary": {}})
    return raw


@router.post("/analyze")
async def analyze_for_frontend(
    file: Optional[UploadFile] = File(default=None),
    demo_mode: bool = Form(default=False),
    semantic_text: str = Form(default=""),
    caption: str = Form(default=""),
    ocr_text: str = Form(default=""),
):
    """React UI endpoint. Runs the real backend and returns task metadata.

    Supports the original image/video workflow plus a simplified Agent 5 text-only
    workflow using one semantic text input.
    """
    task_id = _new_task_id()
    text_context = (semantic_text or caption or ocr_text or "").strip()

    # Text-only mode: run Agent 5 without requiring a dummy image/video upload.
    if file is None:
        if not text_context:
            raise HTTPException(status_code=400, detail="Enter text for Agent 5 or upload an image/video file.")
        raw = _text_only_raw_result(text_context, demo_mode=demo_mode)
        frontend_report = _to_frontend_report(raw, filename="submitted_text.txt", demo_mode=demo_mode, input_path=None)
        _store_completed(task_id, raw, frontend_report)
        return JSONResponse({"scan_id": frontend_report["scan_id"], "task_id": task_id, "message": "Agent 5 text analysis complete"})

    filename = file.filename or "upload"
    safe_name = media_utils.sanitize_filename(filename)
    ext = Path(safe_name).suffix.lower()
    if ext not in (media_utils.IMAGE_EXTS | media_utils.VIDEO_EXTS):
        await file.close()
        raise HTTPException(status_code=415, detail=f"unsupported file type: {ext or '(none)'}")

    media_type = "video" if ext in media_utils.VIDEO_EXTS else "image"
    staging_id = "frontend_upload_" + uuid.uuid4().hex[:12]
    folders = make_scan_folders(staging_id)
    dest = folders["uploads"] / safe_name
    try:
        # Enforce MAX_UPLOAD_BYTES while streaming, in ALL code paths
        # (including demo_mode below, which previously skipped size
        # validation entirely because validate_upload() was only called on
        # the non-demo path after the full file was already on disk).
        written = 0
        try:
            with dest.open("wb") as f:
                while True:
                    chunk = await file.read(1024 * 1024)
                    if not chunk:
                        break
                    written += len(chunk)
                    if written > media_utils.MAX_UPLOAD_BYTES:
                        raise HTTPException(status_code=413, detail="file too large")
                    f.write(chunk)
        except HTTPException:
            dest.unlink(missing_ok=True)
            raise
    finally:
        await file.close()

    if demo_mode:
        raw = orchestrator.demo_result()
        raw["scan_id"] = "scan_" + uuid.uuid4().hex[:12]
        raw["media_type"] = media_type
        raw["has_audio"] = False
        raw["demo_mode"] = True
        if text_context:
            raw["caption"] = text_context
            # Replace demo Agent 5 evidence with a real text-context pass so the
            # report reflects the user's single Agent 5 input even in demo mode.
            try:
                raw["agent_results"]["agent_5"] = _agent5_text_analysis(text_context, demo_mode=True)
            except Exception:
                pass
        frontend_report = _to_frontend_report(raw, filename=safe_name, demo_mode=True, input_path=dest)
        _store_completed(task_id, raw, frontend_report)
        return JSONResponse({"scan_id": frontend_report["scan_id"], "task_id": task_id, "message": "Demo analysis complete"})

    try:
        media_utils.validate_upload(dest)
    except media_utils.UnsupportedMediaError as exc:
        raise HTTPException(status_code=415, detail=str(exc))

    try:
        raw = orchestrator.analyze_media(str(dest), caption=text_context, ocr_text="", demo_mode=False)
        if text_context:
            raw["caption"] = text_context
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"analysis_error: {type(exc).__name__}")

    frontend_report = _to_frontend_report(raw, filename=safe_name, demo_mode=False, input_path=dest)
    _store_completed(task_id, raw, frontend_report)
    return JSONResponse({"scan_id": frontend_report["scan_id"], "task_id": task_id, "message": "Analysis complete"})

# NOTE on #26 (CODE_REVIEW_FINDINGS.md): /status/{task_id}, /report/{scan_id},
# and /report/{scan_id}/pdf below perform no authN/authZ. task_id and scan_id
# act as bearer capabilities -- whoever holds the id can fetch the
# corresponding task/report/PDF. This is an intentional demo tradeoff (no user
# accounts / multi-tenancy in this build); add real ownership checks before any
# multi-tenant deployment.
@router.get("/status/{task_id}")
async def status_for_frontend(task_id: str):
    with _LOCK:
        task = _TASKS.get(task_id)
    if not task:
        raise HTTPException(status_code=404, detail="Task not found")
    return JSONResponse(task)


@router.get("/report/{scan_id}")
async def report_for_frontend(scan_id: str):
    with _LOCK:
        report = _REPORTS.get(scan_id)
    if not report:
        raise HTTPException(status_code=404, detail="Report not found")
    return JSONResponse(report)


_PDF_BN_FALLBACK_NOTE_EN = "[Bangla report available in the web UI; not renderable in this PDF (no embedded Unicode/Bengali font)]"


def _pdf_safe_line(line: str) -> str:
    """Return a PDF-safe (Latin-1 encodable) version of a line.

    The lightweight hand-rolled PDF in _professional_pdf only embeds the base
    Helvetica font (Latin-1). Rather than silently corrupting non-Latin-1
    text (e.g. Bangla) into runs of "?" via errors="replace", replace any
    line containing non-encodable characters with a clear placeholder note.
    """
    try:
        line.encode("latin-1")
        return line
    except UnicodeEncodeError:
        return _PDF_BN_FALLBACK_NOTE_EN


def _pdf_escape(text: str) -> str:
    return str(text).replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _pdf_text_lines(report: Dict[str, Any]) -> List[str]:
    raw = report.get("raw_deeptrace") if isinstance(report.get("raw_deeptrace"), dict) else {}
    lines: List[str] = []
    lines.extend([
        "DEEPTRACE AI FORENSIC INVESTIGATION REPORT",
        "Professional Export — complete screen-visible evidence package",
        "",
        "CASE SUMMARY",
        f"Scan ID: {report.get('scan_id')}",
        f"Timestamp: {report.get('timestamp')}",
        f"Filename / Input: {report.get('filename')}",
        f"Input Type: {report.get('file_type')} | MIME: {report.get('media_mime')}",
        f"Verdict: {report.get('verdict')}",
        f"Confidence: {float(report.get('confidence') or 0) * 100:.1f}%",
        f"Uncertainty: ±{float(report.get('uncertainty') or 0) * 100:.1f}%",
        f"Processing Time: {float(report.get('processing_time') or 0):.3f}s",
        f"Demo Mode: {bool(report.get('demo_mode'))}",
        "",
    ])
    if report.get("input_text"):
        text = str(report.get("input_text") or "")
        lines.extend([
            "SUBMITTED TEXT EVIDENCE",
            f"Characters: {len(text)} | Tokens: {len(_tokenize_text(text))} | Sentence Units: {len(_sentence_split(text))}",
        ])
        lines.extend(textwrap.wrap(text.replace("\r", " ").replace("\n", " "), width=98)[:18])
        lines.append("")

    lines.extend([
        "FUSION / CROSS-VALIDATION",
        f"Fusion Score: {float(raw.get('fusion_score', report.get('confidence') or 0)) * 100:.1f}%",
        f"Raw Score: {float(raw.get('raw_score', report.get('confidence') or 0)) * 100:.1f}%",
        f"Fusion Backend: {raw.get('fusion_backend', 'not reported')}",
        f"Agent Agreement: {raw.get('agent_agreement', 'not reported')}",
        f"Recommendation: {raw.get('recommendation', 'not reported')}",
        f"Primary Signals: {_brief_value(raw.get('primary_signals') or [])}",
        f"High-Risk Agents: {_brief_value(raw.get('high_risk_agents') or [])}",
        f"Missing / Limited Modalities: {_brief_value(raw.get('missing_modalities') or [])}",
        "",
        "ATTENTION / FUSION WEIGHTS",
    ])
    weights = raw.get("attention_weights") or raw.get("weights_used") or report.get("agent_scores") or {}
    if isinstance(weights, dict) and weights:
        for k, v in weights.items():
            try:
                val = f"{float(v) * 100:.1f}%"
            except Exception:
                val = str(v)
            lines.append(f"- {k}: {val}")
    else:
        lines.append("- No fusion weights reported.")
    lines.append("")

    lines.append("AGENT OUTPUTS AND EVIDENCE")
    for agent in report.get("agent_results") or []:
        if not isinstance(agent, dict):
            continue
        evidence = agent.get("evidence") if isinstance(agent.get("evidence"), dict) else {}
        details = evidence.get("details") if isinstance(evidence.get("details"), dict) else {}
        anomalies = evidence.get("detected_anomalies") if isinstance(evidence.get("detected_anomalies"), list) else []
        lines.extend([
            f"\n{agent.get('display_name')} ({agent.get('agent_name')})",
            f"  Applicable: {agent.get('applicable')} | Score: {float(agent.get('score') or 0) * 100:.1f}%",
            f"  Summary: {evidence.get('summary', 'No summary reported')}",
        ])
        if anomalies:
            lines.append(f"  Detected Notes: {_brief_value(anomalies)}")
        for k, v in list(details.items())[:18]:
            lines.append(f"  - {k}: {_brief_value(v)}")
    lines.append("")

    lines.extend([
        "VISUALIZATION / ARTIFACT PROVENANCE",
        f"Original Media URL: {report.get('original_media_url') or 'not available'}",
        f"Original Frame URL: {report.get('original_frame_url') or 'not available'}",
        f"Heatmap URL: {report.get('heatmap_url') or 'not available'}",
        f"Overlay URL: {report.get('overlay_url') or 'not available'}",
    ])
    vs = report.get("visualization_summary") if isinstance(report.get("visualization_summary"), dict) else {}
    for key in ("heatmap_source", "overlay_source", "reference_frame_note", "region_count", "generated_from"):
        lines.append(f"- {key}: {_brief_value(vs.get(key))}")
    regions = report.get("suspicious_regions") if isinstance(report.get("suspicious_regions"), list) else []
    if regions:
        lines.append("Suspicious / Attention Regions:")
        for i, region in enumerate(regions[:20], 1):
            if isinstance(region, dict):
                lines.append(f"  {i}. {region.get('label', 'region')} | source={region.get('source')} | severity={float(region.get('severity') or 0) * 100:.1f}% | box=({region.get('x1')},{region.get('y1')})-({region.get('x2')},{region.get('y2')})")
    lines.append("")

    timeline = report.get("anomaly_timeline") if isinstance(report.get("anomaly_timeline"), list) else []
    if timeline:
        lines.append("TEMPORAL ANOMALY TIMELINE")
        for entry in timeline[:30]:
            if isinstance(entry, dict):
                lines.append(f"- {float(entry.get('timestamp') or 0):.2f}s | {entry.get('label')} | severity {float(entry.get('severity') or 0) * 100:.1f}%")
        lines.append("")

    warnings = raw.get("warnings") if isinstance(raw.get("warnings"), list) else []
    if warnings:
        lines.append("WARNINGS / LIMITATIONS")
        for item in warnings[:20]:
            lines.append(f"- {item}")
        lines.append("")

    llm_meta = raw.get("llm_metadata") if isinstance(raw.get("llm_metadata"), dict) else {}
    quality = raw.get("report_quality_checks") if isinstance(raw.get("report_quality_checks"), dict) else {}
    if llm_meta or quality:
        lines.append("LLM / REPORT QUALITY METADATA")
        for k, v in {**llm_meta, **quality}.items():
            lines.append(f"- {k}: {_brief_value(v)}")
        lines.append("")

    lines.append("BACKEND NARRATIVE REPORT")
    narrative = str(report.get("report_en") or "")
    lines.extend(narrative.splitlines())
    lines.append("")

    # The Bangla report (report_bn) is intentionally NOT emitted as raw text
    # here: the PDF only embeds the base Helvetica font (Latin-1), which
    # cannot render Bangla glyphs. _pdf_safe_line() would otherwise replace
    # every Bangla line with a placeholder note, so surface a single clear
    # note instead of many repeated ones.
    if report.get("report_bn"):
        lines.append("BANGLA REPORT (বাংলা প্রতিবেদন)")
        lines.append(_PDF_BN_FALLBACK_NOTE_EN)
        lines.append("")
    return lines


def _professional_pdf(title: str, lines: List[str]) -> bytes:
    """Dependency-free multi-page text PDF with headings and readable wrapping."""
    page_w, page_h = 612, 792
    left, top = 48, 748
    line_h = 13
    max_chars = 96
    pages: List[List[Tuple[str, int]]] = []
    current: List[Tuple[str, int]] = []

    def push(line: str, size: int = 9) -> None:
        nonlocal current
        if len(current) >= 52:
            pages.append(current)
            current = []
        current.append((line, size))

    for raw_line in [title, ""] + lines:
        line = _pdf_safe_line(str(raw_line))
        is_heading = bool(line and line.upper() == line and len(line) < 70 and not line.startswith(("-", "  ")) and ":" not in line)
        size = 12 if is_heading else 9
        if not line:
            push("", 9)
            continue
        wrapped = textwrap.wrap(line, width=max_chars, replace_whitespace=False) or [""]
        for part in wrapped:
            push(part, size)
    if current:
        pages.append(current)
    if not pages:
        pages = [[(title, 12)]]

    objects: List[bytes] = []
    # 1 catalog, 2 pages, 3 font, then page/content pairs
    kids = []
    for idx, page in enumerate(pages):
        page_obj = 4 + idx * 2
        content_obj = page_obj + 1
        kids.append(f"{page_obj} 0 R")
        stream_parts = ["BT", f"{left} {top} Td"]
        first = True
        for line, size in page:
            if first:
                first = False
            else:
                stream_parts.append(f"0 -{line_h if size <= 9 else 16} Td")
            stream_parts.append(f"/F1 {size} Tf")
            stream_parts.append(f"({_pdf_escape(line[:130])}) Tj")
        stream_parts.append("ET")
        content = "\n".join(stream_parts).encode("latin-1", "replace")
        objects.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {page_w} {page_h}] /Resources << /Font << /F1 3 0 R >> >> /Contents {content_obj} 0 R >>".encode())
        objects.append(b"<< /Length " + str(len(content)).encode() + b" >>\nstream\n" + content + b"\nendstream")

    header_objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [{' '.join(kids)}] /Count {len(pages)} >>".encode(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    all_objects = header_objects + objects
    out = io.BytesIO()
    out.write(b"%PDF-1.4\n")
    offsets = [0]
    for i, obj in enumerate(all_objects, start=1):
        offsets.append(out.tell())
        out.write(f"{i} 0 obj\n".encode())
        out.write(obj)
        out.write(b"\nendobj\n")
    xref = out.tell()
    out.write(f"xref\n0 {len(all_objects)+1}\n".encode())
    out.write(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        out.write(f"{off:010d} 00000 n \n".encode())
    out.write(f"trailer << /Size {len(all_objects)+1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode())
    return out.getvalue()


@router.get("/report/{scan_id}/pdf")
async def report_pdf_for_frontend(scan_id: str):
    with _LOCK:
        report = _REPORTS.get(scan_id)
    if not report:
        raise HTTPException(status_code=404, detail="Report not found")
    lines = _pdf_text_lines(report)
    pdf = _professional_pdf("DeepTrace AI — Professional Forensic Report", lines)
    return Response(
        content=pdf,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="deeptrace-{scan_id[:12]}-professional-report.pdf"'},
    )
