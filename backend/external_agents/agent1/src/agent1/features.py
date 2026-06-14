from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from skimage.feature import local_binary_pattern

from .utils import clamp01, crop_bbox, cosine_similarity, laplacian_blur_score, normalize_vector, safe_mean, safe_std


def _gray(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def _safe_crop(image: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> np.ndarray:
    h, w = image.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return image.copy()
    return image[y1:y2, x1:x2].copy()


def quality_metrics(image: np.ndarray, bbox: Sequence[int], detection_confidence: float, landmark_source: Optional[str]) -> Dict[str, float | str | bool]:
    h, w = image.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in bbox]
    bw, bh = max(1, x2 - x1), max(1, y2 - y1)
    face_area_ratio = (bw * bh) / float(max(1, w * h))
    face_crop = crop_bbox(image, bbox, pad_ratio=0.0)
    blur = laplacian_blur_score(face_crop)
    aspect = bw / float(max(1, bh))
    aspect_warning = aspect < 0.52 or aspect > 1.25
    fallback = landmark_source == "bbox_approximation" or detection_confidence < 0.35

    size_score = clamp01((min(bw, bh) - 45) / 180.0)
    blur_quality = 1.0 - blur
    det_quality = clamp01(detection_confidence)
    pose_quality = 0.65 if aspect_warning else 1.0
    landmark_quality = 0.65 if fallback else 1.0
    quality = clamp01(0.25 * size_score + 0.25 * blur_quality + 0.25 * det_quality + 0.15 * pose_quality + 0.10 * landmark_quality)

    return {
        "face_area_ratio": float(face_area_ratio),
        "blur_level": float(blur),
        "face_quality_score": float(quality),
        "pose_warning": bool(aspect_warning),
        "landmark_is_fallback": bool(fallback),
    }


def lbp_descriptor(image: np.ndarray, bins: int = 18) -> np.ndarray:
    gray = _gray(image)
    if min(gray.shape[:2]) < 16:
        gray = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA)
    gray = cv2.resize(gray, (96, 96), interpolation=cv2.INTER_AREA)
    lbp = local_binary_pattern(gray, P=8, R=1, method="uniform")
    hist, _ = np.histogram(lbp.ravel(), bins=bins, range=(0, bins), density=True)
    hist = np.asarray(hist, dtype=np.float32)
    hist[~np.isfinite(hist)] = 0
    return normalize_vector(hist)


def color_texture_descriptor(image: np.ndarray) -> np.ndarray:
    face = cv2.resize(image, (96, 96), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(face, cv2.COLOR_BGR2HSV)
    hist_h = cv2.calcHist([hsv], [0], None, [16], [0, 180]).ravel()
    hist_s = cv2.calcHist([hsv], [1], None, [16], [0, 256]).ravel()
    hist_v = cv2.calcHist([hsv], [2], None, [16], [0, 256]).ravel()
    lbp = lbp_descriptor(face, bins=18)
    gray = _gray(face).astype(np.float32) / 255.0
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt(gx * gx + gy * gy)
    grad_hist, _ = np.histogram(grad.ravel(), bins=12, range=(0, 0.5), density=True)
    desc = np.concatenate([hist_h, hist_s, hist_v, lbp, grad_hist.astype(np.float32)])
    desc[~np.isfinite(desc)] = 0
    return normalize_vector(desc)


def local_forgery_texture_score(image: np.ndarray, bbox: Sequence[int]) -> float:
    """NPR-inspired local residual/patch irregularity proxy.

    This is not a pretrained NPR model. It estimates local artifact pressure using
    neighboring-pixel residuals, patch variance instability, channel-correlation
    mismatch, and skin-region texture inconsistency.
    """
    face = crop_bbox(image, bbox, pad_ratio=0.06)
    face = cv2.resize(face, (224, 224), interpolation=cv2.INTER_AREA)
    gray = _gray(face).astype(np.float32) / 255.0

    # Neighboring-pixel residuals.
    dx = np.abs(gray[:, 1:] - gray[:, :-1])
    dy = np.abs(gray[1:, :] - gray[:-1, :])
    residual_mean = float((np.mean(dx) + np.mean(dy)) / 2.0)
    residual_std = float((np.std(dx) + np.std(dy)) / 2.0)

    # Patch-level residual instability.
    patch_scores = []
    for y in range(0, 224 - 32 + 1, 32):
        for x in range(0, 224 - 32 + 1, 32):
            p = gray[y:y + 32, x:x + 32]
            px = np.abs(p[:, 1:] - p[:, :-1])
            py = np.abs(p[1:, :] - p[:-1, :])
            patch_scores.append(float(np.mean(px) + np.mean(py)))
    patch_instability = float(np.std(patch_scores) / (np.mean(patch_scores) + 1e-6)) if patch_scores else 0.0

    # Color-channel correlation anomalies: real camera images usually keep strong cross-channel natural correlation.
    # V2.4.1 safety: compute correlations on a downsampled face and avoid np.corrcoef
    # because large/odd frames can cause avoidable memory pressure during batch validation.
    try:
        color_small = cv2.resize(face, (96, 96), interpolation=cv2.INTER_AREA)
        small = color_small.reshape(-1, 3).astype(np.float32) / 255.0

        def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
            a = a.astype(np.float32, copy=False)
            b = b.astype(np.float32, copy=False)
            a = a - float(np.mean(a))
            b = b - float(np.mean(b))
            denom = float(np.sqrt(np.sum(a * a) * np.sum(b * b)) + 1e-8)
            return float(np.sum(a * b) / denom)

        c01 = abs(_safe_corr(small[:, 0], small[:, 1]))
        c02 = abs(_safe_corr(small[:, 0], small[:, 2]))
        c12 = abs(_safe_corr(small[:, 1], small[:, 2]))
        mean_corr = float((c01 + c02 + c12) / 3.0)
        corr_score = clamp01((0.92 - mean_corr) / 0.35)
    except Exception:
        corr_score = 0.0

    # Entropy-like LBP irregularity.
    lbp = local_binary_pattern((gray * 255).astype(np.uint8), P=8, R=1, method="uniform")
    hist, _ = np.histogram(lbp.ravel(), bins=18, range=(0, 18), density=True)
    hist = hist + 1e-8
    entropy = float(-np.sum(hist * np.log(hist)) / np.log(len(hist)))
    entropy_score = clamp01((entropy - 0.72) / 0.22)

    residual_score = clamp01((residual_mean - 0.018) / 0.045 + 0.25 * clamp01((residual_std - 0.018) / 0.050))
    patch_score = clamp01((patch_instability - 0.20) / 0.55)

    score = 0.34 * residual_score + 0.28 * patch_score + 0.22 * entropy_score + 0.16 * corr_score
    return clamp01(score)


def landmark_geometry_score(landmarks: Optional[List[List[float]]], bbox: Sequence[int], landmark_source: Optional[str]) -> Tuple[float, Dict[str, float | bool]]:
    if not landmarks or len(landmarks) < 10:
        return 0.0, {
            "eye_ratio_anomaly": False,
            "lip_alignment_anomaly": False,
            "jawline_asymmetry": 0.0,
            "landmark_source_weight": 0.0,
        }

    pts = np.asarray(landmarks, dtype=np.float32)
    x1, y1, x2, y2 = [float(v) for v in bbox]
    fw, fh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    source_weight = 0.55 if landmark_source == "bbox_approximation" else 1.0

    # Use approximate robust geometric statistics without relying too hard on exact point semantics.
    left = pts[pts[:, 0] < (x1 + fw * 0.5)]
    right = pts[pts[:, 0] >= (x1 + fw * 0.5)]
    if len(left) < 3 or len(right) < 3:
        sym_score = 0.0
    else:
        left_center = np.mean(left[:, :2], axis=0)
        right_center = np.mean(right[:, :2], axis=0)
        # The centers should mirror around the face center.
        mirror_error = abs(((left_center[0] + right_center[0]) / 2.0) - (x1 + fw / 2.0)) / fw
        vertical_error = abs(left_center[1] - right_center[1]) / fh
        sym_score = clamp01((mirror_error + vertical_error) / 0.12)

    # Distribution compactness irregularity.
    norm_pts = np.stack([(pts[:, 0] - x1) / fw, (pts[:, 1] - y1) / fh], axis=1)
    center = np.mean(norm_pts, axis=0)
    radial = np.linalg.norm(norm_pts - center, axis=1)
    radial_irregularity = clamp01((float(np.std(radial)) - 0.10) / 0.18)

    # MediaPipe-specific approximate key landmark metrics, if available.
    eye_ratio_anomaly = False
    lip_alignment_anomaly = False
    jawline_asym = 0.0
    semantic_score = 0.0
    if len(pts) >= 468 and landmark_source == "mediapipe_face_mesh":
        try:
            # Eye centers and face width.
            le = np.mean(pts[[33, 133], :2], axis=0)
            re = np.mean(pts[[362, 263], :2], axis=0)
            eye_dist_ratio = float(np.linalg.norm(le - re) / fw)
            eye_score = clamp01(abs(eye_dist_ratio - 0.38) / 0.16)
            eye_ratio_anomaly = eye_score > 0.55

            upper_lip = pts[13, :2]
            lower_lip = pts[14, :2]
            lip_alignment = abs(upper_lip[0] - lower_lip[0]) / fw
            lip_score = clamp01(lip_alignment / 0.06)
            lip_alignment_anomaly = lip_score > 0.50

            jaw_left = pts[234, :2]
            jaw_right = pts[454, :2]
            chin = pts[152, :2]
            jaw_mid = (jaw_left + jaw_right) / 2.0
            jawline_asym = float(abs(chin[0] - jaw_mid[0]) / fw)
            jaw_score = clamp01(jawline_asym / 0.08)
            semantic_score = 0.40 * eye_score + 0.30 * lip_score + 0.30 * jaw_score
        except Exception:
            semantic_score = 0.0

    score = source_weight * clamp01(0.45 * sym_score + 0.25 * radial_irregularity + 0.30 * semantic_score)
    return score, {
        "eye_ratio_anomaly": bool(eye_ratio_anomaly),
        "lip_alignment_anomaly": bool(lip_alignment_anomaly),
        "jawline_asymmetry": float(jawline_asym),
        "landmark_source_weight": float(source_weight),
    }


def ellipse_masks(shape: Tuple[int, int], bbox: Sequence[int]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    h, w = shape[:2]
    x1, y1, x2, y2 = [int(v) for v in bbox]
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    ax, ay = max(4, (x2 - x1) // 2), max(4, (y2 - y1) // 2)
    inner = np.zeros((h, w), dtype=np.uint8)
    outer = np.zeros((h, w), dtype=np.uint8)
    cv2.ellipse(inner, (cx, cy), (int(ax * 0.82), int(ay * 0.82)), 0, 0, 360, 255, -1)
    cv2.ellipse(outer, (cx, cy), (int(ax * 1.08), int(ay * 1.08)), 0, 0, 360, 255, -1)
    ring = cv2.subtract(outer, inner)
    return inner, ring, outer


def face_boundary_score(image: np.ndarray, bbox: Sequence[int]) -> float:
    inner, ring, _outer = ellipse_masks(image.shape[:2], bbox)
    gray = _gray(image)
    lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F))
    inner_vals = lap[inner > 0]
    ring_vals = lap[ring > 0]
    if inner_vals.size < 20 or ring_vals.size < 20:
        return 0.0

    # #69: when the inner region is near-flat/uniform (e.g. a synthetic test image
    # with almost no Laplacian response), the ratio's denominator collapses toward
    # 1e-6 and `sharp_ratio` explodes even for a tiny absolute difference, saturating
    # sharp_score to 1.0 with no real boundary-blending signal. Guard with a minimum
    # variance/mean floor below which we treat the ratio as undefined (0.0).
    inner_mean = float(np.mean(inner_vals))
    min_signal_floor = 1e-3
    if inner_mean < min_signal_floor:
        sharp_score = 0.0
    else:
        sharp_ratio = abs(float(np.mean(ring_vals)) - inner_mean) / inner_mean
        sharp_score = clamp01((sharp_ratio - 0.22) / 1.15)

    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    inner_color = np.mean(lab[inner > 0], axis=0)
    ring_color = np.mean(lab[ring > 0], axis=0)
    color_dist = float(np.linalg.norm(inner_color - ring_color)) / 80.0
    color_score = clamp01(color_dist)

    # Texture descriptor mismatch between inner and boundary ring crops.
    x1, y1, x2, y2 = [int(v) for v in bbox]
    face_crop = _safe_crop(image, x1, y1, x2, y2)
    # Ring and crop comparison through edge variance. Simpler and robust.
    score = clamp01(0.55 * sharp_score + 0.45 * color_score)
    return score


def inner_outer_consistency_score(image: np.ndarray, bbox: Sequence[int]) -> float:
    x1, y1, x2, y2 = [int(v) for v in bbox]
    w, h = x2 - x1, y2 - y1
    inner_bbox = [int(x1 + 0.18 * w), int(y1 + 0.18 * h), int(x2 - 0.18 * w), int(y2 - 0.12 * h)]
    face = crop_bbox(image, bbox, pad_ratio=0.05)
    inner = _safe_crop(image, *inner_bbox)
    if face.size == 0 or inner.size == 0:
        return 0.0
    d_face = color_texture_descriptor(face)
    d_inner = color_texture_descriptor(inner)
    sim = cosine_similarity(d_face, d_inner)
    # Inconsistency score: high when similarity is lower than expected.
    return clamp01((0.92 - sim) / 0.42)


def identity_descriptor(image: np.ndarray, bbox: Sequence[int]) -> np.ndarray:
    face = crop_bbox(image, bbox, pad_ratio=0.08)
    return color_texture_descriptor(face)


def identity_drift_score(descriptors: List[np.ndarray]) -> float:
    if len(descriptors) < 2:
        return 0.0
    sims = []
    for i in range(len(descriptors) - 1):
        sims.append(cosine_similarity(descriptors[i], descriptors[i + 1]))
    avg_sim = safe_mean(sims, default=1.0)

    # If a real ArcFace/InsightFace embedding is available, descriptor length will
    # usually be 512. ArcFace cosine similarities are calibrated very differently
    # from the local color/texture fallback, so do not use the old high 0.88
    # texture threshold. This fixes the review issue where Agent 1 listed
    # InsightFace but did not truly use it for identity drift.
    first_len = int(np.asarray(descriptors[0]).size) if descriptors else 0
    if first_len >= 128:
        # Same identity across frames should normally remain moderately positive;
        # strong drops indicate identity drift / swap instability.
        return clamp01((0.42 - avg_sim) / 0.32)

    # Fallback color/texture descriptors naturally produce much higher cosine
    # similarity, so the old conservative mapping remains appropriate.
    return clamp01((0.88 - avg_sim) / 0.38)


def bbox_temporal_instability(bboxes: List[Sequence[int]]) -> float:
    if len(bboxes) < 3:
        return 0.0
    arr = np.asarray(bboxes, dtype=np.float32)
    centers = np.stack([(arr[:, 0] + arr[:, 2]) / 2.0, (arr[:, 1] + arr[:, 3]) / 2.0], axis=1)
    sizes = np.stack([arr[:, 2] - arr[:, 0], arr[:, 3] - arr[:, 1]], axis=1)
    norm = np.mean(np.maximum(sizes, 1.0), axis=0)
    center_jitter = np.mean(np.std(centers / norm, axis=0))
    size_jitter = np.mean(np.std(sizes / np.mean(np.maximum(sizes, 1.0), axis=0), axis=0))
    return clamp01((float(center_jitter) + 0.65 * float(size_jitter) - 0.035) / 0.14)


def synthetic_portrait_style_score(image: np.ndarray, bbox: Sequence[int]) -> Tuple[float, Dict[str, float]]:
    """Estimate AI/stylized portrait pressure from face-centered visual cues.

    This is a lightweight, local Agent-1 signal designed for hackathon/offline use.
    It catches cues that conventional geometry-only detectors miss: chromatic
    red/cyan edge separation, overly clean portrait composition, smooth studio
    backgrounds, stylized saturation, and face-vs-scene rendering mismatch.

    It is still evidence, not proof. A real studio portrait can trigger parts of
    this signal, so the final fusion keeps quality/consistency safeguards.
    """
    h, w = image.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in bbox]
    bw, bh = max(1, x2 - x1), max(1, y2 - y1)
    face_area_ratio = (bw * bh) / float(max(1, w * h))
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    center_offset = abs(cx - w / 2.0) / max(1.0, w) + abs(cy - h / 2.0) / max(1.0, h)

    small = cv2.resize(image, (256, 256), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    global_lap = float(np.mean(np.abs(cv2.Laplacian(gray, cv2.CV_32F))))

    # AI/stylized portraits often have clean low-detail backgrounds, while casual
    # real photos have more scene clutter, compression edges, text, laptop edges, etc.
    clean_background_score = clamp01((13.0 - global_lap) / 10.0)

    # Centered single-portrait composition: useful only as a weak supporting cue.
    face_size_score = clamp01((face_area_ratio - 0.035) / 0.075)
    centered_score = clamp01((0.32 - center_offset) / 0.28)
    portrait_composition_score = clamp01(0.60 * face_size_score + 0.40 * centered_score)

    # Channel-edge decorrelation / chromatic-aberration cue. Many AI portraits or
    # edited avatars show red/cyan edge separation; ordinary camera scenes usually
    # keep RGB edge maps more aligned.
    b, g, r = cv2.split(small)
    er = np.abs(cv2.Laplacian(r, cv2.CV_32F))
    eg = np.abs(cv2.Laplacian(g, cv2.CV_32F))
    eb = np.abs(cv2.Laplacian(b, cv2.CV_32F))

    def _edge_corr(a: np.ndarray, b_: np.ndarray) -> float:
        aa = a.astype(np.float32).ravel()
        bb = b_.astype(np.float32).ravel()
        if float(np.std(aa)) < 1e-6 or float(np.std(bb)) < 1e-6:
            return 1.0
        val = float(np.corrcoef(aa, bb)[0, 1])
        return val if np.isfinite(val) else 1.0

    mean_edge_corr = (_edge_corr(er, eg) + _edge_corr(er, eb) + _edge_corr(eg, eb)) / 3.0
    channel_edge_score = clamp01((0.92 - mean_edge_corr) / 0.40)

    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    edges = cv2.Canny(gray, 80, 160) > 0
    if int(edges.sum()) > 25:
        edge_rb_diff = float(np.mean(np.abs(rgb[:, :, 0] - rgb[:, :, 2])[edges]))
        edge_sat = float(np.mean(cv2.cvtColor(small, cv2.COLOR_BGR2HSV)[:, :, 1][edges]) / 255.0)
    else:
        edge_rb_diff = 0.0
        edge_sat = 0.0
    chromatic_halo_score = clamp01(0.55 * ((edge_rb_diff - 0.12) / 0.16) + 0.45 * ((edge_sat - 0.34) / 0.28))

    # Face-level stylization/smooth-rendering cue. Low Laplacian with high/variable
    # saturation can indicate rendered portrait aesthetics.
    face = crop_bbox(image, bbox, pad_ratio=0.08)
    if face.size == 0:
        face = image.copy()
    face = cv2.resize(face, (128, 128), interpolation=cv2.INTER_AREA)
    face_gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    face_lap = float(np.mean(np.abs(cv2.Laplacian(face_gray, cv2.CV_32F))))
    hsv = cv2.cvtColor(face, cv2.COLOR_BGR2HSV)
    sat_mean = float(np.mean(hsv[:, :, 1]) / 255.0)
    sat_std = float(np.std(hsv[:, :, 1]) / 255.0)
    smooth_face_score = clamp01((0.055 - face_lap) / 0.045)
    stylized_color_score = clamp01(0.55 * ((sat_mean - 0.32) / 0.28) + 0.45 * ((sat_std - 0.12) / 0.20))

    score = clamp01(
        0.26 * channel_edge_score
        + 0.22 * chromatic_halo_score
        + 0.20 * clean_background_score
        + 0.18 * portrait_composition_score
        + 0.14 * clamp01(0.60 * smooth_face_score + 0.40 * stylized_color_score)
    )

    return score, {
        "synthetic_style_score": float(score),
        "channel_edge_score": float(channel_edge_score),
        "chromatic_halo_score": float(chromatic_halo_score),
        "clean_background_score": float(clean_background_score),
        "portrait_composition_score": float(portrait_composition_score),
        "smooth_face_score": float(smooth_face_score),
        "stylized_color_score": float(stylized_color_score),
        "global_laplacian_mean": float(global_lap),
        "face_area_ratio": float(face_area_ratio),
        "center_offset": float(center_offset),
    }


def dominant_artifacts_from_metrics(metrics: Dict[str, float | bool]) -> List[str]:
    artifacts: List[str] = []
    if metrics.get("learned_forgery_score", 0.0) >= 0.50:
        artifacts.append("local facial residual artifacts")
    if metrics.get("identity_consistency_score", 0.0) >= 0.48:
        artifacts.append("inner/outer facial coherence mismatch")
    if metrics.get("face_boundary_score", 0.0) >= 0.45:
        artifacts.append("face boundary blending or seam inconsistency")
    if metrics.get("landmark_geometry_score", 0.0) >= 0.45:
        artifacts.append("facial landmark geometry irregularity")
    if metrics.get("synthetic_style_score", 0.0) >= 0.55:
        artifacts.append("synthetic/stylized portrait rendering cues")
    if metrics.get("chromatic_halo_score", 0.0) >= 0.60 and metrics.get("portrait_composition_score", 0.0) >= 0.75:
        artifacts.append("strong chromatic halo with centered AI-portrait composition")
    if metrics.get("channel_edge_score", 0.0) >= 0.60:
        artifacts.append("RGB edge-channel inconsistency / chromatic halo")
    if metrics.get("clean_background_score", 0.0) >= 0.70 and metrics.get("portrait_composition_score", 0.0) >= 0.55:
        artifacts.append("clean centered portrait composition")
    if metrics.get("blur_level", 0.0) >= 0.72:
        artifacts.append("low face quality; evidence reliability reduced")
    return artifacts
