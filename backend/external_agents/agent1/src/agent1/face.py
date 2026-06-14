from __future__ import annotations

from typing import List, Optional, Tuple

import cv2
import numpy as np

from .schemas import FaceDetection
from .utils import bbox_area, clamp01, normalize_vector


class FaceAnalyzer:
    """Face detection + optional MediaPipe landmarks + optional InsightFace identity embeddings.

    Detection priority:
    1. InsightFace SCRFD/ArcFace if installed and model loads.
    2. MediaPipe face detector if installed.
    3. OpenCV Haar cascade.
    4. Conservative center proposal fallback for demo robustness.

    Why this upgrade matters:
    - Conventional Agent 1 versions usually rely only on landmark ratios.
    - This version uses real ArcFace embeddings when available, so video identity
      drift is based on a face-recognition embedding instead of only color/texture.
    - If InsightFace is not installed or cannot download its model, the agent still
      runs safely with MediaPipe/OpenCV fallback and clearly reports the backend used.
    """

    def __init__(self, allow_center_fallback: bool = True):
        self.allow_center_fallback = allow_center_fallback
        self._insightface_app = None
        self._mp_face_detection = None
        self._mp_face_mesh = None
        self._haar = None
        self._init_optional_backends()

    def _init_optional_backends(self) -> None:
        # Optional modern detector/embedding backend.
        try:
            from insightface.app import FaceAnalysis  # type: ignore

            self._insightface_app = FaceAnalysis(
                name="buffalo_l",
                providers=["CPUExecutionProvider"],
                allowed_modules=["detection", "recognition"],
            )
            # ctx_id=-1 forces CPU. det_size balances accuracy and speed for laptops.
            self._insightface_app.prepare(ctx_id=-1, det_size=(640, 640))
        except Exception:
            self._insightface_app = None

        # Optional landmark/backend detector.
        try:
            import mediapipe as mp  # type: ignore

            self._mp_face_detection = mp.solutions.face_detection.FaceDetection(
                model_selection=1,
                min_detection_confidence=0.45,
            )
            self._mp_face_mesh = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=True,
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=0.45,
                min_tracking_confidence=0.45,
            )
        except Exception:
            self._mp_face_detection = None
            self._mp_face_mesh = None

        try:
            cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            self._haar = cv2.CascadeClassifier(cascade_path)
            if self._haar.empty():
                self._haar = None
        except Exception:
            self._haar = None

    def backend_status(self) -> dict:
        return {
            "insightface_arcface": self._insightface_app is not None,
            "mediapipe_face_detection": self._mp_face_detection is not None,
            "mediapipe_face_mesh": self._mp_face_mesh is not None,
            "opencv_haar": self._haar is not None,
            "center_fallback_enabled": self.allow_center_fallback,
        }

    def detect_primary_face(self, image_bgr: np.ndarray) -> Optional[FaceDetection]:
        det = self._detect_insightface(image_bgr)
        if det is None:
            det = self._detect_mediapipe(image_bgr)
        if det is None:
            det = self._detect_haar(image_bgr)
        if det is None and self.allow_center_fallback:
            det = self._center_fallback(image_bgr)
        if det is None:
            return None

        # Add landmarks if possible. Even when InsightFace handles detection, MediaPipe
        # supplies mesh evidence for explainability.
        landmarks, source = self._get_landmarks(image_bgr, det.bbox)
        det.landmarks = landmarks
        det.landmark_source = source

        # If detection came from another backend but InsightFace is available, try to
        # attach the closest ArcFace embedding. This upgrades identity drift without
        # changing the selected bounding box.
        if det.embedding is None:
            emb = self._embedding_for_bbox(image_bgr, det.bbox)
            if emb is not None:
                det.embedding = emb.tolist()
                det.embedding_source = "insightface_arcface_matched"

        return det

    def _detect_insightface(self, image_bgr: np.ndarray) -> Optional[FaceDetection]:
        if self._insightface_app is None:
            return None
        h, w = image_bgr.shape[:2]
        try:
            faces = self._insightface_app.get(image_bgr)
            if not faces:
                return None
            best_face = None
            best_area = -1
            for f in faces:
                bbox = getattr(f, "bbox", None)
                if bbox is None:
                    continue
                x1, y1, x2, y2 = [int(round(v)) for v in bbox[:4]]
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w - 1, x2), min(h - 1, y2)
                area = bbox_area([x1, y1, x2, y2])
                if area > best_area:
                    best_area = area
                    best_face = f
            if best_face is None:
                return None

            x1, y1, x2, y2 = [int(round(v)) for v in best_face.bbox[:4]]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w - 1, x2), min(h - 1, y2)
            conf = float(getattr(best_face, "det_score", 0.72))
            embedding = self._face_embedding_to_list(best_face)
            return FaceDetection(
                bbox=[x1, y1, x2, y2],
                confidence=clamp01(conf),
                source="insightface_scrfd",
                embedding=embedding,
                embedding_source="insightface_arcface" if embedding is not None else None,
            )
        except Exception:
            return None

    def _embedding_for_bbox(self, image_bgr: np.ndarray, bbox: List[int]) -> Optional[np.ndarray]:
        if self._insightface_app is None:
            return None
        try:
            faces = self._insightface_app.get(image_bgr)
            if not faces:
                return None
            best = None
            best_iou = 0.0
            for f in faces:
                fb = [int(round(v)) for v in f.bbox[:4]]
                score = _iou(bbox, fb)
                if score > best_iou:
                    best_iou = score
                    best = f
            if best is None or best_iou < 0.15:
                return None
            emb = getattr(best, "normed_embedding", None)
            if emb is None:
                emb = getattr(best, "embedding", None)
            if emb is None:
                return None
            return normalize_vector(np.asarray(emb, dtype=np.float32))
        except Exception:
            return None

    @staticmethod
    def _face_embedding_to_list(face) -> Optional[List[float]]:
        emb = getattr(face, "normed_embedding", None)
        if emb is None:
            emb = getattr(face, "embedding", None)
        if emb is None:
            return None
        arr = normalize_vector(np.asarray(emb, dtype=np.float32))
        if arr.size == 0:
            return None
        return [float(v) for v in arr]

    def _detect_mediapipe(self, image_bgr: np.ndarray) -> Optional[FaceDetection]:
        if self._mp_face_detection is None:
            return None
        h, w = image_bgr.shape[:2]
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        try:
            result = self._mp_face_detection.process(rgb)
            detections = getattr(result, "detections", None)
            if not detections:
                return None
            best = None
            best_area = -1
            for d in detections:
                rb = d.location_data.relative_bounding_box
                x1 = int(rb.xmin * w)
                y1 = int(rb.ymin * h)
                x2 = int((rb.xmin + rb.width) * w)
                y2 = int((rb.ymin + rb.height) * h)
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w - 1, x2), min(h - 1, y2)
                area = bbox_area([x1, y1, x2, y2])
                conf = float(d.score[0]) if d.score else 0.5
                if area > best_area:
                    best_area = area
                    best = FaceDetection([x1, y1, x2, y2], clamp01(conf), "mediapipe_face_detection")
            return best
        except Exception:
            return None

    def _detect_haar(self, image_bgr: np.ndarray) -> Optional[FaceDetection]:
        if self._haar is None:
            return None
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        try:
            faces = self._haar.detectMultiScale(gray, scaleFactor=1.08, minNeighbors=4, minSize=(48, 48))
            if faces is None or len(faces) == 0:
                return None
            best = max(faces, key=lambda f: int(f[2]) * int(f[3]))
            x, y, bw, bh = [int(v) for v in best]
            return FaceDetection([x, y, x + bw, y + bh], 0.58, "opencv_haar")
        except Exception:
            return None

    def _center_fallback(self, image_bgr: np.ndarray) -> FaceDetection:
        h, w = image_bgr.shape[:2]
        size = int(min(h, w) * 0.55)
        cx, cy = w // 2, h // 2
        x1 = max(0, cx - size // 2)
        y1 = max(0, cy - int(size * 0.58))
        x2 = min(w - 1, cx + size // 2)
        y2 = min(h - 1, cy + int(size * 0.62))
        return FaceDetection([x1, y1, x2, y2], 0.20, "center_fallback_low_confidence")

    def _get_landmarks(self, image_bgr: np.ndarray, bbox: List[int]) -> Tuple[Optional[List[List[float]]], Optional[str]]:
        if self._mp_face_mesh is not None:
            rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            h, w = image_bgr.shape[:2]
            try:
                result = self._mp_face_mesh.process(rgb)
                if result.multi_face_landmarks:
                    lm = result.multi_face_landmarks[0].landmark
                    return [[float(p.x * w), float(p.y * h), float(p.z)] for p in lm], "mediapipe_face_mesh"
            except Exception:
                pass
        return self._approx_landmarks_from_bbox(bbox), "bbox_approximation"

    @staticmethod
    def _approx_landmarks_from_bbox(bbox: List[int]) -> List[List[float]]:
        """68-ish approximate points on an oval + key facial anchors.

        This is only for fallback visualization and weak geometry estimates; it is
        never treated as strong landmark evidence.
        """
        x1, y1, x2, y2 = [float(v) for v in bbox]
        w, h = x2 - x1, y2 - y1
        cx, cy = x1 + w / 2, y1 + h / 2
        pts: List[List[float]] = []
        for t in np.linspace(0, 2 * np.pi, 32, endpoint=False):
            pts.append([float(cx + np.cos(t) * w * 0.42), float(cy + np.sin(t) * h * 0.48), 0.0])
        anchors = [
            (0.35, 0.40), (0.45, 0.40), (0.55, 0.40), (0.65, 0.40),  # eyes
            (0.50, 0.50), (0.48, 0.58), (0.52, 0.58),                 # nose
            (0.38, 0.70), (0.50, 0.73), (0.62, 0.70),                 # mouth
            (0.50, 0.90),                                             # chin
        ]
        for ax, ay in anchors:
            pts.append([float(x1 + ax * w), float(y1 + ay * h), 0.0])
        return pts


def _iou(a: List[int], b: List[int]) -> float:
    ax1, ay1, ax2, ay2 = [float(v) for v in a]
    bx1, by1, bx2, by2 = [float(v) for v in b]
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0
