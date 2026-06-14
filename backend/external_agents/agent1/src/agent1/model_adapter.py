from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np

from .utils import clamp01, crop_bbox


class LearnedForgeryAdapter:
    """Optional ONNX learned face-forgery detector interface.

    Agent 1 can run without this model, but for highest-quality standalone
    prediction you should place a real trained face-forgery ONNX model at:

        models/face_forgery.onnx

    Expected model behavior:
      - Input: RGB face crop, batch dimension, commonly NCHW 1x3x224x224.
      - Output: either a single fake logit/probability or two-class logits.

    The adapter is intentionally defensive: if the model is absent or fails,
    Agent 1 continues using the heuristic facial-forensic score and reports
    learned_adapter_available=false.
    """

    def __init__(self, model_path: str | Path | None = None):
        root = Path(__file__).resolve().parents[2]
        self.model_path = Path(model_path) if model_path else root / "models" / "face_forgery.onnx"
        self.session = None
        self.input_name: Optional[str] = None
        self.input_shape = None
        self.output_is_probability: Optional[bool] = None
        self.error: Optional[str] = None
        self.provider: Optional[str] = None
        self.model_sha256: Optional[str] = None
        self._load()

    @property
    def available(self) -> bool:
        return self.session is not None

    def status(self) -> dict:
        return {
            "available": bool(self.available),
            "model_path": str(self.model_path),
            "model_sha256": self.model_sha256,
            "provider": self.provider,
            "error": self.error,
        }

    def _load(self) -> None:
        if not self.model_path.exists():
            self.error = "No ONNX face-forgery model found. Place one at models/face_forgery.onnx."
            return

        # #80: record a content hash of the model file at load time so the loaded
        # model's identity is observable/traceable (no full signature verification).
        try:
            self.model_sha256 = _sha256_of_file(self.model_path)
        except Exception as exc:  # pragma: no cover - filesystem edge cases
            self.model_sha256 = None
            self.error = f"Failed to hash ONNX model file: {exc}"
            return

        try:
            import onnxruntime as ort
        except ImportError as exc:
            self.session = None
            self.error = f"onnxruntime not installed: {exc}"
            return

        try:
            providers = ["CPUExecutionProvider"]
            self.session = ort.InferenceSession(str(self.model_path), providers=providers)
            inp = self.session.get_inputs()[0]
            self.input_name = inp.name
            self.input_shape = inp.shape
            self.provider = ",".join(self.session.get_providers())

            # #31: determine at load time (instead of guessing at runtime from value
            # ranges) whether the model's output represents already-normalized
            # probabilities. We inspect the output metadata; if it doesn't
            # disambiguate this (ONNX shape/name metadata rarely encodes whether
            # values are post-softmax), fall back to a documented runtime heuristic
            # in _postprocess with a tightened tolerance.
            outputs_meta = self.session.get_outputs()
            self.output_is_probability = _infer_output_is_probability(outputs_meta)
        except Exception as exc:  # pragma: no cover - depends on optional runtime/model
            self.session = None
            self.error = f"Failed to load ONNX learned detector: {exc}"

    def predict(self, image_bgr: np.ndarray, bbox) -> Tuple[Optional[float], Optional[str]]:
        if self.session is None or self.input_name is None:
            return None, self.error
        try:
            face = crop_bbox(image_bgr, bbox, pad_ratio=0.12)
            if face.size == 0:
                return None, "empty face crop"
            arr = self._preprocess(face)

            # #64: validate the preprocessed array against the model's declared
            # input shape so a mismatched ONNX model fails with a clear,
            # actionable error instead of a generic "inference failed".
            shape_error = self._validate_input_shape(arr)
            if shape_error:
                return None, shape_error

            outputs = self.session.run(None, {self.input_name: arr})
            score = self._postprocess(outputs[0])
            return clamp01(score), None
        except Exception as exc:  # pragma: no cover - depends on optional model shape
            return None, f"ONNX learned detector inference failed: {exc}"

    def _validate_input_shape(self, arr: np.ndarray) -> Optional[str]:
        expected = self.input_shape
        if not expected:
            return None
        if len(expected) != arr.ndim:
            return (
                f"incompatible input shape: model expects rank {len(expected)} "
                f"{tuple(expected)}, got rank {arr.ndim} {arr.shape}"
            )
        for exp_dim, actual_dim in zip(expected, arr.shape):
            # ONNX dynamic dimensions are reported as strings (symbolic names) or
            # non-positive ints; only compare statically-known positive dims.
            if isinstance(exp_dim, int) and exp_dim > 0 and exp_dim != actual_dim:
                return (
                    f"incompatible input shape: model expects {tuple(expected)}, "
                    f"got {arr.shape}"
                )
        return None

    def _preprocess(self, face_bgr: np.ndarray) -> np.ndarray:
        face = cv2.resize(face_bgr, (224, 224), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(face, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        rgb = (rgb - mean) / std
        nchw = np.transpose(rgb, (2, 0, 1))[None, ...].astype(np.float32)
        return nchw

    def _postprocess(self, out: np.ndarray) -> float:
        arr = np.asarray(out, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return 0.0
        if arr.size == 1:
            x = float(arr[0])
            if 0.0 <= x <= 1.0:
                return x
            return float(1.0 / (1.0 + np.exp(-x)))

        # #31: prefer the load-time determination of whether this output is
        # already a probability distribution (from ONNX output metadata) over
        # guessing from value ranges at runtime.
        if self.output_is_probability is True:
            return float(arr[1] if arr.size > 1 else arr[0])
        if self.output_is_probability is False:
            exp = np.exp(arr - np.max(arr))
            prob = exp / (np.sum(exp) + 1e-8)
            return float(prob[1] if prob.size > 1 else prob[0])

        # Fallback (output_is_probability is None, i.e. ONNX metadata didn't
        # disambiguate this at load time): use a tightened runtime heuristic.
        # Note this can still misclassify raw logits that happen to sum near 1.0;
        # it is a last resort, not a substitute for the load-time check above.
        if np.all(arr >= 0) and abs(float(np.sum(arr)) - 1.0) < 0.01:
            return float(arr[1] if arr.size > 1 else arr[0])
        exp = np.exp(arr - np.max(arr))
        prob = exp / (np.sum(exp) + 1e-8)
        return float(prob[1] if prob.size > 1 else prob[0])


def _infer_output_is_probability(outputs_meta) -> Optional[bool]:
    """Best-effort load-time determination of whether an ONNX model's output is
    already a probability distribution (e.g. produced by a trailing Softmax node).

    ONNX `ValueInfoProto` metadata (shape/type/name) does not directly encode
    whether the values are pre- or post-softmax. We use the output name as a
    weak signal (common conventions like "probabilities"/"softmax" vs
    "logits"); if nothing disambiguates it, return None so callers fall back to
    a runtime heuristic.
    """
    try:
        if not outputs_meta:
            return None
        name = (outputs_meta[0].name or "").lower()
        if any(key in name for key in ("prob", "softmax", "score")):
            return True
        if any(key in name for key in ("logit", "logits")):
            return False
    except Exception:  # pragma: no cover - defensive against unexpected metadata shapes
        return None
    return None


def _sha256_of_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()
