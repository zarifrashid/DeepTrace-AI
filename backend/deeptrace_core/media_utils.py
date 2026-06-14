"""Media utilities: type detection, audio probe, OCR, upload validation."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Optional, Tuple

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
MAX_UPLOAD_BYTES = 200 * 1024 * 1024  # 200 MB


class UnsupportedMediaError(ValueError):
    pass


MAX_FILENAME_LENGTH = 100


def sanitize_filename(name: str) -> str:
    name = Path(name).name  # strip any directory component
    safe = "".join(c for c in name if c.isalnum() or c in ("-", "_", ".", " ")).strip()
    safe = safe.replace(" ", "_")
    if not safe:
        return "upload"

    p = Path(safe)
    stem = p.stem.strip(".")
    suffix = p.suffix

    if not stem:
        # all-dot or empty stem (e.g. "...jpg" -> stem "..") -> generic fallback
        stem = "upload"

    # Cap total filename length (stem + suffix) to a sane bound, e.g. for
    # Windows MAX_PATH safety.
    max_stem_len = max(1, MAX_FILENAME_LENGTH - len(suffix))
    stem = stem[:max_stem_len]

    result = stem + suffix
    return result or "upload"


def detect_media_type(path: str | Path) -> str:
    ext = Path(path).suffix.lower()
    if ext in IMAGE_EXTS:
        return "image"
    if ext in VIDEO_EXTS:
        return "video"
    raise UnsupportedMediaError(f"unsupported extension: {ext or '(none)'}")


def validate_upload(path: str | Path) -> Tuple[str, str]:
    p = Path(path)
    if not p.exists() or not p.is_file():
        raise UnsupportedMediaError("file does not exist")
    size = p.stat().st_size
    if size == 0:
        raise UnsupportedMediaError("empty file")
    if size > MAX_UPLOAD_BYTES:
        raise UnsupportedMediaError(f"file too large ({size} bytes)")
    media_type = detect_media_type(p)
    return media_type, p.suffix.lower()


def _ffprobe_path() -> Optional[str]:
    return shutil.which("ffprobe")


def has_audio_track(path: str | Path) -> bool:
    """
    Best-effort audio detection. Prefers ffprobe; falls back to OpenCV
    (which cannot see audio, so returns False conservatively).
    """
    if detect_media_type_safe(path) != "video":
        return False
    ffprobe = _ffprobe_path()
    if ffprobe:
        try:
            out = subprocess.run(
                [ffprobe, "-loglevel", "error", "-select_streams", "a",
                 "-show_entries", "stream=index", "-of", "csv=p=0", str(path)],
                capture_output=True, text=True, timeout=30,
            )
            return bool(out.stdout.strip())
        except Exception:
            return False
    return False  # no ffprobe -> assume no audio (Agent 4 will be skipped safely)


def detect_media_type_safe(path: str | Path) -> Optional[str]:
    try:
        return detect_media_type(path)
    except UnsupportedMediaError:
        return None


def extract_ocr_text(path: str | Path) -> str:
    """
    Optional OCR. Tries easyocr, then pytesseract; returns "" if neither is
    available. Agent 5 also does its own OCR internally, so this is just a
    convenience pre-pass.
    """
    media_type = detect_media_type_safe(path)
    if media_type is None:
        return ""
    try:
        import cv2  # type: ignore
        if media_type == "video":
            cap = cv2.VideoCapture(str(path))
            ok, frame = cap.read()
            cap.release()
            if not ok:
                return ""
            img = frame
        else:
            img = cv2.imread(str(path))
            if img is None:
                return ""
    except Exception:
        return ""

    # try easyocr
    try:
        import easyocr  # type: ignore
        reader = easyocr.Reader(["en", "bn"], gpu=False, verbose=False)
        lines = reader.readtext(img, detail=0)
        return " ".join(lines).strip()
    except Exception:
        pass
    # try pytesseract
    try:
        import pytesseract  # type: ignore
        from PIL import Image  # type: ignore
        import cv2  # type: ignore
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return pytesseract.image_to_string(Image.fromarray(rgb)).strip()
    except Exception:
        return ""
