"""Generate two simple synthetic videos to sanity-check Agent 3.
This is not a deepfake dataset; it only verifies that temporal anomalies score higher.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

OUT_DIR = Path("samples")
OUT_DIR.mkdir(exist_ok=True)

W, H = 480, 360
FPS = 24
N = 96


def draw_face(frame, cx, cy, radius, color=(210, 180, 145), jitter=0, blur=False):
    face_color = tuple(int(max(0, min(255, c + jitter))) for c in color)
    cv2.circle(frame, (cx, cy), radius, face_color, -1)
    cv2.circle(frame, (cx - radius // 3, cy - radius // 5), 5, (20, 20, 20), -1)
    cv2.circle(frame, (cx + radius // 3, cy - radius // 5), 5, (20, 20, 20), -1)
    cv2.ellipse(frame, (cx, cy + radius // 5), (radius // 3, radius // 7), 0, 0, 180, (40, 40, 40), 2)
    if blur:
        x1, y1 = max(0, cx - radius), max(0, cy - radius)
        x2, y2 = min(W, cx + radius), min(H, cy + radius)
        roi = frame[y1:y2, x1:x2]
        if roi.size:
            frame[y1:y2, x1:x2] = cv2.GaussianBlur(roi, (17, 17), 0)


def write_video(path: Path, manipulated: bool = False):
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, FPS, (W, H))
    for i in range(N):
        frame = np.full((H, W, 3), (35, 42, 55), dtype=np.uint8)
        # Smooth background motion.
        for x in range(0, W, 40):
            cv2.line(frame, (x + (i % 40), 0), (x + (i % 40), H), (50, 58, 70), 1)
        cx = 240 + int(35 * np.sin(i / 18))
        cy = 170 + int(10 * np.sin(i / 27))
        jitter = 0
        blur = False
        if manipulated:
            # Artificial temporal instability: brightness jumps, face shifts,
            # occasional blur. This should score higher.
            if i % 9 in {0, 1}:
                jitter = 45
            if i % 13 == 0:
                cx += 18
            if i % 17 in {0, 1, 2}:
                blur = True
        draw_face(frame, cx, cy, 72, jitter=jitter, blur=blur)
        writer.write(frame)
    writer.release()


if __name__ == "__main__":
    write_video(OUT_DIR / "smooth_real_like.mp4", manipulated=False)
    write_video(OUT_DIR / "flicker_manipulated_like.mp4", manipulated=True)
    print("Generated:")
    print(" - samples/smooth_real_like.mp4")
    print(" - samples/flicker_manipulated_like.mp4")
