from __future__ import annotations

from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from agent2 import Agent2LightingPhysics


def create_synthetic_test_image(path: Path) -> None:
    h, w = 360, 480
    y, x = np.mgrid[0:h, 0:w]
    base = np.zeros((h, w, 3), dtype=np.uint8)
    base[..., 0] = np.clip(40 + x / w * 90, 0, 255).astype(np.uint8)
    base[..., 1] = np.clip(60 + y / h * 80, 0, 255).astype(np.uint8)
    base[..., 2] = 120
    # Add a face-like ellipse with a checkerboard artifact patch to test detection.
    cv2.ellipse(base, (w // 2, h // 2), (85, 110), 0, 0, 360, (170, 145, 120), -1)
    for yy in range(h // 2 - 80, h // 2 + 80, 8):
        for xx in range(w // 2 - 70, w // 2 + 70, 8):
            if ((xx + yy) // 8) % 2 == 0:
                base[yy:yy+4, xx:xx+4] = np.clip(base[yy:yy+4, xx:xx+4] + 45, 0, 255)
    cv2.imwrite(str(path), base)


def test_agent2_smoke(tmp_path: Path):
    img_path = tmp_path / "synthetic.jpg"
    out_dir = tmp_path / "out"
    create_synthetic_test_image(img_path)
    agent = Agent2LightingPhysics(max_frames=2)
    result = agent.analyze(img_path, out_dir)
    assert result.agent_name == "lighting_physics"
    assert 0.0 <= result.score <= 1.0
    assert result.verdict in {"SUSPICIOUS", "LOW_SUSPICION", "UNCERTAIN"}
    assert (out_dir / "result.json").exists()
    assert (out_dir / "agent2_overlay.png").exists()


if __name__ == "__main__":
    test_agent2_smoke(Path("outputs/_smoke_test_tmp"))
    print("Smoke test passed.")
