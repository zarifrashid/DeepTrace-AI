"""
DeepTrace integration test / smoke script.

Run from the backend dir:
    PYTHONPATH=. python scripts/test_integrated_pipeline.py

It generates synthetic media (no external assets needed), runs the orchestrator,
and asserts the integration contract: all five agents present, scores in range,
failed agents excluded from fusion, NOT_APPLICABLE visible, bilingual reports.
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import cv2  # noqa: E402

from deeptrace_core import orchestrator, schemas, fusion as fusion_mod  # noqa: E402


def _make_image(path: str) -> None:
    img = np.full((480, 480, 3), 200, np.uint8)
    cv2.circle(img, (240, 240), 140, (180, 160, 150), -1)
    cv2.circle(img, (200, 210), 16, (255, 255, 255), -1)
    cv2.circle(img, (280, 210), 16, (255, 255, 255), -1)
    cv2.imwrite(path, img)


def _make_blank_image(path: str) -> None:
    cv2.imwrite(path, np.full((300, 300, 3), 127, np.uint8))  # no face


def _make_video(path: str, frames: int = 24) -> None:
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 10, (480, 480))
    base = np.full((480, 480, 3), 200, np.uint8)
    cv2.circle(base, (240, 240), 140, (180, 160, 150), -1)
    for _ in range(frames):
        vw.write(base.copy())
    vw.release()


def _assert(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)
    print(f"  PASS: {msg}")


def check_contract(res: dict, label: str) -> None:
    print(f"\n[{label}] verdict={res['verdict']} score={res['fusion_score']}")
    _assert("verdict" in res and res["verdict"] in schemas.VERDICTS, "final verdict valid")
    _assert(0.0 <= res["confidence"] <= 1.0, "confidence in [0,1]")
    _assert(0.0 <= res["uncertainty"] <= 1.0, "uncertainty in [0,1]")
    _assert(set(res["agent_results"].keys()) == set(schemas.ALL_AGENT_IDS), "all five agents present")
    for aid, r in res["agent_results"].items():
        _assert(not schemas.validate(r), f"{aid} passes schema validation")
        if r.get("error") is not None:
            _assert(not r["usable_for_fusion"], f"{aid} failed -> excluded from fusion")
        if not r.get("applicable"):
            _assert(not r["usable_for_fusion"], f"{aid} not-applicable -> excluded from fusion")
    _assert(bool(res["report_en"]), "report_en present")
    _assert(bool(res["report_bn"]), "report_bn present")


def test_fusion_fallback_report() -> None:
    """Force a fusion with only weak agents -> must be conservative (UNCERTAIN)."""
    agents = []
    for aid in schemas.ALL_AGENT_IDS:
        r = schemas.blank_result(aid)
        if aid == "agent_1":
            r.update({"score": 0.62, "confidence": 0.4, "uncertainty": 0.5,
                      "verdict": "UNCERTAIN", "status": "completed",
                      "usable_for_fusion": True, "model_backend": "real"})
        else:
            r.update({"status": "not_applicable", "verdict": "NOT_APPLICABLE",
                      "applicable": False, "usable_for_fusion": False})
        agents.append(r)
    fr = fusion_mod.fuse_agent_results(agents, "image", False)
    _assert(fr["verdict"] in ("UNCERTAIN", "AUTHENTIC"),
            "single weak agent does not produce MANIPULATED")


def main() -> int:
    tmp = tempfile.mkdtemp(prefix="deeptrace_test_")
    img = os.path.join(tmp, "face.png")
    blank = os.path.join(tmp, "blank.png")
    vid = os.path.join(tmp, "clip.mp4")
    bad = os.path.join(tmp, "bad.xyz")
    _make_image(img); _make_blank_image(blank); _make_video(vid)
    Path(bad).write_bytes(b"not a real media file")

    print("== Test 1: image input ==")
    check_contract(orchestrator.analyze_media(img), "image")

    print("== Test 2: video (no audio) ==")
    check_contract(orchestrator.analyze_media(vid), "video_noaudio")

    print("== Test 3: no-face image ==")
    res = orchestrator.analyze_media(blank)
    check_contract(res, "no_face")

    print("== Test 4: corrupted/unsupported file ==")
    res = orchestrator.analyze_media(bad)
    _assert("error" in res or res.get("verdict") == "NOT_APPLICABLE",
            "unsupported file returns clean error, no crash")

    print("== Test 5: demo mode ==")
    demo = orchestrator.demo_result()
    _assert(demo["demo_mode"] is True, "demo clearly labeled")
    _assert(bool(demo["report_en"]) and bool(demo["report_bn"]), "demo bilingual report")

    print("== Test 6: conservative fusion ==")
    test_fusion_fallback_report()

    print("\nALL INTEGRATION CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
