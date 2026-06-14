import argparse
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np

try:
    import mediapipe as mp
except ImportError:
    mp = None


# MediaPipe FaceMesh key landmarks
# 13 = upper inner lip
# 14 = lower inner lip
# 10 = forehead/top face reference
# 152 = chin/bottom face reference
# 61 = left mouth corner
# 291 = right mouth corner
UPPER_LIP = 13
LOWER_LIP = 14
FACE_TOP = 10
FACE_BOTTOM = 152
MOUTH_LEFT = 61
MOUTH_RIGHT = 291


def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def euclidean_distance(p1, p2) -> float:
    return math.sqrt(
        (p1["x"] - p2["x"]) ** 2 +
        (p1["y"] - p2["y"]) ** 2
    )


def landmark_to_pixel(landmark, width: int, height: int) -> dict:
    return {
        "x": int(landmark.x * width),
        "y": int(landmark.y * height),
        "z": float(landmark.z),
    }


def clamp(value: float, minimum: float, maximum: float) -> float:
    return max(minimum, min(value, maximum))


def analyze_frame(frame_path: Path, frame_index: int, fps: float, debug_dir: Path, face_mesh) -> dict:
    frame = cv2.imread(str(frame_path))

    if frame is None:
        return {
            "frame_index": frame_index,
            "frame_path": str(frame_path),
            "timestamp_seconds": round((frame_index - 1) / fps, 3),
            "face_detected": False,
            "reason": "frame_read_failed",
            "mouth_aperture": None,
            "mouth_open_score": None,
            "mouth_bbox": None,
        }

    height, width = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)

    if not results.multi_face_landmarks:
        return {
            "frame_index": frame_index,
            "frame_path": str(frame_path),
            "timestamp_seconds": round((frame_index - 1) / fps, 3),
            "face_detected": False,
            "reason": "no_face_detected",
            "mouth_aperture": None,
            "mouth_open_score": None,
            "mouth_bbox": None,
        }

    # For Stage 2, use the first detected face.
    # Later we can improve this to choose the largest/most central face.
    face_landmarks = results.multi_face_landmarks[0].landmark

    upper_lip = landmark_to_pixel(face_landmarks[UPPER_LIP], width, height)
    lower_lip = landmark_to_pixel(face_landmarks[LOWER_LIP], width, height)
    face_top = landmark_to_pixel(face_landmarks[FACE_TOP], width, height)
    face_bottom = landmark_to_pixel(face_landmarks[FACE_BOTTOM], width, height)
    mouth_left = landmark_to_pixel(face_landmarks[MOUTH_LEFT], width, height)
    mouth_right = landmark_to_pixel(face_landmarks[MOUTH_RIGHT], width, height)

    lip_distance = euclidean_distance(upper_lip, lower_lip)
    face_height = euclidean_distance(face_top, face_bottom)
    mouth_width = euclidean_distance(mouth_left, mouth_right)

    if face_height <= 0:
        normalized_aperture = 0.0
    else:
        normalized_aperture = lip_distance / face_height

    # This score is only a simple Stage 2 signal.
    # 0.00-0.02 = usually closed/small opening
    # 0.08+ = strong opening
    mouth_open_score = clamp(normalized_aperture / 0.08, 0.0, 1.0)

    x_values = [upper_lip["x"], lower_lip["x"], mouth_left["x"], mouth_right["x"]]
    y_values = [upper_lip["y"], lower_lip["y"], mouth_left["y"], mouth_right["y"]]

    pad = 20
    x1 = clamp(min(x_values) - pad, 0, width - 1)
    y1 = clamp(min(y_values) - pad, 0, height - 1)
    x2 = clamp(max(x_values) + pad, 0, width - 1)
    y2 = clamp(max(y_values) + pad, 0, height - 1)

    mouth_bbox = {
        "x1": int(x1),
        "y1": int(y1),
        "x2": int(x2),
        "y2": int(y2),
    }

    # Debug visualization
    debug_frame = frame.copy()

    cv2.rectangle(
        debug_frame,
        (mouth_bbox["x1"], mouth_bbox["y1"]),
        (mouth_bbox["x2"], mouth_bbox["y2"]),
        (0, 255, 255),
        2,
    )

    cv2.circle(debug_frame, (upper_lip["x"], upper_lip["y"]), 4, (0, 0, 255), -1)
    cv2.circle(debug_frame, (lower_lip["x"], lower_lip["y"]), 4, (255, 0, 0), -1)
    cv2.line(
        debug_frame,
        (upper_lip["x"], upper_lip["y"]),
        (lower_lip["x"], lower_lip["y"]),
        (0, 255, 0),
        2,
    )

    label = f"open={mouth_open_score:.2f}"
    cv2.putText(
        debug_frame,
        label,
        (mouth_bbox["x1"], max(20, mouth_bbox["y1"] - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 255, 255),
        2,
    )

    debug_path = debug_dir / f"debug_frame_{frame_index:04d}.jpg"
    cv2.imwrite(str(debug_path), debug_frame)

    return {
        "frame_index": frame_index,
        "frame_path": str(frame_path),
        "timestamp_seconds": round((frame_index - 1) / fps, 3),
        "face_detected": True,
        "reason": None,
        "mouth_aperture": round(float(normalized_aperture), 6),
        "mouth_open_score": round(float(mouth_open_score), 6),
        "lip_distance_px": round(float(lip_distance), 3),
        "mouth_width_px": round(float(mouth_width), 3),
        "face_height_px": round(float(face_height), 3),
        "mouth_bbox": mouth_bbox,
        "debug_image": str(debug_path),
    }


def summarize_results(frame_results: list[dict]) -> dict:
    total_frames = len(frame_results)
    detected = [r for r in frame_results if r.get("face_detected") is True]
    not_detected = [r for r in frame_results if r.get("face_detected") is False]

    scores = [
        r["mouth_open_score"]
        for r in detected
        if r.get("mouth_open_score") is not None
    ]

    apertures = [
        r["mouth_aperture"]
        for r in detected
        if r.get("mouth_aperture") is not None
    ]

    if scores:
        avg_open_score = float(np.mean(scores))
        max_open_score = float(np.max(scores))
        min_open_score = float(np.min(scores))
        std_open_score = float(np.std(scores))
    else:
        avg_open_score = None
        max_open_score = None
        min_open_score = None
        std_open_score = None

    return {
        "total_frames": total_frames,
        "faces_detected": len(detected),
        "faces_not_detected": len(not_detected),
        "face_detection_rate": round(len(detected) / total_frames, 4) if total_frames else 0,
        "average_mouth_open_score": round(avg_open_score, 6) if avg_open_score is not None else None,
        "max_mouth_open_score": round(max_open_score, 6) if max_open_score is not None else None,
        "min_mouth_open_score": round(min_open_score, 6) if min_open_score is not None else None,
        "std_mouth_open_score": round(std_open_score, 6) if std_open_score is not None else None,
        "average_mouth_aperture": round(float(np.mean(apertures)), 6) if apertures else None,
    }


def run_stage2(scan_dir: Path, fps: float) -> dict:
    started_at = time.time()

    frames_dir = scan_dir / "frames"
    debug_dir = scan_dir / "mouth_debug"
    output_path = scan_dir / "mouth_analysis.json"

    debug_dir.mkdir(parents=True, exist_ok=True)

    base_result = {
        "stage": "stage_2_face_and_mouth_region_extraction",
        "status": None,
        "created_at": now_iso(),
        "scan_dir": str(scan_dir.resolve()),
        "frames_dir": str(frames_dir.resolve()),
        "debug_dir": str(debug_dir.resolve()),
        "output_path": str(output_path.resolve()),
        "fps_assumed": fps,
        "summary": None,
        "frames": [],
        "processing_time_seconds": None,
        "error": None,
    }

    if mp is None:
        base_result.update(
            {
                "status": "failed",
                "reason": "mediapipe_not_installed",
                "error": "mediapipe_not_installed",
                "processing_time_seconds": round(time.time() - started_at, 3),
            }
        )
        output_path.write_text(json.dumps(base_result, indent=2), encoding="utf-8")
        return base_result

    if not frames_dir.exists():
        base_result.update(
            {
                "status": "failed",
                "error": "frames_dir_not_found",
                "processing_time_seconds": round(time.time() - started_at, 3),
            }
        )
        output_path.write_text(json.dumps(base_result, indent=2), encoding="utf-8")
        return base_result

    frame_files = sorted(frames_dir.glob("frame_*.jpg"))

    if not frame_files:
        base_result.update(
            {
                "status": "failed",
                "error": "no_frame_files_found",
                "processing_time_seconds": round(time.time() - started_at, 3),
            }
        )
        output_path.write_text(json.dumps(base_result, indent=2), encoding="utf-8")
        return base_result

    mp_face_mesh = mp.solutions.face_mesh

    with mp_face_mesh.FaceMesh(
        static_image_mode=True,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
    ) as face_mesh:
        frame_results = []

        for idx, frame_path in enumerate(frame_files, start=1):
            result = analyze_frame(
                frame_path=frame_path,
                frame_index=idx,
                fps=fps,
                debug_dir=debug_dir,
                face_mesh=face_mesh,
            )
            frame_results.append(result)

    summary = summarize_results(frame_results)

    base_result.update(
        {
            "status": "success",
            "summary": summary,
            "frames": frame_results,
            "processing_time_seconds": round(time.time() - started_at, 3),
        }
    )

    output_path.write_text(json.dumps(base_result, indent=2), encoding="utf-8")
    return base_result


def main():
    parser = argparse.ArgumentParser(description="DeepTrace AV Sync Agent — Stage 2 Mouth Extraction")
    parser.add_argument("--scan-dir", required=True, help="Path to Stage 1 scan folder inside outputs")
    parser.add_argument("--fps", type=float, default=10.0, help="FPS used in Stage 1 frame extraction")

    args = parser.parse_args()

    scan_dir = Path(args.scan_dir)

    if not scan_dir.exists():
        print("❌ Scan directory does not exist:", scan_dir)
        raise SystemExit(1)

    result = run_stage2(scan_dir=scan_dir, fps=args.fps)

    print("\n==============================")
    print("DeepTrace AV Sync — Stage 2")
    print("==============================")
    print("Status:", result["status"])
    print("Scan dir:", result["scan_dir"])
    print("Frames dir:", result["frames_dir"])

    if result["summary"]:
        print("Total frames:", result["summary"]["total_frames"])
        print("Faces detected:", result["summary"]["faces_detected"])
        print("Face detection rate:", result["summary"]["face_detection_rate"])
        print("Average mouth open score:", result["summary"]["average_mouth_open_score"])
        print("Max mouth open score:", result["summary"]["max_mouth_open_score"])

    print("Output:", result["output_path"])
    print("Debug images:", result["debug_dir"])
    print("Processing time:", result["processing_time_seconds"], "seconds")

    if result["error"]:
        print("Error:", result["error"])

    print("==============================\n")

    if result["status"] == "failed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()