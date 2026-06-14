import argparse
from html import parser
import json
import mimetypes
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path


VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".mpeg", ".mpg"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def check_tool_available(tool_name: str) -> bool:
    return shutil.which(tool_name) is not None


def run_command(command: list[str]) -> tuple[bool, str, str]:
    try:
        result = subprocess.run(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )
        return result.returncode == 0, result.stdout, result.stderr
    except Exception as exc:
        return False, "", str(exc)


def ffprobe_metadata(input_path: Path) -> dict:
    command = [
        "ffprobe",
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(input_path),
    ]

    ok, stdout, stderr = run_command(command)

    if not ok:
        raise RuntimeError(f"ffprobe failed: {stderr}")

    return json.loads(stdout)


def parse_metadata(raw_metadata: dict) -> dict:
    streams = raw_metadata.get("streams", [])
    fmt = raw_metadata.get("format", {})

    video_streams = [s for s in streams if s.get("codec_type") == "video"]
    audio_streams = [s for s in streams if s.get("codec_type") == "audio"]

    primary_video = video_streams[0] if video_streams else {}
    primary_audio = audio_streams[0] if audio_streams else {}

    return {
        "format_name": fmt.get("format_name"),
        "duration_seconds": safe_float(fmt.get("duration")),
        "size_bytes": safe_int(fmt.get("size")),
        "bit_rate": safe_int(fmt.get("bit_rate")),
        "has_video": len(video_streams) > 0,
        "has_audio": len(audio_streams) > 0,
        "video": {
            "codec": primary_video.get("codec_name"),
            "width": primary_video.get("width"),
            "height": primary_video.get("height"),
            "fps_raw": primary_video.get("avg_frame_rate"),
            "duration_seconds": safe_float(primary_video.get("duration")),
            "frame_count_raw": primary_video.get("nb_frames"),
        },
        "audio": {
            "codec": primary_audio.get("codec_name") if primary_audio else None,
            "sample_rate": safe_int(primary_audio.get("sample_rate")) if primary_audio else None,
            "channels": primary_audio.get("channels") if primary_audio else None,
            "duration_seconds": safe_float(primary_audio.get("duration")) if primary_audio else None,
        },
    }


def safe_float(value):
    try:
        if value is None:
            return None
        return float(value)
    except Exception:
        return None


def safe_int(value):
    try:
        if value is None:
            return None
        return int(value)
    except Exception:
        return None


def extract_frames(input_path: Path, frames_dir: Path, fps: int, max_frames: int) -> int:
    frames_dir.mkdir(parents=True, exist_ok=True)

    output_pattern = str(frames_dir / "frame_%04d.jpg")

    command = [
        "ffmpeg",
        "-y",
        "-i",
        str(input_path),
        "-vf",
        f"fps={fps}",
        "-vframes",
        str(max_frames),
        "-q:v",
        "2",
        output_pattern,
    ]

    ok, stdout, stderr = run_command(command)

    if not ok:
        raise RuntimeError(f"Frame extraction failed: {stderr}")

    frame_files = sorted(frames_dir.glob("frame_*.jpg"))
    return len(frame_files)


def extract_audio(input_path: Path, audio_output_path: Path) -> bool:
    command = [
        "ffmpeg",
        "-y",
        "-i",
        str(input_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-acodec",
        "pcm_s16le",
        str(audio_output_path),
    ]

    ok, stdout, stderr = run_command(command)

    if not ok:
        return False

    return audio_output_path.exists() and audio_output_path.stat().st_size > 0


def detect_file_type(input_path: Path) -> str:
    suffix = input_path.suffix.lower()

    if suffix in VIDEO_EXTENSIONS:
        return "video"

    if suffix in IMAGE_EXTENSIONS:
        return "image"

    guessed_type, _ = mimetypes.guess_type(str(input_path))

    if guessed_type and guessed_type.startswith("video/"):
        return "video"

    if guessed_type and guessed_type.startswith("image/"):
        return "image"

    return "unknown"


def preprocess_video(input_path: Path, output_root: Path, fps: int, max_frames: int) -> dict:
    started_at = time.time()

    if not check_tool_available("ffmpeg"):
        raise RuntimeError("ffmpeg is not installed or not available in PATH")

    if not check_tool_available("ffprobe"):
        raise RuntimeError("ffprobe is not installed or not available in PATH")

    scan_id = f"scan_{uuid.uuid4().hex[:12]}"
    scan_dir = output_root / scan_id
    frames_dir = scan_dir / "frames"
    audio_path = scan_dir / "audio.wav"
    metadata_path = scan_dir / "metadata.json"
    result_path = scan_dir / "stage1_result.json"

    scan_dir.mkdir(parents=True, exist_ok=True)

    file_type = detect_file_type(input_path)

    base_result = {
        "stage": "stage_1_basic_video_audio_preprocessing",
        "scan_id": scan_id,
        "status": None,
        "created_at": now_iso(),
        "input_path": str(input_path.resolve()),
        "output_dir": str(scan_dir.resolve()),
        "file_type": file_type,
        "applicable": None,
        "reason": None,
        "has_audio": False,
        "audio_path": None,
        "frames_dir": None,
        "frame_count": 0,
        "metadata_path": None,
        "processing_time_seconds": None,
        "error": None,
    }

    if file_type == "image":
        base_result.update(
            {
                "status": "not_applicable",
                "applicable": False,
                "reason": "image_input",
                "processing_time_seconds": round(time.time() - started_at, 3),
            }
        )
        result_path.write_text(json.dumps(base_result, indent=2), encoding="utf-8")
        return base_result

    if file_type != "video":
        base_result.update(
            {
                "status": "failed",
                "applicable": False,
                "reason": "unsupported_file_type",
                "processing_time_seconds": round(time.time() - started_at, 3),
            }
        )
        result_path.write_text(json.dumps(base_result, indent=2), encoding="utf-8")
        return base_result

    try:
        raw_metadata = ffprobe_metadata(input_path)
        metadata = parse_metadata(raw_metadata)

        metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

        if not metadata["has_video"]:
            base_result.update(
                {
                    "status": "failed",
                    "applicable": False,
                    "reason": "no_video_stream",
                    "metadata_path": str(metadata_path.resolve()),
                    "processing_time_seconds": round(time.time() - started_at, 3),
                }
            )
            result_path.write_text(json.dumps(base_result, indent=2), encoding="utf-8")
            return base_result

        frame_count = extract_frames(input_path, frames_dir, fps=fps, max_frames=max_frames)

        if frame_count == 0:
            base_result.update(
                {
                    "status": "failed",
                    "applicable": False,
                    "reason": "no_frames_extracted",
                    "metadata_path": str(metadata_path.resolve()),
                    "processing_time_seconds": round(time.time() - started_at, 3),
                }
            )
            result_path.write_text(json.dumps(base_result, indent=2), encoding="utf-8")
            return base_result

        has_audio = metadata["has_audio"]
        extracted_audio = False

        if has_audio:
            extracted_audio = extract_audio(input_path, audio_path)

        if has_audio and not extracted_audio:
            reason = "audio_stream_found_but_extraction_failed"
        elif not has_audio:
            reason = "no_audio_track"
        else:
            reason = None

        base_result.update(
            {
                "status": "success",
                "applicable": extracted_audio,
                "reason": reason,
                "has_audio": extracted_audio,
                "audio_path": str(audio_path.resolve()) if extracted_audio else None,
                "frames_dir": str(frames_dir.resolve()),
                "frame_count": frame_count,
                "metadata_path": str(metadata_path.resolve()),
                "processing_time_seconds": round(time.time() - started_at, 3),
            }
        )

        result_path.write_text(json.dumps(base_result, indent=2), encoding="utf-8")
        return base_result

    except Exception as exc:
        base_result.update(
            {
                "status": "failed",
                "applicable": False,
                "reason": "preprocessing_error",
                "error": str(exc),
                "processing_time_seconds": round(time.time() - started_at, 3),
            }
        )
        result_path.write_text(json.dumps(base_result, indent=2), encoding="utf-8")
        return base_result


def main():
    parser = argparse.ArgumentParser(description="DeepTrace AV Sync Agent — Stage 1 Preprocessing")
    parser.add_argument("--input", required=True, help="Path to input video or image")
    parser.add_argument("--output", default="outputs", help="Output folder")
    parser.add_argument("--fps", type=int, default=10, help="Frames per second to extract")
    parser.add_argument("--max-frames", type=int, default=600, help="Maximum frames to extract")

    args = parser.parse_args()

    input_path = Path(args.input)
    output_root = Path(args.output)

    if not input_path.exists():
        print("❌ Input file does not exist:", input_path)
        sys.exit(1)

    result = preprocess_video(
        input_path=input_path,
        output_root=output_root,
        fps=args.fps,
        max_frames=args.max_frames,
    )

    print("\n==============================")
    print("DeepTrace AV Sync — Stage 1")
    print("==============================")
    print("Status:", result["status"])
    print("Applicable:", result["applicable"])
    print("Reason:", result["reason"])
    print("Frame count:", result["frame_count"])
    print("Has audio:", result["has_audio"])
    print("Audio path:", result["audio_path"])
    print("Output dir:", result["output_dir"])
    print("Processing time:", result["processing_time_seconds"], "seconds")

    if result["error"]:
        print("Error:", result["error"])

    print("==============================\n")

    if result["status"] == "failed":
        sys.exit(1)


if __name__ == "__main__":
    main()