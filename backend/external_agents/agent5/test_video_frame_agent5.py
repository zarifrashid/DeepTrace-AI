import json
import cv2
from PIL import Image
from agent5_semantic_inspector import Agent5Config, SemanticContextInspector, KBEntry


def extract_frames(video_path, max_frames=8):
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        total_frames = max_frames

    frame_indices = [
        int(i * total_frames / max_frames)
        for i in range(max_frames)
    ]

    frames = []

    for idx in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()

        if not ok:
            continue

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(frame_rgb).convert("RGB")
        frames.append(pil_img)

    cap.release()
    return frames


with open("models/knowledge_base.json", "r", encoding="utf-8") as f:
    kb = [KBEntry(**r) for r in json.load(f)]

cfg = Agent5Config(enable_ocr=False)

agent = SemanticContextInspector(cfg, knowledge_base=kb)

frames = extract_frames("test_video.mp4", max_frames=8)

print(f"[INFO] Extracted frames: {len(frames)}")

caption = "Old video shared as recent political violence in Bangladesh."

result = agent.analyze(
    frames=frames,
    caption=caption,
    ocr_text=""
)

print(json.dumps(result, indent=2, ensure_ascii=False))