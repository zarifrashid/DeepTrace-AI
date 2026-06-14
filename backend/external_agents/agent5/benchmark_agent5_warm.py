import json
import time
from PIL import Image, ImageDraw, ImageFont
from agent5_semantic_inspector import Agent5Config, SemanticContextInspector, KBEntry

# Load KB manually so the agent uses it in the same process
with open("models/knowledge_base.json", "r", encoding="utf-8") as f:
    kb = [KBEntry(**r) for r in json.load(f)]

cfg = Agent5Config(enable_ocr=False)
agent = SemanticContextInspector(cfg, knowledge_base=kb)

# Create test image
img = Image.new("RGB", (900, 300), "white")
draw = ImageDraw.Draw(img)

try:
    font = ImageFont.truetype(r"C:\Windows\Fonts\arial.ttf", 42)
except:
    font = ImageFont.load_default()

draw.text((40, 100), "BREAKING NEWS: Old flood photo reused", fill="black", font=font)

caption = "This photo shows a recent cyclone disaster today."
ocr_text = "Old photo of a flood reused with a false caption about a recent cyclone."

for run_no in [1, 2]:
    t0 = time.time()
    result = agent.analyze(
        image=img,
        caption=caption,
        ocr_text=ocr_text
    )
    elapsed = time.time() - t0

    print(f"\n===== RUN {run_no} =====")
    print(f"Wall time: {elapsed:.3f} sec")
    print(f"Reported processing_time: {result['evidence'].get('processing_time')}")
    print(f"Score: {result['score']}")
    print(f"Flags: {result['evidence'].get('context_flags')}")
    print(f"Matched: {result['evidence'].get('provenance', {}).get('matched')}")