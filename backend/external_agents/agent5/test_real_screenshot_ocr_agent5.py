import json
from PIL import Image
from agent5_semantic_inspector import Agent5Config, SemanticContextInspector, KBEntry

with open("models/knowledge_base.json", "r", encoding="utf-8") as f:
    kb = [KBEntry(**r) for r in json.load(f)]

# English OCR first. Bangla OCR test will come later.
cfg = Agent5Config(
    enable_ocr=True,
    ocr_languages=("en",)
)

agent = SemanticContextInspector(cfg, knowledge_base=kb)

img = Image.open("screenshot_test.png").convert("RGB")

caption = "A screenshot containing a news or social media claim."

result = agent.analyze(
    image=img,
    caption=caption,
    ocr_text=None
)

print(json.dumps(result, indent=2, ensure_ascii=False))