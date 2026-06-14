import json
from PIL import Image
from agent5_semantic_inspector import Agent5Config, SemanticContextInspector, KBEntry

# Load knowledge base
with open("models/knowledge_base.json", "r", encoding="utf-8") as f:
    kb = [KBEntry(**r) for r in json.load(f)]

# Disable OCR for normal photo test
cfg = Agent5Config(enable_ocr=False)

agent = SemanticContextInspector(cfg, knowledge_base=kb)

img = Image.open("real_test.jpg").convert("RGB")

# Test caption. First use a normal caption for your image.
caption =caption = "A football player holding a number 10 Barcelona jersey in a stadium."
result = agent.analyze(
    image=img,
    caption=caption,
    ocr_text=None
)

print(json.dumps(result, indent=2, ensure_ascii=False))