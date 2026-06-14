import json
from PIL import Image
from agent5_semantic_inspector import Agent5Config, SemanticContextInspector, KBEntry

with open("models/knowledge_base.json", "r", encoding="utf-8") as f:
    kb = [KBEntry(**r) for r in json.load(f)]

cfg = Agent5Config(enable_ocr=False)

agent = SemanticContextInspector(cfg, knowledge_base=kb)

img = Image.open("real_test.jpg").convert("RGB")

# Deliberately misleading / unrelated caption
caption = "Old photo of a flood reused with a false caption about a recent cyclone."

result = agent.analyze(
    image=img,
    caption=caption,
    ocr_text=None
)

print(json.dumps(result, indent=2, ensure_ascii=False))
