import json
from PIL import Image
from agent5_semantic_inspector import Agent5Config, SemanticContextInspector, KBEntry

print("[WARMUP] Loading knowledge base...")

with open("models/knowledge_base.json", "r", encoding="utf-8") as f:
    kb = [KBEntry(**r) for r in json.load(f)]

print("[WARMUP] Creating Agent 5...")

cfg = Agent5Config(
    enable_ocr=False
)

agent = SemanticContextInspector(cfg, knowledge_base=kb)

print("[WARMUP] Running dummy analysis...")

img = Image.new("RGB", (512, 512), (127, 127, 127))

result = agent.analyze(
    image=img,
    caption="Old photo of a flood reused with a false caption about a recent cyclone.",
    ocr_text="Old photo of a flood reused with a false caption about a recent cyclone."
)

print("[WARMUP] Done.")
print("Score:", result["score"])
print("Flags:", result["evidence"].get("context_flags"))
print("Processing time:", result["evidence"].get("processing_time"))