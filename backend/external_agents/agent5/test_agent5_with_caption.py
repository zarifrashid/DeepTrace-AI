from PIL import Image
from agent5_semantic_inspector import Agent5Config, SemanticContextInspector, _load_kb_cached
import json

cfg = Agent5Config(enable_ocr=False)
agent = SemanticContextInspector(cfg, knowledge_base=_load_kb_cached())

demo_image = Image.new("RGB", (512, 512), (127, 127, 127))

result = agent.analyze(
    image=demo_image,
    caption="Old photo of a flood reused with a false caption about a recent cyclone.",
    ocr_text=None,
)

print(json.dumps(result, indent=2, ensure_ascii=False))
