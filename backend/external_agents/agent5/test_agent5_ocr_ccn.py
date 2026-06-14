from PIL import Image, ImageDraw, ImageFont
from agent5_semantic_inspector import Agent5Config, SemanticContextInspector
import json

cfg = Agent5Config(
    enable_ocr=False  # OCR already tested; here we pass OCR text directly
)

agent = SemanticContextInspector(cfg)

# Create a simple test image
img = Image.new("RGB", (900, 300), "white")
draw = ImageDraw.Draw(img)

try:
    font = ImageFont.truetype(r"C:\Windows\Fonts\arial.ttf", 42)
except:
    font = ImageFont.load_default()

draw.text((40, 100), "BREAKING NEWS: Old flood photo reused", fill="black", font=font)
img.save("agent5_ocr_ccn_test.png")

# Caption and OCR text intentionally point to suspicious/misleading context
caption = "This photo shows a recent cyclone disaster today."
ocr_text = "Old photo of a flood reused with a false caption about a recent cyclone."

result = agent.analyze(
    image=img,
    caption=caption,
    ocr_text=ocr_text
)

print(json.dumps(result, indent=2, ensure_ascii=False))