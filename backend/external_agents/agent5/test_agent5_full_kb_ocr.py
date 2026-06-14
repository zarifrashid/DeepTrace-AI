from PIL import Image, ImageDraw, ImageFont
from io import BytesIO
from agent5_semantic_inspector import run_agent5
import json

# Create test image
img = Image.new("RGB", (900, 300), "white")
draw = ImageDraw.Draw(img)

try:
    font = ImageFont.truetype(r"C:\Windows\Fonts\arial.ttf", 42)
except:
    font = ImageFont.load_default()

draw.text((40, 100), "BREAKING NEWS: Old flood photo reused", fill="black", font=font)
img.save("agent5_full_kb_ocr_test.png")

# Convert image to bytes because run_agent5 uses the production payload format
buf = BytesIO()
img.save(buf, format="PNG")
image_bytes = buf.getvalue()

payload = {
    "image_bytes": image_bytes,
    "frames_bytes": None,
    "caption": "This photo shows a recent cyclone disaster today.",
    "ocr_text": "Old photo of a flood reused with a false caption about a recent cyclone.",
    "event_date": None
}

result = run_agent5(payload)

print(json.dumps(result, indent=2, ensure_ascii=False))