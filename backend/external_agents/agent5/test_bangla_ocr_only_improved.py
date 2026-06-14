from PIL import Image, ImageDraw, ImageFont
import easyocr
import numpy as np
import os

font_candidates = [
    r"C:\Windows\Fonts\Nirmala.ttf",
    r"C:\Windows\Fonts\NirmalaB.ttf",
    r"C:\Windows\Fonts\Vrinda.ttf",
]

font_path = None
for p in font_candidates:
    if os.path.exists(p):
        font_path = p
        break

if font_path is None:
    raise FileNotFoundError(
        "No Bangla-supported font found. Install Noto Sans Bengali or use a real Bangla screenshot."
    )

print("[INFO] Using font:", font_path)

img = Image.new("RGB", (1600, 500), "white")
draw = ImageDraw.Draw(img)

font = ImageFont.truetype(font_path, 64)

line1 = "পুরনো বন্যার ছবি"
line2 = "নতুন ঘূর্ণিঝড় বলে ছড়ানো হয়েছে"

draw.text((60, 120), line1, fill="black", font=font)
draw.text((60, 240), line2, fill="black", font=font)

img.save("bangla_ocr_improved.png")
print("[INFO] Saved bangla_ocr_improved.png")
print("[INFO] Open this image and visually check the Bangla text looks correct.")

reader = easyocr.Reader(["bn"], gpu=False)

result = reader.readtext(
    np.asarray(img),
    detail=0,
    paragraph=False,
    decoder="beamsearch",
    canvas_size=2560,
    mag_ratio=2.0,
)

print("[OCR RESULT]")
print(result)