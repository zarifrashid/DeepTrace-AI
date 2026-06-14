from PIL import Image
import easyocr
import numpy as np

img_path = "bangla_screenshot_test.png"

print("[INFO] Loading image:", img_path)
img = Image.open(img_path).convert("RGB")

print("[INFO] Loading EasyOCR Bangla + English...")
reader = easyocr.Reader(["bn", "en"], gpu=False)

print("[INFO] Running OCR...")
result = reader.readtext(
    np.asarray(img),
    detail=0,
    paragraph=True,
    decoder="beamsearch",
    canvas_size=2560,
    mag_ratio=2.0,
)

print("[OCR RESULT]")
for line in result:
    print(line)