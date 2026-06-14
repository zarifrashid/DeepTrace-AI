from PIL import Image, ImageDraw, ImageFont
import easyocr
import numpy as np

img = Image.new("RGB", (900, 300), "white")
draw = ImageDraw.Draw(img)

font_path = r"C:\Windows\Fonts\arial.ttf"

try:
    font = ImageFont.truetype(font_path, 48)
except:
    font = ImageFont.load_default()

text = "BREAKING NEWS: Old flood photo reused"
draw.text((40, 110), text, fill="black", font=font)

img.save("ocr_test_image.png")

print("[INFO] Test image saved as ocr_test_image.png")
print("[INFO] Loading EasyOCR...")

reader = easyocr.Reader(["en"], gpu=False)

print("[INFO] Running OCR...")
result = reader.readtext(np.asarray(img), detail=0, paragraph=True)

print("[OCR RESULT]")
print(result)