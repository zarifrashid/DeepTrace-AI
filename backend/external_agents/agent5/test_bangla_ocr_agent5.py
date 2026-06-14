import json
from PIL import Image, ImageDraw, ImageFont
from agent5_semantic_inspector import Agent5Config, SemanticContextInspector, KBEntry

with open("models/knowledge_base.json", "r", encoding="utf-8") as f:
    kb = [KBEntry(**r) for r in json.load(f)]

# Enable Bangla + English OCR
cfg = Agent5Config(
    enable_ocr=True,
    ocr_languages=("bn", "en")
)

agent = SemanticContextInspector(cfg, knowledge_base=kb)

# Create Bangla text image
img = Image.new("RGB", (1200, 350), "white")
draw = ImageDraw.Draw(img)

font_paths = [
    r"C:\Windows\Fonts\Nirmala.ttf",
    r"C:\Windows\Fonts\NirmalaB.ttf",
    r"C:\Windows\Fonts\Vrinda.ttf",
    r"C:\Windows\Fonts\kalpurush.ttf",
]

font = None
for path in font_paths:
    try:
        font = ImageFont.truetype(path, 42)
        print("[INFO] Using font:", path)
        break
    except:
        pass

if font is None:
    print("[WARN] Bangla font not found. Using default font.")
    font = ImageFont.load_default()

bangla_text = "পুরনো বন্যার ছবি নতুন ঘূর্ণিঝড় বলে ছড়ানো হয়েছে"

draw.text((40, 120), bangla_text, fill="black", font=font)
img.save("bangla_ocr_test.png")

caption = "এই ছবিটি সাম্প্রতিক ঘূর্ণিঝড়ের ক্ষয়ক্ষতি দেখাচ্ছে।"

result = agent.analyze(
    image=img,
    caption=caption,
    ocr_text=None
)

print(json.dumps(result, indent=2, ensure_ascii=False))