import json
import time
from PIL import Image
from agent5_semantic_inspector import Agent5Config, SemanticContextInspector, KBEntry


def print_case(title, result, elapsed):
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)
    print("Score:", result["score"])
    print("Applicable:", result["applicable"])
    print("Flags:", result["evidence"].get("context_flags"))
    print("Matched KB:", result["evidence"].get("provenance", {}).get("matched"))
    print("Best KB Match:", result["evidence"].get("sbert_match"))
    print("OCR Text:", result["evidence"].get("ocr_text"))
    print("Processing Time:", result["evidence"].get("processing_time"))
    print("Wall Time:", round(elapsed, 3))
    print("\nExplanations:")
    for e in result["evidence"].get("explanations", []):
        print("-", e)


with open("models/knowledge_base.json", "r", encoding="utf-8") as f:
    kb = [KBEntry(**r) for r in json.load(f)]


# Use ONE OCR-enabled agent for all cases.
# For Case 1 and Case 2, we pass ocr_text="" so OCR does not run.
# For Case 3, we pass ocr_text=None so OCR runs automatically.
cfg = Agent5Config(
    enable_ocr=True,
    ocr_languages=("bn", "en")
)

agent = SemanticContextInspector(cfg, knowledge_base=kb)


# CASE 1 — Real image + correct caption
img_real = Image.open("real_test.jpg").convert("RGB")

caption_correct = "A football player holding a number 10 Barcelona jersey in a stadium."

t0 = time.time()
result1 = agent.analyze(
    image=img_real,
    caption=caption_correct,
    ocr_text=""   # skip OCR for this case
)
print_case("CASE 1: Real image with correct caption", result1, time.time() - t0)


# CASE 2 — Same real image + misleading known-false caption
caption_false = "Old photo of a flood reused with a false caption about a recent cyclone."

t0 = time.time()
result2 = agent.analyze(
    image=img_real,
    caption=caption_false,
    ocr_text=""   # skip OCR for this case
)
print_case("CASE 2: Real image reused with misleading known-false caption", result2, time.time() - t0)


# CASE 3 — Bangla screenshot OCR
img_bn = Image.open("bangla_screenshot_test.png").convert("RGB")

caption_bn = "বাংলা সংবাদ ওয়েবসাইটের একটি স্ক্রিনশট।"

t0 = time.time()
result3 = agent.analyze(
    image=img_bn,
    caption=caption_bn,
    ocr_text=None   # run OCR automatically
)
print_case("CASE 3: Bangla screenshot OCR and semantic context extraction", result3, time.time() - t0)


print("\n" + "=" * 80)
print("FINAL AGENT 5 DEMO SUMMARY")
print("=" * 80)
print("Case 1: Real image with correct caption should be low suspicion.")
print("Case 2: Same real image with known-false caption should become high suspicion.")
print("Case 3: Bangla screenshot should show extracted Bangla OCR text.")