import json
import time
from datetime import datetime
from PIL import Image
from agent5_semantic_inspector import Agent5Config, SemanticContextInspector, KBEntry


def compact_result(name, result, elapsed):
    return {
        "case": name,
        "score": result["score"],
        "applicable": result["applicable"],
        "flags": result["evidence"].get("context_flags"),
        "matched_kb": result["evidence"].get("provenance", {}).get("matched"),
        "best_kb_match": result["evidence"].get("sbert_match"),
        "ocr_text_preview": (result["evidence"].get("ocr_text") or "")[:300],
        "sub_scores": result["evidence"].get("sub_scores"),
        "processing_time": result["evidence"].get("processing_time"),
        "wall_time": round(elapsed, 3),
        "explanations": result["evidence"].get("explanations", []),
    }


with open("models/knowledge_base.json", "r", encoding="utf-8") as f:
    kb = [KBEntry(**r) for r in json.load(f)]

cfg = Agent5Config(
    enable_ocr=True,
    ocr_languages=("bn", "en")
)

agent = SemanticContextInspector(cfg, knowledge_base=kb)

results = []

img_real = Image.open("real_test.jpg").convert("RGB")

t0 = time.time()
r1 = agent.analyze(
    image=img_real,
    caption="A football player holding a number 10 Barcelona jersey in a stadium.",
    ocr_text=""
)
results.append(compact_result("Real image with correct caption", r1, time.time() - t0))

t0 = time.time()
r2 = agent.analyze(
    image=img_real,
    caption="Old photo of a flood reused with a false caption about a recent cyclone.",
    ocr_text=""
)
results.append(compact_result("Real image with known-false misleading caption", r2, time.time() - t0))

img_bn = Image.open("bangla_screenshot_test.png").convert("RGB")

t0 = time.time()
r3 = agent.analyze(
    image=img_bn,
    caption="বাংলা সংবাদ ওয়েবসাইটের একটি স্ক্রিনশট।",
    ocr_text=None
)
results.append(compact_result("Bangla screenshot OCR and semantic extraction", r3, time.time() - t0))

report = {
    "agent": "Agent 5 — Semantic Context Inspector",
    "project": "DeepTrace AI",
    "team": "500 Idea Server Error",
    "validation_time": datetime.now().isoformat(),
    "knowledge_base_records": len(kb),
    "status": "STANDALONE_DEMO_READY",
    "cases": results,
    "summary": {
        "case_1_expected": "Low suspicion for real image with correct caption",
        "case_2_expected": "High suspicion for known-false misleading caption",
        "case_3_expected": "Bangla OCR text extraction from real screenshot",
    }
}

out_path = "agent5_validation_report.json"

with open(out_path, "w", encoding="utf-8") as f:
    json.dump(report, f, indent=2, ensure_ascii=False)

print(f"[OK] Saved validation report -> {out_path}")
print("[OK] Agent 5 standalone validation complete.")