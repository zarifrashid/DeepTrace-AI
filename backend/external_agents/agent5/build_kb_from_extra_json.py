import json
from build_knowledge_base import build_knowledge_base, SEED_RECORDS

EXTRA_PATH = "kb_records_extra.json"

with open(EXTRA_PATH, "r", encoding="utf-8") as f:
    extra_records = json.load(f)

all_records = SEED_RECORDS + extra_records

# Remove duplicate IDs
seen = set()
deduped = []
for r in all_records:
    if r["id"] not in seen:
        deduped.append(r)
        seen.add(r["id"])

print(f"[INFO] Base seed records: {len(SEED_RECORDS)}")
print(f"[INFO] Extra records: {len(extra_records)}")
print(f"[INFO] Total deduped records: {len(deduped)}")

build_knowledge_base(deduped, out_path="models/knowledge_base.json")