# DeepTrace AI — Agent 5 Semantic Context Inspector

## Status

Standalone Agent 5 module is demo-ready.

This module has been tested independently before integration with the main DeepTrace AI system.

---

## Project

**Project Name:** DeepTrace AI  
**Team:** 500 Idea Server Error  
**Agent:** Agent 5 — Semantic Context Inspector  
**Agent Key:** `semantic_context`  
**Version:** `1.0.0`

---

## Purpose of Agent 5

Agent 5 analyzes the **semantic and contextual truthfulness** of an image, screenshot, or video.

Agents 1–4 mainly inspect the media itself:

- face geometry
- lighting physics
- temporal consistency
- audio-visual sync

Agent 5 checks the surrounding **meaning and claim**:

> Does the caption, screenshot text, or claim match the actual media context?

This is important because many misinformation posts use real images or real videos with false captions.

Example:

A real old flood photo may be shared as:

> “Recent cyclone damage in Bangladesh today.”

The image itself may be real, but the context is false.  
Agent 5 is designed to catch this type of misleading media.

---

## What Agent 5 Detects

Agent 5 can detect or support detection of:

- Image-caption mismatch
- Known false or misleading claim retrieval
- Reused media with false context
- Synthetic-image prompt signature
- Screenshot/news/post text extraction using OCR
- Bangla + English OCR extraction
- Video-context analysis through sampled frames
- Knowledge-base match against fact-check style records

---

## Core Sub-Detectors

Agent 5 uses five semantic/contextual sub-detectors.

### 1. CIC — Caption Image Coherence

Checks whether the caption actually describes the image.

Example:

Image: football player holding a jersey  
Caption: old flood photo reused as cyclone damage

This should produce semantic mismatch or at least low caption-image coherence.

Current calibration is conservative to avoid false positives.  
Low caption-image similarity alone is not treated as decisive unless stronger evidence exists.

---

### 2. ZSS — Zero-Shot Synthetic Signature

Checks whether the image aligns more with prompts like:

- real photograph
- authentic photo
- AI-generated image
- deepfake
- synthetic image
- diffusion generated image

This is a support signal only.  
It is not used as the main proof.

---

### 3. MPR — Multimodal Provenance Retrieval

This is one of the strongest parts.

It checks whether the caption, OCR text, or media context matches a known fact-check style record in the local knowledge base.

Current KB file:

```text
models/knowledge_base.json
```

Current KB size:

```text
30 seed-style records
```

If Agent 5 finds a strong match to a false, misleading, or synthetic claim, it raises the score strongly.

---

### 4. CCAD — Contextual Coherence Anomaly Detection

This is the research/novel component.

It compares the image-caption relationship against a reference manifold of authentic news image-caption pairs.

Current status:

```text
CCAD is currently skipped.
```

Reason:

```text
models/ccad_reference.npz is not built yet.
```

To enable CCAD later, collect at least 300 authentic image-caption news pairs.  
1000+ pairs would be better.

---

### 5. CCN — Claim Consistency via OCR + NLI

Checks whether OCR text inside the image contradicts or supports the caption.

Useful for:

- fake news screenshots
- edited headline screenshots
- Bangla/English social media posts
- fabricated notices
- manipulated claim cards

---

## Main Integration Entrypoint

Use this file for integration:

```text
agent5_adapter.py
```

Import:

```python
from agent5_adapter import analyze_image_file, analyze_video_file
```

---

## Image Analysis Example

```python
from agent5_adapter import analyze_image_file

result = analyze_image_file(
    image_path="real_test.jpg",
    caption="A football player holding a number 10 Barcelona jersey in a stadium.",
    ocr_text=""
)

print(result)
```

Expected result:

```text
verdict: LOW_RISK
score: around 0.24
context_flags: []
```

---

## Video Analysis Example

```python
from agent5_adapter import analyze_video_file

result = analyze_video_file(
    video_path="test_video.mp4",
    caption="Old video shared as recent political violence in Bangladesh.",
    ocr_text=""
)

print(result)
```

Expected result:

```text
verdict: SUSPICIOUS
score: 0.8
frames_analyzed: 8
context_flags: ["matches_known_misinformation"]
```

---

## Important Video Note

Agent 5 does **not** detect video motion manipulation by itself.

For videos, Agent 5 does this:

```text
video → sample frames → select/analyze frame context → compare with caption/OCR/KB
```

Agent 3 handles temporal/video manipulation.

Agent 5 handles semantic/contextual misinformation.

---

## Output Schema

Agent 5 adapter returns this normalized structure:

```json
{
  "agent_name": "semantic_context",
  "version": "1.0.0",
  "media_type": "image/video",
  "score": 0.0,
  "verdict": "LOW_RISK/UNCERTAIN/SUSPICIOUS",
  "confidence": 0.0,
  "uncertainty": 0.0,
  "applicable": true,
  "evidence": {}
}
```

---

## Verdict Rules

Current adapter verdict mapping:

```text
score >= 0.70 → SUSPICIOUS
score >= 0.40 → UNCERTAIN
score < 0.40  → LOW_RISK
```

---

## Tested Demo Cases

### Case 1 — Real image with correct caption

Input:

```text
real_test.jpg
```

Caption:

```text
A football player holding a number 10 Barcelona jersey in a stadium.
```

Result:

```text
Score: around 0.2393
Verdict: LOW_RISK
Flags: []
Matched KB: False
```

Meaning:

The image and caption are not flagged as suspicious.

---

### Case 2 — Same real image with misleading known-false caption

Input:

```text
real_test.jpg
```

Caption:

```text
Old photo of a flood reused with a false caption about a recent cyclone.
```

Result:

```text
Score: 0.8
Verdict: SUSPICIOUS
Flags: ["matches_known_misinformation"]
Matched KB: True
Best KB similarity: around 0.9289
```

Meaning:

The image itself may be real, but the claim/caption matches a known false/misleading pattern.

---

### Case 3 — Bangla screenshot OCR

Input:

```text
bangla_screenshot_test.png
```

Result:

```text
Bangla OCR text extracted successfully.
```

Example extracted text included Bangla news-site content such as:

```text
প্রথম আলোর নিউজ ...
বাংলাদেশ
রাজনীতি
বিশ্ব
বাণিজ্য
...
```

Meaning:

Agent 5 can extract Bangla text from a real screenshot.

---

### Case 4 — Video frame input

Input:

```text
test_video.mp4
```

Caption:

```text
Old video shared as recent political violence in Bangladesh.
```

Result:

```text
Score: 0.8
Verdict: SUSPICIOUS
Frames analyzed: 8
Matched KB: True
Flags: ["matches_known_misinformation"]
```

Meaning:

Agent 5 can process video through sampled frames and detect suspicious claim context.

---

## Files to Keep

The Agent 5 folder should keep these important files:

```text
agent5_semantic_inspector.py
agent5_adapter.py
build_knowledge_base.py
build_kb_from_extra_json.py
kb_records_extra.json
final_demo_agent5.py
save_agent5_validation_report.py
test_agent5_adapter.py
requirements_agent5_final.txt
AGENT5_HANDOFF.md
models/knowledge_base.json
agent5_validation_report.json
real_test.jpg
bangla_screenshot_test.png
test_video.mp4
```

---

## Required Python Packages

Use:

```text
requirements_agent5_final.txt
```

Contents:

```text
numpy
pillow
ImageHash
torch
torchvision
torchaudio
transformers
sentence-transformers
open_clip_torch
easyocr
opencv-python
```

Install with:

```powershell
pip install -r requirements_agent5_final.txt
```

---

## Setup Commands

From the Agent 5 folder:

```powershell
cd "D:\DeepTrace AI\Agent 5"
.\.venv311\Scripts\Activate.ps1
```

Then verify adapter:

```powershell
python test_agent5_adapter.py
```

Expected:

```text
IMAGE TEST → LOW_RISK
VIDEO TEST → SUSPICIOUS
```

---

## Knowledge Base

Current KB file:

```text
models/knowledge_base.json
```

Current size:

```text
30 seed-style records
```

The KB is built from:

```text
SEED_RECORDS inside build_knowledge_base.py
+
kb_records_extra.json
```

To rebuild:

```powershell
python build_kb_from_extra_json.py
```

Expected output:

```text
[INFO] Base seed records: 5
[INFO] Extra records: 25
[INFO] Total deduped records: 30
[KB] wrote 30 entries -> models/knowledge_base.json
```

---

## Current Limitations

Agent 5 is demo-ready, but not production-complete.

Current limitations:

1. CCAD is not enabled because `models/ccad_reference.npz` is missing.
2. KB has 30 seed-style records, not a large real fact-check database.
3. ZSS synthetic-image signal is only a support signal.
4. Video manipulation is not detected by Agent 5 directly.
5. First run is slow because models load into memory.
6. CPU speed is acceptable for demo but GPU is recommended for production.
7. OCR can be noisy on screenshots with small fonts, mixed UI text, or low resolution.

---

## Production Upgrade Plan

For production or stronger final integration:

1. Expand KB to 10k+ verified fact-check records.
2. Add source URLs and real attribution metadata.
3. Add image hashes and image embeddings for reused image detection.
4. Build CCAD reference manifold using 300–1000+ authentic image-caption pairs.
5. Keep Agent 5 loaded inside backend memory.
6. Do not start a new Python process for every scan.
7. Add FastAPI endpoint around `agent5_adapter.py`.
8. Connect Agent 5 output to DeepTrace fusion engine.
9. Show Agent 5 result card on frontend.
10. Add Bangla/English report explanation.

---

## Integration Notes for Main DeepTrace Backend

Agent 5 should be called after upload preprocessing.

For image:

```python
from agent5_adapter import analyze_image_file

agent5_result = analyze_image_file(
    image_path=uploaded_image_path,
    caption=user_caption,
    ocr_text=precomputed_ocr_text_or_empty_string
)
```

For video:

```python
from agent5_adapter import analyze_video_file

agent5_result = analyze_video_file(
    video_path=uploaded_video_path,
    caption=user_caption,
    ocr_text=""
)
```

Recommended backend behavior:

```text
1. Upload media
2. Preprocess media
3. Run Agents 1–5
4. Collect all agent outputs
5. Send to fusion engine
6. Generate final verdict
7. Generate English/Bangla explanation report
```

---

## Fusion Engine Meaning

Agent 5 output should be interpreted like this:

```text
LOW_RISK:
No strong semantic/contextual misinformation evidence found.

UNCERTAIN:
Some weak signals exist, but not enough for confident claim.

SUSPICIOUS:
Strong semantic/contextual evidence found, especially KB match, OCR contradiction, or known misinformation pattern.
```

---

## Judge-Friendly Explanation

Use this explanation during demo:

> Agent 5 checks whether the media is being used truthfully in context. Many deepfake and misinformation posts do not always use fake pixels. Sometimes they use a real old image or video with a false caption. Agent 5 compares the caption, OCR text, and claim against a local fact-check knowledge base, then produces explainable evidence such as known misinformation matches, OCR text, and semantic mismatch signals.

---

## Demo Script Summary

Use this sequence in presentation:

1. Show a real image with correct caption.
2. Agent 5 gives LOW_RISK.
3. Use the same image with a misleading known-false caption.
4. Agent 5 gives SUSPICIOUS and shows KB match.
5. Show a Bangla screenshot.
6. Agent 5 extracts Bangla text.
7. Show a short video.
8. Agent 5 samples 8 frames and flags misleading known context.

---

## Final Status

```text
Agent 5 Semantic Context Inspector is standalone demo-ready.
```

Ready for next phase:

```text
Main DeepTrace backend integration planning.
```