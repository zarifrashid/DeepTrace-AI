"""Small FastAPI server for testing Agent 3 before full DeepTrace integration."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from temporal_agent import TemporalConsistencyAgent

app = FastAPI(
    title="DeepTrace Agent 3 API",
    description="Temporal Consistency Inspector — OpenCV optical-flow based forensic analysis",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

agent = TemporalConsistencyAgent()

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".mp4", ".mov", ".avi", ".mkv", ".mpeg", ".mpg"}
MAX_SIZE = 100 * 1024 * 1024  # 100MB for local testing


@app.get("/")
def root():
    return {"status": "ok", "service": "DeepTrace Agent 3", "agent": "temporal_stability"}


@app.get("/health")
def health():
    return {"status": "ok", "opencv_ready": True, "agent_loaded": True}


@app.post("/analyze-temporal")
async def analyze_temporal(file: UploadFile = File(...)):
    suffix = Path(file.filename or "upload.mp4").suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail=f"Unsupported file extension: {suffix}")

    content = await file.read()
    if len(content) > MAX_SIZE:
        raise HTTPException(status_code=400, detail="File too large. Max local test size is 100MB.")

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(content)
            tmp_path = tmp.name
        result = agent.analyze(tmp_path)
        return JSONResponse(content=result)
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)
