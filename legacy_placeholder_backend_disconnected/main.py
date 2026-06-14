from __future__ import annotations

import io
import os
from typing import Optional

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response, StreamingResponse
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

from agents.base import AGENT_DEFINITIONS
from models import AnalyzeResponse, HealthResponse, ReportResponse, StatusResponse
from pipeline import run_pipeline, schedule_pipeline
from store import store

load_dotenv()

app = FastAPI(
    title="DeepTrace AI",
    description="Explainable Multimodal Deepfake Forensics API — BuildFest 2026",
    version="1.0.0",
)

allowed_origins = os.getenv(
    "CORS_ORIGINS",
    "http://localhost:3000,http://localhost:3001,http://127.0.0.1:3000,http://127.0.0.1:3001",
).split(",")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin.strip() for origin in allowed_origins if origin.strip()],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

MAX_FILE_SIZE = 50 * 1024 * 1024
ALLOWED_IMAGE = {"image/jpeg", "image/png", "image/webp"}
ALLOWED_VIDEO = {"video/mp4", "video/quicktime", "video/webm"}
ALLOWED_TYPES = ALLOWED_IMAGE | ALLOWED_VIDEO


def _detect_file_type(content_type: Optional[str], filename: str) -> str:
    if content_type in ALLOWED_VIDEO:
        return "video"
    if content_type in ALLOWED_IMAGE:
        return "image"
    lower = filename.lower()
    if lower.endswith((".mp4", ".mov", ".webm")):
        return "video"
    if lower.endswith((".jpg", ".jpeg", ".png", ".webp")):
        return "image"
    raise HTTPException(status_code=400, detail="Unsupported file type. Upload image or video.")


@app.get("/", response_model=HealthResponse)
@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        service="DeepTrace AI Forensics API",
        version="1.0.0",
        agents_ready=True,
    )


@app.get("/health/agents", response_model=HealthResponse)
async def health_agents() -> HealthResponse:
    return HealthResponse(
        status="ok",
        service="All five forensic agents online",
        version="1.0.0",
        agents_ready=True,
    )


@app.post("/analyze", response_model=AnalyzeResponse)
async def analyze(
    file: UploadFile = File(...),
    demo_mode: bool = Form(default=True),
) -> AnalyzeResponse:
    if file.content_type and file.content_type not in ALLOWED_TYPES:
        raise HTTPException(status_code=400, detail=f"Unsupported MIME type: {file.content_type}")

    file_bytes = await file.read()
    if not file_bytes:
        raise HTTPException(status_code=400, detail="Empty file uploaded.")
    if len(file_bytes) > MAX_FILE_SIZE:
        raise HTTPException(status_code=400, detail="File exceeds 50MB limit.")

    filename = file.filename or "upload.bin"
    file_type = _detect_file_type(file.content_type, filename)

    task = store.create_task(filename, file_type, demo_mode, AGENT_DEFINITIONS)

    if demo_mode:
        await run_pipeline(task, file_bytes)
    else:
        schedule_pipeline(task, file_bytes)

    return AnalyzeResponse(
        scan_id=task.scan_id,
        task_id=task.task_id,
        message="Analysis started" if not demo_mode else "Demo analysis complete",
    )


@app.get("/status/{task_id}", response_model=StatusResponse)
async def status(task_id: str) -> StatusResponse:
    result = store.status(task_id)
    if not result:
        raise HTTPException(status_code=404, detail="Task not found")
    return result


@app.get("/report/{scan_id}", response_model=ReportResponse)
async def report(scan_id: str) -> ReportResponse:
    result = store.get_report(scan_id)
    if not result:
        raise HTTPException(status_code=404, detail="Report not found")
    return result


@app.get("/report/{scan_id}/pdf")
async def report_pdf(scan_id: str) -> StreamingResponse:
    result = store.get_report(scan_id)
    if not result:
        raise HTTPException(status_code=404, detail="Report not found")

    buffer = io.BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=letter)
    width, height = letter
    y = height - 48

    pdf.setFont("Helvetica-Bold", 16)
    pdf.drawString(48, y, "DeepTrace AI — Forensic Report")
    y -= 28
    pdf.setFont("Helvetica", 11)
    pdf.drawString(48, y, f"Scan ID: {result.scan_id}")
    y -= 18
    pdf.drawString(48, y, f"Verdict: {result.verdict}  |  Confidence: {result.confidence * 100:.1f}%")
    y -= 18
    pdf.drawString(48, y, f"File: {result.filename} ({result.file_type})")
    y -= 28

    pdf.setFont("Helvetica-Bold", 12)
    pdf.drawString(48, y, "Executive Summary")
    y -= 18
    pdf.setFont("Helvetica", 10)

    for line in result.report_en.splitlines():
        text = line.replace("#", "").strip()
        if not text:
            y -= 8
            continue
        if y < 72:
            pdf.showPage()
            y = height - 48
            pdf.setFont("Helvetica", 10)
        pdf.drawString(48, y, text[:110])
        y -= 14

    pdf.save()
    buffer.seek(0)
    return StreamingResponse(
        buffer,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="deeptrace-{scan_id[:8]}.pdf"'},
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "main:app",
        host=os.getenv("HOST", "0.0.0.0"),
        port=int(os.getenv("PORT", "8000")),
        reload=os.getenv("RELOAD", "true").lower() == "true",
    )
