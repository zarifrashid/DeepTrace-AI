"""
DeepTrace AI — FastAPI backend entrypoint.

Heavy models are NEVER loaded at startup. Each agent loads its own dependencies
lazily, only when it actually runs, so the server boots even if torch / whisper
/ CLIP are missing on the host.

Run:
    uvicorn main:app --reload --port 8000
"""
from __future__ import annotations

import os

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from routers.analyze import router as analyze_router
from routers.frontend_compat import router as frontend_router

app = FastAPI(title="DeepTrace AI Backend", version="1.0.0",
              description="Explainable Multimodal Deepfake Forensics System")

# CORS — origins are configured via CORS_ORIGINS (comma-separated), falling
# back to common local-dev ports. No credentials are used, so wildcard +
# credentials (an invalid/insecure combo) is avoided.
_DEFAULT_CORS_ORIGINS = "http://localhost:3000,http://localhost:3001,http://127.0.0.1:3000"


def _normalize_origin(origin: str) -> str:
    # Some PaaS blueprints provide cross-service references as bare values.
    # Render's `fromService`/`property: host` in particular returns just the
    # service *slug* (e.g. "deeptrace-frontend-r0cu"), not the full
    # "<slug>.onrender.com" hostname browsers send in the Origin header --
    # reconstruct it for bare, dot-less values before assuming https://.
    if "://" not in origin:
        if "." not in origin:
            origin = f"{origin}.onrender.com"
        return f"https://{origin}"
    return origin


cors_origins = [
    _normalize_origin(origin.strip())
    for origin in os.environ.get("CORS_ORIGINS", _DEFAULT_CORS_ORIGINS).split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(frontend_router)
app.include_router(analyze_router)


@app.get("/")
async def root():
    return {"service": "DeepTrace AI", "tagline": "DeepTrace doesn't detect fakes. It proves them.",
            "docs": "/docs", "health": "/api/health"}
