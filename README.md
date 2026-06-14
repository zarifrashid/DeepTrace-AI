# DeepTrace AI — BuildFest 2026

Explainable Multimodal Deepfake Forensics System. Full-stack deployable project with landing page, live forensic analysis workbench, five-agent pipeline, fusion engine, and EN/BN forensic reports.

**Team:** 500 Idea Server Error  
**Competition:** The Infinity AI BuildFest 2026

## What Works Out of the Box

- Landing page (intro video + marketing site — UI preserved)
- **`/analyze`** — upload image/video, demo mode, live 5-agent progress animation
- **`/report/:id`** — verdict banner, confidence gauge, agent score bars, heatmap viewer, EN/BN report, PDF download
- **FastAPI backend** — `/analyze`, `/status/{task_id}`, `/report/{scan_id}`, `/report/{scan_id}/pdf`, `/health`
- **Five forensic agents** + cross-attention fusion + LLM-style structured reports (template engine; no API key required for demo)
- **Docker Compose** — one-command production deploy

## Quick Start (Local Development)

### 1. Backend

```bash
cd backend
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt
python -m uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

API docs: http://localhost:8000/docs

### 2. Frontend

```bash
npm install
npm run dev
```

Open http://localhost:3000 → intro plays → landing page → **Get Started** or **Analyze Media** → upload a file → view forensic report.

The Vite dev server proxies API calls to port 8000 automatically.

## Production Deploy (Docker — Recommended)

```bash
docker compose up --build
```

- **Frontend:** http://localhost:3000  
- **Backend API:** http://localhost:8000  
- Nginx serves the SPA and proxies `/analyze`, `/status`, `/report`, `/health` to the backend.

Submit the **frontend URL** to BuildFest Demo/Live Links.

## Deploy to Render (Recommended for cloud hosting)

Render hosts the FastAPI backend as a Dockerized web service
(`backend/Dockerfile`, lightweight/demo mode — core deps only) and the React
frontend as a static site. `render.yaml` defines both as a Blueprint.

### Prerequisites

Render Blueprints require a connected Git repo. If this project isn't pushed
to GitHub yet:

```bash
git init
git add .
git commit -m "Initial commit"
git branch -M main
git remote add origin https://github.com/<you>/<repo>.git
git push -u origin main
```

### Option A — Blueprint (one click)

1. In the Render dashboard: **New → Blueprint**, select this repo.
2. Render reads `render.yaml` and creates two services:
   - `deeptrace-backend` — Docker web service, builds `backend/Dockerfile`
   - `deeptrace-frontend` — static site, builds `npm install && npm run build`, serves `dist/`
3. `CORS_ORIGINS` (backend) and `VITE_API_URL` (frontend) are wired to each
   other automatically via `fromService`.
4. Click **Apply**. The backend image is small since it only installs
   `backend/requirements.txt` (numpy/opencv/scipy/etc, no torch/mediapipe/onnxruntime).
5. Once both are live, open the frontend's `https://deeptrace-frontend.onrender.com` URL.

### Option B — Manual setup

If the Blueprint ever fails to parse (Render's schema changes occasionally):

**Backend (Web Service):**
1. New → Web Service → connect this repo.
2. Root Directory: `backend`
3. Environment: **Docker** (Dockerfile path `./Dockerfile`)
4. Plan: Free · Health Check Path: `/health`

**Frontend (Static Site):**
1. New → Static Site → connect this repo (root directory = repo root)
2. Build Command: `npm install && npm run build`
3. Publish Directory: `dist`
4. Add a rewrite rule: source `/*` → destination `/index.html` (for client-side routing)

**Wire them together** (once both have been created and you know their URLs):
- On the backend service, set env var `CORS_ORIGINS` = `https://<your-frontend>.onrender.com`
- On the frontend service, set env var `VITE_API_URL` = `https://<your-backend>.onrender.com`
- Redeploy whichever service you set the env var on last.

### Notes

- **Free tier sleep**: Render free web services spin down after ~15 min idle;
  the first request after that takes ~30-60s to wake up. The static frontend
  has no sleep.
- **Lightweight/demo mode**: agents 1-5 run their built-in heuristic fallbacks
  rather than the heavy ONNX/Transformer/Whisper models — those need several
  extra GB of deps and more RAM (see `backend/requirements.txt` comments and
  each agent's `requirements-*.txt` to upgrade later).
- **Ephemeral storage**: scan artifacts are written to `backend/outputs/`
  inside the container and auto-pruned after 24h. Render's filesystem doesn't
  persist across redeploys — fine for a demo, not for long-term storage.

## Deploy Separately (Vercel + Railway)

### Frontend (Vercel / Netlify / any static host)

```bash
npm run build
```

Upload `dist/` or connect repo. Set env:

```
VITE_API_URL=https://your-backend.up.railway.app
```

### Backend (Railway / Render / Fly.io)

- Root directory: `backend`
- Start command: `python -m uvicorn main:app --host 0.0.0.0 --port $PORT`
- Set `CORS_ORIGINS` to your frontend URL

## Architecture (Blueprint-Aligned)

| Layer | Implementation |
|-------|----------------|
| Frontend | React + Vite + Tailwind (landing, analyze, report pages) |
| Backend API | FastAPI + Pydantic schemas |
| Agents | 5 parallel forensic agents (facial, lighting, temporal, audio, semantic) |
| Fusion | Weighted cross-attention-style fusion + Platt calibration |
| Reports | EN + BN structured forensic reports + ReportLab PDF |
| Storage | Ephemeral in-memory (no persistent media — blueprint compliant) |
| Demo Mode | Instant realistic results for competition demo |

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | Health check |
| POST | `/analyze` | Upload media (`file`, `demo_mode`) |
| GET | `/status/{task_id}` | Pipeline progress |
| GET | `/report/{scan_id}` | Full forensic report JSON |
| GET | `/report/{scan_id}/pdf` | Download PDF report |

## Demo Flow for Judges

1. Open the site → watch intro → landing page
2. Click **Get Started** → `/analyze`
3. Upload any image or video (or use demo mode default)
4. Click **Run Forensic Analysis** → watch 5 agents complete
5. View **MANIPULATED / AUTHENTIC / UNCERTAIN** verdict report
6. Toggle **Bangla** report, explore heatmap, download PDF

## Tagline

> DeepTrace doesn't detect fakes. It proves them — with evidence any journalist, banker, or judge can act on.

## License

Competition submission — BuildFest 2026.
