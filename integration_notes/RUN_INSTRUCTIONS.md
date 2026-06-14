# DeepTrace AI — Run Instructions

## 1. Open the integrated project

Open this folder in VS Code:

```text
deeptrace-ai-integrated-final
```

## 2. Run the backend

From the project root:

```bash
cd backend
python -m venv .venv
```

Activate the virtual environment on Windows PowerShell:

```bash
.venv\Scripts\Activate.ps1
```

Install the core backend dependencies:

```bash
python -m pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
```

Start the backend:

```bash
python -m uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

Health check:

```text
http://127.0.0.1:8000/health
```

Raw backend API docs:

```text
http://127.0.0.1:8000/docs
```

## 3. Run the frontend

Open a second terminal at the project root:

```bash
npm install
npm run dev
```

Open:

```text
http://127.0.0.1:3000
```

The Vite dev proxy routes frontend API calls to the backend at port `8000`.

## 4. Test the integrated detection page

1. Open the website.
2. Click **Get Started**.
3. Upload an image or video.
4. Keep **Demo mode** on for instant BuildFest-safe testing, or turn it off to run the real backend pipeline.
5. Click **Run Forensic Analysis**.
6. The report page should show the fused verdict, confidence, five-agent breakdown, timeline, English/Bangla report, and PDF download.

## 5. Useful API tests

Frontend-compatible endpoint:

```bash
curl -X POST http://127.0.0.1:8000/analyze \
  -F "file=@assets/a.png" \
  -F "demo_mode=true"
```

Raw real backend endpoint:

```bash
curl -X POST http://127.0.0.1:8000/api/analyze \
  -F "file=@assets/a.png" \
  -F "demo_mode=true"
```

## 6. Optional heavy-agent dependencies

The integrated backend boots with only the core requirements, but full real-model performance requires installing optional dependencies listed in each agent folder:

```text
backend/external_agents/agent1/requirements*.txt
backend/external_agents/agent2/requirements*.txt
backend/external_agents/agent3/requirements*.txt
backend/external_agents/agent4/requirements*.txt
backend/external_agents/agent5/requirements*.txt
```

Install only what you need for your local machine and demo plan. FFmpeg must also be available on PATH for audio/video features.
