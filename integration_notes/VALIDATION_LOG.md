# Validation Log

Regenerated integrated project validation completed on the current container session.

| Check | Result |
|---|---|
| `python -m py_compile backend/main.py backend/routers/*.py backend/deeptrace_core/*.py backend/adapters/*.py` | Passed |
| FastAPI import and route presence check | Passed |
| `/analyze` demo upload via FastAPI TestClient | Passed |
| `/status/{task_id}` after demo upload | Passed |
| `/report/{scan_id}` after demo upload | Passed |
| `/report/{scan_id}/pdf` after demo upload | Passed |
| `/api/health` | Passed |
| Raw `/api/analyze` demo upload | Passed |
| Non-demo image upload through real orchestrator using `assets/a.png` | Passed |
| `npm run lint` / `tsc --noEmit` | Passed |
| `npm run build` / Vite production build | Passed |

The generated package includes active backend integration plus preservation folders/manifests.
