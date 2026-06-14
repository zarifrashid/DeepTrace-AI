"""Artifact handling: scan folders, safe path->URL conversion, traversal guard."""
from __future__ import annotations

import shutil
import time
from pathlib import Path
from typing import Dict, Optional

# Root for all scan outputs. Resolved relative to the backend package, never CWD.
BACKEND_ROOT = Path(__file__).resolve().parents[1]
OUTPUTS_ROOT = BACKEND_ROOT / "outputs"
ARTIFACT_URL_PREFIX = "/api/artifacts"

# Rate-limit pruning so we don't stat the whole outputs tree on every request.
_PRUNE_INTERVAL_SECONDS = 60 * 60  # roughly once per hour
_last_pruned_at = 0.0


def scan_dir(scan_id: str) -> Path:
    return OUTPUTS_ROOT / scan_id


def prune_old_scans(max_age_hours: int = 24) -> int:
    """Remove scan output directories under OUTPUTS_ROOT older than max_age_hours.

    "Older" is determined by directory mtime. Best-effort: failures removing
    any individual directory are ignored so one bad entry doesn't block the
    rest. Returns the number of directories removed.
    """
    removed = 0
    if not OUTPUTS_ROOT.exists():
        return removed
    cutoff = time.time() - max_age_hours * 3600
    try:
        entries = list(OUTPUTS_ROOT.iterdir())
    except OSError:
        return removed
    for entry in entries:
        try:
            if not entry.is_dir():
                continue
            if entry.stat().st_mtime < cutoff:
                shutil.rmtree(entry, ignore_errors=True)
                removed += 1
        except OSError:
            continue
    return removed


def _maybe_prune_old_scans() -> None:
    """Rate-limited wrapper around prune_old_scans, called from make_scan_folders."""
    global _last_pruned_at
    now = time.time()
    if now - _last_pruned_at < _PRUNE_INTERVAL_SECONDS:
        return
    _last_pruned_at = now
    try:
        prune_old_scans()
    except Exception:
        # Pruning is best-effort housekeeping; never let it break a request.
        pass


def make_scan_folders(scan_id: str) -> Dict[str, Path]:
    _maybe_prune_old_scans()
    base = scan_dir(scan_id)
    folders = {
        "base": base,
        "artifacts": base / "artifacts",
        "raw": base / "raw",
        "logs": base / "logs",
        "reports": base / "reports",
        "agents": base / "agents",  # per-agent working dirs
        "uploads": base / "uploads",
    }
    for p in folders.values():
        p.mkdir(parents=True, exist_ok=True)
    return folders


def _safe_name(name: str) -> str:
    name = Path(name).name
    return "".join(c for c in name if c.isalnum() or c in ("-", "_", ".")).strip() or "artifact"


def publish_artifact(scan_id: str, local_path: Optional[str | Path],
                     desired_name: Optional[str] = None) -> Optional[str]:
    """
    Copy a local artifact file into outputs/{scan_id}/artifacts and return a
    frontend-safe URL. Returns None if the source is missing.
    """
    if not local_path:
        return None
    src = Path(local_path)
    if not src.exists() or not src.is_file():
        return None
    folders = make_scan_folders(scan_id)
    name = _safe_name(desired_name or src.name)
    dest = folders["artifacts"] / name
    # avoid collisions
    if dest.exists() and dest.resolve() != src.resolve():
        stem, suffix = dest.stem, dest.suffix
        i = 1
        while (folders["artifacts"] / f"{stem}_{i}{suffix}").exists():
            i += 1
        dest = folders["artifacts"] / f"{stem}_{i}{suffix}"
        name = dest.name
    try:
        if src.resolve() != dest.resolve():
            shutil.copy2(src, dest)
    except Exception:
        return None
    return f"{ARTIFACT_URL_PREFIX}/{scan_id}/{name}"


def publish_artifact_map(scan_id: str, prefix: str, artifacts: Dict[str, str]) -> Dict[str, str]:
    """
    Convert an agent's {key: local_path} artifact dict into {key_url: url}.
    Local absolute paths are never leaked to the frontend.
    """
    out: Dict[str, str] = {}
    for key, local in (artifacts or {}).items():
        url = publish_artifact(scan_id, local, desired_name=f"{prefix}_{_safe_name(Path(str(local)).name)}")
        if url:
            url_key = key if key.endswith("_url") else f"{key.replace('_path', '')}_url"
            out[url_key] = url
    return out


def resolve_artifact(scan_id: str, filename: str) -> Optional[Path]:
    """
    Resolve an artifact request, refusing any path traversal. Only files that
    physically live inside outputs/{scan_id}/artifacts are returned.
    """
    safe_scan = _safe_name(scan_id)
    artifacts_dir = (scan_dir(safe_scan) / "artifacts").resolve()
    candidate = (artifacts_dir / filename).resolve()
    try:
        candidate.relative_to(artifacts_dir)
    except ValueError:
        return None  # traversal attempt
    if candidate.exists() and candidate.is_file():
        return candidate
    return None
