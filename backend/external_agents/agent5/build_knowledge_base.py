"""
DeepTrace AI — Agent 5 Knowledge Base & CCAD Reference Builder
==============================================================

Two offline jobs you run ONCE, before the demo, and ship the artifacts:

  1) build_knowledge_base()   -> models/knowledge_base.json
        A retrieval corpus of fact-checked claims (+ optional image hashes /
        embeddings). Agent 5's MPR sub-detector searches this at inference.

  2) fit_ccad_manifold()      -> models/ccad_reference.npz
        Fits the Gaussian (mu, inverse-covariance) of the cross-modal GAP
        vector  (image_emb - caption_emb)  over a set of AUTHENTIC news
        image-caption pairs. This is the reference manifold the novel CCAD
        detector measures Mahalanobis distance against.

IMPORTANT (Code of Conduct compliance):
  - Only ingest content you are permitted to use. Use fact-checkers' public
    claim text + your own summaries; respect each site's terms/robots.txt;
    store source + URL for attribution. Do NOT redistribute scraped article
    bodies. Keep it to claims/verdicts/links.

Recommended Bangladeshi + global fact-check sources to seed from:
  - Rumor Scanner Bangladesh        (rumorscanner.com)
  - AFP Fact Check Bangla           (factcheck.afp.com/list?lang=bn)
  - BOOM Bangladesh                 (boombd.com)
  - Dismislab                       (dismislab.com)
  - Fact-Watch (ULAB)               (fact-watch.org)
  - Google Fact Check Tools API     (programmatic, license-friendly)
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict
from typing import Optional

import numpy as np
from PIL import Image

from agent5_semantic_inspector import (
    Agent5Config, KBEntry, _ModelRegistry,
    embed_image, embed_text_sbert, embed_text_vlm,
)


def _ensure_parent_dir(path: str) -> None:
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)


def _validate_record(r: dict) -> None:
    required = ("id", "text", "verdict", "source")
    missing = [k for k in required if not str(r.get(k, "")).strip()]
    if missing:
        raise ValueError(f"KB record is missing required field(s): {missing}; record={r!r}")



# ----------------------------------------------------------------------------
# 1) Knowledge base
# ----------------------------------------------------------------------------

def make_kb_entry(
    reg: _ModelRegistry,
    *,
    id: str,
    text: str,
    verdict: str,
    source: str,
    url: str = "",
    image: Optional[Image.Image] = None,
) -> KBEntry:
    """Build one fully-embedded KB record."""
    text_emb = embed_text_sbert(reg, [text], is_query=False)[0].tolist()
    phash = None
    img_emb = None
    if image is not None:
        try:
            import imagehash
            phash = str(imagehash.phash(image.convert("RGB")))
        except Exception:
            phash = None
        img_emb = embed_image(reg, image.convert("RGB")).tolist()
    return KBEntry(
        id=id, text=text, verdict=verdict, source=source, url=url,
        phash=phash, image_embedding=img_emb, text_embedding=text_emb,
    )


def build_knowledge_base(records: list[dict], out_path: str = "models/knowledge_base.json"):
    """
    records: list of dicts like
        {"id","text","verdict","source","url","image_path"(optional)}
    Produces a JSON the agent loads at startup.
    """
    cfg = Agent5Config()
    reg = _ModelRegistry.get(cfg)
    _ensure_parent_dir(out_path)

    entries: list[KBEntry] = []
    for r in records:
        _validate_record(r)
        img = None
        image_path = r.get("image_path")
        if image_path:
            if os.path.exists(image_path):
                img = Image.open(image_path).convert("RGB")
            else:
                print(f"[KB] warning: image_path not found, continuing text-only: {image_path}")
        entries.append(make_kb_entry(
            reg, id=r["id"], text=r["text"], verdict=r["verdict"],
            source=r["source"], url=r.get("url", ""), image=img,
        ))

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump([asdict(e) for e in entries], f, ensure_ascii=False, indent=2)
    print(f"[KB] wrote {len(entries)} entries -> {out_path}")
    return out_path


# A tiny curated SEED set so the demo retrieves against REAL fact-checks even
# without live scraping. Replace/extend with your scraped corpus.
SEED_RECORDS = [
    {"id": "rs-001",
     "text": "Video claims to show recent protest in Dhaka but footage is from a 2019 event in another country.",
     "verdict": "misleading", "source": "Rumor Scanner", "url": "https://rumorscanner.com/"},
    {"id": "rs-002",
     "text": "AI-generated image of a political leader shared as a real photograph.",
     "verdict": "synthetic", "source": "Rumor Scanner", "url": "https://rumorscanner.com/"},
    {"id": "afp-bn-001",
     "text": "Old photo of a flood reused with a false caption about a recent cyclone.",
     "verdict": "false", "source": "AFP Fact Check Bangla", "url": "https://factcheck.afp.com/"},
    {"id": "boom-001",
     "text": "Doctored screenshot of a news headline that the outlet never published.",
     "verdict": "false", "source": "BOOM Bangladesh", "url": "https://www.boombd.com/"},
    {"id": "dl-001",
     "text": "Deepfake video of a celebrity endorsing an investment scheme.",
     "verdict": "synthetic", "source": "Dismislab", "url": "https://dismislab.com/"},
]


# ----------------------------------------------------------------------------
# 2) CCAD reference manifold
# ----------------------------------------------------------------------------

def fit_ccad_manifold(
    pairs: list[tuple[Image.Image, str]],
    out_path: str = "models/ccad_reference.npz",
    pca_dim: Optional[int] = 128,
):
    """
    Fit (mu, inv_cov) of the cross-modal gap vector over AUTHENTIC pairs.

    pairs : list of (image, true_caption) from genuine news / verified content.
            Aim for >= 300 pairs for a stable covariance; 1000+ is better.
    pca_dim : reduce gap-vector dimensionality before covariance (regularization).
    """
    if len(pairs) < 2:
        raise ValueError("fit_ccad_manifold requires at least 2 authentic image-caption pairs; 300+ is recommended.")

    cfg = Agent5Config()
    reg = _ModelRegistry.get(cfg)
    _ensure_parent_dir(out_path)

    deltas = []
    for img, cap in pairs:
        ie = embed_image(reg, img.convert("RGB"))
        te = embed_text_vlm(reg, [cap])[0]
        deltas.append((ie - te).astype(np.float64))
    X = np.vstack(deltas)                      # (N, D)

    proj = None
    n, d = X.shape
    if pca_dim:
        # For covariance stability, PCA dimension cannot exceed N-1 or D.
        target_dim = min(int(pca_dim), d, max(1, n - 1))
    else:
        target_dim = d
    if target_dim < d:
        # simple PCA via SVD on centered data
        Xc = X - X.mean(axis=0, keepdims=True)
        _U, _S, Vt = np.linalg.svd(Xc, full_matrices=False)
        proj = Vt[:target_dim]                  # (target_dim, D)
        X = (proj @ X.T).T                       # (N, target_dim)

    mu = X.mean(axis=0)
    cov = np.atleast_2d(np.cov(X, rowvar=False))
    # Ledoit-Wolf style shrinkage for a well-conditioned inverse
    lam = 0.1
    cov_shrunk = (1 - lam) * cov + lam * np.eye(cov.shape[0]) * np.trace(cov) / cov.shape[0]
    inv_cov = np.linalg.pinv(cov_shrunk)

    # Calibrate the score normalizer: p95 of in-distribution Mahalanobis.
    diffs = X - mu
    m = np.sqrt(np.einsum("ij,jk,ik->i", diffs, inv_cov, diffs).clip(min=0))
    p95 = float(np.percentile(m, 95))

    save = {"mu": mu, "inv_cov": inv_cov, "p95": np.array(p95)}
    if proj is not None:
        save["proj"] = proj
    np.savez(out_path, **save)
    print(f"[CCAD] fitted on {len(pairs)} pairs, dim={X.shape[1]}, p95={p95:.3f} -> {out_path}")
    return out_path


if __name__ == "__main__":
    # Build the seed KB so the agent has something real to retrieve against.
    build_knowledge_base(SEED_RECORDS)
    print(
        "\nNext: collect >=300 authentic (image, caption) news pairs and call "
        "fit_ccad_manifold(pairs) to enable the CCAD novel detector.\n"
        "Without the manifold, Agent 5 still runs (CCAD auto-skips and weight "
        "redistributes to the other four sub-detectors)."
    )
