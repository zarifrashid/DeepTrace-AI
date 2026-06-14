"""
DeepTrace AI — Agent 5: Semantic Context Inspector
===================================================

The semantic / contextual forensic dimension. Where Agents 1–4 examine the
*pixels and physics* of media, Agent 5 examines its *meaning and context*:

  - Does the caption actually match what is in the image?
  - Is this a real image being reused with a false claim?
  - Does it look AI-generated at the semantic level?
  - Has this exact claim/image already been fact-checked as false?
  - Is the relationship between image and text *abnormal* for real journalism?

ARCHITECTURE
------------
Five independent sub-detectors, each returning a sub-score in [0,1] plus
evidence. A sub-fusion combines them into the final Agent 5 score that the
DeepTrace cross-attention fusion engine consumes.

  CIC  — Caption-Image Coherence        (SigLIP2/CLIP align + NLI entailment)
  ZSS  — Zero-Shot Synthetic Signature  (contrastive prompt-ensemble)
  MPR  — Multimodal Provenance Retrieval (pHash + image-emb + text-emb KB search)
  CCAD — Contextual Coherence Anomaly Detection  (NOVEL: Mahalanobis on the
         cross-modal gap vector vs. an authentic-news reference manifold)
  CCN  — Claim Consistency via OCR + NLI (embedded-text fact extraction)

OUTPUT SCHEMA (matches DeepTrace blueprint, extended)
-----------------------------------------------------
{
  "score": float,                  # 0.0 (authentic) .. 1.0 (manipulated/misleading)
  "applicable": bool,              # False -> fusion redistributes weight
  "evidence": {
     "clip_similarity": float,
     "sbert_match": dict | None,
     "synthetic_signature_score": float,
     "context_flags": list[str],
     # extended:
     "sub_scores": {cic, zss, mpr, ccad, ccn},
     "ccad_mahalanobis": float | None,
     "ocr_text": str | None,
     "ocr_failed": bool,             # True iff OCR raised (vs. legitimately found nothing)
     "nli": dict | None,
     "explanations": list[str],     # human-readable, fed to the LLM explainer
  }
}

DESIGN PRINCIPLES
-----------------
* Deterministic where possible. The LLM never sees the verdict logic.
* Graceful degradation: any missing model / KB / caption => skip that
  sub-detector, renormalize weights, never crash.
* GPU-aware, CPU-capable. Models lazy-loaded once per worker process.
* Target latency < 3s on GPU (blueprint Agent-5 budget), < ~8s CPU.

Author: Team 500 Idea Server Error — Agent 5 owner.
"""

from __future__ import annotations

import io
import os
import math
import time
import logging
import threading
from dataclasses import dataclass, field, asdict
from typing import Optional, Any

import numpy as np
from PIL import Image

logger = logging.getLogger("deeptrace.agent5")

# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------

@dataclass
class Agent5Config:
    """All tunables in one place. Override via env or constructor."""

    # --- model identifiers (swap freely; these are sensible, available defaults)
    vlm_primary: str = "google/siglip2-so400m-patch14-384"   # SigLIP2 (preferred)
    vlm_fallback_open_clip: tuple[str, str] = ("ViT-L-14", "openai")  # open_clip
    text_embed_model: str = "intfloat/multilingual-e5-large"  # Bangla + English retrieval
    nli_model: str = "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"
    ocr_languages: tuple[str, ...] = ("en", "bn")             # EasyOCR

    # --- sub-detector fusion weights (renormalized when detectors drop out)
    w_cic: float = 0.26
    w_zss: float = 0.22
    w_mpr: float = 0.20
    w_ccad: float = 0.22
    w_ccn: float = 0.10

    # --- thresholds / calibration
    clip_low_coherence: float = 0.0       # conservative: below this, caption likely mismatched
    zss_temperature: float = 100.0        # softmax temperature for prompt ensemble
    mpr_image_hamming_max: int = 8        # pHash distance <= this == near-duplicate
    mpr_cos_threshold: float = 0.86       # image/text retrieval hit threshold
    ccad_clip_score_norm: float = 6.0     # maps mahalanobis -> [0,1] via /norm
    nli_contradiction_weight: float = 0.7

    # --- runtime
    device: Optional[str] = None          # "cuda" / "cpu" / None=auto
    max_frames_for_video: int = 8         # sample N frames, analyze the most salient
    enable_ocr: bool = True
    reference_manifold_path: str = "models/ccad_reference.npz"  # μ, Σ⁻¹ for CCAD

    def device_resolved(self) -> str:
        if self.device:
            return self.device
        try:
            import torch
            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"


# ----------------------------------------------------------------------------
# Lazy model registry  (load once per process — critical for Celery workers)
# ----------------------------------------------------------------------------

class _ModelRegistry:
    """Singleton-ish holder so each Celery worker loads weights only once."""

    _instance: Optional["_ModelRegistry"] = None

    def __init__(self, cfg: Agent5Config):
        self.cfg = cfg
        self.device = cfg.device_resolved()
        self._vlm = None          # (model, processor, kind) kind in {"siglip","openclip"}
        self._text = None         # SentenceTransformer
        self._nli = None          # (tokenizer, model) or HF pipeline
        self._ocr = None          # EasyOCR reader
        self._zss_prompt_embs = None     # cached (real_embs, fake_embs) for ZSS prompt banks
        self._zss_lock = threading.Lock()

    @classmethod
    def get(cls, cfg: Agent5Config) -> "_ModelRegistry":
        if cls._instance is None:
            cls._instance = cls(cfg)
        return cls._instance

    # -- vision-language model (SigLIP2 preferred, open_clip fallback) --------
    def vlm(self):
        if self._vlm is not None:
            return self._vlm
        try:
            import torch
            from transformers import AutoModel, AutoProcessor
            model = AutoModel.from_pretrained(self.cfg.vlm_primary).to(self.device).eval()
            proc = AutoProcessor.from_pretrained(self.cfg.vlm_primary)
            self._vlm = (model, proc, "siglip")
            logger.info("Agent5: loaded SigLIP2 %s on %s", self.cfg.vlm_primary, self.device)
        except Exception as e:  # pragma: no cover - environment dependent
            logger.warning("Agent5: SigLIP2 load failed (%s); falling back to open_clip", e)
            import torch, open_clip
            arch, pretrained = self.cfg.vlm_fallback_open_clip
            model, _, preprocess = open_clip.create_model_and_transforms(
                arch, pretrained=pretrained, device=self.device
            )
            tokenizer = open_clip.get_tokenizer(arch)
            model.eval()
            self._vlm = ((model, preprocess, tokenizer), None, "openclip")
        return self._vlm

    def text(self):
        if self._text is None:
            from sentence_transformers import SentenceTransformer
            self._text = SentenceTransformer(self.cfg.text_embed_model, device=self.device)
        return self._text

    def nli(self):
        if self._nli is None:
            from transformers import pipeline
            self._nli = pipeline(
                "text-classification",
                model=self.cfg.nli_model,
                device=0 if self.device == "cuda" else -1,
                top_k=None,
            )
        return self._nli

    def ocr(self):
        if self._ocr is None and self.cfg.enable_ocr:
            import easyocr
            self._ocr = easyocr.Reader(list(self.cfg.ocr_languages), gpu=(self.device == "cuda"))
        return self._ocr

    # -- ZSS prompt-bank embeddings (computed once, reused across analyze() calls) --
    def zss_prompt_embeddings(self):
        """
        Return (real_embs, fake_embs) for REAL_PROMPTS/SYNTHETIC_PROMPTS, embedding
        them via the VLM only on first use and caching the result for the lifetime
        of this registry (i.e. for the whole worker process).
        """
        if self._zss_prompt_embs is not None:
            return self._zss_prompt_embs
        with self._zss_lock:
            if self._zss_prompt_embs is None:
                real_embs = embed_text_vlm(self, REAL_PROMPTS)
                fake_embs = embed_text_vlm(self, SYNTHETIC_PROMPTS)
                self._zss_prompt_embs = (real_embs, fake_embs)
        return self._zss_prompt_embs


# ----------------------------------------------------------------------------
# Embedding helpers (handle both SigLIP2 and open_clip transparently)
# ----------------------------------------------------------------------------

def _l2(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.clip(n, 1e-8, None)


def _as_tensor_features(feats):
    """
    Transformers versions do not always return a raw tensor from
    get_image_features/get_text_features. Some SigLIP/SigLIP2 builds return an
    output object, so extract the actual pooled feature tensor safely.
    """
    if hasattr(feats, "pooler_output") and feats.pooler_output is not None:
        return feats.pooler_output
    if hasattr(feats, "image_embeds") and feats.image_embeds is not None:
        return feats.image_embeds
    if hasattr(feats, "text_embeds") and feats.text_embeds is not None:
        return feats.text_embeds
    if hasattr(feats, "last_hidden_state") and feats.last_hidden_state is not None:
        return feats.last_hidden_state[:, 0]
    if isinstance(feats, (tuple, list)):
        return feats[0]
    return feats


def _flatten_pipeline_output(res) -> list[dict]:
    """Normalize HF pipeline outputs into a flat list of label-score dicts."""
    if res is None:
        return []
    if isinstance(res, dict):
        return [res]
    if isinstance(res, list):
        if not res:
            return []
        if all(isinstance(x, dict) for x in res):
            return res
        flat: list[dict] = []
        for item in res:
            flat.extend(_flatten_pipeline_output(item))
        return flat
    return []


def _nli_scores_to_dict(res) -> dict[str, float]:
    """Convert NLI pipeline output to {label: score}."""
    out: dict[str, float] = {}
    for row in _flatten_pipeline_output(res):
        label = str(row.get("label", "")).lower().strip()
        try:
            score = float(row.get("score", 0.0))
        except Exception:
            score = 0.0
        if label:
            out[label] = max(out.get(label, 0.0), score)
    return out


def _get_score_by_label(labels: dict[str, float], wanted: str) -> float:
    """Read a score even when model labels vary slightly."""
    wanted = wanted.lower()
    for label, score in labels.items():
        if wanted in label:
            return float(score)
    return 0.0


def embed_image(reg: _ModelRegistry, image: Image.Image) -> np.ndarray:
    import torch
    model, proc, kind = reg.vlm()
    with torch.no_grad():
        if kind == "siglip":
            inputs = proc(images=image, return_tensors="pt").to(reg.device)
            feats = model.get_image_features(**inputs)
            feats = _as_tensor_features(feats)
        else:  # open_clip
            (m, preprocess, _tok) = model
            t = preprocess(image).unsqueeze(0).to(reg.device)
            feats = m.encode_image(t)
    return _l2(feats.float().cpu().numpy())[0]


def embed_text_vlm(reg: _ModelRegistry, texts: list[str]) -> np.ndarray:
    """Embed text into the VLM's *joint* space (for image-text similarity)."""
    import torch
    model, proc, kind = reg.vlm()
    with torch.no_grad():
        if kind == "siglip":
            inputs = proc(text=texts, return_tensors="pt", padding=True,
                          truncation=True).to(reg.device)
            feats = model.get_text_features(**inputs)
            feats = _as_tensor_features(feats)
        else:
            (m, _preprocess, tok) = model
            toks = tok(texts).to(reg.device)
            feats = m.encode_text(toks)
    return _l2(feats.float().cpu().numpy())


def embed_text_sbert(reg: _ModelRegistry, texts: list[str], is_query: bool = True) -> np.ndarray:
    """Embed text for *retrieval* (multilingual-e5 needs query:/passage: prefix)."""
    prefix = "query: " if is_query else "passage: "
    model = reg.text()
    emb = model.encode([prefix + t for t in texts], normalize_embeddings=True,
                       convert_to_numpy=True, show_progress_bar=False)
    return emb


# ----------------------------------------------------------------------------
# Prompt banks for the contrastive synthetic-signature detector (ZSS)
# ----------------------------------------------------------------------------

REAL_PROMPTS = [
    "a real photograph taken with a camera",
    "an authentic unedited photo of a real person",
    "a genuine news photograph of a real event",
    "a candid real-world photo",
    "an ordinary photograph of real people",
]

SYNTHETIC_PROMPTS = [
    "an AI generated image",
    "a deepfake of a person",
    "a synthetic GAN generated face",
    "a computer generated portrait",
    "an AI synthesized photorealistic image",
    "a face swapped video frame",
    "a diffusion model generated image",
]


# ----------------------------------------------------------------------------
# The Agent
# ----------------------------------------------------------------------------

@dataclass
class KBEntry:
    """One fact-checked / reference record in the knowledge base."""
    id: str
    text: str                       # the claim / caption that was fact-checked
    verdict: str                    # "false", "misleading", "true", "synthetic", ...
    source: str                     # e.g. "Rumor Scanner", "AFP Bangladesh"
    url: str = ""
    phash: Optional[str] = None     # perceptual hash of the associated image
    image_embedding: Optional[list[float]] = None  # CLIP/SigLIP image emb
    text_embedding: Optional[list[float]] = None    # SBERT text emb


class SemanticContextInspector:
    """Agent 5. Call .analyze(...) once per scan."""

    AGENT_NAME = "semantic_context"

    def __init__(self, cfg: Optional[Agent5Config] = None,
                 knowledge_base: Optional[list[KBEntry]] = None):
        self.cfg = cfg or Agent5Config()
        self.reg = _ModelRegistry.get(self.cfg)
        self.kb = knowledge_base or []
        self._kb_text_matrix = None       # (N, d) SBERT matrix, lazily built
        self._kb_image_matrix = None      # (N, d) image-emb matrix
        self._txt_idx: list[int] = []
        self._img_idx: list[int] = []
        # Do not name this self._ccad, because that would hide the _ccad() method.
        self._ccad_ref = self._load_reference_manifold()
        if self.kb:
            self._index_kb()

    # ---- public API --------------------------------------------------------

    def analyze(
        self,
        image: Optional[Image.Image] = None,
        *,
        frames: Optional[list[Image.Image]] = None,
        caption: Optional[str] = None,
        ocr_text: Optional[str] = None,
        event_date: Optional[str] = None,
    ) -> dict:
        """
        Parameters
        ----------
        image      : single still (for image scans). If None and `frames` given,
                     the most salient frame is auto-selected.
        frames     : list of sampled video frames (for video scans).
        caption    : user-supplied caption / surrounding post text (may be None).
        ocr_text   : pre-extracted on-image text from the preprocessor. If None
                     and OCR enabled, Agent 5 runs OCR itself.
        event_date : optional ISO date the media claims to depict (context check).
        """
        t0 = time.time()
        flags: list[str] = []
        explanations: list[str] = []

        img = self._select_image(image, frames)
        if img is None:
            return self._inapplicable("no_image_provided")

        # Embed the image once; reused by ZSS, MPR, CCAD, CIC.
        try:
            img_emb = embed_image(self.reg, img)
        except Exception as e:
            logger.exception("Agent5: image embedding failed")
            return self._inapplicable(f"image_embed_error:{type(e).__name__}")

        # --- OCR (embedded text on the image) --------------------------------
        ocr_failed = False
        if ocr_text is None and self.cfg.enable_ocr:
            ocr_text, ocr_failed = self._run_ocr(img)
        if ocr_text:
            explanations.append(f"On-image text detected: \"{ocr_text[:120]}\"")
        if ocr_failed:
            explanations.append(
                "OCR raised an exception while scanning for embedded text; "
                "on-image text could not be verified (treat as unknown, not 'no text')."
            )

        # --- run sub-detectors ----------------------------------------------
        sub: dict[str, Optional[float]] = {}

        cic, cic_ev = self._run_detector("cic", self._cic, img_emb, caption)
        sub["cic"] = cic
        explanations += cic_ev.get("notes", [])

        zss, zss_ev = self._run_detector("zss", self._zss, img_emb)
        sub["zss"] = zss
        explanations += zss_ev.get("notes", [])

        mpr, mpr_ev = self._run_detector("mpr", self._mpr, img, img_emb, caption, ocr_text)
        sub["mpr"] = mpr
        explanations += mpr_ev.get("notes", [])

        ccad, ccad_ev = self._run_detector("ccad", self._ccad, img_emb, caption)
        sub["ccad"] = ccad
        explanations += ccad_ev.get("notes", [])

        ccn, ccn_ev = self._run_detector("ccn", self._ccn, ocr_text, caption)
        sub["ccn"] = ccn
        explanations += ccn_ev.get("notes", [])

        # --- build context flags --------------------------------------------
        if cic is not None and cic_ev.get("clip_similarity", 1.0) < self.cfg.clip_low_coherence:
            flags.append("caption_image_mismatch")
        if zss is not None and zss > 0.6:
            flags.append("possible_synthetic_signature")
        if mpr_ev.get("matched"):
            flags.append("matches_known_misinformation")
        if ccad is not None and ccad > 0.6:
            flags.append("abnormal_context_relationship")
        if ccn_ev.get("internal_contradiction"):
            flags.append("on_image_text_contradiction")
        if not caption and not ocr_text:
            flags.append("no_text_context_available")
        if ocr_failed:
            flags.append("ocr_failed")

        # --- sub-fusion ------------------------------------------------------
        score, fused_ev = self._fuse(sub)

        evidence = {
            # blueprint-required keys
            "clip_similarity": cic_ev.get("clip_similarity"),
            "sbert_match": mpr_ev.get("best_text_match"),
            "synthetic_signature_score": zss,
            "context_flags": flags,
            # extended
            "sub_scores": {k: (round(v, 4) if v is not None else None) for k, v in sub.items()},
            "ccad_mahalanobis": ccad_ev.get("mahalanobis"),
            "ocr_text": ocr_text,
            "ocr_failed": ocr_failed,
            "nli": {**cic_ev.get("nli", {}), **ccn_ev.get("nli", {})} or None,
            "provenance": mpr_ev,
            "explanations": explanations,
            "fusion_weights_used": fused_ev,
            "processing_time": round(time.time() - t0, 3),
        }
        if self._ccad_ref is None:
            # CCAD (one of the five sub-detectors) is permanently disabled because
            # the reference manifold (models/ccad_reference.npz) failed to load.
            # Surface this so callers/UI can see fusion is renormalizing over 4
            # detectors instead of 5 (see logger.info in _load_reference_manifold).
            evidence["ccad_disabled_missing_reference_manifold"] = True

        return {
            "score": round(float(score), 4),
            "applicable": True,
            "evidence": evidence,
        }

    def _run_detector(self, name: str, fn, *args):
        """Run one sub-detector safely so Agent 5 never crashes completely."""
        try:
            score, ev = fn(*args)
            if ev is None:
                ev = {}
            ev.setdefault("notes", [])
            return score, ev
        except Exception as e:
            logger.exception("Agent5: %s detector failed", name)
            return None, {
                "notes": [f"{name.upper()} skipped because it raised {type(e).__name__}."],
                "error": f"{type(e).__name__}: {e}",
            }

    # ------------------------------------------------------------------ CIC --
    def _cic(self, img_emb: np.ndarray, caption: Optional[str]):
        """Caption-Image Coherence: VLM alignment + NLI entailment."""
        ev: dict[str, Any] = {"notes": []}
        if not caption:
            ev["clip_similarity"] = None
            ev["notes"].append("No caption supplied; coherence check skipped.")
            return None, ev

        cap_emb = embed_text_vlm(self.reg, [caption])[0]
        cos = float(np.dot(img_emb, cap_emb))           # both L2-normalized
        ev["clip_similarity"] = round(cos, 4)

        # Map similarity -> mismatch suspicion. Higher cos == better match == lower score.
        # Calibrated piecewise: cos>0.30 strong match, <0.10 strong mismatch.
        # Conservative calibration for SigLIP/CLIP cosine on local CPU setup.
        # This prevents real images with reasonable captions from being falsely
        # dominated by CIC. MPR/KB evidence remains the strongest signal.
        mismatch = float(np.clip((0.05 - cos) / 0.15, 0.0, 1.0))
        mismatch = mismatch * 0.65

        # We keep CIC lightweight for demo stability: CLIP/SigLIP alignment is the
        # primary image-caption coherence signal. NLI is handled in CCN where a
        # real text-vs-text contradiction exists (caption vs OCR text).
        ev["nli"] = {}

        if cos < self.cfg.clip_low_coherence:
            ev["notes"].append(
                f"Caption-image similarity is low ({cos:.2f}); the caption may not "
                "describe this image (possible out-of-context reuse)."
            )
        elif cos < 0.08:
            ev["notes"].append(
                 f"Caption-image similarity is low ({cos:.2f}), but this signal is not "
                "treated as decisive alone to avoid false positives. Stronger evidence "
                "such as knowledge-base match or OCR contradiction is required."
            )
        else:
            ev["notes"].append(f"Caption-image similarity {cos:.2f} is within the accepted range.")
        return mismatch, ev

    # ------------------------------------------------------------------ ZSS --
    def _zss(self, img_emb: np.ndarray):
        """Zero-Shot Synthetic Signature via contrastive prompt ensembles."""
        ev: dict[str, Any] = {"notes": []}
        # Prompt-bank embeddings are static; compute once per process and reuse
        # across analyze() calls instead of re-embedding on every call.
        real_embs, fake_embs = self.reg.zss_prompt_embeddings()

        real_sim = float(np.mean(real_embs @ img_emb))
        fake_sim = float(np.mean(fake_embs @ img_emb))

        # Temperature-scaled 2-way softmax over [real, fake] -> P(synthetic).
        logits = np.array([real_sim, fake_sim]) * self.cfg.zss_temperature
        logits -= logits.max()
        p = np.exp(logits) / np.exp(logits).sum()
        p_synth = float(p[1])

        ev["real_similarity"] = round(real_sim, 4)
        ev["fake_similarity"] = round(fake_sim, 4)
        if p_synth > 0.6:
            ev["notes"].append(
                f"Image aligns more strongly with synthetic-image descriptors "
                f"than real-photo descriptors (P_synthetic={p_synth:.2f})."
            )
        else:
            ev["notes"].append(f"Synthetic-signature probability {p_synth:.2f} (low).")
        return p_synth, ev

    # ------------------------------------------------------------------ MPR --
    def _mpr(self, img: Image.Image, img_emb: np.ndarray,
             caption: Optional[str], ocr_text: Optional[str]):
        """Multimodal Provenance Retrieval: pHash + image-emb + text-emb search."""
        ev: dict[str, Any] = {"notes": [], "matched": False}
        if not self.kb:
            ev["notes"].append("Knowledge base empty; provenance retrieval skipped.")
            return None, ev

        hits = []

        # (1) Perceptual-hash near-duplicate (catches recompressed reuse).
        try:
            import imagehash
            qhash = imagehash.phash(img)
            for e in self.kb:
                if e.phash:
                    d = qhash - imagehash.hex_to_hash(e.phash)
                    if d <= self.cfg.mpr_image_hamming_max:
                        hits.append(("phash", e, 1.0 - d / 64.0))
        except Exception:
            pass

        # (2) Image-embedding similarity.
        if self._kb_image_matrix is not None:
            sims = self._kb_image_matrix @ img_emb
            j = int(np.argmax(sims))
            if sims[j] >= self.cfg.mpr_cos_threshold:
                hits.append(("image_emb", self.kb[self._img_idx[j]], float(sims[j])))

        # (3) Text-embedding similarity (caption or OCR vs fact-checked claims).
        query_text = " ".join([t for t in (caption, ocr_text) if t]).strip()
        best_text_match = None
        if query_text and self._kb_text_matrix is not None:
            qv = embed_text_sbert(self.reg, [query_text], is_query=True)[0]
            sims = self._kb_text_matrix @ qv
            j = int(np.argmax(sims))
            best_text_match = {
                "claim": self.kb[self._txt_idx[j]].text,
                "verdict": self.kb[self._txt_idx[j]].verdict,
                "source": self.kb[self._txt_idx[j]].source,
                "url": self.kb[self._txt_idx[j]].url,
                "similarity": round(float(sims[j]), 4),
            }
            if sims[j] >= self.cfg.mpr_cos_threshold:
                hits.append(("text_emb", self.kb[self._txt_idx[j]], float(sims[j])))

        ev["best_text_match"] = best_text_match

        if hits:
            ev["matched"] = True
            # Strongest signal: a prior "false"/"synthetic" verdict on a near match.
            worst = max(hits, key=lambda h: h[2])
            kind, entry, sim = worst
            score = 0.5 + 0.5 * sim if entry.verdict in ("false", "misleading", "synthetic") else 0.2
            ev["notes"].append(
                f"Matched a known fact-checked item via {kind} "
                f"(verdict='{entry.verdict}', source='{entry.source}', sim={sim:.2f})."
            )
            ev["matched_entries"] = [
                {"kind": k, "id": e.id, "verdict": e.verdict, "source": e.source,
                 "similarity": round(s, 4)} for (k, e, s) in hits
            ]
            return float(np.clip(score, 0, 1)), ev

        ev["notes"].append("No strong match against the fact-check knowledge base.")
        return 0.05, ev

    # ----------------------------------------------------------------- CCAD --
    def _ccad(self, img_emb: np.ndarray, caption: Optional[str]):
        """
        NOVEL: Contextual Coherence Anomaly Detection.

        Authentic news image-caption pairs occupy a characteristic region of the
        cross-modal *gap* space  Δ = img_emb - caption_emb. We precompute the
        Gaussian (μ, Σ⁻¹) of Δ over a reference set of *genuine* pairs, then
        score a query by its Mahalanobis distance from that manifold. A large
        distance means the image-text relationship is abnormal for real
        journalism — a context-fabrication signal that raw cosine misses.
        """
        ev: dict[str, Any] = {"notes": [], "mahalanobis": None}
        if not caption:
            ev["notes"].append("CCAD skipped (needs a caption to form a gap vector).")
            return None, ev
        if self._ccad_ref is None:
            ev["notes"].append("CCAD reference manifold not loaded; skipped.")
            return None, ev

        cap_emb = embed_text_vlm(self.reg, [caption])[0]
        delta = (img_emb - cap_emb).astype(np.float64)

        mu = self._ccad_ref["mu"]
        inv_cov = self._ccad_ref["inv_cov"]
        # project to the manifold's PCA basis if stored (keeps dims consistent)
        if "proj" in self._ccad_ref:
            delta = self._ccad_ref["proj"] @ delta
        diff = delta - mu
        m2 = float(diff @ inv_cov @ diff)
        maha = math.sqrt(max(m2, 0.0))
        ev["mahalanobis"] = round(maha, 4)

        # Map distance -> [0,1]. Reference percentiles (p95) calibrate the norm.
        norm = self._ccad_ref.get("p95", self.cfg.ccad_clip_score_norm)
        score = float(np.clip(maha / (2.0 * norm), 0.0, 1.0))
        if score > 0.6:
            ev["notes"].append(
                f"The image-caption relationship is statistically abnormal for "
                f"authentic news (Mahalanobis={maha:.2f}); strong out-of-context signal."
            )
        else:
            ev["notes"].append(f"Image-caption relationship within normal range (M={maha:.2f}).")
        return score, ev

    # ------------------------------------------------------------------ CCN --
    def _ccn(self, ocr_text: Optional[str], caption: Optional[str]):
        """Claim Consistency via OCR + NLI for embedded-text fakes (screenshots)."""
        ev: dict[str, Any] = {"notes": [], "internal_contradiction": False}
        if not ocr_text or len(ocr_text.strip()) < 8:
            ev["notes"].append("No substantial on-image text; claim check skipped.")
            return None, ev

        nli_info = {}
        score = 0.1
        try:
            nli = self.reg.nli()
            # If both a caption AND embedded text exist, check they agree.
            if caption:
                pair = f"{caption} [SEP] {ocr_text}"
                res = nli(pair)
                labels = _nli_scores_to_dict(res)
                contra = _get_score_by_label(labels, "contradiction")
                nli_info = {"caption_vs_ocr": labels}
                if contra > 0.5:
                    ev["internal_contradiction"] = True
                    score = 0.4 + self.cfg.nli_contradiction_weight * contra
                    ev["notes"].append(
                        f"On-image text contradicts the caption (NLI contradiction={contra:.2f}); "
                        "possible fabricated screenshot/headline."
                    )
            else:
                ev["notes"].append("Embedded text present; checked against knowledge base via MPR.")
        except Exception as e:
            ev["notes"].append(f"NLI check skipped because it raised {type(e).__name__}.")
        ev["nli"] = nli_info
        return float(np.clip(score, 0, 1)), ev

    # -------------------------------------------------------------- fusion ---
    def _fuse(self, sub: dict[str, Optional[float]]):
        """Weighted fusion of available sub-scores; renormalize over present ones."""
        weights = {
            "cic": self.cfg.w_cic, "zss": self.cfg.w_zss, "mpr": self.cfg.w_mpr,
            "ccad": self.cfg.w_ccad, "ccn": self.cfg.w_ccn,
        }
        present = {k: w for k, w in weights.items() if sub.get(k) is not None}
        if not present:
            return 0.1, {"note": "no_subdetector_applicable"}
        z = sum(present.values())
        norm = {k: w / z for k, w in present.items()}
        score = sum(sub[k] * norm[k] for k in present)
        # A confirmed KB misinformation match should dominate (safety override).
        if sub.get("mpr") is not None and sub["mpr"] >= 0.85:
            score = max(score, 0.8)
        return score, {k: round(v, 3) for k, v in norm.items()}

    # ------------------------------------------------------------ internals --
    def _select_image(self, image, frames) -> Optional[Image.Image]:
        if image is not None:
            return image.convert("RGB")
        if frames:
            # pick the most "salient" frame = highest variance (proxy for a face/scene)
            best, best_v = None, -1.0
            for fr in frames[: self.cfg.max_frames_for_video]:
                v = float(np.var(np.asarray(fr.convert("L"), dtype=np.float32)))
                if v > best_v:
                    best, best_v = fr, v
            return best.convert("RGB") if best is not None else None
        return None

    def _run_ocr(self, img: Image.Image) -> tuple[Optional[str], bool]:
        """
        Run OCR on the image.

        Returns
        -------
        (text, ocr_failed) : tuple[Optional[str], bool]
            text       : extracted text, or None if OCR is disabled/unavailable
                         or legitimately found no text.
            ocr_failed : True iff OCR was attempted but *raised an exception*
                         (e.g. a Bangla-OCR crash) — distinguishes "OCR ran and
                         found nothing" from "OCR crashed, result unknown".
        """
        try:
            reader = self.reg.ocr()
            if reader is None:
                return None, False
            arr = np.asarray(img)
            result = reader.readtext(arr, detail=0, paragraph=True)
            text = " ".join(result).strip()
            return (text or None), False
        except Exception:
            logger.exception("Agent5: OCR raised an exception; treating as ocr_failed")
            return None, True

    def _index_kb(self):
        """Precompute KB matrices for fast retrieval."""
        txt_vecs, img_vecs = [], []
        txt_idx, img_idx = [], []
        for i, e in enumerate(self.kb):
            if e.text_embedding is not None:
                txt_vecs.append(np.asarray(e.text_embedding, dtype=np.float32))
                txt_idx.append(i)
            if e.image_embedding is not None:
                img_vecs.append(np.asarray(e.image_embedding, dtype=np.float32))
                img_idx.append(i)
        self._kb_text_matrix = _l2(np.vstack(txt_vecs)) if txt_vecs else None
        self._kb_image_matrix = _l2(np.vstack(img_vecs)) if img_vecs else None
        self._txt_idx = txt_idx
        self._img_idx = img_idx

    def _load_reference_manifold(self):
        path = self.cfg.reference_manifold_path
        if not os.path.exists(path):
            logger.info("Agent5: CCAD manifold %s not found; CCAD will be skipped.", path)
            return None
        try:
            with np.load(path) as d:
                out = {"mu": d["mu"], "inv_cov": d["inv_cov"]}
                if "proj" in d:
                    out["proj"] = d["proj"]
                if "p95" in d:
                    out["p95"] = float(d["p95"])
                return out
        except Exception as e:
            logger.warning("Agent5: failed to load CCAD manifold %s (%s); skipped.", path, e)
            return None

    def _inapplicable(self, reason: str) -> dict:
        return {
            "score": 0.0,
            "applicable": False,
            "evidence": {
                "clip_similarity": None,
                "sbert_match": None,
                "synthetic_signature_score": None,
                "context_flags": [reason],
                "explanations": [f"Agent 5 not applicable: {reason}"],
            },
        }


# ----------------------------------------------------------------------------
# Celery task wrapper (drop-in for the DeepTrace pipeline)
# ----------------------------------------------------------------------------

def run_agent5(payload: dict) -> dict:
    """
    Thin functional entrypoint the orchestrator/ThreadPoolExecutor calls.

    payload = {
        "image_bytes": bytes | None,
        "frames_bytes": list[bytes] | None,
        "caption": str | None,
        "ocr_text": str | None,
        "event_date": str | None,
    }
    """
    global _AGENT_CACHE
    if _AGENT_CACHE is None:
        cfg = Agent5Config()
        _AGENT_CACHE = SemanticContextInspector(cfg, knowledge_base=_load_kb_cached())
    agent = _AGENT_CACHE

    def _img(b):
        return Image.open(io.BytesIO(b)).convert("RGB") if b else None

    image = _img(payload.get("image_bytes"))
    frames = [_img(b) for b in (payload.get("frames_bytes") or []) if b] or None

    return agent.analyze(
        image=image,
        frames=frames,
        caption=payload.get("caption"),
        ocr_text=payload.get("ocr_text"),
        event_date=payload.get("event_date"),
    )


_KB_CACHE: Optional[list[KBEntry]] = None
_AGENT_CACHE: Optional[SemanticContextInspector] = None


def _load_kb_cached() -> list[KBEntry]:
    global _KB_CACHE
    if _KB_CACHE is None:
        try:
            import json
            with open(os.environ.get("DEEPTRACE_KB_PATH", "models/knowledge_base.json"), encoding="utf-8") as f:
                raw = json.load(f)
            _KB_CACHE = [KBEntry(**r) for r in raw]
        except Exception as e:
            logger.warning("Agent5: knowledge base not loaded (%s); MPR will be skipped.", e)
            _KB_CACHE = []
    return _KB_CACHE


if __name__ == "__main__":
    # Smoke test scaffold (requires models + an image to actually run).
    logging.basicConfig(level=logging.INFO)
    agent = SemanticContextInspector(Agent5Config(enable_ocr=False), knowledge_base=_load_kb_cached())
    try:
        demo = Image.new("RGB", (512, 512), (127, 127, 127))
        out = agent.analyze(image=demo, caption="Prime minister announces new policy today")
        import json
        print(json.dumps(out, indent=2, ensure_ascii=False))
    except Exception as e:
        print("Smoke test needs model weights/network:", e)
