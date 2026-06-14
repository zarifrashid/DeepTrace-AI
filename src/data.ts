export interface ExplainerVector {
  icon: string;
  title: string;
  tagline: string;
  explainHow: string;
  proofType: string;
  legalStandard: string;
}

export const EXPLAINER_VECTORS: ExplainerVector[] = [
  {
    icon: "Fingerprint",
    title: "Agent 1: Facial Geometry Inspector",
    tagline: "Anatomical inconsistencies reveal synthetic generation.",
    explainHow: "MediaPipe Face Mesh detects 468 3D facial landmarks while InsightFace verifies identity consistency across frames. Custom heuristics measure eye distance ratios, lip symmetry, jawline curvature, and temporal landmark drift. GAN-generated faces consistently distort geometry — asymmetrical eyes, warped ears, impossible pupil reflections, and identity drift between frames.",
    proofType: "Landmark Drift & Identity Consistency Evidence",
    legalStandard: "Reproducible Geometric Forensic Analysis"
  },
  {
    icon: "Cpu",
    title: "Agent 2: Lighting & Physics Inspector",
    tagline: "Physics violations invisible to the naked eye.",
    explainHow: "Fourier FFT analysis exposes GAN frequency-domain artifacts that pixel-level networks miss. PyWavelets provides multi-resolution texture analysis, while illumination direction estimation compares lighting consistency between the face and background. Deepfakes often composite faces with inconsistent shadows and unnatural high-frequency distributions provable in the frequency spectrum.",
    proofType: "FFT & Wavelet Domain Artifact Registry",
    legalStandard: "Mathematical Physics Violation Standard"
  },
  {
    icon: "Eye",
    title: "Agent 3: Temporal Consistency Inspector",
    tagline: "Frame-to-frame instability exposes synthetic video.",
    explainHow: "TimeSformer processes video as space-time patches to detect unnatural motion, flickering, and temporal inconsistencies. OpenCV optical flow reveals physically impossible motion vectors at face boundaries. For static images, Laplacian variance measures sharpness inconsistency between composited facial regions and backgrounds.",
    proofType: "Temporal Flicker & Optical Flow Anomaly Map",
    legalStandard: "Frame Continuity Forensic Standard"
  },
  {
    icon: "Volume2",
    title: "Agent 4: Audio-Visual Sync Inspector",
    tagline: "Phoneme-level lip sync — ignored by most competitors.",
    explainHow: "WhisperX provides word-level timestamps with native Bangla speech support. Wav2Lip extracts lip motion features and correlates them with audio energy at matching timestamps. Librosa detects audio splicing artifacts and energy discontinuities. Dubbed or replaced audio tracks — one of the strongest single indicators in deepfake cases — are verified at the phoneme level.",
    proofType: "Phoneme Alignment & Audio Splicing Audit",
    legalStandard: "Audio-Visual Synchronization Evidence Norm"
  },
  {
    icon: "Info",
    title: "Agent 5: Semantic Context Inspector",
    tagline: "Caption, OCR, and scene meaning expose misinformation.",
    explainHow: "CLIP/SigLIP2 compares uploaded image or video frames against the user-provided caption to detect semantic mismatch. SBERT evaluates whether the caption, OCR text, and detected visual evidence describe the same event, person, object, or context. OCR extraction checks visible text, screenshots, signs, news banners, and social media overlays. This agent catches cases where the media may be visually real but reused with a false claim, misleading caption, wrong location, or fabricated narrative.",
    proofType: "Caption-Image Consistency, OCR & Semantic Evidence",
    legalStandard: "Contextual Misinformation Verification Standard"
  }
];
