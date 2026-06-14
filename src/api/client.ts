export type Verdict = "MANIPULATED" | "AUTHENTIC" | "UNCERTAIN";

export interface AgentProgress {
  agent_name: string;
  display_name: string;
  status: "PENDING" | "RUNNING" | "DONE" | "SKIPPED";
  score?: number | null;
}

export interface StatusResponse {
  task_id: string;
  scan_id: string;
  progress: number;
  complete: boolean;
  agents: AgentProgress[];
}

export interface AnalyzeResponse {
  scan_id: string;
  task_id: string;
  message: string;
}

export interface AgentResult {
  agent_id?: string;
  agent_name: string;
  display_name: string;
  score: number;
  applicable: boolean;
  evidence: {
    summary: string;
    details: Record<string, unknown>;
    detected_anomalies: string[];
  };
}

export interface SuspiciousRegion {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  label?: string;
  severity?: number;
  source?: string;
}

export interface VisualizationSummary {
  heatmap_source?: string;
  overlay_source?: string;
  reference_frame_note?: string;
  region_count?: number;
  generated_from?: string[];
}

export interface ReportResponse {
  scan_id: string;
  verdict: Verdict;
  confidence: number;
  uncertainty: number;
  agent_scores: Record<string, number>;
  agent_results: AgentResult[];
  suspicious_regions: SuspiciousRegion[];
  heatmap_base64: string;
  heatmap_url?: string | null;
  overlay_url?: string | null;
  original_media_url?: string | null;
  original_frame_url?: string | null;
  media_mime?: string | null;
  visualization_summary?: VisualizationSummary;
  report_en: string;
  report_bn: string;
  anomaly_timeline: Array<{ timestamp: number; severity: number; label: string }>;
  processing_time: number;
  file_type: "image" | "video" | "text";
  input_text?: string | null;
  filename: string;
  timestamp: string;
  demo_mode: boolean;
  raw_deeptrace?: Record<string, unknown>;
}

// Some PaaS blueprints provide cross-service references as bare values.
// Render's `fromService`/`property: host` in particular returns just the
// service *slug* (e.g. "deeptrace-backend-xxxx"), not the full
// "<slug>.onrender.com" hostname -- reconstruct it for bare, dot-less values
// before assuming https://.
const _rawApiBase = import.meta.env.VITE_API_URL || "";
let _apiBase = _rawApiBase;
if (_apiBase && !/^https?:\/\//i.test(_apiBase) && !_apiBase.startsWith("/")) {
  if (!_apiBase.includes(".")) {
    _apiBase = `${_apiBase}.onrender.com`;
  }
  _apiBase = `https://${_apiBase}`;
}
const API_BASE = _apiBase;

async function handleResponse<T>(res: Response): Promise<T> {
  if (!res.ok) {
    const text = await res.text();
    throw new Error(text || `Request failed (${res.status})`);
  }
  return res.json() as Promise<T>;
}

export function resolveBackendUrl(url?: string | null): string | null {
  if (!url) return null;
  if (url.startsWith("data:") || url.startsWith("blob:") || /^https?:\/\//i.test(url)) {
    return url;
  }
  if (!API_BASE) return url;
  const base = API_BASE.replace(/\/+$/, "");
  const path = url.startsWith("/") ? url : `/${url}`;
  return `${base}${path}`;
}

export async function analyzeMedia(file: File | null, demoMode: boolean, semanticText = ""): Promise<AnalyzeResponse> {
  const form = new FormData();
  if (file) {
    form.append("file", file);
  }
  // Explicit boolean coercion (rather than a bare String(...)) guarantees the
  // FastAPI-recognized "true"/"false" literals even if a non-boolean value
  // (e.g. from a loosened type or stray form state) is ever passed in.
  form.append("demo_mode", demoMode ? "true" : "false");
  form.append("semantic_text", semanticText);
  form.append("caption", semanticText);

  const res = await fetch(`${API_BASE}/analyze`, {
    method: "POST",
    body: form,
  });
  return handleResponse<AnalyzeResponse>(res);
}

export async function getStatus(taskId: string): Promise<StatusResponse> {
  const res = await fetch(`${API_BASE}/status/${taskId}`);
  return handleResponse<StatusResponse>(res);
}

export async function getReport(scanId: string): Promise<ReportResponse> {
  const res = await fetch(`${API_BASE}/report/${scanId}`);
  return handleResponse<ReportResponse>(res);
}

export function getReportPdfUrl(scanId: string): string {
  return resolveBackendUrl(`/report/${scanId}/pdf`) ?? `${API_BASE}/report/${scanId}/pdf`;
}

export async function checkHealth(): Promise<boolean> {
  try {
    // Use /api/health (the endpoint main.py's root response advertises) so
    // this stays correct once nginx's /api/ proxy block is added (Critical #1);
    // the backend also registers a plain /health alias for the same handler.
    const res = await fetch(`${API_BASE}/api/health`);
    return res.ok;
  } catch {
    return false;
  }
}
