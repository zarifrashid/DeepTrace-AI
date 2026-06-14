import { useEffect, useMemo, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { motion } from "motion/react";
import {
  Activity,
  AlertTriangle,
  ArrowLeft,
  Database,
  Download,
  FileText,
  Image as ImageIcon,
  Languages,
  Layers,
  Link as LinkIcon,
  ScanLine,
  ShieldCheck,
} from "lucide-react";
import { AppShell } from "../components/AppShell";
import {
  getReport,
  getReportPdfUrl,
  resolveBackendUrl,
  type AgentResult,
  type ReportResponse,
  type SuspiciousRegion,
  type Verdict,
} from "../api/client";

const VERDICT_STYLE: Record<Verdict, { bg: string; text: string; border: string; glow: string }> = {
  MANIPULATED: {
    bg: "bg-red-500/10",
    text: "text-red-400",
    border: "border-red-500/30",
    glow: "shadow-red-500/10",
  },
  AUTHENTIC: {
    bg: "bg-emerald-500/10",
    text: "text-emerald-400",
    border: "border-emerald-500/30",
    glow: "shadow-emerald-500/10",
  },
  UNCERTAIN: {
    bg: "bg-amber-500/10",
    text: "text-amber-400",
    border: "border-amber-500/30",
    glow: "shadow-amber-500/10",
  },
};

type HeatmapMode = "original" | "heatmap" | "overlay";

type RawDeepTrace = Record<string, unknown>;

function pct(value?: number | null, digits = 0) {
  return `${(((value ?? 0) as number) * 100).toFixed(digits)}%`;
}

function asRecord(value: unknown): Record<string, unknown> {
  return value && typeof value === "object" && !Array.isArray(value) ? (value as Record<string, unknown>) : {};
}

function asArray(value: unknown): unknown[] {
  return Array.isArray(value) ? value : [];
}

const SHORT_VALUE_MAX_DEPTH = 4;

function shortValue(value: unknown, depth = 0, seen: Set<unknown> = new Set()): string {
  if (value === null || value === undefined) return "—";
  if (typeof value === "number") return Number.isInteger(value) ? String(value) : value.toFixed(4);
  if (typeof value === "boolean") return value ? "true" : "false";
  if (typeof value === "string") return value.length > 180 ? `${value.slice(0, 180)}…` : value;
  if (typeof value === "object") {
    if (depth >= SHORT_VALUE_MAX_DEPTH) return Array.isArray(value) ? "[…]" : "{…}";
    if (seen.has(value)) return "[circular]";
    seen.add(value);
    if (Array.isArray(value)) {
      return value.slice(0, 5).map((v) => shortValue(v, depth + 1, seen)).join(", ") || "[]";
    }
    return Object.entries(value as Record<string, unknown>)
      .slice(0, 4)
      .map(([k, v]) => `${k}: ${shortValue(v, depth + 1, seen)}`)
      .join("; ");
  }
  return String(value);
}

const REPORT_TEXT_MAX_LENGTH = 20000;

function truncateReportText(text: string): string {
  if (text.length <= REPORT_TEXT_MAX_LENGTH) return text;
  return `${text.slice(0, REPORT_TEXT_MAX_LENGTH)}\n\n… (report truncated, ${text.length - REPORT_TEXT_MAX_LENGTH} more characters not shown)`;
}

function ConfidenceGauge({ confidence, uncertainty }: { confidence: number; uncertainty: number }) {
  const radius = 54;
  const circumference = 2 * Math.PI * radius;
  const offset = circumference - confidence * circumference;

  return (
    <div className="relative w-40 h-40 mx-auto">
      <svg className="w-full h-full -rotate-90" viewBox="0 0 140 140">
        <circle cx="70" cy="70" r={radius} fill="none" stroke="#1f2937" strokeWidth="10" />
        <motion.circle
          cx="70"
          cy="70"
          r={radius}
          fill="none"
          stroke="#00d1ff"
          strokeWidth="10"
          strokeLinecap="round"
          strokeDasharray={circumference}
          initial={{ strokeDashoffset: circumference }}
          animate={{ strokeDashoffset: offset }}
          transition={{ duration: 1.2, ease: "easeOut" }}
        />
      </svg>
      <div className="absolute inset-0 flex flex-col items-center justify-center">
        <span className="text-2xl font-bold font-mono">{pct(confidence)}</span>
        <span className="text-[10px] text-zinc-500 font-mono">±{pct(uncertainty)}</span>
      </div>
    </div>
  );
}

function RegionBoxes({ regions }: { regions: SuspiciousRegion[] }) {
  if (!regions.length) return null;
  return (
    <div className="absolute inset-0 pointer-events-none">
      {regions.slice(0, 8).map((region, index) => {
        if (![region.x1, region.y1, region.x2, region.y2].every((v) => Number.isFinite(v))) {
          return null;
        }
        const x1 = Math.max(0, Math.min(1, region.x1));
        const y1 = Math.max(0, Math.min(1, region.y1));
        const x2 = Math.max(0, Math.min(1, region.x2));
        const y2 = Math.max(0, Math.min(1, region.y2));
        return (
          <div
            key={`${region.label}-${index}`}
            className="absolute border border-amber-300/80 bg-amber-300/5 shadow-[0_0_22px_rgba(251,191,36,0.20)]"
            style={{
              left: `${x1 * 100}%`,
              top: `${y1 * 100}%`,
              width: `${Math.max(0.5, (x2 - x1) * 100)}%`,
              height: `${Math.max(0.5, (y2 - y1) * 100)}%`,
            }}
          >
            <span className="absolute left-1 top-1 max-w-[220px] truncate rounded bg-black/80 px-1.5 py-0.5 text-[9px] font-mono uppercase tracking-wider text-amber-200">
              {region.source || "Fusion"} · {pct(region.severity ?? 0, 0)}
            </span>
          </div>
        );
      })}
    </div>
  );
}

function EmptyVisual({ label }: { label: string }) {
  return (
    <div className="absolute inset-0 flex flex-col items-center justify-center gap-3 bg-zinc-950 text-zinc-600">
      <ImageIcon className="h-9 w-9" />
      <span className="font-mono text-xs uppercase tracking-[0.25em]">{label}</span>
    </div>
  );
}

function VisualEvidencePanel({ report }: { report: ReportResponse }) {
  const [heatmapMode, setHeatmapMode] = useState<HeatmapMode>("overlay");
  const originalMediaUrl = resolveBackendUrl(report.original_media_url);
  const originalFrameUrl = resolveBackendUrl(report.original_frame_url) || originalMediaUrl;
  const heatmapUrl =
    resolveBackendUrl(report.heatmap_url) ||
    (report.heatmap_base64 ? `data:image/png;base64,${report.heatmap_base64}` : null);
  const overlayUrl = resolveBackendUrl(report.overlay_url);
  const visualSummary = report.visualization_summary || {};

  const showOriginal = heatmapMode === "original";
  const showHeatmap = heatmapMode === "heatmap";
  const showOverlay = heatmapMode === "overlay";

  return (
    <div className="rounded-2xl border border-white/10 bg-zinc-950/60 p-6 space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-sm font-mono uppercase tracking-widest text-zinc-400">Suspicion Heatmap</h2>
          <p className="mt-1 text-xs text-zinc-600">
            Original media, generated forensic heatmap, and fused overlay are connected to backend artifacts.
          </p>
        </div>
        <div className="flex gap-2 text-xs">
          {(["original", "heatmap", "overlay"] as const).map((mode) => (
            <button
              key={mode}
              type="button"
              onClick={() => setHeatmapMode(mode)}
              className={`px-3 py-1.5 rounded-full border capitalize cursor-pointer ${
                heatmapMode === mode
                  ? "border-electric-400 text-electric-400 bg-electric-400/10"
                  : "border-white/10 text-zinc-400 hover:text-white"
              }`}
            >
              {mode}
            </button>
          ))}
        </div>
      </div>

      <div className="relative aspect-video max-w-3xl mx-auto rounded-xl overflow-hidden bg-zinc-950 border border-white/10 shadow-2xl shadow-black/30">
        {showOriginal && report.file_type === "text" && report.input_text && (
          <div className="absolute inset-0 overflow-auto bg-black p-6 text-left">
            <p className="mb-3 font-mono text-[10px] uppercase tracking-[0.25em] text-electric-400">Submitted Text Evidence</p>
            <p className="whitespace-pre-wrap text-sm leading-relaxed text-white/75">{report.input_text}</p>
          </div>
        )}
        {showOriginal && report.file_type === "video" && originalMediaUrl && (
          <video src={originalMediaUrl} className="absolute inset-0 h-full w-full object-contain bg-black" controls />
        )}
        {showOriginal && report.file_type !== "text" && !(report.file_type === "video" && originalMediaUrl) && originalFrameUrl && (
          <img src={originalFrameUrl} alt="Original uploaded media" className="absolute inset-0 h-full w-full object-contain bg-black" />
        )}

        {showHeatmap && heatmapUrl && (
          <img src={heatmapUrl} alt="Backend generated suspicion heatmap" className="absolute inset-0 h-full w-full object-contain bg-black" />
        )}

        {showOverlay && overlayUrl && (
          <img src={overlayUrl} alt="Original media and heatmap overlay" className="absolute inset-0 h-full w-full object-contain bg-black" />
        )}
        {showOverlay && !overlayUrl && originalFrameUrl && heatmapUrl && (
          <>
            <img src={originalFrameUrl} alt="Original reference frame" className="absolute inset-0 h-full w-full object-contain bg-black" />
            <img src={heatmapUrl} alt="Heatmap overlay" className="absolute inset-0 h-full w-full object-contain opacity-80 mix-blend-screen" />
            <RegionBoxes regions={report.suspicious_regions || []} />
          </>
        )}

        {showOriginal && report.file_type !== "text" && !originalMediaUrl && !originalFrameUrl && <EmptyVisual label="Original media artifact unavailable" />}
        {showHeatmap && !heatmapUrl && <EmptyVisual label="Heatmap artifact unavailable" />}
        {showOverlay && !overlayUrl && (!originalFrameUrl || !heatmapUrl) && <EmptyVisual label="Overlay artifact unavailable" />}
      </div>

      <div className="grid grid-cols-1 md:grid-cols-3 gap-3 text-xs">
        <div className="rounded-xl border border-white/10 bg-black/30 p-3">
          <p className="font-mono uppercase tracking-widest text-zinc-500">Heatmap Source</p>
          <p className="mt-2 text-white/70 leading-relaxed">{visualSummary.heatmap_source || "Backend heatmap artifact"}</p>
        </div>
        <div className="rounded-xl border border-white/10 bg-black/30 p-3">
          <p className="font-mono uppercase tracking-widest text-zinc-500">Overlay Source</p>
          <p className="mt-2 text-white/70 leading-relaxed">{visualSummary.overlay_source || "Original media + heatmap blend"}</p>
        </div>
        <div className="rounded-xl border border-white/10 bg-black/30 p-3">
          <p className="font-mono uppercase tracking-widest text-zinc-500">Regions</p>
          <p className="mt-2 text-white/70 leading-relaxed">
            {visualSummary.region_count ?? report.suspicious_regions.length} suspicious / attention region(s)
          </p>
        </div>
      </div>
    </div>
  );
}

function MetricCard({ label, value, sub }: { label: string; value: string; sub?: string }) {
  return (
    <div className="rounded-xl border border-white/10 bg-black/30 p-4">
      <p className="font-mono text-[10px] uppercase tracking-[0.22em] text-zinc-500">{label}</p>
      <p className="mt-2 text-lg font-semibold text-white">{value}</p>
      {sub && <p className="mt-1 text-xs text-zinc-500">{sub}</p>}
    </div>
  );
}

function EvidenceTable({ title, data }: { title: string; data: Record<string, unknown> }) {
  const entries = Object.entries(data).filter(([, v]) => v !== undefined && v !== null).slice(0, 12);
  if (!entries.length) return null;
  return (
    <div className="rounded-xl border border-white/10 bg-black/30 overflow-hidden">
      <div className="border-b border-white/10 px-4 py-3">
        <p className="font-mono text-[10px] uppercase tracking-[0.22em] text-zinc-500">{title}</p>
      </div>
      <div className="divide-y divide-white/5">
        {entries.map(([key, value]) => (
          <div key={key} className="grid grid-cols-1 sm:grid-cols-[220px_1fr] gap-2 px-4 py-3 text-xs">
            <span className="font-mono text-zinc-500 break-words">{key}</span>
            <span className="text-white/75 break-words">{shortValue(value)}</span>
          </div>
        ))}
      </div>
    </div>
  );
}

// Coerces a raw field to a display string, only trusting primitives. Objects
// and arrays (which `String()` would render as "[object Object]") fall back
// to `fallback` instead of silently producing a meaningless string.
function fieldString(value: unknown, fallback: string): string {
  if (typeof value === "string" && value.length > 0) return value;
  if (typeof value === "number" || typeof value === "boolean") return String(value);
  return fallback;
}

function AgentFindingCard({ agent, rawAgent }: { agent: AgentResult; rawAgent?: Record<string, unknown> }) {
  const status = fieldString(rawAgent?.status, agent.applicable ? "completed" : "not_applicable");
  const backend = fieldString(rawAgent?.model_backend, "backend");
  const verdict = fieldString(rawAgent?.verdict, "UNCERTAIN");
  const confidence = typeof rawAgent?.confidence === "number" ? rawAgent.confidence : undefined;
  const uncertainty = typeof rawAgent?.uncertainty === "number" ? rawAgent.uncertainty : undefined;
  const evidence = asRecord(agent.evidence.details);
  const dominant = asArray(evidence.dominant_artifacts || evidence.context_flags || evidence.explanations);

  return (
    <div className="rounded-2xl border border-white/10 bg-zinc-950/70 p-5 space-y-4">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <h3 className="text-base font-semibold text-white">{agent.display_name}</h3>
          <p className="mt-1 text-xs text-zinc-500">{agent.agent_name} · {status} · {backend}</p>
        </div>
        <div className="text-right">
          <p className="font-mono text-lg text-electric-400">{agent.applicable ? pct(agent.score) : "N/A"}</p>
          <p className="text-[10px] uppercase tracking-widest text-zinc-500">{verdict}</p>
        </div>
      </div>

      <div className="grid grid-cols-3 gap-2 text-center text-xs">
        <div className="rounded-lg bg-black/40 border border-white/5 p-2">
          <p className="text-zinc-500">Score</p>
          <p className="font-mono text-white">{pct(agent.score)}</p>
        </div>
        <div className="rounded-lg bg-black/40 border border-white/5 p-2">
          <p className="text-zinc-500">Conf.</p>
          <p className="font-mono text-white">{confidence == null ? "—" : pct(confidence)}</p>
        </div>
        <div className="rounded-lg bg-black/40 border border-white/5 p-2">
          <p className="text-zinc-500">Uncert.</p>
          <p className="font-mono text-white">{uncertainty == null ? "—" : `±${pct(uncertainty)}`}</p>
        </div>
      </div>

      <p className="text-sm leading-relaxed text-white/70">{agent.evidence.summary}</p>

      {agent.evidence.detected_anomalies.length > 0 && (
        <div className="space-y-2">
          <p className="font-mono text-[10px] uppercase tracking-[0.22em] text-zinc-500">Detected Notes</p>
          <div className="flex flex-wrap gap-2">
            {agent.evidence.detected_anomalies.slice(0, 6).map((item) => (
              <span key={item} className="rounded-full border border-amber-400/20 bg-amber-400/5 px-2.5 py-1 text-[11px] text-amber-100/80">
                {item}
              </span>
            ))}
          </div>
        </div>
      )}

      {dominant.length > 0 && (
        <div className="space-y-2">
          <p className="font-mono text-[10px] uppercase tracking-[0.22em] text-zinc-500">Dominant Evidence</p>
          <div className="flex flex-wrap gap-2">
            {dominant.slice(0, 6).map((item, idx) => (
              <span key={`${idx}-${shortValue(item)}`} className="rounded-full border border-electric-400/20 bg-electric-400/5 px-2.5 py-1 text-[11px] text-electric-100/80">
                {shortValue(item)}
              </span>
            ))}
          </div>
        </div>
      )}

      <EvidenceTable title="Evidence Snapshot" data={evidence} />
    </div>
  );
}

function ProfessionalReport({ report, lang }: { report: ReportResponse; lang: "en" | "bn" }) {
  const raw = asRecord(report.raw_deeptrace) as RawDeepTrace;
  const rawAgents = asRecord(raw.agent_results);
  const weights = asRecord(raw.attention_weights || raw.weights_used);
  const interactions = asArray(raw.cross_modal_interactions);
  const primarySignals = asArray(raw.primary_signals);
  const highRiskAgents = asArray(raw.high_risk_agents);
  const missingModalities = asArray(raw.missing_modalities);
  const warnings = asArray(raw.warnings);
  const debug = asRecord(raw.debug);
  const llmMetadata = asRecord(raw.llm_metadata);
  const reportQuality = asRecord(raw.report_quality_checks);

  if (lang === "bn") {
    return (
      <pre className="whitespace-pre-wrap text-sm text-white/75 leading-relaxed font-sans max-h-[620px] overflow-y-auto rounded-xl border border-white/10 bg-black/30 p-5">
        {truncateReportText(report.report_bn)}
      </pre>
    );
  }

  return (
    <div className="space-y-6">
      <div className="rounded-2xl border border-white/10 bg-black/30 p-5">
        <div className="flex items-center gap-2 text-electric-400 mb-3">
          <ShieldCheck className="h-4 w-4" />
          <h3 className="font-mono text-xs uppercase tracking-[0.25em]">Executive Forensic Summary</h3>
        </div>
        <p className="text-sm leading-relaxed text-white/75">
          DeepTrace classified this submission as <span className="font-semibold text-white">{report.verdict}</span> with {pct(report.confidence, 1)} confidence and ±{pct(report.uncertainty, 1)} uncertainty. The decision combines agent-level evidence, backend fusion scores, attention weights, missing modality checks, and generated visual artifacts rather than a single generic AI score.
        </p>
      </div>

      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
        <MetricCard label="Fusion Score" value={pct(typeof raw.fusion_score === "number" ? raw.fusion_score : report.confidence, 1)} sub="Cross-agent suspicion level" />
        <MetricCard label="Raw Score" value={pct(typeof raw.raw_score === "number" ? raw.raw_score : report.confidence, 1)} sub="Before calibration" />
        <MetricCard label="Agent Agreement" value={shortValue(raw.agent_agreement)} sub="Consensus across available agents" />
        <MetricCard label="Report Source" value={shortValue(raw.report_source || raw.explanation_backend || "DeepTrace reporter")} sub="Narrative generation layer" />
      </div>

      <div className="rounded-2xl border border-white/10 bg-zinc-950/70 p-5 space-y-4">
        <div className="flex items-center gap-2 text-electric-400">
          <Layers className="h-4 w-4" />
          <h3 className="font-mono text-xs uppercase tracking-[0.25em]">Fusion, Cross-Validation & Decision Reasoning</h3>
        </div>
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
          <EvidenceTable title="Attention / Fusion Weights" data={weights} />
          <EvidenceTable
            title="Decision Context"
            data={{
              verdict: report.verdict,
              recommendation: raw.recommendation,
              primary_signals: primarySignals,
              high_risk_agents: highRiskAgents,
              missing_modalities: missingModalities,
              fusion_backend: raw.fusion_backend,
            }}
          />
        </div>
        {interactions.length > 0 && (
          <div className="rounded-xl border border-white/10 bg-black/30 p-4">
            <p className="font-mono text-[10px] uppercase tracking-[0.22em] text-zinc-500">Cross-Modal Interactions</p>
            <div className="mt-3 space-y-2">
              {interactions.slice(0, 8).map((item, idx) => (
                <p key={idx} className="text-xs leading-relaxed text-white/70">• {shortValue(item)}</p>
              ))}
            </div>
          </div>
        )}
      </div>

      <div className="space-y-4">
        <div className="flex items-center gap-2 text-electric-400">
          <ScanLine className="h-4 w-4" />
          <h3 className="font-mono text-xs uppercase tracking-[0.25em]">Agent Output Evidence</h3>
        </div>
        {report.agent_results.map((agent) => {
          // Prefer a direct key lookup via agent_id (raw_deeptrace.agent_results
          // is keyed "agent_1".."agent_5"). Fall back to name-based matching for
          // older cached reports that don't carry agent_id.
          let rawAgent = agent.agent_id ? asRecord(rawAgents[agent.agent_id]) : undefined;
          if (!rawAgent || Object.keys(rawAgent).length === 0) {
            rawAgent = Object.values(rawAgents).find((candidate) => {
              const rec = asRecord(candidate);
              return rec.agent_name === agent.agent_name || rec.display_name === agent.display_name;
            }) as Record<string, unknown> | undefined;
          }
          return (
            <div key={agent.agent_name}>
              <AgentFindingCard agent={agent} rawAgent={rawAgent} />
            </div>
          );
        })}
      </div>

      <div className="rounded-2xl border border-white/10 bg-zinc-950/70 p-5 space-y-4">
        <div className="flex items-center gap-2 text-electric-400">
          <Database className="h-4 w-4" />
          <h3 className="font-mono text-xs uppercase tracking-[0.25em]">Artifacts, Metadata & Quality Controls</h3>
        </div>
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
          <EvidenceTable
            title="Media / Artifact Metadata"
            data={{
              scan_id: report.scan_id,
              filename: report.filename,
              file_type: report.file_type,
              input_text: report.input_text,
              media_mime: report.media_mime,
              original_media_url: report.original_media_url,
              original_frame_url: report.original_frame_url,
              heatmap_url: report.heatmap_url,
              overlay_url: report.overlay_url,
              processing_time_seconds: report.processing_time,
              timestamp: report.timestamp,
            }}
          />
          <EvidenceTable
            title="Visualization Provenance"
            data={{
              heatmap_source: report.visualization_summary?.heatmap_source,
              overlay_source: report.visualization_summary?.overlay_source,
              reference_frame_note: report.visualization_summary?.reference_frame_note,
              generated_from: report.visualization_summary?.generated_from,
              suspicious_region_count: report.visualization_summary?.region_count,
            }}
          />
        </div>
        {report.suspicious_regions.length > 0 && (
          <div className="rounded-xl border border-white/10 bg-black/30 overflow-hidden">
            <div className="border-b border-white/10 px-4 py-3">
              <p className="font-mono text-[10px] uppercase tracking-[0.22em] text-zinc-500">Suspicious Regions</p>
            </div>
            <div className="divide-y divide-white/5">
              {report.suspicious_regions.slice(0, 10).map((region, idx) => (
                <div key={`${region.label}-${idx}`} className="grid grid-cols-1 md:grid-cols-[1fr_120px_170px] gap-2 px-4 py-3 text-xs">
                  <span className="text-white/75">{region.label || "Attention region"}</span>
                  <span className="font-mono text-electric-400">{region.source || "Fusion"}</span>
                  <span className="font-mono text-zinc-500">severity {pct(region.severity ?? 0, 1)}</span>
                </div>
              ))}
            </div>
          </div>
        )}
      </div>

      {(warnings.length > 0 || Object.keys(debug).length > 0 || Object.keys(llmMetadata).length > 0 || Object.keys(reportQuality).length > 0) && (
        <div className="rounded-2xl border border-white/10 bg-zinc-950/70 p-5 space-y-4">
          <div className="flex items-center gap-2 text-amber-300">
            <AlertTriangle className="h-4 w-4" />
            <h3 className="font-mono text-xs uppercase tracking-[0.25em]">Warnings, Debug Signals & Report Quality</h3>
          </div>
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
            <EvidenceTable title="Warnings / Limitations" data={{ warnings }} />
            <EvidenceTable title="LLM / Report Metadata" data={{ ...llmMetadata, ...reportQuality, debug }} />
          </div>
        </div>
      )}

      <div className="rounded-2xl border border-white/10 bg-black/30 p-5">
        <div className="flex items-center gap-2 text-electric-400 mb-3">
          <FileText className="h-4 w-4" />
          <h3 className="font-mono text-xs uppercase tracking-[0.25em]">Backend Narrative Report</h3>
        </div>
        <pre className="whitespace-pre-wrap text-sm text-white/70 leading-relaxed font-sans max-h-[620px] overflow-y-auto">
          {truncateReportText(report.report_en)}
        </pre>
      </div>
    </div>
  );
}

export default function ReportPage() {
  const { scanId } = useParams<{ scanId: string }>();
  const [report, setReport] = useState<ReportResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [lang, setLang] = useState<"en" | "bn">("en");

  useEffect(() => {
    let cancelled = false;
    setReport(null);
    setError(null);
    if (!scanId) return;
    getReport(scanId)
      .then((data) => {
        if (!cancelled) setReport(data);
      })
      .catch((err) => {
        if (!cancelled) setError(err instanceof Error ? err.message : "Failed to load report");
      });
    return () => {
      cancelled = true;
    };
  }, [scanId]);

  const style = useMemo(() => (report ? VERDICT_STYLE[report.verdict] : VERDICT_STYLE.UNCERTAIN), [report]);

  if (error) {
    return (
      <AppShell>
        <div className="max-w-3xl mx-auto px-5 py-20 text-center space-y-4">
          <p className="text-red-400">{error}</p>
          <Link to="/analyze" className="text-electric-400 hover:underline text-sm">
            Back to Analyze
          </Link>
        </div>
      </AppShell>
    );
  }

  if (!report) {
    return (
      <AppShell>
        <div className="max-w-3xl mx-auto px-5 py-20 text-center text-zinc-500">
          Loading forensic report…
        </div>
      </AppShell>
    );
  }

  return (
    <AppShell>
      <div className="max-w-6xl mx-auto px-5 sm:px-8 py-12 space-y-10">
        <Link
          to="/analyze"
          className="inline-flex items-center gap-2 text-sm text-zinc-400 hover:text-white transition-colors"
        >
          <ArrowLeft className="w-4 h-4" />
          Analyze Another
        </Link>

        <div className={`rounded-2xl border ${style.border} ${style.bg} ${style.glow} p-6 sm:p-8`}>
          <div className="grid grid-cols-1 lg:grid-cols-[1fr_auto] gap-6 items-center">
            <div className="text-center lg:text-left">
              <p className="font-mono text-xs uppercase tracking-[0.25em] text-zinc-400 mb-2">Forensic Verdict</p>
              <h1 className={`text-3xl sm:text-5xl font-bold ${style.text}`}>{report.verdict}</h1>
              <p className="text-white/60 text-sm mt-3">
                {report.filename} · {report.file_type} · processed in {report.processing_time}s
                {report.demo_mode ? " · demo mode" : ""}
              </p>
            </div>
            <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-2 gap-3">
              <MetricCard label="Confidence" value={pct(report.confidence, 1)} />
              <MetricCard label="Uncertainty" value={`±${pct(report.uncertainty, 1)}`} />
              <MetricCard label="Agents" value={String(report.agent_results.length)} />
              <MetricCard label="Regions" value={String(report.suspicious_regions.length)} />
            </div>
          </div>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-[360px_1fr] gap-8">
          <div className="rounded-2xl border border-white/10 bg-zinc-950/60 p-6 space-y-4">
            <h2 className="text-sm font-mono uppercase tracking-widest text-zinc-400">Confidence Gauge</h2>
            <ConfidenceGauge confidence={report.confidence} uncertainty={report.uncertainty} />
          </div>

          <div className="rounded-2xl border border-white/10 bg-zinc-950/60 p-6 space-y-4">
            <h2 className="text-sm font-mono uppercase tracking-widest text-zinc-400">Agent Scores</h2>
            <div className="space-y-3">
              {report.agent_results.map((agent) => (
                <div key={agent.agent_name}>
                  <div className="flex justify-between text-xs mb-1">
                    <span className="text-white/80 truncate pr-2">{agent.display_name}</span>
                    <span className="font-mono text-electric-400 shrink-0">
                      {agent.applicable ? pct(agent.score) : "N/A"}
                    </span>
                  </div>
                  <div className="h-2 bg-zinc-900 rounded-full overflow-hidden">
                    <div
                      className="h-full bg-electric-400/80 rounded-full transition-all duration-700"
                      style={{ width: `${agent.applicable ? agent.score * 100 : 0}%` }}
                    />
                  </div>
                </div>
              ))}
            </div>
          </div>
        </div>

        <VisualEvidencePanel report={report} />

        {report.anomaly_timeline.length > 0 && (
          <div className="rounded-2xl border border-white/10 bg-zinc-950/60 p-6 space-y-3">
            <div className="flex items-center gap-2 text-electric-400">
              <Activity className="h-4 w-4" />
              <h2 className="text-sm font-mono uppercase tracking-widest text-zinc-400">Anomaly Timeline</h2>
            </div>
            <div className="flex flex-wrap gap-2">
              {report.anomaly_timeline.map((entry) => (
                <span
                  key={`${entry.timestamp}-${entry.label}`}
                  className="text-xs font-mono px-3 py-1.5 rounded-full border border-white/10 bg-black/40"
                >
                  {entry.timestamp.toFixed(1)}s · {entry.label} · {pct(entry.severity)}
                </span>
              ))}
            </div>
          </div>
        )}

        <div className="rounded-2xl border border-white/10 bg-zinc-950/60 p-6 space-y-6">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <h2 className="text-sm font-mono uppercase tracking-widest text-zinc-400">Forensic Report</h2>
              <p className="mt-1 text-xs text-zinc-600">Structured investigation output built from backend agent results, fusion data, artifacts, metadata, and narrative report.</p>
            </div>
            <div className="flex items-center gap-2">
              {report.heatmap_url && (
                <a
                  href={resolveBackendUrl(report.heatmap_url) || undefined}
                  target="_blank"
                  rel="noreferrer"
                  className="hidden sm:inline-flex items-center gap-1.5 text-xs px-3 py-1.5 rounded-full border border-white/10 hover:border-electric-400/40 cursor-pointer"
                >
                  <LinkIcon className="w-3.5 h-3.5" />
                  Heatmap
                </a>
              )}
              <button
                type="button"
                onClick={() => setLang(lang === "en" ? "bn" : "en")}
                className="inline-flex items-center gap-1.5 text-xs px-3 py-1.5 rounded-full border border-white/10 hover:border-electric-400/40 cursor-pointer"
              >
                <Languages className="w-3.5 h-3.5" />
                {lang === "en" ? "বাংলা" : "English"}
              </button>
              <a
                href={getReportPdfUrl(report.scan_id)}
                className="inline-flex items-center gap-1.5 text-xs px-3 py-1.5 rounded-full bg-white text-black font-medium hover:bg-white/90"
              >
                <Download className="w-3.5 h-3.5" />
                Download PDF
              </a>
            </div>
          </div>

          <ProfessionalReport report={report} lang={lang} />
        </div>
      </div>
    </AppShell>
  );
}
