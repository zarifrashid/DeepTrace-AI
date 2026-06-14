import { useCallback, useEffect, useRef, useState } from "react";
import { useNavigate } from "react-router-dom";
import { motion } from "motion/react";
import { Upload, Loader2, CheckCircle2, Circle, PlayCircle } from "lucide-react";
import { AppShell } from "../components/AppShell";
import {
  analyzeMedia,
  getStatus,
  type AgentProgress,
  type StatusResponse,
} from "../api/client";

// Placeholder agent list shown before the first /status response arrives.
// `agent_name`/`display_name` mirror backend/deeptrace_core/schemas.py's
// AGENT_REGISTRY so these keys match the real agent_results entries and the
// agent cards don't remount once live status replaces this placeholder list.
const AGENT_ORDER: Array<{ agent_name: string; display_name: string }> = [
  { agent_name: "facial_geometry", display_name: "Facial Geometry Inspector" },
  { agent_name: "lighting_physics", display_name: "Lighting Physics Inspector" },
  { agent_name: "temporal_stability", display_name: "Temporal Stability Inspector" },
  { agent_name: "audio_visual_sync", display_name: "Audio-Visual Sync Inspector" },
  { agent_name: "semantic_context", display_name: "Semantic Context Inspector" },
];

function statusIcon(status: AgentProgress["status"]) {
  if (status === "DONE" || status === "SKIPPED") {
    return <CheckCircle2 className="w-4 h-4 text-electric-400" />;
  }
  if (status === "RUNNING") {
    return <Loader2 className="w-4 h-4 text-electric-400 animate-spin" />;
  }
  return <Circle className="w-4 h-4 text-zinc-600" />;
}

export default function AnalyzePage() {
  const navigate = useNavigate();
  const inputRef = useRef<HTMLInputElement>(null);
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState<string | null>(null);
  const [demoMode, setDemoMode] = useState(true);
  const [semanticText, setSemanticText] = useState("");
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [status, setStatus] = useState<StatusResponse | null>(null);

  const onFile = useCallback((selected: File | null) => {
    setError(null);
    setFile(selected);
    if (preview) URL.revokeObjectURL(preview);
    if (selected) {
      setPreview(URL.createObjectURL(selected));
    } else {
      setPreview(null);
    }
  }, [preview]);

  useEffect(() => {
    return () => {
      if (preview) URL.revokeObjectURL(preview);
    };
  }, [preview]);

  // Tracks whether this component is still mounted / the in-flight analysis
  // is still relevant. Set to true on unmount so pollUntilComplete/runAnalysis
  // stop calling setState/navigate after the user has navigated away.
  const cancelledRef = useRef(false);
  useEffect(() => {
    cancelledRef.current = false;
    return () => {
      cancelledRef.current = true;
    };
  }, []);

  // NOTE: with the current backend, POST /analyze runs the full pipeline
  // synchronously and the task is already `complete: true` by the time
  // `runAnalysis` receives its response — so this loop never actually
  // iterates in practice. It's kept (with cancellation handling) as a safety
  // net for a future async backend that returns `complete: false` while work
  // is still in progress.
  const pollUntilComplete = async (taskId: string, scanId: string) => {
    for (let i = 0; i < 120; i++) {
      if (cancelledRef.current) return;
      const next = await getStatus(taskId);
      if (cancelledRef.current) return;
      setStatus(next);
      if (next.complete) {
        if (!cancelledRef.current) navigate(`/report/${scanId}`);
        return;
      }
      await new Promise((r) => setTimeout(r, 500));
      if (cancelledRef.current) return;
    }
    throw new Error("Analysis timed out. Please try again.");
  };

  const cancelAnalysis = useCallback(() => {
    cancelledRef.current = true;
    setRunning(false);
    setStatus(null);
    setError("Analysis cancelled.");
  }, []);

  const runAnalysis = async () => {
    if (!file && !semanticText.trim()) {
      setError("Please enter text for Agent 5 or upload an image/video file first.");
      return;
    }
    cancelledRef.current = false;
    setRunning(true);
    setError(null);
    setStatus(null);

    try {
      const result = await analyzeMedia(file, demoMode, semanticText);
      if (cancelledRef.current) return;
      const initial = await getStatus(result.task_id);
      if (cancelledRef.current) return;
      setStatus(initial);

      if (initial.complete) {
        if (!cancelledRef.current) navigate(`/report/${result.scan_id}`);
        return;
      }
      await pollUntilComplete(result.task_id, result.scan_id);
    } catch (err) {
      if (!cancelledRef.current) {
        setError(err instanceof Error ? err.message : "Analysis failed");
      }
    } finally {
      if (!cancelledRef.current) setRunning(false);
    }
  };

  const agents = status?.agents ?? AGENT_ORDER.map((entry) => ({
    agent_name: entry.agent_name,
    display_name: entry.display_name,
    status: "PENDING" as const,
  }));

  return (
    <AppShell>
      <div className="max-w-4xl mx-auto px-5 sm:px-8 py-16 space-y-10">
        <div className="text-center space-y-3">
          <p className="font-mono text-xs text-electric-400 uppercase tracking-widest">
            Forensic Analysis Workbench
          </p>
          <h1 className="text-3xl sm:text-4xl font-semibold tracking-tight">
            Analyze Media
          </h1>
          <p className="text-white/55 text-sm max-w-xl mx-auto">
            Upload image/video or paste text. Five forensic agents run where applicable, Agent 5 evaluates the text/context, and an explainable report is generated in English and Bangla.
          </p>
        </div>

        {!running && (
          <motion.div
            initial={{ opacity: 0, y: 12 }}
            animate={{ opacity: 1, y: 0 }}
            className="space-y-6"
          >
            <div
              onDragOver={(e) => e.preventDefault()}
              onDrop={(e) => {
                e.preventDefault();
                const dropped = e.dataTransfer.files?.[0];
                if (dropped) onFile(dropped);
              }}
              onClick={() => inputRef.current?.click()}
              className="border border-dashed border-white/15 rounded-2xl p-10 text-center cursor-pointer hover:border-electric-400/40 hover:bg-white/[0.02] transition-all"
            >
              <Upload className="w-10 h-10 mx-auto text-electric-400 mb-4" />
              <p className="text-white font-medium">Drag & drop or click to upload</p>
              <p className="text-zinc-500 text-xs mt-2">JPG, PNG, WEBP, MP4, MOV · Max 50MB</p>
              <input
                ref={inputRef}
                type="file"
                accept="image/*,video/*"
                className="hidden"
                onChange={(e) => onFile(e.target.files?.[0] ?? null)}
              />
            </div>

            {file && preview && (
              <div className="rounded-2xl border border-white/10 bg-zinc-950/60 p-4 flex flex-col sm:flex-row gap-4 items-center">
                {file.type.startsWith("video/") ? (
                  <video src={preview} className="w-full sm:w-48 h-28 object-cover rounded-lg" controls />
                ) : (
                  <img src={preview} alt="Preview" className="w-full sm:w-48 h-28 object-cover rounded-lg" />
                )}
                <div className="flex-1 text-left space-y-1">
                  <p className="text-sm font-medium truncate">{file.name}</p>
                  <p className="text-xs text-zinc-500">{(file.size / (1024 * 1024)).toFixed(2)} MB</p>
                  <button
                    type="button"
                    onClick={() => onFile(null)}
                    className="text-xs text-zinc-400 hover:text-white"
                  >
                    Remove file
                  </button>
                </div>
              </div>
            )}

            <label className="space-y-2 block">
              <span className="block text-xs font-mono uppercase tracking-[0.22em] text-zinc-500">Agent 5 Text / Claim Input</span>
              <textarea
                value={semanticText}
                onChange={(e) => setSemanticText(e.target.value)}
                placeholder="Paste the AI-generated text, caption, claim, OCR text, or context that Agent 5 should evaluate..."
                className="min-h-32 w-full rounded-xl border border-white/10 bg-black/40 px-4 py-3 text-sm text-white placeholder:text-zinc-700 outline-none focus:border-electric-400/50"
              />
              <p className="text-[11px] leading-relaxed text-zinc-600">
                This is the only required Agent 5 field. You may also upload image/video media above when you want the full multimodal pipeline.
              </p>
            </label>

            <label className="flex items-center justify-center gap-3 text-sm text-white/70 cursor-pointer">
              <input
                type="checkbox"
                checked={demoMode}
                onChange={(e) => setDemoMode(e.target.checked)}
                className="accent-electric-400"
              />
              Demo mode — instant realistic forensic results (recommended for BuildFest submission)
            </label>

            {error && (
              <p className="text-red-400 text-sm text-center">{error}</p>
            )}

            <button
              onClick={runAnalysis}
              disabled={!file && !semanticText.trim()}
              className="btn-waitlist-glow w-full sm:w-auto mx-auto flex items-center justify-center gap-2 rounded-full bg-white text-black text-[15px] font-medium px-8 py-3.5 disabled:opacity-40 disabled:cursor-not-allowed cursor-pointer hover:bg-white/95"
            >
              <PlayCircle className="w-4 h-4" />
              Run Forensic Analysis
            </button>
          </motion.div>
        )}

        {running && (
          <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            className="space-y-6"
          >
            <div className="flex items-center justify-between text-sm">
              <span className="text-white/70">Agent pipeline running…</span>
              <span className="font-mono text-electric-400">{Math.round(status?.progress ?? 0)}%</span>
            </div>
            <div className="h-1.5 bg-zinc-900 rounded-full overflow-hidden">
              <div
                className="h-full bg-electric-400 transition-all duration-500"
                style={{ width: `${status?.progress ?? 0}%` }}
              />
            </div>

            <div className="flex items-center justify-between gap-3 text-xs text-zinc-500">
              <span>This usually takes a few seconds. If it seems stuck, you can cancel and try again.</span>
              <button
                type="button"
                onClick={cancelAnalysis}
                className="shrink-0 rounded-full border border-white/15 px-3 py-1.5 text-zinc-300 hover:border-red-400/40 hover:text-red-300 cursor-pointer"
              >
                Cancel
              </button>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
              {agents.map((agent) => (
                <div
                  key={agent.agent_name}
                  className="rounded-xl border border-white/10 bg-zinc-950/70 p-4 flex items-start gap-3"
                >
                  {statusIcon(agent.status)}
                  <div className="flex-1 min-w-0">
                    <p className="text-sm font-medium truncate">{agent.display_name}</p>
                    <p className="text-[10px] font-mono uppercase tracking-wider text-zinc-500 mt-1">
                      {agent.status}
                      {agent.score != null ? ` · ${(agent.score * 100).toFixed(0)}%` : ""}
                    </p>
                  </div>
                </div>
              ))}
            </div>
          </motion.div>
        )}
      </div>
    </AppShell>
  );
}
