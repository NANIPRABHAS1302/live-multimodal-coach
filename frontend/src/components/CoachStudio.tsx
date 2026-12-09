"use client";

import React, { useCallback, useEffect, useRef, useState } from "react";
import {
  Code2,
  Mic,
  MicOff,
  Play,
  Radio,
  RefreshCw,
  Send,
  Terminal,
  Wifi,
  WifiOff,
} from "lucide-react";
import { RubricTelemetryPanel } from "@/components/RubricTelemetryPanel";
import { WhiteboardVisionPanel } from "@/components/WhiteboardVisionPanel";
import {
  MODE_OPTIONS,
  type CoachingMode,
  type FeedEntry,
  type LatencyStats,
  type RubricScores,
  type SessionSummary,
  type TurnMetrics,
  type WSServerMessage,
} from "@/types/coach";

interface SpeechRecognitionAlternativeLike {
  transcript: string;
}

interface SpeechRecognitionResultLike {
  isFinal: boolean;
  length: number;
  [index: number]: SpeechRecognitionAlternativeLike;
}

interface SpeechRecognitionEventLike {
  results: {
    length: number;
    [index: number]: SpeechRecognitionResultLike;
  };
}

interface SpeechRecognitionLike {
  continuous: boolean;
  interimResults: boolean;
  lang: string;
  onstart: (() => void) | null;
  onend: (() => void) | null;
  onerror: ((event: { error: string }) => void) | null;
  onresult: ((event: SpeechRecognitionEventLike) => void) | null;
  start: () => void;
  stop: () => void;
}

declare global {
  interface Window {
    SpeechRecognition?: new () => SpeechRecognitionLike;
    webkitSpeechRecognition?: new () => SpeechRecognitionLike;
  }
}

const API_BASE =
  process.env.NEXT_PUBLIC_API_URL?.replace(/\/$/, "") || "http://127.0.0.1:8000";
const WS_BASE =
  process.env.NEXT_PUBLIC_WS_URL?.replace(/\/$/, "") || "ws://127.0.0.1:8000";

const DEFAULT_RUBRIC: RubricScores = {
  clarity: 65,
  technical_depth: 55,
  structure: 55,
  visual_alignment: 50,
  overall: 56,
};

const DEFAULT_LATENCY: LatencyStats = {
  count: 0,
  avg_ms: 0,
  p50_ms: 0,
  p95_ms: 0,
  within_budget_pct: 100,
  target_budget_ms: 250,
};

export function CoachStudio() {
  const [mode, setMode] = useState<CoachingMode>("system_design");
  const [prompt, setPrompt] = useState<string>(MODE_OPTIONS[0].defaultPrompt);
  const [sessionId, setSessionId] = useState<string | null>(null);
  const [connected, setConnected] = useState<boolean>(false);
  const [connecting, setConnecting] = useState<boolean>(false);
  const [connectionError, setConnectionError] = useState<string | null>(null);
  const [provider, setProvider] = useState<string>("local");
  const [samplingIntervalMs, setSamplingIntervalMs] = useState<number>(1500);

  const [rubric, setRubric] = useState<RubricScores>(DEFAULT_RUBRIC);
  const [latencyMs, setLatencyMs] = useState<number | null>(null);
  const [withinBudget, setWithinBudget] = useState<boolean>(true);
  const [latencyStats, setLatencyStats] = useState<LatencyStats>(DEFAULT_LATENCY);
  const [latestMetrics, setLatestMetrics] = useState<TurnMetrics | null>(null);
  const [feed, setFeed] = useState<FeedEntry[]>([]);

  const [transcriptDraft, setTranscriptDraft] = useState<string>("");
  const [transcriptLog, setTranscriptLog] = useState<string[]>([]);
  const [isRecording, setIsRecording] = useState<boolean>(false);
  const [micMessage, setMicMessage] = useState<string | null>(null);

  const [codeLanguage, setCodeLanguage] = useState<string>("python");
  const [codeDraft, setCodeDraft] = useState<string>(
    `def get_or_put(cache: dict, key: str, value: int) -> int:\n    # O(1) lookup with boundary guard\n    if not key:\n        raise ValueError("empty key")\n    cache[key] = value\n    return cache[key]`
  );

  const wsRef = useRef<WebSocket | null>(null);
  const recognitionRef = useRef<SpeechRecognitionLike | null>(null);

  const disconnectWs = useCallback(() => {
    if (wsRef.current) {
      wsRef.current.close();
      wsRef.current = null;
    }
    setConnected(false);
  }, []);

  useEffect(() => {
    return () => {
      disconnectWs();
      recognitionRef.current?.stop();
    };
  }, [disconnectWs]);

  const sendWsFrame = useCallback((type: string, payload: unknown): boolean => {
    const ws = wsRef.current;
    if (!ws || ws.readyState !== WebSocket.OPEN) {
      setConnectionError("WebSocket is offline. Start a live session first.");
      return false;
    }
    ws.send(JSON.stringify({ type, payload }));
    return true;
  }, []);

  const startSession = useCallback(async () => {
    disconnectWs();
    setConnecting(true);
    setConnectionError(null);

    try {
      const response = await fetch(`${API_BASE}/api/sessions`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ mode, prompt: prompt.trim() || null }),
      });

      if (!response.ok) {
        throw new Error(`Backend responded with HTTP ${response.status}`);
      }

      const session: SessionSummary = await response.json();
      setSessionId(session.session_id);
      setPrompt(session.prompt);
      setProvider(session.provider);
      setRubric(session.latest_rubric);
      setLatencyStats(session.latency_stats);
      setFeed([]);
      setTranscriptLog([]);
      setLatestMetrics(null);

      const ws = new WebSocket(`${WS_BASE}/ws/coach/${session.session_id}`);
      wsRef.current = ws;

      ws.onopen = () => {
        setConnected(true);
        setConnecting(false);
      };

      ws.onclose = () => {
        setConnected(false);
        setConnecting(false);
      };

      ws.onerror = () => {
        setConnectionError(
          `Could not connect WebSocket to ${WS_BASE}. Ensure FastAPI backend is running.`
        );
        setConnecting(false);
      };

      ws.onmessage = (event) => {
        const msg: WSServerMessage = JSON.parse(event.data);
        if (msg.type === "session_ready") {
          if (msg.rubric) setRubric(msg.rubric);
          if (msg.latency_stats) setLatencyStats(msg.latency_stats);
          if (msg.provider) setProvider(msg.provider);
          if (msg.frame_sampling_interval_ms) {
            setSamplingIntervalMs(msg.frame_sampling_interval_ms);
          }
        } else if (msg.type === "pong" && typeof msg.latency_ms === "number") {
          setLatencyMs(msg.latency_ms);
          setWithinBudget(true);
        } else if (msg.type === "coaching_update") {
          if (msg.rubric) setRubric(msg.rubric);
          if (typeof msg.latency_ms === "number") setLatencyMs(msg.latency_ms);
          if (typeof msg.within_budget === "boolean") {
            setWithinBudget(msg.within_budget);
          }
          if (msg.latency_stats) setLatencyStats(msg.latency_stats);
          if (msg.metrics) setLatestMetrics(msg.metrics);
          if (msg.nudges && msg.nudges.length > 0) {
            const ts = msg.timestamp || new Date().toISOString();
            const newEntries: FeedEntry[] = msg.nudges.map((nudge, idx) => ({
              id: `${ts}-${idx}-${Math.random().toString(36).slice(2, 7)}`,
              eventType: msg.event_type || "update",
              nudge,
              latencyMs: msg.latency_ms ?? 0,
              timestamp: ts,
            }));
            setFeed((prev) => [...newEntries, ...prev].slice(0, 60));
          }
        } else if (msg.type === "error" && msg.message) {
          setConnectionError(msg.message);
        }
      };
    } catch (err) {
      setConnecting(false);
      setConnectionError(
        err instanceof Error
          ? `${err.message}. Start FastAPI on ${API_BASE}.`
          : "Unable to create session."
      );
    }
  }, [disconnectWs, mode, prompt]);

  const handleModeChange = (nextMode: CoachingMode) => {
    setMode(nextMode);
    const match = MODE_OPTIONS.find((opt) => opt.id === nextMode);
    if (match) setPrompt(match.defaultPrompt);
  };

  const handleStreamTranscript = useCallback(
    (overrideText?: string) => {
      const text = (overrideText ?? transcriptDraft).trim();
      if (!text) return;
      if (sendWsFrame("transcript", { text })) {
        setTranscriptLog((prev) => [...prev, text]);
        if (!overrideText) setTranscriptDraft("");
      }
    },
    [sendWsFrame, transcriptDraft]
  );

  const toggleMic = () => {
    setMicMessage(null);
    const SpeechRec =
      typeof window !== "undefined"
        ? window.SpeechRecognition || window.webkitSpeechRecognition
        : undefined;

    if (!SpeechRec) {
      setMicMessage(
        "Web Speech API is unavailable in this browser. Use the manual transcript composer below."
      );
      return;
    }

    if (isRecording && recognitionRef.current) {
      recognitionRef.current.stop();
      return;
    }

    const rec = new SpeechRec();
    rec.continuous = true;
    rec.interimResults = false;
    rec.lang = "en-US";
    rec.onstart = () => setIsRecording(true);
    rec.onend = () => setIsRecording(false);
    rec.onerror = (evt) => {
      setIsRecording(false);
      setMicMessage(`Mic capture stopped: ${evt.error}`);
    };
    rec.onresult = (event) => {
      const last = event.results[event.results.length - 1];
      if (last && last.isFinal) {
        const spoken = last[0]?.transcript?.trim();
        if (spoken) handleStreamTranscript(spoken);
      }
    };
    recognitionRef.current = rec;
    rec.start();
  };

  const handleSendCode = () => {
    if (!codeDraft.trim()) return;
    sendWsFrame("code", { code: codeDraft, language: codeLanguage });
  };

  const handleSendFrame = useCallback(
    (dataUrl: string) => {
      sendWsFrame("frame", { frame_base64: dataUrl });
    },
    [sendWsFrame]
  );

  return (
    <div className="min-h-screen flex flex-col">
      {/* Studio Top Bar */}
      <header className="sticky top-0 z-20 border-b border-obsidian-700 bg-obsidian-950/90 backdrop-blur-md px-5 py-3.5">
        <div className="max-w-[1440px] mx-auto flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-3">
            <span
              className={`h-2.5 w-2.5 rounded-full transition ${
                connected
                  ? "bg-crimson-500 shadow-[0_0_12px_#ef4444] animate-pulse"
                  : "bg-zinc-600"
              }`}
            />
            <span className="font-bold tracking-wider text-sm text-white">
              LIVE MULTIMODAL COACH
            </span>
            <span className="px-2 py-0.5 rounded-full border border-crimson-900 bg-crimson-600/20 font-mono text-[11px] text-red-300">
              NEXT.JS 15 STUDIO
            </span>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <span
              className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full border font-mono text-xs ${
                connected
                  ? "border-emerald-500/40 bg-emerald-500/10 text-emerald-300"
                  : "border-obsidian-700 bg-obsidian-850 text-zinc-400"
              }`}
            >
              {connected ? (
                <Wifi className="w-3.5 h-3.5" />
              ) : (
                <WifiOff className="w-3.5 h-3.5" />
              )}
              {connected ? `WS LIVE (${sessionId})` : "WS OFFLINE"}
            </span>
            <button
              type="button"
              disabled={!connected}
              onClick={() => sendWsFrame("ping", { client_ts: Date.now() })}
              className="px-2.5 py-1 rounded-lg border border-obsidian-700 bg-obsidian-800 hover:border-zinc-500 disabled:opacity-40 font-mono text-xs text-zinc-200 flex items-center gap-1"
            >
              <Radio className="w-3.5 h-3.5 text-crimson-500" /> Ping
            </button>
          </div>
        </div>
      </header>

      <main className="max-w-[1440px] w-full mx-auto px-5 py-5 flex flex-col gap-4 flex-1">
        {/* Session Configuration Strip */}
        <section className="rounded-xl border border-obsidian-700 bg-obsidian-850 p-3.5 grid grid-cols-1 lg:grid-cols-[210px_1fr_auto] gap-3 items-center">
          <select
            aria-label="Coaching Mode"
            value={mode}
            onChange={(e) => handleModeChange(e.target.value as CoachingMode)}
            className="rounded-lg border border-obsidian-700 bg-obsidian-950 px-3 py-2 text-sm text-zinc-100 focus:border-crimson-500 focus:outline-none"
          >
            {MODE_OPTIONS.map((opt) => (
              <option key={opt.id} value={opt.id}>
                {opt.label}
              </option>
            ))}
          </select>

          <input
            type="text"
            value={prompt}
            onChange={(e) => setPrompt(e.target.value)}
            placeholder="Interview prompt..."
            className="rounded-lg border border-obsidian-700 bg-obsidian-950 px-3 py-2 text-sm text-zinc-100 focus:border-crimson-500 focus:outline-none"
          />

          <button
            type="button"
            disabled={connecting}
            onClick={startSession}
            className="px-4 py-2 rounded-lg bg-crimson-600 hover:bg-crimson-700 disabled:opacity-50 text-sm font-semibold text-white flex items-center justify-center gap-2 shadow-crimson transition"
          >
            {connecting ? (
              <RefreshCw className="w-4 h-4 animate-spin" />
            ) : (
              <Play className="w-4 h-4" />
            )}
            {sessionId ? "New Live Session" : "Start Live Session"}
          </button>
        </section>

        {connectionError && (
          <div className="rounded-lg border border-crimson-700/70 bg-red-950/40 px-4 py-2.5 text-xs text-red-200 flex items-center justify-between gap-2">
            <span>{connectionError}</span>
            <button
              type="button"
              onClick={() => setConnectionError(null)}
              className="text-red-300 hover:text-white font-mono"
            >
              DISMISS
            </button>
          </div>
        )}

        {/* Main Dual-Column Studio */}
        <section className="grid grid-cols-1 xl:grid-cols-[1.35fr_0.95fr] gap-4 items-start">
          {/* Left Capture Column */}
          <div className="flex flex-col gap-4">
            {/* Voice & Manual Transcript Capture */}
            <div className="rounded-xl border border-obsidian-700 bg-obsidian-850 p-4 flex flex-col gap-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <Terminal className="w-4 h-4 text-crimson-500" />
                  <span className="text-xs font-bold uppercase tracking-widest text-zinc-300">
                    Voice &amp; Transcript Stream
                  </span>
                </div>
                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    onClick={toggleMic}
                    className={`px-3 py-1.5 rounded-lg border text-xs font-semibold flex items-center gap-1.5 transition ${
                      isRecording
                        ? "border-crimson-500 bg-crimson-600/25 text-red-200 animate-pulse"
                        : "border-obsidian-700 bg-obsidian-800 text-zinc-200 hover:border-zinc-500"
                    }`}
                  >
                    {isRecording ? (
                      <>
                        <MicOff className="w-3.5 h-3.5" /> Stop Mic
                      </>
                    ) : (
                      <>
                        <Mic className="w-3.5 h-3.5" /> Live Mic (Web Speech)
                      </>
                    )}
                  </button>
                  <button
                    type="button"
                    disabled={!connected || !transcriptDraft.trim()}
                    onClick={() => handleStreamTranscript()}
                    className="px-3 py-1.5 rounded-lg bg-crimson-600 hover:bg-crimson-700 disabled:opacity-40 text-xs font-semibold text-white flex items-center gap-1.5 shadow-crimson"
                  >
                    <Send className="w-3.5 h-3.5" /> Stream Chunk
                  </button>
                </div>
              </div>

              {micMessage && (
                <div className="text-xs text-amber-300 bg-amber-950/30 border border-amber-800/50 rounded-lg px-3 py-2">
                  {micMessage}
                </div>
              )}

              <textarea
                rows={3}
                value={transcriptDraft}
                onChange={(e) => setTranscriptDraft(e.target.value)}
                onKeyDown={(e) => {
                  if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
                    e.preventDefault();
                    handleStreamTranscript();
                  }
                }}
                placeholder="Speak via Live Mic or type your explanation chunk (Ctrl+Enter to stream)... Mention Big-O complexity, tradeoffs, or STAR results."
                className="w-full rounded-lg border border-obsidian-700 bg-obsidian-950 p-3 text-sm text-zinc-100 placeholder:text-zinc-500 focus:border-crimson-500 focus:outline-none resize-y"
              />

              <div className="rounded-lg border border-obsidian-700 bg-obsidian-950 px-3 py-2 text-xs text-zinc-400 max-h-24 overflow-y-auto">
                {transcriptLog.length > 0
                  ? transcriptLog.join(" ")
                  : "Cumulative live transcript will stream here."}
              </div>
            </div>

            {/* Whiteboard / Webcam / Screen Vision Panel */}
            <WhiteboardVisionPanel
              connected={connected}
              samplingIntervalMs={samplingIntervalMs}
              onSendFrame={handleSendFrame}
            />

            {/* Live Code Pad */}
            <div className="rounded-xl border border-obsidian-700 bg-obsidian-850 p-4 flex flex-col gap-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <Code2 className="w-4 h-4 text-crimson-500" />
                  <span className="text-xs font-bold uppercase tracking-widest text-zinc-300">
                    Live Code Pad
                  </span>
                </div>
                <div className="flex items-center gap-2">
                  <select
                    aria-label="Code Language"
                    value={codeLanguage}
                    onChange={(e) => setCodeLanguage(e.target.value)}
                    className="rounded-lg border border-obsidian-700 bg-obsidian-950 px-2.5 py-1 text-xs text-zinc-200 focus:border-crimson-500 focus:outline-none"
                  >
                    <option value="python">Python</option>
                    <option value="typescript">TypeScript</option>
                    <option value="go">Go</option>
                    <option value="java">Java</option>
                    <option value="cpp">C++</option>
                  </select>
                  <button
                    type="button"
                    disabled={!connected || !codeDraft.trim()}
                    onClick={handleSendCode}
                    className="px-3 py-1.5 rounded-lg bg-crimson-600 hover:bg-crimson-700 disabled:opacity-40 text-xs font-semibold text-white flex items-center gap-1.5 shadow-crimson"
                  >
                    <Send className="w-3.5 h-3.5" /> Analyze Code
                  </button>
                </div>
              </div>

              <textarea
                rows={6}
                value={codeDraft}
                onChange={(e) => setCodeDraft(e.target.value)}
                spellCheck={false}
                className="w-full rounded-lg border border-obsidian-700 bg-obsidian-950 p-3 font-mono text-xs text-zinc-100 focus:border-crimson-500 focus:outline-none resize-y"
              />
            </div>
          </div>

          {/* Right Rubric & Streaming Nudge Rail */}
          <RubricTelemetryPanel
            rubric={rubric}
            latencyMs={latencyMs}
            withinBudget={withinBudget}
            latencyStats={latencyStats}
            metrics={latestMetrics}
            provider={provider}
            feed={feed}
          />
        </section>
      </main>
    </div>
  );
}
