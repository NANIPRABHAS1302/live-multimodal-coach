"use client";

import React from "react";
import { Activity, AlertTriangle, CheckCircle2, Info, Zap } from "lucide-react";
import type {
  FeedEntry,
  LatencyStats,
  RubricScores,
  TurnMetrics,
} from "@/types/coach";

interface RubricTelemetryPanelProps {
  rubric: RubricScores;
  latencyMs: number | null;
  withinBudget: boolean;
  latencyStats: LatencyStats;
  metrics: TurnMetrics | null;
  provider: string;
  feed: FeedEntry[];
}

const METERS: Array<{ key: keyof Omit<RubricScores, "overall">; label: string }> = [
  { key: "clarity", label: "Clarity & Delivery" },
  { key: "technical_depth", label: "Technical Depth" },
  { key: "structure", label: "Structure (STAR / Tradeoffs)" },
  { key: "visual_alignment", label: "Visual Alignment" },
];

export function RubricTelemetryPanel({
  rubric,
  latencyMs,
  withinBudget,
  latencyStats,
  metrics,
  provider,
  feed,
}: RubricTelemetryPanelProps) {
  const wpm = metrics?.transcript?.wpm ?? null;
  const fillerPct =
    metrics?.transcript?.cumulative_filler_ratio != null
      ? `${(metrics.transcript.cumulative_filler_ratio * 100).toFixed(1)}%`
      : "--";
  const bigOCount = metrics?.transcript?.complexity_mentions?.length ?? 0;
  const visualDelta =
    metrics?.frame?.valid
      ? `${metrics.frame.visual_change_score.toFixed(2)} (${metrics.frame.width}×${metrics.frame.height})`
      : "--";

  return (
    <div className="flex flex-col gap-4">
      {/* Rubric Score Meters */}
      <div className="rounded-xl border border-obsidian-700 bg-obsidian-850 p-4 flex flex-col gap-4">
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <Activity className="w-4 h-4 text-crimson-500" />
            <span className="text-xs font-bold uppercase tracking-widest text-zinc-300">
              Live Rubric Telemetry
            </span>
          </div>
          <span className="px-2.5 py-0.5 rounded-full border border-obsidian-700 bg-obsidian-950 font-mono text-[11px] text-zinc-400 uppercase">
            {provider}
          </span>
        </div>

        {/* Composite Score + Latency Budget Badge */}
        <div className="rounded-xl border border-crimson-900/80 bg-gradient-to-br from-crimson-600/20 via-obsidian-900 to-obsidian-950 p-4 flex items-center justify-between">
          <div>
            <div className="text-[11px] font-mono uppercase tracking-widest text-red-300">
              Composite Score
            </div>
            <div className="text-3xl font-black font-mono text-white mt-0.5">
              {rubric.overall.toFixed(1)}
              <span className="text-sm font-normal text-zinc-400 ml-1">/100</span>
            </div>
          </div>

          <div className="text-right flex flex-col items-end gap-1">
            <span
              className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full font-mono text-xs font-semibold border ${
                withinBudget
                  ? "border-emerald-500/40 bg-emerald-500/10 text-emerald-300"
                  : "border-crimson-500/50 bg-crimson-600/20 text-red-200"
              }`}
            >
              <Zap className="w-3.5 h-3.5" />
              {latencyMs !== null ? `${latencyMs.toFixed(1)} ms` : "< 250ms target"}
            </span>
            <span className="font-mono text-[11px] text-zinc-400">
              p50: {latencyStats.p50_ms.toFixed(1)}ms &bull; p95:{" "}
              {latencyStats.p95_ms.toFixed(1)}ms
            </span>
          </div>
        </div>

        {/* 4 Dimension Bars */}
        <div className="flex flex-col gap-3">
          {METERS.map(({ key, label }) => {
            const score = rubric[key];
            return (
              <div key={key} className="flex flex-col gap-1.5">
                <div className="flex items-center justify-between text-xs">
                  <span className="text-zinc-300 font-medium">{label}</span>
                  <span className="font-mono font-bold text-red-300">
                    {score.toFixed(1)}
                  </span>
                </div>
                <div className="h-2 w-full rounded-full bg-obsidian-950 overflow-hidden border border-obsidian-700/60">
                  <div
                    className="h-full rounded-full bg-gradient-to-r from-red-900 via-crimson-600 to-crimson-500 transition-all duration-300"
                    style={{ width: `${Math.max(4, Math.min(100, score))}%` }}
                  />
                </div>
              </div>
            );
          })}
        </div>

        {/* Live Signal Telemetry Grid */}
        <div className="grid grid-cols-2 gap-2 pt-1">
          <div className="rounded-lg border border-obsidian-700 bg-obsidian-950 px-3 py-2">
            <div className="text-[10px] font-mono uppercase text-zinc-500">
              Speaking Pace
            </div>
            <div className="text-sm font-mono font-bold text-zinc-100 mt-0.5">
              {wpm !== null ? `${wpm.toFixed(0)} WPM` : "-- WPM"}
            </div>
          </div>
          <div className="rounded-lg border border-obsidian-700 bg-obsidian-950 px-3 py-2">
            <div className="text-[10px] font-mono uppercase text-zinc-500">
              Filler Ratio
            </div>
            <div className="text-sm font-mono font-bold text-zinc-100 mt-0.5">
              {fillerPct}
            </div>
          </div>
          <div className="rounded-lg border border-obsidian-700 bg-obsidian-950 px-3 py-2">
            <div className="text-[10px] font-mono uppercase text-zinc-500">
              Big-O Mentions
            </div>
            <div className="text-sm font-mono font-bold text-zinc-100 mt-0.5">
              {bigOCount}
            </div>
          </div>
          <div className="rounded-lg border border-obsidian-700 bg-obsidian-950 px-3 py-2">
            <div className="text-[10px] font-mono uppercase text-zinc-500">
              Visual Delta
            </div>
            <div className="text-sm font-mono font-bold text-zinc-100 mt-0.5 truncate">
              {visualDelta}
            </div>
          </div>
        </div>
      </div>

      {/* Streaming Coaching Nudge Feed */}
      <div className="rounded-xl border border-obsidian-700 bg-obsidian-850 p-4 flex flex-col gap-3">
        <div className="flex items-center justify-between">
          <span className="text-xs font-bold uppercase tracking-widest text-zinc-300">
            Streaming Feedback Feed
          </span>
          <span className="font-mono text-[11px] text-zinc-400">
            {feed.length} nudges
          </span>
        </div>

        <div className="flex flex-col gap-2.5 max-h-[420px] overflow-y-auto pr-1">
          {feed.length === 0 ? (
            <div className="rounded-lg border border-obsidian-700 bg-obsidian-950 p-3 text-xs text-zinc-400">
              Stream voice, code, or a whiteboard snapshot to receive instant
              sub-250ms coaching nudges here.
            </div>
          ) : (
            feed.map((entry) => {
              const severityStyle =
                entry.nudge.severity === "warning"
                  ? "border-l-crimson-500 bg-red-950/20"
                  : entry.nudge.severity === "positive"
                  ? "border-l-emerald-500 bg-emerald-950/15"
                  : "border-l-amber-500 bg-obsidian-950";

              const Icon =
                entry.nudge.severity === "warning"
                  ? AlertTriangle
                  : entry.nudge.severity === "positive"
                  ? CheckCircle2
                  : Info;

              return (
                <div
                  key={entry.id}
                  className={`rounded-lg border border-obsidian-700 border-l-4 p-3 flex flex-col gap-1 ${severityStyle}`}
                >
                  <div className="flex items-center justify-between gap-2 text-[10px] font-mono uppercase text-zinc-400">
                    <span className="flex items-center gap-1.5">
                      <Icon className="w-3.5 h-3.5 text-zinc-200" />
                      {entry.nudge.category.replace("_", " ")} &bull;{" "}
                      {entry.nudge.severity}
                    </span>
                    <span>
                      {entry.nudge.metric ? `${entry.nudge.metric} • ` : ""}
                      {entry.latencyMs.toFixed(1)}ms
                    </span>
                  </div>
                  <p className="text-sm text-zinc-100 leading-snug">
                    {entry.nudge.message}
                  </p>
                </div>
              );
            })
          )}
        </div>
      </div>
    </div>
  );
}
