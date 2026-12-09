export type CoachingMode = "system_design" | "dsa_coding" | "behavioral";

export interface RubricScores {
  clarity: number;
  technical_depth: number;
  structure: number;
  visual_alignment: number;
  overall: number;
}

export interface Nudge {
  category:
    | "clarity"
    | "technical_depth"
    | "structure"
    | "visual_alignment"
    | "pacing"
    | "code"
    | "complexity";
  severity: "positive" | "info" | "warning";
  message: string;
  metric?: string | null;
}

export interface LatencyStats {
  count: number;
  avg_ms: number;
  p50_ms: number;
  p95_ms: number;
  within_budget_pct: number;
  target_budget_ms: number;
}

export interface SessionSummary {
  session_id: string;
  mode: CoachingMode;
  prompt: string;
  provider: string;
  event_count: number;
  latest_rubric: RubricScores;
  latency_stats: LatencyStats;
  created_at: string;
  updated_at: string;
}

export interface TranscriptMetrics {
  chunk_words: number;
  total_words: number;
  chunk_fillers: number;
  filler_ratio: number;
  cumulative_filler_ratio: number;
  wpm: number | null;
  tech_terms_found: string[];
  total_tech_terms: number;
  star_stages: string[];
  structure_stages: string[];
  complexity_mentions: string[];
  quantified_metrics: string[];
}

export interface FrameMetrics {
  valid: boolean;
  width: number;
  height: number;
  aspect_ratio: number;
  byte_size: number;
  ink_density: number;
  edge_activity: number;
  visual_change_score: number;
}

export interface TurnMetrics {
  mode?: string;
  turn?: number;
  transcript?: TranscriptMetrics;
  frame?: FrameMetrics;
  code?: {
    language: string;
    line_count: number;
    estimated_complexity: string;
    code_quality_score: number;
  };
}

export interface FeedEntry {
  id: string;
  eventType: string;
  nudge: Nudge;
  latencyMs: number;
  timestamp: string;
}

export interface WSServerMessage {
  type: "session_ready" | "pong" | "coaching_update" | "error";
  session_id?: string;
  mode?: CoachingMode;
  prompt?: string;
  provider?: string;
  target_latency_ms?: number;
  frame_sampling_interval_ms?: number;
  event_type?: string;
  rubric?: RubricScores;
  nudges?: Nudge[];
  metrics?: TurnMetrics;
  latency_ms?: number;
  within_budget?: boolean;
  latency_stats?: LatencyStats;
  timestamp?: string;
  message?: string;
}

export const MODE_OPTIONS: Array<{
  id: CoachingMode;
  label: string;
  defaultPrompt: string;
}> = [
  {
    id: "system_design",
    label: "System Design",
    defaultPrompt:
      "Design a globally distributed real-time collaborative whiteboard supporting 10M DAU with sub-100ms sync latency.",
  },
  {
    id: "dsa_coding",
    label: "DSA & Live Coding",
    defaultPrompt:
      "Implement an LRU Cache with O(1) get and put operations, then explain thread-safety and eviction tradeoffs.",
  },
  {
    id: "behavioral",
    label: "Behavioral (STAR)",
    defaultPrompt:
      "Tell me about a high-stakes production outage or architectural disagreement you resolved under tight deadlines.",
  },
];
