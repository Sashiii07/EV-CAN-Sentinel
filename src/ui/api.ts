import type {
  BenchmarkResponse,
  DatasetSummaryResponse,
  ExplainabilityPayload,
  ReplayResponse,
  RuntimeStateResponse,
  SentinelSettings,
} from "./types";

async function requestJson<T>(url: string, options?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error((data as { error?: string }).error || `Request failed (${res.status})`);
  }
  return data as T;
}

export const sentinelApi = {
  getDatasetSummary: () => requestJson<DatasetSummaryResponse>("/api/dataset/summary"),
  uploadCapture: (filename: string, content: string) =>
    requestJson<{ uploaded_file: string; summary: DatasetSummaryResponse }>(
      "/api/dataset/upload",
      {
        method: "POST",
        body: JSON.stringify({ filename, content }),
      }
    ),
  clearUploads: () =>
    requestJson<{ cleared: boolean; summary: DatasetSummaryResponse }>(
      "/api/dataset/clear-uploads",
      { method: "POST" }
    ),
  getRuntimeState: () => requestJson<RuntimeStateResponse>("/api/detection/results"),
  analyzeTraffic: (settings: SentinelSettings) =>
    requestJson<RuntimeStateResponse>("/api/detection/analyze", {
      method: "POST",
      body: JSON.stringify(settings),
    }),
  trainAndBenchmark: (settings: SentinelSettings) =>
    requestJson<{ benchmark: BenchmarkResponse; analysis_summary: Record<string, unknown> }>(
      "/api/models/train",
      {
        method: "POST",
        body: JSON.stringify(settings),
      }
    ),
  getBenchmarks: () => requestJson<BenchmarkResponse>("/api/models/comparison"),
  runReplay: (playbackSpeed: number, maxFrames = 320, windowSize = 50) =>
    requestJson<ReplayResponse>("/api/detection/replay", {
      method: "POST",
      body: JSON.stringify({
        playback_speed: playbackSpeed,
        max_frames: maxFrames,
        window_size: windowSize,
      }),
    }),
  acknowledgeAlert: (alertId: string) =>
    requestJson<{ acknowledged: boolean; alert_id: string }>(
      `/api/alerts/${encodeURIComponent(alertId)}/ack`,
      { method: "POST" }
    ),
  getExplanation: (itemId: string) =>
    requestJson<ExplainabilityPayload>(`/api/explainability/${encodeURIComponent(itemId)}`),
};
