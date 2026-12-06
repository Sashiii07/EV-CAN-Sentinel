import { useState } from "react";
import type { RuntimeStateResponse, SentinelSettings } from "../types";
import { severityTextClass } from "./DashboardOverview";

interface AttackDetectionViewProps {
  state: RuntimeStateResponse;
  settings: SentinelSettings;
  onUpdateSettings: (next: SentinelSettings) => void;
  onRunDetection: (settings: SentinelSettings) => Promise<void>;
  onInspectExplanation: (id: string) => void;
  running: boolean;
}

const OUTCOME_FILTERS = [
  "All",
  "Normal",
  "Known Attack",
  "Suspicious / Unfamiliar Traffic",
  "Low-Confidence Prediction",
];

export function AttackDetectionView({
  state,
  settings,
  onUpdateSettings,
  onRunDetection,
  onInspectExplanation,
  running,
}: AttackDetectionViewProps) {
  const [outcomeFilter, setOutcomeFilter] = useState("All");
  const [search, setSearch] = useState("");

  const filtered = state.results.filter((row) => {
    if (outcomeFilter !== "All" && row.outcome !== outcomeFilter) return false;
    if (search.trim()) {
      const q = search.trim().toLowerCase();
      return (
        row.result_id.toLowerCase().includes(q) ||
        row.can_id_hex.toLowerCase().includes(q) ||
        row.predicted_category.toLowerCase().includes(q) ||
        row.capture_id.toLowerCase().includes(q)
      );
    }
    return true;
  });

  return (
    <div className="space-y-6">
      <div className="bg-slate-900 border border-slate-800 rounded-lg p-5 flex flex-wrap items-end justify-between gap-4">
        <div className="flex flex-wrap items-center gap-4">
          <div>
            <label className="block text-xs text-slate-400 mb-1">
              Sliding Window Size
            </label>
            <div className="flex items-center gap-1 bg-slate-950 border border-slate-800 rounded-md p-1">
              {[50, 100, 200].map((ws) => (
                <button
                  key={ws}
                  type="button"
                  onClick={() => onUpdateSettings({ ...settings, window_size: ws })}
                  className={`px-3 py-1 text-xs font-mono rounded transition-colors ${
                    settings.window_size === ws
                      ? "bg-sky-500 text-slate-950 font-semibold"
                      : "text-slate-300 hover:text-white"
                  }`}
                >
                  {ws}
                </button>
              ))}
            </div>
          </div>

          <div>
            <label className="block text-xs text-slate-400 mb-1">
              Anomaly Threshold ({settings.anomaly_warn_threshold.toFixed(2)})
            </label>
            <input
              type="range"
              min={0.45}
              max={0.85}
              step={0.01}
              value={settings.anomaly_warn_threshold}
              onChange={(e) =>
                onUpdateSettings({
                  ...settings,
                  anomaly_warn_threshold: Number(e.target.value),
                })
              }
              className="w-44 accent-sky-500"
            />
          </div>
        </div>

        <button
          type="button"
          disabled={running}
          onClick={() => void onRunDetection(settings)}
          className="px-4 py-2 text-xs font-medium bg-sky-500 hover:bg-sky-400 disabled:opacity-50 text-slate-950 rounded-md transition-colors whitespace-nowrap shrink-0"
        >
          {running ? "Analyzing Traffic..." : "Run Hybrid Detection"}
        </button>
      </div>

      <div className="bg-slate-900 border border-slate-800 rounded-lg p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-1 p-1 bg-slate-950 border border-slate-800 rounded-lg">
            {OUTCOME_FILTERS.map((tab) => (
              <button
                key={tab}
                type="button"
                onClick={() => setOutcomeFilter(tab)}
                className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 ${
                  outcomeFilter === tab
                    ? "bg-slate-800 text-white"
                    : "text-slate-400 hover:text-slate-200"
                }`}
              >
                {tab}
              </button>
            ))}
          </div>

          <input
            type="text"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="Search ID, CAN ID, class..."
            className="w-full sm:w-64 px-3 py-2 text-xs bg-slate-950 border border-slate-700 rounded-md text-slate-100 placeholder-slate-500 focus:outline-none focus:border-sky-500"
          />
        </div>

        <div className="overflow-x-auto max-h-[520px] overflow-y-auto">
          <table className="w-full text-left border-collapse text-xs">
            <thead className="sticky top-0 bg-slate-900">
              <tr className="border-b border-slate-800 text-slate-400">
                <th className="py-2.5 pr-3 font-medium">Result ID</th>
                <th className="py-2.5 pr-3 font-medium">Capture</th>
                <th className="py-2.5 pr-3 font-medium">CAN ID</th>
                <th className="py-2.5 pr-3 font-medium">Fusion Outcome</th>
                <th className="py-2.5 pr-3 font-medium">Predicted</th>
                <th className="py-2.5 pr-3 font-medium">Ground Truth</th>
                <th className="py-2.5 pr-3 font-medium text-right">XGB Conf</th>
                <th className="py-2.5 pr-3 font-medium text-right">IF Score</th>
                <th className="py-2.5 pr-3 font-medium text-right">Risk</th>
                <th className="py-2.5 pr-3 font-medium">Severity</th>
                <th className="py-2.5 font-medium text-right">Action</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70">
              {filtered.map((row) => (
                <tr key={row.result_id} className="hover:bg-slate-800/40">
                  <td className="py-2 pr-3 font-mono text-slate-200">{row.result_id}</td>
                  <td className="py-2 pr-3 text-slate-300">{row.capture_id}</td>
                  <td className="py-2 pr-3 font-mono text-sky-300">0x{row.can_id_hex}</td>
                  <td className="py-2 pr-3 text-slate-200">{row.outcome}</td>
                  <td className="py-2 pr-3 text-slate-200">{row.predicted_category}</td>
                  <td className="py-2 pr-3 text-slate-400">{row.ground_truth_category}</td>
                  <td className="py-2 pr-3 font-mono text-right text-slate-300">
                    {(row.confidence * 100).toFixed(1)}%
                  </td>
                  <td className="py-2 pr-3 font-mono text-right text-slate-300">
                    {row.anomaly_score.toFixed(3)}
                  </td>
                  <td className="py-2 pr-3 font-mono text-right text-slate-200">
                    {row.risk_score.toFixed(1)}
                  </td>
                  <td className={`py-2 pr-3 font-medium ${severityTextClass(row.severity)}`}>
                    {row.severity}
                  </td>
                  <td className="py-2 text-right">
                    <button
                      type="button"
                      onClick={() => onInspectExplanation(row.result_id)}
                      className="px-2.5 py-1 bg-slate-800 hover:bg-slate-700 text-slate-200 rounded transition-colors whitespace-nowrap"
                    >
                      Explain
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
