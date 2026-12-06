import { useEffect, useState } from "react";
import { sentinelApi } from "../api";
import { PlotlyChart } from "../components/PlotlyChart";
import type { ReplayResponse } from "../types";
import { severityTextClass } from "./DashboardOverview";

export function LiveSimulationView() {
  const [speed, setSpeed] = useState<number>(2);
  const [replay, setReplay] = useState<ReplayResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [playing, setPlaying] = useState(false);
  const [cursor, setCursor] = useState(0);
  const [error, setError] = useState<string | null>(null);

  const loadReplay = async (selectedSpeed: number) => {
    setLoading(true);
    setError(null);
    setPlaying(false);
    try {
      const data = await sentinelApi.runReplay(selectedSpeed, 300, 50);
      setReplay(data);
      setCursor(Math.min(30, data.frames.length));
      setPlaying(true);
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    void loadReplay(2);
  }, []);

  useEffect(() => {
    if (!playing || !replay) return;
    const intervalMs = Math.max(80, Math.round(320 / speed));
    const timer = window.setInterval(() => {
      setCursor((prev) => {
        const next = prev + 6;
        if (next >= replay.frames.length) {
          setPlaying(false);
          return replay.frames.length;
        }
        return next;
      });
    }, intervalMs);
    return () => window.clearInterval(timer);
  }, [playing, replay, speed]);

  const visibleFrames = replay ? replay.frames.slice(0, cursor) : [];
  const totalFrames = replay ? replay.frames.length : 0;
  const ratio = totalFrames > 0 ? cursor / totalFrames : 0;
  const visibleWindows = replay
    ? replay.window_timeline.slice(
        0,
        Math.max(1, Math.round(ratio * replay.window_timeline.length))
      )
    : [];

  return (
    <div className="space-y-6">
      <div className="bg-slate-900 border border-slate-800 rounded-lg p-5 flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2 className="text-base font-semibold text-slate-100">
            Software-Based CAN Traffic Replay
          </h2>
          <p className="text-xs text-slate-400 mt-0.5">
            Offline chronological replay preserving original capture timestamps as metadata (no hardware CAN bus required)
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <div className="flex items-center gap-1 bg-slate-950 border border-slate-800 rounded-md p-1">
            {[0.5, 1, 2, 5, 10].map((val) => (
              <button
                key={val}
                type="button"
                onClick={() => {
                  setSpeed(val);
                }}
                className={`px-2.5 py-1 text-xs font-mono rounded transition-colors whitespace-nowrap shrink-0 ${
                  speed === val
                    ? "bg-sky-500 text-slate-950 font-semibold"
                    : "text-slate-300 hover:text-white"
                }`}
              >
                {val}x
              </button>
            ))}
          </div>

          <button
            type="button"
            onClick={() => setPlaying((p) => !p)}
            disabled={!replay || loading}
            className="px-4 py-2 text-xs font-medium bg-sky-500 hover:bg-sky-400 disabled:opacity-50 text-slate-950 rounded-md transition-colors whitespace-nowrap shrink-0"
          >
            {playing ? "Pause Replay" : cursor >= totalFrames ? "Resume" : "Start Replay"}
          </button>

          <button
            type="button"
            onClick={() => void loadReplay(speed)}
            disabled={loading}
            className="px-4 py-2 text-xs font-medium bg-slate-800 hover:bg-slate-700 text-slate-100 rounded-md transition-colors whitespace-nowrap shrink-0"
          >
            Reset Stream
          </button>
        </div>
      </div>

      {error && (
        <div className="bg-rose-950/50 border border-rose-800 text-rose-200 text-sm rounded-lg p-4">
          {error}
        </div>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <div className="lg:col-span-2 bg-slate-900 border border-slate-800 rounded-lg p-5">
          <div className="flex items-center justify-between mb-2">
            <h3 className="text-sm font-semibold text-slate-100">
              Incremental Window Risk & Anomaly Stream
            </h3>
            <span className="text-xs font-mono text-slate-400">
              {cursor} / {totalFrames} frames replayed
            </span>
          </div>
          <PlotlyChart
            data={[
              {
                x: visibleWindows.map((_, i) => i + 1),
                y: visibleWindows.map((w) => w.risk_score),
                type: "scatter",
                mode: "lines+markers",
                name: "Risk Score",
                line: { color: "#38bdf8", width: 2 },
                marker: { size: 5 },
              },
              {
                x: visibleWindows.map((_, i) => i + 1),
                y: visibleWindows.map((w) => Math.round(w.anomaly_score * 1000) / 10),
                type: "scatter",
                mode: "lines",
                name: "Anomaly (%)",
                line: { color: "#f59e0b", width: 1.5, dash: "dash" },
              },
            ]}
            layout={{
              xaxis: { title: "Replayed Window Index", gridcolor: "#1e293b" },
              yaxis: { title: "Score (0–100)", range: [0, 105], gridcolor: "#1e293b" },
              legend: { orientation: "h", y: 1.12 },
            }}
          />
        </div>

        <div className="bg-slate-900 border border-slate-800 rounded-lg p-5 space-y-3">
          <h3 className="text-sm font-semibold text-slate-100">Latest Replayed Windows</h3>
          <div className="space-y-2 max-h-68 overflow-y-auto pr-1">
            {visibleWindows
              .slice(-8)
              .reverse()
              .map((win) => (
                <div
                  key={win.window_id}
                  className="p-3 bg-slate-950/70 border border-slate-800 rounded-md flex items-center justify-between gap-2"
                >
                  <div className="min-w-0">
                    <p className="text-xs font-mono text-slate-200 truncate">
                      {win.capture_id} · 0x{win.can_id_hex}
                    </p>
                    <p className="text-xs text-slate-400 truncate">
                      {win.outcome} ({win.predicted_category})
                    </p>
                  </div>
                  <div className="text-right shrink-0">
                    <p className={`text-xs font-semibold ${severityTextClass(win.severity)}`}>
                      {win.severity}
                    </p>
                    <p className="text-xs font-mono text-slate-400">
                      {win.risk_score.toFixed(1)}
                    </p>
                  </div>
                </div>
              ))}
          </div>
        </div>
      </div>

      <div className="bg-slate-900 border border-slate-800 rounded-lg p-5">
        <div className="flex items-center justify-between mb-3">
          <h3 className="text-sm font-semibold text-slate-100">
            Chronological CAN Frame Feed (Latest 25 Frames)
          </h3>
          <span className="text-xs text-slate-400">
            {replay?.data_origin} · Replay speed {speed}x
          </span>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse text-xs">
            <thead>
              <tr className="border-b border-slate-800 text-slate-400">
                <th className="py-2 pr-4 font-medium">Seq</th>
                <th className="py-2 pr-4 font-medium">Original Timestamp</th>
                <th className="py-2 pr-4 font-medium">Capture</th>
                <th className="py-2 pr-4 font-medium">CAN ID</th>
                <th className="py-2 pr-4 font-medium">DLC</th>
                <th className="py-2 pr-4 font-medium">Payload (Hex)</th>
                <th className="py-2 pr-4 font-medium">Flag</th>
                <th className="py-2 font-medium">Ground Truth</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70 font-mono">
              {visibleFrames
                .slice(-25)
                .reverse()
                .map((f) => (
                  <tr key={f.sequence_no} className="hover:bg-slate-800/40">
                    <td className="py-1.5 pr-4 text-slate-400">{f.sequence_no}</td>
                    <td className="py-1.5 pr-4 text-slate-300">
                      {f.original_timestamp.toFixed(6)}
                    </td>
                    <td className="py-1.5 pr-4 font-sans text-slate-300">{f.capture_id}</td>
                    <td className="py-1.5 pr-4 text-sky-300">0x{f.can_id_hex}</td>
                    <td className="py-1.5 pr-4 text-slate-300">{f.dlc}</td>
                    <td className="py-1.5 pr-4 text-slate-200">{f.payload_hex}</td>
                    <td className="py-1.5 pr-4 text-slate-300">{f.original_flag}</td>
                    <td
                      className={`py-1.5 font-sans ${
                        f.is_attack_ground_truth ? "text-rose-400 font-medium" : "text-emerald-400"
                      }`}
                    >
                      {f.ground_truth_category}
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
