import { PlotlyChart } from "../components/PlotlyChart";
import type { RuntimeStateResponse, SecurityAlertItem } from "../types";

interface DashboardOverviewProps {
  state: RuntimeStateResponse;
  onInspectExplanation: (id: string) => void;
  onNavigateAlerts: () => void;
}

export function severityTextClass(severity: string): string {
  switch (severity) {
    case "Critical":
      return "text-rose-400";
    case "High":
      return "text-orange-400";
    case "Medium":
      return "text-amber-400";
    default:
      return "text-emerald-400";
  }
}

export function DashboardOverview({
  state,
  onInspectExplanation,
  onNavigateAlerts,
}: DashboardOverviewProps) {
  const { summary } = state;
  const results = state.results ?? [];
  const alerts = state.alerts ?? [];
  const suspiciousPct =
    summary.total_windows_analyzed > 0
      ? ((summary.suspicious_windows / summary.total_windows_analyzed) * 100).toFixed(1)
      : "0.0";

  const xIndices = results.map((_, idx) => idx + 1);
  const riskTrace = {
    x: xIndices,
    y: results.map((r) => r.risk_score),
    type: "scatter",
    mode: "lines",
    name: "Risk Score (0-100)",
    line: { color: "#38bdf8", width: 2 },
  };
  const anomalyTrace = {
    x: xIndices,
    y: results.map((r) => Math.round(r.anomaly_score * 1000) / 10),
    type: "scatter",
    mode: "lines",
    name: "Anomaly Index (%)",
    line: { color: "#f59e0b", width: 1.75, dash: "dot" },
  };

  const attackEntries = Object.entries(summary.attack_distribution || {});
  const attackBarData =
    attackEntries.length > 0
      ? [
          {
            x: attackEntries.map(([k]) => k),
            y: attackEntries.map(([, v]) => v),
            type: "bar",
            marker: {
              color: ["#ef4444", "#f97316", "#eab308", "#a855f7", "#38bdf8"],
            },
          },
        ]
      : [
          {
            x: ["Normal"],
            y: [summary.normal_windows],
            type: "bar",
            marker: { color: "#10b981" },
          },
        ];

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="bg-slate-900 border border-slate-800 rounded-lg p-5">
          <p className="text-xs text-slate-400">CAN Frames Processed</p>
          <p className="mt-2 text-2xl font-semibold font-mono tabular-nums text-slate-100">
            {summary.total_frames_processed.toLocaleString()}
          </p>
          <p className="mt-1 text-xs text-slate-500">
            {summary.total_windows_analyzed} sliding windows ({state.window_size} frames)
          </p>
        </div>

        <div className="bg-slate-900 border border-slate-800 rounded-lg p-5">
          <p className="text-xs text-slate-400">Normal Traffic Windows</p>
          <p className="mt-2 text-2xl font-semibold font-mono tabular-nums text-emerald-400">
            {summary.normal_windows.toLocaleString()}
          </p>
          <p className="mt-1 text-xs text-slate-500">Hybrid consensus nominal</p>
        </div>

        <div className="bg-slate-900 border border-slate-800 rounded-lg p-5">
          <p className="text-xs text-slate-400">Suspicious Windows</p>
          <p className="mt-2 text-2xl font-semibold font-mono tabular-nums text-amber-400">
            {summary.suspicious_windows.toLocaleString()}
          </p>
          <p className="mt-1 text-xs text-slate-500 font-mono tabular-nums">
            {suspiciousPct}% of analyzed windows
          </p>
        </div>

        <div className="bg-slate-900 border border-slate-800 rounded-lg p-5">
          <p className="text-xs text-slate-400">Security Alerts Emitted</p>
          <p className="mt-2 text-2xl font-semibold font-mono tabular-nums text-rose-400">
            {summary.total_alerts.toLocaleString()}
          </p>
          <p className="mt-1 text-xs text-slate-500">Passive detection only (non-blocking)</p>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <div className="lg:col-span-2 bg-slate-900 border border-slate-800 rounded-lg p-5">
          <div className="flex items-center justify-between mb-2">
            <div>
              <h2 className="text-base font-semibold text-slate-100">
                Window Risk & Anomaly Trajectory
              </h2>
              <p className="text-xs text-slate-400">
                Sequential hybrid risk index (uncalibrated severity) and Isolation Forest anomaly score
              </p>
            </div>
          </div>
          <PlotlyChart
            data={[riskTrace, anomalyTrace]}
            layout={{
              xaxis: { title: "Window Sequence Index", gridcolor: "#1e293b" },
              yaxis: { title: "Score (0–100)", range: [0, 105], gridcolor: "#1e293b" },
              legend: { orientation: "h", y: 1.12 },
            }}
          />
        </div>

        <div className="bg-slate-900 border border-slate-800 rounded-lg p-5">
          <h2 className="text-base font-semibold text-slate-100">
            Flagged Category Distribution
          </h2>
          <p className="text-xs text-slate-400 mb-2">
            Known attacks vs. unfamiliar anomalous traffic
          </p>
          <PlotlyChart
            data={attackBarData}
            layout={{
              xaxis: { gridcolor: "#1e293b" },
              yaxis: { title: "Windows", gridcolor: "#1e293b" },
            }}
          />
        </div>
      </div>

      <div className="bg-slate-900 border border-slate-800 rounded-lg p-5">
        <div className="flex items-center justify-between mb-4">
          <div>
            <h2 className="text-base font-semibold text-slate-100">Recent Security Alerts</h2>
            <p className="text-xs text-slate-400">
              Select any alert to inspect SHAP feature attributions and anomaly diagnostics
            </p>
          </div>
          <button
            type="button"
            onClick={onNavigateAlerts}
            className="px-3 py-1.5 text-xs font-medium text-sky-400 hover:text-sky-300 border border-slate-700 rounded-md transition-colors whitespace-nowrap shrink-0"
          >
            View All Alerts
          </button>
        </div>

        {alerts.length === 0 ? (
          <p className="text-sm text-slate-400 py-6 text-center">
            No alerts generated for the active dataset configuration.
          </p>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse text-sm">
              <thead>
                <tr className="border-b border-slate-800 text-xs text-slate-400">
                  <th className="py-2.5 pr-4 font-medium">Alert ID</th>
                  <th className="py-2.5 pr-4 font-medium">CAN ID</th>
                  <th className="py-2.5 pr-4 font-medium">Category</th>
                  <th className="py-2.5 pr-4 font-medium">Severity</th>
                  <th className="py-2.5 pr-4 font-medium text-right">Risk</th>
                  <th className="py-2.5 pr-4 font-medium text-right">Confidence</th>
                  <th className="py-2.5 pr-4 font-medium text-right">Anomaly</th>
                  <th className="py-2.5 font-medium text-right">Explainability</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {alerts.slice(0, 8).map((alert: SecurityAlertItem) => (
                  <tr key={alert.alert_id} className="hover:bg-slate-800/40">
                    <td className="py-2.5 pr-4 font-mono text-xs text-slate-200">
                      {alert.alert_id}
                    </td>
                    <td className="py-2.5 pr-4 font-mono text-xs text-sky-300">
                      0x{alert.can_id_hex}
                    </td>
                    <td className="py-2.5 pr-4 text-slate-200">{alert.attack_category}</td>
                    <td className={`py-2.5 pr-4 font-medium ${severityTextClass(alert.severity)}`}>
                      {alert.severity}
                    </td>
                    <td className="py-2.5 pr-4 font-mono text-right text-slate-200">
                      {alert.risk_score.toFixed(1)}
                    </td>
                    <td className="py-2.5 pr-4 font-mono text-right text-slate-300">
                      {(alert.confidence * 100).toFixed(1)}%
                    </td>
                    <td className="py-2.5 pr-4 font-mono text-right text-slate-300">
                      {alert.anomaly_score.toFixed(3)}
                    </td>
                    <td className="py-2.5 text-right">
                      <button
                        type="button"
                        onClick={() => onInspectExplanation(alert.alert_id)}
                        className="px-2.5 py-1 text-xs font-medium bg-slate-800 hover:bg-slate-700 text-slate-200 rounded transition-colors whitespace-nowrap"
                      >
                        Inspect XAI
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}
