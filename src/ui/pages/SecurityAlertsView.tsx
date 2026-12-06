import { useState } from "react";
import type { SecurityAlertItem } from "../types";
import { severityTextClass } from "./DashboardOverview";

interface SecurityAlertsViewProps {
  alerts: SecurityAlertItem[];
  onAcknowledge: (alertId: string) => Promise<void>;
  onInspectExplanation: (alertId: string) => void;
}

export function SecurityAlertsView({
  alerts,
  onAcknowledge,
  onInspectExplanation,
}: SecurityAlertsViewProps) {
  const [severityFilter, setSeverityFilter] = useState("All");
  const [categoryFilter, setCategoryFilter] = useState("All");
  const [search, setSearch] = useState("");

  const categories = [
    "All",
    ...Array.from(new Set(alerts.map((a) => a.attack_category))),
  ];

  const filtered = alerts.filter((alert) => {
    if (severityFilter !== "All" && alert.severity !== severityFilter) return false;
    if (categoryFilter !== "All" && alert.attack_category !== categoryFilter) return false;
    if (search.trim()) {
      const q = search.trim().toLowerCase();
      return (
        alert.alert_id.toLowerCase().includes(q) ||
        alert.can_id_hex.toLowerCase().includes(q) ||
        alert.explanation.toLowerCase().includes(q)
      );
    }
    return true;
  });

  return (
    <div className="space-y-6">
      <div className="bg-slate-900 border border-slate-800 rounded-lg p-5 flex flex-wrap items-center justify-between gap-4">
        <div className="flex flex-wrap items-center gap-3">
          <div className="flex items-center gap-1 bg-slate-950 border border-slate-800 rounded-md p-1">
            {["All", "Critical", "High", "Medium", "Low"].map((sev) => (
              <button
                key={sev}
                type="button"
                onClick={() => setSeverityFilter(sev)}
                className={`px-3 py-1 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 ${
                  severityFilter === sev
                    ? "bg-slate-800 text-white"
                    : "text-slate-400 hover:text-slate-200"
                }`}
              >
                {sev}
              </button>
            ))}
          </div>

          <select
            value={categoryFilter}
            onChange={(e) => setCategoryFilter(e.target.value)}
            className="px-3 py-1.5 text-xs bg-slate-950 border border-slate-700 rounded-md text-slate-200 focus:outline-none focus:border-sky-500"
          >
            {categories.map((cat) => (
              <option key={cat} value={cat}>
                Category: {cat}
              </option>
            ))}
          </select>
        </div>

        <input
          type="text"
          value={search}
          onChange={(e) => setSearch(e.target.value)}
          placeholder="Search alert ID, CAN ID, reason..."
          className="w-full sm:w-72 px-3 py-2 text-xs bg-slate-950 border border-slate-700 rounded-md text-slate-100 placeholder-slate-500 focus:outline-none focus:border-sky-500"
        />
      </div>

      <div className="bg-slate-900 border border-slate-800 rounded-lg p-5">
        <div className="flex items-center justify-between mb-4">
          <h2 className="text-base font-semibold text-slate-100">
            Security Alert Feed ({filtered.length})
          </h2>
          <span className="text-xs text-slate-400">
            Severity scores represent uncalibrated operational risk indices
          </span>
        </div>

        {filtered.length === 0 ? (
          <p className="text-sm text-slate-400 py-8 text-center">
            No alerts match the selected filter criteria.
          </p>
        ) : (
          <div className="space-y-3">
            {filtered.map((alert) => (
              <div
                key={alert.alert_id}
                className="p-4 bg-slate-950/60 border border-slate-800 rounded-lg flex flex-col lg:flex-row lg:items-center justify-between gap-4"
              >
                <div className="space-y-1.5 min-w-0">
                  <div className="flex flex-wrap items-center gap-2 text-xs text-slate-400">
                    <span className="font-mono text-slate-200 font-semibold">
                      {alert.alert_id}
                    </span>
                    <span aria-hidden="true">·</span>
                    <span className={`font-semibold ${severityTextClass(alert.severity)}`}>
                      {alert.severity} (Risk {alert.risk_score.toFixed(1)})
                    </span>
                    <span aria-hidden="true">·</span>
                    <span className="text-slate-200">{alert.attack_category}</span>
                    <span aria-hidden="true">·</span>
                    <span className="font-mono text-sky-300">0x{alert.can_id_hex}</span>
                    <span aria-hidden="true">·</span>
                    <span>{alert.detection_method}</span>
                  </div>
                  <p className="text-sm text-slate-300 leading-relaxed">{alert.explanation}</p>
                  <p className="text-xs font-mono text-slate-500">
                    Timestamp: {alert.timestamp.toFixed(6)} · Confidence:{" "}
                    {(alert.confidence * 100).toFixed(1)}% · Anomaly Score:{" "}
                    {alert.anomaly_score.toFixed(3)}
                  </p>
                </div>

                <div className="flex items-center gap-2 shrink-0">
                  <button
                    type="button"
                    onClick={() => onInspectExplanation(alert.alert_id)}
                    className="px-3 py-1.5 text-xs font-medium bg-slate-800 hover:bg-slate-700 text-slate-200 rounded-md transition-colors whitespace-nowrap"
                  >
                    Inspect SHAP
                  </button>
                  <button
                    type="button"
                    disabled={alert.acknowledged}
                    onClick={() => void onAcknowledge(alert.alert_id)}
                    className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap ${
                      alert.acknowledged
                        ? "bg-slate-900 border border-slate-800 text-slate-500 cursor-default"
                        : "bg-sky-500 hover:bg-sky-400 text-slate-950"
                    }`}
                  >
                    {alert.acknowledged ? "Acknowledged" : "Acknowledge"}
                  </button>
                </div>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
