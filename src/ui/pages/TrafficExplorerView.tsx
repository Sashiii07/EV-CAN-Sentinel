import { useState } from "react";
import { PlotlyChart } from "../components/PlotlyChart";
import type { DatasetSummaryResponse } from "../types";

interface TrafficExplorerViewProps {
  summary: DatasetSummaryResponse;
}

export function TrafficExplorerView({ summary }: TrafficExplorerViewProps) {
  const [searchQuery, setSearchQuery] = useState("");

  const filteredFrames = summary.sample_frames.filter((row) => {
    if (!searchQuery.trim()) return true;
    const q = searchQuery.trim().toLowerCase();
    return (
      String(row.can_id_hex || "").toLowerCase().includes(q) ||
      String(row.capture_id || "").toLowerCase().includes(q) ||
      String(row.attack_category || "").toLowerCase().includes(q) ||
      String(row.payload_hex || "").toLowerCase().includes(q)
    );
  });

  const categories = Object.entries(summary.category_distribution);

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="bg-slate-900 border border-slate-800 rounded-lg p-5">
          <h2 className="text-base font-semibold text-slate-100">
            CAN ID Frequency Distribution
          </h2>
          <p className="text-xs text-slate-400 mb-2">
            Top arbitration IDs observed in active corpus ({summary.active_data_origin})
          </p>
          <PlotlyChart
            data={[
              {
                x: summary.top_can_ids.map((item) => `0x${item.can_id}`),
                y: summary.top_can_ids.map((item) => item.count),
                type: "bar",
                marker: { color: "#38bdf8" },
              },
            ]}
            layout={{
              xaxis: { title: "CAN Arbitration ID", gridcolor: "#1e293b" },
              yaxis: { title: "Frame Count", gridcolor: "#1e293b" },
            }}
          />
        </div>

        <div className="bg-slate-900 border border-slate-800 rounded-lg p-5">
          <h2 className="text-base font-semibold text-slate-100">
            Traffic Class & Raw HCRL Directory Audit
          </h2>
          <p className="text-xs text-slate-400 mb-4">
            Official source: {summary.raw_hcrl_inspection.official_dataset_url}
          </p>
          <div className="grid grid-cols-2 sm:grid-cols-3 gap-3 mb-5">
            {categories.map(([cat, count]) => (
              <div
                key={cat}
                className="bg-slate-950/70 border border-slate-800 rounded-md p-3"
              >
                <p className="text-xs text-slate-400 truncate">{cat}</p>
                <p className="mt-1 text-lg font-mono font-semibold text-slate-100">
                  {count.toLocaleString()}
                </p>
              </div>
            ))}
          </div>

          <div className="border-t border-slate-800 pt-4 text-xs space-y-1.5 text-slate-300">
            <p>
              <span className="text-slate-400">Raw HCRL files detected in datasets/raw/:</span>{" "}
              <span className="font-mono">{summary.raw_hcrl_inspection.files_found}</span>
            </p>
            <p>
              <span className="text-slate-400">Uploaded capture files in datasets/uploads/:</span>{" "}
              <span className="font-mono">{summary.uploaded_captures_inspection.files_found}</span>
            </p>
            {!summary.raw_hcrl_inspection.dataset_available && (
              <p className="text-amber-300">
                No unmodified HCRL files found in datasets/raw/. Use Settings to upload CSV/TXT captures or place official files in datasets/raw/.
              </p>
            )}
          </div>
        </div>
      </div>

      <div className="bg-slate-900 border border-slate-800 rounded-lg p-5">
        <div className="flex flex-wrap items-center justify-between gap-4 mb-4">
          <div>
            <h2 className="text-base font-semibold text-slate-100">CAN Frame Inspector</h2>
            <p className="text-xs text-slate-400">
              Showing first {filteredFrames.length} parsed canonical records
            </p>
          </div>
          <input
            type="text"
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
            placeholder="Filter by CAN ID, capture, payload, or category..."
            className="w-full sm:w-80 px-3 py-2 text-xs bg-slate-950 border border-slate-700 rounded-md text-slate-100 placeholder-slate-500 focus:outline-none focus:border-sky-500"
          />
        </div>

        <div className="overflow-x-auto max-h-96 overflow-y-auto">
          <table className="w-full text-left border-collapse text-xs">
            <thead className="sticky top-0 bg-slate-900">
              <tr className="border-b border-slate-800 text-slate-400">
                <th className="py-2 pr-4 font-medium">Timestamp</th>
                <th className="py-2 pr-4 font-medium">Capture</th>
                <th className="py-2 pr-4 font-medium">CAN ID</th>
                <th className="py-2 pr-4 font-medium">DLC</th>
                <th className="py-2 pr-4 font-medium">Payload</th>
                <th className="py-2 pr-4 font-medium">Flag</th>
                <th className="py-2 font-medium">Category</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70 font-mono">
              {filteredFrames.map((frame, i) => (
                <tr key={`${frame.capture_id}-${frame.record_index}-${i}`} className="hover:bg-slate-800/40">
                  <td className="py-2 pr-4 text-slate-300">
                    {Number(frame.timestamp).toFixed(6)}
                  </td>
                  <td className="py-2 pr-4 font-sans text-slate-300">
                    {String(frame.capture_id)}
                  </td>
                  <td className="py-2 pr-4 text-sky-300">0x{String(frame.can_id_hex)}</td>
                  <td className="py-2 pr-4 text-slate-300">{String(frame.dlc)}</td>
                  <td className="py-2 pr-4 text-slate-200">{String(frame.payload_hex)}</td>
                  <td className="py-2 pr-4 text-slate-300">{String(frame.flag)}</td>
                  <td className="py-2 font-sans text-slate-200">
                    {String(frame.attack_category)}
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
