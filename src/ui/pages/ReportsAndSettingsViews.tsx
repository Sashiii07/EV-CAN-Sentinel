import { useState, type ChangeEvent } from "react";
import type {
  BenchmarkResponse,
  DatasetSummaryResponse,
  RuntimeStateResponse,
  SentinelSettings,
} from "../types";

interface ReportsViewProps {
  state: RuntimeStateResponse;
  benchmark: BenchmarkResponse;
  summary: DatasetSummaryResponse;
}

function downloadJson(filename: string, data: unknown) {
  const blob = new Blob([JSON.stringify(data, null, 2)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  link.click();
  URL.revokeObjectURL(url);
}

export function ReportsView({ state, benchmark, summary }: ReportsViewProps) {
  return (
    <div className="space-y-6">
      <div className="bg-slate-900 border border-slate-800 rounded-lg p-5 space-y-4">
        <h2 className="text-base font-semibold text-slate-100">
          Exportable Research & Security Reports
        </h2>
        <p className="text-xs text-slate-400">
          All exported metrics reflect actual measured outputs from the active dataset ({state.data_origin}).
        </p>

        <div className="flex flex-wrap gap-3">
          <button
            type="button"
            onClick={() => downloadJson("ev_can_detection_results.json", state)}
            className="px-4 py-2 text-xs font-medium bg-sky-500 hover:bg-sky-400 text-slate-950 rounded-md transition-colors whitespace-nowrap"
          >
            Download Detection & Alert Log (JSON)
          </button>
          <button
            type="button"
            onClick={() => downloadJson("ev_can_model_benchmarks.json", benchmark)}
            className="px-4 py-2 text-xs font-medium bg-slate-800 hover:bg-slate-700 text-slate-100 rounded-md transition-colors whitespace-nowrap"
          >
            Download Model Benchmarks (JSON)
          </button>
          <button
            type="button"
            onClick={() => downloadJson("ev_can_dataset_audit.json", summary)}
            className="px-4 py-2 text-xs font-medium bg-slate-800 hover:bg-slate-700 text-slate-100 rounded-md transition-colors whitespace-nowrap"
          >
            Download Dataset Audit Report (JSON)
          </button>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="bg-slate-900 border border-slate-800 rounded-lg p-5 space-y-3">
          <h3 className="text-sm font-semibold text-slate-100">
            Research Contribution & Architectural Scope
          </h3>
          <ul className="text-xs text-slate-300 space-y-2 list-disc pl-4 leading-relaxed">
            <li>
              Combines class-weighted supervised XGBoost classification with normal-trained Isolation Forest anomaly detection via an explicit 4-outcome decision fusion layer.
            </li>
            <li>
              Enforces strict causal per-capture feature extraction across frame, temporal, and sequence features without cross-capture or label leakage.
            </li>
            <li>
              Evaluates unknown attack generalization using Leave-One-Attack-Type-Out splits and benchmarks against Random Forest, One-Class SVM, and a reproduced Avatefipour et al. (2019) frequency-based Bat-OCSVM baseline.
            </li>
          </ul>
        </div>

        <div className="bg-slate-900 border border-slate-800 rounded-lg p-5 space-y-3">
          <h3 className="text-sm font-semibold text-slate-100">
            Explicit Limitations & Deployment Boundaries
          </h3>
          <ul className="text-xs text-slate-300 space-y-2 list-disc pl-4 leading-relaxed">
            <li>
              EV-CAN Sentinel is a passive software intrusion detection system; it does not block, drop, or inject frames on a physical vehicle CAN bus.
            </li>
            <li>
              Live simulation uses timestamp-ordered offline replay preserving capture timestamps as metadata, not real-time hardware transceiver telemetry.
            </li>
            <li>
              SHAP feature attributions explain statistical model behavior and do not prove root-cause physical ECU compromise. Risk scores (0–100) are uncalibrated severity indices.
            </li>
          </ul>
        </div>
      </div>
    </div>
  );
}

interface SettingsViewProps {
  settings: SentinelSettings;
  onSaveSettings: (next: SentinelSettings) => Promise<void>;
  onUploadFile: (filename: string, content: string) => Promise<void>;
  onClearUploads: () => Promise<void>;
  busy: boolean;
  dataOrigin: string;
}

export function SettingsView({
  settings,
  onSaveSettings,
  onUploadFile,
  onClearUploads,
  busy,
  dataOrigin,
}: SettingsViewProps) {
  const [draft, setDraft] = useState<SentinelSettings>(settings);
  const [uploadNotice, setUploadNotice] = useState<string | null>(null);

  const handleFileChange = async (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setUploadNotice(null);
    const text = await file.text();
    await onUploadFile(file.name, text);
    setUploadNotice(`Uploaded and analyzed ${file.name}.`);
    e.target.value = "";
  };

  return (
    <div className="space-y-6">
      <div className="bg-slate-900 border border-slate-800 rounded-lg p-5 space-y-4">
        <div>
          <h2 className="text-base font-semibold text-slate-100">
            HCRL Dataset Upload & Corpus Management
          </h2>
          <p className="text-xs text-slate-400 mt-0.5">
            Active Corpus: <span className="font-mono text-sky-300">{dataOrigin}</span> · Supports official HCRL CSV (`DoS_dataset.csv`, `Fuzzy_dataset.csv`, `gear_dataset.csv`, `RPM_dataset.csv`) and `normal_run_data.txt` up to 20 MB.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <label className="px-4 py-2 text-xs font-medium bg-sky-500 hover:bg-sky-400 text-slate-950 rounded-md cursor-pointer transition-colors whitespace-nowrap">
            Upload HCRL CSV / TXT Capture
            <input
              type="file"
              accept=".csv,.txt"
              onChange={(e) => void handleFileChange(e)}
              className="hidden"
            />
          </label>

          <button
            type="button"
            disabled={busy}
            onClick={() => void onClearUploads()}
            className="px-4 py-2 text-xs font-medium bg-slate-800 hover:bg-slate-700 disabled:opacity-50 text-slate-200 rounded-md transition-colors whitespace-nowrap"
          >
            Clear Uploaded Captures
          </button>

          {uploadNotice && <span className="text-xs text-emerald-400">{uploadNotice}</span>}
        </div>
      </div>

      <div className="bg-slate-900 border border-slate-800 rounded-lg p-5 space-y-4">
        <h2 className="text-base font-semibold text-slate-100">
          Hybrid Fusion & Risk Engine Thresholds
        </h2>

        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4 text-xs">
          <label className="space-y-1">
            <span className="text-slate-400 block">Known Attack Confidence Threshold</span>
            <input
              type="number"
              step={0.05}
              min={0.3}
              max={0.99}
              value={draft.known_attack_conf_threshold}
              onChange={(e) =>
                setDraft({ ...draft, known_attack_conf_threshold: Number(e.target.value) })
              }
              className="w-full px-3 py-2 font-mono bg-slate-950 border border-slate-700 rounded-md text-slate-100"
            />
          </label>

          <label className="space-y-1">
            <span className="text-slate-400 block">Isolation Forest Warn Threshold</span>
            <input
              type="number"
              step={0.02}
              min={0.35}
              max={0.95}
              value={draft.anomaly_warn_threshold}
              onChange={(e) =>
                setDraft({ ...draft, anomaly_warn_threshold: Number(e.target.value) })
              }
              className="w-full px-3 py-2 font-mono bg-slate-950 border border-slate-700 rounded-md text-slate-100"
            />
          </label>

          <label className="space-y-1">
            <span className="text-slate-400 block">Minimum Class Probability Margin</span>
            <input
              type="number"
              step={0.05}
              min={0.0}
              max={0.7}
              value={draft.min_class_margin}
              onChange={(e) =>
                setDraft({ ...draft, min_class_margin: Number(e.target.value) })
              }
              className="w-full px-3 py-2 font-mono bg-slate-950 border border-slate-700 rounded-md text-slate-100"
            />
          </label>

          <label className="space-y-1">
            <span className="text-slate-400 block">Medium Severity Cutoff</span>
            <input
              type="number"
              step={5}
              min={10}
              max={80}
              value={draft.medium_threshold}
              onChange={(e) =>
                setDraft({ ...draft, medium_threshold: Number(e.target.value) })
              }
              className="w-full px-3 py-2 font-mono bg-slate-950 border border-slate-700 rounded-md text-slate-100"
            />
          </label>

          <label className="space-y-1">
            <span className="text-slate-400 block">High Severity Cutoff</span>
            <input
              type="number"
              step={5}
              min={20}
              max={90}
              value={draft.high_threshold}
              onChange={(e) =>
                setDraft({ ...draft, high_threshold: Number(e.target.value) })
              }
              className="w-full px-3 py-2 font-mono bg-slate-950 border border-slate-700 rounded-md text-slate-100"
            />
          </label>

          <label className="space-y-1">
            <span className="text-slate-400 block">Critical Severity Cutoff</span>
            <input
              type="number"
              step={5}
              min={40}
              max={99}
              value={draft.critical_threshold}
              onChange={(e) =>
                setDraft({ ...draft, critical_threshold: Number(e.target.value) })
              }
              className="w-full px-3 py-2 font-mono bg-slate-950 border border-slate-700 rounded-md text-slate-100"
            />
          </label>
        </div>

        <button
          type="button"
          disabled={busy}
          onClick={() => void onSaveSettings(draft)}
          className="px-4 py-2 text-xs font-medium bg-sky-500 hover:bg-sky-400 disabled:opacity-50 text-slate-950 rounded-md transition-colors whitespace-nowrap"
        >
          {busy ? "Applying Settings..." : "Apply & Re-Analyze Traffic"}
        </button>
      </div>
    </div>
  );
}
