/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import { useEffect, useRef, useState, type ChangeEvent } from "react";
import {
  Activity,
  AlertTriangle,
  BarChart3,
  FileText,
  LayoutDashboard,
  Play,
  Radar,
  Search,
  Settings,
  ShieldAlert,
} from "lucide-react";
import { sentinelApi } from "./ui/api";
import { AttackDetectionView } from "./ui/pages/AttackDetectionView";
import { DashboardOverview } from "./ui/pages/DashboardOverview";
import { ExplainabilityView } from "./ui/pages/ExplainabilityView";
import { LiveSimulationView } from "./ui/pages/LiveSimulationView";
import { ModelAnalyticsView } from "./ui/pages/ModelAnalyticsView";
import { ReportsView, SettingsView } from "./ui/pages/ReportsAndSettingsViews";
import { SecurityAlertsView } from "./ui/pages/SecurityAlertsView";
import { TrafficExplorerView } from "./ui/pages/TrafficExplorerView";
import type {
  BenchmarkResponse,
  DatasetSummaryResponse,
  RuntimeStateResponse,
  SentinelSettings,
  SocPageId,
} from "./ui/types";

const NAV_ITEMS: Array<{ id: SocPageId; label: string; icon: typeof LayoutDashboard }> = [
  { id: "dashboard", label: "Dashboard", icon: LayoutDashboard },
  { id: "simulation", label: "Live Simulation", icon: Play },
  { id: "explorer", label: "Traffic Explorer", icon: Search },
  { id: "detection", label: "Attack Detection", icon: Radar },
  { id: "alerts", label: "Security Alerts", icon: ShieldAlert },
  { id: "analytics", label: "Model Analytics", icon: BarChart3 },
  { id: "explainability", label: "Explainability", icon: Activity },
  { id: "reports", label: "Reports", icon: FileText },
  { id: "settings", label: "Settings", icon: Settings },
];

const DEFAULT_SETTINGS: SentinelSettings = {
  window_size: 100,
  known_attack_conf_threshold: 0.65,
  normal_conf_threshold: 0.6,
  min_class_margin: 0.15,
  anomaly_warn_threshold: 0.56,
  anomaly_critical_threshold: 0.66,
  medium_threshold: 30,
  high_threshold: 60,
  critical_threshold: 80,
};

export default function App() {
  const [activePage, setActivePage] = useState<SocPageId>("dashboard");
  const [settings, setSettings] = useState<SentinelSettings>(DEFAULT_SETTINGS);
  const [state, setState] = useState<RuntimeStateResponse | null>(null);
  const [summary, setSummary] = useState<DatasetSummaryResponse | null>(null);
  const [benchmark, setBenchmark] = useState<BenchmarkResponse | null>(null);
  const [selectedExplainId, setSelectedExplainId] = useState<string>("");
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const loadAll = async () => {
    setLoading(true);
    setError(null);
    try {
      const [sumRes, stateRes, benchRes] = await Promise.all([
        sentinelApi.getDatasetSummary(),
        sentinelApi.getRuntimeState(),
        sentinelApi.getBenchmarks(),
      ]);
      setSummary(sumRes);
      setState({
        ...stateRes,
        results: stateRes.results ?? [],
        alerts: stateRes.alerts ?? [],
        explanations: stateRes.explanations ?? {},
      });
      setBenchmark(benchRes);
      const firstAlert =
        stateRes.alerts?.[0]?.alert_id || stateRes.results?.[0]?.result_id || "";
      setSelectedExplainId((prev) => prev || firstAlert);
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    void loadAll();
  }, []);

  const handleRunDetection = async (nextSettings: SentinelSettings) => {
    setBusy(true);
    setError(null);
    try {
      setSettings(nextSettings);
      const nextState = await sentinelApi.analyzeTraffic(nextSettings);
      setState(nextState);
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setBusy(false);
    }
  };

  const handleRetrain = async () => {
    setBusy(true);
    setError(null);
    try {
      const res = await sentinelApi.trainAndBenchmark(settings);
      setBenchmark(res.benchmark);
      const nextState = await sentinelApi.getRuntimeState();
      setState(nextState);
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setBusy(false);
    }
  };

  const handleUpload = async (filename: string, content: string) => {
    setBusy(true);
    setError(null);
    try {
      const uploaded = await sentinelApi.uploadCapture(filename, content);
      setSummary(uploaded.summary);
      const trained = await sentinelApi.trainAndBenchmark(settings);
      setBenchmark(trained.benchmark);
      const nextState = await sentinelApi.getRuntimeState();
      setState(nextState);
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setBusy(false);
    }
  };

  const handleClearUploads = async () => {
    setBusy(true);
    setError(null);
    try {
      const cleared = await sentinelApi.clearUploads();
      setSummary(cleared.summary);
      const trained = await sentinelApi.trainAndBenchmark(settings);
      setBenchmark(trained.benchmark);
      const nextState = await sentinelApi.getRuntimeState();
      setState(nextState);
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setBusy(false);
    }
  };

  const handleAcknowledge = async (alertId: string) => {
    setError(null);
    try {
      await sentinelApi.acknowledgeAlert(alertId);
      setState((prev) =>
        prev
          ? {
              ...prev,
              alerts: prev.alerts.map((a) =>
                a.alert_id === alertId ? { ...a, acknowledged: true } : a
              ),
            }
          : prev
      );
    } catch (err) {
      setError((err as Error).message);
    }
  };

  const handleHeaderFileInput = async (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const text = await file.text();
    await handleUpload(file.name, text);
    e.target.value = "";
  };

  const openExplainability = (id: string) => {
    setSelectedExplainId(id);
    setActivePage("explainability");
  };

  const currentNav = NAV_ITEMS.find((n) => n.id === activePage) || NAV_ITEMS[0];

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 flex">
      <aside className="w-64 shrink-0 border-r border-slate-800 bg-slate-900/70 flex flex-col">
        <div className="h-16 px-5 border-b border-slate-800 flex items-center">
          <span className="text-base font-semibold tracking-tight text-slate-100 whitespace-nowrap">
            EV-CAN Sentinel
          </span>
        </div>

        <nav className="flex-1 p-3 space-y-1">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active = activePage === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => setActivePage(item.id)}
                className={`w-full flex items-center gap-3 px-3 py-2.5 text-sm font-medium rounded-md transition-colors whitespace-nowrap ${
                  active
                    ? "bg-sky-500/15 text-sky-300"
                    : "text-slate-400 hover:text-slate-100 hover:bg-slate-800/60"
                }`}
              >
                <Icon className="w-4 h-4 shrink-0" />
                <span className="truncate">{item.label}</span>
              </button>
            );
          })}
        </nav>

        <div className="p-4 border-t border-slate-800 text-xs text-slate-400 space-y-1">
          <p className="text-slate-300 font-medium">Hybrid CAN Bus IDS</p>
          <p>XGBoost + Isolation Forest</p>
          <p className="text-slate-500">Passive monitoring only</p>
        </div>
      </aside>

      <div className="flex-1 min-w-0 flex flex-col">
        <header className="h-16 px-6 border-b border-slate-800 bg-slate-950/90 flex items-center justify-between gap-8">
          <div className="text-sm text-slate-400 whitespace-nowrap truncate">
            <span>SOC Workspace</span>
            <span className="mx-2 text-slate-600">/</span>
            <span className="text-slate-100 font-medium">{currentNav.label}</span>
          </div>

          <div className="flex items-center gap-3 shrink-0">
            <input
              ref={fileInputRef}
              type="file"
              accept=".csv,.txt"
              onChange={(e) => void handleHeaderFileInput(e)}
              className="hidden"
            />
            <button
              type="button"
              disabled={busy}
              onClick={() => fileInputRef.current?.click()}
              className="px-4 py-2 text-xs font-medium bg-sky-500 hover:bg-sky-400 disabled:opacity-50 text-slate-950 rounded-md transition-colors whitespace-nowrap shrink-0"
            >
              {busy ? "Processing..." : "Upload HCRL Capture"}
            </button>
          </div>
        </header>

        <main className="flex-1 p-6 space-y-6 max-w-7xl w-full mx-auto">
          {state?.is_synthetic && (
            <div className="bg-amber-950/30 border border-amber-800/70 rounded-lg px-4 py-3 flex items-start gap-3 text-xs text-amber-200">
              <AlertTriangle className="w-4 h-4 text-amber-400 shrink-0 mt-0.5" />
              <p className="leading-relaxed">
                <strong className="font-semibold">Offline Synthetic Test Fixture Active:</strong>{" "}
                No unmodified HCRL files were detected in{" "}
                <code className="font-mono">datasets/raw/</code> or{" "}
                <code className="font-mono">datasets/uploads/</code>. The pipeline is currently
                demonstrated on an explicitly tagged 5-category synthetic test fixture corpus.
                Upload a real HCRL capture (<code className="font-mono">.csv</code> /{" "}
                <code className="font-mono">.txt</code>) to evaluate authentic vehicle bus data.
              </p>
            </div>
          )}

          {error && (
            <div className="bg-rose-950/50 border border-rose-800 rounded-lg px-4 py-3 text-xs text-rose-200">
              {error}
            </div>
          )}

          {loading || !state || !summary || !benchmark ? (
            <div className="space-y-4">
              <div className="grid grid-cols-1 sm:grid-cols-4 gap-4">
                {[0, 1, 2, 3].map((k) => (
                  <div
                    key={k}
                    className="h-28 bg-slate-900 border border-slate-800 rounded-lg animate-pulse"
                  />
                ))}
              </div>
              <div className="h-72 bg-slate-900 border border-slate-800 rounded-lg animate-pulse" />
            </div>
          ) : (
            <>
              {activePage === "dashboard" && (
                <DashboardOverview
                  state={state}
                  onInspectExplanation={openExplainability}
                  onNavigateAlerts={() => setActivePage("alerts")}
                />
              )}
              {activePage === "simulation" && <LiveSimulationView />}
              {activePage === "explorer" && <TrafficExplorerView summary={summary} />}
              {activePage === "detection" && (
                <AttackDetectionView
                  state={state}
                  settings={settings}
                  onUpdateSettings={setSettings}
                  onRunDetection={handleRunDetection}
                  onInspectExplanation={openExplainability}
                  running={busy}
                />
              )}
              {activePage === "alerts" && (
                <SecurityAlertsView
                  alerts={state.alerts}
                  onAcknowledge={handleAcknowledge}
                  onInspectExplanation={openExplainability}
                />
              )}
              {activePage === "analytics" && (
                <ModelAnalyticsView
                  benchmark={benchmark}
                  onRetrain={handleRetrain}
                  retraining={busy}
                />
              )}
              {activePage === "explainability" && (
                <ExplainabilityView
                  state={state}
                  selectedId={selectedExplainId}
                  onSelectId={setSelectedExplainId}
                />
              )}
              {activePage === "reports" && (
                <ReportsView state={state} benchmark={benchmark} summary={summary} />
              )}
              {activePage === "settings" && (
                <SettingsView
                  settings={settings}
                  onSaveSettings={handleRunDetection}
                  onUploadFile={handleUpload}
                  onClearUploads={handleClearUploads}
                  busy={busy}
                  dataOrigin={state.data_origin}
                />
              )}
            </>
          )}
        </main>
      </div>
    </div>
  );
}
