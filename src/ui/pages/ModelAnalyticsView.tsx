import { useState } from "react";
import { PlotlyChart } from "../components/PlotlyChart";
import type { BenchmarkResponse } from "../types";

interface ModelAnalyticsViewProps {
  benchmark: BenchmarkResponse;
  onRetrain: () => Promise<void>;
  retraining: boolean;
}

export function ModelAnalyticsView({
  benchmark,
  onRetrain,
  retraining,
}: ModelAnalyticsViewProps) {
  const [selectedModelIdx, setSelectedModelIdx] = useState(0);
  const models = benchmark.models || [];
  const activeModel = models[selectedModelIdx] || models[0];

  const rocTraces = models.map((m) => ({
    x: m.roc_curve.map((p) => p.fpr),
    y: m.roc_curve.map((p) => p.tpr),
    type: "scatter",
    mode: "lines",
    name: `${m.model_name.split(" (")[0]} (${m.roc_auc.toFixed(3)})`,
  }));

  const prTraces = models.map((m) => ({
    x: m.pr_curve.map((p) => p.recall),
    y: m.pr_curve.map((p) => p.precision),
    type: "scatter",
    mode: "lines",
    name: `${m.model_name.split(" (")[0]} (${m.pr_auc.toFixed(3)})`,
  }));

  const topFeatures = (benchmark.feature_importances || []).slice(0, 10).reverse();

  return (
    <div className="space-y-6">
      <div className="bg-slate-900 border border-slate-800 rounded-lg p-5 flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2 className="text-base font-semibold text-slate-100">
            Scientific Model Comparison & Benchmarks
          </h2>
          <p className="text-xs text-slate-400 mt-0.5">
            Split: {benchmark.split_strategy} · Seed {benchmark.random_seed} · Train{" "}
            {benchmark.train_windows} / Val {benchmark.val_windows} / Test{" "}
            {benchmark.test_windows} windows
            {benchmark.is_synthetic_data
              ? " · Measured on Offline Synthetic Test Fixture (not HCRL paper metrics)"
              : " · Measured on Active Capture Corpus"}
          </p>
        </div>
        <button
          type="button"
          disabled={retraining}
          onClick={() => void onRetrain()}
          className="px-4 py-2 text-xs font-medium bg-sky-500 hover:bg-sky-400 disabled:opacity-50 text-slate-950 rounded-md transition-colors whitespace-nowrap shrink-0"
        >
          {retraining ? "Running Benchmarks..." : "Retrain & Benchmark Models"}
        </button>
      </div>

      <div className="bg-slate-900 border border-slate-800 rounded-lg p-5 overflow-x-auto">
        <h3 className="text-sm font-semibold text-slate-100 mb-3">
          Individual Models vs. Hybrid Framework vs. Avatefipour et al. (2019) Baseline
        </h3>
        <table className="w-full text-left border-collapse text-xs">
          <thead>
            <tr className="border-b border-slate-800 text-slate-400">
              <th className="py-2.5 pr-4 font-medium">Model</th>
              <th className="py-2.5 pr-4 font-medium text-right">Accuracy</th>
              <th className="py-2.5 pr-4 font-medium text-right">Precision</th>
              <th className="py-2.5 pr-4 font-medium text-right">Recall</th>
              <th className="py-2.5 pr-4 font-medium text-right">Macro F1</th>
              <th className="py-2.5 pr-4 font-medium text-right">ROC-AUC</th>
              <th className="py-2.5 pr-4 font-medium text-right">PR-AUC</th>
              <th className="py-2.5 pr-4 font-medium text-right">FPR</th>
              <th className="py-2.5 font-medium text-right">Inference (ms)</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-800/70">
            {models.map((m, idx) => (
              <tr
                key={m.model_name}
                onClick={() => setSelectedModelIdx(idx)}
                className={`cursor-pointer transition-colors ${
                  idx === selectedModelIdx ? "bg-slate-800/60" : "hover:bg-slate-800/30"
                }`}
              >
                <td className="py-2.5 pr-4 font-medium text-slate-100">{m.model_name}</td>
                <td className="py-2.5 pr-4 font-mono text-right text-slate-200">
                  {(m.accuracy * 100).toFixed(2)}%
                </td>
                <td className="py-2.5 pr-4 font-mono text-right text-slate-300">
                  {m.precision_macro.toFixed(3)}
                </td>
                <td className="py-2.5 pr-4 font-mono text-right text-slate-300">
                  {m.recall_macro.toFixed(3)}
                </td>
                <td className="py-2.5 pr-4 font-mono text-right text-sky-300">
                  {m.f1_macro.toFixed(3)}
                </td>
                <td className="py-2.5 pr-4 font-mono text-right text-slate-200">
                  {m.roc_auc.toFixed(3)}
                </td>
                <td className="py-2.5 pr-4 font-mono text-right text-slate-200">
                  {m.pr_auc.toFixed(3)}
                </td>
                <td className="py-2.5 pr-4 font-mono text-right text-slate-300">
                  {m.fpr.toFixed(3)}
                </td>
                <td className="py-2.5 font-mono text-right text-slate-300">
                  {m.avg_inference_ms.toFixed(3)}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="bg-slate-900 border border-slate-800 rounded-lg p-5">
          <h3 className="text-sm font-semibold text-slate-100">ROC Curves (Attack vs. Normal)</h3>
          <PlotlyChart
            data={rocTraces}
            layout={{
              xaxis: { title: "False Positive Rate", range: [0, 1], gridcolor: "#1e293b" },
              yaxis: { title: "True Positive Rate", range: [0, 1.05], gridcolor: "#1e293b" },
              legend: { orientation: "h", y: -0.25 },
            }}
          />
        </div>

        <div className="bg-slate-900 border border-slate-800 rounded-lg p-5">
          <h3 className="text-sm font-semibold text-slate-100">Precision-Recall Curves</h3>
          <PlotlyChart
            data={prTraces}
            layout={{
              xaxis: { title: "Recall", range: [0, 1], gridcolor: "#1e293b" },
              yaxis: { title: "Precision", range: [0, 1.05], gridcolor: "#1e293b" },
              legend: { orientation: "h", y: -0.25 },
            }}
          />
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {activeModel && (
          <div className="bg-slate-900 border border-slate-800 rounded-lg p-5">
            <h3 className="text-sm font-semibold text-slate-100 mb-1">
              Confusion Matrix — {activeModel.model_name}
            </h3>
            <p className="text-xs text-slate-400 mb-2">
              Click any row in the comparison table above to inspect its matrix
            </p>
            <PlotlyChart
              data={[
                {
                  z: activeModel.confusion_matrix,
                  x: activeModel.class_labels,
                  y: activeModel.class_labels,
                  type: "heatmap",
                  colorscale: "Blues",
                  texttemplate: "%{z}",
                  showscale: false,
                },
              ]}
              layout={{
                xaxis: { title: "Predicted Class" },
                yaxis: { title: "True Class", autorange: "reversed" },
              }}
            />
          </div>
        )}

        <div className="bg-slate-900 border border-slate-800 rounded-lg p-5">
          <h3 className="text-sm font-semibold text-slate-100 mb-1">
            Top Selected Features (XGBoost Split Importance)
          </h3>
          <p className="text-xs text-slate-400 mb-2">
            Fitted strictly on training split to prevent leakage
          </p>
          <PlotlyChart
            data={[
              {
                x: topFeatures.map((f) => f.xgb_split_importance),
                y: topFeatures.map((f) => f.feature),
                type: "bar",
                orientation: "h",
                marker: { color: "#38bdf8" },
              },
            ]}
            layout={{
              margin: { t: 20, r: 20, b: 40, l: 170 },
              xaxis: { title: "Relative Importance", gridcolor: "#1e293b" },
              yaxis: { gridcolor: "#1e293b" },
            }}
          />
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <div className="bg-slate-900 border border-slate-800 rounded-lg p-5">
          <h3 className="text-sm font-semibold text-slate-100 mb-3">
            Window Size Ablation (50 / 100 / 200)
          </h3>
          <table className="w-full text-xs text-left border-collapse">
            <thead>
              <tr className="border-b border-slate-800 text-slate-400">
                <th className="py-2 pr-2">Window</th>
                <th className="py-2 pr-2 text-right">Acc</th>
                <th className="py-2 pr-2 text-right">Macro F1</th>
                <th className="py-2 text-right">AUC</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70 font-mono">
              {(benchmark.window_ablation || []).map((w) => (
                <tr key={w.window_size}>
                  <td className="py-2 pr-2 text-slate-200">{w.window_size}</td>
                  <td className="py-2 pr-2 text-right">{(w.accuracy * 100).toFixed(1)}%</td>
                  <td className="py-2 pr-2 text-right">{w.f1_macro.toFixed(3)}</td>
                  <td className="py-2 text-right">{w.roc_auc.toFixed(3)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        <div className="bg-slate-900 border border-slate-800 rounded-lg p-5">
          <h3 className="text-sm font-semibold text-slate-100 mb-3">
            Feature Group Ablation
          </h3>
          <table className="w-full text-xs text-left border-collapse">
            <thead>
              <tr className="border-b border-slate-800 text-slate-400">
                <th className="py-2 pr-2">Group</th>
                <th className="py-2 pr-2 text-right">Dims</th>
                <th className="py-2 pr-2 text-right">Acc</th>
                <th className="py-2 text-right">F1</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70 font-mono">
              {(benchmark.feature_ablation || []).map((g) => (
                <tr key={g.feature_group}>
                  <td className="py-2 pr-2 font-sans text-slate-200">{g.feature_group}</td>
                  <td className="py-2 pr-2 text-right">{g.feature_count}</td>
                  <td className="py-2 pr-2 text-right">{(g.accuracy * 100).toFixed(1)}%</td>
                  <td className="py-2 text-right">{g.f1_macro.toFixed(3)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        <div className="bg-slate-900 border border-slate-800 rounded-lg p-5">
          <h3 className="text-sm font-semibold text-slate-100 mb-3">
            Leave-One-Attack-Out (Unseen Attacks)
          </h3>
          <table className="w-full text-xs text-left border-collapse">
            <thead>
              <tr className="border-b border-slate-800 text-slate-400">
                <th className="py-2 pr-2">Held-Out</th>
                <th className="py-2 pr-2 text-right">Sup Only</th>
                <th className="py-2 text-right">Hybrid</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70 font-mono">
              {(benchmark.leave_one_attack_out || []).map((row) => (
                <tr key={row.held_out_attack}>
                  <td className="py-2 pr-2 font-sans text-slate-200">
                    {row.held_out_attack}
                  </td>
                  <td className="py-2 pr-2 text-right text-slate-400">
                    {(row.supervised_only_detection_rate * 100).toFixed(1)}%
                  </td>
                  <td className="py-2 text-right text-sky-300">
                    {(row.hybrid_detection_rate * 100).toFixed(1)}%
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
