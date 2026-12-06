import { PlotlyChart } from "../components/PlotlyChart";
import type { ExplainabilityPayload, RuntimeStateResponse } from "../types";

interface ExplainabilityViewProps {
  state: RuntimeStateResponse;
  selectedId: string;
  onSelectId: (id: string) => void;
}

export function ExplainabilityView({
  state,
  selectedId,
  onSelectId,
}: ExplainabilityViewProps) {
  const keys = Object.keys(state.explanations || {});
  const activeId = state.explanations[selectedId] ? selectedId : keys[0] || "";
  const exp: ExplainabilityPayload | undefined = state.explanations[activeId];
  const matchedResult = state.results.find(
    (r) => r.result_id === activeId || r.alert_id === activeId
  );

  if (!exp) {
    return (
      <div className="bg-slate-900 border border-slate-800 rounded-lg p-8 text-center text-sm text-slate-400">
        No explainability records available yet. Run hybrid detection first.
      </div>
    );
  }

  const orderedFeatures = [...exp.top_features].reverse();
  const probEntries = matchedResult
    ? Object.entries(matchedResult.class_probabilities)
    : [];

  return (
    <div className="space-y-6">
      <div className="bg-slate-900 border border-slate-800 rounded-lg p-5 flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2 className="text-base font-semibold text-slate-100">
            Explainable AI (SHAP Feature Attributions & Anomaly Rationale)
          </h2>
          <p className="text-xs text-slate-400 mt-0.5">{exp.disclaimer}</p>
        </div>

        <select
          value={activeId}
          onChange={(e) => onSelectId(e.target.value)}
          className="px-3 py-2 text-xs font-mono bg-slate-950 border border-slate-700 rounded-md text-slate-100 focus:outline-none focus:border-sky-500"
        >
          {keys.slice(0, 120).map((id) => (
            <option key={id} value={id}>
              {id}
            </option>
          ))}
        </select>
      </div>

      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="bg-slate-900 border border-slate-800 rounded-lg p-4">
          <p className="text-xs text-slate-400">Hybrid Decision Outcome</p>
          <p className="mt-1.5 text-sm font-semibold text-slate-100">{exp.outcome}</p>
        </div>
        <div className="bg-slate-900 border border-slate-800 rounded-lg p-4">
          <p className="text-xs text-slate-400">Predicted Category</p>
          <p className="mt-1.5 text-sm font-semibold text-sky-300">{exp.predicted_category}</p>
        </div>
        <div className="bg-slate-900 border border-slate-800 rounded-lg p-4">
          <p className="text-xs text-slate-400">XGBoost Confidence</p>
          <p className="mt-1.5 text-sm font-mono font-semibold text-slate-100">
            {(exp.confidence * 100).toFixed(2)}%
          </p>
        </div>
        <div className="bg-slate-900 border border-slate-800 rounded-lg p-4">
          <p className="text-xs text-slate-400">Isolation Forest Score</p>
          <p className="mt-1.5 text-sm font-mono font-semibold text-amber-400">
            {exp.anomaly_score.toFixed(4)} (thr {exp.anomaly_threshold.toFixed(3)})
          </p>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <div className="lg:col-span-2 bg-slate-900 border border-slate-800 rounded-lg p-5">
          <h3 className="text-sm font-semibold text-slate-100 mb-1">
            Feature Contribution Impact (Tree-Path SHAP Attribution)
          </h3>
          <p className="text-xs text-slate-400 mb-2">
            Positive values push logits toward the predicted class; negative values oppose it
          </p>
          <PlotlyChart
            data={[
              {
                x: orderedFeatures.map((f) => f.shap_contribution),
                y: orderedFeatures.map((f) => f.feature_name),
                type: "bar",
                orientation: "h",
                marker: {
                  color: orderedFeatures.map((f) =>
                    f.shap_contribution >= 0 ? "#ef4444" : "#10b981"
                  ),
                },
              },
            ]}
            layout={{
              margin: { t: 20, r: 24, b: 44, l: 175 },
              xaxis: { title: "Logit Attribution", gridcolor: "#1e293b" },
              yaxis: { gridcolor: "#1e293b" },
            }}
          />
        </div>

        <div className="bg-slate-900 border border-slate-800 rounded-lg p-5 space-y-5">
          <div>
            <h3 className="text-sm font-semibold text-slate-100 mb-2">
              Suspicious Classification Rationale
            </h3>
            <ul className="space-y-2 text-xs text-slate-300 leading-relaxed list-disc pl-4">
              {exp.reasons.map((reason, i) => (
                <li key={i}>{reason}</li>
              ))}
            </ul>
          </div>

          {probEntries.length > 0 && (
            <div className="border-t border-slate-800 pt-4">
              <h4 className="text-xs font-semibold text-slate-300 mb-2">
                Supervised Class Probabilities
              </h4>
              <div className="space-y-2">
                {probEntries.map(([cls, p]) => (
                  <div key={cls} className="space-y-1">
                    <div className="flex justify-between text-xs">
                      <span className="text-slate-300">{cls}</span>
                      <span className="font-mono text-slate-200">
                        {(p * 100).toFixed(1)}%
                      </span>
                    </div>
                    <div className="h-1.5 bg-slate-800 rounded overflow-hidden">
                      <div
                        className="h-full bg-sky-500"
                        style={{ width: `${Math.min(100, Math.round(p * 100))}%` }}
                      />
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      </div>

      <div className="bg-slate-900 border border-slate-800 rounded-lg p-5 overflow-x-auto">
        <h3 className="text-sm font-semibold text-slate-100 mb-3">
          Feature Values & Normal Baseline Deviation
        </h3>
        <table className="w-full text-left border-collapse text-xs">
          <thead>
            <tr className="border-b border-slate-800 text-slate-400">
              <th className="py-2 pr-4 font-medium">Feature</th>
              <th className="py-2 pr-4 font-medium">Description</th>
              <th className="py-2 pr-4 font-medium text-right">Raw Value</th>
              <th className="py-2 pr-4 font-medium text-right">Normal Dev (|z|)</th>
              <th className="py-2 font-medium text-right">SHAP Impact</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-800/70">
            {exp.top_features.map((f) => (
              <tr key={f.feature_name}>
                <td className="py-2 pr-4 font-mono text-sky-300">{f.feature_name}</td>
                <td className="py-2 pr-4 text-slate-300">{f.description}</td>
                <td className="py-2 pr-4 font-mono text-right text-slate-200">
                  {f.raw_value.toFixed(4)}
                </td>
                <td className="py-2 pr-4 font-mono text-right text-amber-300">
                  {f.normal_deviation_z.toFixed(2)}
                </td>
                <td className="py-2 font-mono text-right text-slate-200">
                  {f.shap_contribution >= 0 ? "+" : ""}
                  {f.shap_contribution.toFixed(4)}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
