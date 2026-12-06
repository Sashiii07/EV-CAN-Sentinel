import { useEffect, useRef } from "react";
import Plotly from "plotly.js-dist-min";

interface PlotlyChartProps {
  data: unknown[];
  layout?: Record<string, unknown>;
  className?: string;
}

export function PlotlyChart({ data, layout, className = "w-full h-72" }: PlotlyChartProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;

    const mergedLayout: Record<string, unknown> = {
      paper_bgcolor: "rgba(0,0,0,0)",
      plot_bgcolor: "rgba(15,23,42,0.45)",
      font: {
        family: "DM Sans, sans-serif",
        color: "#cbd5e1",
        size: 12,
      },
      margin: { t: 28, r: 20, b: 44, l: 52 },
      xaxis: {
        gridcolor: "#1e293b",
        zerolinecolor: "#334155",
      },
      yaxis: {
        gridcolor: "#1e293b",
        zerolinecolor: "#334155",
      },
      ...layout,
    };

    Plotly.react(el, data, mergedLayout, {
      responsive: true,
      displayModeBar: false,
    });

    return () => {
      Plotly.purge(el);
    };
  }, [data, layout]);

  return <div ref={containerRef} className={className} />;
}
