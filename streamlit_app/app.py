"""EV-CAN Sentinel 10-page Streamlit Research Dashboard."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.detection.pipeline_service import SentinelService
from src.fusion.hybrid_engine import HybridDecisionConfig

st.set_page_config(page_title="EV-CAN Sentinel Research Workbench", layout="wide")

service = SentinelService(ROOT)

PAGES = [
    "1. Overview",
    "2. Dataset Explorer",
    "3. CAN Traffic Monitor",
    "4. Attack Detection",
    "5. Attack Classification",
    "6. Anomaly Analysis",
    "7. Explainable AI",
    "8. Model Performance",
    "9. Experiment Comparison",
    "10. Alert History",
]

st.sidebar.title("EV-CAN Sentinel")
st.sidebar.caption("Research & Evaluation Workbench")
page = st.sidebar.radio("Navigation", PAGES)

uploaded = st.sidebar.file_uploader("Upload HCRL CSV / TXT Capture", type=["csv", "txt"])
if uploaded is not None:
    safe_name = Path(uploaded.name).name
    dest = service.uploads_dir / safe_name
    dest.write_bytes(uploaded.getvalue())
    st.sidebar.success(f"Loaded {safe_name} into datasets/uploads/")

summary = service.get_dataset_summary()
state = service.get_runtime_state()
bench = service.get_benchmark_results()

if summary["is_synthetic"]:
    st.warning(
        "Active Corpus: SYNTHETIC TEST FIXTURE (Offline Demonstration). "
        "Place official HCRL Car-Hacking files in datasets/raw/ or upload via the sidebar for real experimental results."
    )

results_df = pd.DataFrame(state.get("results", []))
alerts_df = pd.DataFrame(state.get("alerts", []))

if page == "1. Overview":
    st.title("EV-CAN Sentinel — Hybrid CAN Bus IDS Overview")
    s = state["summary"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("CAN Messages Processed", s["total_frames_processed"])
    c2.metric("Normal Windows", s["normal_windows"])
    c3.metric("Suspicious Windows", s["suspicious_windows"])
    c4.metric("Security Alerts", s["total_alerts"])

    if not results_df.empty:
        fig = px.histogram(results_df, x="predicted_category", color="outcome", title="Detection Outcome Distribution")
        st.plotly_chart(fig, use_container_width=True)

elif page == "2. Dataset Explorer":
    st.title("Dataset Explorer & Integrity Audit")
    st.json(summary["raw_hcrl_inspection"])
    if summary["top_can_ids"]:
        id_df = pd.DataFrame(summary["top_can_ids"])
        st.plotly_chart(px.bar(id_df, x="can_id", y="count", title="CAN ID Frequency Distribution"), use_container_width=True)

elif page == "3. CAN Traffic Monitor":
    st.title("Offline Software CAN Traffic Replay")
    speed = st.slider("Playback Speed (x)", 0.5, 10.0, 2.0, 0.5)
    if st.button("Run Software Replay"):
        rep = service.run_replay(playback_speed=speed, max_frames=300, window_size=50)
        st.info("Mode: OFFLINE_SOFTWARE_REPLAY (Passive IDS monitoring; original timestamps preserved as metadata)")
        st.dataframe(pd.DataFrame(rep["frames"][:100]), use_container_width=True)

elif page == "4. Attack Detection":
    st.title("Hybrid Attack Detection")
    win_sz = st.selectbox("Window Size (frames)", [50, 100, 200], index=1)
    anom_thr = st.slider("Isolation Forest Anomaly Threshold", 0.45, 0.85, 0.56, 0.01)
    if st.button("Run Hybrid Detection"):
        state = service.analyze_traffic(
            window_size=win_sz,
            fusion_config=HybridDecisionConfig(anomaly_warn_threshold=anom_thr),
        )
        results_df = pd.DataFrame(state["results"])
    if not results_df.empty:
        st.plotly_chart(
            px.line(results_df, x="end_timestamp", y="risk_score", color="outcome", title="Risk Score Timeline"),
            use_container_width=True,
        )
        st.dataframe(results_df.head(100), use_container_width=True)

elif page == "5. Attack Classification":
    st.title("Supervised Attack Classification (XGBoost)")
    if not results_df.empty:
        st.plotly_chart(
            px.pie(results_df, names="predicted_category", title="Predicted Traffic Class Breakdown"),
            use_container_width=True,
        )

elif page == "6. Anomaly Analysis":
    st.title("Unsupervised Isolation Forest Anomaly Scores")
    if not results_df.empty:
        fig = px.scatter(
            results_df,
            x="end_timestamp",
            y="anomaly_score",
            color="is_attack_ground_truth",
            title="Window Anomaly Scores vs. Threshold",
        )
        fig.add_hline(y=float(results_df["anomaly_threshold"].iloc[0]), line_dash="dash", line_color="red")
        st.plotly_chart(fig, use_container_width=True)

elif page == "7. Explainable AI":
    st.title("Explainable AI (SHAP Feature Attributions)")
    st.caption("Feature attributions reflect statistical contributions and do not prove physical attack causation.")
    exps = state.get("explanations", {})
    if exps:
        selected_id = st.selectbox("Select Detection Result / Alert ID", list(exps.keys())[:100])
        exp = exps[selected_id]
        st.write("**Outcome:**", exp["outcome"], "| **Predicted:**", exp["predicted_category"])
        for r in exp["reasons"]:
            st.write("- ", r)
        feat_df = pd.DataFrame(exp["top_features"])
        st.plotly_chart(
            px.bar(feat_df, x="shap_contribution", y="feature_name", orientation="h", title="Feature Attribution Impact"),
            use_container_width=True,
        )

elif page == "8. Model Performance":
    st.title("Model Performance, ROC/PR Curves & Confusion Matrix")
    models = bench.get("models", [])
    if models:
        names = [m["model_name"] for m in models]
        chosen = st.selectbox("Inspect Model", names)
        m = next(item for item in models if item["model_name"] == chosen)
        cm_fig = px.imshow(m["confusion_matrix"], x=m["class_labels"], y=m["class_labels"], text_auto=True, title=f"Confusion Matrix — {chosen}")
        st.plotly_chart(cm_fig, use_container_width=True)

        roc_fig = go.Figure()
        for item in models:
            pts = item["roc_curve"]
            roc_fig.add_trace(go.Scatter(x=[p["fpr"] for p in pts], y=[p["tpr"] for p in pts], name=f"{item['model_name']} (AUC={item['roc_auc']})"))
        roc_fig.update_layout(title="ROC Curves", xaxis_title="False Positive Rate", yaxis_title="True Positive Rate")
        st.plotly_chart(roc_fig, use_container_width=True)

elif page == "9. Experiment Comparison":
    st.title("Model, Window Size, Feature & LOAO Experiment Comparison")
    st.dataframe(pd.DataFrame(bench.get("models", []))[
        ["model_name", "accuracy", "precision_macro", "recall_macro", "f1_macro", "roc_auc", "pr_auc", "fpr", "avg_inference_ms"]
    ], use_container_width=True)
    st.subheader("Window Size Ablation (50 / 100 / 200)")
    st.dataframe(pd.DataFrame(bench.get("window_ablation", [])), use_container_width=True)
    st.subheader("Leave-One-Attack-Type-Out (Unseen Attack Generalization)")
    st.dataframe(pd.DataFrame(bench.get("leave_one_attack_out", [])), use_container_width=True)

elif page == "10. Alert History":
    st.title("Security Alert History")
    if not alerts_df.empty:
        st.dataframe(alerts_df, use_container_width=True)
    else:
        st.info("No security alerts emitted yet.")
