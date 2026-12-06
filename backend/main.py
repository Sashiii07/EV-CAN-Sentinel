"""FastAPI backend server exposing EV-CAN Sentinel ML & detection endpoints."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Optional

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.detection.pipeline_service import SentinelService
from src.fusion.hybrid_engine import HybridDecisionConfig
from src.security.risk_engine import RiskConfig

app = FastAPI(
    title="EV-CAN Sentinel API",
    version="1.0.0",
    description="Hybrid ML Intrusion Detection System API for Electric Vehicle CAN Bus networks.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

service = SentinelService(Path("."))
MAX_UPLOAD_BYTES = 25 * 1024 * 1024
ALLOWED_EXTENSIONS = {".csv", ".txt"}


class AnalyzeRequest(BaseModel):
    window_size: int = Field(default=100, ge=20, le=500)
    known_attack_conf_threshold: float = Field(default=0.65, ge=0.3, le=0.99)
    normal_conf_threshold: float = Field(default=0.60, ge=0.3, le=0.99)
    min_class_margin: float = Field(default=0.15, ge=0.0, le=0.8)
    anomaly_warn_threshold: float = Field(default=0.56, ge=0.3, le=0.95)
    anomaly_critical_threshold: float = Field(default=0.66, ge=0.35, le=0.99)
    medium_threshold: float = Field(default=30.0, ge=5.0, le=90.0)
    high_threshold: float = Field(default=60.0, ge=10.0, le=95.0)
    critical_threshold: float = Field(default=80.0, ge=20.0, le=99.0)


class ReplayRequest(BaseModel):
    playback_speed: float = Field(default=2.0, ge=0.1, le=20.0)
    max_frames: int = Field(default=360, ge=50, le=2000)
    window_size: int = Field(default=50, ge=20, le=200)


@app.get("/api/health")
def health() -> dict[str, object]:
    return {
        "status": "ok",
        "service": "EV-CAN Sentinel",
        "model_bundle_present": service.bundle_path.exists(),
        "passive_ids_only": True,
    }


@app.post("/api/dataset/upload")
async def upload_dataset(file: UploadFile = File(...)) -> dict[str, object]:
    raw_name = Path(file.filename or "capture.csv").name
    safe_name = re.sub(r"[^a-zA-Z0-9._-]", "_", raw_name)
    suffix = Path(safe_name).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail="Only .csv and .txt capture files are allowed.")

    content = await file.read()
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Uploaded capture exceeds 25 MB limit.")

    uploads_dir = service.uploads_dir.resolve()
    dest = (uploads_dir / safe_name).resolve()
    if not str(dest).startswith(str(uploads_dir) + "/"):
        raise HTTPException(status_code=400, detail="Invalid upload destination path.")

    dest.write_bytes(content)
    summary = service.inspector.inspect_file(dest, base_dir=uploads_dir, max_rows=10000)
    return {"uploaded_file": safe_name, "inspection": summary.to_dict()}


@app.get("/api/dataset/summary")
def dataset_summary() -> dict[str, object]:
    return service.get_dataset_summary()


@app.post("/api/detection/analyze")
def analyze(req: AnalyzeRequest) -> dict[str, object]:
    fusion_cfg = HybridDecisionConfig(
        known_attack_conf_threshold=req.known_attack_conf_threshold,
        normal_conf_threshold=req.normal_conf_threshold,
        min_class_margin=req.min_class_margin,
        anomaly_warn_threshold=req.anomaly_warn_threshold,
        anomaly_critical_threshold=req.anomaly_critical_threshold,
    )
    risk_cfg = RiskConfig(
        medium_threshold=req.medium_threshold,
        high_threshold=req.high_threshold,
        critical_threshold=req.critical_threshold,
    )
    return service.analyze_traffic(
        window_size=req.window_size,
        fusion_config=fusion_cfg,
        risk_config=risk_cfg,
    )


@app.post("/api/detection/replay")
def replay(req: ReplayRequest) -> dict[str, object]:
    return service.run_replay(
        playback_speed=req.playback_speed,
        max_frames=req.max_frames,
        window_size=req.window_size,
    )


@app.get("/api/detection/results")
def detection_results(
    outcome: Optional[str] = Query(default=None),
    limit: int = Query(default=200, ge=1, le=1000),
) -> dict[str, object]:
    state = service.get_runtime_state()
    results = state.get("results", [])
    if outcome and outcome != "All":
        results = [r for r in results if r["outcome"].lower() == outcome.lower()]
    return {
        "data_origin": state.get("data_origin"),
        "is_synthetic": state.get("is_synthetic"),
        "summary": state.get("summary"),
        "results": results[:limit],
    }


@app.get("/api/alerts")
def get_alerts(
    severity: Optional[str] = Query(default=None),
    attack_category: Optional[str] = Query(default=None),
) -> dict[str, object]:
    state = service.get_runtime_state()
    alerts = state.get("alerts", [])
    if severity and severity != "All":
        alerts = [a for a in alerts if a["severity"].lower() == severity.lower()]
    if attack_category and attack_category != "All":
        alerts = [a for a in alerts if a["attack_category"].lower() == attack_category.lower()]
    return {"count": len(alerts), "alerts": alerts}


@app.get("/api/models/metrics")
def model_metrics() -> dict[str, object]:
    return service.get_benchmark_results()


@app.get("/api/models/comparison")
def model_comparison() -> dict[str, object]:
    bench = service.get_benchmark_results()
    return {
        "is_synthetic_data": bench.get("is_synthetic_data"),
        "window_size": bench.get("window_size"),
        "models": bench.get("models", []),
        "window_ablation": bench.get("window_ablation", []),
        "feature_ablation": bench.get("feature_ablation", []),
        "leave_one_attack_out": bench.get("leave_one_attack_out", []),
    }


@app.get("/api/explainability/{item_id}")
def explainability(item_id: str) -> dict[str, object]:
    state = service.get_runtime_state()
    exp = state.get("explanations", {}).get(item_id)
    if exp is None:
        raise HTTPException(status_code=404, detail=f"Explanation not found for id {item_id}")
    return exp
