# EV-CAN Sentinel

**EV-CAN Sentinel** is a software-based Hybrid Machine Learning Intrusion Detection System (IDS) for Electric Vehicle Controller Area Networks (CAN Bus), combining class-weighted supervised **XGBoost** classification with normal-trained unsupervised **Isolation Forest** anomaly detection, a transparent **Hybrid Decision Fusion** layer, **SHAP-style Explainable AI**, **Risk Scoring & Alert Management**, and a **Software CAN Replay Simulator**.

## Important Scientific & Operational Disclaimers
- **Software-Only Passive IDS**: EV-CAN Sentinel monitors offline captures and controlled timestamp-ordered software replay. It does not require hardware CAN interfaces and does not block or inject vehicle bus messages.
- **Data Provenance**: When official HCRL Car-Hacking Dataset files are absent from `datasets/raw/`, the prototype demonstrates pipeline functionality using an explicitly tagged `SYNTHETIC_TEST_FIXTURE` corpus. Synthetic fixture metrics must never be presented as real HCRL experimental results.
- **Explainability**: SHAP attributions quantify statistical contributions to model outputs and do not prove causal physical ECU compromise. Risk scores (0–100) are uncalibrated operational severity indices.

## Obtaining the Official HCRL Car-Hacking Dataset
Download unmodified captures from https://ocslab.hksecurity.net/Dataset/CAN-intrusion-dataset and place them in `datasets/raw/`:
- `DoS_dataset.csv`
- `Fuzzy_dataset.csv`
- `gear_dataset.csv`
- `RPM_dataset.csv`
- `normal_run_data.txt`

## Running EV-CAN Sentinel

### 1. Live React SOC Dashboard + Node/Python Hybrid Backend (Port 3000)
```bash
npm install
npm run dev
```

### 2. Python Tests & CLI Dataset Inspector
```bash
python3 -m unittest discover -s tests -v
python3 -m src.data.inspector --raw-dir datasets/raw --output reports/phase1_dataset_inspection.json
```

### 3. Standalone FastAPI & Streamlit Research Workbench (Full Python Environment)
```bash
pip install -r requirements.txt
uvicorn backend.main:app --reload --port 8000
streamlit run streamlit_app/app.py
```

### 4. MySQL Schema Initialization
```bash
mysql -u root -p < database/schema.sql
```
### URL 
```bash
https://ev-can-sentinel.ai.studio/
```bash

### Authour
```bash
Sashi Vardhini  lingam
```bash
