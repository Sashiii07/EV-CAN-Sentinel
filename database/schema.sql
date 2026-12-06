-- EV-CAN Sentinel MySQL 8.0 Schema Initialization Script
-- Reproducible relational persistence for datasets, detection sessions,
-- results, alerts, model registry metadata, and scientific benchmarks.

CREATE DATABASE IF NOT EXISTS ev_can_sentinel
  CHARACTER SET utf8mb4
  COLLATE utf8mb4_unicode_ci;

USE ev_can_sentinel;

CREATE TABLE IF NOT EXISTS datasets (
  id BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY,
  dataset_name VARCHAR(128) NOT NULL,
  source_format VARCHAR(64) NOT NULL,
  sha256_hash CHAR(64) NOT NULL,
  data_origin ENUM('REAL_HCRL', 'UPLOADED_CAPTURE', 'SYNTHETIC_TEST_FIXTURE') NOT NULL,
  is_synthetic BOOLEAN NOT NULL DEFAULT FALSE,
  total_frames INT UNSIGNED NOT NULL DEFAULT 0,
  malformed_frames INT UNSIGNED NOT NULL DEFAULT 0,
  attack_breakdown_json JSON NOT NULL,
  created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
  UNIQUE KEY uq_dataset_sha256 (sha256_hash)
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS model_metadata (
  id BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY,
  model_name VARCHAR(128) NOT NULL,
  model_family ENUM('XGBoost', 'RandomForest', 'IsolationForest', 'OneClassSVM', 'Avatefipour2019', 'HybridFusion') NOT NULL,
  version VARCHAR(32) NOT NULL,
  feature_set_name VARCHAR(64) NOT NULL,
  hyperparams_json JSON NOT NULL,
  artifact_path VARCHAR(255) NOT NULL,
  random_seed INT NOT NULL DEFAULT 42,
  is_reproduced_baseline BOOLEAN NOT NULL DEFAULT FALSE,
  trained_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
  INDEX idx_model_family_version (model_family, version)
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS detection_sessions (
  id BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY,
  dataset_id BIGINT UNSIGNED NULL,
  model_id BIGINT UNSIGNED NULL,
  session_mode ENUM('BATCH_ANALYSIS', 'OFFLINE_SOFTWARE_REPLAY') NOT NULL,
  playback_speed DECIMAL(5,2) NULL,
  window_size INT UNSIGNED NOT NULL DEFAULT 100,
  total_windows INT UNSIGNED NOT NULL DEFAULT 0,
  suspicious_windows INT UNSIGNED NOT NULL DEFAULT 0,
  started_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
  completed_at TIMESTAMP NULL,
  CONSTRAINT fk_session_dataset FOREIGN KEY (dataset_id) REFERENCES datasets(id) ON DELETE SET NULL,
  CONSTRAINT fk_session_model FOREIGN KEY (model_id) REFERENCES model_metadata(id) ON DELETE SET NULL
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS detection_results (
  id BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY,
  session_id BIGINT UNSIGNED NOT NULL,
  result_code VARCHAR(32) NOT NULL,
  window_id VARCHAR(128) NOT NULL,
  capture_id VARCHAR(128) NOT NULL,
  window_start_ts DOUBLE NOT NULL,
  window_end_ts DOUBLE NOT NULL,
  dominant_can_id_hex VARCHAR(16) NOT NULL,
  hybrid_outcome VARCHAR(64) NOT NULL,
  predicted_category VARCHAR(32) NOT NULL,
  ground_truth_category VARCHAR(32) NULL,
  xgb_confidence DECIMAL(6,4) NOT NULL,
  if_anomaly_score DECIMAL(6,4) NOT NULL,
  risk_score DECIMAL(5,2) NOT NULL,
  severity ENUM('Low', 'Medium', 'High', 'Critical') NOT NULL,
  detection_method VARCHAR(96) NOT NULL,
  class_probabilities_json JSON NOT NULL,
  is_synthetic BOOLEAN NOT NULL DEFAULT FALSE,
  created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
  CONSTRAINT fk_result_session FOREIGN KEY (session_id) REFERENCES detection_sessions(id) ON DELETE CASCADE,
  INDEX idx_results_session_sev (session_id, severity),
  INDEX idx_results_can_id (dominant_can_id_hex)
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS security_alerts (
  id BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY,
  alert_code VARCHAR(32) NOT NULL,
  session_id BIGINT UNSIGNED NOT NULL,
  result_id BIGINT UNSIGNED NOT NULL,
  alert_timestamp DOUBLE NOT NULL,
  can_id_hex VARCHAR(16) NOT NULL,
  attack_category VARCHAR(32) NOT NULL,
  severity ENUM('Low', 'Medium', 'High', 'Critical') NOT NULL,
  risk_score DECIMAL(5,2) NOT NULL,
  detection_method VARCHAR(96) NOT NULL,
  confidence DECIMAL(6,4) NOT NULL,
  anomaly_score DECIMAL(6,4) NOT NULL,
  explanation_summary TEXT NOT NULL,
  shap_top_features_json JSON NOT NULL,
  acknowledged BOOLEAN NOT NULL DEFAULT FALSE,
  is_synthetic BOOLEAN NOT NULL DEFAULT FALSE,
  created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
  CONSTRAINT fk_alert_session FOREIGN KEY (session_id) REFERENCES detection_sessions(id) ON DELETE CASCADE,
  CONSTRAINT fk_alert_result FOREIGN KEY (result_id) REFERENCES detection_results(id) ON DELETE CASCADE,
  INDEX idx_alerts_sev_cat (severity, attack_category),
  INDEX idx_alerts_ack (acknowledged)
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS experiment_results (
  id BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY,
  experiment_name VARCHAR(128) NOT NULL,
  model_id BIGINT UNSIGNED NULL,
  model_label VARCHAR(128) NOT NULL,
  split_strategy VARCHAR(96) NOT NULL,
  window_size INT UNSIGNED NOT NULL,
  accuracy DECIMAL(6,4) NOT NULL,
  precision_macro DECIMAL(6,4) NOT NULL,
  recall_macro DECIMAL(6,4) NOT NULL,
  f1_macro DECIMAL(6,4) NOT NULL,
  f1_weighted DECIMAL(6,4) NOT NULL,
  fpr DECIMAL(6,4) NOT NULL,
  tpr DECIMAL(6,4) NOT NULL,
  roc_auc DECIMAL(6,4) NOT NULL,
  pr_auc DECIMAL(6,4) NOT NULL,
  avg_inference_ms DECIMAL(10,4) NOT NULL,
  confusion_matrix_json JSON NOT NULL,
  is_synthetic_data BOOLEAN NOT NULL DEFAULT FALSE,
  notes TEXT NULL,
  evaluated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
  CONSTRAINT fk_exp_model FOREIGN KEY (model_id) REFERENCES model_metadata(id) ON DELETE SET NULL,
  INDEX idx_exp_name_window (experiment_name, window_size)
) ENGINE=InnoDB;
