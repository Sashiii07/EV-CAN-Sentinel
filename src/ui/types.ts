export type SocPageId =
  | "dashboard"
  | "simulation"
  | "explorer"
  | "detection"
  | "alerts"
  | "analytics"
  | "explainability"
  | "reports"
  | "settings";

export interface DetectionSummary {
  total_frames_processed: number;
  total_windows_analyzed: number;
  normal_windows: number;
  suspicious_windows: number;
  total_alerts: number;
  outcome_distribution: Record<string, number>;
  attack_distribution: Record<string, number>;
}

export interface DetectionResultItem {
  result_id: string;
  alert_id: string | null;
  window_id: string;
  capture_id: string;
  start_timestamp: number;
  end_timestamp: number;
  can_id_hex: string;
  ground_truth_category: string;
  is_attack_ground_truth: boolean;
  outcome: string;
  predicted_category: string;
  is_flagged_suspicious: boolean;
  detection_method: string;
  confidence: number;
  anomaly_score: number;
  anomaly_threshold: number;
  risk_score: number;
  severity: string;
  class_probabilities: Record<string, number>;
  is_synthetic: boolean;
}

export interface SecurityAlertItem {
  alert_id: string;
  window_id: string;
  capture_id: string;
  timestamp: number;
  can_id_hex: string;
  attack_category: string;
  outcome: string;
  severity: string;
  risk_score: number;
  detection_method: string;
  confidence: number;
  anomaly_score: number;
  explanation: string;
  top_features: FeatureAttributionItem[];
  is_synthetic: boolean;
  acknowledged: boolean;
}

export interface FeatureAttributionItem {
  feature_name: string;
  description: string;
  raw_value: number;
  standardized_value: number;
  shap_contribution: number;
  normal_deviation_z: number;
  direction: string;
}

export interface ExplainabilityPayload {
  window_id: string;
  outcome: string;
  predicted_category: string;
  confidence: number;
  anomaly_score: number;
  anomaly_threshold: number;
  top_features: FeatureAttributionItem[];
  reasons: string[];
  disclaimer: string;
}

export interface RuntimeStateResponse {
  updated_at_utc: string;
  data_origin: string;
  is_synthetic: boolean;
  window_size: number;
  summary: DetectionSummary;
  results: DetectionResultItem[];
  alerts: SecurityAlertItem[];
  explanations: Record<string, ExplainabilityPayload>;
}

export interface DatasetSummaryResponse {
  active_data_origin: string;
  is_synthetic: boolean;
  active_frame_count: number;
  category_distribution: Record<string, number>;
  top_can_ids: Array<{ can_id: string; count: number }>;
  dlc_distribution: Record<string, number>;
  raw_hcrl_inspection: {
    files_found: number;
    dataset_available: boolean;
    official_dataset_url: string;
    files: Array<Record<string, unknown>>;
    notes: string[];
  };
  uploaded_captures_inspection: {
    files_found: number;
    dataset_available: boolean;
    files: Array<Record<string, unknown>>;
  };
  sample_frames: Array<Record<string, unknown>>;
}

export interface ModelEvaluationReport {
  model_name: string;
  sample_count: number;
  accuracy: number;
  precision_macro: number;
  recall_macro: number;
  f1_macro: number;
  f1_weighted: number;
  per_class_metrics: Record<
    string,
    { precision: number; recall: number; f1: number; support: number }
  >;
  fpr: number;
  tpr: number;
  roc_auc: number;
  pr_auc: number;
  confusion_matrix: number[][];
  class_labels: string[];
  avg_inference_ms: number;
  detection_latency_ms: number;
  roc_curve: Array<{ fpr: number; tpr: number }>;
  pr_curve: Array<{ recall: number; precision: number }>;
  is_synthetic_data: boolean;
  notes: string;
}

export interface BenchmarkResponse {
  random_seed: number;
  window_size: number;
  split_strategy: string;
  train_windows: number;
  val_windows: number;
  test_windows: number;
  is_synthetic_data: boolean;
  data_origin: string;
  feature_importances: Array<{
    feature: string;
    anova_importance: number;
    xgb_split_importance: number;
  }>;
  models: ModelEvaluationReport[];
  window_ablation: Array<{
    window_size: number;
    test_windows: number;
    accuracy: number;
    f1_macro: number;
    roc_auc: number;
    avg_inference_ms: number;
  }>;
  feature_ablation: Array<{
    feature_group: string;
    feature_count: number;
    accuracy: number;
    f1_macro: number;
    roc_auc: number;
  }>;
  leave_one_attack_out: Array<{
    held_out_attack: string;
    unseen_windows: number;
    supervised_only_detection_rate: number;
    hybrid_detection_rate: number;
    flagged_as_unfamiliar_count: number;
  }>;
}

export interface ReplayResponse {
  monitoring_mode: string;
  is_hardware_realtime: boolean;
  playback_speed: number;
  data_origin: string;
  is_synthetic: boolean;
  frames: Array<{
    sequence_no: number;
    capture_id: string;
    original_timestamp: number;
    simulated_delay_ms: number;
    can_id_hex: string;
    dlc: number;
    payload_hex: string;
    original_flag: string;
    ground_truth_category: string;
    is_attack_ground_truth: boolean;
  }>;
  window_timeline: Array<{
    window_id: string;
    capture_id: string;
    end_timestamp: number;
    can_id_hex: string;
    outcome: string;
    predicted_category: string;
    ground_truth_category: string;
    confidence: number;
    anomaly_score: number;
    risk_score: number;
    severity: string;
  }>;
}

export interface SentinelSettings {
  window_size: number;
  known_attack_conf_threshold: number;
  normal_conf_threshold: number;
  min_class_margin: number;
  anomaly_warn_threshold: number;
  anomaly_critical_threshold: number;
  medium_threshold: number;
  high_threshold: number;
  critical_threshold: number;
}
