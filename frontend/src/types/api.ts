/**
 * Strict TypeScript interfaces generated from `backend/openapi_schema.json`.
 */

export type RegimeType = "captive" | "beached";
export type HealthLabel = "Healthy" | "Sick";
export type DecimationMethod = "none" | "lttb_minmax_peak_preserving";

export interface ModelValidationMetrics {
  accuracy_breath_level?: number | null;
  accuracy_animal_level?: number | null;
  balanced_accuracy?: number | null;
  sensitivity_sick?: number | null;
  specificity_healthy?: number | null;
  roc_auc?: number | null;
  tss?: number | null;
  brier_score?: number | null;
  optimal_threshold: number;
  fallback_threshold?: number | null;
  fahlman_2025_threshold?: number | null;
  default_threshold?: number;
  n_training_animals?: number | null;
  n_test_animals?: number | null;
  n_training_breaths?: number | null;
  n_estimators?: number | null;
  analysis_type?: string | null;
  cv_summary?: Record<string, unknown>;
}

export interface SingleModelStatus {
  regime: RegimeType;
  loaded: boolean;
  model_path: string;
  model_variant: string;
  submodels?: string[];
  n_features?: number;
  n_selected_features?: number;
  created_at_utc?: string | null;
  validation_metrics?: ModelValidationMetrics | null;
  error?: string | null;
}

export interface RegimeModelsMap {
  captive: SingleModelStatus;
  beached: SingleModelStatus;
}

export interface ModelsStatusResponse {
  status: "ok" | "degraded";
  all_loaded: boolean;
  models: RegimeModelsMap;
}

export interface KpiSummary {
  regime: RegimeType;
  total_sessions: number;
  healthy_sessions: number;
  sick_sessions: number;
  total_animals: number;
  healthy_animals: number;
  sick_animals: number;
  mixed_sessions_animals: number;
  total_breaths: number;
  healthy_breaths: number;
  sick_breaths: number;
  qc_ok_breaths: number;
  qc_flagged_breaths: number;
  mask_leak_breaths: number;
  mean_probability_healthy?: number | null;
  mean_probability_sick?: number | null;
  mean_fahlman_2025_prob_sick?: number | null;
  sampling_rates_hz?: number[];
  submodels_used?: string[];
}

export interface SessionRecord {
  Espirometria_ID: number;
  File: string;
  Animal: string;
  Model_Used: string;
  submodel: string;
  Optimal_Threshold: number;
  Total_Breaths: number;
  Healthy_Breaths: number;
  Sick_Breaths: number;
  Predicted_Health: HealthLabel;
  Tie_Broken: boolean;
  Breath_Agreement: number;
  Mean_Probability_Healthy: number;
  Mean_Probability_Sick: number;
  Mean_Fahlman_2025_Prob_Sick?: number | null;
  Fahlman_2025_Pred?: string | null;
  OK_QC_Breaths: number;
  Flagged_QC_Breaths: number;
}

export interface AnimalRecord {
  Animal: string;
  Sex: string;
  Body_mass?: number | null;
  Model_Used: string;
  submodel: string;
  Optimal_Threshold: number;
  N_Files: number;
  Total_Breaths: number;
  Healthy_Breaths: number;
  Sick_Breaths: number;
  Predicted_Health: HealthLabel;
  Tie_Broken: boolean;
  Mixed_Sessions: boolean;
  Breath_Agreement: number;
  Mean_Probability_Healthy: number;
  Mean_Probability_Sick: number;
  Mean_Class_Confidence: number;
  Mean_Fahlman_2025_Prob_Sick?: number | null;
  Fahlman_2025_Pred?: string | null;
  OK_QC_Breaths: number;
  Flagged_QC_Breaths: number;
}

export interface BreathRecord {
  Espirometria_ID: number;
  File: string;
  Respiracion_ID: number;
  Breath_UID: string;
  Animal: string;
  Sex: string;
  Body_mass?: number | null;
  Model_Used: string;
  submodel: string;
  Optimal_Threshold: number;
  Predicted_Health: HealthLabel;
  Probability_Healthy: number;
  Probability_Sick: number;
  Confidence: number;
  Fahlman_2025_Prob_Sick?: number | null;
  Fahlman_2025_Pred?: string | null;
  quality_flag?: string;
  leak_ratio?: number | null;
  clinical_warning?: string;
  PEF?: number | null;
  PIF?: number | null;
  VE?: number | null;
  Vi?: number | null;
  "T75-25VE"?: number | null;
  "Rdec-ef"?: number | null;
  Vpif?: number | null;
  Tb?: number | null;
  Te?: number | null;
  Ti?: number | null;
  Herzios?: number | null;
}

export interface FlowTimeCurve {
  t_s: number[];
  flow_ls: number[];
}

export interface VolumeTimeCurve {
  t_s: number[];
  volume_l: number[];
}

export interface FlowVolumeLoop {
  volume_l: number[];
  flow_ls: number[];
}

export interface BreathLandmarks {
  abs_start_time_s: number;
  abs_end_time_s: number;
  duration_s: number;
  phase_switch_time_s?: number | null;
  phase_switch_flow_ls?: number | null;
  phase_switch_volume_l?: number | null;
  pef_time_s: number;
  pef_flow_ls: number;
  pef_volume_l: number;
  pif_time_s: number;
  pif_flow_ls: number;
  pif_volume_l: number;
}

export interface BreathCurvesRecord {
  Breath_UID: string;
  Espirometria_ID: number;
  Respiracion_ID: number;
  Animal: string;
  File: string;
  Predicted_Health?: HealthLabel | null;
  quality_flag?: string;
  sampling_rate_hz?: number | null;
  raw_n_points: number;
  n_points: number;
  decimation_method: DecimationMethod;
  landmarks: BreathLandmarks;
  flow_time: FlowTimeCurve;
  volume_time: VolumeTimeCurve;
  flow_volume_loop: FlowVolumeLoop;
}

export interface AnalyzeResponse {
  session_id: string;
  filename: string;
  regime: RegimeType;
  export_url: string;
  kpi_summary: KpiSummary;
  session_records: SessionRecord[];
  animal_records: AnimalRecord[];
  breath_records: BreathRecord[];
  curves: BreathCurvesRecord[];
  warnings?: string[];
}
