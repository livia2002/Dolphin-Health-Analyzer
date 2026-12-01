"""
backend/schemas.py

Pydantic v2 request/response contracts for the Dolphin Health Analyzer REST API.
"""

from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, ConfigDict, Field

RegimeType = Literal["captive", "beached"]
HealthLabel = Literal["Healthy", "Sick"]
DecimationMethod = Literal["none", "lttb_minmax_peak_preserving"]


class ModelValidationMetrics(BaseModel):
    """Validation and calibration metrics extracted from a serialized `.pkl` artifact."""

    accuracy_breath_level: float | None = Field(
        default=None,
        description="Breath-level classification accuracy on held-out validation.",
    )
    accuracy_animal_level: float | None = Field(
        default=None,
        description="Animal-level aggregated classification accuracy.",
    )
    balanced_accuracy: float | None = None
    sensitivity_sick: float | None = None
    specificity_healthy: float | None = None
    roc_auc: float | None = None
    tss: float | None = None
    brier_score: float | None = None
    optimal_threshold: float = Field(
        description="Primary probability cutoff for Sick classification."
    )
    fallback_threshold: float | None = Field(
        default=None,
        description="Fallback cutoff when body mass is unavailable (beached regime).",
    )
    fahlman_2025_threshold: float | None = Field(
        default=None,
        description="Published Fahlman et al. (2025) logistic cutoff (0.480).",
    )
    default_threshold: float = 0.5
    n_training_animals: int | None = None
    n_test_animals: int | None = None
    n_training_breaths: int | None = None
    n_estimators: int | None = None
    analysis_type: str | None = None
    cv_summary: dict[str, Any] = Field(default_factory=dict)


class SingleModelStatus(BaseModel):
    """Load verification and metadata for a single spirometry regime model."""

    regime: RegimeType
    loaded: bool
    model_path: str
    model_variant: str
    submodels: list[str] = Field(default_factory=list)
    n_features: int = 0
    n_selected_features: int = 0
    created_at_utc: str | None = None
    validation_metrics: ModelValidationMetrics | None = None
    error: str | None = None


class RegimeModelsMap(BaseModel):
    """Status map covering both clinical spirometry regimes."""

    captive: SingleModelStatus
    beached: SingleModelStatus


class ModelsStatusResponse(BaseModel):
    """Response payload for `GET /api/models/status`."""

    status: Literal["ok", "degraded"]
    all_loaded: bool
    models: RegimeModelsMap


class KpiSummary(BaseModel):
    """Global clinical KPI summary across sessions, animals, and breaths."""

    regime: RegimeType
    total_sessions: int
    healthy_sessions: int
    sick_sessions: int
    total_animals: int
    healthy_animals: int
    sick_animals: int
    mixed_sessions_animals: int = Field(
        description="Number of animals with conflicting session-level diagnoses."
    )
    total_breaths: int
    healthy_breaths: int
    sick_breaths: int
    qc_ok_breaths: int
    qc_flagged_breaths: int
    mask_leak_breaths: int
    mean_probability_healthy: float | None = None
    mean_probability_sick: float | None = None
    mean_fahlman_2025_prob_sick: float | None = None
    sampling_rates_hz: list[float] = Field(default_factory=list)
    submodels_used: list[str] = Field(default_factory=list)


class SessionRecord(BaseModel):
    """Per-session (`Espirometria_ID`) aggregated diagnosis record."""

    Espirometria_ID: int
    File: str
    Animal: str
    Model_Used: str
    submodel: str
    Optimal_Threshold: float
    Total_Breaths: int
    Healthy_Breaths: int
    Sick_Breaths: int
    Predicted_Health: HealthLabel
    Tie_Broken: bool
    Breath_Agreement: float
    Mean_Probability_Healthy: float
    Mean_Probability_Sick: float
    Mean_Fahlman_2025_Prob_Sick: float | None = None
    Fahlman_2025_Pred: str | None = None
    OK_QC_Breaths: int
    Flagged_QC_Breaths: int


class AnimalRecord(BaseModel):
    """Per-dolphin aggregated diagnosis record including `Mixed_Sessions` alert."""

    Animal: str
    Sex: str
    Body_mass: float | None = None
    Model_Used: str
    submodel: str
    Optimal_Threshold: float
    N_Files: int
    Total_Breaths: int
    Healthy_Breaths: int
    Sick_Breaths: int
    Predicted_Health: HealthLabel
    Tie_Broken: bool
    Mixed_Sessions: bool
    Breath_Agreement: float
    Mean_Probability_Healthy: float
    Mean_Probability_Sick: float
    Mean_Class_Confidence: float
    Mean_Fahlman_2025_Prob_Sick: float | None = None
    Fahlman_2025_Pred: str | None = None
    OK_QC_Breaths: int
    Flagged_QC_Breaths: int


class BreathRecord(BaseModel):
    """Per-breath classification, QC diagnostics, Fahlman 2025 index, and key spirometry metrics."""

    model_config = ConfigDict(populate_by_name=True)

    Espirometria_ID: int
    File: str
    Respiracion_ID: int
    Breath_UID: str
    Animal: str
    Sex: str
    Body_mass: float | None = None
    Model_Used: str
    submodel: str
    Optimal_Threshold: float
    Predicted_Health: HealthLabel
    Probability_Healthy: float
    Probability_Sick: float
    Confidence: float
    Fahlman_2025_Prob_Sick: float | None = None
    Fahlman_2025_Pred: str | None = None
    quality_flag: str = "OK"
    leak_ratio: float | None = None
    clinical_warning: str = ""
    PEF: float | None = None
    PIF: float | None = None
    VE: float | None = None
    Vi: float | None = None
    T75_25VE: float | None = Field(
        default=None, alias="T75-25VE", serialization_alias="T75-25VE"
    )
    Rdec_ef: float | None = Field(
        default=None, alias="Rdec-ef", serialization_alias="Rdec-ef"
    )
    Vpif: float | None = None
    Tb: float | None = None
    Te: float | None = None
    Ti: float | None = None
    Herzios: float | None = None


class FlowTimeCurve(BaseModel):
    """Synchronized Flow vs. Time series (`L/s` vs. `s`, max 400 points)."""

    t_s: list[float]
    flow_ls: list[float]


class VolumeTimeCurve(BaseModel):
    """Synchronized Volume vs. Time series (`L` vs. `s`, max 400 points)."""

    t_s: list[float]
    volume_l: list[float]


class FlowVolumeLoop(BaseModel):
    """Synchronized Flow-Volume loop (`L` on X-axis vs. `L/s` on Y-axis, max 400 points)."""

    volume_l: list[float]
    flow_ls: list[float]


class BreathLandmarks(BaseModel):
    """Exact physiological landmarks preserved from the full-resolution breath waveform."""

    abs_start_time_s: float
    abs_end_time_s: float
    duration_s: float
    phase_switch_time_s: float | None = None
    phase_switch_flow_ls: float | None = None
    phase_switch_volume_l: float | None = None
    pef_time_s: float
    pef_flow_ls: float
    pef_volume_l: float
    pif_time_s: float
    pif_flow_ls: float
    pif_volume_l: float


class BreathCurvesRecord(BaseModel):
    """Peak-preserving decimated curves (max 400 points) for a single respiratory cycle."""

    Breath_UID: str
    Espirometria_ID: int
    Respiracion_ID: int
    Animal: str
    File: str
    Predicted_Health: HealthLabel | None = None
    quality_flag: str = "OK"
    sampling_rate_hz: float | None = None
    raw_n_points: int
    n_points: int = Field(le=400, ge=0)
    decimation_method: DecimationMethod
    landmarks: BreathLandmarks
    flow_time: FlowTimeCurve
    volume_time: VolumeTimeCurve
    flow_volume_loop: FlowVolumeLoop


class AnalyzeResponse(BaseModel):
    """Structured clinical payload returned by `POST /api/analyze`."""

    session_id: str
    filename: str
    regime: RegimeType
    export_url: str
    kpi_summary: KpiSummary
    session_records: list[SessionRecord]
    animal_records: list[AnimalRecord]
    breath_records: list[BreathRecord]
    curves: list[BreathCurvesRecord]
    warnings: list[str] = Field(default_factory=list)
