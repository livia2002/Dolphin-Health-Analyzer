"""
core — Standalone cetacean pulmonary function (spirometry) analysis package.

Subpackages:
- `core.preprocessing`: Time-axis normalization, flow baseline detrending, volume integration, workbook ingestion.
- `core.detectors`: Sample-rate-independent breath boundary detection (`captive` and `beached` with QC).
- `core.features`: Respiratory phase detection, 20 Fahlman et al. metrics, 88-feature ML engineering.
- `core.models`: Validated, batch-invariant ML diagnostic inference (`DolphinHealthClassifier`).
"""

from core.detectors.beached import (
    BeachedBreathBoundary,
    BeachedDetectorConfig,
    BeachedQualityCode,
    BreathQualityReport,
    assess_breath_quality,
    detect_beached_breath_boundaries,
    detect_beached_breaths_detailed,
    segment_beached_recording,
    segment_beached_workbook,
)
from core.detectors.captive import (
    BreathBoundary,
    CaptiveDetectorConfig,
    detect_breath_boundaries,
    detect_breaths_detailed,
    segment_captive_recording,
    segment_captive_workbook,
)
from core.features.fahlman import (
    BEACHED_FAHLMAN_CONFIG,
    FAHLMAN_METRIC_COLS,
    RESPIRATORY_METRICS,
    FahlmanMetricsConfig,
    build_breath_summary,
    build_fahlman_sheet,
    calculate_fahlman_metrics,
    extract_ml_breath_features,
    identify_phases,
    prepare_breath_data,
)
from core.models.inference import (
    DolphinHealthClassifier,
    ImputationMode,
    MissingFeaturesError,
    ModelLoadError,
    PredictionOutput,
)
from core.preprocessing.beached_ingest import (
    CANONICAL_ANIMAL_ALIASES,
    BeachedIngestionSummary,
    ingest_beached_workbook,
)
from core.preprocessing.signal import (
    BaselineMethod,
    BaselineResult,
    TimeAxisInfo,
    TimeUnit,
    VolumeMode,
    clean_timeseries_dataframe,
    compute_breath_volume,
    detrend_flow_baseline,
    integrate_flow_to_volume,
    normalize_time_axis,
)

__version__ = "2.1.0"

__all__ = [
    "__version__",
    "BEACHED_FAHLMAN_CONFIG",
    "BaselineMethod",
    "BaselineResult",
    "BeachedBreathBoundary",
    "BeachedDetectorConfig",
    "BeachedIngestionSummary",
    "BeachedQualityCode",
    "BreathBoundary",
    "BreathQualityReport",
    "CANONICAL_ANIMAL_ALIASES",
    "CaptiveDetectorConfig",
    "DolphinHealthClassifier",
    "FAHLMAN_METRIC_COLS",
    "FahlmanMetricsConfig",
    "ImputationMode",
    "MissingFeaturesError",
    "ModelLoadError",
    "PredictionOutput",
    "RESPIRATORY_METRICS",
    "TimeAxisInfo",
    "TimeUnit",
    "VolumeMode",
    "assess_breath_quality",
    "build_breath_summary",
    "build_fahlman_sheet",
    "calculate_fahlman_metrics",
    "clean_timeseries_dataframe",
    "compute_breath_volume",
    "detect_beached_breath_boundaries",
    "detect_beached_breaths_detailed",
    "detect_breath_boundaries",
    "detect_breaths_detailed",
    "detrend_flow_baseline",
    "extract_ml_breath_features",
    "identify_phases",
    "ingest_beached_workbook",
    "integrate_flow_to_volume",
    "normalize_time_axis",
    "prepare_breath_data",
    "segment_beached_recording",
    "segment_beached_workbook",
    "segment_captive_recording",
    "segment_captive_workbook",
]
