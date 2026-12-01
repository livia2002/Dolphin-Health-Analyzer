"""Signal preprocessing and workbook ingestion utilities for cetacean spirometry."""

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

__all__ = [
    "CANONICAL_ANIMAL_ALIASES",
    "BaselineMethod",
    "BaselineResult",
    "BeachedIngestionSummary",
    "TimeAxisInfo",
    "TimeUnit",
    "VolumeMode",
    "clean_timeseries_dataframe",
    "compute_breath_volume",
    "detrend_flow_baseline",
    "ingest_beached_workbook",
    "integrate_flow_to_volume",
    "normalize_time_axis",
]
