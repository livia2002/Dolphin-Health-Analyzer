"""Breath boundary detectors by population/environment profile (`captive` vs. `beached`)."""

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

__all__ = [
    "BeachedBreathBoundary",
    "BeachedDetectorConfig",
    "BeachedQualityCode",
    "BreathBoundary",
    "BreathQualityReport",
    "CaptiveDetectorConfig",
    "assess_breath_quality",
    "detect_beached_breath_boundaries",
    "detect_beached_breaths_detailed",
    "detect_breath_boundaries",
    "detect_breaths_detailed",
    "segment_beached_recording",
    "segment_beached_workbook",
    "segment_captive_recording",
    "segment_captive_workbook",
]
