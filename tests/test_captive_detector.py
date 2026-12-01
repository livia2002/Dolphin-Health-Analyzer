from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from core.detectors.captive import (
    CaptiveDetectorConfig,
    detect_breaths_detailed,
    segment_captive_recording,
)


def _synthetic_cetacean_breath_signal(
    fs_hz: float,
    total_duration_s: float = 6.0,
    breath_starts_s: tuple[float, ...] = (1.0, 3.5),
    te_s: float = 0.30,
    pause_s: float = 0.0,
    ti_s: float = 0.55,
    pef_ls: float = 60.0,
    pif_ls: float = 24.0,
    baseline_offset_ls: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a physiologically realistic synthetic cetacean spirometry waveform."""
    n = int(round(total_duration_s * fs_hz)) + 1
    t = np.linspace(0.0, total_duration_s, n)
    f = np.full_like(t, baseline_offset_ls)

    for t0 in breath_starts_s:
        # Expiratory chuff (negative half-sine)
        exp_mask = (t >= t0) & (t <= t0 + te_s)
        f[exp_mask] += -pef_ls * np.sin(np.pi * (t[exp_mask] - t0) / te_s)

        # Inspiratory phase after optional expiratory pause (positive half-sine)
        t_insp0 = t0 + te_s + pause_s
        insp_mask = (t >= t_insp0) & (t <= t_insp0 + ti_s)
        f[insp_mask] += pif_ls * np.sin(np.pi * (t[insp_mask] - t_insp0) / ti_s)

    return t, f


@pytest.mark.parametrize("fs_hz", [50.0, 100.0, 200.0, 500.0])
def test_sample_rate_invariance_across_50hz_to_500hz(fs_hz: float):
    """
    Physical breath start/end timestamps must remain consistent across 50–500 Hz
    sampling rates (within 1–2 discrete sample steps).
    """
    t, f = _synthetic_cetacean_breath_signal(
        fs_hz=fs_hz,
        breath_starts_s=(1.0, 3.5),
        te_s=0.30,
        ti_s=0.55,
    )
    breaths = detect_breaths_detailed(t, f)
    assert len(breaths) == 2

    tol_s = max(0.025, 2.0 / fs_hz)
    assert breaths[0].start_time_s == pytest.approx(1.0, abs=tol_s)
    assert breaths[0].end_time_s == pytest.approx(1.85, abs=tol_s)
    assert breaths[1].start_time_s == pytest.approx(3.5, abs=tol_s)
    assert breaths[1].end_time_s == pytest.approx(4.35, abs=tol_s)


def test_symmetric_boundaries_do_not_include_pre_breath_apnea_tail():
    t, f = _synthetic_cetacean_breath_signal(
        fs_hz=200.0,
        breath_starts_s=(1.0,),
        te_s=0.30,
        ti_s=0.50,
    )
    sym = detect_breaths_detailed(
        t, f, config=CaptiveDetectorConfig(symmetric_boundaries=True)
    )[0]
    asym = detect_breaths_detailed(
        t, f, config=CaptiveDetectorConfig(symmetric_boundaries=False)
    )[0]

    # Symmetric left & right offsets from [1.00s, 1.80s] (~10 ms half-smoothing width)
    assert sym.start_time_s == pytest.approx(1.0, abs=0.015)
    assert sym.end_time_s == pytest.approx(1.80, abs=0.015)
    assert (1.0 - sym.start_time_s) == pytest.approx(sym.end_time_s - 1.80, abs=0.006)

    # Legacy asymmetric boundary starts exactly 19 samples (0.095s) earlier in quiet zone
    assert sym.start_time_s - asym.start_time_s == pytest.approx(0.095, abs=1e-6)
    assert sym.end_time_s == pytest.approx(asym.end_time_s, abs=1e-6)


def test_breath_with_expiratory_pause_and_double_inspiratory_peak_is_preserved():
    # Mimics Zoomarine's Xinana recording (expiratory pause) + oscillatory inspiration
    t, f = _synthetic_cetacean_breath_signal(
        fs_hz=200.0,
        total_duration_s=5.0,
        breath_starts_s=(1.0,),
        te_s=0.32,
        pause_s=0.45,
        ti_s=0.70,
    )
    # Add secondary inspiratory ripple so inspiration has two local peaks
    ripple_mask = (t >= 1.77) & (t <= 2.47)
    f[ripple_mask] += 4.0 * np.sin(3.0 * np.pi * (t[ripple_mask] - 1.77) / 0.70)

    breaths = detect_breaths_detailed(t, f)
    assert len(breaths) == 1
    assert breaths[0].duration_s == pytest.approx(0.32 + 0.45 + 0.70, abs=0.03)


def test_segment_captive_recording_removes_cumulative_volume_drift():
    t, f = _synthetic_cetacean_breath_signal(
        fs_hz=200.0,
        breath_starts_s=(1.0, 3.5),
        baseline_offset_ls=0.05,
    )
    # Simulate hardware volume starting at -32.0 L and drifting downward
    drifted_vol = -32.0 + np.cumsum(f - 0.15) * 0.005
    df_in = pd.DataFrame(
        {
            "Time": t * 1000.0,  # in milliseconds
            "flow": f,
            "Volume": drifted_vol,
            "Animal": "Ulysses",
            "File": "sim_ulysses_ch1-2",
        }
    )

    seg = segment_captive_recording(df_in)
    detected = seg[seg["breath_id"].notna()]
    assert detected["breath_id"].nunique() == 2

    for _, grp in detected.groupby("breath_id"):
        assert grp["time2"].iloc[0] == pytest.approx(0.0)
        # Every breath starts zero-referenced at 0.0 L instead of -32 L
        assert grp["Volume"].iloc[0] == pytest.approx(0.0, abs=1e-9)
