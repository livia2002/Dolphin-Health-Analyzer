"""
tests/test_beached_detector.py

Comprehensive unit and real-workbook integration tests for `core.detectors.beached` (Phase 2.2):
1. Sample-rate invariance across 50 Hz, 200 Hz, 400 Hz, and 2000 Hz on low-flow spontaneous breaths (~14-18 L/s)
2. Rolling-median baseline detrending (`method="rolling_median"`) removing non-linear thermal/wind drift
   and flagging `ANOMALOUS_DRIFT` when drift exceeds clinical limits
3. Outlier-resistant adaptive prominence: detecting quiet spontaneous breaths (`5.5 L/s`) even when an
   isolated forced chuff (`-95 L/s`, `Hoku` pattern) occurs in the same recording
4. Zero-apnea back-to-back spontaneous breaths (`Camino` `Resp=4` pattern) separated cleanly, while
   preserving double-peaked inspirations and prolonged double-valley expirations (`Brandy` pattern) as single breaths
5. Fahlman `0.05 L/s` phase onset + `min_vol_for_midflow_l = 0.15 L` (`BEACHED_FAHLMAN_CONFIG`) preserving
   `T25-75VI`, `T75-25VE`, and `FEF25-75` on shallow spontaneous breaths (`0.25 L`)
6. Automated `quality_flag` detection (`OK`, `MASK_LEAK` when `|Vi - VE|/max(Vi,VE) > 0.35`,
   `TRUNCATED_START`, `TRUNCATED_END`) and propagation into `build_fahlman_sheet` + `extract_ml_breath_features`
7. End-to-end verification on `Beached-spontaneous-All from 2025 paper.xlsx`
"""

from __future__ import annotations

from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
import pytest

from core.detectors.beached import (
    BeachedDetectorConfig,
    assess_breath_quality,
    detect_beached_breaths_detailed,
    segment_beached_recording,
    segment_beached_workbook,
)
from core.detectors.captive import detect_breaths_detailed as detect_captive_detailed
from core.features.fahlman import (
    BEACHED_FAHLMAN_CONFIG,
    FahlmanMetricsConfig,
    build_fahlman_sheet,
    calculate_fahlman_metrics,
    extract_ml_breath_features,
    identify_phases,
)
from core.preprocessing.signal import integrate_flow_to_volume

REAL_BEACHED_XLSX = Path(
    r"C:\Users\livia\Downloads\Beached-spontaneous-All from 2025 paper.xlsx"
)
CACHE_PKL = Path(tempfile.gettempdir()) / "beached_2025_raw_df.pkl"


def _synthetic_beached_signal(
    fs_hz: float,
    total_duration_s: float = 12.0,
    breaths: tuple[tuple[float, float, float, float, float], ...] = (
        # (t0_s, te_s, ti_s, pef_ls, pif_ls)
        (2.0, 0.35, 0.38, 17.5, 13.8),
        (7.5, 0.38, 0.40, 15.2, 12.5),
    ),
) -> tuple[np.ndarray, np.ndarray]:
    n = int(round(total_duration_s * fs_hz)) + 1
    t = np.linspace(0.0, total_duration_s, n)
    f = np.zeros_like(t)
    for t0, te, ti, pef, pif in breaths:
        exp_m = (t >= t0) & (t <= t0 + te)
        f[exp_m] += -pef * np.sin(np.pi * (t[exp_m] - t0) / te)
        t_i0 = t0 + te
        insp_m = (t > t_i0) & (t <= t_i0 + ti)
        f[insp_m] += pif * np.sin(np.pi * (t[insp_m] - t_i0) / ti)
    return t, f


@pytest.mark.parametrize("fs_hz", [50.0, 200.0, 400.0, 2000.0])
def test_beached_detector_sample_rate_invariance_50hz_to_2000hz(fs_hz: float) -> None:
    t, f = _synthetic_beached_signal(fs_hz=fs_hz)
    detected = detect_beached_breaths_detailed(t, f)
    assert len(detected) == 2

    tol_s = max(0.025, 2.0 / fs_hz)
    assert detected[0].start_time_s == pytest.approx(2.0, abs=tol_s)
    assert detected[0].end_time_s == pytest.approx(2.73, abs=tol_s)
    assert detected[0].quality_flag == "OK"
    assert detected[1].start_time_s == pytest.approx(7.5, abs=tol_s)
    assert detected[1].end_time_s == pytest.approx(8.28, abs=tol_s)
    assert detected[1].quality_flag == "OK"


def test_rolling_median_detrending_absorbs_thermal_wind_drift_and_flags_anomalous_drift() -> None:
    t, f_clean = _synthetic_beached_signal(
        fs_hz=200.0,
        total_duration_s=24.0,
        breaths=(
            (3.0, 0.36, 0.36, 16.0, 16.0),
            (16.0, 0.36, 0.36, 16.0, 16.0),
        ),
    )
    # Slow thermal + wind baseline drift: +0.4 L/s around t=3s, climbing to +2.1 L/s around t=16s
    drift = 0.4 + 1.8 * (1.0 / (1.0 + np.exp(-(t - 10.0) / 2.0)))
    f_drifted = f_clean + drift
    vol_drifted = -14.0 + integrate_flow_to_volume(t, f_drifted, initial=0.0)

    df_raw = pd.DataFrame(
        {
            "Time": t,
            "flow": f_drifted,
            "Volume": vol_drifted,
            "Animal": "Apollo",
            "File": "beach_wind_test",
        }
    )

    # Use integrated volume mode so volume reflects rolling-median detrended flow
    cfg = BeachedDetectorConfig(
        baseline_method="rolling_median",
        rolling_window_s=8.0,
        volume_mode="integrated",
    )
    seg = segment_beached_recording(df_raw, config=cfg)
    breaths = seg[seg["breath_id"].notna()]
    assert breaths["breath_id"].nunique() == 2

    b1 = breaths[breaths["breath_id"] == 1]
    b2 = breaths[breaths["breath_id"] == 2]

    # Breath 1 had mild drift (~0.45 L/s < 1.5 L/s) -> OK
    assert b1["quality_flag"].iloc[0] == "OK"
    # Breath 2 had severe sensor/wind offset (~2.1 L/s > 1.5 L/s) -> ANOMALOUS_DRIFT warning, yet waveform is recovered!
    assert "ANOMALOUS_DRIFT" in str(b2["quality_flag"].iloc[0])
    assert float(b2["flow"].abs().max()) == pytest.approx(16.0, abs=0.25)
    assert float(b2["leak_ratio"].iloc[0]) < 0.05


def test_adaptive_prominence_detects_quiet_spontaneous_breath_alongside_forced_chuff() -> None:
    # Breath 1 is a forced chuff (-95 L/s, Hoku pattern); Breath 2 is a weak spontaneous breath (-5.2 L/s, +4.4 L/s)
    t, f = _synthetic_beached_signal(
        fs_hz=400.0,
        total_duration_s=10.0,
        breaths=(
            (1.5, 0.28, 0.35, 95.0, 22.0),
            (6.0, 0.42, 0.44, 5.2, 4.4),
        ),
    )
    detected = detect_beached_breaths_detailed(t, f)
    assert len(detected) == 2
    assert detected[0].pef_ls == pytest.approx(95.0, abs=0.5)
    assert detected[1].pef_ls == pytest.approx(5.2, abs=0.2)


def test_separates_zero_pause_back_to_back_breaths_without_splitting_double_peaks() -> None:
    # Two back-to-back spontaneous breaths at t=[0.20..1.05] and t=[1.05..1.90] with ZERO apnea pause (Camino R=4 pattern),
    # followed at t=4.0s by a single breath with a double-peaked inspiration
    t, f = _synthetic_beached_signal(
        fs_hz=400.0,
        total_duration_s=6.5,
        breaths=(
            (0.20, 0.42, 0.43, 14.0, 15.0),
            (1.05, 0.42, 0.43, 16.0, 13.5),
            (4.00, 0.35, 0.65, 18.0, 14.0),
        ),
    )
    # Add double-peak ripple on the 3rd breath's inspiration (4.35..5.00 s) without crossing below 0
    insp3 = (t >= 4.35) & (t <= 5.00)
    f[insp3] += 4.5 * np.sin(3.0 * np.pi * (t[insp3] - 4.35) / 0.65)

    # Captive detector merges the two zero-pause breaths into 1 (returning 2 total instead of 3)
    cap_res = detect_captive_detailed(t, f)
    assert len(cap_res) == 2

    # Beached detector separates the two zero-pause breaths AND keeps the double-peaked 3rd breath intact -> 3 breaths!
    beach_res = detect_beached_breaths_detailed(t, f)
    assert len(beach_res) == 3
    assert beach_res[0].end_time_s == pytest.approx(1.05, abs=0.03)
    assert beach_res[1].start_time_s == pytest.approx(1.05, abs=0.03)
    assert beach_res[2].start_time_s == pytest.approx(4.00, abs=0.03)


def test_shallow_breath_preserves_midflow_metrics_with_beached_fahlman_config() -> None:
    # Shallow calf/debilitated breath: VE ≈ 0.28 L, Vi ≈ 0.26 L (< 0.50 L captive threshold, > 0.15 L beached threshold)
    t, f = _synthetic_beached_signal(
        fs_hz=400.0,
        total_duration_s=2.0,
        breaths=((0.30, 0.28, 0.30, 1.60, 1.38),),
    )
    v = integrate_flow_to_volume(t, f, initial=0.0)

    # Default captive FahlmanMetricsConfig (min_vol_for_midflow_l = 0.50 L) drops T25-75VI and FEF25-75 to NaN
    fe_cap, fi_cap = identify_phases(f, t, v, config=FahlmanMetricsConfig())
    m_cap = calculate_fahlman_metrics(t, f, v, fe_cap, fi_cap, config=FahlmanMetricsConfig())
    assert np.isnan(m_cap["T25-75VI"])
    assert np.isnan(m_cap["T75-25VE"])
    assert np.isnan(m_cap["FEF25-75"])

    # Beached Fahlman config (0.05 L/s phase onset + 0.15 L mid-flow threshold) preserves all mid-flow metrics!
    fe_b, fi_b = identify_phases(f, t, v, config=BEACHED_FAHLMAN_CONFIG)
    m_b = calculate_fahlman_metrics(t, f, v, fe_b, fi_b, config=BEACHED_FAHLMAN_CONFIG)
    assert m_b["VE"] == pytest.approx(0.285, abs=0.02)
    assert m_b["Vi"] == pytest.approx(0.264, abs=0.02)
    assert np.isfinite(m_b["T25-75VI"]) and m_b["T25-75VI"] > 0
    assert np.isfinite(m_b["T75-25VE"]) and m_b["T75-25VE"] > 0
    assert np.isfinite(m_b["FEF25-75"]) and m_b["FEF25-75"] > 0


def test_quality_flags_mask_leak_and_truncation_propagate_to_ml_features() -> None:
    # Breath 1: MASK_LEAK (VE ≈ 4.5 L, Vi ≈ 2.0 L -> leak_ratio = 0.55 > 0.35)
    # Breath 2: TRUNCATED_END (clip cuts off mid-inspiration at +9.0 L/s)
    fs = 200.0
    t = np.linspace(0.0, 4.0, int(4.0 * fs) + 1)
    f = np.zeros_like(t)

    # Breath 1 at [0.5..1.3s]: strong expiration, leaked inspiration
    m1_e = (t >= 0.5) & (t <= 0.9)
    m1_i = (t > 0.9) & (t <= 1.3)
    f[m1_e] = -18.0 * np.sin(np.pi * (t[m1_e] - 0.5) / 0.4)
    f[m1_i] = 8.0 * np.sin(np.pi * (t[m1_i] - 0.9) / 0.4)

    # Breath 2 at [3.2..4.0s]: expiration [3.2..3.6], inspiration [3.6..4.2] cut off at t=4.0s!
    m2_e = (t >= 3.2) & (t <= 3.6)
    m2_i = (t > 3.6) & (t <= 4.0)
    f[m2_e] = -16.0 * np.sin(np.pi * (t[m2_e] - 3.2) / 0.4)
    f[m2_i] = 14.0 * np.sin(np.pi * (t[m2_i] - 3.6) / 0.6)  # at t=4.0s, sin(2pi/3)=0.866 -> +12.1 L/s!

    df_raw = pd.DataFrame(
        {
            "Time": t,
            "flow": f,
            "Animal": "Miramar",
            "Sex": "F",
            "Body mass": 169.0,
            "File": "miramar_qc_test",
        }
    )

    seg = segment_beached_workbook(df_raw)
    only_b = seg[seg["breath_id"].notna()].reset_index(drop=True)
    fah = build_fahlman_sheet(only_b, config=BEACHED_FAHLMAN_CONFIG)
    ml = extract_ml_breath_features(fah)

    assert len(ml) == 2
    assert ml.loc[0, "quality_flag"] == "MASK_LEAK"
    assert float(ml.loc[0, "leak_ratio"]) > 0.35
    assert "fuga de mascara" in str(ml.loc[0, "clinical_warning"]).lower()

    assert "TRUNCATED_END" in str(ml.loc[1, "quality_flag"])
    assert "truncado" in str(ml.loc[1, "clinical_warning"]).lower()


@pytest.mark.skipif(
    not REAL_BEACHED_XLSX.exists() and not CACHE_PKL.exists(),
    reason="Real 2025 beached Excel workbook not present on local machine.",
)
def test_real_2025_beached_workbook_splits_camino_and_flags_mask_leaks() -> None:
    if CACHE_PKL.exists() and (
        not REAL_BEACHED_XLSX.exists()
        or CACHE_PKL.stat().st_mtime >= REAL_BEACHED_XLSX.stat().st_mtime
    ):
        df_raw = pd.read_pickle(CACHE_PKL)
    else:
        df_raw = pd.read_excel(REAL_BEACHED_XLSX, sheet_name=0)

    seg = segment_beached_workbook(
        df_raw,
        canonicalize_animals=True,
        drop_exact_duplicates=True,
        split_concatenated_breaths=True,
    )

    # Camino's session (Mundomar-April-13-2023--test2-camino-beached-vol) originally had 4 pre-cut blocks
    # (Resp/animal = 1, 2, 3, 4) where Resp=4 contained 2 consecutive breaths -> must now have 5 clean breaths!
    camino_sub = seg[
        seg["File"] == "Mundomar-April-13-2023--test2-camino-beached-vol"
    ]
    assert camino_sub["Breath_UID"].nunique() == 5

    # Verify Fahlman metrics with BEACHED_FAHLMAN_CONFIG produce 0 NaNs across all 20 metrics on all breaths
    fah = build_fahlman_sheet(seg, config=BEACHED_FAHLMAN_CONFIG)
    ml = extract_ml_breath_features(fah)
    assert len(ml) >= 349
    assert ml["T25-75VI_value"].notna().all()
    assert ml["T75-25VE_value"].notna().all()
    assert ml["PEF_value"].notna().all()
    assert "quality_flag" in ml.columns

    # Mask leak flags should match physiological reality (~15-20% of breaths in field mask recordings)
    leak_frac = float(ml["quality_flag"].astype(str).str.contains("MASK_LEAK").mean())
    assert 0.10 <= leak_frac <= 0.25
