from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from core.preprocessing import (
    clean_timeseries_dataframe,
    compute_breath_volume,
    detrend_flow_baseline,
    integrate_flow_to_volume,
    normalize_time_axis,
)


def test_clean_timeseries_drops_embedded_headers_and_normalizes_aliases():
    raw = pd.DataFrame(
        {
            "time": ["0", "5", "Time", "10", "bad", "15"],
            "Flow": ["0.0", "-10.5", "flow", "8.2", "NaN", "0.0"],
            "volume": ["-2.0", "-2.1", "Volume", "-1.9", "0.0", "-1.9"],
            "Animal": ["Blue"] * 6,
        }
    )
    cleaned = clean_timeseries_dataframe(raw)
    assert list(cleaned["Time"]) == [0.0, 5.0, 10.0, 15.0]
    assert list(cleaned["flow"]) == [0.0, -10.5, 8.2, 0.0]
    assert list(cleaned["Volume"]) == [-2.0, -2.1, -1.9, -1.9]


def test_normalize_time_axis_auto_detects_ms_and_seconds():
    t_ms = np.arange(0, 1000, 5, dtype=float)  # 5 ms step -> 200 Hz
    info_ms = normalize_time_axis(t_ms)
    assert info_ms.source_unit == "ms"
    assert info_ms.dt_s == pytest.approx(0.005)
    assert info_ms.fs_hz == pytest.approx(200.0)
    assert info_ms.time_s[-1] == pytest.approx(0.995)

    t_sec = np.arange(0.0, 1.0, 0.005, dtype=float)  # 0.005 s step -> 200 Hz
    info_sec = normalize_time_axis(t_sec)
    assert info_sec.source_unit == "s"
    assert info_sec.dt_s == pytest.approx(0.005)
    assert info_sec.fs_hz == pytest.approx(200.0)


def test_detrend_flow_baseline_methods():
    t = np.linspace(0, 10, 2001)
    # Constant +0.42 L/s offset during apnea with a brief chuff between 4.0-5.0s
    flow = np.full_like(t, 0.42)
    chuff_mask = (t >= 4.0) & (t <= 4.3)
    insp_mask = (t > 4.3) & (t <= 4.9)
    flow[chuff_mask] -= 40.0
    flow[insp_mask] += 20.0

    res_med = detrend_flow_baseline(flow, method="median")
    assert res_med.baseline_offset == pytest.approx(0.42, abs=1e-6)
    assert np.median(res_med.flow_corrected[t < 3.0]) == pytest.approx(0.0, abs=1e-6)

    # Non-linear slow drift +0.1 * t removed by rolling_median
    drift_flow = 0.15 * t
    res_roll = detrend_flow_baseline(
        drift_flow, dt_s=0.005, method="rolling_median", rolling_window_s=1.0
    )
    assert np.max(np.abs(res_roll.flow_corrected[200:-200])) < 0.08


def test_trapezoidal_integration_and_volume_zero_referencing():
    # Half-sine exhalation of duration Te = 0.4s, peak -50 L/s -> exact integral = -2 * 50 * 0.4 / pi
    t = np.linspace(0.0, 0.4, 4001)
    f = -50.0 * np.sin(np.pi * t / 0.4)
    vol = integrate_flow_to_volume(t, f, initial=0.0)
    expected_final = -2.0 * 50.0 * 0.4 / np.pi
    assert vol[0] == pytest.approx(0.0)
    assert vol[-1] == pytest.approx(expected_final, rel=1e-4)

    # Drifted hardware volume starting at -37.5 L gets zero-referenced at breath onset
    drifted = vol - 37.5
    zeroed = compute_breath_volume(t, f, raw_volume=drifted, mode="zero_start")
    assert zeroed[0] == pytest.approx(0.0)
    assert zeroed[-1] == pytest.approx(expected_final, rel=1e-4)
