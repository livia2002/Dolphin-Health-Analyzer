"""
core/preprocessing/signal.py

Signal conditioning utilities for cetacean spirometry time-series:
- Embedded header / non-numeric row sanitization
- Automatic time-unit normalization (milliseconds vs. seconds) & sampling rate estimation
- Flow baseline detrending (global median, quiet-zone median, rolling median)
- Per-breath volume zero-referencing and trapezoidal flow integration
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from scipy.integrate import cumulative_trapezoid
from scipy.ndimage import median_filter

TimeUnit = Literal["s", "ms"]
BaselineMethod = Literal["median", "quiet_median", "rolling_median", "none"]
VolumeMode = Literal["zero_start", "integrated", "raw"]


@dataclass(frozen=True)
class TimeAxisInfo:
    """Normalized time vector (seconds) and inferred sampling characteristics."""

    time_s: np.ndarray
    dt_s: float
    fs_hz: float
    source_unit: TimeUnit


@dataclass(frozen=True)
class BaselineResult:
    """Result of flow baseline detrending."""

    flow_corrected: np.ndarray
    baseline_offset: float
    baseline_curve: np.ndarray
    method: BaselineMethod


def clean_timeseries_dataframe(
    df: pd.DataFrame,
    required_numeric_cols: tuple[str, ...] = ("Time", "flow"),
) -> pd.DataFrame:
    """
    Sanitize a raw spirometry DataFrame:
    - Normalizes common column-name variants (e.g. 'Flow' -> 'flow')
    - Drops concatenated embedded header rows or non-numeric timestamps/flows
    - Coerces numeric signal columns ('Time', 'flow', and 'Volume' if present) to float
    """
    out = df.copy()

    # Normalize common column aliases without breaking expected schema
    rename_map: dict[str, str] = {}
    if "flow" not in out.columns and "Flow" in out.columns:
        rename_map["Flow"] = "flow"
    if "Time" not in out.columns and "time" in out.columns:
        rename_map["time"] = "Time"
    if "Volume" not in out.columns and "volume" in out.columns:
        rename_map["volume"] = "Volume"
    if rename_map:
        out = out.rename(columns=rename_map)

    missing = [c for c in required_numeric_cols if c not in out.columns]
    if missing:
        raise ValueError(
            f"Missing required spirometry signal column(s): {', '.join(missing)}"
        )

    mask = pd.Series(True, index=out.index)
    for col in required_numeric_cols:
        coerced = pd.to_numeric(out[col], errors="coerce")
        mask &= coerced.notna() & np.isfinite(coerced)

    out = out.loc[mask].reset_index(drop=True)

    for col in (*required_numeric_cols, "Volume"):
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce").astype(float)

    return out


def normalize_time_axis(
    time_raw: np.ndarray | pd.Series,
    ms_step_threshold: float = 1.0,
) -> TimeAxisInfo:
    """
    Convert raw timestamp array into seconds and estimate median sampling interval.

    Spirometer exports in this study store `Time` either in milliseconds
    (e.g. step = 5.0 ms at 200 Hz) or in seconds (step = 0.005 s at 200 Hz).
    If median(|diff(Time)|) >= `ms_step_threshold`, `Time` is treated as ms.
    """
    arr = np.asarray(time_raw, dtype=float)
    if arr.ndim != 1 or len(arr) < 2:
        raise ValueError("Time series must be 1D with at least 2 samples.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Time series contains non-finite values.")

    raw_diffs = np.abs(np.diff(arr))
    pos_diffs = raw_diffs[raw_diffs > 0]
    if len(pos_diffs) == 0:
        raise ValueError("Time series has zero elapsed time across all samples.")

    dt_raw = float(np.median(pos_diffs))
    if dt_raw >= ms_step_threshold:
        source_unit: TimeUnit = "ms"
        time_s = arr / 1000.0
    else:
        source_unit = "s"
        time_s = arr.copy()

    pos_diffs_s = np.diff(time_s)
    pos_diffs_s = pos_diffs_s[pos_diffs_s > 0]
    if len(pos_diffs_s) == 0:
        # Fallback if timestamps were non-monotonic in isolated samples
        pos_diffs_s = np.abs(np.diff(time_s))
        pos_diffs_s = pos_diffs_s[pos_diffs_s > 0]

    dt_s = float(np.median(pos_diffs_s))
    fs_hz = float(1.0 / dt_s)

    return TimeAxisInfo(
        time_s=time_s,
        dt_s=dt_s,
        fs_hz=fs_hz,
        source_unit=source_unit,
    )


def detrend_flow_baseline(
    flow_raw: np.ndarray | pd.Series,
    dt_s: float | None = None,
    method: BaselineMethod = "median",
    rolling_window_s: float = 10.0,
    quiet_abs_limit: float = 2.0,
) -> BaselineResult:
    """
    Remove zero-flow sensor offset / baseline drift from raw spirometry flow (L/s).

    Methods:
    - "median": Subtracts global median flow (standard for captive trials with apnea).
    - "quiet_median": Subtracts median computed over low-flow samples near initial median,
      preventing bias in short clips with rapid breathing and little apnea.
    - "rolling_median": Subtracts a time-windowed median filter (`rolling_window_s`),
      suited for non-linear thermal/wind drift in field/beached recordings.
    - "none": Leaves flow unmodified.
    """
    arr = np.asarray(flow_raw, dtype=float)
    if len(arr) == 0:
        return BaselineResult(
            flow_corrected=arr.copy(),
            baseline_offset=0.0,
            baseline_curve=np.zeros_like(arr),
            method=method,
        )

    if method == "none":
        curve = np.zeros_like(arr)
        return BaselineResult(
            flow_corrected=arr.copy(),
            baseline_offset=0.0,
            baseline_curve=curve,
            method=method,
        )

    if method == "median":
        offset = float(np.nanmedian(arr))
        curve = np.full_like(arr, offset)
        return BaselineResult(
            flow_corrected=arr - offset,
            baseline_offset=offset,
            baseline_curve=curve,
            method=method,
        )

    if method == "quiet_median":
        rough = float(np.nanmedian(arr))
        quiet_mask = np.abs(arr - rough) <= quiet_abs_limit
        offset = float(np.nanmedian(arr[quiet_mask])) if np.any(quiet_mask) else rough
        curve = np.full_like(arr, offset)
        return BaselineResult(
            flow_corrected=arr - offset,
            baseline_offset=offset,
            baseline_curve=curve,
            method=method,
        )

    if method == "rolling_median":
        if dt_s is None or dt_s <= 0:
            raise ValueError("Positive `dt_s` is required for rolling_median detrending.")
        win_samples = max(3, int(round(rolling_window_s / dt_s)))
        if win_samples % 2 == 0:
            win_samples += 1
        finite_arr = np.where(np.isfinite(arr), arr, np.nanmedian(arr))

        # Pad boundaries with local quiet-zone median rather than raw endpoint sample
        # so recordings truncated mid-breath never pull the rolling baseline toward PEF/PIF.
        half_win = win_samples // 2
        edge_len = min(len(finite_arr), max(3, win_samples))

        def _quiet_edge_val(seg: np.ndarray) -> float:
            med = float(np.median(seg))
            q_mask = np.abs(seg - med) <= quiet_abs_limit
            return float(np.median(seg[q_mask])) if np.any(q_mask) else med

        left_pad = _quiet_edge_val(finite_arr[:edge_len])
        right_pad = _quiet_edge_val(finite_arr[-edge_len:])
        padded = np.pad(
            finite_arr,
            (half_win, half_win),
            mode="constant",
            constant_values=(left_pad, right_pad),
        )
        curve = median_filter(padded, size=win_samples, mode="nearest")[
            half_win : half_win + len(finite_arr)
        ]
        return BaselineResult(
            flow_corrected=arr - curve,
            baseline_offset=float(np.nanmedian(curve)),
            baseline_curve=curve,
            method=method,
        )

    raise ValueError(f"Unsupported baseline detrending method: {method!r}")


def integrate_flow_to_volume(
    time_s: np.ndarray,
    flow_ls: np.ndarray,
    initial: float = 0.0,
) -> np.ndarray:
    """
    Integrate respiratory flow (L/s) over time (s) into volume (L) using
    composite trapezoidal integration, starting at `initial` Liters.
    """
    t = np.asarray(time_s, dtype=float)
    f = np.asarray(flow_ls, dtype=float)
    if len(t) != len(f):
        raise ValueError(
            f"Length mismatch between time_s ({len(t)}) and flow_ls ({len(f)})."
        )
    if len(t) == 0:
        return np.array([], dtype=float)
    if len(t) == 1:
        return np.array([float(initial)], dtype=float)
    return np.asarray(cumulative_trapezoid(f, t, initial=initial), dtype=float)


def compute_breath_volume(
    time_s: np.ndarray,
    flow_ls: np.ndarray,
    raw_volume: np.ndarray | None = None,
    mode: VolumeMode = "zero_start",
) -> np.ndarray:
    """
    Compute per-breath volume trace (L) according to `mode`:
    - "zero_start": Shifts `raw_volume` so `V(t_0) = 0.0 L` (eliminates cumulative
      session drift across breaths while preserving hardware integration). Falls back
      to trapezoidal integration of `flow_ls` if `raw_volume` is unavailable/NaN.
    - "integrated": Integrates baseline-corrected `flow_ls` from `0.0 L` via trapezoid rule.
    - "raw": Returns `raw_volume` unmodified (legacy mode for ablation benchmarks).
    """
    has_valid_raw = (
        raw_volume is not None
        and len(raw_volume) == len(time_s)
        and len(raw_volume) > 0
        and np.all(np.isfinite(raw_volume))
    )

    if mode == "integrated":
        return integrate_flow_to_volume(time_s, flow_ls, initial=0.0)

    if mode == "zero_start":
        if has_valid_raw:
            rv = np.asarray(raw_volume, dtype=float)
            return rv - float(rv[0])
        return integrate_flow_to_volume(time_s, flow_ls, initial=0.0)

    if mode == "raw":
        if has_valid_raw:
            return np.asarray(raw_volume, dtype=float).copy()
        return integrate_flow_to_volume(time_s, flow_ls, initial=0.0)

    raise ValueError(f"Unsupported volume mode: {mode!r}")
