"""
core/detectors/captive.py

Sample-rate-independent breath boundary detector for captive cetacean spirometry
(water-pool / poolside chuff recordings following Fahlman et al.).

Key improvements over legacy `detect_breaths.py`:
1. Physical time constants in seconds (`hold_time_s`, `smooth_window_s`,
   `min_peak_distance_s`) instead of hardcoded 200 Hz sample counts (`HOLD_SAMPLES=20`,
   `SMOOTH_WIN=5`), ensuring invariant behavior across 50 Hz – 1000 Hz spirometers.
2. Symmetric quiet-zone boundary placement:
   - `start_idx` = last quiet sample immediately preceding expiratory descent
   - `end_idx`   = first quiet sample immediately following inspiratory return to baseline
3. Trapezoidal volume integration (`cumulative_trapezoid`) for breath volume validation.
4. Propagates baseline-corrected `flow` and per-breath zero-referenced `Volume`
   into segmented breath segments, eliminating cumulative multi-breath sensor drift.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d
from scipy.signal import find_peaks

from core.preprocessing.signal import (
    BaselineMethod,
    VolumeMode,
    clean_timeseries_dataframe,
    compute_breath_volume,
    detrend_flow_baseline,
    integrate_flow_to_volume,
    normalize_time_axis,
)


@dataclass(frozen=True)
class CaptiveDetectorConfig:
    """Configuration for captive cetacean breath segmentation (SI / physiological units)."""

    quiet_flow_threshold_ls: float = 0.30
    hold_time_s: float = 0.10
    smooth_window_s: float = 0.025
    min_peak_distance_s: float = 0.20
    min_breath_volume_l: float = 0.20
    peak_rel_height: float = 0.05
    baseline_method: BaselineMethod = "median"
    apply_baseline_to_output_flow: bool = True
    volume_mode: VolumeMode = "zero_start"
    symmetric_boundaries: bool = True


@dataclass(frozen=True)
class BreathBoundary:
    """Detailed boundary and peak metadata for a single detected breath."""

    start_idx: int
    end_idx: int
    exp_valley_idx: int
    insp_peak_idx: int
    start_time_s: float
    end_time_s: float
    duration_s: float
    max_volume_excursion_l: float


def detect_breaths_detailed(
    time_s: np.ndarray,
    flow_ls: np.ndarray,
    config: CaptiveDetectorConfig | None = None,
) -> list[BreathBoundary]:
    """
    Detect individual cetacean breaths (expiration -> inspiration) in a 1D
    baseline-corrected flow signal and return rich `BreathBoundary` metadata.
    """
    cfg = config or CaptiveDetectorConfig()
    t = np.asarray(time_s, dtype=float)
    f = np.asarray(flow_ls, dtype=float)

    if len(t) != len(f):
        raise ValueError(
            f"Length mismatch between time_s ({len(t)}) and flow_ls ({len(f)})."
        )
    if len(t) < 4:
        return []

    diffs = np.diff(t)
    pos_diffs = diffs[diffs > 0]
    if len(pos_diffs) == 0:
        return []
    dt_s = float(np.median(pos_diffs))

    # Sample-rate-independent discrete window sizes
    hold_samples = max(1, int(round(cfg.hold_time_s / dt_s)))
    smooth_samples = max(1, int(round(cfg.smooth_window_s / dt_s)))
    min_dist_samples = max(1, int(np.ceil(cfg.min_peak_distance_s / dt_s)))

    # Smooth flow strictly for peak & quiet-zone boundary detection
    flow_sm = uniform_filter1d(f, size=smooth_samples, mode="nearest")

    # 1. Inspiratory peaks (flow > 0)
    pos_vals = flow_sm[flow_sm > 0]
    if len(pos_vals) == 0:
        return []
    min_insp_height = max(
        cfg.quiet_flow_threshold_ls, cfg.peak_rel_height * float(np.max(pos_vals))
    )
    insp_locs, _ = find_peaks(
        flow_sm, height=min_insp_height, distance=min_dist_samples
    )

    # 2. Expiratory valleys (flow < 0)
    neg_vals = flow_sm[flow_sm < 0]
    if len(neg_vals) == 0:
        return []
    min_exp_height = max(
        cfg.quiet_flow_threshold_ls,
        cfg.peak_rel_height * float(np.abs(np.min(neg_vals))),
    )
    exp_locs, _ = find_peaks(
        -flow_sm, height=min_exp_height, distance=min_dist_samples
    )

    if len(insp_locs) == 0 or len(exp_locs) == 0:
        return []

    n_samples = len(flow_sm)
    raw_candidates: list[tuple[int, int, int, int]] = []

    for ip in insp_locs:
        # Nearest expiratory valley preceding this inspiratory peak
        before = exp_locs[exp_locs < ip]
        if len(before) == 0:
            continue
        ep = int(before[-1])
        ip_int = int(ip)

        # Walk left from expiratory valley to locate preceding quiet zone
        left = 0
        consec = 0
        found_left = False
        for i in range(ep, -1, -1):
            if abs(flow_sm[i]) < cfg.quiet_flow_threshold_ls:
                consec += 1
                if consec >= hold_samples:
                    left = (
                        i + (hold_samples - 1) if cfg.symmetric_boundaries else i
                    )
                    found_left = True
                    break
            else:
                consec = 0

        # If clip starts inside a short quiet segment (< hold_samples), trim leading quiet samples
        if not found_left and cfg.symmetric_boundaries and consec > 0:
            left = consec - 1

        # Walk right from inspiratory peak to locate following quiet zone
        right = n_samples - 1
        consec = 0
        found_right = False
        for i in range(ip_int, n_samples):
            if abs(flow_sm[i]) < cfg.quiet_flow_threshold_ls:
                consec += 1
                if consec >= hold_samples:
                    right = i - (hold_samples - 1)
                    found_right = True
                    break
            else:
                consec = 0

        # If clip ends inside a short quiet segment (< hold_samples), trim trailing quiet samples
        if not found_right and cfg.symmetric_boundaries and consec > 0:
            right = (n_samples - 1) - (consec - 1)

        if right > left:
            raw_candidates.append((left, right, ep, ip_int))

    if not raw_candidates:
        return []

    # 3. Merge overlapping candidate intervals (e.g. double-peaked inspirations)
    raw_candidates.sort(key=lambda x: x[0])
    merged: list[tuple[int, int, int, int]] = [raw_candidates[0]]
    for left, right, ep, ip_int in raw_candidates[1:]:
        prev_left, prev_right, prev_ep, prev_ip = merged[-1]
        if left <= prev_right:
            best_ep = ep if f[ep] < f[prev_ep] else prev_ep
            best_ip = ip_int if f[ip_int] > f[prev_ip] else prev_ip
            merged[-1] = (prev_left, max(prev_right, right), best_ep, best_ip)
        else:
            merged.append((left, right, ep, ip_int))

    # 4. Filter by minimum integrated volume excursion (trapezoidal integration)
    valid_breaths: list[BreathBoundary] = []
    for left, right, ep, ip_int in merged:
        t_seg = t[left : right + 1] - t[left]
        f_seg = f[left : right + 1]
        v_seg = integrate_flow_to_volume(t_seg, f_seg, initial=0.0)
        max_excursion = float(max(abs(np.min(v_seg)), abs(np.max(v_seg))))
        if max_excursion >= cfg.min_breath_volume_l:
            valid_breaths.append(
                BreathBoundary(
                    start_idx=left,
                    end_idx=right,
                    exp_valley_idx=ep,
                    insp_peak_idx=ip_int,
                    start_time_s=float(t[left]),
                    end_time_s=float(t[right]),
                    duration_s=float(t[right] - t[left]),
                    max_volume_excursion_l=max_excursion,
                )
            )

    return valid_breaths


def detect_breath_boundaries(
    time_s: np.ndarray,
    flow_ls: np.ndarray,
    config: CaptiveDetectorConfig | None = None,
) -> list[tuple[int, int]]:
    """
    Detect breath start/end index pairs `(start_idx, end_idx)` for captive recordings.
    """
    return [
        (b.start_idx, b.end_idx)
        for b in detect_breaths_detailed(time_s, flow_ls, config=config)
    ]


def segment_captive_recording(
    sub: pd.DataFrame,
    config: CaptiveDetectorConfig | None = None,
) -> pd.DataFrame:
    """
    Clean, baseline-correct, and segment a single continuous spirometry recording.

    Adds/updates:
    - `breath_id`: Nullable integer (`Int64`) 1, 2, 3... within this recording (`<NA>` outside breaths)
    - `time2`: Time (seconds) relative to breath onset (`NaN` outside breaths)
    - `flow`: Baseline-corrected flow (when `config.apply_baseline_to_output_flow=True`)
    - `Volume`: Per-breath zero-referenced volume inside detected breaths (according to `config.volume_mode`)
    """
    cfg = config or CaptiveDetectorConfig()
    cleaned = clean_timeseries_dataframe(sub, required_numeric_cols=("Time", "flow"))
    if len(cleaned) < 4:
        cleaned["breath_id"] = pd.Series([pd.NA] * len(cleaned), dtype="Int64")
        cleaned["time2"] = np.nan
        return cleaned

    time_info = normalize_time_axis(cleaned["Time"].to_numpy())
    baseline_res = detrend_flow_baseline(
        cleaned["flow"].to_numpy(),
        dt_s=time_info.dt_s,
        method=cfg.baseline_method,
    )

    flow_for_detection = baseline_res.flow_corrected
    if cfg.apply_baseline_to_output_flow:
        cleaned["flow"] = flow_for_detection

    boundaries = detect_breaths_detailed(
        time_info.time_s, flow_for_detection, config=cfg
    )

    cleaned["breath_id"] = pd.Series([pd.NA] * len(cleaned), dtype="Int64")
    cleaned["time2"] = np.nan

    has_volume_col = "Volume" in cleaned.columns
    if not has_volume_col:
        # Synthesize full-trace volume if input only had Time & flow
        cleaned["Volume"] = integrate_flow_to_volume(
            time_info.time_s, flow_for_detection, initial=0.0
        )

    raw_vol_all = cleaned["Volume"].to_numpy(dtype=float).copy()

    for breath_num, b in enumerate(boundaries, start=1):
        a, z = b.start_idx, b.end_idx
        idx_slice = slice(a, z + 1)
        t_rel = time_info.time_s[idx_slice] - time_info.time_s[a]
        f_seg = cleaned["flow"].to_numpy(dtype=float)[idx_slice]
        v_raw_seg = raw_vol_all[idx_slice] if has_volume_col else None

        v_breath = compute_breath_volume(
            t_rel,
            f_seg,
            raw_volume=v_raw_seg,
            mode=cfg.volume_mode,
        )

        cleaned.loc[a:z, "breath_id"] = breath_num
        cleaned.loc[a:z, "time2"] = t_rel
        cleaned.loc[a:z, "Volume"] = v_breath

    return cleaned


def segment_captive_workbook(
    df_raw: pd.DataFrame,
    config: CaptiveDetectorConfig | None = None,
) -> pd.DataFrame:
    """
    Run captive breath segmentation across all `File` recordings in a raw DataFrame.
    """
    if "File" not in df_raw.columns:
        raise ValueError("Missing 'File' column required for raw spirometry segmentation.")

    unique_files = df_raw["File"].dropna().unique()
    if len(unique_files) == 0:
        raise ValueError("No valid recording names found in 'File' column.")

    cfg = config or CaptiveDetectorConfig()
    groups: list[pd.DataFrame] = []
    for fname in unique_files:
        sub = df_raw[df_raw["File"] == fname].copy()
        groups.append(segment_captive_recording(sub, config=cfg))

    df_out = pd.concat(groups, ignore_index=True)
    df_out["breath_id"] = df_out["breath_id"].astype("Int64")
    df_out["time2"] = df_out["time2"].round(4)
    return df_out
