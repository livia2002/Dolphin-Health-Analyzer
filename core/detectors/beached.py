"""
core/detectors/beached.py

Adaptive breath boundary detector and automated clinical quality control (`quality_flag`)
for beached / stranded cetacean spirometry (spontaneous breathing on land, Fahlman et al., 2025).

Key biomechanical & signal adaptations vs. `core/detectors/captive.py`:
1. Rolling baseline detrending (`detrend_flow_baseline(..., method="rolling_median")`)
   to absorb non-linear thermal and wind drift in outdoor/beach conditions.
2. Spontaneous breathing thresholds following Fahlman et al. (2025):
   - Phase onset/offset detection at `0.05 L/s` (`phase_onset_threshold_ls = 0.05`).
   - Outlier-resistant adaptive prominence (scaled to the 90th percentile of positive/negative
     flow rather than global maximum) so isolated coughs/chuffs (`40-100 L/s`) never blind
     the detector to low-flow spontaneous breaths (`4-21 L/s`).
   - Cycle-aware `(expiration -> inspiration)` boundary resolution that cleanly separates
     back-to-back spontaneous breaths lacking an apnea pause (e.g. `Camino` `Resp=4`),
     while keeping double-peaked inspirations and prolonged double-valley expirations intact.
   - Paired with `BEACHED_FAHLMAN_CONFIG` (`min_vol_for_midflow_l = 0.15 L`,
     `phase_flow_threshold_ls = 0.05 L/s`) so shallow breaths preserve `T25-75VI` and `FEF25-75`.
3. Per-breath automated quality control (`quality_flag`, `leak_ratio`, `clinical_warning`):
   - `MASK_LEAK`: `|Vi - VE| / max(Vi, VE) > 0.35` (possible pneumotachograph mask leak)
   - `TRUNCATED_START` / `TRUNCATED_END`: recording begins or ends mid-breath (`|flow| > 1.0 L/s`)
   - `INCOMPLETE_PHASE`: missing valid expiratory or inspiratory phase (`VE` or `Vi` < `0.05 L`)
   - `ANOMALOUS_DRIFT`: baseline offset `> 1.5 L/s` or within-breath drift `> 0.75 L/s`
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d
from scipy.signal import find_peaks

from core.features.fahlman import (
    BEACHED_FAHLMAN_CONFIG,
    FahlmanMetricsConfig,
    calculate_fahlman_metrics,
    identify_phases,
)
from core.preprocessing.beached_ingest import ingest_beached_workbook
from core.preprocessing.signal import (
    BaselineMethod,
    VolumeMode,
    clean_timeseries_dataframe,
    compute_breath_volume,
    detrend_flow_baseline,
    integrate_flow_to_volume,
    normalize_time_axis,
)

BeachedQualityCode = Literal[
    "OK",
    "MASK_LEAK",
    "TRUNCATED_START",
    "TRUNCATED_END",
    "INCOMPLETE_PHASE",
    "ANOMALOUS_DRIFT",
]

_WARNING_MESSAGES_ES: dict[str, str] = {
    "MASK_LEAK": "Posible fuga de mascara sobre el espiraculo (asimetria Vi vs VE > 35%)",
    "TRUNCATED_START": "Inicio de respiracion truncado al comienzo del registro",
    "TRUNCATED_END": "Final de respiracion truncado al corte del registro",
    "INCOMPLETE_PHASE": "Fase respiratoria incompleta (espiracion o inspiracion ausente)",
    "ANOMALOUS_DRIFT": "Deriva termica o de viento elevada en la linea base del sensor",
}


@dataclass(frozen=True)
class BeachedDetectorConfig:
    """Configuration for spontaneous beached cetacean breath segmentation & QC."""

    phase_onset_threshold_ls: float = 0.05
    hold_time_s: float = 0.04
    smooth_window_s: float = 0.025
    min_peak_distance_s: float = 0.25
    min_peak_flow_ls: float = 1.50
    peak_rel_prominence: float = 0.08
    max_adaptive_prominence_ls: float = 3.50
    min_breath_volume_l: float = 0.15
    baseline_method: BaselineMethod = "rolling_median"
    rolling_window_s: float = 10.0
    apply_baseline_to_output_flow: bool = True
    volume_mode: VolumeMode = "zero_start"
    mask_leak_ratio_threshold: float = 0.35
    truncated_flow_threshold_ls: float = 1.00
    max_baseline_offset_ls: float = 1.50
    max_within_breath_drift_ls: float = 0.75
    fahlman_config: FahlmanMetricsConfig = field(
        default_factory=lambda: BEACHED_FAHLMAN_CONFIG
    )


@dataclass(frozen=True)
class BreathQualityReport:
    """Per-breath quality control metrics and veterinary warning summary."""

    quality_flag: str
    flags: tuple[str, ...]
    is_clean: bool
    ve_l: float
    vi_l: float
    pef_ls: float
    pif_ls: float
    leak_ratio: float
    baseline_offset_ls: float
    baseline_drift_span_ls: float
    start_flow_ls: float
    end_flow_ls: float
    clinical_warning: str


@dataclass(frozen=True)
class BeachedBreathBoundary:
    """Detailed boundary, kinematics, and quality metadata for a detected beach breath."""

    start_idx: int
    end_idx: int
    exp_valley_idx: int
    insp_peak_idx: int
    start_time_s: float
    end_time_s: float
    duration_s: float
    max_volume_excursion_l: float
    ve_l: float
    vi_l: float
    pef_ls: float
    pif_ls: float
    leak_ratio: float
    quality_flag: str
    quality_flags: tuple[str, ...]
    clinical_warning: str


def assess_breath_quality(
    time_s: np.ndarray,
    flow_ls: np.ndarray,
    volume_l: np.ndarray | None = None,
    *,
    baseline_segment: np.ndarray | None = None,
    touches_recording_start: bool = False,
    touches_recording_end: bool = False,
    config: BeachedDetectorConfig | None = None,
) -> BreathQualityReport:
    """
    Evaluate signal integrity and mask seal quality for a single segmented breath.
    """
    cfg = config or BeachedDetectorConfig()
    t = np.asarray(time_s, dtype=float)
    f = np.asarray(flow_ls, dtype=float)

    if len(t) < 4 or len(t) != len(f):
        return BreathQualityReport(
            quality_flag="INCOMPLETE_PHASE",
            flags=("INCOMPLETE_PHASE",),
            is_clean=False,
            ve_l=0.0,
            vi_l=0.0,
            pef_ls=0.0,
            pif_ls=0.0,
            leak_ratio=1.0,
            baseline_offset_ls=0.0,
            baseline_drift_span_ls=0.0,
            start_flow_ls=float(f[0]) if len(f) > 0 else 0.0,
            end_flow_ls=float(f[-1]) if len(f) > 0 else 0.0,
            clinical_warning=_WARNING_MESSAGES_ES["INCOMPLETE_PHASE"],
        )

    t_rel = t - t[0]
    v = (
        np.asarray(volume_l, dtype=float)
        if volume_l is not None and len(volume_l) == len(t)
        else integrate_flow_to_volume(t_rel, f, initial=0.0)
    )
    v_zero = v - float(v[0])

    f_esp, f_insp = identify_phases(f, t_rel, v_zero, config=cfg.fahlman_config)
    metrics = calculate_fahlman_metrics(
        t_rel, f, v_zero, f_esp, f_insp, config=cfg.fahlman_config
    )

    ve_raw = metrics.get("VE", np.nan)
    vi_raw = metrics.get("Vi", np.nan)
    pef_raw = metrics.get("PEF", np.nan)
    pif_raw = metrics.get("PIF", np.nan)

    ve_l = float(ve_raw) if pd.notna(ve_raw) else 0.0
    vi_l = float(vi_raw) if pd.notna(vi_raw) else 0.0
    pef_ls = float(pef_raw) if pd.notna(pef_raw) else float(abs(np.min(f)))
    pif_ls = float(pif_raw) if pd.notna(pif_raw) else float(max(0.0, np.max(f)))

    max_vol = max(ve_l, vi_l)
    leak_ratio = abs(vi_l - ve_l) / max_vol if max_vol > 1e-6 else 1.0

    start_flow = float(f[0])
    end_flow = float(f[-1])

    if baseline_segment is not None and len(baseline_segment) == len(f):
        b_seg = np.asarray(baseline_segment, dtype=float)
        base_offset = float(np.nanmean(b_seg))
        base_drift_span = float(abs(b_seg[-1] - b_seg[0]))
    else:
        base_offset = 0.0
        base_drift_span = 0.0

    flags: list[str] = []

    if f_esp is None or f_insp is None or ve_l < 0.05 or vi_l < 0.05:
        flags.append("INCOMPLETE_PHASE")

    if touches_recording_start and abs(start_flow) > cfg.truncated_flow_threshold_ls:
        flags.append("TRUNCATED_START")

    if touches_recording_end and abs(end_flow) > cfg.truncated_flow_threshold_ls:
        flags.append("TRUNCATED_END")

    if max_vol >= 0.05 and leak_ratio > cfg.mask_leak_ratio_threshold:
        flags.append("MASK_LEAK")

    if (
        abs(base_offset) > cfg.max_baseline_offset_ls
        or base_drift_span > cfg.max_within_breath_drift_ls
    ):
        flags.append("ANOMALOUS_DRIFT")

    quality_flag = "|".join(flags) if flags else "OK"
    warning_str = "; ".join(_WARNING_MESSAGES_ES[fl] for fl in flags)

    return BreathQualityReport(
        quality_flag=quality_flag,
        flags=tuple(flags),
        is_clean=(len(flags) == 0),
        ve_l=round(ve_l, 4),
        vi_l=round(vi_l, 4),
        pef_ls=round(pef_ls, 4),
        pif_ls=round(pif_ls, 4),
        leak_ratio=round(leak_ratio, 4),
        baseline_offset_ls=round(base_offset, 4),
        baseline_drift_span_ls=round(base_drift_span, 4),
        start_flow_ls=round(start_flow, 4),
        end_flow_ls=round(end_flow, 4),
        clinical_warning=warning_str,
    )


def detect_beached_breaths_detailed(
    time_s: np.ndarray,
    flow_ls: np.ndarray,
    *,
    baseline_curve: np.ndarray | None = None,
    raw_volume: np.ndarray | None = None,
    config: BeachedDetectorConfig | None = None,
) -> list[BeachedBreathBoundary]:
    """
    Detect spontaneous cetacean breaths (expiration -> inspiration) in a 1D
    baseline-corrected beach flow trace and attach automated QC diagnostics.
    """
    cfg = config or BeachedDetectorConfig()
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

    hold_samples = max(1, int(round(cfg.hold_time_s / dt_s)))
    smooth_samples = max(1, int(round(cfg.smooth_window_s / dt_s)))
    min_dist_samples = max(1, int(np.ceil(cfg.min_peak_distance_s / dt_s)))

    flow_sm = uniform_filter1d(f, size=smooth_samples, mode="nearest")

    # Adaptive outlier-resistant peak & prominence thresholds (90th percentile capped)
    pos_active = flow_sm[flow_sm > cfg.phase_onset_threshold_ls]
    neg_active = -flow_sm[flow_sm < -cfg.phase_onset_threshold_ls]
    if len(pos_active) == 0 or len(neg_active) == 0:
        return []

    ref_insp = float(np.percentile(pos_active, 90))
    ref_exp = float(np.percentile(neg_active, 90))

    min_insp_prom = min(
        cfg.max_adaptive_prominence_ls,
        max(0.60, cfg.peak_rel_prominence * ref_insp),
    )
    min_exp_prom = min(
        cfg.max_adaptive_prominence_ls,
        max(0.60, cfg.peak_rel_prominence * ref_exp),
    )

    insp_locs, _ = find_peaks(
        flow_sm,
        height=cfg.min_peak_flow_ls,
        prominence=min_insp_prom,
        distance=min_dist_samples,
    )
    exp_locs, _ = find_peaks(
        -flow_sm,
        height=cfg.min_peak_flow_ls,
        prominence=min_exp_prom,
        distance=min_dist_samples,
    )

    if len(insp_locs) == 0 or len(exp_locs) == 0:
        return []

    # Group into physiological cycles (exp_group -> insp_group) without merging back-to-back breaths:
    # A new breath cycle begins iff at least one expiratory valley occurred strictly after `prev_ip`.
    # Secondary inspiratory peaks with NO intervening expiratory valley attach to the current cycle.
    cycles: list[dict[str, list[int]]] = []
    prev_ip = -1
    for ip_raw in insp_locs:
        ip = int(ip_raw)
        exp_between = [int(e) for e in exp_locs if prev_ip < int(e) < ip]
        if exp_between:
            cycles.append({"exps": exp_between, "insps": [ip]})
        elif cycles:
            cycles[-1]["insps"].append(ip)
        prev_ip = ip

    if not cycles:
        return []

    n_samples = len(flow_sm)
    onset_thr = cfg.phase_onset_threshold_ls
    raw_bounds: list[tuple[int, int, int, int]] = []

    for c_idx, cyc in enumerate(cycles):
        ep_first = cyc["exps"][0]
        ep_deepest = min(cyc["exps"], key=lambda idx: f[idx])
        ip_last = cyc["insps"][-1]
        ip_highest = max(cyc["insps"], key=lambda idx: f[idx])

        left_bound = raw_bounds[-1][1] if c_idx > 0 else 0
        if c_idx > 0:
            left_bound = max(left_bound, cycles[c_idx - 1]["insps"][-1])

        right_bound = (
            cycles[c_idx + 1]["exps"][0] if c_idx + 1 < len(cycles) else n_samples - 1
        )

        # Locate breath onset (`left`) in `[left_bound .. ep_first]` at `|flow| <= 0.05 L/s`
        left = left_bound
        consec = 0
        found_left = False
        for i in range(ep_first, left_bound - 1, -1):
            if abs(flow_sm[i]) <= onset_thr:
                consec += 1
                if consec >= hold_samples:
                    left = i + (hold_samples - 1)
                    found_left = True
                    break
            else:
                consec = 0

        if not found_left:
            if c_idx > 0:
                # Back-to-back breath without quiet hold: pick exact transition >= -onset_thr
                crossing = np.where(flow_sm[left_bound : ep_first + 1] >= -onset_thr)[0]
                if len(crossing) > 0:
                    left = left_bound + int(crossing[-1])
                else:
                    left = left_bound + int(
                        np.argmin(np.abs(flow_sm[left_bound : ep_first + 1]))
                    )
            elif consec > 0:
                # Recording started inside a short quiet lead-in (< hold_samples)
                left = consec - 1

        # Locate breath offset (`right`) in `[ip_last .. right_bound]` at `|flow| <= 0.05 L/s`
        right = right_bound
        consec = 0
        found_right = False
        for i in range(ip_last, right_bound + 1):
            if abs(flow_sm[i]) <= onset_thr:
                consec += 1
                if consec >= hold_samples:
                    right = i - (hold_samples - 1)
                    found_right = True
                    break
            else:
                consec = 0

        if not found_right:
            if c_idx + 1 < len(cycles):
                # Back-to-back breath before next expiration: pick first crossing <= +onset_thr
                crossing_r = np.where(flow_sm[ip_last : right_bound + 1] <= onset_thr)[0]
                if len(crossing_r) > 0:
                    right = ip_last + int(crossing_r[0])
                else:
                    right = ip_last + int(
                        np.argmin(np.abs(flow_sm[ip_last : right_bound + 1]))
                    )
            elif consec > 0:
                # Recording ended inside a short quiet tail (< hold_samples)
                right = right_bound - (consec - 1)

        if right > left:
            raw_bounds.append((left, right, ep_deepest, ip_highest))

    valid_breaths: list[BeachedBreathBoundary] = []
    for left, right, ep_idx, ip_idx in raw_bounds:
        t_seg = t[left : right + 1] - t[left]
        f_seg = f[left : right + 1]
        v_int = integrate_flow_to_volume(t_seg, f_seg, initial=0.0)
        max_excursion = float(max(abs(np.min(v_int)), abs(np.max(v_int))))
        if max_excursion < cfg.min_breath_volume_l:
            continue

        v_for_qc = (
            compute_breath_volume(
                t_seg,
                f_seg,
                raw_volume=raw_volume[left : right + 1]
                if raw_volume is not None and len(raw_volume) == len(t)
                else None,
                mode=cfg.volume_mode,
            )
        )
        base_seg = (
            baseline_curve[left : right + 1]
            if baseline_curve is not None and len(baseline_curve) == len(t)
            else None
        )

        qc = assess_breath_quality(
            t[left : right + 1],
            f_seg,
            v_for_qc,
            baseline_segment=base_seg,
            touches_recording_start=(left == 0),
            touches_recording_end=(right == n_samples - 1),
            config=cfg,
        )

        valid_breaths.append(
            BeachedBreathBoundary(
                start_idx=left,
                end_idx=right,
                exp_valley_idx=ep_idx,
                insp_peak_idx=ip_idx,
                start_time_s=float(t[left]),
                end_time_s=float(t[right]),
                duration_s=float(t[right] - t[left]),
                max_volume_excursion_l=round(max_excursion, 4),
                ve_l=qc.ve_l,
                vi_l=qc.vi_l,
                pef_ls=qc.pef_ls,
                pif_ls=qc.pif_ls,
                leak_ratio=qc.leak_ratio,
                quality_flag=qc.quality_flag,
                quality_flags=qc.flags,
                clinical_warning=qc.clinical_warning,
            )
        )

    return valid_breaths


def detect_beached_breath_boundaries(
    time_s: np.ndarray,
    flow_ls: np.ndarray,
    config: BeachedDetectorConfig | None = None,
) -> list[tuple[int, int]]:
    """
    Detect `(start_idx, end_idx)` index pairs for spontaneous beached recordings.
    """
    return [
        (b.start_idx, b.end_idx)
        for b in detect_beached_breaths_detailed(time_s, flow_ls, config=config)
    ]


def segment_beached_recording(
    sub: pd.DataFrame,
    config: BeachedDetectorConfig | None = None,
) -> pd.DataFrame:
    """
    Clean, rolling-median baseline-detrend, segment, and quality-check a single
    continuous beach spirometry recording.

    Adds/updates:
    - `breath_id`: Nullable integer (`Int64`) 1, 2, 3... (`<NA>` outside breaths)
    - `time2`: Time (seconds) relative to breath onset (`NaN` outside breaths)
    - `flow`: Rolling-median baseline-corrected flow (`L/s`)
    - `Volume`: Per-breath zero-referenced volume (`L`)
    - `quality_flag`: `"OK"` or pipe-delimited QC codes (`MASK_LEAK`, `TRUNCATED_*`, `ANOMALOUS_DRIFT`)
    - `leak_ratio`: `|Vi - VE| / max(Vi, VE)` per breath
    - `clinical_warning`: Human-readable veterinary warning (`""` when `"OK"`)
    """
    cfg = config or BeachedDetectorConfig()
    cleaned = clean_timeseries_dataframe(sub, required_numeric_cols=("Time", "flow"))
    if len(cleaned) < 4:
        cleaned["breath_id"] = pd.Series([pd.NA] * len(cleaned), dtype="Int64")
        cleaned["time2"] = np.nan
        cleaned["quality_flag"] = pd.NA
        cleaned["leak_ratio"] = np.nan
        cleaned["clinical_warning"] = ""
        return cleaned

    time_info = normalize_time_axis(cleaned["Time"].to_numpy())
    baseline_res = detrend_flow_baseline(
        cleaned["flow"].to_numpy(),
        dt_s=time_info.dt_s,
        method=cfg.baseline_method,
        rolling_window_s=cfg.rolling_window_s,
    )

    flow_detrended = baseline_res.flow_corrected
    if cfg.apply_baseline_to_output_flow:
        cleaned["flow"] = flow_detrended

    has_volume_col = "Volume" in cleaned.columns
    if not has_volume_col:
        cleaned["Volume"] = integrate_flow_to_volume(
            time_info.time_s, flow_detrended, initial=0.0
        )
    raw_vol_all = cleaned["Volume"].to_numpy(dtype=float).copy()

    boundaries = detect_beached_breaths_detailed(
        time_info.time_s,
        flow_detrended,
        baseline_curve=baseline_res.baseline_curve,
        raw_volume=raw_vol_all if has_volume_col else None,
        config=cfg,
    )

    cleaned["breath_id"] = pd.Series([pd.NA] * len(cleaned), dtype="Int64")
    cleaned["time2"] = np.nan
    cleaned["quality_flag"] = pd.Series([pd.NA] * len(cleaned), dtype="object")
    cleaned["leak_ratio"] = np.nan
    cleaned["clinical_warning"] = ""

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
        cleaned.loc[a:z, "quality_flag"] = b.quality_flag
        cleaned.loc[a:z, "leak_ratio"] = b.leak_ratio
        cleaned.loc[a:z, "clinical_warning"] = b.clinical_warning

    return cleaned


def _is_presegmented_beached_df(df: pd.DataFrame) -> bool:
    """
    Determine whether `df` already carries breath-level pre-cuts (`Resp/animal`,
    `Respiracion_ID`, or `breath_id`) vs. unsegmented continuous recordings.
    """
    for col in ("breath_id", "Respiracion_ID", "Resp/animal", "Resp"):
        if col in df.columns and df[col].notna().any():
            return True
    return False


def segment_beached_workbook(
    df_raw: pd.DataFrame,
    config: BeachedDetectorConfig | None = None,
    *,
    canonicalize_animals: bool = False,
    drop_exact_duplicates: bool = False,
    split_concatenated_breaths: bool = True,
) -> pd.DataFrame:
    """
    Unified entry point for beached cetacean spirometry workbooks:
    - If `df_raw` contains unsegmented continuous recordings (only `File`, `Time`, `flow`),
      applies rolling-median baseline detrending, adaptive spontaneous segmentation, and QC
      across every recording block.
    - If `df_raw` is a pre-segmented workbook (e.g. `Beached-spontaneous-All from 2025 paper.xlsx`),
      runs `ingest_beached_workbook`, splits any multi-breath segments lacking an intermediate cut
      (such as `Camino` `Resp=4`), and attaches per-breath QC (`quality_flag`, `leak_ratio`,
      `clinical_warning`) to every breath.
    """
    cfg = config or BeachedDetectorConfig()

    if not _is_presegmented_beached_df(df_raw):
        if "File" not in df_raw.columns:
            raise ValueError(
                "Missing 'File' column required for continuous beach spirometry segmentation."
            )
        valid_files = df_raw["File"].dropna()
        if len(valid_files) == 0:
            raise ValueError("No valid recording names found in 'File' column.")

        # Segment per contiguous `(File, Animal)` block so dragged filenames never collide
        work = df_raw[df_raw["File"].notna()].copy().reset_index(drop=True)
        f_arr = work["File"].astype(str).str.strip().to_numpy()
        a_arr = (
            work["Animal"].astype(str).str.strip().to_numpy()
            if "Animal" in work.columns
            else f_arr
        )
        blk_chg = np.zeros(len(work), dtype=bool)
        blk_chg[1:] = (f_arr[1:] != f_arr[:-1]) | (a_arr[1:] != a_arr[:-1])
        work["_espiro_blk"] = np.cumsum(blk_chg) + 1

        groups: list[pd.DataFrame] = []
        for blk_id, sub in work.groupby("_espiro_blk", sort=False):
            seg_sub = segment_beached_recording(
                sub.drop(columns=["_espiro_blk"]), config=cfg
            )
            seg_sub["Espirometria_ID"] = int(blk_id)
            groups.append(seg_sub)

        df_out = pd.concat(groups, ignore_index=True)
        df_out["breath_id"] = df_out["breath_id"].astype("Int64")
        df_out["time2"] = df_out["time2"].round(6)
        return df_out

    # Pre-segmented workbook path (e.g. 2025 paper Excel)
    ingested, _ = ingest_beached_workbook(
        df_raw,
        canonicalize_animals=canonicalize_animals,
        drop_exact_duplicates=drop_exact_duplicates,
        volume_mode=cfg.volume_mode,
    )
    if ingested.empty:
        return ingested

    out_chunks: list[pd.DataFrame] = []
    for espiro_id, s_grp in ingested.groupby("Espirometria_ID", sort=False):
        local_counter = 0
        for _, b_grp in s_grp.groupby("breath_id", sort=False):
            t_seg = b_grp["time2"].to_numpy(dtype=float)
            f_seg = b_grp["flow"].to_numpy(dtype=float)
            v_seg = b_grp["Volume"].to_numpy(dtype=float)

            # Check whether this pre-cut segment contains >=2 concatenated breaths (e.g. Camino R=4)
            sub_breaths = (
                detect_beached_breaths_detailed(
                    t_seg, f_seg, raw_volume=v_seg, config=cfg
                )
                if split_concatenated_breaths and len(t_seg) >= 8
                else []
            )

            if len(sub_breaths) >= 2:
                for sb in sub_breaths:
                    local_counter += 1
                    piece = b_grp.iloc[sb.start_idx : sb.end_idx + 1].copy()
                    t_p = t_seg[sb.start_idx : sb.end_idx + 1] - t_seg[sb.start_idx]
                    f_p = f_seg[sb.start_idx : sb.end_idx + 1]
                    v_p = compute_breath_volume(
                        t_p,
                        f_p,
                        raw_volume=v_seg[sb.start_idx : sb.end_idx + 1],
                        mode=cfg.volume_mode,
                    )
                    piece["breath_id"] = local_counter
                    piece["Respiracion_ID"] = local_counter
                    piece["Breath_UID"] = f"E{int(espiro_id)}-B{local_counter}"
                    piece["time2"] = np.round(t_p, 6)
                    piece["Volume"] = v_p
                    piece["quality_flag"] = sb.quality_flag
                    piece["leak_ratio"] = sb.leak_ratio
                    piece["clinical_warning"] = sb.clinical_warning
                    out_chunks.append(piece)
            else:
                local_counter += 1
                qc = assess_breath_quality(
                    t_seg,
                    f_seg,
                    v_seg,
                    touches_recording_start=True,
                    touches_recording_end=True,
                    config=cfg,
                )
                piece = b_grp.copy()
                piece["breath_id"] = local_counter
                piece["Respiracion_ID"] = local_counter
                piece["Breath_UID"] = f"E{int(espiro_id)}-B{local_counter}"
                piece["quality_flag"] = qc.quality_flag
                piece["leak_ratio"] = qc.leak_ratio
                piece["clinical_warning"] = qc.clinical_warning
                out_chunks.append(piece)

    df_final = pd.concat(out_chunks, ignore_index=True)
    df_final["breath_id"] = df_final["breath_id"].astype("Int64")
    return df_final
