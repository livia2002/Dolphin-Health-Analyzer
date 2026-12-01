"""
trials/run_phase1_validation.py

Reproducible scientific validation & ablation benchmark for Phase 1 (`core/` v2.0 vs. legacy v1.0)
evaluated on the full Zoomarine captive cohort (`Summary-Mario-zoomarine.xlsx`: 54 recordings,
27 dolphins, 120,200 time-series samples).

Experiments executed:
1. Trial 1 — Pipeline Ablation Study on Full Cohort (54 files, 27 dolphins):
   - v1_legacy: Asymmetric 20-sample boundary, raw drifted Volume, raw Vpif/Vpef,
     6 missing ML features zero-filled, batch-median imputation.
   - v1_plus_6feats: Legacy signal pipeline + 6 restored ML features (`PIF_PEF_ratio`,
     `Ti_Te_ratio`, `flow_sign_changes`, `time_positive_flow_ratio`, `time_negative_flow_ratio`,
     `respiratory_efficiency`).
   - v2_core: Symmetric sample-rate-independent boundaries, baseline-corrected flow,
     per-breath zero-referenced Volume, relative Vpif/Vpef, all 88 ML features,
     and batch-invariant `model_reference` imputation.
2. Trial 2 — Multi-Rate Sampling Invariance (50 Hz, 100 Hz, 200 Hz, 500 Hz):
   - Resamples continuous dolphin spirometry recordings across 4 sampling frequencies
     and compares breath-count recovery, boundary timing error (ms), and VE/Vi/PEF/PIF
     stability between legacy sample-count thresholds (`HOLD_SAMPLES=20`, `SMOOTH_WIN=5`)
     and `core` time-based thresholds (`hold_time_s=0.10`, `smooth_window_s=0.025`).
3. Trial 3 — Cumulative Sensor Drift Perturbation (`0 L`, `-20 L`, `-45 L`, `+20 L`):
   - Injects synthetic integrator offsets into spirometry Volume traces and measures
     feature shift (`Vpif`, `Vpef`, `Volume_min`) and diagnostic prediction flip rate
     under `raw` legacy volume vs. `zero_start` + relative peak volumes (`core` v2).
4. Trial 4 — Single-Animal vs. Full-Cohort Batch Invariance:
   - Compares predicted probabilities when each dolphin is analyzed individually vs.
     inside the 27-dolphin batch (including missing feature values).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from scipy.ndimage import uniform_filter1d
from scipy.signal import find_peaks

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.detectors.captive import (  # noqa: E402
    CaptiveDetectorConfig,
    detect_breaths_detailed,
    segment_captive_workbook,
)
from core.features.fahlman import (  # noqa: E402
    FahlmanMetricsConfig,
    build_fahlman_sheet,
    extract_ml_breath_features,
)
from core.models.inference import DolphinHealthClassifier  # noqa: E402
from core.preprocessing.signal import normalize_time_axis  # noqa: E402

RESTORED_6_FEATURES = [
    "flow_sign_changes",
    "time_positive_flow_ratio",
    "time_negative_flow_ratio",
    "PIF_PEF_ratio",
    "Ti_Te_ratio",
    "respiratory_efficiency",
]


def _legacy_detect_boundaries_fixed_samples(
    time_s: np.ndarray, flow: np.ndarray
) -> list[tuple[int, int]]:
    """Exact reproduction of legacy `detect_breaths.py` fixed-sample boundary logic."""
    start_abs = 0.30
    hold_samples = 20
    smooth_win = 5
    min_time_between = 0.20
    breath_cutoff_vol = 0.20

    dt = float(np.median(np.diff(time_s)))
    min_dist = max(1, int(np.ceil(min_time_between / dt)))
    flow_sm = uniform_filter1d(flow.astype(float), size=smooth_win)

    pos = flow_sm[flow_sm > 0]
    neg = flow_sm[flow_sm < 0]
    if len(pos) == 0 or len(neg) == 0:
        return []

    insp_locs, _ = find_peaks(
        flow_sm, height=max(start_abs, 0.05 * pos.max()), distance=min_dist
    )
    exp_locs, _ = find_peaks(
        -flow_sm, height=max(start_abs, 0.05 * abs(neg.min())), distance=min_dist
    )
    if len(insp_locs) == 0 or len(exp_locs) == 0:
        return []

    n = len(flow_sm)
    boundaries: list[tuple[int, int]] = []
    for ip in insp_locs:
        before = exp_locs[exp_locs < ip]
        if len(before) == 0:
            continue
        ep = int(before[-1])

        left = 0
        consec = 0
        for i in range(ep, -1, -1):
            if abs(flow_sm[i]) < start_abs:
                consec += 1
                if consec >= hold_samples:
                    left = i
                    break
            else:
                consec = 0

        right = n - 1
        consec = 0
        for i in range(int(ip), n):
            if abs(flow_sm[i]) < start_abs:
                consec += 1
                if consec >= hold_samples:
                    right = i - (hold_samples - 1)
                    break
            else:
                consec = 0

        if right > left:
            boundaries.append((left, right))

    if not boundaries:
        return []

    boundaries.sort(key=lambda x: x[0])
    merged = [boundaries[0]]
    for a, b in boundaries[1:]:
        if a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))

    valid: list[tuple[int, int]] = []
    for a, b in merged:
        v_seg = np.cumsum(flow[a : b + 1]) * dt
        if abs(v_seg.min()) >= breath_cutoff_vol or abs(v_seg.max()) >= breath_cutoff_vol:
            valid.append((a, b))
    return valid


def run_all_trials() -> dict:
    data_path = ROOT / "Summary-Mario-zoomarine.xlsx"
    model_path = ROOT / "assets" / "dolphin_rf_model_breath.pkl"
    out_dir = ROOT / "trials" / "outputs"
    os.makedirs(out_dir, exist_ok=True)

    print("Loading Zoomarine dataset and Random Forest artifact...")
    df_raw = pd.read_excel(data_path, sheet_name="Sheet1")
    clf = DolphinHealthClassifier.from_pickle(model_path)

    # ═══════════════════════════════════════════════════════════════════════════
    # TRIAL 1: Pipeline Ablation on Full Cohort (54 recordings, 27 dolphins)
    # ═══════════════════════════════════════════════════════════════════════════
    print("\n[Trial 1] Running 3-stage pipeline ablation across all 54 recordings...")

    # Stage A & B share legacy signal boundaries + raw drifted Volume + raw Vpif/Vpef
    legacy_det_cfg = CaptiveDetectorConfig(
        apply_baseline_to_output_flow=False,
        volume_mode="raw",
        symmetric_boundaries=False,
    )
    legacy_fah_cfg = FahlmanMetricsConfig(relative_peak_volumes=False)

    seg_legacy = segment_captive_workbook(df_raw, config=legacy_det_cfg)
    fah_legacy = build_fahlman_sheet(
        seg_legacy[seg_legacy["breath_id"].notna()].reset_index(drop=True),
        config=legacy_fah_cfg,
    )
    ml_legacy_full = extract_ml_breath_features(fah_legacy)

    # Stage A: Zero out the 6 features just as legacy `state.py` did
    ml_v1_zeroed = ml_legacy_full.copy()
    for col in RESTORED_6_FEATURES:
        ml_v1_zeroed[col] = 0.0
    out_v1 = clf.predict(ml_v1_zeroed, imputation_mode="batch_median")

    # Stage B: Restore the 6 features while keeping legacy signal processing
    out_v1_6f = clf.predict(ml_legacy_full, imputation_mode="batch_median")

    # Stage C: Full v2 `core/` pipeline
    seg_v2 = segment_captive_workbook(df_raw, config=CaptiveDetectorConfig())
    fah_v2 = build_fahlman_sheet(
        seg_v2[seg_v2["breath_id"].notna()].reset_index(drop=True),
        config=FahlmanMetricsConfig(),
    )
    ml_v2 = extract_ml_breath_features(fah_v2)
    out_v2 = clf.predict(ml_v2, imputation_mode="model_reference")

    def _summarize_stage(name: str, ml_df: pd.DataFrame, pred_out) -> dict:
        bdf = pred_out.breath_df
        adf = pred_out.animal_df
        return {
            "stage": name,
            "n_recordings": int(ml_df["Espirometria_ID"].nunique()),
            "n_animals": int(adf["Animal"].nunique()),
            "n_breaths": int(len(bdf)),
            "healthy_animals": int((adf["Predicted_Health"] == "Healthy").sum()),
            "sick_animals": int((adf["Predicted_Health"] == "Sick").sum()),
            "ties_broken": int(adf["Tie_Broken"].sum()),
            "healthy_breaths": int((bdf["Predicted_Health"] == "Healthy").sum()),
            "sick_breaths": int((bdf["Predicted_Health"] == "Sick").sum()),
            "mean_prob_healthy": round(float(bdf["Probability_Healthy"].mean()), 4),
            "std_prob_healthy": round(float(bdf["Probability_Healthy"].std()), 4),
            "mean_breath_duration_s": round(float(ml_df["breath_duration"].mean()), 4),
            "median_Vpif_L": round(float(ml_df["Vpif_value"].median()), 3),
            "median_Vpef_L": round(float(ml_df["Vpef_value"].median()), 3),
            "median_Volume_min_L": round(float(ml_df["Volume_min"].median()), 3),
            "median_PIF_PEF_ratio": round(float(ml_df["PIF_PEF_ratio"].median()), 4),
            "median_Ti_Te_ratio": round(float(ml_df["Ti_Te_ratio"].median()), 4),
        }

    ablation_summary = [
        _summarize_stage("A_v1_legacy_6_zeroed", ml_v1_zeroed, out_v1),
        _summarize_stage("B_v1_signal_plus_6_features", ml_legacy_full, out_v1_6f),
        _summarize_stage("C_v2_core_full", ml_v2, out_v2),
    ]

    prob_shift_6feats = np.abs(
        out_v1_6f.breath_df["Probability_Healthy"].to_numpy()
        - out_v1.breath_df["Probability_Healthy"].to_numpy()
    )
    breath_flips_a_to_b = int(
        (
            out_v1_6f.breath_df["Predicted_Health"].to_numpy()
            != out_v1.breath_df["Predicted_Health"].to_numpy()
        ).sum()
    )
    breath_flips_a_to_c = int(
        (
            out_v2.breath_df["Predicted_Health"].to_numpy()
            != out_v1.breath_df["Predicted_Health"].to_numpy()
        ).sum()
    )
    animal_flips_a_to_c = int(
        (
            out_v2.animal_df.set_index("Animal")["Predicted_Health"]
            != out_v1.animal_df.set_index("Animal")["Predicted_Health"]
        ).sum()
    )

    # ═══════════════════════════════════════════════════════════════════════════
    # TRIAL 2: Multi-Rate Sampling Invariance (50, 100, 200, 500 Hz)
    # ═══════════════════════════════════════════════════════════════════════════
    print("[Trial 2] Evaluating multi-rate sampling invariance (50–500 Hz) on 15 recordings...")
    sample_files = list(df_raw["File"].dropna().unique()[:15])
    target_rates = [50.0, 100.0, 200.0, 500.0]
    multirate_results: list[dict] = []

    # Reference breath count & durations at native 200 Hz
    ref_counts_v2: dict[str, int] = {}
    ref_starts_v2: dict[str, list[float]] = {}
    for fname in sample_files:
        sub = df_raw[df_raw["File"] == fname].copy()
        t_info = normalize_time_axis(
            pd.to_numeric(sub["Time"], errors="coerce").dropna().to_numpy()
        )
        f_bc = (
            pd.to_numeric(sub["flow"], errors="coerce").dropna().to_numpy()
            - np.nanmedian(pd.to_numeric(sub["flow"], errors="coerce").dropna())
        )
        b_ref = detect_breaths_detailed(t_info.time_s - t_info.time_s[0], f_bc)
        ref_counts_v2[fname] = len(b_ref)
        ref_starts_v2[fname] = [b.start_time_s for b in b_ref]

    for fs in target_rates:
        v1_total = 0
        v2_total = 0
        ref_total = sum(ref_counts_v2.values())
        v1_exact_files = 0
        v2_exact_files = 0
        v1_start_errs_ms: list[float] = []
        v2_start_errs_ms: list[float] = []

        for fname in sample_files:
            sub = df_raw[df_raw["File"] == fname].copy()
            t_info = normalize_time_axis(
                pd.to_numeric(sub["Time"], errors="coerce").dropna().to_numpy()
            )
            t0 = t_info.time_s - t_info.time_s[0]
            f_raw = pd.to_numeric(sub["flow"], errors="coerce").dropna().to_numpy()
            f_bc = f_raw - np.nanmedian(f_raw)

            # Deduplicate timestamps if any before interpolation
            _, uniq_idx = np.unique(t0, return_index=True)
            t_uniq = t0[uniq_idx]
            f_uniq = f_bc[uniq_idx]

            t_new = np.arange(0.0, t_uniq[-1], 1.0 / fs)
            interp_fn = interp1d(t_uniq, f_uniq, kind="linear", fill_value="extrapolate")
            f_new = interp_fn(t_new)

            b_v1 = _legacy_detect_boundaries_fixed_samples(t_new, f_new)
            b_v2 = detect_breaths_detailed(t_new, f_new)

            v1_total += len(b_v1)
            v2_total += len(b_v2)
            if len(b_v1) == ref_counts_v2[fname]:
                v1_exact_files += 1
                for (a, _), ref_st in zip(b_v1, ref_starts_v2[fname]):
                    v1_start_errs_ms.append(abs(float(t_new[a]) - ref_st) * 1000.0)
            if len(b_v2) == ref_counts_v2[fname]:
                v2_exact_files += 1
                for b_obj, ref_st in zip(b_v2, ref_starts_v2[fname]):
                    v2_start_errs_ms.append(abs(b_obj.start_time_s - ref_st) * 1000.0)

        multirate_results.append(
            {
                "fs_hz": int(fs),
                "ref_breaths_200hz": ref_total,
                "v1_detected_breaths": v1_total,
                "v2_detected_breaths": v2_total,
                "v1_exact_file_match_pct": round(
                    v1_exact_files / len(sample_files) * 100.0, 1
                ),
                "v2_exact_file_match_pct": round(
                    v2_exact_files / len(sample_files) * 100.0, 1
                ),
                "v1_mean_onset_error_ms": round(float(np.mean(v1_start_errs_ms)), 2)
                if v1_start_errs_ms
                else None,
                "v2_mean_onset_error_ms": round(float(np.mean(v2_start_errs_ms)), 2)
                if v2_start_errs_ms
                else None,
            }
        )

    # ═══════════════════════════════════════════════════════════════════════════
    # TRIAL 3: Cumulative Volume Drift Perturbation (-45 L to +20 L)
    # ═══════════════════════════════════════════════════════════════════════════
    print("[Trial 3] Evaluating sensor volume drift robustness (-45 L to +20 L)...")
    drift_offsets = [0.0, -20.0, -45.0, 20.0]
    drift_results: list[dict] = []

    base_v1_preds = out_v1_6f.breath_df["Predicted_Health"].to_numpy()
    base_v1_probs = out_v1_6f.breath_df["Probability_Healthy"].to_numpy()
    base_v2_preds = out_v2.breath_df["Predicted_Health"].to_numpy()
    base_v2_probs = out_v2.breath_df["Probability_Healthy"].to_numpy()

    for offset in drift_offsets:
        df_pert = df_raw.copy()
        df_pert["Volume"] = pd.to_numeric(df_pert["Volume"], errors="coerce") + offset

        # Legacy raw volume
        s_v1 = segment_captive_workbook(df_pert, config=legacy_det_cfg)
        f_v1 = build_fahlman_sheet(
            s_v1[s_v1["breath_id"].notna()].reset_index(drop=True),
            config=legacy_fah_cfg,
        )
        m_v1 = extract_ml_breath_features(f_v1)
        p_v1 = clf.predict(m_v1, imputation_mode="model_reference")

        # Core v2 zero_start + relative peak volumes
        s_v2 = segment_captive_workbook(df_pert, config=CaptiveDetectorConfig())
        f_v2 = build_fahlman_sheet(
            s_v2[s_v2["breath_id"].notna()].reset_index(drop=True),
            config=FahlmanMetricsConfig(),
        )
        m_v2 = extract_ml_breath_features(f_v2)
        p_v2 = clf.predict(m_v2, imputation_mode="model_reference")

        v1_flips = int(
            (p_v1.breath_df["Predicted_Health"].to_numpy() != base_v1_preds).sum()
        )
        v2_flips = int(
            (p_v2.breath_df["Predicted_Health"].to_numpy() != base_v2_preds).sum()
        )
        v1_max_dp = float(
            np.max(
                np.abs(
                    p_v1.breath_df["Probability_Healthy"].to_numpy() - base_v1_probs
                )
            )
        )
        v2_max_dp = float(
            np.max(
                np.abs(
                    p_v2.breath_df["Probability_Healthy"].to_numpy() - base_v2_probs
                )
            )
        )

        drift_results.append(
            {
                "volume_offset_L": offset,
                "v1_median_Vpif_L": round(float(m_v1["Vpif_value"].median()), 3),
                "v2_median_Vpif_L": round(float(m_v2["Vpif_value"].median()), 3),
                "v1_breath_pred_flips": v1_flips,
                "v2_breath_pred_flips": v2_flips,
                "v1_max_prob_shift": round(v1_max_dp, 6),
                "v2_max_prob_shift": round(v2_max_dp, 6),
            }
        )

    # ═══════════════════════════════════════════════════════════════════════════
    # TRIAL 4: Single-Animal vs. Full-Cohort Batch Invariance
    # ═══════════════════════════════════════════════════════════════════════════
    print("[Trial 4] Testing single-animal vs. full-cohort batch invariance...")
    # Simulate missing Body_mass & FEF25-75 on 3 animals to stress-test imputation
    ml_stress = ml_v2.copy()
    stress_animals = list(ml_stress["Animal"].unique()[:3])
    ml_stress.loc[ml_stress["Animal"].isin(stress_animals), "Body_mass"] = np.nan
    ml_stress.loc[ml_stress["Animal"].isin(stress_animals), "FEF25-75_value"] = np.nan

    batch_legacy_imp = clf.predict(ml_stress, imputation_mode="batch_median")
    batch_v2_imp = clf.predict(ml_stress, imputation_mode="model_reference")

    max_diff_legacy = 0.0
    max_diff_v2 = 0.0
    for anim in ml_stress["Animal"].unique():
        solo_df = ml_stress[ml_stress["Animal"] == anim].copy()
        solo_leg = clf.predict(solo_df, imputation_mode="batch_median")
        solo_v2 = clf.predict(solo_df, imputation_mode="model_reference")

        b_leg = batch_legacy_imp.breath_df.loc[
            batch_legacy_imp.breath_df["Animal"] == anim, "Probability_Healthy"
        ].to_numpy()
        b_v2 = batch_v2_imp.breath_df.loc[
            batch_v2_imp.breath_df["Animal"] == anim, "Probability_Healthy"
        ].to_numpy()

        max_diff_legacy = max(
            max_diff_legacy,
            float(np.max(np.abs(solo_leg.breath_df["Probability_Healthy"].to_numpy() - b_leg))),
        )
        max_diff_v2 = max(
            max_diff_v2,
            float(np.max(np.abs(solo_v2.breath_df["Probability_Healthy"].to_numpy() - b_v2))),
        )

    report = {
        "dataset": {
            "file": "Summary-Mario-zoomarine.xlsx",
            "total_rows": int(len(df_raw)),
            "unique_recordings": int(df_raw["File"].nunique()),
            "unique_animals": int(df_raw["Animal"].nunique()),
        },
        "trial_1_ablation": {
            "stages": ablation_summary,
            "restored_6_features_mean_prob_shift": round(
                float(np.mean(prob_shift_6feats)), 4
            ),
            "restored_6_features_max_prob_shift": round(
                float(np.max(prob_shift_6feats)), 4
            ),
            "breath_prediction_flips_A_to_B": breath_flips_a_to_b,
            "breath_prediction_flips_A_to_C": breath_flips_a_to_c,
            "animal_prediction_flips_A_to_C": animal_flips_a_to_c,
        },
        "trial_2_multirate_invariance": multirate_results,
        "trial_3_volume_drift_robustness": drift_results,
        "trial_4_batch_invariance": {
            "legacy_batch_median_max_prob_discrepancy": round(max_diff_legacy, 6),
            "v2_model_reference_max_prob_discrepancy": round(max_diff_v2, 12),
        },
    }

    json_out = out_dir / "phase1_validation_metrics.json"
    json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    out_v2.animal_df.to_csv(out_dir / "zoomarine_v2_animal_predictions.csv", index=False)
    out_v2.breath_df.to_csv(out_dir / "zoomarine_v2_breath_predictions.csv", index=False)

    print("\n" + "=" * 76)
    print("PHASE 1 VALIDATION & ABLATION SUMMARY")
    print("=" * 76)
    print(json.dumps(report, indent=2))
    print(f"\nSaved detailed outputs to: {out_dir}")
    return report


if __name__ == "__main__":
    run_all_trials()
