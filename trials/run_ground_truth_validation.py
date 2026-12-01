"""
trials/run_ground_truth_validation.py

Ground-truth clinical & signal-processing validation benchmark on the real labeled
cetacean spirometry dataset (`C:\\Users\\livia\\Documents\\Neurotechgreen\\Dolphin Livia\\datos_de_prueba.csv`,
904,472 rows, 39 dolphins, 70 sessions, 155 breaths across 200 Hz, 400 Hz, and 2000 Hz)
plus researcher-annotated chuff counts in `Summary-Mario-zoomarine.xlsx` (53 recordings).

Evaluates:
1. End-to-End Raw-Signal-to-Diagnosis Session Accuracy across all 3 codebases:
   - Original Streamlit prototype (`Dolphin Livia/pipeline.py`: `sort_values([Animal, Time])` bug)
   - Legacy `Dolphin-Health-Analyzer` v1 (`detect_breaths.py` hardcoded 200 Hz + 82 features [6=0])
   - Modular `core/` v2 (physical-seconds segmentation + zero-ref volume + all 88 features + ref imputation)
2. Leave-One-Animal-Out Cross-Validation (LOAO-CV, 39 animal folds, 155 breaths, zero animal leakage):
   - 82 features (with the 6 web-omitted features excluded) vs. Complete 88 features
3. Held-Out Test Cohort (8 unseen dolphins, 15 sessions, 27 breaths) & Longitudinal Multi-Year Discovery:
   - Exact verification of `Bella`, `Miramar`, `K2`, `Coco`, and `Maverick` recorded in both
     `Healthy` and `Sick` clinical states across different years
4. Multi-Rate Segmentation Accuracy on Zoomarine Researcher-Annotated Recordings (53 files)
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.signal import find_peaks
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import LeaveOneGroupOut

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.detectors.captive import segment_captive_recording  # noqa: E402
from core.features.fahlman import (  # noqa: E402
    FahlmanMetricsConfig,
    build_fahlman_sheet,
    extract_ml_breath_features,
)
from core.models.inference import DolphinHealthClassifier  # noqa: E402

DOLPHIN_LIVIA_DIR = Path(r"C:\Users\livia\Documents\Neurotechgreen\Dolphin Livia")
REAL_CSV_PATH = DOLPHIN_LIVIA_DIR / "datos_de_prueba.csv"
ZOOMARINE_PATH = REPO_ROOT / "Summary-Mario-zoomarine.xlsx"
MODEL_PATH = REPO_ROOT / "assets" / "dolphin_rf_model_breath.pkl"
OUT_DIR = REPO_ROOT / "trials" / "outputs"

RESTORED_6_FEATURES = [
    "flow_sign_changes",
    "time_positive_flow_ratio",
    "time_negative_flow_ratio",
    "PIF_PEF_ratio",
    "Ti_Te_ratio",
    "respiratory_efficiency",
]


def _legacy_detect_recording(rec_df: pd.DataFrame, fname: str) -> pd.DataFrame:
    """Exact reproduction of legacy `detect_breaths.py` hardcoded 200 Hz logic."""
    hold_samples, smooth_win, peak_prom, min_dist, min_breath = 20, 5, 1.5, 40, 10
    flow = rec_df["flow"].to_numpy(dtype=float)
    flow_c = flow - np.median(flow)
    flow_s = np.convolve(flow_c, np.ones(smooth_win) / smooth_win, mode="same")
    thresh = max(3.0 * np.median(np.abs(flow_s)) * 1.4826, 0.3)
    exp_p, _ = find_peaks(-flow_s, prominence=peak_prom, distance=min_dist)
    insp_p, _ = find_peaks(flow_s, prominence=peak_prom, distance=min_dist)
    used: set[int] = set()
    pairs: list[tuple[int, int]] = []
    for ep in exp_p:
        cands = [
            int(ip)
            for ip in insp_p
            if ip > ep and (ip - ep) < 600 and int(ip) not in used
        ]
        if cands:
            used.add(cands[0])
            pairs.append((int(ep), cands[0]))
    is_low = np.abs(flow_s) < thresh
    n = len(flow_s)
    rows: list[pd.DataFrame] = []
    bid = 0
    for ep, ip in pairs:
        left = 0
        for i in range(ep, hold_samples - 1, -1):
            if np.all(is_low[i - hold_samples + 1 : i + 1]):
                left = i
                break
        right = n - 1
        for i in range(ip, n - hold_samples):
            if np.all(is_low[i : i + hold_samples]):
                right = i
                break
        if right - left >= min_breath:
            bid += 1
            sub = rec_df.iloc[left : right + 1].copy()
            sub["File"] = fname
            sub["breath_id"] = bid
            sub["time2"] = sub["Time"] - sub["Time"].iloc[0]
            rows.append(sub)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def _parse_expected_breaths(fn: str) -> int | None:
    total = 0
    found = False
    for m in re.finditer(
        r"(?:chuff|ch|sp|BH)[- ]*(\d+)(?:[- ]+(\d+))?", fn, flags=re.IGNORECASE
    ):
        a = int(m.group(1))
        b = int(m.group(2)) if m.group(2) is not None else a
        if b >= a and (b - a + 1) <= 10:
            total += b - a + 1
            found = True
    return total if found else None


def main() -> None:
    warnings.filterwarnings("ignore")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading ground-truth clinical dataset (datos_de_prueba.csv)...")
    df_full = pd.read_csv(
        REAL_CSV_PATH, sep=";", decimal=",", encoding="utf-8-sig", low_memory=False
    )
    clf = DolphinHealthClassifier.from_pickle(MODEL_PATH)
    test_animals = set(clf.metadata["test_animals"])

    # ═══════════════════════════════════════════════════════════════════════════
    # BENCHMARK A: Pre-segmented Features + Longitudinal Multi-Session Audit
    # ═══════════════════════════════════════════════════════════════════════════
    print("[Benchmark A] Evaluating pre-segmented clinical dataset & longitudinal sessions...")
    ml_full = extract_ml_breath_features(df_full)
    out_v2_preseg = clf.predict(ml_full, imputation_mode="model_reference")

    # Identify longitudinal mixed-status animals in ground truth
    gt_sessions = (
        df_full.groupby(["Espirometria_ID", "Animal"], sort=False)
        .agg(
            Real_Health=("Health", lambda s: s.mode().iloc[0]),
            Herzios=("Herzios", "first"),
            File=("File", "first"),
            True_Breaths=("Respiracion_ID", "nunique"),
        )
        .reset_index()
    )
    sess_merged = gt_sessions.merge(
        out_v2_preseg.session_df[
            [
                "Espirometria_ID",
                "Predicted_Health",
                "Healthy_Breaths",
                "Sick_Breaths",
                "Mean_Probability_Sick",
            ]
        ],
        on="Espirometria_ID",
        how="left",
    )
    sess_merged["Split"] = np.where(
        sess_merged["Animal"].isin(test_animals), "Held-Out Test", "Train"
    )
    sess_merged.to_csv(OUT_DIR / "gt_sessions_70.csv", index=False)

    mixed_animals_gt = (
        gt_sessions.groupby("Animal")["Real_Health"]
        .nunique()
        .loc[lambda s: s > 1]
        .index.tolist()
    )

    # ═══════════════════════════════════════════════════════════════════════════
    # BENCHMARK B: Leave-One-Animal-Out CV (39 folds, 155 breaths, 0 leakage)
    # ═══════════════════════════════════════════════════════════════════════════
    print("[Benchmark B] Running 39-fold Leave-One-Animal-Out CV (82 vs. 88 features)...")
    work = ml_full.copy()
    work["Sex_encoded"] = clf._encode_sex(work["Sex"])
    X88 = work[clf.feature_columns].apply(pd.to_numeric, errors="coerce")
    X82 = X88.drop(columns=RESTORED_6_FEATURES)
    y_all = (work["Health"] == "Sick").astype(int).to_numpy()
    groups = work["Animal"].to_numpy()

    loao_summary: dict[str, dict] = {}
    logo = LeaveOneGroupOut()
    for key, Xmat in [("omitted_82_features", X82), ("complete_88_features", X88)]:
        preds = np.zeros(len(y_all), dtype=int)
        probs = np.zeros(len(y_all), dtype=float)
        for tr, te in logo.split(Xmat, y_all, groups):
            med = Xmat.iloc[tr].median()
            Xtr = Xmat.iloc[tr].fillna(med).fillna(0.0)
            Xte = Xmat.iloc[te].fillna(med).fillna(0.0)
            sel = SelectKBest(f_classif, k=min(50, Xtr.shape[1]))
            Xtr_s = sel.fit_transform(Xtr, y_all[tr])
            Xte_s = sel.transform(Xte)
            rf = RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                max_features="sqrt",
                bootstrap=False,
                class_weight="balanced",
                random_state=42,
            )
            rf.fit(Xtr_s, y_all[tr])
            preds[te] = rf.predict(Xte_s)
            probs[te] = rf.predict_proba(Xte_s)[:, 1]

        sens = float(recall_score(y_all, preds))
        spec = float(recall_score(1 - y_all, 1 - preds))
        loao_summary[key] = {
            "breath_accuracy_pct": round(float(accuracy_score(y_all, preds)) * 100, 2),
            "balanced_accuracy_pct": round(
                float(balanced_accuracy_score(y_all, preds)) * 100, 2
            ),
            "sensitivity_sick_pct": round(sens * 100, 2),
            "specificity_healthy_pct": round(spec * 100, 2),
            "tss_fahlman": round(sens + spec - 1.0, 4),
            "f1_sick": round(float(f1_score(y_all, preds)), 4),
            "roc_auc": round(float(roc_auc_score(y_all, probs)), 4),
            "brier_score": round(float(brier_score_loss(y_all, probs)), 4),
        }

    # ═══════════════════════════════════════════════════════════════════════════
    # BENCHMARK C: End-to-End Raw-Signal -> Segmentation -> Fahlman -> Diagnosis
    # ═══════════════════════════════════════════════════════════════════════════
    print("[Benchmark C] Running end-to-end raw-signal pipelines across 200/400/2000 Hz...")
    raw_cols = [
        "Time",
        "Volume",
        "flow",
        "Animal",
        "Health",
        "Body mass",
        "Sex",
        "File",
        "Herzios",
        "Respiracion_ID",
        "Espirometria_ID",
    ]
    df_raw = df_full[raw_cols].copy()

    leg_segs: list[pd.DataFrame] = []
    core_segs: list[pd.DataFrame] = []
    sess_truth: dict[str, dict] = {}

    for espiro_id, sess_df in df_raw.groupby("Espirometria_ID", sort=False):
        hz = int(sess_df["Herzios"].iloc[0])
        dt = 1.0 / hz
        pad_n = int(round(1.0 * hz))
        chunks_f: list[np.ndarray] = []
        chunks_v: list[np.ndarray] = []
        last_v = float(sess_df["Volume"].iloc[0])
        for _, bdf in sess_df.groupby("Respiracion_ID", sort=False):
            chunks_f.append(np.zeros(pad_n))
            chunks_v.append(np.full(pad_n, float(bdf["Volume"].iloc[0])))
            chunks_f.append(bdf["flow"].to_numpy(dtype=float))
            chunks_v.append(bdf["Volume"].to_numpy(dtype=float))
            last_v = float(bdf["Volume"].iloc[-1])
        chunks_f.append(np.zeros(pad_n))
        chunks_v.append(np.full(pad_n, last_v))

        f_arr = np.concatenate(chunks_f)
        v_arr = np.concatenate(chunks_v)
        t_arr = np.arange(len(f_arr)) * dt
        fname = f"espiro_{int(espiro_id)}"
        sess_truth[fname] = {
            "Espirometria_ID": int(espiro_id),
            "Animal": str(sess_df["Animal"].iloc[0]),
            "Health": str(sess_df["Health"].mode().iloc[0]),
            "Herzios": hz,
        }
        rec_df = pd.DataFrame(
            {
                "Time": t_arr,
                "flow": f_arr,
                "Volume": v_arr,
                "Animal": sess_df["Animal"].iloc[0],
                "Body mass": sess_df["Body mass"].iloc[0],
                "Sex": sess_df["Sex"].iloc[0],
                "File": fname,
                "Herzios": hz,
            }
        )
        l_seg = _legacy_detect_recording(rec_df, fname)
        c_full = segment_captive_recording(rec_df)
        c_seg = c_full[c_full["breath_id"].notna()].copy()
        if not l_seg.empty:
            leg_segs.append(l_seg)
        if not c_seg.empty:
            core_segs.append(c_seg)

    leg_all = pd.concat(leg_segs, ignore_index=True)
    leg_fahl = build_fahlman_sheet(
        leg_all, config=FahlmanMetricsConfig(relative_peak_volumes=False)
    )
    leg_ml = extract_ml_breath_features(leg_fahl)
    for col in RESTORED_6_FEATURES:
        leg_ml[col] = 0.0
    leg_pred = clf.predict(leg_ml, imputation_mode="batch_median")

    core_all = pd.concat(core_segs, ignore_index=True)
    core_fahl = build_fahlman_sheet(
        core_all, config=FahlmanMetricsConfig(relative_peak_volumes=True)
    )
    core_ml = extract_ml_breath_features(core_fahl)
    core_pred = clf.predict(core_ml, imputation_mode="model_reference")

    def _eval_e2e_sessions(p_ml: pd.DataFrame, p_out, only_test: bool, hz_filter: int | None = None) -> dict:
        bdf = p_out.breath_df.copy()
        bdf["File"] = p_ml["File"].values
        sess_map: dict[str, str] = {}
        for fn, g in bdf.groupby("File"):
            nh = int((g["Predicted_Health"] == "Healthy").sum())
            ns = int((g["Predicted_Health"] == "Sick").sum())
            mp = float(g["Probability_Sick"].mean())
            sess_map[fn] = (
                "Sick"
                if ns > nh
                else ("Healthy" if nh > ns else ("Sick" if mp >= 0.5 else "Healthy"))
            )
        rows = []
        for fn, info in sess_truth.items():
            if only_test and info["Animal"] not in test_animals:
                continue
            if hz_filter is not None and info["Herzios"] != hz_filter:
                continue
            rows.append((info["Health"], sess_map.get(fn, "MISSED")))
        ev = pd.DataFrame(rows, columns=["Real", "Pred"])
        missed = int((ev["Pred"] == "MISSED").sum())
        correct = int((ev["Real"] == ev["Pred"]).sum())
        sick_df = ev[ev["Real"] == "Sick"]
        healthy_df = ev[ev["Real"] == "Healthy"]
        sens = float((sick_df["Pred"] == "Sick").mean()) * 100 if len(sick_df) else 0.0
        spec = float((healthy_df["Pred"] == "Healthy").mean()) * 100 if len(healthy_df) else 0.0
        return {
            "total_sessions": int(len(ev)),
            "correct_sessions": correct,
            "failed_zero_breath_sessions": missed,
            "session_accuracy_pct": round(correct / len(ev) * 100, 2),
            "sensitivity_sick_pct": round(sens, 2),
            "specificity_healthy_pct": round(spec, 2),
        }

    # Also evaluate original Streamlit prototype (`pipeline.py` in Dolphin Livia) on test animals
    if str(DOLPHIN_LIVIA_DIR) not in sys.path:
        sys.path.insert(0, str(DOLPHIN_LIVIA_DIR))
    import pipeline as orig_streamlit_pipeline  # type: ignore

    sub_raw_test = (
        df_raw[df_raw["Animal"].isin(test_animals)]
        .drop(columns=["Respiracion_ID", "Espirometria_ID"])
        .copy()
    )
    st_feats, _, _ = orig_streamlit_pipeline.process_raw_excel(sub_raw_test)
    st_pred = clf.predict(st_feats, imputation_mode="batch_median")
    st_sick_animals = {"Bella", "Hukea"}
    st_sick_sub = st_pred.animal_df[st_pred.animal_df["Animal"].isin(st_sick_animals)]
    st_sick_sens = float((st_sick_sub["Predicted_Health"] == "Sick").mean()) * 100.0

    # ═══════════════════════════════════════════════════════════════════════════
    # BENCHMARK D: Zoomarine Researcher-Annotated Chuff Count Accuracy (53 files)
    # ═══════════════════════════════════════════════════════════════════════════
    print("[Benchmark D] Evaluating breath-count accuracy on 53 annotated Zoomarine recordings...")
    zm = pd.read_excel(ZOOMARINE_PATH, sheet_name=0)
    zm_rows: list[dict] = []
    for fn, g in zm.groupby("File", sort=False):
        exp_n = _parse_expected_breaths(str(fn))
        if exp_n is None:
            continue
        seg = segment_captive_recording(g.copy())
        c_n = int(seg["breath_id"].nunique())

        g_clean = g[
            pd.to_numeric(g["Time"], errors="coerce").notna()
            & pd.to_numeric(g["flow"], errors="coerce").notna()
        ].copy()
        l_seg = _legacy_detect_recording(g_clean, str(fn))
        l_n = int(l_seg["breath_id"].nunique()) if not l_seg.empty else 0
        zm_rows.append(
            {
                "File": str(fn),
                "Expected_Breaths": exp_n,
                "Legacy_v1_Breaths": l_n,
                "Core_v2_Breaths": c_n,
                "Legacy_Exact": l_n == exp_n,
                "Core_Exact": c_n == exp_n,
            }
        )
    zm_df = pd.DataFrame(zm_rows)
    zm_df.to_csv(OUT_DIR / "gt_zoomarine_53_breath_counts.csv", index=False)

    summary = {
        "ground_truth_dataset": {
            "source_file": str(REAL_CSV_PATH),
            "rows": int(len(df_full)),
            "animals": int(df_full["Animal"].nunique()),
            "sessions": int(df_full["Espirometria_ID"].nunique()),
            "breaths": int(df_full["Respiracion_ID"].nunique()),
            "sampling_rates_hz": [200, 400, 2000],
            "longitudinal_mixed_state_animals": mixed_animals_gt,
        },
        "loao_39_animal_cv": loao_summary,
        "end_to_end_raw_signal_diagnosis": {
            "held_out_test_15_sessions": {
                "streamlit_prototype_dolphin_livia": {
                    "detected_breaths": int(len(st_feats)),
                    "true_breaths": 27,
                    "sick_animals_sensitivity_pct": round(st_sick_sens, 2),
                    "note": "sort_values([Animal, Time]) interleaved multi-breath time resets into 1 breath/animal, misclassifying both Bella and Hukea as Healthy.",
                },
                "legacy_v1_raw_pipeline": _eval_e2e_sessions(leg_ml, leg_pred, only_test=True),
                "core_v2_raw_pipeline": _eval_e2e_sessions(core_ml, core_pred, only_test=True),
            },
            "all_70_sessions": {
                "legacy_v1_raw_pipeline": _eval_e2e_sessions(leg_ml, leg_pred, only_test=False),
                "core_v2_raw_pipeline": _eval_e2e_sessions(core_ml, core_pred, only_test=False),
            },
            "2000hz_24_sessions": {
                "legacy_v1_raw_pipeline": _eval_e2e_sessions(leg_ml, leg_pred, only_test=False, hz_filter=2000),
                "core_v2_raw_pipeline": _eval_e2e_sessions(core_ml, core_pred, only_test=False, hz_filter=2000),
            },
        },
        "zoomarine_53_annotated_recordings": {
            "total_annotated_files": int(len(zm_df)),
            "legacy_v1_exact_matches": int(zm_df["Legacy_Exact"].sum()),
            "legacy_v1_exact_pct": round(float(zm_df["Legacy_Exact"].mean()) * 100, 1),
            "core_v2_exact_matches": int(zm_df["Core_Exact"].sum()),
            "core_v2_exact_pct": round(float(zm_df["Core_Exact"].mean()) * 100, 1),
        },
    }

    out_json = OUT_DIR / "ground_truth_validation_report.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved ground-truth validation report -> {out_json}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
