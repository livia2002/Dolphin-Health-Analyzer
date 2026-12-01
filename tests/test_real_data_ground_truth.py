from __future__ import annotations

from pathlib import Path
import re

import pandas as pd
import pytest

from core.detectors.captive import segment_captive_recording
from core.features.fahlman import (
    FahlmanMetricsConfig,
    build_fahlman_sheet,
    extract_ml_breath_features,
)
from core.models.inference import DolphinHealthClassifier

REPO_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = REPO_ROOT / "assets" / "dolphin_rf_model_breath.pkl"
ZOOMARINE_PATH = REPO_ROOT / "Summary-Mario-zoomarine.xlsx"
REAL_LABELED_CSV = Path(
    r"C:\Users\livia\Documents\Neurotechgreen\Dolphin Livia\datos_de_prueba.csv"
)


def _parse_expected_breaths_from_filename(fn: str) -> int | None:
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


@pytest.mark.skipif(
    not REAL_LABELED_CSV.exists(),
    reason="External ground-truth dataset in Dolphin Livia folder not present.",
)
def test_real_ground_truth_held_out_accuracy_and_longitudinal_sessions():
    """
    Validate `core/` against the real 39-dolphin clinical ground-truth dataset
    (`datos_de_prueba.csv`: 904,472 samples, 155 breaths, 70 sessions across 200/400/2000 Hz).
    """
    df = pd.read_csv(
        REAL_LABELED_CSV, sep=";", decimal=",", encoding="utf-8-sig", low_memory=False
    )
    clf = DolphinHealthClassifier.from_pickle(MODEL_PATH)
    test_animals = set(clf.metadata["test_animals"])

    ml_df = extract_ml_breath_features(df)
    assert len(ml_df) == 155

    out = clf.predict(ml_df, imputation_mode="model_reference")
    assert len(out.session_df) == 70

    # Verify longitudinal multi-session animals (e.g. Bella: Healthy in 2017-2018, Sick in 2020)
    bella_row = out.animal_df[out.animal_df["Animal"] == "Bella"].iloc[0]
    assert bool(bella_row["Mixed_Sessions"]) is True

    # Held-out 8 test animals (27 breaths): exact match to .pkl training benchmark (26/27 = 96.30%),
    # 100% sensitivity on Sick breaths (11/11), and 100% ROC-AUC.
    test_mask = ml_df["Animal"].isin(test_animals).to_numpy()
    y_true = ml_df.loc[test_mask, "Health"].to_numpy()
    y_pred = out.breath_df.loc[test_mask, "Predicted_Health"].to_numpy()

    breath_acc = float((y_true == y_pred).mean())
    sick_mask = y_true == "Sick"
    sick_sens = float((y_pred[sick_mask] == "Sick").mean())

    assert breath_acc == pytest.approx(26 / 27, abs=1e-6)
    assert sick_sens == 1.0


@pytest.mark.skipif(
    not REAL_LABELED_CSV.exists(),
    reason="External ground-truth dataset in Dolphin Livia folder not present.",
)
def test_raw_signal_to_fahlman_to_diagnosis_on_held_out_sessions():
    """
    Strip precomputed Fahlman columns from `datos_de_prueba.csv` and verify that
    `build_fahlman_sheet()` + `extract_ml_breath_features()` + `DolphinHealthClassifier`
    work directly on pre-segmented raw signals (`Time`, `flow`, `Volume`) across 200/400/2000 Hz.
    """
    df = pd.read_csv(
        REAL_LABELED_CSV, sep=";", decimal=",", encoding="utf-8-sig", low_memory=False
    )
    clf = DolphinHealthClassifier.from_pickle(MODEL_PATH)
    test_animals = set(clf.metadata["test_animals"])

    raw_test = df.loc[
        df["Animal"].isin(test_animals),
        [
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
        ],
    ].copy()

    recomputed = build_fahlman_sheet(
        raw_test, config=FahlmanMetricsConfig(relative_peak_volumes=True)
    )
    ml_recomp = extract_ml_breath_features(recomputed)
    out = clf.predict(ml_recomp, imputation_mode="model_reference")

    y_true = ml_recomp["Health"].to_numpy()
    y_pred = out.breath_df["Predicted_Health"].to_numpy()
    assert float((y_true == y_pred).mean()) >= 0.95
    assert float((y_pred[y_true == "Sick"] == "Sick").mean()) == 1.0


@pytest.mark.skipif(
    not ZOOMARINE_PATH.exists(),
    reason="Zoomarine workbook not present in repository root.",
)
def test_zoomarine_filename_annotated_breath_count_accuracy():
    """
    Verify that `segment_captive_recording` achieves >95% exact session breath-count match
    across the 53 Zoomarine recordings with explicit chuff counts encoded in their filenames.
    """
    zm = pd.read_excel(ZOOMARINE_PATH, sheet_name=0)
    exact = 0
    total = 0
    for fn, g in zm.groupby("File", sort=False):
        exp_n = _parse_expected_breaths_from_filename(str(fn))
        if exp_n is None:
            continue
        total += 1
        seg = segment_captive_recording(g.copy())
        det_n = int(seg["breath_id"].nunique())
        if det_n == exp_n:
            exact += 1

    assert total == 53
    assert exact / total >= 0.95
