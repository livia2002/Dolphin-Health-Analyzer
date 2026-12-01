from __future__ import annotations

from pathlib import Path
import pickle

import numpy as np
import pandas as pd
import pytest

from core.detectors.captive import segment_captive_recording
from core.features.fahlman import (
    FAHLMAN_METRIC_COLS,
    build_fahlman_sheet,
    calculate_fahlman_metrics,
    extract_ml_breath_features,
    identify_phases,
)
from core.models.inference import (
    DolphinHealthClassifier,
    MissingFeaturesError,
    ModelLoadError,
)
from core.preprocessing.signal import integrate_flow_to_volume

MODEL_PATH = Path(__file__).resolve().parents[1] / "assets" / "dolphin_rf_model_breath.pkl"


def _make_single_breath_df(
    animal: str = "Blue",
    file_name: str = "rec_1",
    volume_offset_l: float = 0.0,
    pef_ls: float = 60.0,
    pif_ls: float = 24.0,
    body_mass: float = 185.0,
    sex: str = "M",
) -> pd.DataFrame:
    t = np.linspace(0.0, 3.0, 601)  # 200 Hz
    f = np.zeros_like(t)
    exp = (t >= 0.5) & (t <= 0.8)
    insp = (t > 0.8) & (t <= 1.35)
    f[exp] = -pef_ls * np.sin(np.pi * (t[exp] - 0.5) / 0.3)
    f[insp] = pif_ls * np.sin(np.pi * (t[insp] - 0.8) / 0.55)
    v = integrate_flow_to_volume(t, f, initial=0.0) + volume_offset_l

    return pd.DataFrame(
        {
            "Time": t,
            "flow": f,
            "Volume": v,
            "Animal": animal,
            "Health": "?",
            "Body mass": body_mass,
            "Sex": sex,
            "Resp/animal": 1,
            "File": file_name,
        }
    )


def test_fahlman_vpif_and_vpef_are_invariant_to_arbitrary_volume_offset():
    df_zero = _make_single_breath_df(volume_offset_l=0.0)
    df_drifted = _make_single_breath_df(volume_offset_l=-42.5)

    t = df_zero["Time"].to_numpy()
    f = df_zero["flow"].to_numpy()
    v0 = df_zero["Volume"].to_numpy()
    vd = df_drifted["Volume"].to_numpy()

    fe0, fi0 = identify_phases(f, t, v0)
    fed, fid = identify_phases(f, t, vd)

    m0 = calculate_fahlman_metrics(t, f, v0, fe0, fi0)
    md = calculate_fahlman_metrics(t, f, vd, fed, fid)

    assert m0["Vpef"] > 0
    assert m0["Vpif"] > 0
    assert m0["Vpef"] == pytest.approx(md["Vpef"], rel=1e-9)
    assert m0["Vpif"] == pytest.approx(md["Vpif"], rel=1e-9)
    assert m0["%Vpef"] == pytest.approx((m0["Vpef"] / m0["VE"]) * 100.0, rel=1e-6)


def test_extract_ml_breath_features_produces_all_88_model_columns():
    clf = DolphinHealthClassifier.from_pickle(MODEL_PATH)
    assert len(clf.feature_columns) == 88

    rec1 = segment_captive_recording(_make_single_breath_df("Blue", "file_1"))
    rec2 = segment_captive_recording(_make_single_breath_df("Luna", "file_2", sex="F"))
    combined = pd.concat([rec1, rec2], ignore_index=True)
    only = combined[combined["breath_id"].notna()].reset_index(drop=True)

    fah = build_fahlman_sheet(only)
    assert set(FAHLMAN_METRIC_COLS).issubset(set(fah.columns))

    ml_df = extract_ml_breath_features(fah)
    assert len(ml_df) == 2
    assert list(ml_df["Breath_UID"]) == ["E1-B1", "E2-B1"]
    assert list(ml_df["File"]) == ["file_1", "file_2"]

    # Every model feature except Sex_encoded (added by encoder) must be produced directly
    expected_pre_encoded = [c for c in clf.feature_columns if c != "Sex_encoded"]
    missing = [c for c in expected_pre_encoded if c not in ml_df.columns]
    assert missing == []

    # Verify the 6 previously missing features are finite and non-zero
    restored_6 = [
        "flow_sign_changes",
        "time_positive_flow_ratio",
        "time_negative_flow_ratio",
        "PIF_PEF_ratio",
        "Ti_Te_ratio",
        "respiratory_efficiency",
    ]
    for col in restored_6:
        assert ml_df[col].notna().all(), f"{col} should not be NaN"
        assert (ml_df[col] > 0).all(), f"{col} should be strictly positive on valid breaths"


def test_strict_model_loader_rejects_missing_empty_or_invalid_pickle(tmp_path: Path):
    with pytest.raises(ModelLoadError, match="not found"):
        DolphinHealthClassifier.from_pickle(tmp_path / "does_not_exist.pkl")

    empty_pkl = tmp_path / "empty.pkl"
    empty_pkl.write_bytes(b"")
    with pytest.raises(ModelLoadError, match="empty"):
        DolphinHealthClassifier.from_pickle(empty_pkl)

    bad_pkl = tmp_path / "bad.pkl"
    bad_pkl.write_bytes(pickle.dumps({"model": None}))
    with pytest.raises(ModelLoadError, match="missing required component"):
        DolphinHealthClassifier.from_pickle(bad_pkl)


def test_strict_inference_raises_when_features_missing():
    clf = DolphinHealthClassifier.from_pickle(MODEL_PATH)
    rec = segment_captive_recording(_make_single_breath_df("Blue", "file_1"))
    fah = build_fahlman_sheet(rec[rec["breath_id"].notna()].reset_index(drop=True))
    ml_df = extract_ml_breath_features(fah).drop(columns=["PIF_PEF_ratio"])

    with pytest.raises(MissingFeaturesError, match="PIF_PEF_ratio"):
        clf.predict(ml_df, strict_features=True)


def test_batch_invariance_with_missing_values():
    """
    Predicting Dolphin A with missing Body_mass / FEF25-75 must yield bit-identical
    probabilities whether evaluated alone or alongside other dolphins.
    """
    clf = DolphinHealthClassifier.from_pickle(MODEL_PATH)
    r1 = segment_captive_recording(
        _make_single_breath_df("DolphinA", "f1", body_mass=np.nan, pef_ls=55.0)
    )
    r2 = segment_captive_recording(
        _make_single_breath_df("DolphinB", "f2", body_mass=260.0, pef_ls=95.0)
    )
    r3 = segment_captive_recording(
        _make_single_breath_df("DolphinC", "f3", body_mass=130.0, pef_ls=25.0, sex="F")
    )
    all_seg = pd.concat([r1, r2, r3], ignore_index=True)
    fah = build_fahlman_sheet(all_seg[all_seg["breath_id"].notna()].reset_index(drop=True))
    ml_all = extract_ml_breath_features(fah)
    # Force an additional NaN in a selected metric on DolphinA
    ml_all.loc[ml_all["Animal"] == "DolphinA", "FEF25-75_value"] = np.nan

    ml_solo = ml_all[ml_all["Animal"] == "DolphinA"].copy()

    out_solo = clf.predict(ml_solo, imputation_mode="model_reference")
    out_batch = clf.predict(ml_all, imputation_mode="model_reference")

    p_solo = float(out_solo.breath_df["Probability_Healthy"].iloc[0])
    p_batch = float(
        out_batch.breath_df.loc[
            out_batch.breath_df["Animal"] == "DolphinA", "Probability_Healthy"
        ].iloc[0]
    )
    assert p_solo == pytest.approx(p_batch, abs=1e-15)


def test_deterministic_50_50_breath_tie_breaking_is_permutation_invariant():
    """
    Verify 50/50 breath splits (1 Healthy, 1 Sick) resolve identically regardless
    of breath ordering, and an exact 0.50/0.50 probability tie defaults conservatively to Sick.
    """

    class _StubEncoder:
        classes_ = np.array(["F", "M"])

        def transform(self, s):
            return np.where(np.asarray(s) == "M", 1, 0)

    class _StubSelector:
        def transform(self, X):
            return np.asarray(X, dtype=float)

    class _StubModel:
        classes_ = np.array(["Healthy", "Sick"])

        def predict(self, X):
            # Row with f0 > 0 -> Healthy, else Sick
            return np.where(X[:, 0] > 0, "Healthy", "Sick")

        def predict_proba(self, X):
            p_h = X[:, 1]
            return np.column_stack([p_h, 1.0 - p_h])

    clf = DolphinHealthClassifier(
        model=_StubModel(),
        label_encoder_sex=_StubEncoder(),
        feature_columns=["f0", "f1", "Sex_encoded"],
        selected_features=["f0", "f1", "Sex_encoded"],
        selector=_StubSelector(),
    )

    # Case 1: 1 Healthy (p_h=0.60) + 1 Sick (p_h=0.20) -> mean p_sick = 0.60 > 0.40 -> Sick in ANY row order
    df_order_1 = pd.DataFrame(
        {
            "Espirometria_ID": [1, 1],
            "Respiracion_ID": [1, 2],
            "Animal": ["TieDolphin", "TieDolphin"],
            "Sex": ["M", "M"],
            "Body_mass": [180.0, 180.0],
            "f0": [1.0, -1.0],
            "f1": [0.60, 0.20],
        }
    )
    df_order_2 = df_order_1.iloc[::-1].reset_index(drop=True)

    res1 = clf.predict(df_order_1)
    res2 = clf.predict(df_order_2)
    assert res1.animal_df["Predicted_Health"].iloc[0] == "Sick"
    assert res2.animal_df["Predicted_Health"].iloc[0] == "Sick"
    assert bool(res1.animal_df["Tie_Broken"].iloc[0]) is True

    # Case 2: Exact 0.50 / 0.50 mean probability tie -> conservative clinical default = "Sick"
    df_exact_tie = pd.DataFrame(
        {
            "Espirometria_ID": [1, 1],
            "Respiracion_ID": [1, 2],
            "Animal": ["ExactTie", "ExactTie"],
            "Sex": ["F", "F"],
            "Body_mass": [180.0, 180.0],
            "f0": [1.0, -1.0],
            "f1": [0.70, 0.30],
        }
    )
    res_exact = clf.predict(df_exact_tie)
    assert res_exact.animal_df["Predicted_Health"].iloc[0] == "Sick"
