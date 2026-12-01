"""
core/models/training.py

Zero-leakage training, animal-grouped cross-validation (LeaveOneGroupOut & StratifiedGroupKFold),
and model serialization for spontaneous / beached cetacean spirometry (`Phase 2.3`).

Implements:
1. Strict `(Espirometria_ID, Respiracion_ID)` breath aggregation and strict `Animal`-level
   group splits (`LeaveOneGroupOut` and `StratifiedGroupKFold`).
2. Fahlman et al. (2025) 4-variable logistic regression (`PEF`, `T75-25VE`, `Rdec-ef`, `Vpif`,
   decision threshold `0.480`).
3. `RandomForestClassifier + SelectKBest` over the canonical 88 breath features (`rf_88`) and
   its body-mass-normalized variant (`VE/kg`, `Vi/kg`, `PEF/kg` -> `rf_88_mass_norm`).
4. Computation and serialization of real training `feature_medians` inside
   `assets/dolphin_beached_model_breath.pkl` (never modifying `assets/dolphin_rf_model_breath.pkl`).
"""

from __future__ import annotations

import pickle
import warnings
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Literal

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import LeaveOneGroupOut, StratifiedGroupKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler

from core.detectors.beached import BeachedDetectorConfig, segment_beached_workbook
from core.features.fahlman import (
    BEACHED_FAHLMAN_CONFIG,
    RESPIRATORY_METRICS,
    build_fahlman_sheet,
    extract_ml_breath_features,
)

PROTECTED_CAPTIVE_MODEL_NAME = "dolphin_rf_model_breath.pkl"
DEFAULT_BEACHED_MODEL_PATH = Path("assets/dolphin_beached_model_breath.pkl")

FAHLMAN_2025_THRESHOLD: float = 0.480
FAHLMAN_2025_FEATURES: tuple[str, ...] = (
    "PEF_value",
    "T75-25VE_value",
    "Rdec-ef_value",
    "Vpif_value",
)
FAHLMAN_2025_RAW_TO_ML: dict[str, str] = {
    "PEF": "PEF_value",
    "T75-25VE": "T75-25VE_value",
    "Rdec-ef": "Rdec-ef_value",
    "Vpif": "Vpif_value",
}

BASE_88_FEATURES: list[str] = [
    "Body_mass",
    "Sex",
    "Herzios",
    "breath_duration",
    "n_measurements",
    "flow_sign_changes",
    "time_positive_flow_ratio",
    "time_negative_flow_ratio",
    "Volume_mean",
    "Volume_std",
    "Volume_min",
    "Volume_max",
    "Volume_25",
    "Volume_75",
    "Volume_range",
    "Volume_cv",
    "flow_mean",
    "flow_std",
    "flow_min",
    "flow_max",
    "flow_25",
    "flow_75",
    "flow_range",
    "flow_cv",
    *[
        f"{metric}_{suffix}"
        for metric in RESPIRATORY_METRICS
        for suffix in ("value", "available", "consistency")
    ],
    "Vi_VE_ratio",
    "PIF_PEF_ratio",
    "Ti_Te_ratio",
    "respiratory_efficiency",
]

MASS_NORMALIZED_FEATURES: list[str] = ["VE/kg", "Vi/kg", "PEF/kg"]
MASS_NORM_91_FEATURES: list[str] = [*BASE_88_FEATURES, *MASS_NORMALIZED_FEATURES]

_NEGATIVE_HEALTH_TOKENS = {"healthy", "sano", "normal", "control", "0", "false", "no"}
_POSITIVE_HEALTH_TOKENS = {
    "unhealthy",
    "sick",
    "enfermo",
    "diseased",
    "abnormal",
    "compromised",
    "beached",
    "stranded",
    "varado",
    "1",
    "true",
    "yes",
}

RFVariant = Literal["rf_88", "rf_88_mass_norm"]


@dataclass(frozen=True)
class BenchmarkOutputs:
    """Structured results from strict animal-level cross-validation."""

    metrics_df: pd.DataFrame
    per_animal_df: pd.DataFrame
    oof_predictions_df: pd.DataFrame
    feature_importance_df: pd.DataFrame
    calibrated_thresholds: dict[str, list[float]] | None = None


# ---------------------------------------------------------------------------
# 1. Dataset ingestion, strict (Espirometria_ID, Respiracion_ID) grouping,
#    and mass-normalized feature derivation
# ---------------------------------------------------------------------------


def load_beached_workbook(excel_path: str | Path) -> pd.DataFrame:
    """Load the time-series sheet from a beached spirometry Excel workbook."""
    path = Path(excel_path)
    if not path.exists():
        raise FileNotFoundError(f"Beached spirometry workbook not found: {path}")

    with pd.ExcelFile(path) as xls:
        chosen_sheet: str | int = xls.sheet_names[0]
        for sheet in xls.sheet_names:
            preview = pd.read_excel(xls, sheet_name=sheet, nrows=5)
            cols_lower = {str(c).strip().lower() for c in preview.columns}
            if "flow" in cols_lower and ("time" in cols_lower or "time2" in cols_lower):
                chosen_sheet = sheet
                break
        return pd.read_excel(xls, sheet_name=chosen_sheet)


def add_mass_normalized_features(df_features: pd.DataFrame) -> pd.DataFrame:
    """
    Append body-mass-normalized respiratory features (`VE/kg`, `Vi/kg`, `PEF/kg`)
    without leaking statistics across rows. Rows missing valid `Body_mass > 0` get `NaN`
    and are imputed exclusively from training-fold medians.
    """
    out = df_features.copy()
    mass = (
        pd.to_numeric(out["Body_mass"], errors="coerce")
        if "Body_mass" in out.columns
        else pd.Series(np.nan, index=out.index, dtype=float)
    )
    valid_mass = mass.notna() & (mass > 0.0)

    for out_col, src_col, use_abs in (
        ("VE/kg", "VE_value", False),
        ("Vi/kg", "Vi_value", False),
        ("PEF/kg", "PEF_value", True),
    ):
        if src_col in out.columns:
            vals = pd.to_numeric(out[src_col], errors="coerce")
            if use_abs:
                vals = vals.abs()
            out[out_col] = np.where(valid_mass & vals.notna(), vals / mass, np.nan)
        else:
            out[out_col] = np.nan

    return out


def prepare_beached_breath_dataset(
    df_raw: pd.DataFrame,
    *,
    detector_config: BeachedDetectorConfig | None = None,
    canonicalize_animals: bool = True,
    drop_exact_duplicates: bool = True,
    split_concatenated_breaths: bool = True,
    exclude_quality_flags: tuple[str, ...] = (),
) -> pd.DataFrame:
    """
    Convert raw or pre-segmented beach spirometry data into a strictly deduplicated
    1-row-per-`(Espirometria_ID, Respiracion_ID)` breath table with all 88 base features
    plus `VE/kg`, `Vi/kg`, and `PEF/kg`.
    """
    already_tabular = (
        all(col in df_raw.columns for col in ("Espirometria_ID", "Respiracion_ID", "Animal"))
        and all(col in df_raw.columns for col in BASE_88_FEATURES)
        and not df_raw.duplicated(subset=["Espirometria_ID", "Respiracion_ID"]).any()
    )

    if already_tabular:
        df_breaths = add_mass_normalized_features(df_raw.copy())
    else:
        cfg = detector_config or BeachedDetectorConfig()
        df_seg = segment_beached_workbook(
            df_raw,
            config=cfg,
            canonicalize_animals=canonicalize_animals,
            drop_exact_duplicates=drop_exact_duplicates,
            split_concatenated_breaths=split_concatenated_breaths,
        )
        df_seg_valid = df_seg[df_seg["breath_id"].notna()].copy()
        if df_seg_valid.empty:
            raise ValueError("No valid segmented breaths produced from input DataFrame.")

        if "Respiracion_ID" not in df_seg_valid.columns:
            df_seg_valid["Respiracion_ID"] = df_seg_valid["breath_id"].astype(int)

        df_fahlman = build_fahlman_sheet(df_seg_valid, config=BEACHED_FAHLMAN_CONFIG)

        # Preserve any clinical/QC metadata columns per (Espirometria_ID, Respiracion_ID)
        meta_candidates = [
            "Animal",
            "Health",
            "Body_mass",
            "Body mass",
            "Sex",
            "quality_flag",
            "leak_ratio",
            "clinical_warning",
            "Site",
            "Age",
            "Test_Year",
            "Test_Month",
            "is_duplicate_breath",
        ]
        missing_meta = [
            c
            for c in meta_candidates
            if c in df_seg_valid.columns and c not in df_fahlman.columns
        ]
        if missing_meta:
            meta_lut = (
                df_seg_valid[["Espirometria_ID", "Respiracion_ID", *missing_meta]]
                .drop_duplicates(subset=["Espirometria_ID", "Respiracion_ID"])
                .copy()
            )
            df_fahlman = df_fahlman.merge(
                meta_lut,
                on=["Espirometria_ID", "Respiracion_ID"],
                how="left",
            )

        df_breaths = extract_ml_breath_features(df_fahlman)
        df_breaths = add_mass_normalized_features(df_breaths)

    if df_breaths.duplicated(subset=["Espirometria_ID", "Respiracion_ID"]).any():
        raise AssertionError(
            "Strict grouping violation: duplicate (Espirometria_ID, Respiracion_ID) rows detected."
        )

    if "is_duplicate_breath" in df_breaths.columns and drop_exact_duplicates:
        dup_mask = df_breaths["is_duplicate_breath"].fillna(False).astype(bool)
        df_breaths = df_breaths.loc[~dup_mask].copy()

    if exclude_quality_flags and "quality_flag" in df_breaths.columns:
        banned = set(exclude_quality_flags)
        keep_qc = ~df_breaths["quality_flag"].fillna("OK").astype(str).apply(
            lambda flags: bool(set(flags.split("|")) & banned)
        )
        df_breaths = df_breaths.loc[keep_qc].copy()

    df_breaths["Animal"] = df_breaths["Animal"].astype(str).str.strip()
    df_breaths = df_breaths[
        df_breaths["Animal"].notna() & (df_breaths["Animal"] != "") & (df_breaths["Animal"] != "nan")
    ].copy()

    if "Health" in df_breaths.columns:
        health_clean = df_breaths["Health"].astype(str).str.strip()
        valid_health = (
            df_breaths["Health"].notna()
            & (health_clean != "")
            & (~health_clean.str.lower().isin({"unknown", "nan", "none", "na"}))
        )
        df_breaths = df_breaths.loc[valid_health].copy()

    return df_breaths.reset_index(drop=True)


def encode_binary_health_target(
    health_series: pd.Series,
) -> tuple[np.ndarray, LabelEncoder, str, str]:
    """
    Encode `Health` into binary `{0: negative/healthy, 1: positive/unhealthy}` and
    return `(y_binary, label_encoder_health, negative_label, positive_label)`.
    """
    cleaned = health_series.astype(str).str.strip()
    unique_labels = list(dict.fromkeys(cleaned))
    if len(unique_labels) != 2:
        raise ValueError(
            f"Binary classification requires exactly 2 Health classes; got {unique_labels}."
        )

    neg_label: str | None = None
    pos_label: str | None = None
    for lbl in unique_labels:
        low = lbl.lower()
        if low in _NEGATIVE_HEALTH_TOKENS:
            neg_label = lbl
        elif low in _POSITIVE_HEALTH_TOKENS:
            pos_label = lbl

    if neg_label is None or pos_label is None or neg_label == pos_label:
        sorted_lbls = sorted(unique_labels)
        neg_label, pos_label = sorted_lbls[0], sorted_lbls[1]

    le_health = LabelEncoder()
    le_health.classes_ = np.array([neg_label, pos_label], dtype=object)
    y = le_health.transform(cleaned).astype(int)
    return y, le_health, neg_label, pos_label


# ---------------------------------------------------------------------------
# 2. Strict Animal-level Cross-Validation Splitters (Zero Data Leakage)
# ---------------------------------------------------------------------------


def iter_loao_splits(
    X: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield `(train_idx, test_idx)` using `LeaveOneGroupOut` with strict animal disjointness."""
    logo = LeaveOneGroupOut()
    grp_arr = np.asarray(groups, dtype=str)
    for train_idx, test_idx in logo.split(X, y, groups=grp_arr):
        if not set(grp_arr[train_idx]).isdisjoint(set(grp_arr[test_idx])):
            raise AssertionError("Data leakage detected in LeaveOneGroupOut split.")
        yield train_idx, test_idx


def iter_stratified_group_splits(
    X: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
    *,
    n_splits: int = 5,
    shuffle: bool = True,
    random_state: int = 42,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield `(train_idx, test_idx)` using `StratifiedGroupKFold` with strict animal disjointness."""
    grp_arr = np.asarray(groups, dtype=str)
    y_arr = np.asarray(y, dtype=int)

    animals_per_class = [
        len(set(grp_arr[y_arr == cls_val])) for cls_val in np.unique(y_arr)
    ]
    effective_splits = max(2, min(n_splits, *animals_per_class))
    sgkf = StratifiedGroupKFold(
        n_splits=effective_splits,
        shuffle=shuffle,
        random_state=random_state if shuffle else None,
    )
    for train_idx, test_idx in sgkf.split(X, y_arr, groups=grp_arr):
        if not set(grp_arr[train_idx]).isdisjoint(set(grp_arr[test_idx])):
            raise AssertionError("Data leakage detected in StratifiedGroupKFold split.")
        yield train_idx, test_idx


# ---------------------------------------------------------------------------
# 3. Fold-isolated imputation & categorical encoding helpers
# ---------------------------------------------------------------------------


def _fit_sex_encoder(sex_series: pd.Series) -> LabelEncoder:
    cleaned = sex_series.fillna("Unknown").astype(str).str.strip()
    cleaned = cleaned.replace({"": "Unknown", "nan": "Unknown", "None": "Unknown"})
    vocab = sorted(set(cleaned.tolist()) | {"Unknown"})
    le = LabelEncoder()
    le.fit(vocab)
    return le


def _transform_sex_safe(le: LabelEncoder, sex_series: pd.Series) -> np.ndarray:
    cleaned = sex_series.fillna("Unknown").astype(str).str.strip()
    cleaned = cleaned.replace({"": "Unknown", "nan": "Unknown", "None": "Unknown"})
    known = set(le.classes_.tolist())
    fallback = "Unknown" if "Unknown" in known else str(le.classes_[0])
    mapped = cleaned.where(cleaned.isin(known), fallback)
    return le.transform(mapped).astype(float)


def compute_training_medians(
    df_train_encoded: pd.DataFrame,
    feature_columns: list[str] | tuple[str, ...],
) -> dict[str, float]:
    """Compute real finite per-feature medians strictly on the training partition."""
    medians: dict[str, float] = {}
    for col in feature_columns:
        if col in df_train_encoded.columns:
            vals = pd.to_numeric(df_train_encoded[col], errors="coerce")
            med = float(vals.median()) if vals.notna().any() else 0.0
            medians[col] = med if np.isfinite(med) else 0.0
        else:
            medians[col] = 0.0
    return medians


def apply_training_imputation(
    df_encoded: pd.DataFrame,
    feature_columns: list[str] | tuple[str, ...],
    feature_medians: dict[str, float],
) -> pd.DataFrame:
    """Impute missing/infinite feature values using precomputed training `feature_medians`."""
    mat = pd.DataFrame(index=df_encoded.index)
    for col in feature_columns:
        fill_val = float(feature_medians.get(col, 0.0))
        if col in df_encoded.columns:
            s = pd.to_numeric(df_encoded[col], errors="coerce")
            s = s.replace([np.inf, -np.inf], np.nan).fillna(fill_val)
            mat[col] = s.astype(float)
        else:
            mat[col] = fill_val
    return mat


# ---------------------------------------------------------------------------
# 4. Models:
#    (a) Fahlman et al. (2025) 4-variable Logistic Equation (threshold = 0.480)
#    (b) RandomForestClassifier + SelectKBest (88 vars & mass-normalized 91 vars)
# ---------------------------------------------------------------------------


class Fahlman2025LogisticModel:
    """
    Fahlman et al. (2025) 4-predictor logistic model (`PEF`, `T75-25VE`, `Rdec-ef`, `Vpif`)
    evaluated at probability threshold `0.480`.

    Supports both zero-leakage GLM fitting on training folds (`fixed_coefficients=None`)
    and fixed published coefficients (`fixed_coefficients` + `fixed_intercept`).
    """

    def __init__(
        self,
        *,
        threshold: float = FAHLMAN_2025_THRESHOLD,
        fixed_coefficients: dict[str, float] | None = None,
        fixed_intercept: float | None = None,
        c_reg: float = 1e4,
        random_state: int = 42,
    ) -> None:
        self.threshold = float(threshold)
        self.fixed_coefficients = fixed_coefficients
        self.fixed_intercept = fixed_intercept
        self.c_reg = float(c_reg)
        self.random_state = int(random_state)

        self.feature_columns: list[str] = list(FAHLMAN_2025_FEATURES)
        self.feature_medians_: dict[str, float] = {}
        self.scaler_: StandardScaler | None = None
        self.clf_: LogisticRegression | None = None
        self.coefficients_: dict[str, float] = {}
        self.std_coefficients_: dict[str, float] = {}
        self.intercept_: float = 0.0

    @staticmethod
    def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        for raw_name, ml_name in FAHLMAN_2025_RAW_TO_ML.items():
            if ml_name not in out.columns and raw_name in out.columns:
                out[ml_name] = out[raw_name]
        return out

    def fit(self, X_train: pd.DataFrame, y_train: np.ndarray) -> "Fahlman2025LogisticModel":
        norm_df = self._normalize_columns(X_train)
        self.feature_medians_ = compute_training_medians(norm_df, self.feature_columns)
        X_imp = apply_training_imputation(
            norm_df, self.feature_columns, self.feature_medians_
        )

        if self.fixed_coefficients is not None and self.fixed_intercept is not None:
            self.coefficients_ = {
                col: float(self.fixed_coefficients.get(col, 0.0))
                for col in self.feature_columns
            }
            stds = X_imp.std(ddof=0).replace(0.0, 1.0)
            self.std_coefficients_ = {
                col: float(self.coefficients_[col] * stds[col])
                for col in self.feature_columns
            }
            self.intercept_ = float(self.fixed_intercept)
            return self

        self.scaler_ = StandardScaler()
        X_scaled = self.scaler_.fit_transform(X_imp.to_numpy(dtype=float))

        self.clf_ = LogisticRegression(
            C=self.c_reg,
            max_iter=5000,
            solver="lbfgs",
            random_state=self.random_state,
        )
        self.clf_.fit(X_scaled, np.asarray(y_train, dtype=int))

        std_coefs = self.clf_.coef_.ravel()
        scales = np.where(self.scaler_.scale_ > 0, self.scaler_.scale_, 1.0)
        raw_coefs = std_coefs / scales
        raw_intercept = float(
            self.clf_.intercept_[0] - np.sum(std_coefs * self.scaler_.mean_ / scales)
        )

        self.std_coefficients_ = {
            col: float(std_coefs[i]) for i, col in enumerate(self.feature_columns)
        }
        self.coefficients_ = {
            col: float(raw_coefs[i]) for i, col in enumerate(self.feature_columns)
        }
        self.intercept_ = raw_intercept
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        norm_df = self._normalize_columns(X)
        X_imp = apply_training_imputation(
            norm_df, self.feature_columns, self.feature_medians_
        )
        arr = X_imp.to_numpy(dtype=float)

        if self.clf_ is not None and self.scaler_ is not None:
            return self.clf_.predict_proba(self.scaler_.transform(arr))

        beta = np.array([self.coefficients_[c] for c in self.feature_columns], dtype=float)
        logits = self.intercept_ + arr @ beta
        p_pos = np.clip(expit(logits), 0.0, 1.0)
        return np.column_stack([1.0 - p_pos, p_pos])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        probs = self.predict_proba(X)[:, 1]
        return (probs >= self.threshold).astype(int)

    def to_serializable_dict(self) -> dict[str, Any]:
        return {
            "model_type": "fahlman_2025_logistic",
            "feature_columns": list(self.feature_columns),
            "feature_medians": dict(self.feature_medians_),
            "coefficients": dict(self.coefficients_),
            "std_coefficients": dict(self.std_coefficients_),
            "intercept": float(self.intercept_),
            "threshold": float(self.threshold),
            "scaler": self.scaler_,
            "classifier": self.clf_,
        }


class BeachedRFPipeline:
    """
    Fold-isolated `LabelEncoder(Sex) -> Training Medians -> StandardScaler -> SelectKBest -> RandomForestClassifier`
    supporting both `rf_88` (88 base features) and `rf_88_mass_norm` (+ `VE/kg`, `Vi/kg`, `PEF/kg`).
    """

    def __init__(
        self,
        *,
        variant: RFVariant = "rf_88",
        k_features: int = 25,
        n_estimators: int = 300,
        max_depth: int | None = None,
        min_samples_leaf: int = 2,
        threshold: float = 0.50,
        random_state: int = 42,
    ) -> None:
        self.variant: RFVariant = variant
        self.k_features = int(k_features)
        self.n_estimators = int(n_estimators)
        self.max_depth = max_depth
        self.min_samples_leaf = int(min_samples_leaf)
        self.threshold = float(threshold)
        self.random_state = int(random_state)

        self.feature_columns: list[str] = (
            list(MASS_NORM_91_FEATURES)
            if variant == "rf_88_mass_norm"
            else list(BASE_88_FEATURES)
        )
        self.label_encoder_sex_: LabelEncoder | None = None
        self.feature_medians_: dict[str, float] = {}
        self.scaler_: StandardScaler | None = None
        self.selector_: SelectKBest | None = None
        self.model_: RandomForestClassifier | None = None
        self.selected_features_: list[str] = []

    def _prepare_encoded_df(self, X: pd.DataFrame, *, fit_sex: bool) -> pd.DataFrame:
        work = (
            add_mass_normalized_features(X)
            if self.variant == "rf_88_mass_norm" and "VE/kg" not in X.columns
            else X.copy()
        )
        sex_col = (
            work["Sex"]
            if "Sex" in work.columns
            else pd.Series("Unknown", index=work.index)
        )
        if fit_sex:
            self.label_encoder_sex_ = _fit_sex_encoder(sex_col)
        if self.label_encoder_sex_ is None:
            raise RuntimeError("BeachedRFPipeline must be fitted before transform.")
        work["Sex"] = _transform_sex_safe(self.label_encoder_sex_, sex_col)
        return work

    def fit(self, X_train: pd.DataFrame, y_train: np.ndarray) -> "BeachedRFPipeline":
        encoded = self._prepare_encoded_df(X_train, fit_sex=True)
        self.feature_medians_ = compute_training_medians(encoded, self.feature_columns)
        X_imp = apply_training_imputation(
            encoded, self.feature_columns, self.feature_medians_
        )

        self.scaler_ = StandardScaler()
        X_scaled = self.scaler_.fit_transform(X_imp.to_numpy(dtype=float))

        effective_k = min(self.k_features, len(self.feature_columns))
        self.selector_ = SelectKBest(score_func=f_classif, k=effective_k)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=UserWarning)
            warnings.simplefilter("ignore", category=RuntimeWarning)
            X_sel = self.selector_.fit_transform(X_scaled, np.asarray(y_train, dtype=int))

        support_mask = self.selector_.get_support()
        self.selected_features_ = [
            col for col, keep in zip(self.feature_columns, support_mask) if keep
        ]

        self.model_ = RandomForestClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf,
            class_weight="balanced",
            random_state=self.random_state,
            n_jobs=1,
        )
        self.model_.fit(X_sel, np.asarray(y_train, dtype=int))
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if self.scaler_ is None or self.selector_ is None or self.model_ is None:
            raise RuntimeError("BeachedRFPipeline is not fitted.")
        encoded = self._prepare_encoded_df(X, fit_sex=False)
        X_imp = apply_training_imputation(
            encoded, self.feature_columns, self.feature_medians_
        )
        X_scaled = self.scaler_.transform(X_imp.to_numpy(dtype=float))
        X_sel = self.selector_.transform(X_scaled)
        return self.model_.predict_proba(X_sel)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        probs = self.predict_proba(X)[:, 1]
        return (probs >= self.threshold).astype(int)

    def get_feature_importance_vector(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return `(rf_importances_full, anova_f_scores, selected_mask)` across `feature_columns`."""
        if self.selector_ is None or self.model_ is None:
            raise RuntimeError("BeachedRFPipeline is not fitted.")
        n_feat = len(self.feature_columns)
        mask = self.selector_.get_support()
        f_scores = np.nan_to_num(self.selector_.scores_, nan=0.0, posinf=0.0, neginf=0.0)
        rf_full = np.zeros(n_feat, dtype=float)
        rf_full[mask] = self.model_.feature_importances_
        return rf_full, f_scores, mask.astype(float)


# ---------------------------------------------------------------------------
# 5. Clinical Evaluation Metrics & LOAO / StratifiedGroupKFold Benchmarks
# ---------------------------------------------------------------------------


def find_optimal_youden_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
) -> float:
    """
    Find probability threshold tau* in (0, 1) maximizing Youden's J / TSS
    (Sensitivity + Specificity - 1) on inner out-of-fold probabilities.
    """
    yt = np.asarray(y_true, dtype=int)
    yp = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    if len(np.unique(yt)) < 2:
        return 0.500

    uniq = np.unique(yp)
    if len(uniq) < 2:
        return 0.500

    candidates = np.clip(0.5 * (uniq[:-1] + uniq[1:]), 0.01, 0.99)
    pos_mask = yt == 1
    neg_mask = yt == 0
    n_pos = int(np.sum(pos_mask))
    n_neg = int(np.sum(neg_mask))

    pred_mat = yp[:, None] >= candidates[None, :]
    sens = np.sum(pred_mat[pos_mask, :], axis=0) / n_pos
    spec = np.sum(~pred_mat[neg_mask, :], axis=0) / n_neg
    tss = sens + spec - 1.0

    max_tss = float(np.max(tss))
    best_idxs = np.where(np.isclose(tss, max_tss, atol=1e-12))[0]
    best_idx = min(
        best_idxs,
        key=lambda idx: (
            abs(float(sens[idx] - spec[idx])),
            abs(float(candidates[idx] - 0.500)),
        ),
    )
    return float(candidates[best_idx])


def _calibrate_rf_threshold_inner_sgkf(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    groups_train: np.ndarray,
    *,
    variant: RFVariant,
    k_features: int,
    n_estimators: int,
    inner_splits: int = 5,
    random_state: int = 42,
) -> float:
    """
    Obtain inner OOF probabilities strictly within `X_train` via `StratifiedGroupKFold(n_splits=5)`
    grouped by `Animal` and return tau* maximizing Youden's J / TSS.
    """
    inner_oof = np.full(len(X_train), np.nan, dtype=float)
    for in_tr_idx, in_val_idx in iter_stratified_group_splits(
        X_train,
        y_train,
        groups_train,
        n_splits=inner_splits,
        shuffle=True,
        random_state=random_state,
    ):
        inner_model = BeachedRFPipeline(
            variant=variant,
            k_features=k_features,
            n_estimators=n_estimators,
            random_state=random_state,
        ).fit(X_train.iloc[in_tr_idx], y_train[in_tr_idx])
        inner_oof[in_val_idx] = inner_model.predict_proba(X_train.iloc[in_val_idx])[:, 1]

    return find_optimal_youden_threshold(y_train, inner_oof)


def compute_binary_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    threshold: float,
    y_pred: np.ndarray | None = None,
) -> dict[str, float]:
    """
    Compute clinical binary metrics:
    `Accuracy`, `Balanced_Accuracy`, `Sensitivity`, `Specificity`, `TSS`, `ROC_AUC`, `Brier_Score`.
    """
    yt = np.asarray(y_true, dtype=int)
    yp = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    yhat = (
        np.asarray(y_pred, dtype=int)
        if y_pred is not None
        else (yp >= threshold).astype(int)
    )

    tn, fp, fn, tp = confusion_matrix(yt, yhat, labels=[0, 1]).ravel()
    sens = float(tp / (tp + fn)) if (tp + fn) > 0 else np.nan
    spec = float(tn / (tn + fp)) if (tn + fp) > 0 else np.nan
    bal_acc = (
        float(0.5 * (sens + spec))
        if np.isfinite(sens) and np.isfinite(spec)
        else np.nan
    )
    tss = (
        float(sens + spec - 1.0)
        if np.isfinite(sens) and np.isfinite(spec)
        else np.nan
    )
    roc_auc = (
        float(roc_auc_score(yt, yp)) if len(np.unique(yt)) == 2 else np.nan
    )
    brier = float(brier_score_loss(yt, yp))

    return {
        "N": int(len(yt)),
        "Threshold": round(float(threshold), 4),
        "Accuracy": round(float(accuracy_score(yt, yhat)), 4),
        "Balanced_Accuracy": round(bal_acc, 4) if np.isfinite(bal_acc) else np.nan,
        "Sensitivity": round(sens, 4) if np.isfinite(sens) else np.nan,
        "Specificity": round(spec, 4) if np.isfinite(spec) else np.nan,
        "TSS": round(tss, 4) if np.isfinite(tss) else np.nan,
        "ROC_AUC": round(roc_auc, 4) if np.isfinite(roc_auc) else np.nan,
        "Brier_Score": round(brier, 4),
        "TP": int(tp),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
    }


def _evaluate_cv_scheme(
    df_breaths: pd.DataFrame,
    *,
    scheme: Literal["LOAO", "StratifiedGroupKFold"],
    k_features: int = 25,
    n_estimators: int = 300,
    n_splits: int = 5,
    calibrate_nested_youden: bool = False,
    inner_splits: int = 5,
    random_state: int = 42,
) -> BenchmarkOutputs:
    y, _, neg_lbl, pos_lbl = encode_binary_health_target(df_breaths["Health"])
    groups = df_breaths["Animal"].astype(str).str.strip().to_numpy()

    model_specs: list[tuple[str, float]] = [
        ("fahlman_2025_logistic", FAHLMAN_2025_THRESHOLD),
        ("rf_88_features", 0.500),
        ("rf_88_mass_normalized", 0.500),
    ]

    oof_probs: dict[str, np.ndarray] = {
        name: np.full(len(df_breaths), np.nan, dtype=float) for name, _ in model_specs
    }
    oof_nested_tau: dict[str, np.ndarray] = {
        "rf_88_features": np.full(len(df_breaths), np.nan, dtype=float),
        "rf_88_mass_normalized": np.full(len(df_breaths), np.nan, dtype=float),
    }
    calibrated_taus: dict[str, list[float]] = {
        "rf_88": [],
        "rf_88_mass_norm": [],
    }
    oof_fold_id = np.full(len(df_breaths), -1, dtype=int)

    fahlman_coefs_folds: list[np.ndarray] = []
    fahlman_std_coefs_folds: list[np.ndarray] = []

    rf88_imp_folds: list[np.ndarray] = []
    rf88_f_folds: list[np.ndarray] = []
    rf88_sel_folds: list[np.ndarray] = []

    rf91_imp_folds: list[np.ndarray] = []
    rf91_f_folds: list[np.ndarray] = []
    rf91_sel_folds: list[np.ndarray] = []

    split_iter = (
        iter_loao_splits(df_breaths, y, groups)
        if scheme == "LOAO"
        else iter_stratified_group_splits(
            df_breaths, y, groups, n_splits=n_splits, random_state=random_state
        )
    )

    for fold_idx, (train_idx, test_idx) in enumerate(split_iter):
        X_tr = df_breaths.iloc[train_idx]
        y_tr = y[train_idx]
        groups_tr = groups[train_idx]
        X_te = df_breaths.iloc[test_idx]
        oof_fold_id[test_idx] = fold_idx

        # (a) Fahlman et al. (2025) logistic equation (PEF, T75-25VE, Rdec-ef, Vpif; thr=0.480)
        m_fahlman = Fahlman2025LogisticModel(
            threshold=FAHLMAN_2025_THRESHOLD, random_state=random_state
        ).fit(X_tr, y_tr)
        oof_probs["fahlman_2025_logistic"][test_idx] = m_fahlman.predict_proba(X_te)[:, 1]
        fahlman_coefs_folds.append(
            np.array([m_fahlman.coefficients_[c] for c in FAHLMAN_2025_FEATURES])
        )
        fahlman_std_coefs_folds.append(
            np.array([m_fahlman.std_coefficients_[c] for c in FAHLMAN_2025_FEATURES])
        )

        # (b.1) RandomForest + SelectKBest over the 88 base variables
        m_rf88 = BeachedRFPipeline(
            variant="rf_88",
            k_features=k_features,
            n_estimators=n_estimators,
            random_state=random_state,
        ).fit(X_tr, y_tr)
        oof_probs["rf_88_features"][test_idx] = m_rf88.predict_proba(X_te)[:, 1]
        imp88, f88, sel88 = m_rf88.get_feature_importance_vector()
        rf88_imp_folds.append(imp88)
        rf88_f_folds.append(f88)
        rf88_sel_folds.append(sel88)

        # (b.2) RandomForest + SelectKBest mass-normalized variant (VE/kg, Vi/kg, PEF/kg)
        m_rf91 = BeachedRFPipeline(
            variant="rf_88_mass_norm",
            k_features=k_features,
            n_estimators=n_estimators,
            random_state=random_state,
        ).fit(X_tr, y_tr)
        oof_probs["rf_88_mass_normalized"][test_idx] = m_rf91.predict_proba(X_te)[:, 1]
        imp91, f91, sel91 = m_rf91.get_feature_importance_vector()
        rf91_imp_folds.append(imp91)
        rf91_f_folds.append(f91)
        rf91_sel_folds.append(sel91)

        if calibrate_nested_youden:
            tau_88 = _calibrate_rf_threshold_inner_sgkf(
                X_tr,
                y_tr,
                groups_tr,
                variant="rf_88",
                k_features=k_features,
                n_estimators=n_estimators,
                inner_splits=inner_splits,
                random_state=random_state,
            )
            tau_91 = _calibrate_rf_threshold_inner_sgkf(
                X_tr,
                y_tr,
                groups_tr,
                variant="rf_88_mass_norm",
                k_features=k_features,
                n_estimators=n_estimators,
                inner_splits=inner_splits,
                random_state=random_state,
            )
            oof_nested_tau["rf_88_features"][test_idx] = tau_88
            oof_nested_tau["rf_88_mass_normalized"][test_idx] = tau_91
            calibrated_taus["rf_88"].append(tau_88)
            calibrated_taus["rf_88_mass_norm"].append(tau_91)

    # Build breath-level OOF predictions table
    oof_df = df_breaths[
        [
            c
            for c in (
                "Espirometria_ID",
                "Respiracion_ID",
                "Breath_UID",
                "Animal",
                "Health",
                "Body_mass",
                "quality_flag",
            )
            if c in df_breaths.columns
        ]
    ].copy()
    oof_df["CV_Scheme"] = scheme
    oof_df["Fold_ID"] = oof_fold_id
    oof_df["y_true"] = y

    metrics_rows: list[dict[str, Any]] = []
    per_animal_rows: list[dict[str, Any]] = []

    def _record_eval_mode(
        model_name: str,
        thr_strategy: str,
        probs: np.ndarray,
        thr_vec: np.ndarray,
        thr_summary: float,
    ) -> None:
        preds = (probs >= thr_vec).astype(int)
        breath_m = compute_binary_metrics(
            y, probs, threshold=thr_summary, y_pred=preds
        )
        metrics_rows.append(
            {
                "CV_Scheme": scheme,
                "Evaluation_Level": "Breath_OOF",
                "Model": model_name,
                "Threshold_Strategy": thr_strategy,
                "Negative_Class": neg_lbl,
                "Positive_Class": pos_lbl,
                **breath_m,
            }
        )

        anim_df = pd.DataFrame(
            {
                "Animal": groups,
                "y_true": y,
                "prob": probs,
                "pred": preds,
                "tau": thr_vec,
            }
        )
        anim_agg_true: list[int] = []
        anim_agg_prob: list[float] = []
        anim_agg_pred: list[int] = []
        for animal_id, sub in anim_df.groupby("Animal", sort=False):
            y_anim = int(round(float(sub["y_true"].mean())))
            mean_p = float(sub["prob"].mean())
            tau_anim = float(sub["tau"].iloc[0])
            pred_anim = int(mean_p >= tau_anim)
            anim_agg_true.append(y_anim)
            anim_agg_prob.append(mean_p)
            anim_agg_pred.append(pred_anim)
            per_animal_rows.append(
                {
                    "CV_Scheme": scheme,
                    "Model": model_name,
                    "Threshold_Strategy": thr_strategy,
                    "Threshold_Applied": round(tau_anim, 4),
                    "Animal": animal_id,
                    "True_Health": pos_lbl if y_anim == 1 else neg_lbl,
                    "y_true": y_anim,
                    "N_Breaths": int(len(sub)),
                    "Mean_Prob": round(mean_p, 4),
                    "Animal_Pred": pred_anim,
                    "Breath_Accuracy": round(
                        float((sub["pred"] == sub["y_true"]).mean()), 4
                    ),
                    "Brier_Score": round(
                        float(brier_score_loss(sub["y_true"], sub["prob"])), 4
                    ),
                }
            )

        animal_m = compute_binary_metrics(
            np.array(anim_agg_true),
            np.array(anim_agg_prob),
            threshold=thr_summary,
            y_pred=np.array(anim_agg_pred),
        )
        metrics_rows.append(
            {
                "CV_Scheme": scheme,
                "Evaluation_Level": "Animal_Aggregated",
                "Model": model_name,
                "Threshold_Strategy": thr_strategy,
                "Negative_Class": neg_lbl,
                "Positive_Class": pos_lbl,
                **animal_m,
            }
        )

    for model_name, thr in model_specs:
        probs = oof_probs[model_name]
        oof_df[f"{model_name}_prob"] = np.round(probs, 6)
        oof_df[f"{model_name}_pred"] = (probs >= thr).astype(int)

        base_strategy = (
            "0.480" if model_name == "fahlman_2025_logistic" else "0.500"
        )
        _record_eval_mode(
            model_name,
            base_strategy,
            probs,
            np.full(len(df_breaths), thr, dtype=float),
            thr,
        )

        if calibrate_nested_youden and model_name in oof_nested_tau:
            tau_vec = oof_nested_tau[model_name]
            var_key = (
                "rf_88" if model_name == "rf_88_features" else "rf_88_mass_norm"
            )
            med_tau = float(np.median(calibrated_taus[var_key]))
            oof_df[f"{model_name}_tau_youden"] = np.round(tau_vec, 6)
            oof_df[f"{model_name}_pred_youden"] = (probs >= tau_vec).astype(int)
            _record_eval_mode(
                model_name,
                "youden_nested",
                probs,
                tau_vec,
                med_tau,
            )

    # Assemble feature importances across folds
    imp_rows: list[dict[str, Any]] = []
    f_raw_arr = np.vstack(fahlman_coefs_folds)
    f_std_arr = np.vstack(fahlman_std_coefs_folds)
    for idx, feat in enumerate(FAHLMAN_2025_FEATURES):
        imp_rows.append(
            {
                "CV_Scheme": scheme,
                "Model": "fahlman_2025_logistic",
                "Feature": feat,
                "Importance_Metric": "abs_standardized_logit_coef",
                "Importance_Mean": round(float(np.mean(np.abs(f_std_arr[:, idx]))), 6),
                "Importance_Std": round(float(np.std(f_std_arr[:, idx])), 6),
                "Raw_Coef_Mean": round(float(np.mean(f_raw_arr[:, idx])), 6),
                "ANOVA_F_Mean": np.nan,
                "Selection_Frequency": 1.0,
            }
        )

    for model_label, feats, imp_list, f_list, sel_list in (
        ("rf_88_features", BASE_88_FEATURES, rf88_imp_folds, rf88_f_folds, rf88_sel_folds),
        (
            "rf_88_mass_normalized",
            MASS_NORM_91_FEATURES,
            rf91_imp_folds,
            rf91_f_folds,
            rf91_sel_folds,
        ),
    ):
        imp_mat = np.vstack(imp_list)
        f_mat = np.vstack(f_list)
        sel_mat = np.vstack(sel_list)
        for idx, feat in enumerate(feats):
            imp_rows.append(
                {
                    "CV_Scheme": scheme,
                    "Model": model_label,
                    "Feature": feat,
                    "Importance_Metric": "rf_gini_importance",
                    "Importance_Mean": round(float(np.mean(imp_mat[:, idx])), 6),
                    "Importance_Std": round(float(np.std(imp_mat[:, idx])), 6),
                    "Raw_Coef_Mean": np.nan,
                    "ANOVA_F_Mean": round(float(np.mean(f_mat[:, idx])), 4),
                    "Selection_Frequency": round(float(np.mean(sel_mat[:, idx])), 4),
                }
            )

    imp_df = (
        pd.DataFrame(imp_rows)
        .sort_values(["Model", "Importance_Mean"], ascending=[True, False])
        .reset_index(drop=True)
    )

    return BenchmarkOutputs(
        metrics_df=pd.DataFrame(metrics_rows),
        per_animal_df=pd.DataFrame(per_animal_rows),
        oof_predictions_df=oof_df,
        feature_importance_df=imp_df,
        calibrated_thresholds=calibrated_taus if calibrate_nested_youden else None,
    )


def run_loao_benchmark(
    df_breaths: pd.DataFrame,
    *,
    k_features: int = 25,
    n_estimators: int = 300,
    inner_splits: int = 5,
    calibrate_nested_youden: bool = True,
    random_state: int = 42,
) -> BenchmarkOutputs:
    """Run strict Leave-One-Animal-Out (`LeaveOneGroupOut`) benchmark with nested Youden calibration."""
    return _evaluate_cv_scheme(
        df_breaths,
        scheme="LOAO",
        k_features=k_features,
        n_estimators=n_estimators,
        calibrate_nested_youden=calibrate_nested_youden,
        inner_splits=inner_splits,
        random_state=random_state,
    )


def run_stratified_group_benchmark(
    df_breaths: pd.DataFrame,
    *,
    n_splits: int = 5,
    k_features: int = 25,
    n_estimators: int = 300,
    random_state: int = 42,
) -> BenchmarkOutputs:
    """Run strict `StratifiedGroupKFold` benchmark grouped by `Animal` across all 3 models."""
    return _evaluate_cv_scheme(
        df_breaths,
        scheme="StratifiedGroupKFold",
        k_features=k_features,
        n_estimators=n_estimators,
        n_splits=n_splits,
        random_state=random_state,
    )


# ---------------------------------------------------------------------------
# 6. Full-Cohort Training & Artifact Serialization (`dolphin_beached_model_breath.pkl`)
# ---------------------------------------------------------------------------


def train_and_serialize_beached_model(
    df_breaths: pd.DataFrame,
    *,
    output_path: str | Path = DEFAULT_BEACHED_MODEL_PATH,
    primary_variant: RFVariant = "rf_88_mass_norm",
    k_features: int = 25,
    n_estimators: int = 300,
    random_state: int = 42,
    optimal_threshold_mass_norm: float = 0.325,
    optimal_threshold_base_88: float = 0.359,
    calibrated_thresholds: dict[str, list[float]] | None = None,
    cv_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Fit dual production beached spirometry models (`primary_mass_normalized` with
    `optimal_threshold = 0.325` and `fallback_base_88` with `optimal_threshold = 0.359`,
    plus `fahlman_2025_model` at `0.480`) on the full clean cohort and serialize each
    with its own real training `feature_medians` and `selected_features` into
    `assets/dolphin_beached_model_breath.pkl`.
    """
    dest = Path(output_path)
    if dest.name == PROTECTED_CAPTIVE_MODEL_NAME:
        raise ValueError(
            f"Refusing to overwrite protected captive model '{PROTECTED_CAPTIVE_MODEL_NAME}'."
        )

    y, le_health, neg_lbl, pos_lbl = encode_binary_health_target(df_breaths["Health"])

    if calibrated_thresholds and calibrated_thresholds.get("rf_88"):
        opt_thr_88 = round(float(np.median(calibrated_thresholds["rf_88"])), 3)
    else:
        opt_thr_88 = round(float(optimal_threshold_base_88), 3)

    if calibrated_thresholds and calibrated_thresholds.get("rf_88_mass_norm"):
        opt_thr_mass = round(float(np.median(calibrated_thresholds["rf_88_mass_norm"])), 3)
    else:
        opt_thr_mass = round(float(optimal_threshold_mass_norm), 3)

    fahlman_2025 = Fahlman2025LogisticModel(
        threshold=FAHLMAN_2025_THRESHOLD, random_state=random_state
    ).fit(df_breaths, y)

    rf_88 = BeachedRFPipeline(
        variant="rf_88",
        k_features=k_features,
        n_estimators=n_estimators,
        threshold=opt_thr_88,
        random_state=random_state,
    ).fit(df_breaths, y)

    rf_mass = BeachedRFPipeline(
        variant="rf_88_mass_norm",
        k_features=k_features,
        n_estimators=n_estimators,
        threshold=opt_thr_mass,
        random_state=random_state,
    ).fit(df_breaths, y)

    for sub_pipe in (rf_mass, rf_88):
        if not sub_pipe.feature_medians_ or not all(
            np.isfinite(v) for v in sub_pipe.feature_medians_.values()
        ):
            raise AssertionError("Invalid or non-finite training feature_medians computed.")

    primary = rf_mass if primary_variant == "rf_88_mass_norm" else rf_88
    primary_opt_thr = opt_thr_mass if primary_variant == "rf_88_mass_norm" else opt_thr_88

    primary_mass_bundle: dict[str, Any] = {
        "variant_name": "primary_mass_normalized",
        "model": rf_mass.model_,
        "scaler": rf_mass.scaler_,
        "selector": rf_mass.selector_,
        "feature_columns": list(rf_mass.feature_columns),
        "selected_features": list(rf_mass.selected_features_),
        "feature_medians": dict(rf_mass.feature_medians_),
        "label_encoder_sex": rf_mass.label_encoder_sex_,
        "label_encoder_health": le_health,
        "optimal_threshold": opt_thr_mass,
        "default_threshold": 0.500,
        "decision_threshold": opt_thr_mass,
    }

    fallback_base_88_bundle: dict[str, Any] = {
        "variant_name": "fallback_base_88",
        "model": rf_88.model_,
        "scaler": rf_88.scaler_,
        "selector": rf_88.selector_,
        "feature_columns": list(rf_88.feature_columns),
        "selected_features": list(rf_88.selected_features_),
        "feature_medians": dict(rf_88.feature_medians_),
        "label_encoder_sex": rf_88.label_encoder_sex_,
        "label_encoder_health": le_health,
        "optimal_threshold": opt_thr_88,
        "default_threshold": 0.500,
        "decision_threshold": opt_thr_88,
    }

    artifact: dict[str, Any] = {
        "regime": "beached",
        "model": primary.model_,
        "scaler": primary.scaler_,
        "selector": primary.selector_,
        "feature_selector": primary.selector_,
        "feature_columns": list(primary.feature_columns),
        "selected_features": list(primary.selected_features_),
        "feature_medians": dict(primary.feature_medians_),
        "label_encoder_sex": primary.label_encoder_sex_,
        "label_encoder_health": le_health,
        "optimal_threshold": primary_opt_thr,
        "default_threshold": 0.500,
        "decision_threshold": primary_opt_thr,
        "model_variant": primary_variant,
        "primary_mass_normalized": primary_mass_bundle,
        "fallback_base_88": fallback_base_88_bundle,
        "fahlman_config": BEACHED_FAHLMAN_CONFIG,
        "fahlman_2025_model": fahlman_2025.to_serializable_dict(),
        "variants": {
            "rf_88": fallback_base_88_bundle,
            "rf_88_mass_norm": primary_mass_bundle,
        },
        "training_metadata": {
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "n_breaths": int(len(df_breaths)),
            "n_animals": int(df_breaths["Animal"].nunique()),
            "animals": sorted(df_breaths["Animal"].unique().tolist()),
            "negative_class": neg_lbl,
            "positive_class": pos_lbl,
            "k_features": int(k_features),
            "n_estimators": int(n_estimators),
            "optimal_threshold_primary_mass_normalized": opt_thr_mass,
            "optimal_threshold_fallback_base_88": opt_thr_88,
            "default_threshold": 0.500,
            "cv_summary": cv_summary or {},
        },
    }

    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("wb") as fh:
        pickle.dump(artifact, fh, protocol=pickle.HIGHEST_PROTOCOL)

    return artifact
