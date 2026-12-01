"""
core/models/inference.py

Strict, deterministic, batch-invariant machine-learning inference engine for
cetacean spirometry health classification (`Healthy` vs. `Sick`).

Key improvements over legacy `state.py`:
1. Strict `.pkl` schema validation; completely removes the silent `"100% Healthy"`
   mock fallback when model loading fails (`ModelLoadError` raised instead).
2. Enforces presence of all expected ML feature columns (`MissingFeaturesError`),
   preventing silent `0.0` substitution on omitted features.
3. Batch-invariant `NaN` imputation (`model_reference` mode): derives deterministic
   feature reference values from stored training medians or the Random Forest's
   learned split thresholds so single-animal uploads produce identical probabilities
   to multi-animal batch uploads.
4. Deterministic clinical tie-breaking on 50/50 breath splits (`h_count == s_count`):
   resolves ties via mean class probability across the animal's breaths, defaulting
   conservatively to `"Sick"` on an exact 0.50 probability tie.
5. Preserves `Espirometria_ID`, `File`, `Respiracion_ID`, and `Breath_UID` in all
   breath-level outputs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
from pathlib import Path
from typing import Any, Literal
import warnings

import joblib
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

ImputationMode = Literal["model_reference", "batch_median", "zero"]


class ModelLoadError(RuntimeError):
    """Raised when the spirometry ML model artifact is missing, empty, or invalid."""


class MissingFeaturesError(ValueError):
    """Raised when required ML features are absent from the extracted breath DataFrame."""


@dataclass(frozen=True)
class PredictionOutput:
    """Structured numeric DataFrames and UI-formatted dictionaries from inference."""

    animal_df: pd.DataFrame
    breath_df: pd.DataFrame
    animal_records: list[dict[str, str]]
    breath_records: list[dict[str, str]]
    session_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    session_records: list[dict[str, str]] = field(default_factory=list)


def _extract_forest_reference_medians(
    model: Any,
    selected_features: list[str],
    all_feature_columns: list[str],
) -> dict[str, float]:
    """
    Derive deterministic, batch-independent reference values for missing-value
    imputation from the fitted Random Forest split thresholds when explicit
    training-set medians are not bundled in the `.pkl`.
    """
    ref: dict[str, float] = {}
    for col in all_feature_columns:
        if col.endswith("_consistency") or col.endswith("_available"):
            ref[col] = 0.0
        else:
            ref[col] = 0.0

    if not hasattr(model, "estimators_"):
        return ref

    splits_by_feat: dict[str, list[float]] = {f: [] for f in selected_features}
    for est in model.estimators_:
        tree = getattr(est, "tree_", None)
        if tree is None:
            continue
        for feat_idx, thr in zip(tree.feature, tree.threshold):
            if 0 <= int(feat_idx) < len(selected_features) and np.isfinite(thr):
                splits_by_feat[selected_features[int(feat_idx)]].append(float(thr))

    for feat_name, vals in splits_by_feat.items():
        if vals:
            ref[feat_name] = float(np.median(vals))

    return ref


class DolphinHealthClassifier:
    """
    Validated wrapper around the bundled Random Forest spirometry health artifact.
    """

    REQUIRED_KEYS = (
        "model",
        "label_encoder_sex",
        "feature_columns",
        "selected_features",
        "selector",
    )

    def __init__(
        self,
        model: Any,
        label_encoder_sex: Any,
        feature_columns: list[str],
        selected_features: list[str],
        selector: Any,
        reference_medians: dict[str, float] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.model = model
        self.label_encoder_sex = label_encoder_sex
        self.feature_columns = list(feature_columns)
        self.selected_features = list(selected_features)
        self.selector = selector
        self.metadata = metadata or {}
        self.reference_medians = (
            dict(reference_medians)
            if reference_medians is not None
            else _extract_forest_reference_medians(
                model, self.selected_features, self.feature_columns
            )
        )

    @classmethod
    def from_pickle(cls, model_path: str | Path) -> "DolphinHealthClassifier":
        """Load and strictly validate a serialized `.pkl` spirometry model artifact."""
        path = Path(model_path)
        if not path.exists():
            raise ModelLoadError(f"Model file not found at '{path}'.")
        if path.stat().st_size == 0:
            raise ModelLoadError(f"Model file at '{path}' is empty (0 bytes).")

        try:
            with warnings.catch_warnings(record=True) as caught_warnings:
                warnings.simplefilter("always")
                payload = joblib.load(path)
                seen_warnings: set[str] = set()
                for w in caught_warnings:
                    msg = str(w.message)
                    if msg not in seen_warnings:
                        seen_warnings.add(msg)
                        logger.debug("Notice while unpickling '%s': %s", path, msg)
        except Exception as exc:
            raise ModelLoadError(
                f"Failed to deserialize model artifact '{path}': {exc}"
            ) from exc

        if not isinstance(payload, dict):
            raise ModelLoadError(
                f"Expected dict artifact in '{path}', got {type(payload).__name__}."
            )

        missing_keys = [
            k for k in cls.REQUIRED_KEYS if k not in payload or payload[k] is None
        ]
        if missing_keys:
            raise ModelLoadError(
                f"Model artifact '{path}' is missing required component(s): {', '.join(missing_keys)}"
            )

        model = payload["model"]
        encoder = payload["label_encoder_sex"]
        feature_cols = list(payload["feature_columns"])
        selected_feats = list(payload["selected_features"])
        selector = payload["selector"]

        if not feature_cols:
            raise ModelLoadError("Model artifact has an empty `feature_columns` list.")
        if not hasattr(model, "predict") or not hasattr(model, "predict_proba"):
            raise ModelLoadError(
                "Loaded estimator does not implement `predict` and `predict_proba`."
            )
        if not hasattr(selector, "transform"):
            raise ModelLoadError("Loaded feature selector does not implement `transform`.")

        explicit_medians = payload.get("feature_medians")
        meta = {
            k: v
            for k, v in payload.items()
            if k not in cls.REQUIRED_KEYS and k != "feature_medians"
        }

        return cls(
            model=model,
            label_encoder_sex=encoder,
            feature_columns=feature_cols,
            selected_features=selected_feats,
            selector=selector,
            reference_medians=explicit_medians,
            metadata=meta,
        )

    def _encode_sex(self, sex_series: pd.Series) -> np.ndarray:
        """Encode `Sex` safely, handling unknown/missing values deterministically."""
        known_classes = [str(c) for c in self.label_encoder_sex.classes_]
        default_class = known_classes[0]

        def _normalize_sex(val: Any) -> str:
            if pd.isna(val):
                return default_class
            s = str(val).strip().upper()
            if s in ("F", "FEMALE", "HEMBRA") and "F" in known_classes:
                return "F"
            if s in ("M", "MALE", "MACHO") and "M" in known_classes:
                return "M"
            if str(val) in known_classes:
                return str(val)
            return default_class

        mapped = sex_series.map(_normalize_sex)
        return np.asarray(self.label_encoder_sex.transform(mapped))

    def _impute_features(
        self,
        X: pd.DataFrame,
        mode: ImputationMode = "model_reference",
    ) -> pd.DataFrame:
        """Impute missing values according to `mode`."""
        if mode == "model_reference":
            ref_series = pd.Series(self.reference_medians)
            return X.fillna(ref_series).fillna(0.0)
        if mode == "batch_median":
            return X.fillna(X.median(numeric_only=True)).fillna(0.0)
        if mode == "zero":
            return X.fillna(0.0)
        raise ValueError(f"Unsupported imputation mode: {mode!r}")

    def predict(
        self,
        breath_df: pd.DataFrame,
        strict_features: bool = True,
        imputation_mode: ImputationMode = "model_reference",
    ) -> PredictionOutput:
        """
        Run breath-level health classification and aggregate to per-animal diagnoses.
        """
        if breath_df.empty:
            empty_df = pd.DataFrame()
            return PredictionOutput(empty_df, empty_df, [], [])

        work_df = breath_df.copy()
        work_df["Sex_encoded"] = self._encode_sex(
            work_df["Sex"]
            if "Sex" in work_df.columns
            else pd.Series(["Unknown"] * len(work_df), index=work_df.index)
        )

        missing_cols = [c for c in self.feature_columns if c not in work_df.columns]
        if missing_cols:
            if strict_features:
                raise MissingFeaturesError(
                    f"Input DataFrame is missing {len(missing_cols)} required ML feature(s): "
                    f"{', '.join(missing_cols)}"
                )
            for col in missing_cols:
                work_df[col] = np.nan

        X_raw = work_df[self.feature_columns].apply(pd.to_numeric, errors="coerce")
        X_filled = self._impute_features(X_raw, mode=imputation_mode)

        # Keep DataFrame wrapper if selector was fitted with feature_names_in_
        X_selected = self.selector.transform(X_filled)
        preds = self.model.predict(X_selected)
        probas = self.model.predict_proba(X_selected)

        classes = [str(c) for c in self.model.classes_]
        h_idx = classes.index("Healthy") if "Healthy" in classes else 0
        s_idx = classes.index("Sick") if "Sick" in classes else min(1, len(classes) - 1)

        espiro_col = (
            work_df["Espirometria_ID"]
            if "Espirometria_ID" in work_df.columns
            else pd.Series([1] * len(work_df), index=work_df.index)
        )
        file_col = (
            work_df["File"]
            if "File" in work_df.columns
            else pd.Series([""] * len(work_df), index=work_df.index)
        )
        uid_col = (
            work_df["Breath_UID"]
            if "Breath_UID" in work_df.columns
            else work_df["Respiracion_ID"].astype(str)
        )

        breath_out_df = pd.DataFrame(
            {
                "Espirometria_ID": espiro_col.astype(int),
                "File": file_col.astype(str),
                "Respiracion_ID": work_df["Respiracion_ID"].astype(int),
                "Breath_UID": uid_col.astype(str),
                "Animal": work_df["Animal"].astype(str),
                "Sex": work_df["Sex"].astype(str)
                if "Sex" in work_df.columns
                else "Unknown",
                "Body_mass": pd.to_numeric(
                    work_df.get("Body_mass", np.nan), errors="coerce"
                ),
                "Predicted_Health": [str(p) for p in preds],
                "Probability_Healthy": probas[:, h_idx].astype(float),
                "Probability_Sick": probas[:, s_idx].astype(float),
                "Confidence": np.max(probas, axis=1).astype(float),
            }
        )

        # 1. Session-level (`Espirometria_ID`) aggregation — preserves longitudinal
        #    clinical state when the same dolphin is evaluated across multiple dates/years.
        session_rows: list[dict[str, Any]] = []
        session_records: list[dict[str, str]] = []
        for espiro_id in dict.fromkeys(breath_out_df["Espirometria_ID"]):
            sb = breath_out_df[breath_out_df["Espirometria_ID"] == espiro_id]
            s_total = len(sb)
            s_h = int((sb["Predicted_Health"] == "Healthy").sum())
            s_s = int((sb["Predicted_Health"] == "Sick").sum())
            s_prob_h = float(sb["Probability_Healthy"].mean())
            s_prob_s = float(sb["Probability_Sick"].mean())
            s_tie = False
            if s_h > s_s:
                s_pred = "Healthy"
                s_agree = s_h / s_total
            elif s_s > s_h:
                s_pred = "Sick"
                s_agree = s_s / s_total
            else:
                s_tie = True
                s_pred = "Sick" if s_prob_s >= s_prob_h else "Healthy"
                s_agree = 0.5
            s_animal = str(sb["Animal"].iloc[0])
            s_file = str(sb["File"].iloc[0])
            session_rows.append(
                {
                    "Espirometria_ID": int(espiro_id),
                    "File": s_file,
                    "Animal": s_animal,
                    "Total_Breaths": s_total,
                    "Healthy_Breaths": s_h,
                    "Sick_Breaths": s_s,
                    "Predicted_Health": s_pred,
                    "Tie_Broken": s_tie,
                    "Breath_Agreement": s_agree,
                    "Mean_Probability_Healthy": s_prob_h,
                    "Mean_Probability_Sick": s_prob_s,
                }
            )
            session_records.append(
                {
                    "Espirometria_ID": str(espiro_id),
                    "File": s_file,
                    "Animal": s_animal,
                    "Breaths_Summary": f"{s_total} ({s_h}H / {s_s}S)",
                    "Predicted_Health": s_pred,
                    "Breath_Agreement": f"{s_agree * 100:.1f}%",
                    "Mean_Prob_Healthy": f"{s_prob_h * 100:.1f}%",
                    "Mean_Prob_Sick": f"{s_prob_s * 100:.1f}%",
                    "Tie_Broken": "Yes" if s_tie else "No",
                }
            )
        session_out_df = pd.DataFrame(session_rows)

        # 2. Animal-level summary across all uploaded sessions
        animal_rows: list[dict[str, Any]] = []
        animal_records: list[dict[str, str]] = []

        for animal in dict.fromkeys(breath_out_df["Animal"]):
            ab = breath_out_df[breath_out_df["Animal"] == animal]
            n_total = len(ab)
            h_count = int((ab["Predicted_Health"] == "Healthy").sum())
            s_count = int((ab["Predicted_Health"] == "Sick").sum())
            mean_prob_h = float(ab["Probability_Healthy"].mean())
            mean_prob_s = float(ab["Probability_Sick"].mean())

            # Deterministic majority vote with clinical probability tie-breaker
            tie_broken = False
            if h_count > s_count:
                final_pred = "Healthy"
                agreement = h_count / n_total
            elif s_count > h_count:
                final_pred = "Sick"
                agreement = s_count / n_total
            else:
                tie_broken = True
                # Break 50/50 breath ties using mean predicted probability across breaths;
                # on an exact 0.50 probability tie, default conservatively to "Sick".
                final_pred = "Sick" if mean_prob_s >= mean_prob_h else "Healthy"
                agreement = 0.5

            mean_pred_prob = (
                mean_prob_h if final_pred == "Healthy" else mean_prob_s
            )

            bm_vals = ab["Body_mass"].dropna()
            bm_val = float(bm_vals.iloc[0]) if len(bm_vals) > 0 else np.nan
            bm_str = (
                f"{int(bm_val)}"
                if not np.isnan(bm_val) and bm_val.is_integer()
                else (f"{bm_val:.1f}" if not np.isnan(bm_val) else "N/A")
            )
            sex_vals = [
                s for s in ab["Sex"].tolist() if s and s not in ("nan", "None", "Unknown")
            ]
            sex_str = sex_vals[0] if sex_vals else "N/A"
            n_files = ab["Espirometria_ID"].nunique()
            anim_sessions = session_out_df[session_out_df["Animal"] == animal]
            mixed_sessions = bool(anim_sessions["Predicted_Health"].nunique() > 1)

            summary_str = f"{n_total} ({h_count}H / {s_count}S)"

            animal_rows.append(
                {
                    "Animal": animal,
                    "Sex": sex_str,
                    "Body_mass": bm_val,
                    "N_Files": int(n_files),
                    "Total_Breaths": n_total,
                    "Healthy_Breaths": h_count,
                    "Sick_Breaths": s_count,
                    "Predicted_Health": final_pred,
                    "Tie_Broken": tie_broken,
                    "Mixed_Sessions": mixed_sessions,
                    "Breath_Agreement": agreement,
                    "Mean_Probability_Healthy": mean_prob_h,
                    "Mean_Probability_Sick": mean_prob_s,
                    "Mean_Class_Confidence": mean_pred_prob,
                }
            )

            animal_records.append(
                {
                    "Animal": animal,
                    "Sex": sex_str,
                    "Body_mass": bm_str,
                    "N_Files": str(n_files),
                    "Breaths_Summary": summary_str,
                    "Breath_Agreement": f"{agreement * 100:.1f}%",
                    "Confidence": f"{agreement * 100:.1f}%",
                    "Mean_Prob_Healthy": f"{mean_prob_h * 100:.1f}%",
                    "Mean_Prob_Sick": f"{mean_prob_s * 100:.1f}%",
                    "Predicted_Health": final_pred,
                    "Tie_Broken": "Yes" if tie_broken else "No",
                    "Mixed_Sessions": "Yes" if mixed_sessions else "No",
                }
            )

        animal_out_df = pd.DataFrame(animal_rows)

        breath_records: list[dict[str, str]] = []
        for _, row in breath_out_df.iterrows():
            bm_v = row["Body_mass"]
            bm_s = (
                "N/A"
                if pd.isna(bm_v)
                else (
                    f"{int(bm_v)}"
                    if float(bm_v).is_integer()
                    else f"{float(bm_v):.1f}"
                )
            )
            sx_s = (
                str(row["Sex"])
                if pd.notna(row["Sex"]) and str(row["Sex"]) not in ("nan", "None")
                else "N/A"
            )
            breath_records.append(
                {
                    "Espirometria_ID": str(row["Espirometria_ID"]),
                    "File": str(row["File"]),
                    "Respiracion_ID": str(row["Respiracion_ID"]),
                    "Breath_UID": str(row["Breath_UID"]),
                    "Animal": str(row["Animal"]),
                    "Sex": sx_s,
                    "Body_mass": bm_s,
                    "Predicted_Health": str(row["Predicted_Health"]),
                    "Probability_Healthy": f"{float(row['Probability_Healthy']) * 100:.1f}%",
                    "Probability_Sick": f"{float(row['Probability_Sick']) * 100:.1f}%",
                    "Confidence": f"{float(row['Confidence']) * 100:.1f}%",
                }
            )

        return PredictionOutput(
            animal_df=animal_out_df,
            breath_df=breath_out_df,
            animal_records=animal_records,
            breath_records=breath_records,
            session_df=session_out_df,
            session_records=session_records,
        )
