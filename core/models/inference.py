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

from scipy.special import expit
import joblib
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

ImputationMode = Literal["model_reference", "batch_median", "zero"]
RegimeType = Literal["captive", "beached"]

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CAPTIVE_MODEL_PATH = REPO_ROOT / "assets" / "dolphin_rf_model_breath.pkl"
DEFAULT_BEACHED_MODEL_PATH = REPO_ROOT / "assets" / "dolphin_beached_model_breath.pkl"

_FAHLMAN_2025_RAW_TO_ML: dict[str, str] = {
    "PEF": "PEF_value",
    "T75-25VE": "T75-25VE_value",
    "Rdec-ef": "Rdec-ef_value",
    "Vpif": "Vpif_value",
}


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
        *,
        regime: RegimeType = "captive",
    ) -> None:
        self.model = model
        self.label_encoder_sex = label_encoder_sex
        self.feature_columns = list(feature_columns)
        self.selected_features = list(selected_features)
        self.selector = selector
        self.regime: RegimeType = regime
        self.metadata = metadata or {}
        self.reference_medians = (
            dict(reference_medians)
            if reference_medians is not None
            else _extract_forest_reference_medians(
                model, self.selected_features, self.feature_columns
            )
        )

    @classmethod
    def for_regime(
        cls,
        regime: RegimeType = "captive",
        model_path: str | Path | None = None,
    ) -> "DolphinHealthClassifier":
        """Load the canonical model artifact for `captive` or `beached` spirometry."""
        resolved = (
            Path(model_path)
            if model_path is not None
            else (
                DEFAULT_BEACHED_MODEL_PATH
                if regime == "beached"
                else DEFAULT_CAPTIVE_MODEL_PATH
            )
        )
        return cls.from_pickle(resolved, regime=regime)

    @classmethod
    def from_pickle(
        cls,
        model_path: str | Path | None = None,
        *,
        regime: RegimeType | None = None,
    ) -> "DolphinHealthClassifier":
        """Load and strictly validate a serialized `.pkl` spirometry model artifact."""
        if model_path is None:
            path = (
                DEFAULT_BEACHED_MODEL_PATH
                if regime == "beached"
                else DEFAULT_CAPTIVE_MODEL_PATH
            )
        else:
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

        inferred_regime: RegimeType = (
            regime
            if regime is not None
            else (
                "beached"
                if payload.get("regime") == "beached"
                or "primary_mass_normalized" in payload
                else "captive"
            )
        )

        if inferred_regime == "beached":
            for b_key in ("primary_mass_normalized", "fallback_base_88"):
                bundle = payload.get(b_key)
                if not isinstance(bundle, dict):
                    raise ModelLoadError(
                        f"Beached artifact '{path}' is missing dual-model bundle '{b_key}'."
                    )
                for req in (
                    "model",
                    "scaler",
                    "selector",
                    "feature_columns",
                    "selected_features",
                    "feature_medians",
                    "label_encoder_sex",
                    "optimal_threshold",
                ):
                    if req not in bundle or bundle[req] is None:
                        raise ModelLoadError(
                            f"Beached bundle '{b_key}' in '{path}' is missing '{req}'."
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
            regime=inferred_regime,
        )

    def _encode_sex(
        self, sex_series: pd.Series, encoder: Any | None = None
    ) -> np.ndarray:
        """Encode `Sex` safely, handling unknown/missing values deterministically."""
        enc = encoder if encoder is not None else self.label_encoder_sex
        known_classes = [str(c) for c in enc.classes_]
        default_class = (
            "Unknown" if "Unknown" in known_classes else known_classes[0]
        )

        def _normalize_sex(val: Any) -> str:
            if pd.isna(val):
                return default_class
            s = str(val).strip().upper()
            if s in ("F", "FEMALE", "HEMBRA") and "F" in known_classes:
                return "F"
            if s in ("M", "MALE", "MACHO") and "M" in known_classes:
                return "M"
            if str(val).strip() in known_classes:
                return str(val).strip()
            return default_class

        mapped = sex_series.map(_normalize_sex)
        return np.asarray(enc.transform(mapped))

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
        Routes automatically according to `self.regime` (`captive` vs `beached`).
        """
        if breath_df.empty:
            empty_df = pd.DataFrame()
            return PredictionOutput(empty_df, empty_df, [], [])

        if self.regime == "beached":
            return self._predict_beached(
                breath_df,
                strict_features=strict_features,
                imputation_mode=imputation_mode,
            )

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

    def _evaluate_beached_bundle(
        self,
        sub_df: pd.DataFrame,
        bundle: dict[str, Any],
        imputation_mode: ImputationMode,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Run `Sex -> Impute -> StandardScaler -> SelectKBest -> RF.predict_proba` on `sub_df`."""
        work = sub_df.copy()
        raw_sex = (
            work["Sex"]
            if "Sex" in work.columns
            else pd.Series(["Unknown"] * len(work), index=work.index)
        )
        work["Sex"] = self._encode_sex(raw_sex, encoder=bundle["label_encoder_sex"])

        feat_cols: list[str] = list(bundle["feature_columns"])
        for col in feat_cols:
            if col not in work.columns:
                work[col] = np.nan

        X_raw = work[feat_cols].apply(pd.to_numeric, errors="coerce")
        X_raw = X_raw.replace([np.inf, -np.inf], np.nan)
        if imputation_mode == "model_reference":
            X_imp = X_raw.fillna(pd.Series(bundle["feature_medians"])).fillna(0.0)
        elif imputation_mode == "batch_median":
            X_imp = X_raw.fillna(X_raw.median(numeric_only=True)).fillna(0.0)
        elif imputation_mode == "zero":
            X_imp = X_raw.fillna(0.0)
        else:
            raise ValueError(f"Unsupported imputation mode: {imputation_mode!r}")

        X_scaled = bundle["scaler"].transform(X_imp.to_numpy(dtype=float))
        X_sel = bundle["selector"].transform(X_scaled)
        probas = bundle["model"].predict_proba(X_sel)

        le_health = bundle.get("label_encoder_health") or self.metadata.get(
            "label_encoder_health"
        )
        if le_health is not None and hasattr(le_health, "classes_"):
            lbls = [str(c) for c in le_health.classes_]
        else:
            lbls = [str(c) for c in bundle["model"].classes_]

        h_idx = lbls.index("Healthy") if "Healthy" in lbls else 0
        s_idx = lbls.index("Sick") if "Sick" in lbls else min(1, len(lbls) - 1)
        opt_thr = float(bundle["optimal_threshold"])
        return (
            probas[:, h_idx].astype(float),
            probas[:, s_idx].astype(float),
            opt_thr,
        )

    def _evaluate_fahlman_2025(
        self, work_df: pd.DataFrame
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Compute Fahlman et al. (2025) 4-variable logistic probability & classification (`0.480`)."""
        f_bundle = self.metadata.get("fahlman_2025_model")
        if not isinstance(f_bundle, dict):
            n = len(work_df)
            return np.full(n, np.nan), np.array(["Unknown"] * n, dtype=object), 0.480

        norm = work_df.copy()
        for raw_k, ml_k in _FAHLMAN_2025_RAW_TO_ML.items():
            if ml_k not in norm.columns and raw_k in norm.columns:
                norm[ml_k] = norm[raw_k]

        f_cols: list[str] = list(f_bundle["feature_columns"])
        f_meds: dict[str, float] = dict(f_bundle.get("feature_medians", {}))
        mat = pd.DataFrame(index=norm.index)
        for col in f_cols:
            fill_v = float(f_meds.get(col, 0.0))
            if col in norm.columns:
                s = pd.to_numeric(norm[col], errors="coerce")
                mat[col] = s.replace([np.inf, -np.inf], np.nan).fillna(fill_v)
            else:
                mat[col] = fill_v

        arr = mat.to_numpy(dtype=float)
        clf = f_bundle.get("classifier")
        scaler = f_bundle.get("scaler")
        if clf is not None and scaler is not None:
            prob_sick = clf.predict_proba(scaler.transform(arr))[:, 1].astype(float)
        else:
            coefs = f_bundle.get("coefficients", {})
            beta = np.array([float(coefs.get(c, 0.0)) for c in f_cols], dtype=float)
            intercept = float(f_bundle.get("intercept", 0.0))
            prob_sick = np.clip(expit(intercept + arr @ beta), 0.0, 1.0)

        thr = float(f_bundle.get("threshold", 0.480))
        preds = np.where(prob_sick >= thr, "Sick", "Healthy")
        return prob_sick, preds, thr

    def _predict_beached(
        self,
        breath_df: pd.DataFrame,
        *,
        strict_features: bool = True,
        imputation_mode: ImputationMode = "model_reference",
    ) -> PredictionOutput:
        """
        Dual-model beached inference:
        - Selects `primary_mass_normalized` (`optimal_threshold = 0.325`) when `Body_mass > 0`
          is present, or `fallback_base_88` (`optimal_threshold = 0.359`) when absent.
        - Computes Fahlman et al. (2025) logistic index (cutoff `0.480`).
        - Preserves per-breath `quality_flag`, `leak_ratio`, and `clinical_warning`.
        """
        work_df = breath_df.rename(
            columns={"Body mass": "Body_mass", "Body Mass": "Body_mass"}
        ).copy()

        primary_bundle: dict[str, Any] = self.metadata["primary_mass_normalized"]
        fallback_bundle: dict[str, Any] = self.metadata["fallback_base_88"]

        required_base = [
            c
            for c in fallback_bundle["feature_columns"]
            if c not in ("Sex", "Body_mass")
        ]
        missing_base = [c for c in required_base if c not in work_df.columns]
        if missing_base and strict_features:
            raise MissingFeaturesError(
                f"Input DataFrame is missing {len(missing_base)} required beached ML feature(s): "
                f"{', '.join(missing_base)}"
            )

        bm_series = pd.to_numeric(
            work_df["Body_mass"]
            if "Body_mass" in work_df.columns
            else pd.Series(np.nan, index=work_df.index),
            errors="coerce",
        )
        has_mass = (bm_series.notna() & (bm_series > 0.0)).to_numpy(dtype=bool)

        # Derive mass-normalized features (`VE/kg`, `Vi/kg`, `PEF/kg`) where Body_mass > 0
        for out_col, src_col, use_abs in (
            ("VE/kg", "VE_value", False),
            ("Vi/kg", "Vi_value", False),
            ("PEF/kg", "PEF_value", True),
        ):
            if src_col in work_df.columns:
                vals = pd.to_numeric(work_df[src_col], errors="coerce")
                if use_abs:
                    vals = vals.abs()
                work_df[out_col] = np.where(
                    has_mass & vals.notna().to_numpy(), vals / bm_series, np.nan
                )
            else:
                work_df[out_col] = np.nan

        n_rows = len(work_df)
        prob_h = np.zeros(n_rows, dtype=float)
        prob_s = np.zeros(n_rows, dtype=float)
        opt_thr_vec = np.zeros(n_rows, dtype=float)
        model_used_vec = np.empty(n_rows, dtype=object)

        if np.any(has_mass):
            ph_m, ps_m, thr_m = self._evaluate_beached_bundle(
                work_df.iloc[np.where(has_mass)[0]],
                primary_bundle,
                imputation_mode=imputation_mode,
            )
            prob_h[has_mass] = ph_m
            prob_s[has_mass] = ps_m
            opt_thr_vec[has_mass] = thr_m
            model_used_vec[has_mass] = "primary_mass_normalized"

        no_mass = ~has_mass
        if np.any(no_mass):
            ph_f, ps_f, thr_f = self._evaluate_beached_bundle(
                work_df.iloc[np.where(no_mass)[0]],
                fallback_bundle,
                imputation_mode=imputation_mode,
            )
            prob_h[no_mass] = ph_f
            prob_s[no_mass] = ps_f
            opt_thr_vec[no_mass] = thr_f
            model_used_vec[no_mass] = "fallback_base_88"

        pred_labels = np.where(prob_s >= opt_thr_vec, "Sick", "Healthy")
        conf_vec = np.where(pred_labels == "Sick", prob_s, prob_h)

        fahlman_prob_s, fahlman_preds, fahlman_thr = self._evaluate_fahlman_2025(
            work_df
        )

        espiro_col = (
            work_df["Espirometria_ID"]
            if "Espirometria_ID" in work_df.columns
            else pd.Series([1] * n_rows, index=work_df.index)
        )
        file_col = (
            work_df["File"]
            if "File" in work_df.columns
            else pd.Series([""] * n_rows, index=work_df.index)
        )
        uid_col = (
            work_df["Breath_UID"]
            if "Breath_UID" in work_df.columns
            else work_df["Respiracion_ID"].astype(str)
        )
        qflag_col = (
            work_df["quality_flag"].fillna("OK").astype(str)
            if "quality_flag" in work_df.columns
            else pd.Series(["OK"] * n_rows, index=work_df.index)
        )
        leak_col = (
            pd.to_numeric(work_df["leak_ratio"], errors="coerce")
            if "leak_ratio" in work_df.columns
            else pd.Series(np.nan, index=work_df.index, dtype=float)
        )
        warn_col = (
            work_df["clinical_warning"].fillna("").astype(str)
            if "clinical_warning" in work_df.columns
            else pd.Series([""] * n_rows, index=work_df.index)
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
                "Body_mass": bm_series.astype(float),
                "Model_Used": model_used_vec.astype(str),
                "Optimal_Threshold": opt_thr_vec.astype(float),
                "Predicted_Health": pred_labels.astype(str),
                "Probability_Healthy": prob_h,
                "Probability_Sick": prob_s,
                "Confidence": conf_vec,
                "Fahlman_2025_Prob_Sick": fahlman_prob_s,
                "Fahlman_2025_Pred": fahlman_preds.astype(str),
                "quality_flag": qflag_col.to_numpy(dtype=str),
                "leak_ratio": leak_col.to_numpy(dtype=float),
                "clinical_warning": warn_col.to_numpy(dtype=str),
            },
            index=work_df.index,
        )

        # 1. Session-level (`Espirometria_ID`) aggregation
        session_rows: list[dict[str, Any]] = []
        session_records: list[dict[str, str]] = []
        for espiro_id in dict.fromkeys(breath_out_df["Espirometria_ID"]):
            sb = breath_out_df[breath_out_df["Espirometria_ID"] == espiro_id]
            s_total = len(sb)
            s_h = int((sb["Predicted_Health"] == "Healthy").sum())
            s_s = int((sb["Predicted_Health"] == "Sick").sum())
            s_prob_h = float(sb["Probability_Healthy"].mean())
            s_prob_s = float(sb["Probability_Sick"].mean())
            s_thr = float(sb["Optimal_Threshold"].mean())
            s_fahl_p = float(sb["Fahlman_2025_Prob_Sick"].mean())
            s_fahl_pred = "Sick" if s_fahl_p >= fahlman_thr else "Healthy"
            s_ok_qc = int((sb["quality_flag"] == "OK").sum())
            s_model = str(sb["Model_Used"].iloc[0])

            s_tie = False
            if s_h > s_s:
                s_pred = "Healthy"
                s_agree = s_h / s_total
            elif s_s > s_h:
                s_pred = "Sick"
                s_agree = s_s / s_total
            else:
                s_tie = True
                s_pred = "Sick" if s_prob_s >= s_thr else "Healthy"
                s_agree = 0.5

            s_animal = str(sb["Animal"].iloc[0])
            s_file = str(sb["File"].iloc[0])
            session_rows.append(
                {
                    "Espirometria_ID": int(espiro_id),
                    "File": s_file,
                    "Animal": s_animal,
                    "Model_Used": s_model,
                    "Optimal_Threshold": s_thr,
                    "Total_Breaths": s_total,
                    "Healthy_Breaths": s_h,
                    "Sick_Breaths": s_s,
                    "Predicted_Health": s_pred,
                    "Tie_Broken": s_tie,
                    "Breath_Agreement": s_agree,
                    "Mean_Probability_Healthy": s_prob_h,
                    "Mean_Probability_Sick": s_prob_s,
                    "Mean_Fahlman_2025_Prob_Sick": s_fahl_p,
                    "Fahlman_2025_Pred": s_fahl_pred,
                    "OK_QC_Breaths": s_ok_qc,
                    "Flagged_QC_Breaths": s_total - s_ok_qc,
                }
            )
            session_records.append(
                {
                    "Espirometria_ID": str(espiro_id),
                    "File": s_file,
                    "Animal": s_animal,
                    "Model_Used": s_model,
                    "Optimal_Threshold": f"{s_thr:.3f}",
                    "Breaths_Summary": f"{s_total} ({s_h}H / {s_s}S)",
                    "Predicted_Health": s_pred,
                    "Breath_Agreement": f"{s_agree * 100:.1f}%",
                    "Mean_Prob_Healthy": f"{s_prob_h * 100:.1f}%",
                    "Mean_Prob_Sick": f"{s_prob_s * 100:.1f}%",
                    "Fahlman_2025_Index": f"{s_fahl_p * 100:.1f}% ({s_fahl_pred})",
                    "QC_OK_Breaths": f"{s_ok_qc}/{s_total}",
                    "Tie_Broken": "Yes" if s_tie else "No",
                }
            )
        session_out_df = pd.DataFrame(session_rows)

        # 2. Animal-level summary across uploaded sessions
        animal_rows: list[dict[str, Any]] = []
        animal_records: list[dict[str, str]] = []
        for animal in dict.fromkeys(breath_out_df["Animal"]):
            ab = breath_out_df[breath_out_df["Animal"] == animal]
            n_total = len(ab)
            h_count = int((ab["Predicted_Health"] == "Healthy").sum())
            s_count = int((ab["Predicted_Health"] == "Sick").sum())
            mean_prob_h = float(ab["Probability_Healthy"].mean())
            mean_prob_s = float(ab["Probability_Sick"].mean())
            mean_thr = float(ab["Optimal_Threshold"].mean())
            mean_fahl_p = float(ab["Fahlman_2025_Prob_Sick"].mean())
            fahl_anim_pred = "Sick" if mean_fahl_p >= fahlman_thr else "Healthy"
            ok_qc_count = int((ab["quality_flag"] == "OK").sum())
            anim_model = str(ab["Model_Used"].iloc[0])

            tie_broken = False
            if h_count > s_count:
                final_pred = "Healthy"
                agreement = h_count / n_total
            elif s_count > h_count:
                final_pred = "Sick"
                agreement = s_count / n_total
            else:
                tie_broken = True
                final_pred = "Sick" if mean_prob_s >= mean_thr else "Healthy"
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
                    "Model_Used": anim_model,
                    "Optimal_Threshold": mean_thr,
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
                    "Mean_Fahlman_2025_Prob_Sick": mean_fahl_p,
                    "Fahlman_2025_Pred": fahl_anim_pred,
                    "OK_QC_Breaths": ok_qc_count,
                    "Flagged_QC_Breaths": n_total - ok_qc_count,
                }
            )
            animal_records.append(
                {
                    "Animal": animal,
                    "Sex": sex_str,
                    "Body_mass": bm_str,
                    "Model_Used": anim_model,
                    "Optimal_Threshold": f"{mean_thr:.3f}",
                    "N_Files": str(n_files),
                    "Breaths_Summary": summary_str,
                    "Breath_Agreement": f"{agreement * 100:.1f}%",
                    "Confidence": f"{agreement * 100:.1f}%",
                    "Mean_Prob_Healthy": f"{mean_prob_h * 100:.1f}%",
                    "Mean_Prob_Sick": f"{mean_prob_s * 100:.1f}%",
                    "Predicted_Health": final_pred,
                    "Fahlman_2025_Index": f"{mean_fahl_p * 100:.1f}% ({fahl_anim_pred})",
                    "QC_OK_Breaths": f"{ok_qc_count}/{n_total}",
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
                    "Model_Used": str(row["Model_Used"]),
                    "Optimal_Threshold": f"{float(row['Optimal_Threshold']):.3f}",
                    "Predicted_Health": str(row["Predicted_Health"]),
                    "Probability_Healthy": f"{float(row['Probability_Healthy']) * 100:.1f}%",
                    "Probability_Sick": f"{float(row['Probability_Sick']) * 100:.1f}%",
                    "Confidence": f"{float(row['Confidence']) * 100:.1f}%",
                    "Fahlman_2025_Prob_Sick": f"{float(row['Fahlman_2025_Prob_Sick']) * 100:.1f}%",
                    "Fahlman_2025_Pred": str(row["Fahlman_2025_Pred"]),
                    "quality_flag": str(row["quality_flag"]),
                    "clinical_warning": str(row["clinical_warning"]),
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


def _prepare_captive_breath_features(df_input: pd.DataFrame) -> pd.DataFrame:
    """Segment raw captive spirometry if needed, compute Fahlman metrics, and extract 88 ML features."""
    from core.detectors import captive as captive_det
    from core.features.fahlman import build_fahlman_sheet, extract_ml_breath_features

    has_extracted = "breath_duration" in df_input.columns and "VE_value" in df_input.columns
    if has_extracted:
        return df_input

    if "Respiracion_ID" in df_input.columns and "VE" in df_input.columns:
        return extract_ml_breath_features(df_input)

    if "breath_id" in df_input.columns and df_input["breath_id"].notna().any():
        df_seg = df_input
    elif hasattr(captive_det, "segment_captive_workbook"):
        df_seg = captive_det.segment_captive_workbook(df_input)
    else:
        work = df_input.copy()
        if "File" not in work.columns:
            work["File"] = "recording_1"
        chunks = [
            captive_det.segment_captive_recording(grp)
            for _, grp in work.groupby("File", sort=False)
        ]
        df_seg = pd.concat(chunks, ignore_index=True)

    df_fahlman = build_fahlman_sheet(df_seg)
    return extract_ml_breath_features(df_fahlman)


def _prepare_beached_breath_features(df_input: pd.DataFrame) -> pd.DataFrame:
    """Segment beached spirometry via `core.detectors.beached`, attach QC flags, and extract ML features."""
    from core.detectors.beached import segment_beached_workbook
    from core.features.fahlman import (
        BEACHED_FAHLMAN_CONFIG,
        build_fahlman_sheet,
        extract_ml_breath_features,
    )

    has_extracted = "breath_duration" in df_input.columns and "VE_value" in df_input.columns
    if has_extracted:
        return df_input

    df_seg = segment_beached_workbook(df_input)
    df_valid = df_seg[df_seg["breath_id"].notna()].copy()
    if df_valid.empty:
        return pd.DataFrame()

    if "Respiracion_ID" not in df_valid.columns:
        df_valid["Respiracion_ID"] = df_valid["breath_id"].astype(int)

    df_fahlman = build_fahlman_sheet(df_valid, config=BEACHED_FAHLMAN_CONFIG)

    meta_cols = [
        c
        for c in (
            "Animal",
            "Sex",
            "Body_mass",
            "Body mass",
            "Health",
            "quality_flag",
            "leak_ratio",
            "clinical_warning",
        )
        if c in df_valid.columns and c not in df_fahlman.columns
    ]
    if meta_cols:
        lut = df_valid[
            ["Espirometria_ID", "Respiracion_ID", *meta_cols]
        ].drop_duplicates(subset=["Espirometria_ID", "Respiracion_ID"])
        df_fahlman = df_fahlman.merge(
            lut, on=["Espirometria_ID", "Respiracion_ID"], how="left"
        )

    return extract_ml_breath_features(df_fahlman)


def predict_spirometry(
    df_input: pd.DataFrame,
    *,
    regime: RegimeType = "captive",
    model_path: str | Path | None = None,
    strict_features: bool = True,
    imputation_mode: ImputationMode = "model_reference",
) -> PredictionOutput:
    """
    Unified multi-regime spirometry inference (`Phase 2.4`):
    - `regime="captive"`: routes through captive detector + `assets/dolphin_rf_model_breath.pkl`.
    - `regime="beached"`: routes through `core/detectors/beached.py` + `assets/dolphin_beached_model_breath.pkl`
      (`primary_mass_normalized` at `0.325` when `Body_mass` is present, `fallback_base_88` at `0.359`
      when absent, plus Fahlman 2025 logistic index at `0.480` and per-breath `quality_flag`).
    """
    if df_input.empty:
        empty = pd.DataFrame()
        return PredictionOutput(empty, empty, [], [])

    clf = DolphinHealthClassifier.for_regime(regime=regime, model_path=model_path)
    breath_df = (
        _prepare_beached_breath_features(df_input)
        if regime == "beached"
        else _prepare_captive_breath_features(df_input)
    )
    if breath_df.empty:
        empty = pd.DataFrame()
        return PredictionOutput(empty, empty, [], [])

    return clf.predict(
        breath_df,
        strict_features=strict_features,
        imputation_mode=imputation_mode,
    )


run_regime_inference = predict_spirometry
