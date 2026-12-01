"""
trials/train_and_validate_beached.py

Phase 2.3 CLI benchmark & training script for spontaneous / beached cetacean spirometry:
1. Prepares the strictly grouped `(Espirometria_ID, Respiracion_ID)` dataset with zero leakage.
2. Runs Leave-One-Animal-Out (`LeaveOneGroupOut`) and `StratifiedGroupKFold` benchmarks comparing:
   - `fahlman_2025_logistic` (`PEF`, `T75-25VE`, `Rdec-ef`, `Vpif`, threshold `0.480`)
   - `rf_88_features` (`RandomForestClassifier + SelectKBest` on the 88 variables)
   - `rf_88_mass_normalized` (`RandomForestClassifier + SelectKBest` with `VE/kg`, `Vi/kg`, `PEF/kg`)
3. Exports clinical metric tables (`Accuracy`, `Balanced_Accuracy`, `Sensitivity`, `Specificity`,
   `TSS`, `ROC_AUC`, `Brier_Score`) and variable importances to `trials/outputs/`.
4. Serializes real training `feature_medians` + model bundle to `assets/dolphin_beached_model_breath.pkl`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.models.training import (  # noqa: E402
    DEFAULT_BEACHED_MODEL_PATH,
    RFVariant,
    load_beached_workbook,
    prepare_beached_breath_dataset,
    run_loao_benchmark,
    run_stratified_group_benchmark,
    train_and_serialize_beached_model,
)

DEFAULT_OUTPUT_DIR = REPO_ROOT / "trials" / "outputs"
DEFAULT_EXCEL_NAME = "Beached-spontaneous-All from 2025 paper.xlsx"


def resolve_excel_path(explicit_path: str | None) -> Path:
    """Locate the 2025 beached spirometry workbook across standard project locations."""
    if explicit_path:
        p = Path(explicit_path)
        if not p.exists():
            raise FileNotFoundError(f"Workbook not found at --excel path: {p}")
        return p

    search_dirs = [
        REPO_ROOT,
        REPO_ROOT / "data",
        REPO_ROOT.parent,
        Path.home() / "Downloads",
        Path.home() / "Documents",
    ]
    for base in search_dirs:
        direct = base / DEFAULT_EXCEL_NAME
        if direct.exists():
            return direct
        matches = sorted(base.glob("*Beached*2025*.xlsx"))
        if matches:
            return matches[0]

    raise FileNotFoundError(
        f"Could not auto-discover '{DEFAULT_EXCEL_NAME}'. Pass --excel <path/to/workbook.xlsx>."
    )


def select_best_rf_variant(loao_metrics_df: pd.DataFrame) -> RFVariant:
    """Pick between `rf_88` and `rf_88_mass_norm` by nested-calibrated Breath-OOF TSS."""
    breath_rows = loao_metrics_df[loao_metrics_df["Evaluation_Level"] == "Breath_OOF"]
    if "Threshold_Strategy" in breath_rows.columns and (
        breath_rows["Threshold_Strategy"] == "youden_nested"
    ).any():
        breath_rows = breath_rows[
            breath_rows["Threshold_Strategy"] == "youden_nested"
        ]
    breath_rows = breath_rows.set_index("Model")
    tss_88 = float(breath_rows.loc["rf_88_features", "TSS"])
    tss_mass = float(breath_rows.loc["rf_88_mass_normalized", "TSS"])
    if tss_mass > tss_88 + 1e-6:
        return "rf_88_mass_norm"
    if abs(tss_mass - tss_88) <= 1e-6:
        b88 = float(breath_rows.loc["rf_88_features", "Balanced_Accuracy"])
        bmass = float(breath_rows.loc["rf_88_mass_normalized", "Balanced_Accuracy"])
        if bmass > b88 + 1e-6:
            return "rf_88_mass_norm"
    return "rf_88"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run LOAO benchmark (3 models) and serialize dolphin_beached_model_breath.pkl."
    )
    parser.add_argument(
        "--excel",
        type=str,
        default=None,
        help="Path to 'Beached-spontaneous-All from 2025 paper.xlsx'.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for CSV/JSON benchmark outputs (default: trials/outputs/).",
    )
    parser.add_argument(
        "--model-out",
        type=Path,
        default=REPO_ROOT / DEFAULT_BEACHED_MODEL_PATH,
        help="Destination path for serialized beached model pickle.",
    )
    parser.add_argument(
        "--primary-variant",
        choices=("auto", "rf_88", "rf_88_mass_norm"),
        default="auto",
        help="Primary RF variant stored at top level of dolphin_beached_model_breath.pkl.",
    )
    parser.add_argument("--k-features", type=int, default=25)
    parser.add_argument("--n-estimators", type=int, default=300)
    parser.add_argument("--sgkf-splits", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--exclude-qc-flags",
        nargs="*",
        default=[],
        help="Optional quality_flag codes to exclude before CV/training (e.g. INCOMPLETE_PHASE).",
    )
    parser.add_argument(
        "--no-save-model",
        action="store_true",
        help="Run LOAO benchmark and export tables without writing the .pkl artifact.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    excel_path = resolve_excel_path(args.excel)
    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    df_raw = load_beached_workbook(excel_path)
    df_breaths = prepare_beached_breath_dataset(
        df_raw,
        canonicalize_animals=True,
        drop_exact_duplicates=True,
        split_concatenated_breaths=True,
        exclude_quality_flags=tuple(args.exclude_qc_flags),
    )

    loao_res = run_loao_benchmark(
        df_breaths,
        k_features=args.k_features,
        n_estimators=args.n_estimators,
        inner_splits=args.sgkf_splits,
        calibrate_nested_youden=True,
        random_state=args.seed,
    )
    sgkf_res = run_stratified_group_benchmark(
        df_breaths,
        n_splits=args.sgkf_splits,
        k_features=args.k_features,
        n_estimators=args.n_estimators,
        random_state=args.seed,
    )

    all_metrics_df = pd.concat(
        [loao_res.metrics_df, sgkf_res.metrics_df], ignore_index=True
    )

    metrics_csv = out_dir / "beached_loao_metrics_summary.csv"
    importances_csv = out_dir / "beached_feature_importances.csv"
    per_animal_csv = out_dir / "beached_loao_per_animal.csv"
    oof_preds_csv = out_dir / "beached_loao_breath_predictions.csv"
    report_json = out_dir / "beached_phase2_3_report.json"

    all_metrics_df.to_csv(metrics_csv, index=False)
    loao_res.feature_importance_df.to_csv(importances_csv, index=False)
    loao_res.per_animal_df.to_csv(per_animal_csv, index=False)
    loao_res.oof_predictions_df.to_csv(oof_preds_csv, index=False)

    chosen_variant: RFVariant = (
        select_best_rf_variant(loao_res.metrics_df)
        if args.primary_variant == "auto"
        else args.primary_variant
    )

    cv_summary = {
        "loao_metrics": loao_res.metrics_df.to_dict(orient="records"),
        "sgkf_metrics": sgkf_res.metrics_df.to_dict(orient="records"),
    }

    saved_model_path: str | None = None
    selected_features: list[str] = []
    fahlman_eq: dict[str, object] = {}
    optimal_threshold: float | None = None
    default_threshold: float = 0.500

    if not args.no_save_model:
        artifact = train_and_serialize_beached_model(
            df_breaths,
            output_path=args.model_out,
            primary_variant=chosen_variant,
            k_features=args.k_features,
            n_estimators=args.n_estimators,
            random_state=args.seed,
            calibrated_thresholds=loao_res.calibrated_thresholds,
            cv_summary=cv_summary,
        )
        saved_model_path = str(args.model_out)
        selected_features = list(artifact["selected_features"])
        optimal_threshold = float(artifact["optimal_threshold"])
        default_threshold = float(artifact["default_threshold"])
        fahlman_eq = {
            "features": artifact["fahlman_2025_model"]["feature_columns"],
            "coefficients": artifact["fahlman_2025_model"]["coefficients"],
            "intercept": artifact["fahlman_2025_model"]["intercept"],
            "threshold": artifact["fahlman_2025_model"]["threshold"],
        }

    report_payload = {
        "excel_source": str(excel_path),
        "n_breaths": int(len(df_breaths)),
        "n_animals": int(df_breaths["Animal"].nunique()),
        "animals": sorted(df_breaths["Animal"].unique().tolist()),
        "primary_variant_serialized": chosen_variant,
        "optimal_threshold": optimal_threshold,
        "default_threshold": default_threshold,
        "serialized_model_path": saved_model_path,
        "selected_features_primary": selected_features,
        "fahlman_2025_fitted_equation": fahlman_eq,
        "outputs": {
            "metrics_summary_csv": str(metrics_csv),
            "feature_importances_csv": str(importances_csv),
            "per_animal_csv": str(per_animal_csv),
            "oof_predictions_csv": str(oof_preds_csv),
        },
        **cv_summary,
    }
    report_json.write_text(json.dumps(report_payload, indent=2), encoding="utf-8")

    print("\n=== LOAO Benchmark Summary (Phase 2.3) ===")
    print(loao_res.metrics_df.to_string(index=False))
    if saved_model_path:
        print(
            f"\nSaved beached model ({chosen_variant}, optimal_threshold={optimal_threshold:.4f}, "
            f"default_threshold={default_threshold:.3f}) -> {saved_model_path}"
        )
    print(f"Exported tables -> {out_dir}")


if __name__ == "__main__":
    main()
