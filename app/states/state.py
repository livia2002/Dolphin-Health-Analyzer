from __future__ import annotations

from io import BytesIO
import logging
import os
from pathlib import Path
import tempfile

import pandas as pd
import reflex as rx

from core.detectors.captive import segment_captive_workbook
from core.features.fahlman import (
    build_breath_summary,
    build_fahlman_sheet,
    extract_ml_breath_features,
)
from core.models.inference import (
    DolphinHealthClassifier,
    MissingFeaturesError,
    ModelLoadError,
)

logger = logging.getLogger(__name__)

_CLASSIFIER: DolphinHealthClassifier | None = None
_MODEL_LOAD_ERROR: str = ""


def _load_classifier() -> DolphinHealthClassifier | None:
    """Load and validate the bundled Random Forest classifier at startup."""
    global _CLASSIFIER, _MODEL_LOAD_ERROR
    os.makedirs("assets", exist_ok=True)
    model_path = Path("assets") / "dolphin_rf_model_breath.pkl"
    try:
        _CLASSIFIER = DolphinHealthClassifier.from_pickle(model_path)
        _MODEL_LOAD_ERROR = ""
        logger.info("Loaded spirometry classifier from '%s'.", model_path)
    except ModelLoadError as exc:
        _CLASSIFIER = None
        _MODEL_LOAD_ERROR = str(exc)
        logger.warning("Spirometry classifier unavailable: %s", exc)
    except Exception as exc:
        _CLASSIFIER = None
        _MODEL_LOAD_ERROR = f"Unexpected model load failure: {exc}"
        logger.exception("Unexpected error loading classifier: %s", exc)
    return _CLASSIFIER


_load_classifier()

# Keep clean module-level helpers importing from `core/`
prepare_breath_data = extract_ml_breath_features


def run_predictions(
    breath_df: pd.DataFrame,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """
    Run strict ML health predictions on extracted breath features.
    Raises `ModelLoadError` if the bundled model is missing or invalid (never returns fake predictions).
    """
    if _CLASSIFIER is None and _load_classifier() is None:
        raise ModelLoadError(
            _MODEL_LOAD_ERROR
            or "Diagnostic ML model is not loaded. Place a valid 'dolphin_rf_model_breath.pkl' in assets/."
        )
    assert _CLASSIFIER is not None
    output = _CLASSIFIER.predict(breath_df, strict_features=True)
    return output.animal_records, output.breath_records


def _strip_excel_suffix(filename: str) -> str:
    base = filename
    for ext in (".xlsx", ".xls", ".csv"):
        if base.lower().endswith(ext):
            base = base[: -len(ext)]
            break
    return base or "export"


class AppState(rx.State):
    excel_filename: str = ""
    uploaded_file_type: str = ""
    is_processing: bool = False
    processing_progress: int = 0
    processing_status: str = ""
    is_model_loaded: bool = False
    animal_results: list[dict[str, str]] = []
    breath_results: list[dict[str, str]] = []
    unprocessed_report_path: str = ""
    unprocessed_report_filename: str = ""

    def _detect_file_type(
        self, sheets: dict[str, pd.DataFrame]
    ) -> tuple[str, pd.DataFrame, str]:
        """Detect workbook type ('Processed' vs 'Unprocessed') and return selected DataFrame."""
        processed_req = {"Respiracion_ID", "Animal", "Volume", "flow", "Time"}
        raw_req = {"File", "Animal", "Time", "flow"}

        first_sheet_name = ""
        first_sheet_df = pd.DataFrame()
        for sheet_name, sheet_df in sheets.items():
            if sheet_df is not None and not sheet_df.empty:
                first_sheet_name = sheet_name
                first_sheet_df = sheet_df.copy()
                break

        if first_sheet_df.empty:
            return ("Unknown", pd.DataFrame(), "")

        for sheet_name, sheet_df in sheets.items():
            if processed_req.issubset(set(sheet_df.columns)):
                return ("Processed", sheet_df.copy(), sheet_name)

        for sheet_name, sheet_df in sheets.items():
            if raw_req.issubset(set(sheet_df.columns)):
                return ("Unprocessed", sheet_df.copy(), sheet_name)

        return ("Unknown", first_sheet_df, first_sheet_name)

    def _generate_unprocessed_outputs(
        self, df_raw: pd.DataFrame
    ) -> tuple[pd.DataFrame, str]:
        """
        Run `core` captive breath segmentation + Fahlman metric computation and write
        a 4-sheet workbook to a temporary file (avoiding large base64 strings in WebSocket state).
        """
        df_out = segment_captive_workbook(df_raw)
        df_only = df_out[df_out["breath_id"].notna()].reset_index(drop=True)
        if df_only.empty:
            raise ValueError("No breaths were detected in the raw spirometry file.")

        df_fahlman = build_fahlman_sheet(df_only)
        df_summary = build_breath_summary(df_only)
        if df_fahlman.empty:
            raise ValueError("Fahlman Metrics sheet is empty after breath processing.")

        tmp = tempfile.NamedTemporaryFile(
            prefix="dolphin_breaths_", suffix=".xlsx", delete=False
        )
        tmp_path = tmp.name
        tmp.close()

        with pd.ExcelWriter(tmp_path, engine="openpyxl") as writer:
            df_out.to_excel(writer, sheet_name="Complete Data", index=False)
            df_only.to_excel(writer, sheet_name="Breaths only", index=False)
            df_fahlman.to_excel(writer, sheet_name="Fahlman Metrics", index=False)
            df_summary.to_excel(writer, sheet_name="Summary_per_breath", index=False)

        return df_fahlman, tmp_path

    @rx.event
    async def check_model_status(self):
        """Update model loaded status on page load."""
        if _CLASSIFIER is None:
            _load_classifier()
        self.is_model_loaded = _CLASSIFIER is not None

    @rx.var
    def total_dolphins(self) -> int:
        return len(self.animal_results)

    @rx.var
    def healthy_count(self) -> int:
        return len(
            [a for a in self.animal_results if a["Predicted_Health"] == "Healthy"]
        )

    @rx.var
    def sick_count(self) -> int:
        return len([a for a in self.animal_results if a["Predicted_Health"] == "Sick"])

    @rx.var
    def health_rate(self) -> str:
        if not self.animal_results:
            return "0%"
        rate = self.healthy_count / len(self.animal_results) * 100
        return f"{rate:.1f}%"

    @rx.var
    def pie_chart_data(self) -> list[dict[str, str | int]]:
        return [
            {"name": "Healthy", "value": self.healthy_count, "fill": "#10b981"},
            {"name": "Sick", "value": self.sick_count, "fill": "#f43f5e"},
        ]

    @rx.var
    def breath_count_chart_data(self) -> list[dict[str, str | int]]:
        data: list[dict[str, str | int]] = []
        for animal in self.animal_results:
            name = animal["Animal"]
            breaths_text = animal["Breaths_Summary"]
            try:
                h_part = breaths_text.split("(")[1].split("H")[0]
                s_part = breaths_text.split("/")[1].split("S")[0]
                data.append(
                    {
                        "Animal": name,
                        "Healthy": int(h_part.strip()),
                        "Sick": int(s_part.strip()),
                    }
                )
            except Exception as exc:
                logger.warning("Could not parse breath summary '%s': %s", breaths_text, exc)
                data.append({"Animal": name, "Healthy": 0, "Sick": 0})
        return data

    @rx.var
    def confidence_chart_data(self) -> list[dict[str, str | float]]:
        return [
            {
                "Animal": animal["Animal"],
                "Confidence": float(animal["Confidence"].replace("%", "")),
            }
            for animal in self.animal_results
        ]

    @rx.var
    def probability_chart_data(self) -> list[dict[str, str | float]]:
        pdf = pd.DataFrame(self.breath_results)
        if pdf.empty:
            return []
        pdf["H_Prob"] = pdf["Probability_Healthy"].str.replace("%", "").astype(float)
        pdf["S_Prob"] = pdf["Probability_Sick"].str.replace("%", "").astype(float)
        avg_probs = (
            pdf.groupby("Animal", sort=False)
            .agg({"H_Prob": "mean", "S_Prob": "mean"})
            .reset_index()
        )
        return [
            {
                "Animal": str(row["Animal"]),
                "Prob_Healthy": round(float(row["H_Prob"]), 1),
                "Prob_Sick": round(float(row["S_Prob"]), 1),
            }
            for _, row in avg_probs.iterrows()
        ]

    @rx.event
    async def handle_excel_upload(self, files: list[rx.UploadFile]):
        if not files:
            yield rx.toast.error("No Excel file selected.")
            return

        if _CLASSIFIER is None and _load_classifier() is None:
            self.is_model_loaded = False
            yield rx.toast.error(
                f"Cannot run diagnostics: {_MODEL_LOAD_ERROR or 'ML model file is missing.'}"
            )
            return

        self.is_model_loaded = True
        self.is_processing = True
        self.uploaded_file_type = ""
        if self.unprocessed_report_path and os.path.exists(
            self.unprocessed_report_path
        ):
            try:
                os.remove(self.unprocessed_report_path)
            except OSError:
                pass
        self.unprocessed_report_path = ""
        self.unprocessed_report_filename = ""
        self.processing_progress = 5
        self.processing_status = "Initializing..."
        yield

        try:
            for file in files:
                self.processing_status = f"Reading {file.name}..."
                self.processing_progress = 20
                yield

                upload_data = await file.read()
                workbook = pd.read_excel(BytesIO(upload_data), sheet_name=None)
                file_type, df, source_sheet = self._detect_file_type(workbook)
                self.uploaded_file_type = file_type

                if file_type == "Unknown":
                    yield rx.toast.error(
                        "Unrecognized workbook schema. Expected processed columns "
                        "('Respiracion_ID', 'Animal', 'Volume', 'flow', 'Time') "
                        "or raw columns ('File', 'Animal', 'Time', 'flow')."
                    )
                    continue

                self.excel_filename = file.name
                self.processing_status = (
                    f"Detected {file_type} format (sheet: {source_sheet})..."
                )
                self.processing_progress = 35
                yield

                if file_type == "Unprocessed":
                    self.processing_status = (
                        "Segmenting breaths & computing Fahlman spirometry metrics..."
                    )
                    self.processing_progress = 50
                    yield
                    try:
                        df, tmp_report_path = self._generate_unprocessed_outputs(df)
                    except Exception as exc:
                        logger.exception("Raw processing error: %s", exc)
                        yield rx.toast.error(
                            f"Raw spirometry processing error in {file.name}: {exc}"
                        )
                        continue

                    self.unprocessed_report_path = tmp_report_path
                    export_stem = _strip_excel_suffix(file.name)
                    self.unprocessed_report_filename = (
                        f"{export_stem}_breath_extraction_report.xlsx"
                    )
                    self.processing_status = (
                        "Extracting 88 pulmonary ML features per breath..."
                    )
                else:
                    self.processing_status = (
                        "Extracting 88 pulmonary ML features per breath..."
                    )

                self.processing_progress = 65
                yield

                try:
                    breath_df = extract_ml_breath_features(df)
                except Exception as exc:
                    logger.exception("Feature extraction error: %s", exc)
                    yield rx.toast.error(f"Feature extraction error in {file.name}: {exc}")
                    continue

                if breath_df.empty:
                    yield rx.toast.error(
                        f"No valid breath rows found in {file.name}."
                    )
                    continue

                self.processing_status = "Running Random Forest diagnostic inference..."
                self.processing_progress = 85
                yield

                try:
                    anim_res, breath_res = run_predictions(breath_df)
                except (ModelLoadError, MissingFeaturesError) as exc:
                    logger.exception("Diagnostic model error: %s", exc)
                    yield rx.toast.error(f"Diagnostic model error: {exc}")
                    continue

                self.animal_results = anim_res
                self.breath_results = breath_res
                self.processing_status = "Complete!"
                self.processing_progress = 100
                msg = f"Analyzed {len(anim_res)} dolphins ({len(breath_res)} breaths) from {file.name}"
                if file_type == "Unprocessed":
                    msg += " via raw signal pipeline"
                yield rx.toast.success(msg)
        except Exception as exc:
            logger.exception("Error handling Excel upload: %s", exc)
            yield rx.toast.error(f"Error reading Excel workbook: {exc}")
        finally:
            self.is_processing = False
            yield

    @rx.event
    def download_results(self):
        if not self.animal_results:
            return rx.toast.error("No diagnostic results to export.")
        try:
            buffer = BytesIO()
            with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
                pd.DataFrame(self.animal_results).to_excel(
                    writer, sheet_name="Per-Animal Summary", index=False
                )
                pd.DataFrame(self.breath_results).to_excel(
                    writer, sheet_name="Per-Breath Detail", index=False
                )
            buffer.seek(0)
            stem = _strip_excel_suffix(self.excel_filename)
            return rx.download(
                data=buffer.getvalue(),
                filename=f"spirometry_results_{stem}.xlsx",
            )
        except Exception as exc:
            logger.exception("Export error: %s", exc)
            return rx.toast.error("An error occurred while generating the Excel report.")

    @rx.var
    def show_unprocessed_download(self) -> bool:
        return bool(
            self.uploaded_file_type == "Unprocessed" and self.unprocessed_report_path
        )

    @rx.event
    def download_unprocessed_report(self):
        if not self.unprocessed_report_path or not os.path.exists(
            self.unprocessed_report_path
        ):
            return rx.toast.error("No breath extraction workbook available.")
        try:
            with open(self.unprocessed_report_path, "rb") as fh:
                report_bytes = fh.read()
            return rx.download(
                data=report_bytes,
                filename=self.unprocessed_report_filename
                or "raw_breath_extraction_report.xlsx",
            )
        except Exception as exc:
            logger.exception("Unprocessed report export error: %s", exc)
            return rx.toast.error("An error occurred while downloading the workbook.")
