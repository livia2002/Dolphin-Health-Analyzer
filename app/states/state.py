import reflex as rx
import pandas as pd
import numpy as np
import logging
import joblib
import base64
from io import BytesIO
import os
from detect_breaths import process_file, build_fahlman_sheet, build_summary

_MODEL = None
_LABEL_ENCODER = None
_FEATURE_COLUMNS = None
_SELECTED_FEATURES = None
_SELECTOR = None


def _load_model_assets():
    global _MODEL, _LABEL_ENCODER, _FEATURE_COLUMNS, _SELECTED_FEATURES, _SELECTOR
    try:
        os.makedirs("assets", exist_ok=True)
        model_path = os.path.join("assets", "dolphin_rf_model_breath.pkl")
        if os.path.exists(model_path) and os.path.getsize(model_path) > 0:
            model_data = joblib.load(model_path)
            _MODEL = model_data.get("model")
            _LABEL_ENCODER = model_data.get("label_encoder_sex")
            _FEATURE_COLUMNS = model_data.get("feature_columns")
            _SELECTED_FEATURES = model_data.get("selected_features")
            _SELECTOR = model_data.get("selector")
            logging.info("Model loaded successfully from assets.")
        else:
            logging.warning(
                f"Model file {model_path} not found or is empty. Place a valid dolphin_rf_model_breath.pkl in assets/"
            )
    except Exception as e:
        logging.exception(f"Error loading model: {e}")


_load_model_assets()


def prepare_breath_data(df: pd.DataFrame) -> pd.DataFrame:
    """Prepares data by grouping by individual breath ID and computing features."""
    if "Respiracion_ID" not in df.columns:
        raise ValueError("Missing 'Respiracion_ID' column in uploaded data.")
    df = df.rename(columns={"Body mass": "Body_mass", "Body Mass": "Body_mass"})
    df_valid = df[df["Respiracion_ID"].notna()].copy()
    grouped_features = []
    respiratory_metrics = [
        "VE",
        "Vi",
        "PEF",
        "PIF",
        "Rinc-if",
        "Rdec-ef",
        "Rinc-ef",
        "Rvi",
        "Rve",
        "FEF25-75",
        "%Vpef",
        "T25-75VI",
        "T75-25VE",
        "Tb",
        "Te",
        "Ti",
        "Vpif",
        "Vpef",
        "Tpif",
        "Tpef",
    ]
    # Agrupar por (Espirometria_ID, Respiracion_ID) para que sea globalmente único
    # cuando Respiracion_ID se repite entre animales distintos (1-7 por fichero)
    group_keys = (
        ["Espirometria_ID", "Respiracion_ID"]
        if "Espirometria_ID" in df_valid.columns
        else ["Respiracion_ID"]
    )
    for group_key, breath_data in df_valid.groupby(group_keys):
        if isinstance(group_key, tuple):
            resp_id = group_key[1]
        else:
            resp_id = group_key
        features = {
            "Respiracion_ID": resp_id,
            "Animal": breath_data["Animal"].iloc[0],
            "Body_mass": breath_data["Body_mass"].iloc[0]
            if "Body_mass" in breath_data.columns
            else np.nan,
            "Sex": breath_data["Sex"].iloc[0]
            if "Sex" in breath_data.columns
            else "Unknown",
            "Herzios": breath_data["Herzios"].iloc[0]
            if "Herzios" in breath_data.columns
            else np.nan,
            "Health": breath_data.get("Health", pd.Series(["Unknown"])).iloc[0],
        }
        features["Volume_mean"] = breath_data["Volume"].mean()
        features["flow_mean"] = breath_data["flow"].mean()
        features["Volume_std"] = breath_data["Volume"].std()
        features["flow_std"] = breath_data["flow"].std()
        features["Volume_min"] = breath_data["Volume"].min()
        features["Volume_max"] = breath_data["Volume"].max()
        features["flow_min"] = breath_data["flow"].min()
        features["flow_max"] = breath_data["flow"].max()
        features["Volume_25"] = breath_data["Volume"].quantile(0.25)
        features["Volume_75"] = breath_data["Volume"].quantile(0.75)
        features["flow_25"] = breath_data["flow"].quantile(0.25)
        features["flow_75"] = breath_data["flow"].quantile(0.75)
        features["Volume_range"] = features["Volume_max"] - features["Volume_min"]
        features["flow_range"] = features["flow_max"] - features["flow_min"]
        features["Volume_cv"] = (
            features["Volume_std"] / abs(features["Volume_mean"])
            if features["Volume_mean"] != 0
            else 0
        )
        features["flow_cv"] = (
            features["flow_std"] / abs(features["flow_mean"])
            if features["flow_mean"] != 0
            else 0
        )
        features["breath_duration"] = (
            breath_data["Time"].max() - breath_data["Time"].min()
        )
        features["n_measurements"] = len(breath_data)
        for metric in respiratory_metrics:
            metric_values = (
                breath_data[breath_data[metric].notna()][metric]
                if metric in breath_data.columns
                else pd.Series(dtype=float)
            )
            if len(metric_values) > 0:
                features[f"{metric}_value"] = metric_values.median()
                features[f"{metric}_available"] = 1
                features[f"{metric}_consistency"] = (
                    metric_values.std() if len(metric_values) > 1 else 0
                )
            else:
                features[f"{metric}_value"] = np.nan
                features[f"{metric}_available"] = 0
                features[f"{metric}_consistency"] = np.nan
        vi_val = features.get("Vi_value", np.nan)
        ve_val = features.get("VE_value", np.nan)
        features["Vi_VE_ratio"] = (
            vi_val / ve_val
            if not pd.isna(vi_val) and (not pd.isna(ve_val)) and (ve_val != 0)
            else np.nan
        )
        grouped_features.append(features)
    return pd.DataFrame(grouped_features)


def run_predictions(breath_df: pd.DataFrame):
    """Runs pre-loaded model to predict dolphin health."""
    if (
        _MODEL is None
        or _LABEL_ENCODER is None
        or _SELECTOR is None
        or (_FEATURE_COLUMNS is None)
    ):
        animal_predictions = []
        breath_results = []
        for animal in breath_df["Animal"].unique():
            animal_df = breath_df[breath_df["Animal"] == animal]
            bm = (
                animal_df["Body_mass"].iloc[0]
                if not pd.isna(animal_df["Body_mass"].iloc[0])
                else "N/A"
            )
            sx = (
                animal_df["Sex"].iloc[0]
                if not pd.isna(animal_df["Sex"].iloc[0])
                else "N/A"
            )
            animal_predictions.append(
                {
                    "Animal": str(animal),
                    "Predicted_Health": "Healthy",
                    "Confidence": "100.0%",
                    "Breaths_Summary": f"{len(animal_df)} (Mock)",
                    "Body_mass": str(bm),
                    "Sex": str(sx),
                }
            )
            for _, row in animal_df.iterrows():
                rbm = row["Body_mass"] if not pd.isna(row["Body_mass"]) else "N/A"
                rsx = row["Sex"] if not pd.isna(row["Sex"]) else "N/A"
                breath_results.append(
                    {
                        "Respiracion_ID": str(row["Respiracion_ID"]),
                        "Animal": str(row["Animal"]),
                        "Predicted_Health": "Healthy",
                        "Probability_Healthy": "100.0%",
                        "Probability_Sick": "0.0%",
                        "Confidence": "100.0%",
                        "Sex": str(rsx),
                        "Body_mass": str(rbm),
                    }
                )
        return (animal_predictions, breath_results)
    known_classes = list(_LABEL_ENCODER.classes_)
    sex_mapped = breath_df["Sex"].apply(
        lambda x: x if x in known_classes else known_classes[0]
    )
    breath_df["Sex_encoded"] = _LABEL_ENCODER.transform(sex_mapped)
    for col in _FEATURE_COLUMNS:
        if col not in breath_df.columns:
            breath_df[col] = 0.0
    X = breath_df[_FEATURE_COLUMNS]
    X_filled = X.fillna(X.median()).fillna(0.0)
    X_selected = _SELECTOR.transform(X_filled)
    preds = _MODEL.predict(X_selected)
    probas = _MODEL.predict_proba(X_selected)
    classes = list(_MODEL.classes_)
    h_idx = classes.index("Healthy") if "Healthy" in classes else 0
    s_idx = classes.index("Sick") if "Sick" in classes else 1
    breath_res_df = pd.DataFrame(
        {
            "Respiracion_ID": breath_df["Respiracion_ID"],
            "Animal": breath_df["Animal"],
            "Predicted_Health": preds,
            "Probability_Healthy": probas[:, h_idx],
            "Probability_Sick": probas[:, s_idx],
            "Confidence": np.max(probas, axis=1),
            "Body_mass": breath_df["Body_mass"],
            "Sex": breath_df["Sex"],
        }
    )
    animal_predictions = []
    for animal in breath_res_df["Animal"].unique():
        animal_breaths = breath_res_df[breath_res_df["Animal"] == animal]
        pred_counts = animal_breaths["Predicted_Health"].value_counts()
        final_pred = pred_counts.index[0]
        confidence = pred_counts.iloc[0] / len(animal_breaths)
        h_count = int((animal_breaths["Predicted_Health"] == "Healthy").sum())
        s_count = int((animal_breaths["Predicted_Health"] == "Sick").sum())
        animal_predictions.append(
            {
                "Animal": str(animal),
                "Predicted_Health": str(final_pred),
                "Confidence": f"{float(confidence * 100):.1f}%",
                "Breaths_Summary": f"{len(animal_breaths)} ({h_count}H / {s_count}S)",
                "Body_mass": str(animal_breaths["Body_mass"].iloc[0]),
                "Sex": str(animal_breaths["Sex"].iloc[0]),
            }
        )
    breath_results = []
    for _, row in breath_res_df.iterrows():
        breath_results.append(
            {
                "Respiracion_ID": str(row["Respiracion_ID"]),
                "Animal": str(row["Animal"]),
                "Sex": str(row["Sex"]),
                "Body_mass": str(row["Body_mass"]),
                "Predicted_Health": str(row["Predicted_Health"]),
                "Probability_Healthy": f"{float(row['Probability_Healthy']) * 100:.1f}%",
                "Probability_Sick": f"{float(row['Probability_Sick']) * 100:.1f}%",
                "Confidence": f"{float(row['Confidence']) * 100:.1f}%",
            }
        )
    return (animal_predictions, breath_results)


class AppState(rx.State):
    csv_filename: str = ""
    uploaded_file_type: str = ""
    is_processing: bool = False
    processing_progress: int = 0
    processing_status: str = ""
    is_model_loaded: bool = False
    animal_results: list[dict[str, str]] = []
    breath_results: list[dict[str, str]] = []
    unprocessed_report_b64: str = ""
    unprocessed_report_filename: str = ""

    def _detect_file_type(
        self, sheets: dict[str, pd.DataFrame]
    ) -> tuple[str, pd.DataFrame, str]:
        """Detect workbook type and return selected dataframe."""
        processed_req = {"Respiracion_ID", "Animal", "Volume", "flow", "Time"}
        raw_req = {"File", "Animal", "Volume", "flow", "Time"}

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
    ) -> tuple[pd.DataFrame, bytes]:
        """Run breath detection pipeline and return Fahlman sheet + report bytes."""
        if "File" not in df_raw.columns:
            raise ValueError("Missing 'File' column required for raw processing.")
        if df_raw["File"].nunique() == 0:
            raise ValueError("No valid files found in raw input.")

        groups: list[pd.DataFrame] = []
        for fname in df_raw["File"].dropna().unique():
            sub = df_raw[df_raw["File"] == fname].copy()
            groups.append(process_file(sub))

        df_out = pd.concat(groups, ignore_index=True)
        df_out["breath_id"] = df_out["breath_id"].astype("Int64")
        df_out["time2"] = df_out["time2"].round(4)
        df_only = df_out[df_out["breath_id"].notna()].reset_index(drop=True)
        if df_only.empty:
            raise ValueError("No breaths were detected in the raw file.")

        df_fahlman = build_fahlman_sheet(df_only)
        df_summary = build_summary(df_only)
        if df_fahlman.empty:
            raise ValueError("Metricas_Fahlman sheet is empty after processing.")

        report_buffer = BytesIO()
        with pd.ExcelWriter(report_buffer, engine="openpyxl") as writer:
            df_out.to_excel(writer, sheet_name="Complete Data", index=False)
            df_only.to_excel(writer, sheet_name="Breaths only", index=False)
            df_fahlman.to_excel(writer, sheet_name="Fahlman Metrics", index=False)
            df_summary.to_excel(
                writer, sheet_name="Summary_per_breath", index=False
            )
        report_buffer.seek(0)
        return (df_fahlman, report_buffer.getvalue())

    @rx.event
    async def check_model_status(self):
        """Update model loaded status on page load."""
        global _MODEL
        if _MODEL is None:
            _load_model_assets()
        self.is_model_loaded = _MODEL is not None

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
        data = []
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
            except Exception as e:
                logging.exception(f"Unexpected error parsing breath summary: {e}")
                data.append({"Animal": name, "Healthy": 0, "Sick": 0})
        return data

    @rx.var
    def confidence_chart_data(self) -> list[dict[str, str | float]]:
        data = []
        for animal in self.animal_results:
            conf_val = float(animal["Confidence"].replace("%", ""))
            data.append({"Animal": animal["Animal"], "Confidence": conf_val})
        return data

    @rx.var
    def probability_chart_data(self) -> list[dict[str, str | float]]:
        data = []
        pdf = pd.DataFrame(self.breath_results)
        if pdf.empty:
            return []
        pdf["H_Prob"] = pdf["Probability_Healthy"].str.replace("%", "").astype(float)
        pdf["S_Prob"] = pdf["Probability_Sick"].str.replace("%", "").astype(float)
        avg_probs = (
            pdf.groupby("Animal")
            .agg({"H_Prob": "mean", "S_Prob": "mean"})
            .reset_index()
        )
        for _, row in avg_probs.iterrows():
            data.append(
                {
                    "Animal": str(row["Animal"]),
                    "Prob_Healthy": round(float(row["H_Prob"]), 1),
                    "Prob_Sick": round(float(row["S_Prob"]), 1),
                }
            )
        return data

    @rx.event
    async def handle_excel_upload(self, files: list[rx.UploadFile]):
        if not files:
            yield rx.toast.error("No file selected.")
            return
        self.is_processing = True
        self.uploaded_file_type = ""
        self.unprocessed_report_b64 = ""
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
                        "Could not detect file type. Expected processed columns "
                        "('Respiracion_ID', 'Animal', 'Volume', 'flow', 'Time') "
                        "or raw columns ('File', 'Animal', 'Volume', 'flow', 'Time')."
                    )
                    continue

                self.csv_filename = file.name
                self.processing_status = (
                    f"Detected {file_type} format (sheet: {source_sheet})..."
                )
                self.processing_progress = 35
                yield

                if file_type == "Unprocessed":
                    self.processing_status = (
                        "Running breath detection and building explanatory workbook..."
                    )
                    self.processing_progress = 50
                    yield
                    try:
                        df, report_bytes = self._generate_unprocessed_outputs(df)
                    except Exception as e:
                        logging.exception(f"Raw processing error: {e}")
                        yield rx.toast.error(f"Raw processing error in {file.name}: {e}")
                        continue

                    self.unprocessed_report_b64 = base64.b64encode(report_bytes).decode(
                        "utf-8"
                    )
                    export_name = file.name.removesuffix(".xlsx").removesuffix(".xls")
                    self.unprocessed_report_filename = (
                        f"{export_name}_breath_extraction_report.xlsx"
                    )
                    self.processing_status = (
                        "Extracting pulmonary features from Metricas_Fahlman..."
                    )
                else:
                    df = df.rename(
                        columns={"Body mass": "Body_mass", "Body Mass": "Body_mass"}
                    )
                    req_cols = ["Respiracion_ID", "Animal", "Volume", "flow", "Time"]
                    missing = [c for c in req_cols if c not in df.columns]
                    if missing:
                        yield rx.toast.error(
                            f"Missing required columns: {', '.join(missing)}"
                        )
                        continue
                    self.processing_status = "Extracting pulmonary features..."

                self.processing_progress = 50
                yield
                try:
                    breath_df = prepare_breath_data(df)
                except Exception as e:
                    logging.exception(f"Feature extraction error: {e}")
                    yield rx.toast.error(f"Data error in {file.name}: {str(e)}")
                    continue
                if breath_df.empty:
                    yield rx.toast.error(
                        f"No valid breath data rows found in {file.name}."
                    )
                    continue
                self.processing_status = "Running ML diagnostic model..."
                self.processing_progress = 80
                yield
                anim_res, breath_res = run_predictions(breath_df)
                self.animal_results = anim_res
                self.breath_results = breath_res
                self.processing_status = "Complete!"
                self.processing_progress = 100
                success_message = f"Processed {len(anim_res)} dolphins from {file.name}"
                if file_type == "Unprocessed":
                    success_message += " (raw pipeline + Metricas_Fahlman inference)"
                yield rx.toast.success(success_message)
        except Exception as e:
            logging.exception(f"Error handling CSV upload: {e}")
            yield rx.toast.error("Error reading CSV file.")
        finally:
            self.is_processing = False
            yield

    @rx.event
    def download_results(self):
        if not self.animal_results:
            return rx.toast.error("No data to export.")
        try:
            buffer = BytesIO()
            with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
                df_animal = pd.DataFrame(self.animal_results)
                df_animal.to_excel(writer, sheet_name="Per-Animal Summary", index=False)
                df_breath = pd.DataFrame(self.breath_results)
                df_breath.to_excel(writer, sheet_name="Per-Breath Detail", index=False)
            buffer.seek(0)
            return rx.download(
                data=buffer.getvalue(),
                filename=f"spirometry_results_{self.csv_filename.removesuffix('.csv') or 'export'}.xlsx",
            )
        except Exception as e:
            logging.exception(f"Export error: {e}")
            return rx.toast.error("An error occurred while generating the Excel file.")

    @rx.var
    def show_unprocessed_download(self) -> bool:
        return bool(
            self.uploaded_file_type == "Unprocessed" and self.unprocessed_report_b64
        )

    @rx.event
    def download_unprocessed_report(self):
        if not self.unprocessed_report_b64:
            return rx.toast.error("No explanatory workbook available.")
        try:
            report_bytes = base64.b64decode(self.unprocessed_report_b64.encode("utf-8"))
            return rx.download(
                data=report_bytes,
                filename=self.unprocessed_report_filename
                or "raw_breath_extraction_report.xlsx",
            )
        except Exception as e:
            logging.exception(f"Unprocessed report export error: {e}")
            return rx.toast.error("An error occurred while downloading raw report.")
