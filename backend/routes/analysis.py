"""
backend/routes/analysis.py

Clinical spirometry endpoints delegating signal processing, Fahlman feature
extraction, and multi-regime classification to `core/`:
- `GET /api/models/status`
- `POST /api/analyze`
- `GET /api/export/{session_id}`
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
from io import BytesIO, StringIO
from pathlib import Path
import re
import tempfile
import threading
from typing import Any
import uuid

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import Response
import numpy as np
import pandas as pd

try:
    import python_calamine  # type: ignore[import-untyped]  # noqa: F401
    _HAS_CALAMINE = True
except ImportError:  # pragma: no cover
    _HAS_CALAMINE = False

try:
    from xlsx2csv import Xlsx2csv  # type: ignore[import-untyped]
except ImportError:  # pragma: no cover
    Xlsx2csv = None

import core
from core.models.inference import (
    DEFAULT_BEACHED_MODEL_PATH,
    DEFAULT_CAPTIVE_MODEL_PATH,
    DolphinHealthClassifier,
    MissingFeaturesError,
    ModelLoadError,
    PredictionOutput,
    predict_spirometry,
)

from backend.schemas import (
    AnalyzeResponse,
    AnimalRecord,
    BreathCurvesRecord,
    BreathLandmarks,
    BreathRecord,
    DecimationMethod,
    FlowTimeCurve,
    FlowVolumeLoop,
    HealthLabel,
    KpiSummary,
    ModelsStatusResponse,
    ModelValidationMetrics,
    RegimeModelsMap,
    RegimeType,
    SessionRecord,
    SingleModelStatus,
    VolumeTimeCurve,
)

router = APIRouter(prefix="/api", tags=["spirometry-analysis"])

MAX_CURVE_POINTS = 400
MAX_CACHED_SESSIONS = 24
EXCEL_MAX_DATA_ROWS = 1_000_000

_ALLOWED_EXTENSIONS = {".xlsx", ".xls", ".csv"}
_CAPTIVE_DEFAULT_SUBMODEL = "rf_captive_breath"
_CAPTIVE_DEFAULT_THRESHOLD = 0.5


@dataclass
class StoredAnalysisSession:
    """In-memory artifacts retained for `GET /api/export/{session_id}`."""

    session_id: str
    filename: str
    regime: RegimeType
    created_at_utc: str
    kpi_summary: KpiSummary
    prediction: PredictionOutput
    breath_diagnostics_df: pd.DataFrame
    segmented_df: pd.DataFrame
    fahlman_df: pd.DataFrame
    breath_summary_df: pd.DataFrame | None = None
    ml_features_df: pd.DataFrame | None = None
    excel_bytes: bytes | None = field(default=None, repr=False)


_SESSION_LOCK = threading.Lock()
_SESSION_STORE: OrderedDict[str, StoredAnalysisSession] = OrderedDict()

_PARSE_CACHE_LOCK = threading.Lock()
_PARSE_MEM_CACHE: OrderedDict[str, pd.DataFrame] = OrderedDict()
_MAX_MEM_PARSED_FILES = 4
_MAX_DISK_PARSED_FILES = 8
_PARSE_CACHE_DIR = Path(tempfile.gettempdir()) / "dolphin_spirometry_df_cache"


def _store_session(entry: StoredAnalysisSession) -> None:
    with _SESSION_LOCK:
        _SESSION_STORE[entry.session_id] = entry
        _SESSION_STORE.move_to_end(entry.session_id)
        while len(_SESSION_STORE) > MAX_CACHED_SESSIONS:
            _SESSION_STORE.popitem(last=False)


def _get_session(session_id: str) -> StoredAnalysisSession | None:
    with _SESSION_LOCK:
        entry = _SESSION_STORE.get(session_id)
        if entry is not None:
            _SESSION_STORE.move_to_end(session_id)
        return entry


def _clean_float(val: Any, ndigits: int | None = 6) -> float | None:
    """Convert numeric scalar to finite Python float, mapping NaN/Inf/None to `None`."""
    if val is None:
        return None
    try:
        if pd.isna(val):
            return None
        num = float(val)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(num):
        return None
    return round(num, ndigits) if ndigits is not None else num


def _clean_int(val: Any, default: int = 0) -> int:
    num = _clean_float(val, ndigits=None)
    return int(round(num)) if num is not None else default


def _clean_str(val: Any, default: str = "") -> str:
    if val is None:
        return default
    try:
        if pd.isna(val):
            return default
    except (TypeError, ValueError):
        pass
    text = str(val).strip()
    return text if text else default


def _clean_health_label(val: Any) -> HealthLabel:
    text = _clean_str(val, default="Sick")
    return "Healthy" if text == "Healthy" else "Sick"


def _inspect_single_model(regime: RegimeType) -> SingleModelStatus:
    """Load and validate a regime `.pkl` model and extract its validation metrics."""
    model_path = (
        DEFAULT_BEACHED_MODEL_PATH if regime == "beached" else DEFAULT_CAPTIVE_MODEL_PATH
    )
    try:
        clf = DolphinHealthClassifier.for_regime(regime=regime, model_path=model_path)
    except (ModelLoadError, Exception) as exc:
        return SingleModelStatus(
            regime=regime,
            loaded=False,
            model_path=str(model_path),
            model_variant="unavailable",
            submodels=[],
            n_features=0,
            n_selected_features=0,
            validation_metrics=None,
            error=str(exc),
        )

    meta = clf.metadata or {}
    if regime == "beached":
        train_meta = meta.get("training_metadata") if isinstance(meta.get("training_metadata"), dict) else {}
        cv_summary = (
            train_meta.get("cv_summary")
            if isinstance(train_meta.get("cv_summary"), dict)
            else {}
        )
        primary_meta = (
            meta.get("primary_mass_normalized")
            if isinstance(meta.get("primary_mass_normalized"), dict)
            else {}
        )
        fallback_meta = (
            meta.get("fallback_base_88")
            if isinstance(meta.get("fallback_base_88"), dict)
            else {}
        )
        fahlman_meta = (
            meta.get("fahlman_2025_model")
            if isinstance(meta.get("fahlman_2025_model"), dict)
            else {}
        )

        submodels: list[str] = []
        if primary_meta:
            submodels.append("primary_mass_normalized")
        if fallback_meta:
            submodels.append("fallback_base_88")
        if fahlman_meta:
            submodels.append("fahlman_2025_logistic")
        if not submodels:
            submodels.append(str(meta.get("model_variant", "rf_beached")))

        opt_thr = _clean_float(
            meta.get(
                "optimal_threshold",
                train_meta.get("optimal_threshold_primary_mass_normalized", 0.325),
            ),
            ndigits=4,
        ) or 0.325
        fb_thr = _clean_float(
            fallback_meta.get(
                "optimal_threshold",
                train_meta.get("optimal_threshold_fallback_base_88", 0.359),
            ),
            ndigits=4,
        )
        f2025_thr = _clean_float(fahlman_meta.get("threshold", 0.48), ndigits=4)
        def_thr = _clean_float(meta.get("default_threshold", 0.5), ndigits=4) or 0.5

        metrics = ModelValidationMetrics(
            accuracy_breath_level=_clean_float(
                meta.get("accuracy_breath_level", cv_summary.get("accuracy")), ndigits=4
            ),
            accuracy_animal_level=_clean_float(
                meta.get("accuracy_animal_level", cv_summary.get("animal_accuracy")),
                ndigits=4,
            ),
            balanced_accuracy=_clean_float(
                meta.get("balanced_accuracy", cv_summary.get("balanced_accuracy")),
                ndigits=4,
            ),
            sensitivity_sick=_clean_float(
                meta.get("sensitivity_sick", cv_summary.get("sensitivity")), ndigits=4
            ),
            specificity_healthy=_clean_float(
                meta.get("specificity_healthy", cv_summary.get("specificity")), ndigits=4
            ),
            roc_auc=_clean_float(meta.get("roc_auc", cv_summary.get("roc_auc")), ndigits=4),
            tss=_clean_float(meta.get("tss", cv_summary.get("tss")), ndigits=4),
            brier_score=_clean_float(
                meta.get("brier_score", cv_summary.get("brier_score")), ndigits=4
            ),
            optimal_threshold=opt_thr,
            fallback_threshold=fb_thr,
            fahlman_2025_threshold=f2025_thr,
            default_threshold=def_thr,
            n_training_animals=_clean_int(train_meta.get("n_animals"), default=0) or None,
            n_training_breaths=_clean_int(train_meta.get("n_breaths"), default=0) or None,
            n_estimators=_clean_int(
                train_meta.get("n_estimators", getattr(clf.model, "n_estimators", None)),
                default=0,
            )
            or None,
            analysis_type="by_breath_loao_calibrated",
            cv_summary=cv_summary,
        )
        return SingleModelStatus(
            regime="beached",
            loaded=True,
            model_path=str(model_path),
            model_variant=_clean_str(meta.get("model_variant"), default="rf_88_mass_norm"),
            submodels=submodels,
            n_features=len(clf.feature_columns),
            n_selected_features=len(clf.selected_features),
            created_at_utc=_clean_str(train_meta.get("created_at_utc")) or None,
            validation_metrics=metrics,
            error=None,
        )

    model_params = meta.get("model_params") if isinstance(meta.get("model_params"), dict) else {}
    train_animals = meta.get("train_animals") if isinstance(meta.get("train_animals"), list) else []
    test_animals = meta.get("test_animals") if isinstance(meta.get("test_animals"), list) else []

    metrics = ModelValidationMetrics(
        accuracy_breath_level=_clean_float(meta.get("accuracy_breath_level"), ndigits=4),
        accuracy_animal_level=_clean_float(meta.get("accuracy_animal_level"), ndigits=4),
        optimal_threshold=_CAPTIVE_DEFAULT_THRESHOLD,
        default_threshold=_CAPTIVE_DEFAULT_THRESHOLD,
        n_training_animals=len(train_animals) if train_animals else None,
        n_test_animals=len(test_animals) if test_animals else None,
        n_estimators=_clean_int(
            model_params.get("n_estimators", getattr(clf.model, "n_estimators", None)),
            default=0,
        )
        or None,
        analysis_type=_clean_str(meta.get("analysis_type"), default="by_breath"),
        cv_summary={},
    )
    return SingleModelStatus(
        regime="captive",
        loaded=True,
        model_path=str(model_path),
        model_variant=_CAPTIVE_DEFAULT_SUBMODEL,
        submodels=[_CAPTIVE_DEFAULT_SUBMODEL],
        n_features=len(clf.feature_columns),
        n_selected_features=len(clf.selected_features),
        created_at_utc=_clean_str(meta.get("created_at_utc")) or None,
        validation_metrics=metrics,
        error=None,
    )


_COMMA_DECIMAL_TOKEN_RE = re.compile(r"^[+-]?\d+,\d+(?:[eE][+-]?\d+)?$")

_NUMERIC_COL_NAMES_LOWER: set[str] = {
    "time",
    "time2",
    "flow",
    "volume",
    "body mass",
    "body_mass",
    "herzios",
    "respiracion_id",
    "espirometria_id",
    "breath_id",
    "resp/animal",
    "breath_duration",
    "n_measurements",
    "flow_sign_changes",
    "time_positive_flow_ratio",
    "time_negative_flow_ratio",
    "volume_mean",
    "volume_std",
    "volume_min",
    "volume_max",
    "volume_25",
    "volume_75",
    "volume_range",
    "volume_cv",
    "flow_mean",
    "flow_std",
    "flow_min",
    "flow_max",
    "flow_25",
    "flow_75",
    "flow_range",
    "flow_cv",
    "pif_pef_ratio",
    "vi_ve_ratio",
    "ti_te_ratio",
    "respiratory_efficiency",
    "leak_ratio",
    *(c.lower() for c in core.FAHLMAN_METRIC_COLS),
}


def _detect_csv_format(head_text: str) -> tuple[str, str]:
    """
    Auto-detect column delimiter (`,`, `;`, `\\t`) and decimal separator (`.` vs `,`)
    from the first lines of a CSV while preserving pandas C-engine speed.
    """
    lines = [ln for ln in head_text.splitlines() if ln.strip()]
    if not lines:
        return ",", "."

    first_line = lines[0]
    counts = {sep: first_line.count(sep) for sep in (",", ";", "\t")}
    best_sep, best_count = max(counts.items(), key=lambda kv: kv[1])
    sep = best_sep if best_count > 0 else ","

    decimal = "."
    if sep != ",":
        for sample_line in lines[1:40]:
            for raw_tok in sample_line.split(sep):
                tok = raw_tok.strip().strip('"').strip("'")
                if _COMMA_DECIMAL_TOKEN_RE.match(tok):
                    decimal = ","
                    break
            if decimal == ",":
                break

    return sep, decimal


def _coerce_comma_decimal_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Universal numeric sanitizer: converts any known numeric spirometry/ML columns
    stored as strings with European comma decimals (e.g. `'184,5'`) into `float64`.
    """
    mutated = False
    out = df
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(out[col]):
            continue
        col_low = str(col).strip().lower()
        is_target_numeric = (
            col_low in _NUMERIC_COL_NAMES_LOWER
            or col_low.endswith("_value")
            or col_low.endswith("_consistency")
            or col_low.endswith("_available")
            or col_low.endswith("_per_kg")
        )
        if not is_target_numeric:
            continue

        if not mutated:
            out = df.copy()
            mutated = True

        s_raw = out[col]
        cleaned = (
            s_raw.astype(str)
            .str.strip()
            .str.replace(",", ".", regex=False)
            .where(s_raw.notna(), other=np.nan)
        )
        out[col] = pd.to_numeric(cleaned, errors="coerce")

    return out


def _convert_xlsx_via_csv_stream(raw_bytes: bytes) -> pd.DataFrame:
    """
    Fast `.xlsx -> in-memory CSV -> pandas C-engine` preprocessor using `xlsx2csv`
    (backed by Python's C `expat` XML parser), avoiding `openpyxl` Cell overhead on
    multi-hundred-thousand-row workbooks.
    """
    if Xlsx2csv is None:
        raise RuntimeError("xlsx2csv unavailable")

    converter = Xlsx2csv(
        BytesIO(raw_bytes),
        outputencoding="utf-8",
        skip_empty_lines=True,
    )
    sheets = getattr(converter.workbook, "sheets", []) or []
    sheet_indices = [int(s.get("index", idx + 1)) for idx, s in enumerate(sheets)] or [1]

    first_df: pd.DataFrame | None = None
    for s_idx in sheet_indices:
        csv_buf = StringIO()
        converter.convert(csv_buf, sheetid=s_idx)
        csv_text = csv_buf.getvalue()
        if not csv_text.strip():
            continue
        df_cand = pd.read_csv(StringIO(csv_text), low_memory=False)
        if df_cand.empty:
            continue
        if first_df is None:
            first_df = df_cand
        lower_cols = {str(c).strip().lower() for c in df_cand.columns}
        if "time" in lower_cols and "flow" in lower_cols:
            return df_cand
        if len(sheet_indices) == 1:
            return df_cand

    if first_df is not None:
        return first_df
    return pd.DataFrame()


def _get_cached_dataframe(digest: str) -> pd.DataFrame | None:
    with _PARSE_CACHE_LOCK:
        mem_df = _PARSE_MEM_CACHE.get(digest)
        if mem_df is not None:
            _PARSE_MEM_CACHE.move_to_end(digest)
            return mem_df.copy()

    cache_file = _PARSE_CACHE_DIR / f"{digest}.pkl"
    if cache_file.exists():
        try:
            disk_df = pd.read_pickle(cache_file)
            if isinstance(disk_df, pd.DataFrame) and not disk_df.empty:
                with _PARSE_CACHE_LOCK:
                    _PARSE_MEM_CACHE[digest] = disk_df
                    _PARSE_MEM_CACHE.move_to_end(digest)
                    while len(_PARSE_MEM_CACHE) > _MAX_MEM_PARSED_FILES:
                        _PARSE_MEM_CACHE.popitem(last=False)
                return disk_df.copy()
        except Exception:
            pass
    return None


def _save_cached_dataframe(digest: str, df: pd.DataFrame) -> None:
    with _PARSE_CACHE_LOCK:
        _PARSE_MEM_CACHE[digest] = df
        _PARSE_MEM_CACHE.move_to_end(digest)
        while len(_PARSE_MEM_CACHE) > _MAX_MEM_PARSED_FILES:
            _PARSE_MEM_CACHE.popitem(last=False)

    try:
        _PARSE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        target = _PARSE_CACHE_DIR / f"{digest}.pkl"
        if not target.exists():
            df.to_pickle(target)
            existing = sorted(
                _PARSE_CACHE_DIR.glob("*.pkl"),
                key=lambda p: p.stat().st_mtime,
            )
            while len(existing) > _MAX_DISK_PARSED_FILES:
                oldest = existing.pop(0)
                oldest.unlink(missing_ok=True)
    except Exception:
        pass


def _read_uploaded_dataframe(filename: str, raw_bytes: bytes) -> pd.DataFrame:
    """
    Parse an uploaded `.csv`, `.xlsx`, or `.xls` file into a sanitized DataFrame:
    1. SHA-256 binary cache lookup for instant repeat analyses.
    2. Auto-detection of `;` / `,` / `\\t` delimiters and `,` / `.` decimals on CSVs.
    3. Fast `.xlsx -> CSV` C-expat streaming conversion (`xlsx2csv`) with `openpyxl` fallback.
    4. Universal comma-decimal coercion across all numeric spirometry columns.
    """
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty (0 bytes).")

    suffix = Path(filename).suffix.lower()
    if suffix not in _ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unsupported file extension '{suffix or '<none>'}'. "
                "Please upload a .xlsx, .xls, or .csv spirometry file."
            ),
        )

    digest = hashlib.sha256(raw_bytes).hexdigest()
    cached = _get_cached_dataframe(digest)
    if cached is not None:
        return cached

    try:
        if suffix == ".csv":
            head_text = raw_bytes[:32768].decode("utf-8-sig", errors="replace")
            sep, decimal = _detect_csv_format(head_text)
            try:
                df = pd.read_csv(
                    BytesIO(raw_bytes),
                    sep=sep,
                    decimal=decimal,
                    encoding="utf-8-sig",
                    low_memory=False,
                )
            except UnicodeDecodeError:
                df = pd.read_csv(
                    BytesIO(raw_bytes),
                    sep=sep,
                    decimal=decimal,
                    encoding="latin-1",
                    low_memory=False,
                )
        elif suffix in (".xlsx", ".xls") and _HAS_CALAMINE:
            try:
                excel_file = pd.ExcelFile(BytesIO(raw_bytes), engine="calamine")
                chosen_sheet: str | int = 0
                if len(excel_file.sheet_names) > 1:
                    for sheet_name in excel_file.sheet_names:
                        preview = excel_file.parse(sheet_name=sheet_name, nrows=2)
                        lower_cols = {str(c).strip().lower() for c in preview.columns}
                        if "time" in lower_cols and "flow" in lower_cols:
                            chosen_sheet = sheet_name
                            break
                df = excel_file.parse(sheet_name=chosen_sheet)
            except Exception:
                if suffix == ".xlsx" and Xlsx2csv is not None:
                    df = _convert_xlsx_via_csv_stream(raw_bytes)
                else:
                    excel_file = pd.ExcelFile(BytesIO(raw_bytes))
                    df = excel_file.parse(sheet_name=0)
        elif suffix == ".xlsx" and Xlsx2csv is not None:
            try:
                df = _convert_xlsx_via_csv_stream(raw_bytes)
            except Exception:
                excel_file = pd.ExcelFile(BytesIO(raw_bytes))
                df = excel_file.parse(sheet_name=0)
        else:
            excel_file = pd.ExcelFile(BytesIO(raw_bytes))
            chosen_sheet: str | int = 0
            if len(excel_file.sheet_names) > 1:
                for sheet_name in excel_file.sheet_names:
                    preview = excel_file.parse(sheet_name=sheet_name, nrows=2)
                    lower_cols = {str(c).strip().lower() for c in preview.columns}
                    if "time" in lower_cols and "flow" in lower_cols:
                        chosen_sheet = sheet_name
                        break
            df = excel_file.parse(sheet_name=chosen_sheet)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Failed to parse '{filename}': {exc}",
        ) from exc

    if df.empty:
        raise HTTPException(
            status_code=422,
            detail=f"Uploaded file '{filename}' contains no data rows.",
        )

    df = _normalize_signal_column_aliases(df)
    df = _coerce_comma_decimal_columns(df)
    _save_cached_dataframe(digest, df)
    return df.copy()


def _normalize_signal_column_aliases(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize common case variants on time-series uploads without altering feature matrices."""
    col_map: dict[str, str] = {}
    existing = {str(c) for c in df.columns}
    lower_lookup = {str(c).strip().lower(): str(c) for c in df.columns}

    has_signal = "time" in lower_lookup and "flow" in lower_lookup
    if not has_signal:
        return df

    canonical_targets = (
        ("time", "Time"),
        ("flow", "flow"),
        ("volume", "Volume"),
        ("animal", "Animal"),
        ("sex", "Sex"),
        ("file", "File"),
        ("body mass", "Body mass"),
        ("body_mass", "Body mass"),
        ("respiracion_id", "Respiracion_ID"),
        ("espirometria_id", "Espirometria_ID"),
    )
    for lower_key, target_name in canonical_targets:
        if target_name not in existing and lower_key in lower_lookup:
            col_map[lower_lookup[lower_key]] = target_name

    return df.rename(columns=col_map) if col_map else df


def _find_phase_switch_index(
    flow: np.ndarray,
    exp_peak_idx: int,
    insp_peak_idx: int,
) -> int | None:
    """Locate the expiratory-to-inspiratory zero-crossing index between PEF and PIF."""
    n = len(flow)
    if n < 2:
        return None
    lo = min(exp_peak_idx, insp_peak_idx)
    hi = max(exp_peak_idx, insp_peak_idx)
    if hi <= lo:
        return int(np.argmin(np.abs(flow)))

    segment = flow[lo : hi + 1]
    signs = np.signbit(segment)
    crossings = np.flatnonzero(signs[:-1] != signs[1:])
    if crossings.size > 0:
        c0 = int(crossings[0])
        cand_a = lo + c0
        cand_b = min(lo + c0 + 1, hi)
        return cand_a if abs(flow[cand_a]) <= abs(flow[cand_b]) else cand_b
    return lo + int(np.argmin(np.abs(segment)))


def decimate_breath_curves(
    t_rel_s: np.ndarray,
    flow_ls: np.ndarray,
    volume_l: np.ndarray,
    *,
    pinned_indices: set[int],
    max_points: int = MAX_CURVE_POINTS,
) -> tuple[np.ndarray, DecimationMethod]:
    """
    Hybrid LTTB + Min-Max / Landmark peak-preserving decimator (`<= max_points` samples).

    - Preserves smooth visual geometry simultaneously in Flow-Time, Volume-Time,
      and the Flow-Volume loop via joint normalized triangle areas (LTTB).
    - Boosts bucket-local min/max flow spikes so transient respiratory notches are kept.
    - Explicitly pins exact physiological extrema (`0`, `N-1`, `-PEF`, `+PIF`,
      `V_min`, `V_max`, and phase zero-crossing) with zero peak attenuation.
    """
    n = len(t_rel_s)
    if n <= max_points:
        return np.arange(n, dtype=int), "none"

    t_span = float(t_rel_s[-1] - t_rel_s[0])
    t_norm = (t_rel_s - t_rel_s[0]) / (t_span if t_span > 1e-12 else 1.0)

    f_min, f_max = float(np.min(flow_ls)), float(np.max(flow_ls))
    f_span = f_max - f_min
    f_norm = (flow_ls - f_min) / (f_span if f_span > 1e-12 else 1.0)

    v_min, v_max = float(np.min(volume_l)), float(np.max(volume_l))
    v_span = v_max - v_min
    v_norm = (volume_l - v_min) / (v_span if v_span > 1e-12 else 1.0)

    selected = np.empty(max_points, dtype=int)
    selected[0] = 0
    selected[-1] = n - 1

    n_buckets = max_points - 2
    edges = np.linspace(1, n - 1, n_buckets + 1)
    starts = np.floor(edges[:-1]).astype(int)
    ends = np.floor(edges[1:]).astype(int)
    ends = np.maximum(ends, starts + 1)
    ends[-1] = n - 1

    prev_idx = 0
    for b in range(n_buckets):
        s_idx = int(starts[b])
        e_idx = int(ends[b])

        if b + 1 < n_buckets:
            ns = int(starts[b + 1])
            ne = int(ends[b + 1])
            avg_t = float(np.mean(t_norm[ns:ne]))
            avg_f = float(np.mean(f_norm[ns:ne]))
            avg_v = float(np.mean(v_norm[ns:ne]))
        else:
            avg_t = float(t_norm[-1])
            avg_f = float(f_norm[-1])
            avg_v = float(v_norm[-1])

        ta = float(t_norm[prev_idx])
        fa = float(f_norm[prev_idx])
        va = float(v_norm[prev_idx])

        cand_t = t_norm[s_idx:e_idx]
        cand_f = f_norm[s_idx:e_idx]
        cand_v = v_norm[s_idx:e_idx]

        area_ft = np.abs((ta - avg_t) * (cand_f - fa) - (ta - cand_t) * (avg_f - fa))
        area_fv = np.abs((va - avg_v) * (cand_f - fa) - (va - cand_v) * (avg_f - fa))
        score = area_ft + 0.5 * area_fv

        # Reinforce bucket min/max flow extrema (min-max binning synergy)
        local_min_rel = int(np.argmin(cand_f))
        local_max_rel = int(np.argmax(cand_f))
        score[local_min_rel] *= 1.15
        score[local_max_rel] *= 1.15

        best_idx = s_idx + int(np.argmax(score))
        selected[b + 1] = best_idx
        prev_idx = best_idx

    # Deduplicate if very narrow buckets collided, backfilling from unused indices
    unique_sel = np.unique(selected)
    if len(unique_sel) < max_points:
        used = set(int(i) for i in unique_sel)
        for cand in np.linspace(1, n - 2, max_points * 2, dtype=int):
            c_int = int(cand)
            if c_int not in used:
                used.add(c_int)
                if len(used) == max_points:
                    break
        unique_sel = np.array(sorted(used), dtype=int)

    # Guarantee exact preservation of all pinned physiological extrema within <= max_points
    valid_pins = {int(idx) for idx in pinned_indices if 0 <= int(idx) < n}
    valid_pins.update({0, n - 1})
    sel_set = set(int(i) for i in unique_sel)

    for pin in sorted(valid_pins):
        if pin in sel_set:
            continue
        replaceable = [idx for idx in unique_sel if int(idx) not in valid_pins]
        if not replaceable:
            break
        nearest = min(replaceable, key=lambda idx: abs(int(idx) - pin))
        sel_set.remove(int(nearest))
        sel_set.add(pin)
        unique_sel = np.array(sorted(sel_set), dtype=int)

    return np.array(sorted(sel_set)[:max_points], dtype=int), "lttb_minmax_peak_preserving"


def _build_curves_for_breaths(
    fahlman_df: pd.DataFrame,
    breath_df: pd.DataFrame,
) -> list[BreathCurvesRecord]:
    """Extract and decimate Flow-Time, Volume-Time, and Flow-Volume curves per breath."""
    if (
        fahlman_df.empty
        or breath_df.empty
        or "Time" not in fahlman_df.columns
        or "flow" not in fahlman_df.columns
        or "Espirometria_ID" not in fahlman_df.columns
        or "Respiracion_ID" not in fahlman_df.columns
    ):
        return []

    grouped_waves: dict[tuple[int, int], pd.DataFrame] = {}
    for (esp_raw, resp_raw), sub_df in fahlman_df.groupby(
        ["Espirometria_ID", "Respiracion_ID"], sort=False
    ):
        esp_i = _clean_int(esp_raw, default=-1)
        resp_i = _clean_int(resp_raw, default=-1)
        if esp_i >= 0 and resp_i >= 0:
            grouped_waves[(esp_i, resp_i)] = sub_df

    curves_out: list[BreathCurvesRecord] = []
    for _, b_row in breath_df.iterrows():
        esp_id = _clean_int(b_row.get("Espirometria_ID"), default=1)
        resp_id = _clean_int(b_row.get("Respiracion_ID"), default=1)
        sub = grouped_waves.get((esp_id, resp_id))
        if sub is None or sub.empty:
            continue

        t_raw = pd.to_numeric(sub["Time"], errors="coerce").to_numpy(dtype=float)
        f_raw = pd.to_numeric(sub["flow"], errors="coerce").to_numpy(dtype=float)
        valid_mask = np.isfinite(t_raw) & np.isfinite(f_raw)
        if int(np.sum(valid_mask)) < 2:
            continue

        t_clean = t_raw[valid_mask]
        f_clean = f_raw[valid_mask]
        time_info = core.normalize_time_axis(t_clean)
        t_abs_s = time_info.time_s
        t_rel_s = t_abs_s - float(t_abs_s[0])

        raw_vol_arr: np.ndarray | None = None
        if "Volume" in sub.columns:
            v_cand = pd.to_numeric(sub["Volume"], errors="coerce").to_numpy(dtype=float)[valid_mask]
            if np.all(np.isfinite(v_cand)):
                raw_vol_arr = v_cand
        v_clean = core.compute_breath_volume(
            t_abs_s,
            f_clean,
            raw_volume=raw_vol_arr,
            mode="zero_start",
        )

        raw_n = len(t_rel_s)
        exp_peak_idx = int(np.argmin(f_clean))
        insp_peak_idx = int(np.argmax(f_clean))
        vol_min_idx = int(np.argmin(v_clean))
        vol_max_idx = int(np.argmax(v_clean))
        phase_idx = _find_phase_switch_index(f_clean, exp_peak_idx, insp_peak_idx)

        pins = {0, raw_n - 1, exp_peak_idx, insp_peak_idx, vol_min_idx, vol_max_idx}
        if phase_idx is not None:
            pins.add(phase_idx)

        keep_idx, method = decimate_breath_curves(
            t_rel_s,
            f_clean,
            v_clean,
            pinned_indices=pins,
            max_points=MAX_CURVE_POINTS,
        )

        t_dec = [round(float(x), 6) for x in t_rel_s[keep_idx]]
        f_dec = [round(float(x), 6) for x in f_clean[keep_idx]]
        v_dec = [round(float(x), 6) for x in v_clean[keep_idx]]

        hz_val = _clean_float(
            sub["Herzios"].iloc[0] if "Herzios" in sub.columns else time_info.fs_hz,
            ndigits=2,
        )

        landmarks = BreathLandmarks(
            abs_start_time_s=round(float(t_abs_s[0]), 6),
            abs_end_time_s=round(float(t_abs_s[-1]), 6),
            duration_s=round(float(t_rel_s[-1]), 6),
            phase_switch_time_s=round(float(t_rel_s[phase_idx]), 6) if phase_idx is not None else None,
            phase_switch_flow_ls=round(float(f_clean[phase_idx]), 6) if phase_idx is not None else None,
            phase_switch_volume_l=round(float(v_clean[phase_idx]), 6) if phase_idx is not None else None,
            pef_time_s=round(float(t_rel_s[exp_peak_idx]), 6),
            pef_flow_ls=round(float(f_clean[exp_peak_idx]), 6),
            pef_volume_l=round(float(v_clean[exp_peak_idx]), 6),
            pif_time_s=round(float(t_rel_s[insp_peak_idx]), 6),
            pif_flow_ls=round(float(f_clean[insp_peak_idx]), 6),
            pif_volume_l=round(float(v_clean[insp_peak_idx]), 6),
        )

        pred_label = _clean_health_label(b_row.get("Predicted_Health"))
        q_flag = _clean_str(b_row.get("quality_flag"), default="OK")

        curves_out.append(
            BreathCurvesRecord(
                Breath_UID=_clean_str(b_row.get("Breath_UID"), default=f"E{esp_id}-B{resp_id}"),
                Espirometria_ID=esp_id,
                Respiracion_ID=resp_id,
                Animal=_clean_str(b_row.get("Animal"), default="Unknown"),
                File=_clean_str(b_row.get("File"), default="session_1"),
                Predicted_Health=pred_label,
                quality_flag=q_flag,
                sampling_rate_hz=hz_val,
                raw_n_points=raw_n,
                n_points=len(keep_idx),
                decimation_method=method,
                landmarks=landmarks,
                flow_time=FlowTimeCurve(t_s=t_dec, flow_ls=f_dec),
                volume_time=VolumeTimeCurve(t_s=t_dec, volume_l=v_dec),
                flow_volume_loop=FlowVolumeLoop(volume_l=v_dec, flow_ls=f_dec),
            )
        )

    return curves_out


def _extract_fahlman_breath_lookup(
    fahlman_df: pd.DataFrame,
) -> dict[tuple[int, int], dict[str, Any]]:
    """Index per-breath Fahlman metrics by `(Espirometria_ID, Respiracion_ID)`."""
    if (
        fahlman_df.empty
        or "Espirometria_ID" not in fahlman_df.columns
        or "Respiracion_ID" not in fahlman_df.columns
    ):
        return {}

    metric_cols = [
        c
        for c in (
            *core.FAHLMAN_METRIC_COLS,
            "Herzios",
            "quality_flag",
            "leak_ratio",
            "clinical_warning",
        )
        if c in fahlman_df.columns
    ]
    if not metric_cols:
        return {}

    first_rows = (
        fahlman_df.groupby(["Espirometria_ID", "Respiracion_ID"], sort=False)[metric_cols]
        .first()
        .reset_index()
    )
    lookup: dict[tuple[int, int], dict[str, Any]] = {}
    for _, row in first_rows.iterrows():
        key = (
            _clean_int(row["Espirometria_ID"], default=-1),
            _clean_int(row["Respiracion_ID"], default=-1),
        )
        lookup[key] = row.to_dict()
    return lookup


def _build_structured_records(
    prediction: PredictionOutput,
    fahlman_df: pd.DataFrame,
    regime: RegimeType,
) -> tuple[
    list[SessionRecord],
    list[AnimalRecord],
    list[BreathRecord],
    pd.DataFrame,
    KpiSummary,
]:
    """Transform `PredictionOutput` + `fahlman_df` into typed API records and KPI summary."""
    default_submodel = (
        "primary_mass_normalized" if regime == "beached" else _CAPTIVE_DEFAULT_SUBMODEL
    )
    default_threshold = 0.325 if regime == "beached" else _CAPTIVE_DEFAULT_THRESHOLD
    fahlman_lookup = _extract_fahlman_breath_lookup(fahlman_df)

    breath_records: list[BreathRecord] = []
    enriched_breath_rows: list[dict[str, Any]] = []

    for _, row in prediction.breath_df.iterrows():
        esp_id = _clean_int(row.get("Espirometria_ID"), default=1)
        resp_id = _clean_int(row.get("Respiracion_ID"), default=1)
        f_info = fahlman_lookup.get((esp_id, resp_id), {})

        submodel = _clean_str(row.get("Model_Used"), default=default_submodel)
        opt_thr = _clean_float(row.get("Optimal_Threshold"), ndigits=4) or default_threshold

        ve_val = _clean_float(f_info.get("VE"), ndigits=4)
        vi_val = _clean_float(f_info.get("Vi"), ndigits=4)

        leak_val = _clean_float(
            row.get("leak_ratio", f_info.get("leak_ratio")),
            ndigits=4,
        )
        if leak_val is None and ve_val is not None and vi_val is not None:
            denom = max(abs(ve_val), abs(vi_val))
            if denom > 1e-9:
                leak_val = round(abs(vi_val - ve_val) / denom, 4)

        q_flag = _clean_str(
            row.get("quality_flag", f_info.get("quality_flag")),
            default="OK",
        )
        c_warn = _clean_str(
            row.get("clinical_warning", f_info.get("clinical_warning")),
            default="",
        )
        f2025_prob = _clean_float(row.get("Fahlman_2025_Prob_Sick"), ndigits=6)
        f2025_pred_raw = _clean_str(row.get("Fahlman_2025_Pred"))
        f2025_pred = f2025_pred_raw if f2025_pred_raw else None

        pef_val = _clean_float(f_info.get("PEF"), ndigits=4)
        pif_val = _clean_float(f_info.get("PIF"), ndigits=4)
        t75_25_val = _clean_float(f_info.get("T75-25VE"), ndigits=4)
        rdec_ef_val = _clean_float(f_info.get("Rdec-ef"), ndigits=4)
        vpif_val = _clean_float(f_info.get("Vpif"), ndigits=4)
        tb_val = _clean_float(f_info.get("Tb"), ndigits=4)
        te_val = _clean_float(f_info.get("Te"), ndigits=4)
        ti_val = _clean_float(f_info.get("Ti"), ndigits=4)
        hz_val = _clean_float(f_info.get("Herzios"), ndigits=2)

        b_rec = BreathRecord(
            Espirometria_ID=esp_id,
            File=_clean_str(row.get("File"), default="session_1"),
            Respiracion_ID=resp_id,
            Breath_UID=_clean_str(row.get("Breath_UID"), default=f"E{esp_id}-B{resp_id}"),
            Animal=_clean_str(row.get("Animal"), default="Unknown"),
            Sex=_clean_str(row.get("Sex"), default="Unknown"),
            Body_mass=_clean_float(row.get("Body_mass"), ndigits=2),
            Model_Used=submodel,
            submodel=submodel,
            Optimal_Threshold=opt_thr,
            Predicted_Health=_clean_health_label(row.get("Predicted_Health")),
            Probability_Healthy=_clean_float(row.get("Probability_Healthy"), ndigits=6) or 0.0,
            Probability_Sick=_clean_float(row.get("Probability_Sick"), ndigits=6) or 0.0,
            Confidence=_clean_float(row.get("Confidence"), ndigits=6) or 0.0,
            Fahlman_2025_Prob_Sick=f2025_prob,
            Fahlman_2025_Pred=f2025_pred,
            quality_flag=q_flag,
            leak_ratio=leak_val,
            clinical_warning=c_warn,
            PEF=pef_val,
            PIF=pif_val,
            VE=ve_val,
            Vi=vi_val,
            **{"T75-25VE": t75_25_val, "Rdec-ef": rdec_ef_val},
            Vpif=vpif_val,
            Tb=tb_val,
            Te=te_val,
            Ti=ti_val,
            Herzios=hz_val,
        )
        breath_records.append(b_rec)

        excel_row = b_rec.model_dump(by_alias=True)
        for extra_col in core.FAHLMAN_METRIC_COLS:
            if extra_col not in excel_row and extra_col in f_info:
                excel_row[extra_col] = _clean_float(f_info.get(extra_col), ndigits=4)
        enriched_breath_rows.append(excel_row)

    # QC counts per session and per animal when captive mode omits QC columns
    qc_by_session: dict[int, tuple[int, int]] = {}
    qc_by_animal: dict[str, tuple[int, int]] = {}
    for br in breath_records:
        s_ok, s_fl = qc_by_session.get(br.Espirometria_ID, (0, 0))
        if br.quality_flag == "OK":
            qc_by_session[br.Espirometria_ID] = (s_ok + 1, s_fl)
        else:
            qc_by_session[br.Espirometria_ID] = (s_ok, s_fl + 1)

        a_ok, a_fl = qc_by_animal.get(br.Animal, (0, 0))
        if br.quality_flag == "OK":
            qc_by_animal[br.Animal] = (a_ok + 1, a_fl)
        else:
            qc_by_animal[br.Animal] = (a_ok, a_fl + 1)

    session_records: list[SessionRecord] = []
    for _, row in prediction.session_df.iterrows():
        esp_id = _clean_int(row.get("Espirometria_ID"), default=1)
        submodel = _clean_str(row.get("Model_Used"), default=default_submodel)
        opt_thr = _clean_float(row.get("Optimal_Threshold"), ndigits=4) or default_threshold
        fb_ok, fb_fl = qc_by_session.get(esp_id, (0, 0))
        ok_qc = (
            _clean_int(row.get("OK_QC_Breaths"), default=fb_ok)
            if "OK_QC_Breaths" in row
            else fb_ok
        )
        fl_qc = (
            _clean_int(row.get("Flagged_QC_Breaths"), default=fb_fl)
            if "Flagged_QC_Breaths" in row
            else fb_fl
        )
        f2025_pred_raw = _clean_str(row.get("Fahlman_2025_Pred"))
        session_records.append(
            SessionRecord(
                Espirometria_ID=esp_id,
                File=_clean_str(row.get("File"), default="session_1"),
                Animal=_clean_str(row.get("Animal"), default="Unknown"),
                Model_Used=submodel,
                submodel=submodel,
                Optimal_Threshold=opt_thr,
                Total_Breaths=_clean_int(row.get("Total_Breaths")),
                Healthy_Breaths=_clean_int(row.get("Healthy_Breaths")),
                Sick_Breaths=_clean_int(row.get("Sick_Breaths")),
                Predicted_Health=_clean_health_label(row.get("Predicted_Health")),
                Tie_Broken=bool(row.get("Tie_Broken", False)),
                Breath_Agreement=_clean_float(row.get("Breath_Agreement"), ndigits=6) or 0.0,
                Mean_Probability_Healthy=_clean_float(
                    row.get("Mean_Probability_Healthy"), ndigits=6
                )
                or 0.0,
                Mean_Probability_Sick=_clean_float(
                    row.get("Mean_Probability_Sick"), ndigits=6
                )
                or 0.0,
                Mean_Fahlman_2025_Prob_Sick=_clean_float(
                    row.get("Mean_Fahlman_2025_Prob_Sick"), ndigits=6
                ),
                Fahlman_2025_Pred=f2025_pred_raw if f2025_pred_raw else None,
                OK_QC_Breaths=ok_qc,
                Flagged_QC_Breaths=fl_qc,
            )
        )

    animal_records: list[AnimalRecord] = []
    for _, row in prediction.animal_df.iterrows():
        animal_name = _clean_str(row.get("Animal"), default="Unknown")
        submodel = _clean_str(row.get("Model_Used"), default=default_submodel)
        opt_thr = _clean_float(row.get("Optimal_Threshold"), ndigits=4) or default_threshold
        fb_ok, fb_fl = qc_by_animal.get(animal_name, (0, 0))
        ok_qc = (
            _clean_int(row.get("OK_QC_Breaths"), default=fb_ok)
            if "OK_QC_Breaths" in row
            else fb_ok
        )
        fl_qc = (
            _clean_int(row.get("Flagged_QC_Breaths"), default=fb_fl)
            if "Flagged_QC_Breaths" in row
            else fb_fl
        )
        f2025_pred_raw = _clean_str(row.get("Fahlman_2025_Pred"))
        animal_records.append(
            AnimalRecord(
                Animal=animal_name,
                Sex=_clean_str(row.get("Sex"), default="Unknown"),
                Body_mass=_clean_float(row.get("Body_mass"), ndigits=2),
                Model_Used=submodel,
                submodel=submodel,
                Optimal_Threshold=opt_thr,
                N_Files=_clean_int(row.get("N_Files"), default=1),
                Total_Breaths=_clean_int(row.get("Total_Breaths")),
                Healthy_Breaths=_clean_int(row.get("Healthy_Breaths")),
                Sick_Breaths=_clean_int(row.get("Sick_Breaths")),
                Predicted_Health=_clean_health_label(row.get("Predicted_Health")),
                Tie_Broken=bool(row.get("Tie_Broken", False)),
                Mixed_Sessions=bool(row.get("Mixed_Sessions", False)),
                Breath_Agreement=_clean_float(row.get("Breath_Agreement"), ndigits=6) or 0.0,
                Mean_Probability_Healthy=_clean_float(
                    row.get("Mean_Probability_Healthy"), ndigits=6
                )
                or 0.0,
                Mean_Probability_Sick=_clean_float(
                    row.get("Mean_Probability_Sick"), ndigits=6
                )
                or 0.0,
                Mean_Class_Confidence=_clean_float(
                    row.get("Mean_Class_Confidence"), ndigits=6
                )
                or 0.0,
                Mean_Fahlman_2025_Prob_Sick=_clean_float(
                    row.get("Mean_Fahlman_2025_Prob_Sick"), ndigits=6
                ),
                Fahlman_2025_Pred=f2025_pred_raw if f2025_pred_raw else None,
                OK_QC_Breaths=ok_qc,
                Flagged_QC_Breaths=fl_qc,
            )
        )

    hz_values = sorted(
        {br.Herzios for br in breath_records if br.Herzios is not None and br.Herzios > 0}
    )
    submodels_used = list(dict.fromkeys(br.submodel for br in breath_records if br.submodel))

    probs_healthy = [br.Probability_Healthy for br in breath_records]
    probs_sick = [br.Probability_Sick for br in breath_records]
    probs_f2025 = [
        br.Fahlman_2025_Prob_Sick
        for br in breath_records
        if br.Fahlman_2025_Prob_Sick is not None
    ]

    qc_ok_total = sum(1 for br in breath_records if br.quality_flag == "OK")
    qc_flagged_total = len(breath_records) - qc_ok_total
    mask_leak_total = sum(1 for br in breath_records if "MASK_LEAK" in br.quality_flag)

    kpi_summary = KpiSummary(
        regime=regime,
        total_sessions=len(session_records),
        healthy_sessions=sum(
            1 for sr in session_records if sr.Predicted_Health == "Healthy"
        ),
        sick_sessions=sum(1 for sr in session_records if sr.Predicted_Health == "Sick"),
        total_animals=len(animal_records),
        healthy_animals=sum(
            1 for ar in animal_records if ar.Predicted_Health == "Healthy"
        ),
        sick_animals=sum(1 for ar in animal_records if ar.Predicted_Health == "Sick"),
        mixed_sessions_animals=sum(1 for ar in animal_records if ar.Mixed_Sessions),
        total_breaths=len(breath_records),
        healthy_breaths=sum(
            1 for br in breath_records if br.Predicted_Health == "Healthy"
        ),
        sick_breaths=sum(1 for br in breath_records if br.Predicted_Health == "Sick"),
        qc_ok_breaths=qc_ok_total,
        qc_flagged_breaths=qc_flagged_total,
        mask_leak_breaths=mask_leak_total,
        mean_probability_healthy=(
            round(float(np.mean(probs_healthy)), 6) if probs_healthy else None
        ),
        mean_probability_sick=(
            round(float(np.mean(probs_sick)), 6) if probs_sick else None
        ),
        mean_fahlman_2025_prob_sick=(
            round(float(np.mean(probs_f2025)), 6) if probs_f2025 else None
        ),
        sampling_rates_hz=hz_values,
        submodels_used=submodels_used,
    )

    breath_diag_df = pd.DataFrame(enriched_breath_rows)
    return session_records, animal_records, breath_records, breath_diag_df, kpi_summary


def _build_excel_workbook_bytes(session: StoredAnalysisSession) -> bytes:
    """Render full multi-sheet diagnostic Excel workbook for veterinary download."""
    if session.excel_bytes is not None:
        return session.excel_bytes

    kpi_dict = session.kpi_summary.model_dump()
    meta_rows = [
        {"Field": "session_id", "Value": session.session_id},
        {"Field": "source_filename", "Value": session.filename},
        {"Field": "regime", "Value": session.regime},
        {"Field": "created_at_utc", "Value": session.created_at_utc},
    ]
    for k, v in kpi_dict.items():
        meta_rows.append(
            {
                "Field": k,
                "Value": ", ".join(str(x) for x in v) if isinstance(v, list) else v,
            }
        )
    kpi_df = pd.DataFrame(meta_rows)

    if session.breath_summary_df is None:
        session.breath_summary_df = (
            core.build_breath_summary(session.segmented_df)
            if not session.segmented_df.empty
            and "breath_id" in session.segmented_df.columns
            else pd.DataFrame()
        )
    if session.ml_features_df is None:
        session.ml_features_df = (
            core.extract_ml_breath_features(session.fahlman_df)
            if not session.fahlman_df.empty
            else pd.DataFrame()
        )

    buf = BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        kpi_df.to_excel(writer, sheet_name="Summary_KPI", index=False)
        session.prediction.animal_df.to_excel(
            writer, sheet_name="Diagnoses_By_Animal", index=False
        )
        session.prediction.session_df.to_excel(
            writer, sheet_name="Diagnoses_By_Session", index=False
        )
        session.breath_diagnostics_df.to_excel(
            writer, sheet_name="Diagnoses_By_Breath", index=False
        )
        if not session.breath_summary_df.empty:
            session.breath_summary_df.to_excel(
                writer, sheet_name="Breath_Summary", index=False
            )
        if not session.ml_features_df.empty:
            session.ml_features_df.to_excel(
                writer, sheet_name="ML_Features_88", index=False
            )
        if not session.fahlman_df.empty:
            total_rows = len(session.fahlman_df)
            if total_rows <= EXCEL_MAX_DATA_ROWS:
                session.fahlman_df.to_excel(
                    writer, sheet_name="Signal_Fahlman", index=False
                )
            else:
                n_parts = (total_rows + EXCEL_MAX_DATA_ROWS - 1) // EXCEL_MAX_DATA_ROWS
                for part_idx in range(n_parts):
                    start = part_idx * EXCEL_MAX_DATA_ROWS
                    end = min((part_idx + 1) * EXCEL_MAX_DATA_ROWS, total_rows)
                    sheet_title = f"Signal_Fahlman_{part_idx + 1}"
                    session.fahlman_df.iloc[start:end].to_excel(
                        writer, sheet_name=sheet_title, index=False
                    )

    xlsx_bytes = buf.getvalue()
    with _SESSION_LOCK:
        session.excel_bytes = xlsx_bytes
    return xlsx_bytes


@router.get(
    "/models/status",
    response_model=ModelsStatusResponse,
    summary="Verify captive and beached ML models and return validation metrics",
)
def get_models_status() -> ModelsStatusResponse:
    captive_status = _inspect_single_model("captive")
    beached_status = _inspect_single_model("beached")
    all_loaded = captive_status.loaded and beached_status.loaded
    return ModelsStatusResponse(
        status="ok" if all_loaded else "degraded",
        all_loaded=all_loaded,
        models=RegimeModelsMap(captive=captive_status, beached=beached_status),
    )


@router.post(
    "/analyze",
    response_model=AnalyzeResponse,
    summary="Run multi-regime spirometry segmentation, Fahlman metrics, ML inference, and curve decimation",
)
def analyze_spirometry(
    request: Request,
    file: UploadFile = File(
        ..., description="Spirometry workbook (.xlsx/.xls) or CSV (.csv)"
    ),
    regime: RegimeType = Form(
        default="captive",
        description="Clinical spirometry regime ('captive' or 'beached')",
    ),
) -> AnalyzeResponse:
    # Support optional query-string override `?regime=...` while keeping Form contract primary
    query_regime = request.query_params.get("regime")
    if query_regime is not None:
        if query_regime not in ("captive", "beached"):
            raise HTTPException(
                status_code=422,
                detail=f"Invalid regime '{query_regime}'. Expected 'captive' or 'beached'.",
            )
        regime = query_regime  # type: ignore[assignment]

    filename = _clean_str(file.filename, default="upload.csv")
    raw_bytes = file.file.read()
    df_input = _read_uploaded_dataframe(filename, raw_bytes)

    warnings_list: list[str] = []
    has_signal_cols = "Time" in df_input.columns and "flow" in df_input.columns
    has_precomputed_fahlman = (
        has_signal_cols
        and "Respiracion_ID" in df_input.columns
        and all(col in df_input.columns for col in core.FAHLMAN_METRIC_COLS)
    )

    try:
        if has_signal_cols:
            if has_precomputed_fahlman:
                fahlman_df = core.prepare_breath_data(df_input)
                segmented_df = fahlman_df
                prediction = (
                    predict_spirometry(fahlman_df, regime=regime)
                    if regime == "captive"
                    else predict_spirometry(df_input, regime=regime)
                )
            elif regime == "captive":
                segmented_df = core.segment_captive_workbook(df_input)
                fahlman_df = (
                    core.build_fahlman_sheet(segmented_df)
                    if not segmented_df.empty
                    else pd.DataFrame()
                )
                if fahlman_df.empty:
                    empty_df = pd.DataFrame()
                    prediction = PredictionOutput(empty_df, empty_df, [], [])
                    warnings_list.append(
                        "No valid respiratory cycles met physiological detection thresholds."
                    )
                else:
                    prediction = predict_spirometry(fahlman_df, regime="captive")
            else:
                prediction = predict_spirometry(df_input, regime="beached")
                segmented_df = core.segment_beached_workbook(df_input)
                fahlman_df = (
                    core.build_fahlman_sheet(
                        segmented_df, config=core.BEACHED_FAHLMAN_CONFIG
                    )
                    if not segmented_df.empty
                    else pd.DataFrame()
                )
                if prediction.breath_df.empty:
                    warnings_list.append(
                        "No valid respiratory cycles met physiological detection thresholds."
                    )
        else:
            segmented_df = pd.DataFrame()
            fahlman_df = pd.DataFrame()
            prediction = predict_spirometry(df_input, regime=regime)
            warnings_list.append(
                "Input contained pre-extracted breath features without raw Time/flow signal; waveform curves are omitted."
            )
    except ModelLoadError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except (MissingFeaturesError, ValueError, KeyError) as exc:
        raise HTTPException(
            status_code=422,
            detail=f"Unable to analyze spirometry input '{filename}': {exc}",
        ) from exc

    (
        session_records,
        animal_records,
        breath_records,
        breath_diag_df,
        kpi_summary,
    ) = _build_structured_records(prediction, fahlman_df, regime)

    if kpi_summary.mixed_sessions_animals > 0:
        warnings_list.append(
            f"{kpi_summary.mixed_sessions_animals} animal(s) exhibit conflicting diagnoses across sessions (Mixed_Sessions)."
        )
    if kpi_summary.qc_flagged_breaths > 0:
        warnings_list.append(
            f"{kpi_summary.qc_flagged_breaths} breath(s) triggered quality-control warnings."
        )

    curves = _build_curves_for_breaths(fahlman_df, prediction.breath_df)

    session_id = uuid.uuid4().hex
    created_at_utc = datetime.now(timezone.utc).isoformat()
    _store_session(
        StoredAnalysisSession(
            session_id=session_id,
            filename=filename,
            regime=regime,
            created_at_utc=created_at_utc,
            kpi_summary=kpi_summary,
            prediction=prediction,
            breath_diagnostics_df=breath_diag_df,
            segmented_df=segmented_df,
            fahlman_df=fahlman_df,
        )
    )

    return AnalyzeResponse(
        session_id=session_id,
        filename=filename,
        regime=regime,
        export_url=f"/api/export/{session_id}",
        kpi_summary=kpi_summary,
        session_records=session_records,
        animal_records=animal_records,
        breath_records=breath_records,
        curves=curves,
        warnings=warnings_list,
    )


@router.get(
    "/export/{session_id}",
    summary="Export complete multi-sheet Excel spirometry and diagnostic report",
    responses={
        200: {
            "content": {
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": {
                    "schema": {"type": "string", "format": "binary"}
                }
            },
            "description": "Multi-sheet Excel diagnostic workbook (.xlsx).",
        },
        404: {"description": "Session ID not found or expired."},
    },
)
def export_analysis_excel(session_id: str) -> Response:
    stored = _get_session(session_id)
    if stored is None:
        raise HTTPException(
            status_code=404,
            detail=f"Analysis session '{session_id}' not found or expired.",
        )

    xlsx_bytes = _build_excel_workbook_bytes(stored)
    safe_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(stored.filename).stem).strip("_")
    if not safe_stem:
        safe_stem = "spirometry"
    download_name = f"dolphin_report_{stored.regime}_{safe_stem}_{session_id[:8]}.xlsx"

    return Response(
        content=xlsx_bytes,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={
            "Content-Disposition": f'attachment; filename="{download_name}"',
        },
    )
