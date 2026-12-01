"""
core/features/fahlman.py

Cetacean respiratory phase detection, Fahlman et al. pulmonary function metrics (20 metrics + Hz),
and full 88-feature machine-learning feature extraction per breath.

Restores all 6 previously omitted ML features expected by `dolphin_rf_model_breath.pkl`:
- `flow_sign_changes`
- `time_positive_flow_ratio`
- `time_negative_flow_ratio`
- `PIF_PEF_ratio`         (SelectKBest ANOVA F = 44.12, p = 5.09e-10)
- `Ti_Te_ratio`           (SelectKBest ANOVA F = 21.68, p = 6.93e-06)
- `respiratory_efficiency`
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from core.preprocessing.signal import integrate_flow_to_volume, normalize_time_axis

RESPIRATORY_METRICS: list[str] = [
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

FAHLMAN_METRIC_COLS: list[str] = ["Herzios", *RESPIRATORY_METRICS]


@dataclass(frozen=True)
class FahlmanMetricsConfig:
    """Configuration for respiratory phase segmentation and Fahlman metric computation."""

    min_vol_for_midflow_l: float = 0.50
    relative_peak_volumes: bool = True
    min_phase_duration_s: float = 0.015
    max_gap_s: float = 0.010
    phase_flow_threshold_ls: float | None = None


BEACHED_FAHLMAN_CONFIG = FahlmanMetricsConfig(
    min_vol_for_midflow_l=0.15,
    relative_peak_volumes=True,
    min_phase_duration_s=0.015,
    max_gap_s=0.015,
    phase_flow_threshold_ls=0.05,
)


def identify_phases(
    flow: np.ndarray,
    time: np.ndarray,
    volume: np.ndarray,
    config: FahlmanMetricsConfig | None = None,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """
    Identify expiratory (`fase_esp`) and inspiratory (`fase_insp`) phases within
    a single segmented breath.

    Returns `(fase_esp, fase_insp)` where each phase is either `None` or a dict
    with keys `{'inicio', 'fin', 'flujo', 'tiempo', 'volumen'}`.
    """
    cfg = config or FahlmanMetricsConfig()
    f = np.asarray(flow, dtype=float)
    t = np.asarray(time, dtype=float)
    v = np.asarray(volume, dtype=float)

    if len(f) < 4:
        return None, None

    diffs = np.diff(t)
    pos_diffs = diffs[diffs > 0]
    dt_s = float(np.median(pos_diffs)) if len(pos_diffs) > 0 else 0.005

    # Sample-rate-scaled run continuity & minimum phase duration
    # At 200 Hz (dt=0.005s): max_gap_idx = 2, min_run_samples = 4 (> 3)
    max_gap_idx = max(1, int(round(cfg.max_gap_s / dt_s)))
    min_run_samples = max(2, int(round(cfg.min_phase_duration_s / dt_s)) + 1)

    def _contiguous_runs(indices: np.ndarray) -> list[list[int]]:
        if len(indices) == 0:
            return []
        groups: list[list[int]] = []
        cur: list[int] = [int(indices[0])]
        for i in range(1, len(indices)):
            if int(indices[i]) - int(indices[i - 1]) <= max_gap_idx:
                cur.append(int(indices[i]))
            else:
                if len(cur) >= min_run_samples:
                    groups.append(cur)
                cur = [int(indices[i])]
        if len(cur) >= min_run_samples:
            groups.append(cur)
        return groups

    if cfg.phase_flow_threshold_ls is not None:
        thr_abs = abs(float(cfg.phase_flow_threshold_ls))
        insp_mask = f >= thr_abs
        esp_mask = f <= -thr_abs
    else:
        pos = f[f > 0]
        neg = f[f < 0]
        thr_insp = float(np.percentile(pos, 25)) if len(pos) > 0 else 0.5
        thr_esp = float(np.percentile(neg, 75)) if len(neg) > 0 else -0.5
        insp_mask = f > thr_insp
        esp_mask = f < thr_esp

    fase_insp: dict[str, Any] | None = None
    grupos_i = _contiguous_runs(np.where(insp_mask)[0])
    if grupos_i:
        mejor_i = max(grupos_i, key=lambda g: abs(v[g[-1]] - v[g[0]]))
        s_i, e_i = mejor_i[0], mejor_i[-1]
        fase_insp = {
            "inicio": s_i,
            "fin": e_i,
            "flujo": f[s_i : e_i + 1],
            "tiempo": t[s_i : e_i + 1],
            "volumen": v[s_i : e_i + 1],
        }

    fase_esp: dict[str, Any] | None = None
    grupos_e = _contiguous_runs(np.where(esp_mask)[0])
    if grupos_e:
        mejor_e = max(grupos_e, key=lambda g: abs(v[g[0]] - v[g[-1]]))
        s_e, e_e = mejor_e[0], mejor_e[-1]
        fase_esp = {
            "inicio": s_e,
            "fin": e_e,
            "flujo": f[s_e : e_e + 1],
            "tiempo": t[s_e : e_e + 1],
            "volumen": v[s_e : e_e + 1],
        }

    return fase_esp, fase_insp


def calculate_fahlman_metrics(
    time: np.ndarray,
    flow: np.ndarray,
    volume: np.ndarray,
    fase_esp: dict[str, Any] | None,
    fase_insp: dict[str, Any] | None,
    config: FahlmanMetricsConfig | None = None,
) -> dict[str, float]:
    """
    Compute the 20 Fahlman et al. spirometry metrics for a single breath.

    Note on `Vpif` and `Vpef`:
    When `config.relative_peak_volumes=True` (default), `Vpef` is computed as the
    volume exhaled from start of expiration to PEF (`|V_e(0) - V_e(idx_pef)| >= 0`)
    and `Vpif` as the volume inhaled from start of inspiration to PIF
    (`|V_i(idx_pif) - V_i(0)| >= 0`), eliminating dependence on arbitrary sensor
    volume offset and aligning with `%Vpef = (Vpef / VE) * 100` and the pre-trained
    Random Forest split distribution.
    """
    cfg = config or FahlmanMetricsConfig()
    t = np.asarray(time, dtype=float)
    m: dict[str, float] = {}
    m["Tb"] = float(t[-1] - t[0]) if len(t) > 1 else np.nan

    # ── INSPIRATION ──────────────────────────────────────────────────────────
    if fase_insp is not None and len(fase_insp["flujo"]) > 0:
        fi = fase_insp
        m["Vi"] = float(abs(fi["volumen"][-1] - fi["volumen"][0]))
        m["Ti"] = float(fi["tiempo"][-1] - fi["tiempo"][0])
        m["PIF"] = float(np.max(fi["flujo"]))
        idx_pif = int(np.argmax(fi["flujo"]))
        m["Tpif"] = float(fi["tiempo"][idx_pif] - t[0])
        if cfg.relative_peak_volumes:
            m["Vpif"] = float(abs(fi["volumen"][idx_pif] - fi["volumen"][0]))
        else:
            m["Vpif"] = float(fi["volumen"][idx_pif])
        m["Rvi"] = m["Vi"] / m["Ti"] if m["Ti"] > 0 else np.nan
        dt_pif = float(fi["tiempo"][idx_pif] - fi["tiempo"][0])
        m["Rinc-if"] = m["PIF"] / dt_pif if (idx_pif > 0 and dt_pif > 0) else np.nan

        if m["Vi"] > cfg.min_vol_for_midflow_l:
            v0 = float(fi["volumen"][0])
            v25 = v0 + 0.25 * m["Vi"]
            v75 = v0 + 0.75 * m["Vi"]
            t25: float | None = None
            t75: float | None = None
            for i in range(len(fi["volumen"]) - 1):
                if t25 is None and fi["volumen"][i] <= v25 <= fi["volumen"][i + 1]:
                    t25 = float(
                        np.interp(v25, fi["volumen"][i : i + 2], fi["tiempo"][i : i + 2])
                    )
                if t75 is None and fi["volumen"][i] <= v75 <= fi["volumen"][i + 1]:
                    t75 = float(
                        np.interp(v75, fi["volumen"][i : i + 2], fi["tiempo"][i : i + 2])
                    )
            m["T25-75VI"] = (
                float(t75 - t25)
                if (t25 is not None and t75 is not None and t75 >= t25)
                else np.nan
            )
        else:
            m["T25-75VI"] = np.nan
    else:
        for k in ("Vi", "Ti", "PIF", "Tpif", "Vpif", "Rvi", "Rinc-if", "T25-75VI"):
            m[k] = np.nan

    # ── EXPIRATION ───────────────────────────────────────────────────────────
    if fase_esp is not None and len(fase_esp["flujo"]) > 0:
        fe = fase_esp
        m["VE"] = float(abs(fe["volumen"][0] - fe["volumen"][-1]))
        m["Te"] = float(fe["tiempo"][-1] - fe["tiempo"][0])
        m["PEF"] = float(abs(np.min(fe["flujo"])))
        idx_pef = int(np.argmin(fe["flujo"]))
        m["Tpef"] = float(fe["tiempo"][idx_pef] - t[0])
        vol_at_pef = float(abs(fe["volumen"][0] - fe["volumen"][idx_pef]))
        m["Vpef"] = vol_at_pef if cfg.relative_peak_volumes else float(fe["volumen"][idx_pef])
        m["Rve"] = -m["VE"] / m["Te"] if m["Te"] > 0 else np.nan

        dt_pef_inc = float(fe["tiempo"][idx_pef] - fe["tiempo"][0])
        m["Rinc-ef"] = (
            m["PEF"] / dt_pef_inc if (idx_pef > 0 and dt_pef_inc > 0) else np.nan
        )
        dt_pef_dec = float(fe["tiempo"][-1] - fe["tiempo"][idx_pef])
        m["Rdec-ef"] = (
            m["PEF"] / dt_pef_dec
            if (idx_pef < len(fe["flujo"]) - 1 and dt_pef_dec > 0)
            else np.nan
        )

        m["%Vpef"] = (vol_at_pef / m["VE"] * 100.0) if m["VE"] > 0 else np.nan

        if m["VE"] > cfg.min_vol_for_midflow_l:
            v0e = float(fe["volumen"][0])
            v75e = v0e - 0.25 * m["VE"]
            v25e = v0e - 0.75 * m["VE"]
            t75e: float | None = None
            t25e: float | None = None
            for i in range(len(fe["volumen"]) - 1):
                if t75e is None and fe["volumen"][i] >= v75e >= fe["volumen"][i + 1]:
                    t75e = float(
                        np.interp(
                            v75e,
                            fe["volumen"][i : i + 2][::-1],
                            fe["tiempo"][i : i + 2][::-1],
                        )
                    )
                if t25e is None and fe["volumen"][i] >= v25e >= fe["volumen"][i + 1]:
                    t25e = float(
                        np.interp(
                            v25e,
                            fe["volumen"][i : i + 2][::-1],
                            fe["tiempo"][i : i + 2][::-1],
                        )
                    )
            if t75e is not None and t25e is not None and t25e > t75e:
                m["T75-25VE"] = float(t25e - t75e)
                m["FEF25-75"] = (0.5 * m["VE"]) / m["T75-25VE"]
            else:
                m["T75-25VE"] = np.nan
                m["FEF25-75"] = np.nan
        else:
            m["T75-25VE"] = np.nan
            m["FEF25-75"] = np.nan
    else:
        for k in (
            "VE",
            "Te",
            "PEF",
            "Tpef",
            "Vpef",
            "Rve",
            "Rinc-ef",
            "Rdec-ef",
            "%Vpef",
            "T75-25VE",
            "FEF25-75",
        ):
            m[k] = np.nan

    return m


def _normalize_segmented_breaths_input(df_breaths: pd.DataFrame) -> pd.DataFrame:
    """
    Ensure `File`, `breath_id`, and `time2` exist so `build_fahlman_sheet()` and
    `build_breath_summary()` work seamlessly on both `segment_captive_recording()`
    output and pre-segmented research workbooks (`Summary.xlsx`, `datos_de_prueba.csv`).
    """
    out = df_breaths.copy()

    if "File" not in out.columns:
        if "Espirometria_ID" in out.columns:
            out["File"] = out["Espirometria_ID"].map(lambda v: f"espirometria_{v}")
        elif "Animal" in out.columns:
            out["File"] = out["Animal"].astype(str)
        else:
            out["File"] = "recording_1"

    if "breath_id" not in out.columns:
        if "Respiracion_ID" in out.columns:
            out["breath_id"] = pd.to_numeric(out["Respiracion_ID"], errors="coerce")
        elif "Resp" in out.columns:
            out["breath_id"] = pd.to_numeric(out["Resp"], errors="coerce")
        elif "Resp/animal" in out.columns:
            out["breath_id"] = pd.to_numeric(out["Resp/animal"], errors="coerce")
        else:
            raise KeyError(
                "Segmented DataFrame must contain 'breath_id', 'Respiracion_ID', or 'Resp'."
            )

    out = out[out["breath_id"].notna()].copy()
    if out.empty:
        return out

    if "time2" not in out.columns:
        if "Time" not in out.columns:
            raise KeyError("Segmented DataFrame must contain 'time2' or 'Time'.")
        from core.preprocessing.signal import normalize_time_axis

        grp_keys = (
            ["Espirometria_ID", "breath_id"]
            if "Espirometria_ID" in out.columns and out["Espirometria_ID"].notna().all()
            else ["File", "breath_id"]
        )
        time2_vals = np.zeros(len(out), dtype=float)
        for _, grp in out.groupby(grp_keys, sort=False):
            t_raw = pd.to_numeric(grp["Time"], errors="coerce").to_numpy(dtype=float)
            if len(t_raw) >= 2:
                t_s = normalize_time_axis(t_raw).time_s
            else:
                t_s = t_raw
            t_rel = t_s - float(np.nanmin(t_s))
            time2_vals[out.index.get_indexer(grp.index)] = t_rel
        out["time2"] = time2_vals

    return out


def build_fahlman_sheet(
    df_breaths: pd.DataFrame,
    config: FahlmanMetricsConfig | None = None,
) -> pd.DataFrame:
    """
    Construct the `Metricas_Fahlman` DataFrame from segmented breath samples:
    - Computes the 20 Fahlman metrics + sampling rate (`Herzios`) per `(File, breath_id)`
    - Assigns globally unique `Espirometria_ID` per `File` (or preserves input `Espirometria_ID`)
    - Assigns `Respiracion_ID` (preserving input `Respiracion_ID` when present, else `breath_id`)
    - Replaces `Time` with `time2` (seconds from breath onset)
    """
    if df_breaths.empty:
        return pd.DataFrame()

    norm_df = _normalize_segmented_breaths_input(df_breaths)
    if norm_df.empty:
        return pd.DataFrame()

    has_explicit_espiro = (
        "Espirometria_ID" in df_breaths.columns
        and df_breaths["Espirometria_ID"].notna().any()
    )
    has_explicit_resp = (
        "Respiracion_ID" in df_breaths.columns
        and df_breaths["Respiracion_ID"].notna().any()
    )
    has_explicit_hz = (
        "Herzios" in df_breaths.columns and df_breaths["Herzios"].notna().any()
    )

    cfg = config or FahlmanMetricsConfig()
    files_ordered = list(dict.fromkeys(norm_df["File"]))
    file_to_espiro = {f: i + 1 for i, f in enumerate(files_ordered)}

    grp_keys = (
        ["Espirometria_ID", "breath_id"]
        if has_explicit_espiro and norm_df["Espirometria_ID"].notna().all()
        else ["File", "breath_id"]
    )

    results: list[pd.DataFrame] = []
    for key_tuple, grp in norm_df.groupby(grp_keys, sort=False):
        bid = key_tuple[1]
        fname = str(grp["File"].iloc[0])
        grp_sorted = grp.sort_values("time2").copy()

        time_arr = grp_sorted["time2"].to_numpy(dtype=float)
        flow_arr = grp_sorted["flow"].to_numpy(dtype=float)
        vol_arr = grp_sorted["Volume"].to_numpy(dtype=float)

        dts = np.diff(time_arr)
        dts = dts[dts > 0]
        inferred_hz = (
            float(round(1.0 / float(np.median(dts)))) if len(dts) > 0 else np.nan
        )
        if has_explicit_hz and grp_sorted["Herzios"].notna().any():
            hz = float(grp_sorted["Herzios"].dropna().iloc[0])
        else:
            hz = inferred_hz

        fase_esp, fase_insp = identify_phases(flow_arr, time_arr, vol_arr, config=cfg)
        m = calculate_fahlman_metrics(
            time_arr, flow_arr, vol_arr, fase_esp, fase_insp, config=cfg
        )
        m["Herzios"] = hz

        for col in FAHLMAN_METRIC_COLS:
            val = m.get(col, np.nan)
            grp_sorted[col] = (
                round(float(val), 6)
                if val is not None and not (isinstance(val, float) and np.isnan(val))
                else np.nan
            )

        if has_explicit_resp and grp_sorted["Respiracion_ID"].notna().any():
            grp_sorted["Respiracion_ID"] = int(grp_sorted["Respiracion_ID"].dropna().iloc[0])
        else:
            grp_sorted["Respiracion_ID"] = int(bid)

        if has_explicit_espiro and grp_sorted["Espirometria_ID"].notna().any():
            grp_sorted["Espirometria_ID"] = int(grp_sorted["Espirometria_ID"].dropna().iloc[0])
        else:
            grp_sorted["Espirometria_ID"] = file_to_espiro[fname]

        results.append(grp_sorted)

    if not results:
        return pd.DataFrame()

    df_out = pd.concat(results, ignore_index=True)
    df_out = df_out.drop(columns=["Time"], errors="ignore")
    df_out = df_out.rename(columns={"time2": "Time"})

    base_cols = [
        c
        for c in (
            "Time",
            "Volume",
            "flow",
            "Animal",
            "Health",
            "Body mass",
            "Sex",
            "Resp/animal",
            "File",
            "breath_id",
        )
        if c in df_out.columns
    ]
    id_cols = ["Respiracion_ID", "Espirometria_ID"]
    extra = [
        c
        for c in df_out.columns
        if c not in base_cols + FAHLMAN_METRIC_COLS + id_cols
    ]
    return df_out[base_cols + FAHLMAN_METRIC_COLS + id_cols + extra]


def build_breath_summary(df_breaths: pd.DataFrame) -> pd.DataFrame:
    """
    Build a concise one-row-per-breath physiological summary table using
    trapezoidal flow integration.
    """
    if df_breaths.empty:
        return pd.DataFrame()

    norm_df = _normalize_segmented_breaths_input(df_breaths)
    if norm_df.empty:
        return pd.DataFrame()

    grp_keys = (
        ["Espirometria_ID", "breath_id"]
        if "Espirometria_ID" in norm_df.columns and norm_df["Espirometria_ID"].notna().all()
        else ["File", "breath_id"]
    )
    meta_cols = ["Animal", "Health", "Body mass", "Sex", "File"]
    rows: list[dict[str, Any]] = []

    for (_, bid), grp in norm_df.groupby(grp_keys, sort=False):
        grp_sorted = grp.sort_values("time2")
        t = grp_sorted["time2"].to_numpy(dtype=float)
        f = grp_sorted["flow"].to_numpy(dtype=float)

        vol = integrate_flow_to_volume(t, f, initial=0.0)
        i_vmin = int(np.argmin(vol))

        pef = float(f[: i_vmin + 1].min()) if i_vmin > 0 else np.nan
        pif = float(f[i_vmin:].max()) if i_vmin < len(f) - 1 else np.nan

        ve = float(abs(vol[i_vmin]))
        vi = float(vol[-1] - vol[i_vmin])

        tb = float(t[-1] - t[0]) if len(t) > 1 else 0.0
        te = float(t[i_vmin] - t[0])
        ti = float(tb - te)
        tpef = float(t[int(np.argmin(f))] - t[0]) if len(f) else np.nan
        tpif = (
            float(t[i_vmin + int(np.argmax(f[i_vmin:]))] - t[0])
            if i_vmin < len(f) - 1
            else np.nan
        )

        meta = {c: grp_sorted[c].iloc[0] for c in meta_cols if c in grp_sorted.columns}
        rows.append(
            {
                **meta,
                "breath_id": int(bid),
                "PEF_Ls": round(pef, 4) if not np.isnan(pef) else np.nan,
                "PIF_Ls": round(pif, 4) if not np.isnan(pif) else np.nan,
                "Ve_L": round(ve, 4),
                "Vi_L": round(vi, 4),
                "tb_s": round(tb, 4),
                "te_s": round(te, 4),
                "ti_s": round(ti, 4),
                "tPEF_s": round(tpef, 4) if not np.isnan(tpef) else np.nan,
                "tPIF_s": round(tpif, 4) if not np.isnan(tpif) else np.nan,
                "n_samples": len(grp_sorted),
            }
        )

    return pd.DataFrame(rows)


def extract_ml_breath_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate breath-level time-series + Fahlman columns into the complete
    88-feature tabular schema expected by `dolphin_rf_model_breath.pkl`
    (87 continuous/indicator features + `Sex` column encoded by `label_encoder_sex`).

    Preserves recording provenance (`Espirometria_ID`, `File`, `Respiracion_ID`, `Breath_UID`)
    so multi-file uploads never collide on repeated breath IDs (1, 2, 3...).
    """
    if "Respiracion_ID" not in df.columns:
        raise ValueError("Missing 'Respiracion_ID' column in breath dataset.")

    df_norm = df.rename(columns={"Body mass": "Body_mass", "Body Mass": "Body_mass"})
    required = ["Respiracion_ID", "Animal", "Volume", "flow", "Time"]
    missing = [c for c in required if c not in df_norm.columns]
    if missing:
        raise ValueError(f"Missing required column(s): {', '.join(missing)}")

    df_valid = df_norm[df_norm["Respiracion_ID"].notna()].copy()
    if df_valid.empty:
        return pd.DataFrame()

    # Ensure globally unique grouping across recordings even if Espirometria_ID wasn't pre-populated
    if "Espirometria_ID" in df_valid.columns:
        group_keys = ["Espirometria_ID", "Respiracion_ID"]
    elif "File" in df_valid.columns:
        files_ordered = list(dict.fromkeys(df_valid["File"]))
        file_map = {f: i + 1 for i, f in enumerate(files_ordered)}
        df_valid["Espirometria_ID"] = df_valid["File"].map(file_map)
        group_keys = ["Espirometria_ID", "Respiracion_ID"]
    else:
        group_keys = ["Respiracion_ID"]

    has_multiple_espiro = (
        "Espirometria_ID" in df_valid.columns
        and df_valid["Espirometria_ID"].nunique() > 1
    )

    grouped_features: list[dict[str, Any]] = []

    for group_key, breath_data in df_valid.groupby(group_keys, sort=False):
        if isinstance(group_key, tuple):
            espiro_id = int(group_key[0])
            resp_id = int(group_key[1])
        else:
            espiro_id = 1
            resp_id = int(group_key)

        file_val = (
            str(breath_data["File"].iloc[0])
            if "File" in breath_data.columns and pd.notna(breath_data["File"].iloc[0])
            else ""
        )
        breath_uid = (
            f"E{espiro_id}-B{resp_id}" if has_multiple_espiro else f"{resp_id}"
        )

        vol_series = pd.to_numeric(breath_data["Volume"], errors="coerce").dropna()
        flow_series = pd.to_numeric(breath_data["flow"], errors="coerce").dropna()
        time_series = pd.to_numeric(breath_data["Time"], errors="coerce").dropna()

        if len(time_series) >= 2:
            try:
                t_info = normalize_time_axis(time_series.to_numpy())
                breath_duration = float(t_info.time_s.max() - t_info.time_s.min())
                inferred_hz = round(t_info.fs_hz)
            except ValueError:
                breath_duration = float(time_series.max() - time_series.min())
                inferred_hz = np.nan
        else:
            breath_duration = 0.0
            inferred_hz = np.nan

        hz_col_val = (
            breath_data["Herzios"].iloc[0]
            if "Herzios" in breath_data.columns
            and pd.notna(breath_data["Herzios"].iloc[0])
            else inferred_hz
        )

        flow_arr = flow_series.to_numpy(dtype=float)
        n_meas = len(breath_data)

        # Sign changes & positive/negative flow duty cycles (3 restored time-series features)
        flow_sign_changes = (
            int(np.sum(np.diff(np.sign(flow_arr)) != 0)) if len(flow_arr) > 1 else 0
        )
        time_pos_ratio = (
            float(np.sum(flow_arr > 0) / len(flow_arr)) if len(flow_arr) > 0 else 0.0
        )
        time_neg_ratio = (
            float(np.sum(flow_arr < 0) / len(flow_arr)) if len(flow_arr) > 0 else 0.0
        )

        vol_mean = float(vol_series.mean())
        vol_std = float(vol_series.std()) if len(vol_series) > 1 else 0.0
        vol_min = float(vol_series.min())
        vol_max = float(vol_series.max())

        flow_mean = float(flow_series.mean())
        flow_std = float(flow_series.std()) if len(flow_series) > 1 else 0.0
        flow_min = float(flow_series.min())
        flow_max = float(flow_series.max())

        features: dict[str, Any] = {
            # Provenance & animal metadata
            "Espirometria_ID": espiro_id,
            "File": file_val,
            "Respiracion_ID": resp_id,
            "Breath_UID": breath_uid,
            "Animal": breath_data["Animal"].iloc[0],
            "Body_mass": (
                float(breath_data["Body_mass"].iloc[0])
                if "Body_mass" in breath_data.columns
                and pd.notna(breath_data["Body_mass"].iloc[0])
                else np.nan
            ),
            "Sex": (
                str(breath_data["Sex"].iloc[0])
                if "Sex" in breath_data.columns and pd.notna(breath_data["Sex"].iloc[0])
                else "Unknown"
            ),
            "Herzios": float(hz_col_val) if pd.notna(hz_col_val) else np.nan,
            "Health": (
                breath_data["Health"].iloc[0]
                if "Health" in breath_data.columns
                else "Unknown"
            ),
            # Temporal & waveform switching features
            "breath_duration": breath_duration,
            "n_measurements": n_meas,
            "flow_sign_changes": flow_sign_changes,
            "time_positive_flow_ratio": time_pos_ratio,
            "time_negative_flow_ratio": time_neg_ratio,
            # Volume summary distribution (8 features)
            "Volume_mean": vol_mean,
            "Volume_std": vol_std,
            "Volume_min": vol_min,
            "Volume_max": vol_max,
            "Volume_25": float(vol_series.quantile(0.25)),
            "Volume_75": float(vol_series.quantile(0.75)),
            "Volume_range": vol_max - vol_min,
            "Volume_cv": vol_std / abs(vol_mean) if vol_mean != 0 else 0.0,
            # Flow summary distribution (8 features)
            "flow_mean": flow_mean,
            "flow_std": flow_std,
            "flow_min": flow_min,
            "flow_max": flow_max,
            "flow_25": float(flow_series.quantile(0.25)),
            "flow_75": float(flow_series.quantile(0.75)),
            "flow_range": flow_max - flow_min,
            "flow_cv": flow_std / abs(flow_mean) if flow_mean != 0 else 0.0,
        }

        # 20 Fahlman respiratory metrics x 3 (value, available, consistency) = 60 features
        for metric in RESPIRATORY_METRICS:
            if metric in breath_data.columns:
                metric_values = pd.to_numeric(
                    breath_data[metric], errors="coerce"
                ).dropna()
            else:
                metric_values = pd.Series(dtype=float)

            if len(metric_values) > 0:
                features[f"{metric}_value"] = float(metric_values.median())
                features[f"{metric}_available"] = 1
                features[f"{metric}_consistency"] = (
                    float(metric_values.std()) if len(metric_values) > 1 else 0.0
                )
            else:
                features[f"{metric}_value"] = np.nan
                features[f"{metric}_available"] = 0
                features[f"{metric}_consistency"] = np.nan

        # 4 physiological composite ratios (including 3 previously missing ML features)
        vi_val = features.get("Vi_value", np.nan)
        ve_val = features.get("VE_value", np.nan)
        pif_val = features.get("PIF_value", np.nan)
        pef_val = features.get("PEF_value", np.nan)
        ti_val = features.get("Ti_value", np.nan)
        te_val = features.get("Te_value", np.nan)

        tb_val = features.get("Tb_value", np.nan)

        features["Vi_VE_ratio"] = (
            float(vi_val / ve_val)
            if not pd.isna(vi_val) and not pd.isna(ve_val) and ve_val != 0
            else np.nan
        )
        features["PIF_PEF_ratio"] = (
            float(pif_val / abs(pef_val))
            if not pd.isna(pif_val) and not pd.isna(pef_val) and pef_val != 0
            else np.nan
        )
        features["Ti_Te_ratio"] = (
            float(ti_val / te_val)
            if not pd.isna(ti_val) and not pd.isna(te_val) and te_val > 0
            else np.nan
        )
        features["respiratory_efficiency"] = (
            float(ve_val / tb_val)
            if not pd.isna(ve_val) and not pd.isna(tb_val) and tb_val > 0
            else np.nan
        )

        # Preserve optional QC & clinical provenance columns when present
        for opt_col in (
            "quality_flag",
            "leak_ratio",
            "clinical_warning",
            "Site",
            "Age",
            "Test_Year",
            "Test_Month",
            "is_duplicate_breath",
        ):
            if opt_col in breath_data.columns:
                features[opt_col] = breath_data[opt_col].iloc[0]

        grouped_features.append(features)

    return pd.DataFrame(grouped_features)


# Backward-compatible alias
prepare_breath_data = extract_ml_breath_features
