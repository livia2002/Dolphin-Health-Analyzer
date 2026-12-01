"""
core/preprocessing/beached_ingest.py

Deterministic ingestion, sanitization, and audit utilities for pre-segmented or
raw beached cetacean spirometry workbooks (e.g. `Beached-spontaneous-All from 2025 paper.xlsx`).

Addresses all workbook-level anomalies identified during the Phase 2.1 forensic audit:
1. Drops `Unnamed:*` scratch columns (`Unnamed: 9..12`, `Unnamed: 17..19`) and normalizes
   column header typos (`tes month` -> `Test_Month`, `test year` -> `Test_Year`).
2. Strips trailing formula-dragged `Time` rows where `flow`/`Volume` are `NaN`
   (e.g. the 108,096 blank rows at the bottom of the 2025 paper workbook).
3. Heals short metadata drag-fill omissions inside valid signal traces (such as the
   6-row metadata gap at `0.005..0.030 s` in `Joan` breath 3) via bounded forward-fill.
4. Assigns unambiguous `Espirometria_ID` per contiguous `(File, Animal)` block so
   filename drag-fill errors (e.g. `Mattie`'s filename copied onto `Brandy`'s rows)
   never merge two distinct animals.
5. Segments pre-cut breaths whenever `(Espirometria_ID)`, `Resp/animal`, or monotonic
   `Time` resets, re-zeroing `time2` per breath (fixing non-resetting formula-dragged
   `Time` across `Apollo`, `Chelsea`, and `Brandy`) and computing per-breath `Herzios`
   via `normalize_time_axis` (eliminating `Herzios.py`'s animal-wide median error on
   multi-Hz animals `Duchess` and `Mattie`).
6. Zero-references `Volume` at each breath onset (`compute_breath_volume`) and optionally
   canonicalizes verified animal-name typos (`Bellas` -> `Bella`, `Jasmin` -> `Jasmine`,
   `Tobo` -> `Tabo`) and flags/drops exact duplicate breath waveforms (`r > 0.9999`).
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd

from core.preprocessing.signal import (
    VolumeMode,
    compute_breath_volume,
    normalize_time_axis,
)

# Verified spelling typos of the exact same individual (same Site, Sex, Body mass, Age)
# Excludes intentional cross-facility disambiguations:
# - `Apollo` (Six Flags, 4-5 yr, 106-116 kg) != `ApolloZ` (ZooMarine, 22 yr, 238 kg)
# - `Maverick` (Mirage, 14-16 yr, 251-259 kg) != `Mavericks` (Six Flags, 12 yr, 172 kg)
# - `Jasmine` (Six Flags, 33 yr, 186 kg) != `Jazmine` (Atlantis, 14 yr, 117 kg)
# - `Butterfly` (Atlantis, 40 yr, 129 kg) != `Butterlilly` (Atlantis, 14 yr, 116 kg)
CANONICAL_ANIMAL_ALIASES: dict[str, str] = {
    "Bellas": "Bella",
    "Jasmin": "Jasmine",
    "Tobo": "Tabo",
}


@dataclass(frozen=True)
class BeachedIngestionSummary:
    """Audit metadata returned alongside an ingested beached spirometry workbook."""

    raw_rows: int
    valid_signal_rows: int
    dropped_trailing_rows: int
    healed_metadata_rows: int
    n_session_blocks: int
    n_breaths_total: int
    n_duplicate_breaths: int
    n_breaths_retained: int
    n_unique_animals: int
    sampling_rates_hz: dict[float, int]


def _is_weird_unanalyzed_file(fname: str) -> bool:
    low = str(fname).lower()
    return "not analyzed" in low or "looks weird" in low


def _detect_exact_duplicate_breath_uids(
    df_seg: pd.DataFrame,
    corr_threshold: float = 0.9999,
    max_abs_flow_tol_ls: float = 1e-3,
) -> set[str]:
    """
    Identify exact bit-for-bit duplicate breath waveforms pasted multiple times
    within the same `Animal` (e.g. overlapping extracts in the 2025 workbook).

    When one copy comes from a file explicitly marked `'data not analyzed'` /
    `'looks weird'` and the other comes from the clean extract, marks the
    `'not analyzed'` copy as the duplicate; otherwise marks the later copy.
    """
    dup_uids: set[str] = set()
    if df_seg.empty:
        return dup_uids

    breath_meta: list[dict[str, object]] = []
    for uid, grp in df_seg.groupby("Breath_UID", sort=False):
        fl = grp["flow"].to_numpy(dtype=float)
        if len(fl) < 6:
            continue
        breath_meta.append(
            {
                "uid": str(uid),
                "animal": str(grp["Animal"].iloc[0]),
                "file": str(grp["File"].iloc[0]),
                "flow": fl,
                "f_min": float(np.min(fl)),
                "f_max": float(np.max(fl)),
            }
        )

    by_animal: dict[str, list[dict[str, object]]] = {}
    for item in breath_meta:
        by_animal.setdefault(str(item["animal"]), []).append(item)

    for items in by_animal.values():
        n = len(items)
        for i in range(n):
            u1 = str(items[i]["uid"])
            if u1 in dup_uids:
                continue
            for j in range(i + 1, n):
                u2 = str(items[j]["uid"])
                if u2 in dup_uids:
                    continue
                if (
                    abs(float(items[i]["f_min"]) - float(items[j]["f_min"])) > 0.01
                    or abs(float(items[i]["f_max"]) - float(items[j]["f_max"])) > 0.01
                ):
                    continue

                f1 = np.asarray(items[i]["flow"], dtype=float)
                f2 = np.asarray(items[j]["flow"], dtype=float)
                idx1 = int(np.argmin(f1))
                idx2 = int(np.argmin(f2))
                left_len = min(idx1, idx2)
                right_len = min(len(f1) - idx1, len(f2) - idx2)
                if left_len + right_len < 6:
                    continue

                c1 = f1[idx1 - left_len : idx1 + right_len]
                c2 = f2[idx2 - left_len : idx2 + right_len]
                max_diff = float(np.max(np.abs(c1 - c2)))
                if max_diff > max_abs_flow_tol_ls:
                    continue
                corr = float(np.corrcoef(c1, c2)[0, 1])
                if corr >= corr_threshold:
                    w1 = _is_weird_unanalyzed_file(str(items[i]["file"]))
                    w2 = _is_weird_unanalyzed_file(str(items[j]["file"]))
                    if w1 and not w2:
                        dup_uids.add(u1)
                        break
                    dup_uids.add(u2)

    return dup_uids


def ingest_beached_workbook(
    df_raw: pd.DataFrame,
    *,
    canonicalize_animals: bool = False,
    drop_exact_duplicates: bool = False,
    volume_mode: VolumeMode = "zero_start",
) -> tuple[pd.DataFrame, BeachedIngestionSummary]:
    """
    Clean, heal, segment, and audit a pre-segmented beached spirometry DataFrame.

    Returns `(df_ingested, summary)` where `df_ingested` is ready for
    `build_fahlman_sheet()` and `extract_ml_breath_features()`.
    """
    raw_rows = len(df_raw)
    if df_raw.empty:
        empty_summary = BeachedIngestionSummary(
            raw_rows=0,
            valid_signal_rows=0,
            dropped_trailing_rows=0,
            healed_metadata_rows=0,
            n_session_blocks=0,
            n_breaths_total=0,
            n_duplicate_breaths=0,
            n_breaths_retained=0,
            n_unique_animals=0,
            sampling_rates_hz={},
        )
        return df_raw.copy(), empty_summary

    # 1. Drop unnamed scratch columns & normalize common column aliases
    keep_cols = [c for c in df_raw.columns if not str(c).startswith("Unnamed:")]
    work = df_raw[keep_cols].copy()

    rename_map: dict[str, str] = {}
    if "flow" not in work.columns and "Flow" in work.columns:
        rename_map["Flow"] = "flow"
    if "Time" not in work.columns and "time" in work.columns:
        rename_map["time"] = "Time"
    if "Volume" not in work.columns and "volume" in work.columns:
        rename_map["volume"] = "Volume"
    if "tes month" in work.columns:
        rename_map["tes month"] = "Test_Month"
    if "test year" in work.columns:
        rename_map["test year"] = "Test_Year"
    if rename_map:
        work = work.rename(columns=rename_map)

    for req_col in ("Time", "flow"):
        if req_col not in work.columns:
            raise ValueError(f"Missing required spirometry column: {req_col!r}")

    # 2. Filter strictly to signal-valid rows (eliminating trailing formula-dragged Time rows)
    t_num = pd.to_numeric(work["Time"], errors="coerce")
    f_num = pd.to_numeric(work["flow"], errors="coerce")
    sig_mask = t_num.notna() & np.isfinite(t_num) & f_num.notna() & np.isfinite(f_num)
    if "Volume" in work.columns:
        v_num = pd.to_numeric(work["Volume"], errors="coerce")
        sig_mask &= v_num.notna() & np.isfinite(v_num)

    clean = work.loc[sig_mask].copy().reset_index(drop=True)
    valid_signal_rows = len(clean)
    dropped_rows = raw_rows - valid_signal_rows

    if clean.empty:
        empty_summary = BeachedIngestionSummary(
            raw_rows=raw_rows,
            valid_signal_rows=0,
            dropped_trailing_rows=dropped_rows,
            healed_metadata_rows=0,
            n_session_blocks=0,
            n_breaths_total=0,
            n_duplicate_breaths=0,
            n_breaths_retained=0,
            n_unique_animals=0,
            sampling_rates_hz={},
        )
        return clean, empty_summary

    clean["Time"] = pd.to_numeric(clean["Time"], errors="coerce").astype(float)
    clean["flow"] = pd.to_numeric(clean["flow"], errors="coerce").astype(float)
    if "Volume" in clean.columns:
        clean["Volume"] = pd.to_numeric(clean["Volume"], errors="coerce").astype(float)

    # 3. Heal short metadata drag-fill omissions inside contiguous monotonic signal traces
    meta_candidates = [
        c
        for c in (
            "Animal",
            "Health",
            "Body mass",
            "Sex",
            "Resp/animal",
            "Resp",
            "File",
            "Site",
            "Age",
            "Test_Year",
            "Test_Month",
        )
        if c in clean.columns
    ]
    healed_rows = (
        int(clean["Animal"].isna().sum()) if "Animal" in clean.columns else 0
    )
    if meta_candidates:
        clean[meta_candidates] = clean[meta_candidates].ffill().bfill()

    for str_col in ("Animal", "Health", "Sex", "File", "Site", "Test_Month"):
        if str_col in clean.columns:
            clean[str_col] = clean[str_col].astype(str).str.strip()

    if "Animal" not in clean.columns:
        clean["Animal"] = "Unknown"
    if "File" not in clean.columns:
        clean["File"] = clean["Animal"]

    clean["Animal_Raw"] = clean["Animal"]
    if canonicalize_animals:
        clean["Animal"] = clean["Animal"].replace(CANONICAL_ANIMAL_ALIASES)

    # 4. Contiguous `(File, Animal_Raw)` session blocks prevent cross-animal filename drag-fill merges
    f_arr = clean["File"].to_numpy()
    a_raw_arr = clean["Animal_Raw"].to_numpy()
    session_chg = np.zeros(len(clean), dtype=bool)
    session_chg[1:] = (f_arr[1:] != f_arr[:-1]) | (a_raw_arr[1:] != a_raw_arr[:-1])
    clean["Espirometria_ID"] = (np.cumsum(session_chg) + 1).astype(int)

    # 5. Breath boundary transitions: session change OR Resp/animal change OR monotonic Time reset
    t_arr = clean["Time"].to_numpy(dtype=float)
    t_reset = np.zeros(len(clean), dtype=bool)
    t_reset[1:] = t_arr[1:] <= t_arr[:-1]

    resp_col = (
        "Resp/animal"
        if "Resp/animal" in clean.columns
        else ("Resp" if "Resp" in clean.columns else None)
    )
    resp_chg = np.zeros(len(clean), dtype=bool)
    if resp_col is not None:
        r_arr = pd.to_numeric(clean[resp_col], errors="coerce").to_numpy(dtype=float)
        resp_chg[1:] = r_arr[1:] != r_arr[:-1]

    global_breath_idx = np.cumsum(session_chg | resp_chg | t_reset) + 1
    clean["_global_breath_idx"] = global_breath_idx

    # Compute local `breath_id` (1..K within each Espirometria_ID), `Respiracion_ID`,
    # `Breath_UID`, zero-referenced `time2`, `Volume`, and per-breath `Herzios`.
    breath_id_out = np.zeros(len(clean), dtype=int)
    time2_out = np.zeros(len(clean), dtype=float)
    hz_out = np.zeros(len(clean), dtype=float)
    vol_out = np.zeros(len(clean), dtype=float)
    uid_out = np.empty(len(clean), dtype=object)

    has_vol = "Volume" in clean.columns
    raw_vol_arr = (
        clean["Volume"].to_numpy(dtype=float)
        if has_vol
        else np.zeros(len(clean), dtype=float)
    )
    flow_arr = clean["flow"].to_numpy(dtype=float)

    hz_breath_counts: dict[float, int] = {}

    for espiro_id, s_grp in clean.groupby("Espirometria_ID", sort=False):
        for local_bid, (_, b_grp) in enumerate(
            s_grp.groupby("_global_breath_idx", sort=False), start=1
        ):
            idx = b_grp.index.to_numpy()
            t_seg = t_arr[idx]
            f_seg = flow_arr[idx]
            if len(t_seg) >= 2:
                t_info = normalize_time_axis(t_seg)
                t_rel = t_info.time_s - t_info.time_s[0]
                hz_val = float(round(t_info.fs_hz))
            else:
                t_rel = np.zeros_like(t_seg)
                hz_val = np.nan

            v_raw_seg = raw_vol_arr[idx] if has_vol else None
            v_zero = compute_breath_volume(
                t_rel, f_seg, raw_volume=v_raw_seg, mode=volume_mode
            )

            breath_id_out[idx] = local_bid
            time2_out[idx] = np.round(t_rel, 6)
            hz_out[idx] = hz_val
            vol_out[idx] = v_zero
            uid_out[idx] = f"E{int(espiro_id)}-B{local_bid}"

            if not np.isnan(hz_val):
                hz_breath_counts[hz_val] = hz_breath_counts.get(hz_val, 0) + 1

    clean["breath_id"] = pd.Series(breath_id_out, dtype="Int64")
    clean["Respiracion_ID"] = breath_id_out
    clean["Breath_UID"] = uid_out
    clean["time2"] = time2_out
    clean["Herzios"] = hz_out
    clean["Volume"] = vol_out
    clean = clean.drop(columns=["_global_breath_idx"])

    # 6. Flag (and optionally filter) exact duplicate breath waveforms
    dup_uids = _detect_exact_duplicate_breath_uids(clean)
    clean["is_duplicate_breath"] = clean["Breath_UID"].isin(dup_uids)

    n_breaths_total = int(clean["Breath_UID"].nunique())
    n_dup = len(dup_uids)

    if drop_exact_duplicates and dup_uids:
        clean = clean[~clean["is_duplicate_breath"]].reset_index(drop=True)

    summary = BeachedIngestionSummary(
        raw_rows=raw_rows,
        valid_signal_rows=valid_signal_rows,
        dropped_trailing_rows=dropped_rows,
        healed_metadata_rows=healed_rows,
        n_session_blocks=int(clean["Espirometria_ID"].nunique()),
        n_breaths_total=n_breaths_total,
        n_duplicate_breaths=n_dup,
        n_breaths_retained=int(clean["Breath_UID"].nunique()),
        n_unique_animals=int(clean["Animal"].nunique()),
        sampling_rates_hz=dict(sorted(hz_breath_counts.items())),
    )
    return clean, summary
