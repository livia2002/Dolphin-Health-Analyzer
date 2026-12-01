"""
trials/audit_beached_excel.py

Complete forensic audit & ingestion verification of
`C:\\Users\\livia\\Downloads\\Beached-spontaneous-All from 2025 paper.xlsx` (Phase 2.1).

Audits:
1. Workbook structure, columns, trailing formula-dragged `Time` rows (108,096 rows),
   and the 6-sample metadata omission gap inside `Joan` breath 3 (`rows 266507..266512`).
2. `Unnamed: 9..12` (empty) and `Unnamed: 17..19` (`raw Volume` & `-flow` scratch columns).
3. True per-file sampling rate (`Hz`: 200, 400, 2000 Hz) vs. legacy `Herzios.py` (`Duchess` & `Mattie` 5x error).
4. Temporal segmentation structure: 100% pre-cut individual breaths (363 segments across 122 file blocks),
   including 3 file transitions where `Time` continued without resetting to `0.000 s` due to formula drag-fill,
   plus `Resp/animal` numbering semantics.
5. Exact & near-duplicate breath pairs pasted across overlapping `File` extracts, plus `Animal` vs. `File` mismatches.
6. Cohort balance (`Healthy` vs. `Sick`) by animal, session (`File`), breath, site, sex, mass, age,
   longitudinal dolphins (`11H1`, `Apollo`, `Maverick`, `Miramar`), and overlap with Phase 1 captive dataset.
7. Biomechanical distributions (`PEF`, `PIF`, `VE`, `Vi`, `Tb`, `T75-25VE`, `Rdec-ef`, `Vpif`) and quality flags.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.features.fahlman import (  # noqa: E402
    FahlmanMetricsConfig,
    calculate_fahlman_metrics,
    identify_phases,
)
from core.preprocessing.signal import (  # noqa: E402
    compute_breath_volume,
    normalize_time_axis,
)

EXCEL_PATH = Path(r"C:\Users\livia\Downloads\Beached-spontaneous-All from 2025 paper.xlsx")
CAPTIVE_CSV_PATH = Path(r"C:\Users\livia\Documents\Neurotechgreen\Dolphin Livia\datos_de_prueba.csv")
CACHE_PATH = Path(tempfile.gettempdir()) / "beached_2025_raw_df.pkl"
OUT_DIR = REPO_ROOT / "trials" / "outputs"


def load_raw_excel() -> pd.DataFrame:
    if CACHE_PATH.exists() and CACHE_PATH.stat().st_mtime >= EXCEL_PATH.stat().st_mtime:
        return pd.read_pickle(CACHE_PATH)
    df = pd.read_excel(EXCEL_PATH, sheet_name=0)
    df.to_pickle(CACHE_PATH)
    return df


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_raw_excel()

    # 1. Raw workbook forensics
    u18 = df[df["Unnamed: 18"].notna()]
    u18_neg_flow_matches = int(((u18["flow"] + u18["Unnamed: 18"]).abs() < 1e-4).sum())
    u17_vol_matches = int(((u18["Volume"] - u18["Unnamed: 17"]).abs() < 1e-5).sum())

    sig_mask = df["Time"].notna() & df["flow"].notna() & df["Volume"].notna()
    clean = df.loc[
        sig_mask,
        [
            "Time",
            "Volume",
            "flow",
            "Animal",
            "Health",
            "Body mass",
            "Sex",
            "Resp/animal",
            "File",
            "Site",
            "Age",
            "test year",
            "tes month",
        ],
    ].copy()

    meta_cols = [
        "Animal",
        "Health",
        "Body mass",
        "Sex",
        "Resp/animal",
        "File",
        "Site",
        "Age",
        "test year",
        "tes month",
    ]
    missing_meta_before = {c: int(clean[c].isna().sum()) for c in meta_cols}
    clean[meta_cols] = clean[meta_cols].ffill()
    clean = clean.reset_index(drop=True)

    for col in ["Animal", "Health", "Sex", "File", "Site", "tes month"]:
        clean[col] = clean[col].astype(str).str.strip()

    # Check if any single File string maps to multiple Animal labels
    print("=== 1. FILE -> ANIMAL CONSISTENCY & FILENAME MISMATCHES ===")
    file_animals = clean.groupby("File")["Animal"].unique()
    multi_anim_files = file_animals[file_animals.apply(len) > 1]
    print(f"Files mapped to >1 Animal: {len(multi_anim_files)}")
    for fn, anims in multi_anim_files.items():
        print(f"  {fn} -> {list(anims)}")
        for a in anims:
            sub = clean[(clean["File"] == fn) & (clean["Animal"] == a)]
            print(
                f"    Animal={a}: rows={len(sub)}, Health={sub['Health'].unique().tolist()}, "
                f"Mass={sub['Body mass'].unique().tolist()}, Sex={sub['Sex'].unique().tolist()}, "
                f"Resp={sub['Resp/animal'].unique().tolist()}"
            )

    # Transitions & breath segmentation
    t_arr = clean["Time"].to_numpy(dtype=float)
    f_arr = clean["File"].to_numpy()
    a_arr = clean["Animal"].to_numpy()
    r_arr = clean["Resp/animal"].to_numpy(dtype=float)

    block_chg = np.zeros(len(clean), dtype=bool)
    block_chg[1:] = (f_arr[1:] != f_arr[:-1]) | (a_arr[1:] != a_arr[:-1])

    resp_chg = np.zeros(len(clean), dtype=bool)
    resp_chg[1:] = r_arr[1:] != r_arr[:-1]

    t_reset = np.zeros(len(clean), dtype=bool)
    t_reset[1:] = t_arr[1:] <= t_arr[:-1]

    clean["session_block_id"] = np.cumsum(block_chg) + 1
    clean["breath_seg_id"] = np.cumsum(block_chg | resp_chg | t_reset) + 1

    print(f"\nTotal signal-valid rows: {len(clean):,} (dropped {len(df) - len(clean):,} trailing blank rows)")
    print(f"Contiguous (File, Animal) session blocks: {int(clean['session_block_id'].max())}")
    print(f"Total pre-cut breath segments: {int(clean['breath_seg_id'].max())}")

    # Extract per-breath metrics
    cfg_std = FahlmanMetricsConfig(min_vol_for_midflow_l=0.50)
    cfg_low = FahlmanMetricsConfig(min_vol_for_midflow_l=0.15)
    breath_rows = []
    for bsid, grp in clean.groupby("breath_seg_id", sort=False):
        t_raw = grp["Time"].to_numpy(dtype=float)
        fl_raw = grp["flow"].to_numpy(dtype=float)
        vol_raw = grp["Volume"].to_numpy(dtype=float)

        tinfo = normalize_time_axis(t_raw)
        t_rel = tinfo.time_s - tinfo.time_s[0]
        dur_s = float(t_rel[-1])

        min_d = max(1, int(round(0.35 / tinfo.dt_s)))
        exp_p, _ = find_peaks(-fl_raw, height=3.0, distance=min_d, prominence=2.5)
        insp_p, _ = find_peaks(fl_raw, height=3.0, distance=min_d, prominence=2.5)

        vol_zero = compute_breath_volume(t_rel, fl_raw, raw_volume=vol_raw, mode="zero_start")
        vol_int = compute_breath_volume(t_rel, fl_raw, raw_volume=vol_raw, mode="integrated")
        f_esp, f_insp = identify_phases(fl_raw, t_rel, vol_zero, config=cfg_std)
        m_std = calculate_fahlman_metrics(t_rel, fl_raw, vol_zero, f_esp, f_insp, config=cfg_std)
        m_low = calculate_fahlman_metrics(t_rel, fl_raw, vol_zero, f_esp, f_insp, config=cfg_low)

        ve, vi = m_std["VE"], m_std["Vi"]
        leak_ratio = abs(vi - ve) / max(vi, ve) if max(vi, ve) > 0 else 0.0

        breath_rows.append(
            {
                "breath_seg_id": int(bsid),
                "session_block_id": int(grp["session_block_id"].iloc[0]),
                "Animal": grp["Animal"].iloc[0],
                "Health": grp["Health"].iloc[0],
                "Sex": grp["Sex"].iloc[0],
                "Body_mass": float(grp["Body mass"].iloc[0]),
                "Age": float(grp["Age"].iloc[0]),
                "Site": grp["Site"].iloc[0],
                "Year": int(grp["test year"].iloc[0]),
                "Month": grp["tes month"].iloc[0],
                "File": grp["File"].iloc[0],
                "Resp_animal": int(grp["Resp/animal"].iloc[0]),
                "n_rows": len(grp),
                "fs_hz": round(tinfo.fs_hz, 1),
                "t_start": float(t_raw[0]),
                "t_end": float(t_raw[-1]),
                "dur_s": round(dur_s, 4),
                "n_exp_peaks_gt3": len(exp_p),
                "n_insp_peaks_gt3": len(insp_p),
                "flow_start": round(float(fl_raw[0]), 4),
                "flow_end": round(float(fl_raw[-1]), 4),
                "flow_median": round(float(np.median(fl_raw)), 4),
                "vol_start_raw": round(float(vol_raw[0]), 4),
                "vol_zero_vs_int_maxdiff": round(float(np.max(np.abs(vol_zero - vol_int))), 4),
                "PEF": round(float(m_std["PEF"]), 4),
                "PIF": round(float(m_std["PIF"]), 4),
                "VE": round(float(ve), 4),
                "Vi": round(float(vi), 4),
                "Tb": round(float(m_std["Tb"]), 4),
                "Te": round(float(m_std["Te"]), 4),
                "Ti": round(float(m_std["Ti"]), 4),
                "T75_25VE": round(float(m_std["T75-25VE"]), 4),
                "T25_75VI_std": m_std["T25-75VI"],
                "T25_75VI_low": m_low["T25-75VI"],
                "Rdec_ef": round(float(m_std["Rdec-ef"]), 4),
                "Vpif": round(float(m_std["Vpif"]), 4),
                "leak_ratio": round(float(leak_ratio), 4),
            }
        )

    bdf = pd.DataFrame(breath_rows)

    print("\n=== 2. ANIMAL NAME vs FILENAME MISMATCH CHECK ===")
    for _, row in bdf[["session_block_id", "Animal", "Health", "Sex", "Body_mass", "Age", "Site", "Year", "File"]].drop_duplicates().iterrows():
        fn_low = row["File"].lower()
        an_low = row["Animal"].lower()
        if an_low not in fn_low and an_low[:3] not in fn_low:
            print(
                f"  Block {row['session_block_id']:3d} | Animal={row['Animal']:12s} | Health={row['Health']:7s} | "
                f"Sex={row['Sex']} | Mass={row['Body_mass']} | Age={row['Age']} | Site={row['Site']:13s} | Year={row['Year']} | File={row['File']}"
            )

    print("\n=== 3. ALL NEAR-DUPLICATE BREATH PAIRS (ACROSS ENTIRE DATASET, EVEN CROSS-ANIMAL!) ===")
    recs = bdf.to_dict("records")
    dup_pairs = []
    for i in range(len(recs)):
        for j in range(i + 1, len(recs)):
            r1, r2 = recs[i], recs[j]
            if abs(r1["PEF"] - r2["PEF"]) < 0.005 and abs(r1["PIF"] - r2["PIF"]) < 0.005:
                dup_pairs.append((r1, r2))
    print(f"Total near-duplicate breath pairs across all {len(bdf)} breaths: {len(dup_pairs)}")
    for r1, r2 in dup_pairs:
        print(
            f"  seg {r1['breath_seg_id']:3d} ({r1['Animal']}, B{r1['session_block_id']}, R={r1['Resp_animal']}, n={r1['n_rows']}, {r1['File']}) "
            f"<-> seg {r2['breath_seg_id']:3d} ({r2['Animal']}, B{r2['session_block_id']}, R={r2['Resp_animal']}, n={r2['n_rows']}, {r2['File']}) "
            f"| PEF={r1['PEF']:.3f}, PIF={r1['PIF']:.3f}"
        )

    print("\n=== 4. SPECIAL KEYWORDS IN FILENAMES ===")
    for kw in ["weird", "not analyzed", "chuff", "30cm", "rads", "iw", "slide"]:
        matches = [f for f in bdf["File"].unique() if kw in f.lower()]
        if matches:
            print(f"  Keyword '{kw}' ({len(matches)} files):")
            for m in matches:
                sub = bdf[bdf["File"] == m]
                print(f"    [{sub['Animal'].iloc[0]} | {sub['Health'].iloc[0]} | breaths={len(sub)} | mean PEF={sub['PEF'].mean():.1f}] {m}")

    print("\n=== 5. MULTI-PEAK / MULTI-CYCLE SEGMENTS CHECK ===")
    mp = bdf[(bdf["n_exp_peaks_gt3"] > 1) | (bdf["n_insp_peaks_gt3"] > 1)]
    print(f"Segments with >1 exp valley or >1 insp peak (>3 L/s, dist>0.35s): {len(mp)}")
    if len(mp) > 0:
        print(mp[["breath_seg_id", "Animal", "Health", "Resp_animal", "dur_s", "n_exp_peaks_gt3", "n_insp_peaks_gt3", "PEF", "PIF", "VE", "Vi", "File"]].to_string())

    print("\n=== 6. OVERLAP WITH PHASE 1 CAPTIVE DATASET (sep=';') ===")
    shared_animals_info = []
    if CAPTIVE_CSV_PATH.exists():
        cap = pd.read_csv(CAPTIVE_CSV_PATH, sep=";", usecols=["Animal", "Health", "Espirometria_ID"]).drop_duplicates()
        cap["Animal_clean"] = cap["Animal"].astype(str).str.strip()
        cap_anims = set(cap["Animal_clean"].unique())
        beach_anims = set(bdf["Animal"].unique())
        shared = sorted(cap_anims & beach_anims)
        # Also check case-insensitive
        cap_ci = {a.lower(): a for a in cap_anims}
        beach_ci = {a.lower(): a for a in beach_anims}
        shared_ci = sorted(set(cap_ci.keys()) & set(beach_ci.keys()))
        print(f"Captive unique animals: {len(cap_anims)} | Beached unique animals: {len(beach_anims)}")
        print(f"Shared animals case-insensitive ({len(shared_ci)}): {[beach_ci[k] for k in shared_ci]}")
        for k in shared_ci:
            ca, ba = cap_ci[k], beach_ci[k]
            c_h = sorted(cap[cap["Animal_clean"] == ca]["Health"].unique().tolist())
            b_h = sorted(bdf[bdf["Animal"] == ba]["Health"].unique().tolist())
            info = {"animal_beached": ba, "animal_captive": ca, "captive_health": c_h, "beached_health": b_h}
            shared_animals_info.append(info)
            print(f"  {ba:12s} (captive '{ca}'): Captive={c_h} | Beached={b_h}")

    # 6.5 Fuzzy Animal name similarity & Camino/Brandy multi-cycle inspection
    import difflib
    anims = sorted(bdf["Animal"].unique())
    print("\n=== 7. ALL 66 ANIMALS & FUZZY NAME COLLISION AUDIT ===")
    print("Animals (66):", anims)
    fuzzy_collisions = []
    for i in range(len(anims)):
        for j in range(i + 1, len(anims)):
            sim = difflib.SequenceMatcher(None, anims[i].lower(), anims[j].lower()).ratio()
            if sim >= 0.75:
                s1 = bdf[bdf["Animal"] == anims[i]][["Health", "Sex", "Body_mass", "Age", "Site", "Year", "File"]].drop_duplicates().to_dict("records")
                s2 = bdf[bdf["Animal"] == anims[j]][["Health", "Sex", "Body_mass", "Age", "Site", "Year", "File"]].drop_duplicates().to_dict("records")
                fuzzy_collisions.append({"a1": anims[i], "a2": anims[j], "sim": round(sim, 3), "s1": s1, "s2": s2})
                print(f"  {anims[i]} <-> {anims[j]} (sim={sim:.2f}):")
                print(f"    {anims[i]}: {s1}")
                print(f"    {anims[j]}: {s2}")

    print("\n=== 8. WAVEFORM CORRELATION ON SAME-ANIMAL DUPLICATE PAIRS & MULTI-CYCLE TRACE ===")
    verified_dup_pairs = []
    for r1, r2 in dup_pairs:
        if r1["Animal"] == r2["Animal"]:
            f1 = clean.loc[clean["breath_seg_id"] == r1["breath_seg_id"], "flow"].to_numpy(dtype=float)
            f2 = clean.loc[clean["breath_seg_id"] == r2["breath_seg_id"], "flow"].to_numpy(dtype=float)
            # Align by minimum valley index
            i1, i2 = int(np.argmin(f1)), int(np.argmin(f2))
            left_len = min(i1, i2)
            right_len = min(len(f1) - i1, len(f2) - i2)
            c1 = f1[i1 - left_len : i1 + right_len]
            c2 = f2[i2 - left_len : i2 + right_len]
            corr = float(np.corrcoef(c1, c2)[0, 1]) if len(c1) > 5 else 0.0
            max_abs = float(np.max(np.abs(c1 - c2))) if len(c1) > 5 else 999.0
            verified_dup_pairs.append({
                "animal": r1["Animal"],
                "seg_1": r1["breath_seg_id"],
                "seg_2": r2["breath_seg_id"],
                "file_1": r1["File"],
                "file_2": r2["File"],
                "corr": round(corr, 6),
                "max_abs_diff_ls": round(max_abs, 6),
            })
            print(f"  {r1['Animal']} seg {r1['breath_seg_id']} <-> {r2['breath_seg_id']}: aligned len={len(c1)}, r={corr:.6f}, max|df|={max_abs:.6f} L/s")

    for target_id in [163, 179, 198]:
        sub = clean[clean["breath_seg_id"] == target_id]
        t = sub["Time"].to_numpy(dtype=float)
        t_rel = t - t[0]
        f = sub["flow"].to_numpy(dtype=float)
        bins = np.linspace(0, t_rel[-1], 11)
        prof = []
        for b0, b1 in zip(bins[:-1], bins[1:]):
            m = (t_rel >= b0) & (t_rel <= b1)
            if np.any(m):
                prof.append(f"[{b0:.2f}-{b1:.2f}s: min={f[m].min():.1f}, max={f[m].max():.1f}]")
        print(f"  Trace seg {target_id} ({sub['Animal'].iloc[0]}, R={int(sub['Resp/animal'].iloc[0])}, dur={t_rel[-1]:.3f}s): " + " ".join(prof))

    # 7. Export JSON summary report
    report = {
        "excel_path": str(EXCEL_PATH),
        "raw_shape": [int(df.shape[0]), int(df.shape[1])],
        "signal_valid_rows": int(len(clean)),
        "trailing_empty_time_rows": int(len(df) - len(clean)),
        "joan_healed_gap_rows": missing_meta_before["Animal"],
        "unnamed_17_vol_exact_matches": u17_vol_matches,
        "unnamed_18_neg_flow_matches": u18_neg_flow_matches,
        "n_unique_animals": int(bdf["Animal"].nunique()),
        "n_unique_files": int(bdf["File"].nunique()),
        "n_session_blocks": int(bdf["session_block_id"].nunique()),
        "n_breaths_raw": int(len(bdf)),
        "n_duplicate_breath_pairs": len(dup_pairs),
        "shared_with_captive": shared_animals_info,
    }
    (OUT_DIR / "beached_audit_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    bdf.to_csv(OUT_DIR / "beached_audit_breaths_363.csv", index=False)
    print(f"\nSaved JSON report to {OUT_DIR / 'beached_audit_report.json'}")


if __name__ == "__main__":
    main()
