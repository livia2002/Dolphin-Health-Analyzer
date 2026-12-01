"""
tests/test_beached_ingest.py

Unit and real-workbook integration tests for `core.preprocessing.beached_ingest`
covering all forensic edge cases identified in Phase 2.1:
1. Trailing formula-dragged `Time` rows removal & `Unnamed:*` scratch columns cleanup
2. Healing metadata drag-fill omissions inside a breath (`Joan` breath 3 pattern)
3. Separating distinct animals sharing a dragged `File` string (`Mattie` + `Brandy` pattern)
4. Per-breath `Herzios` invariance across multi-Hz sessions of the same animal (`Duchess` / `Mattie` vs `Herzios.py` bug)
5. Non-resetting formula-dragged `Time` across file boundaries (`Apollo` / `Chelsea` / `Brandy` pattern)
6. Exact waveform duplicate detection & canonical animal alias resolution (`Bellas` -> `Bella`, `Jasmin` -> `Jasmine`, `Tobo` -> `Tabo`)
7. Full integration check on `Beached-spontaneous-All from 2025 paper.xlsx` (if present on disk)
"""

from __future__ import annotations

from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
import pytest

from core.features.fahlman import build_fahlman_sheet, extract_ml_breath_features
from core.preprocessing.beached_ingest import ingest_beached_workbook

REAL_BEACHED_XLSX = Path(
    r"C:\Users\livia\Downloads\Beached-spontaneous-All from 2025 paper.xlsx"
)
CACHE_PKL = Path(tempfile.gettempdir()) / "beached_2025_raw_df.pkl"


def _make_synthetic_breath(
    n: int, dt: float, pef: float = -18.0, pif: float = 14.0, t0: float = 0.0, v0: float = 6.5
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    t = t0 + np.arange(n, dtype=float) * dt
    phase = np.linspace(0.0, 2.0 * np.pi, n)
    flow = np.where(phase < np.pi, pef * np.sin(phase), pif * np.sin(phase - np.pi))
    vol = v0 + np.cumsum(flow) * dt
    return t, vol, flow


def test_heals_metadata_gap_and_drops_trailing_time_rows() -> None:
    t, vol, flow = _make_synthetic_breath(40, dt=0.005, v0=9.15)
    df = pd.DataFrame(
        {
            "Time": t,
            "Volume": vol,
            "flow": flow,
            "Animal": ["Joan"] * 40,
            "Health": ["Healthy"] * 40,
            "Body mass": [190.0] * 40,
            "Sex": ["F"] * 40,
            "Resp/animal": [3.0] * 40,
            "File": ["test4-joan-beach_corrected"] * 40,
            "Unnamed: 17": vol,
            "Unnamed: 18": -flow,
            "tes month": ["June"] * 40,
            "test year": [2026] * 40,
        }
    )
    # Simulate 6-row metadata omission gap inside breath (rows 1..6)
    for col in ("Animal", "Health", "Body mass", "Sex", "Resp/animal", "File", "tes month", "test year"):
        df.loc[1:6, col] = np.nan

    # Append 25 trailing formula-dragged Time rows (including stray Resp/animal=1.0 on first blank row)
    trailing = pd.DataFrame(
        {
            "Time": t[-1] + np.arange(1, 26) * 0.005,
            "Volume": [np.nan] * 25,
            "flow": [np.nan] * 25,
            "Animal": [np.nan] * 25,
            "Health": [np.nan] * 25,
            "Body mass": [np.nan] * 25,
            "Sex": [np.nan] * 25,
            "Resp/animal": [1.0] + [np.nan] * 24,
            "File": [np.nan] * 25,
            "Unnamed: 17": [np.nan] * 25,
            "Unnamed: 18": [np.nan] * 25,
            "tes month": [np.nan] * 25,
            "test year": [np.nan] * 25,
        }
    )
    raw = pd.concat([df, trailing], ignore_index=True)

    clean, summary = ingest_beached_workbook(raw)

    assert summary.raw_rows == 65
    assert summary.valid_signal_rows == 40
    assert summary.dropped_trailing_rows == 25
    assert summary.healed_metadata_rows == 6
    assert summary.n_breaths_total == 1
    assert "Unnamed: 17" not in clean.columns
    assert "Test_Month" in clean.columns
    assert (clean["Animal"] == "Joan").all()
    assert clean["Volume"].iloc[0] == pytest.approx(0.0, abs=1e-9)
    assert clean["Herzios"].iloc[0] == pytest.approx(200.0)


def test_prevents_multi_hz_animal_corruption_and_dragged_filename_collision() -> None:
    # Duchess session 1 at 2000 Hz (200 samples), session 2 at 400 Hz (40 samples)
    t1, v1, f1 = _make_synthetic_breath(200, dt=0.0005, pef=-15.0, pif=13.0)
    t2, v2, f2 = _make_synthetic_breath(40, dt=0.0025, pef=-20.0, pif=14.0)
    # Brandy sharing dragged filename with Duchess session 1 and non-resetting Time!
    t3, v3, f3 = _make_synthetic_breath(60, dt=0.0005, pef=-18.0, pif=12.0, t0=t1[-1] + 0.0005)

    df = pd.concat(
        [
            pd.DataFrame(
                {
                    "Time": t1,
                    "Volume": v1,
                    "flow": f1,
                    "Animal": "Duchess",
                    "Health": "Sick",
                    "Body mass": 180.0,
                    "Sex": "F",
                    "Resp/animal": 1.0,
                    "File": "shared-dragged-file",
                }
            ),
            pd.DataFrame(
                {
                    "Time": t3,
                    "Volume": v3,
                    "flow": f3,
                    "Animal": "Brandy",
                    "Health": "Sick",
                    "Body mass": 192.0,
                    "Sex": "M",
                    "Resp/animal": 1.0,
                    "File": "shared-dragged-file",
                }
            ),
            pd.DataFrame(
                {
                    "Time": t2,
                    "Volume": v2,
                    "flow": f2,
                    "Animal": "Duchess",
                    "Health": "Sick",
                    "Body mass": 180.0,
                    "Sex": "F",
                    "Resp/animal": 1.0,
                    "File": "duchess-2019-400hz",
                }
            ),
        ],
        ignore_index=True,
    )

    clean, summary = ingest_beached_workbook(df)
    assert summary.n_session_blocks == 3
    assert summary.n_breaths_total == 3

    # Verify Duchess preserves BOTH 2000 Hz and 400 Hz (unlike Herzios.py which assigns 2000 Hz to all)
    duchess_hz = clean[clean["Animal"] == "Duchess"].groupby("Espirometria_ID")["Herzios"].first().tolist()
    assert duchess_hz == [2000.0, 400.0]

    # Verify Brandy's non-resetting Time was re-zeroed in time2 and does NOT collide with Duchess in build_fahlman_sheet
    brandy = clean[clean["Animal"] == "Brandy"]
    assert brandy["time2"].iloc[0] == pytest.approx(0.0)

    fahlman_df = build_fahlman_sheet(clean)
    ml_df = extract_ml_breath_features(fahlman_df)
    assert len(ml_df) == 3
    assert list(ml_df["Animal"]) == ["Duchess", "Brandy", "Duchess"]


def test_deduplicates_exact_waveforms_and_canonicalizes_typos() -> None:
    t, v, f = _make_synthetic_breath(80, dt=0.0025, pef=-16.5, pif=13.2)
    b1 = pd.DataFrame(
        {
            "Time": t,
            "Volume": v,
            "flow": f,
            "Animal": "Bellas",
            "Health": "Sick",
            "Body mass": 164.0,
            "Sex": "F",
            "Resp/animal": 1.0,
            "File": "test-bella-data not analyzed-data looks weird",
        }
    )
    b2 = b1.copy()
    b2["Animal"] = "Bella"
    b2["File"] = "test-bella-clean"

    # Distinct dolphin ApolloZ must NOT be merged into Apollo
    b3 = b1.copy()
    b3["flow"] = f * 1.25
    b3["Animal"] = "ApolloZ"
    b3["File"] = "test1apolo-zoomarine"

    raw = pd.concat([b1, b2, b3], ignore_index=True)
    clean, summary = ingest_beached_workbook(
        raw, canonicalize_animals=True, drop_exact_duplicates=True
    )

    assert summary.n_breaths_total == 3
    assert summary.n_duplicate_breaths == 1
    assert summary.n_breaths_retained == 2
    assert set(clean["Animal"].unique()) == {"Bella", "ApolloZ"}
    # The 'not analyzed / looks weird' copy was dropped in favor of the clean copy
    assert list(clean["File"].unique()) == ["test-bella-clean", "test1apolo-zoomarine"]


@pytest.mark.skipif(
    not REAL_BEACHED_XLSX.exists() and not CACHE_PKL.exists(),
    reason="Real 2025 beached Excel workbook not present on local machine.",
)
def test_real_2025_beached_excel_ingestion_invariants() -> None:
    if CACHE_PKL.exists() and (
        not REAL_BEACHED_XLSX.exists()
        or CACHE_PKL.stat().st_mtime >= REAL_BEACHED_XLSX.stat().st_mtime
    ):
        df_raw = pd.read_pickle(CACHE_PKL)
    else:
        df_raw = pd.read_excel(REAL_BEACHED_XLSX, sheet_name=0)

    clean, summary = ingest_beached_workbook(
        df_raw, canonicalize_animals=True, drop_exact_duplicates=True
    )

    assert summary.raw_rows == 383_576
    assert summary.valid_signal_rows == 275_480
    assert summary.dropped_trailing_rows == 108_096
    assert summary.healed_metadata_rows == 6
    assert summary.n_breaths_total == 363
    assert summary.n_duplicate_breaths == 15
    assert summary.n_breaths_retained == 348
    assert summary.n_unique_animals == 63
    assert set(summary.sampling_rates_hz.keys()) == {200.0, 400.0, 2000.0}
