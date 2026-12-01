"""
CLI entry point and backward-compatible facade delegating to `core/`.

Processes `Summary-Mario-zoomarine.xlsx` (or any specified raw Excel workbook)
using `core.detectors.captive` and `core.features.fahlman`.
"""

from __future__ import annotations

import argparse
import os
import shutil
import tempfile

import pandas as pd

from core.detectors.captive import (
    CaptiveDetectorConfig,
    detect_breath_boundaries,
    segment_captive_recording as process_file,
)
from core.features.fahlman import (
    FAHLMAN_METRIC_COLS,
    build_breath_summary as build_summary,
    build_fahlman_sheet,
)

__all__ = [
    "FAHLMAN_METRIC_COLS",
    "CaptiveDetectorConfig",
    "build_fahlman_sheet",
    "build_summary",
    "detect_breath_boundaries",
    "process_file",
    "main",
]


def main(input_path: str | None = None, output_path: str | None = None) -> None:
    script_dir = os.path.dirname(os.path.abspath(__file__))
    archivo_entrada = input_path or os.path.join(
        script_dir, "Summary-Mario-zoomarine.xlsx"
    )
    archivo_salida = output_path or os.path.join(
        script_dir, "Summary-Mario-zoomarine-breaths.xlsx"
    )

    print(f"Reading {archivo_entrada}")
    df = pd.read_excel(archivo_entrada)
    print(f"  {len(df):,} rows | {df['File'].nunique()} unique recordings")

    grupos: list[pd.DataFrame] = []
    archivos = df["File"].dropna().unique()
    for i, fname in enumerate(archivos, 1):
        sub = df[df["File"] == fname]
        result = process_file(sub)
        n_breaths = (
            int(result["breath_id"].max()) if result["breath_id"].notna().any() else 0
        )
        print(f"  [{i:>3}/{len(archivos)}]  {fname}  ->  {n_breaths} breaths detected")
        grupos.append(result)

    df_out = pd.concat(grupos, ignore_index=True)
    df_out["breath_id"] = df_out["breath_id"].astype("Int64")
    df_out["time2"] = df_out["time2"].round(4)

    df_only = df_out[df_out["breath_id"].notna()].reset_index(drop=True)

    print("\nComputing Fahlman metrics per breath...")
    df_fahlman = build_fahlman_sheet(df_only)

    print("Computing breath summary...")
    df_summary = build_summary(df_only)

    print(f"Saving -> {archivo_salida}")
    with tempfile.NamedTemporaryFile(suffix=".xlsx", delete=False) as tmp:
        tmp_path = tmp.name

    with pd.ExcelWriter(tmp_path, engine="openpyxl") as writer:
        df_out.to_excel(writer, sheet_name="Datos_completos", index=False)
        df_only.to_excel(writer, sheet_name="Solo_respiraciones", index=False)
        df_fahlman.to_excel(writer, sheet_name="Metricas_Fahlman", index=False)
        df_summary.to_excel(writer, sheet_name="Resumen_por_respiracion", index=False)

    shutil.move(tmp_path, archivo_salida)

    base = os.path.splitext(archivo_salida)[0]
    archivo_fahlman = f"{base}_Metricas_Fahlman.xlsx"
    print(f"Saving -> {archivo_fahlman}")
    with tempfile.NamedTemporaryFile(suffix=".xlsx", delete=False) as tmp:
        tmp_path = tmp.name
    df_fahlman.to_excel(tmp_path, index=False)
    shutil.move(tmp_path, archivo_fahlman)

    n_resp = df_fahlman.groupby(["File", "Respiracion_ID"]).ngroups
    print("Done.")
    print(f'  Sheet "Datos_completos":          {len(df_out):,} rows')
    print(f'  Sheet "Solo_respiraciones":       {len(df_only):,} rows')
    print(f'  Sheet "Metricas_Fahlman":         {len(df_fahlman):,} rows ({n_resp} breaths)')
    print(f'  Sheet "Resumen_por_respiracion":  {len(df_summary):,} breaths')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Segment dolphin breaths and compute Fahlman metrics."
    )
    parser.add_argument("--input", default=None, help="Input raw Excel path")
    parser.add_argument("--output", default=None, help="Output 4-sheet Excel path")
    args = parser.parse_args()
    main(input_path=args.input, output_path=args.output)
