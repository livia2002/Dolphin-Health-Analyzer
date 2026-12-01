"""
backend/main.py

FastAPI entrypoint for the Dolphin Health Analyzer clinical web backend.
Serves the React SPA from `frontend/dist` alongside the `/api/*` REST routes.
"""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from backend.routes.analysis import router as analysis_router

ALLOWED_ORIGINS = [
    "http://localhost:5173",
]

FRONTEND_DIST = Path(__file__).resolve().parents[1] / "frontend" / "dist"

app = FastAPI(
    title="Dolphin Health Analyzer API",
    description=(
        "Clinical cetacean spirometry REST API supporting captive (in-water) and "
        "beached (stranding) respiratory analysis, Fahlman 2025 comparison, "
        "peak-preserving waveform decimation, and multi-sheet Excel export."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["Content-Disposition"],
)

app.include_router(analysis_router)

if FRONTEND_DIST.is_dir():
    app.mount(
        "/",
        StaticFiles(directory=str(FRONTEND_DIST), html=True),
        name="frontend",
    )
